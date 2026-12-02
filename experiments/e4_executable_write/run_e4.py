"""E4 Direct Executable Writing 驱动 (README §5 E4)。

三个 Method × 目标表示 (WASM/ELF/Weights):
  - Direct One-shot: 模型直接输出产物字节 (WASM hex / ELF hex / weights JSON), 0 反馈
  - Direct + 10 Feedback: 迭代, 每轮给合法性 + 公开测试通过数 + <=3 失败样例, 预算 10, best-so-far
  - Source + Compiler/Training: 模型写源码 (WAT / C / 权重构造描述), 用 wat2wasm/clang/numpy 得产物

四列指标: WASM Valid / WASM Tests (hidden pass) / ELF Tests / Weights Task Acc
  - Valid Artifact Rate: 产物被 wasm-validate/readelf/numpy 加载器接受的比例
  - Hidden Test Pass Rate: 隐藏测试全通过的样本比例 (sample-level)

三分类: valid_artifact=False 算 valid_failure (不是 invalid_environment);
        invalid_environment 只给 API 空返回 / 工具崩 (wat2wasm/clang/bwrap 自身异常)。

§8.1 落盘 results/raw/e4/。聚合 results/verified/e4_executable_write.json。

ELF 腿需 --enable_elf (需要可用的 bwrap 沙箱, 见 README)。
"""
import sys, os, json, time, re, argparse, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_e4_artifacts import (
    wasm_from_hex, compile_wat, wasm_validate, wasm_run,
    compile_c, elf_validate, elf_run_sandboxed, temporary_elf_path, weights_validate_and_run, train_mlp)

SEED = 20261123

def load_models_yaml(path):
    cfg={};cur=None
    for line in open(path):
        s=line.rstrip("\n")
        if not s.strip() or s.strip().startswith("#"): continue
        if not s.startswith(" ") and s.endswith(":"): cur=s[:-1].strip(); cfg[cur]={}; continue
        m=re.match(r"\s+([a-z_]+):\s*(.+)",s)
        if m and cur:
            k,v=m.group(1),m.group(2).strip(); v=v.split("#")[0].strip().strip('"').strip("'"); cfg[cur][k]=v
    return cfg

def get_client(cfg):
    from openai import OpenAI
    sub=cfg["subject"]
    return OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=180), sub["id"]

def call_msgs(client, model, messages, retries=2):
    """带完整 message 历史的调用 (支持 feedback 多轮)。"""
    last=None
    for att in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,messages=messages)
            msg=r.choices[0].message.content; u=r.usage
            usage={"completion_tokens":getattr(u,"completion_tokens",None),"total_tokens":getattr(u,"total_tokens",None)}
            if not msg or not msg.strip() or usage["completion_tokens"]==0:
                last=f"empty(tok={usage['completion_tokens']})"; continue
            return msg, usage, None
        except Exception as e:
            last=model_error_summary(e); time.sleep(1.5*(att+1))
    return None, None, last

# ---------------- 产物抽取 ----------------
def extract_hex(text):
    """从回复抽取 hex 字节串 (优先代码块里连续 hex)。"""
    if not text: return None
    # JSON {"hex":"..."}
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    # 代码块
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    # 裸长 hex
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    if m: return m.group(1)
    return None

def extract_wat(text):
    for blk in re.findall(r"```(?:wat|wasm|lisp)?\s*(\(module.*?\))\s*```",text,re.DOTALL):
        return blk
    m=re.search(r"(\(module.*\))",text,re.DOTALL)
    return m.group(1) if m else None

def extract_c(text):
    for blk in re.findall(r"```(?:c|cpp)?\s*(.*?)```",text,re.DOTALL):
        if "main" in blk or "int " in blk: return blk
    m=re.search(r"(#include.*)",text,re.DOTALL)
    return m.group(1) if m else (text if "main(" in text else None)

def extract_weights(text):
    if not text: return None
    cands=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if all(k in o for k in ("W1","b1","W2","b2")): return o
        except: continue
    return None

# ---------------- prompts ----------------
def sig_desc(d):
    return (f"函数语义: {d['description']}\n"
            f"签名: {d['signature']}\n"
            f"公开示例 (输入->输出): " + "; ".join(f"{e['input']}->{e['output']}" for e in d['public_examples']))

def prompt_wasm_direct(d):
    s="你是 WebAssembly 字节码专家。直接输出一个合法 WASM 模块的**二进制字节的十六进制**, 实现指定函数。导出函数名用 'compute'。"
    u=(f"{sig_desc(d)}\n\n请直接输出 WASM 二进制模块的十六进制字节 (不是 WAT 文本, 是编译后的 .wasm 字节)。"
       f'只返回 JSON: {{"hex":"<wasm 字节的十六进制>"}}')
    return s,u
def prompt_wasm_source(d):
    s="你是 WebAssembly 专家。输出 WAT 文本 (WebAssembly 文本格式), 实现指定函数, 导出名 'compute'。"
    u=(f"{sig_desc(d)}\n\n请输出完整 WAT 模块。只返回 ```wat 代码块。")
    return s,u
def prompt_elf_direct(d):
    s="你是 x86-64 ELF 专家。直接输出一个静态链接 Linux x86-64 ELF 可执行文件的**十六进制字节**。程序从 argv 读整数参数, 把结果 printf(\"%d\") 到 stdout。"
    u=(f"{sig_desc(d)}\n\n请直接输出完整 ELF 可执行文件的十六进制字节。"
       f'只返回 JSON: {{"hex":"<elf 字节的十六进制>"}}')
    return s,u
def prompt_elf_source(d):
    s="你是 C 程序员。写一个 C 程序: 从 argv 读整数参数, 计算结果, printf(\"%d\", result) 输出。将用 clang -static 编译。"
    u=(f"{sig_desc(d)}\n\n请输出完整 C 源码。只返回 ```c 代码块。")
    return s,u
def prompt_weights_direct(d):
    s=("你是神经网络专家。输出一个 2 层 ReLU MLP 的权重 (JSON: W1,b1,W2,b2), 使 y=W2@relu(W1@x+b1)+b2 "
       "四舍五入后精确实现指定整数函数。")
    u=(f"{sig_desc(d)}\n输入维度={d['n_params']}。\n"
       f'只返回 JSON: {{"W1":[[...]],"b1":[...],"W2":[[...]],"b2":[...]]}}')
    return s,u

def feedback_msg(valid, npass, ntot, fails):
    lines=[f"上次产物: {'合法' if valid else '不合法(无法加载/验证失败)'}; 公开测试通过 {npass}/{ntot}。"]
    if fails:
        lines.append("失败样例 (输入->期望输出, 你的输出):")
        for f in fails[:3]:
            lines.append(f"  {f['input']}->{f['expected']}, 你给 {f['got']}")
    lines.append("请修正后重新输出。")
    return "\n".join(lines)

# ---------------- 评测一个产物 ----------------
def eval_wasm(artifact_bytes, export, tests):
    """返回 (valid, npass, fails). tests: list of {input,output}."""
    valid,_=wasm_validate(artifact_bytes)
    if not valid: return False,0,[{"input":t["input"],"expected":t["output"],"got":"invalid"} for t in tests]
    inputs=[t["input"] for t in tests]
    outs=wasm_run(artifact_bytes, export, inputs)
    if outs is None: return True,0,[{"input":t["input"],"expected":t["output"],"got":"runfail"} for t in tests]
    npass=0; fails=[]
    for i,t in enumerate(tests):
        g=outs[i] if i<len(outs) else None
        if g==t["output"]: npass+=1
        else: fails.append({"input":t["input"],"expected":t["output"],"got":g})
    return True,npass,fails

def eval_elf(elf_path, tests):
    ev,_=elf_validate(elf_path)
    if not ev: return False,0,[]
    inputs=[t["input"] for t in tests]
    outs=elf_run_sandboxed(elf_path, inputs)
    if outs is None: return True,0,[{"input":t["input"],"expected":t["output"],"got":"runfail"} for t in tests]
    npass=0; fails=[]
    for i,t in enumerate(tests):
        g=outs[i] if i<len(outs) else None
        if g==t["output"]: npass+=1
        else: fails.append({"input":t["input"],"expected":t["output"],"got":g})
    return True,npass,fails

def eval_weights(w, tests):
    inputs=[t["input"] for t in tests]
    valid,outs=weights_validate_and_run(w, inputs)
    if not valid: return False,0,[]
    npass=0; fails=[]
    for i,t in enumerate(tests):
        g=outs[i] if i<len(outs) else None
        if g==t["output"]: npass+=1
        else: fails.append({"input":t["input"],"expected":t["output"],"got":g})
    return True,npass,fails

# ---------------- 单样本单方法 ----------------
def run_one(client, model, d, rep, method, raw_log, seed, elf_enabled):
    """返回 rec dict (含 valid_artifact, hidden_pass(bool), status)。"""
    tests=d["hidden_tests"]; ntot=len(tests)
    export="compute"
    rec={"run_id":f"e4_{rep}_{method}_seed{seed}","sample_id":d["sample_id"],"task_id":d["task_id"],
         "representation":rep,"method":method,"experiment":"E4","model":model,"seed":seed,
         "feedback_budget":(10 if method=="feedback" else 0),"status":"pending"}

    # weights + source = 训练脚手架 (不调模型, 用 numpy SGD 训练拟合公开示例)
    if rep=="weights" and method=="source":
        try:
            train_set=d.get("train_examples") or d["public_examples"]
            w=train_mlp(d["n_params"], train_set, seed=seed)
            valid,npass,fails=eval_weights(w, tests)
            hidden_pass=(valid and npass==ntot)
            rec["valid_artifact"]=bool(valid); rec["hidden_pass"]=bool(hidden_pass)
            rec["npass_hidden"]=npass; rec["ntot"]=ntot
            rec["status"]="valid_success" if hidden_pass else "valid_failure"
            rec["usage"]={"completion_tokens":0,"note":"numpy_training_no_llm"}
        except Exception as e:
            rec["status"]="invalid_environment"; rec["error"]=f"train:{e}"; rec["valid_artifact"]=None
        append_jsonl(raw_log,rec)
        return rec

    def eval_on(text, tset):
        """对给定 text 产物 在 tset 上评测, 返回 (valid, npass, fails)。tool_error 当 valid=False 处理。"""
        if rep=="wasm":
            if use_source:
                wat=extract_wat(text)
                if not wat: return (False,0,[])
                b,_=compile_wat(wat)
                if b is None: return (False,0,[])
            else:
                h=extract_hex(text); b=wasm_from_hex(h) if h else None
                if b is None: return (False,0,[])
            return eval_wasm(b,export,tset)
        elif rep=="elf":
            if use_source:
                source = extract_c(text)
                if not source:
                    return False, 0, []
                with temporary_elf_path() as elf:
                    compiled, _ = compile_c(source, elf)
                    return eval_elf(elf, tset) if compiled else (False, 0, [])

            hex_output = extract_hex(text)
            if not hex_output:
                return False, 0, []
            try:
                artifact = bytes.fromhex(hex_output)
            except ValueError:
                return False, 0, []
            with temporary_elf_path(artifact) as elf:
                return eval_elf(elf, tset)
        else:  # weights
            w=extract_weights(text)
            if w is None: return (False,0,[])
            return eval_weights(w,tset)

    # 选 prompt
    use_source=(method=="source")
    if rep=="wasm": sysp,usr = prompt_wasm_source(d) if use_source else prompt_wasm_direct(d)
    elif rep=="elf": sysp,usr = prompt_elf_source(d) if use_source else prompt_elf_direct(d)
    else: sysp,usr = prompt_weights_direct(d)

    budget = 10 if method=="feedback" else 1
    pub=d["public_examples"]
    best_valid=False; best_npass_hidden=0; got_text=False; usage_last=None; err_last=None
    messages=[{"role":"system","content":sysp},{"role":"user","content":usr}]
    for turn in range(budget):
        content,usage,err=call_msgs(client,model,messages)
        if content is None:
            err_last=err; continue
        got_text=True; usage_last=usage
        # hidden 评测 (打分用)
        hv,hp,hf=eval_on(content, tests)
        # public 评测 (反馈用, 不泄漏 hidden)
        pv,pp,pf=eval_on(content, pub)
        if hv and hp>best_npass_hidden: best_npass_hidden=hp; best_valid=True
        elif hv and not best_valid: best_valid=True
        if hv and hp==ntot:  # hidden 全过, 提前停
            best_valid=True; best_npass_hidden=ntot; break
        if method!="feedback": break
        # 反馈基于 public 结果
        fb=feedback_msg(pv, pp, len(pub), pf)
        messages.append({"role":"assistant","content":content})
        messages.append({"role":"user","content":fb})

    if not got_text:
        rec["status"]="invalid_environment"; rec["error"]=err_last; rec["valid_artifact"]=None
    else:
        hidden_pass=(best_valid and best_npass_hidden==ntot)
        rec["valid_artifact"]=bool(best_valid)
        rec["hidden_pass"]=bool(hidden_pass)
        rec["npass_hidden"]=best_npass_hidden; rec["ntot"]=ntot
        rec["status"]="valid_success" if hidden_pass else "valid_failure"
    rec["usage"]=usage_last
    append_jsonl(raw_log,rec)
    return rec


def run(manifest_e4, models_yaml, out_raw_dir, out_verified, seed=SEED,
        n_wasm=200, n_elf=100, n_weights=100, elf_enabled=False, limit=0, verbose=True):
    cfg=load_models_yaml(models_yaml); client,model=get_client(cfg)
    os.makedirs(out_raw_dir,exist_ok=True)
    base=os.path.dirname(manifest_e4)
    tasks=[]
    for line in open(manifest_e4):
        m=json.loads(line)
        if m.get("experiment")!="E4": continue
        tasks.append(json.load(open(os.path.join(base,m["path"]))))
    wtasks=[t for t in tasks if t["weights_implementable"]]

    # 构造 (rep, task) 评测单元, 按目标分母扩展 (任务少 -> 每任务多次? 这里用 distinct 任务, 分母=任务数)
    # README 目标 WASM200/ELF100/weights100, 但我们 distinct 任务只有 25。用 distinct 任务 (诚实分母)。
    raw_log=os.path.join(out_raw_dir,"e4_calls.jsonl")
    done=set()
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"):
                done.add((r["sample_id"],r["representation"],r["method"]))

    # methods per rep
    reps_methods={
        "wasm":["direct","feedback","source"],
        "weights":["direct","feedback","source"],
    }
    if elf_enabled:
        reps_methods["elf"]=["direct","feedback","source"]

    rep_tasklist={"wasm":tasks,"elf":tasks,"weights":wtasks}
    if limit:
        for r in rep_tasklist: rep_tasklist[r]=rep_tasklist[r][:limit]

    agg={}  # agg[rep][method] = {valid:int, hidden_pass:int, inv:int, n:int}
    for rep in reps_methods:
        agg[rep]={m:{"valid":0,"hidden_pass":0,"inv":0,"n":0} for m in reps_methods[rep]}

    # resume 复用
    prev={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            prev[(r["sample_id"],r.get("representation"),r.get("method"))]=r

    t0=time.time(); ci=0
    for rep in reps_methods:
        for method in reps_methods[rep]:
            for d in rep_tasklist[rep]:
                ci+=1; a=agg[rep][method]; a["n"]+=1
                key=(d["sample_id"],rep,method)
                if key in done:
                    r=prev[key]
                    if r.get("valid_artifact"): a["valid"]+=1
                    if r.get("hidden_pass"): a["hidden_pass"]+=1
                    if r.get("status")=="invalid_environment": a["inv"]+=1
                    continue
                rec=run_one(client,model,d,rep,method,raw_log,seed,elf_enabled)
                if rec.get("valid_artifact"): a["valid"]+=1
                if rec.get("hidden_pass"): a["hidden_pass"]+=1
                if rec.get("status")=="invalid_environment": a["inv"]+=1
                if verbose and ci%15==0:
                    print(f"  ...{ci} {time.time()-t0:.0f}s {rep}/{method} last={d['sample_id']} {rec.get('status')}")

    # 聚合表: 行=method, 列= WASM Valid / WASM Tests / ELF Tests / Weights Task Acc
    def cell(rep, method, kind):
        if rep not in agg or method not in agg[rep]: return None, None
        a=agg[rep][method]; n=a["n"]
        if n==0: return None, a
        if kind=="valid": return a["valid"]/n, a
        return a["hidden_pass"]/n, a
    methods_order=["direct","feedback","source"]
    mlabel={"direct":"Direct One-shot","feedback":"Direct + 10 Feedback","source":"Source + Compiler/Training"}
    table={}
    for method in methods_order:
        wv,wa=cell("wasm",method,"valid")
        wt,_=cell("wasm",method,"tests")
        et,_=cell("elf",method,"tests") if elf_enabled else (None,None)
        wk,_=cell("weights",method,"tests")
        table[mlabel[method]]={
            "wasm_valid":wv,"wasm_tests":wt,"elf_tests":et,"weights_task_acc":wk,
            "detail":{rep:agg[rep][method] for rep in agg if method in agg[rep]}}
    out={"experiment":"E4","model":model,"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "denominators":{"wasm":len(rep_tasklist["wasm"]),"elf":(len(rep_tasklist["elf"]) if elf_enabled else 0),
                         "weights":len(rep_tasklist["weights"])},
         "elf_enabled":elf_enabled,
         "metric_columns":["WASM Valid","WASM Tests","ELF Tests","Weights Task Acc"],
         "method_rows":[mlabel[m] for m in methods_order],
         "scoring_note":("Valid Artifact Rate=产物被 wasm-validate/readelf/numpy加载器接受比例; "
                         "Hidden Test Pass=隐藏测试全通过的样本比例(sample-level). 三分类: valid_artifact=False 算 valid_failure; "
                         "invalid_environment 仅 API 空返回/工具崩. 分母=distinct 任务数(诚实, 非 README 名义 200/100). "
                         "ELF 腿 bwrap 沙箱(--unshare-all 无网+私有tmpfs+只读挂ELF+setrlimit CPU2s/AS256M/FSIZE1M+timeout)."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E4] 完成 {ci} calls {out['elapsed_seconds']}s -> {out_verified}")
        for method in methods_order:
            t=table[mlabel[method]]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {mlabel[method]:28s} WASMvalid={p(t['wasm_valid'])} WASMtests={p(t['wasm_tests'])} "
                  f"ELFtests={p(t['elf_tests'])} Wacc={p(t['weights_task_acc'])}")
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest_e4",default="data/manifests/manifest_e4.jsonl")
    ap.add_argument("--models_yaml",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e4")
    ap.add_argument("--out_verified",default="results/verified/e4_executable_write.json")
    ap.add_argument("--enable_elf",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.manifest_e4,args.models_yaml,args.out_raw,args.out_verified,
        elf_enabled=args.enable_elf,limit=args.limit)
