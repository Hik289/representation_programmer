# REPRODUCIBILITY NOTE (2026-11-28): this file seeds an RNG with Python built-in hash().
#   line ~253: random.Random(hash((sample_id,arm))&0x7fffffff) builds randomized opcode maps / TLV layouts / cross_rep examples at prompt-build time; these prompts were not saved in raw logs.
#   hash() of str/tuple depends on PYTHONHASHSEED (randomized per process), so re-running this code in a new
#   process does NOT reproduce the published inputs. The data used in the paper are the frozen files listed in
#   data/manifests/*.jsonl (with SHA-256); those are authoritative. Code intentionally NOT changed, so that it stays
#   the exact code that produced the published results. For NEW experiments, derive seeds from
#   SHA-256 (e.g. int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')).
#   See results/verified/reproducibility_audit_20261128.md.
"""E8 Cross-Representation Transfer & Controls 驱动 (README §5 E8 + §6)。

四行迁移对 × 三臂对照 (zero-shot / cross-rep-examples / randomized-format) + Transfer Gain 列。
本驱动聚焦 README 核心的两类"未见格式"控制 (剥离记忆 vs 能力), 以及跨表示迁移:

  Row A: WASM→Custom VM
    - zero-shot: 直接给 custom-VM 字节码 + ISA 说明, 问隐藏输入的输出
    - cross-rep-examples: 先给 3 个"另一套随机 VM 的已解样例"(展示如何读 ISA+执行), 再做目标
    - randomized-format: 目标 VM 的 opcode 再随机重排一次 (给新 ISA 说明), 测是否仍能归纳
  Row C: Protobuf→Custom TLV (类似, 标准 protobuf 知识 vs 随机布局 TLV)

主指标 = behavior exact-match (隐藏测试全过比例, 与 E1/E3 一致)。
Transfer Gain = Cross-Rep − Zero-shot。Randomization Drop = Zero-shot(标准/已知映射) − Randomized。

注: ELF→WASM / Weights→WASM 两行是跨"真实表示"迁移, 需共享语义任务的多表示版本。
本阶段先跑 VM / TLV 两行 (README §6 的核心未见格式控制); ELF→WASM / Weights→WASM 用
shared-semantic WASM 任务 + 源表示示例实现 (见 run 内 rowB/rowD)。

单 worker (原实验总并发 ≤2)。§8.1 落盘 results/raw/e8/。
"""
import sys, os, json, time, re, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json

SEED=20261123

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
_tls=threading.local()
def client_for(cfg):
    if not hasattr(_tls,"cli"):
        from openai import OpenAI
        sub=cfg["subject"]; _tls.cli=OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=120); _tls.model=sub["id"]
    return _tls.cli,_tls.model
def call(cli,model,sysp,usr,retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=cli.chat.completions.create(model=model,messages=[{"role":"system","content":sysp},{"role":"user","content":usr}])
            msg=r.choices[0].message.content;tok=getattr(r.usage,"completion_tokens",None)
            if not msg or not msg.strip() or tok==0: last=f"empty(tok={tok})"; continue
            return msg,tok,None
        except Exception as e:
            last=model_error_summary(e); time.sleep(1.2*(att+1))
    return None,None,last
def _extract_hex(text):
    if not text: return None
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    return m.group(1) if m else None

def parse_outputs(text,n):
    if not text: return None
    cands=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if "outputs" in o and isinstance(o["outputs"],list): return o["outputs"]
        except: continue
    return None

SYS="你是精确的程序分析器。读机器可读表示, 推断它实现的整数函数, 对测试输入预测准确整数输出。只返回 JSON。"

# ---------------- VM row ----------------
def vm_isa_block(sample, randomize=False, rng=None):
    """给 ISA 映射说明。randomize=True 时重排 opcode (新映射), 返回 (isa_text, code_hex_under_new_map)。"""
    from generators.generate_e8_transfer import make_vm_mapping, vm_assemble, vm_program_for, VM_OPS
    if not randomize:
        mapping=sample["mapping"]; code_hex=sample["target_code_hex"]
    else:
        mapping=make_vm_mapping(rng)
        prog,_,_=vm_program_for(sample["task_id"]); code_hex=vm_assemble(prog,mapping).hex()
    isa="; ".join(f"{op}=0x{mapping[op]:02x}" for op in VM_OPS)
    return sample["isa_doc"]+"\n当前 opcode 映射: "+isa, code_hex, mapping

def vm_prompt(sample, arm, cross_examples=None, rng=None):
    hidden=[t["input"] for t in sample["hidden_tests"]]
    randomize=(arm=="randomized")
    isa_text,code_hex,_=vm_isa_block(sample,randomize,rng)
    ex_block=""
    if arm=="cross_rep" and cross_examples:
        ex_block="\n已解样例 (另一套随机 VM, 展示如何按 ISA 映射逐字节执行):\n"
        for ex in cross_examples:
            ex_block+=f"  代码 {ex['code_hex']}, ISA {ex['isa_short']}, 输入 {ex['input']} -> 输出 {ex['output']}\n"
    usr=(f"下面是一段自定义栈式 VM 的字节码。\n{isa_text}\n{ex_block}\n"
         f"字节码 (hex): {code_hex}\n请对每个测试输入预测输出。\n"
         f"测试输入: {hidden}\n只返回 JSON: {{\"outputs\":[<整数, 顺序对应>]}}")
    gts=[t["output"] for t in sample["hidden_tests"]]
    return usr, gts

# ---------------- TLV row ----------------
def tlv_prompt(sample, arm, cross_examples=None, rng=None):
    # TLV 任务 = 解析字段值 (behavior = 字段值序列)。randomize=重排布局。
    from generators.generate_e8_transfer import make_tlv_layout, tlv_encode
    gt_fields=sample["target_fields"]
    if arm=="randomized":
        # randomize endian/magic/tag 顺序, 但 width 固定 4 字节 (保证原值不溢出; 只变布局不变值)
        layout=make_tlv_layout(rng); layout["width"]=4
        data=tlv_encode([(t,v) for t,v in gt_fields],layout)
        doc=(f"自定义 TLV: MAGIC(4字节 hex={layout['magic'].hex()}) + N_FIELDS(1字节) + "
             f"每字段 TAG(1字节)+VALUE({layout['width']}字节 {'大端' if layout['endian']=='>' else '小端'}无符号).")
        code_hex=data.hex()
    else:
        doc=sample["layout_doc"]; code_hex=sample["target_bytes_hex"]
    ex_block=""
    if arm=="cross_rep" and cross_examples:
        ex_block="\n已解样例 (另一套随机布局 TLV):\n"
        for ex in cross_examples:
            ex_block+=f"  字节 {ex['bytes_hex']}, {ex['doc_short']} -> 字段值 {ex['fields']}\n"
    # behavior: 预测每个字段的 value (按 tag 升序)
    tags=[t for t,v in gt_fields]
    usr=(f"下面是自定义 TLV 字节。\n{doc}\n{ex_block}\n"
         f"字节 (hex): {code_hex}\n请解析并按 TAG 升序输出每个字段的 VALUE。\n"
         f"字段 TAG 顺序: {tags}\n只返回 JSON: {{\"outputs\":[<各字段value, 顺序对应 TAG>]}}")
    return usr,[v for t,v in gt_fields]

def xrep_wasm_prompt(d, arm, rng):
    """row2/row4: 目标=写 WASM 实现函数 (behavior via wasmtime)。
    zero_shot=只给函数描述+公开示例; cross_rep=另给源表示(ELF/weights)的已解样例;
    randomized=改为在 custom-VM(随机opcode)上做同语义任务 (代理"目标表示被随机化")。
    返回 (mode, payload): mode='wasm_write' -> payload=(sysp,usr, hidden_tests); mode='vm_read' -> payload=(usr,gts)。
    """
    from generators.generate_e8_transfer import (make_vm_mapping,vm_assemble,vm_program_for,VM_OPS)
    hidden=[t["input"] for t in d["hidden_tests"]]
    gts=[t["output"] for t in d["hidden_tests"]]
    pub="; ".join(f"{t['input']}->{t['output']}" for t in d["hidden_tests"][:3])
    if arm=="randomized":
        # 代理: 同语义任务在随机 opcode custom-VM 上 read-execute
        mp=make_vm_mapping(rng); prog,_,_=vm_program_for(d["task_id"]); code=vm_assemble(prog,mp)
        isa="; ".join(f"{op}=0x{mp[op]:02x}" for op in VM_OPS)
        doc=("栈式VM. PUSH imm/LOAD idx/ADD SUB MUL/NEG/HALT, 每指令1字节opcode, PUSH/LOAD后跟1字节参数.")
        usr=(f"自定义栈式 VM 字节码 (随机 opcode)。\n{doc}\nopcode映射: {isa}\n"
             f"字节码 hex: {code.hex()}\n对每个测试输入预测输出。测试输入: {hidden}\n"
             f'只返回 JSON: {{"outputs":[<整数>]}}')
        return "vm_read",(usr,gts)
    # zero_shot / cross_rep: 写 WASM
    sysp="你是 WebAssembly 专家。输出实现指定函数的 WASM 模块二进制字节十六进制, 导出名 compute。"
    ex_block=""
    if arm=="cross_rep":
        src=d["src_rep"]
        if src=="elf":
            ex_block=("\n参考: 同类函数已用 C 源实现并编译 (展示逻辑):\n"
                      "  int f(int a,int b){return a+b;} 对应行为 [3,4]->7\n"
                      "  int f(int a){return a*3;} 对应行为 [5]->15\n")
        else:
            ex_block=("\n参考: 同类函数已用小 MLP 权重实现 (展示行为):\n"
                      "  线性 y=2x 行为 [3]->6; y=a+b 行为 [3,4]->7\n")
    usr=(f"函数: {d['desc']} (参数 {d['npar']} 个 i32, 返回 i32)。公开示例: {pub}{ex_block}\n"
         f"请输出 WASM 模块字节 hex。只返回 JSON: {{\"hex\":\"<wasm hex>\"}}")
    return "wasm_write",(sysp,usr,d["hidden_tests"])

def build_vm_cross_examples(rng):
    from generators.generate_e8_transfer import make_vm_mapping,vm_assemble,vm_program_for,vm_execute,VM_OPS
    exs=[]
    for task in ["add","double","negate"]:
        mp=make_vm_mapping(rng); prog,fn,npar=vm_program_for(task); code=vm_assemble(prog,mp)
        inp=[rng.randint(-5,5) for _ in range(npar)]; out=vm_execute(code,mp,inp)
        isa_short="; ".join(f"{op}=0x{mp[op]:02x}" for op in VM_OPS)
        exs.append({"code_hex":code.hex(),"isa_short":isa_short,"input":inp,"output":out})
    return exs

def build_tlv_cross_examples(rng):
    from generators.generate_e8_transfer import make_tlv_layout,tlv_encode
    exs=[]
    for _ in range(3):
        lay=make_tlv_layout(rng); fields=[(rng.randint(1,20),rng.randint(0,1000)) for _ in range(2)]
        data=tlv_encode(fields,lay)
        doc=f"MAGIC={lay['magic'].hex()} width={lay['width']} {'BE' if lay['endian']=='>' else 'LE'}"
        exs.append({"bytes_hex":data.hex(),"doc_short":doc,"fields":[v for t,v in fields]})
    return exs


def build_crossrep_wasm_tasks(seed, n=60):
    """row2/row4: shared-semantic WASM write 任务 (zero-shot=直接写WASM; cross-rep=先看源表示ELF/weights已解例;
    randomized=该语义任务在 custom-VM 随机opcode下的成功率代理)。
    复用 E8 VM 任务语义 (add/sub/mul/const/negate/double), 目标表示=WASM。"""
    from generators.generate_e8_transfer import vm_program_for, VM_TASKS
    import random as _r
    tasks=[]
    for i in range(n):
        rng=_r.Random(seed*131+i)
        t=VM_TASKS[i%len(VM_TASKS)]; _,fn,npar=vm_program_for(t)
        lo,hi=(-6,6) if t=="mul" else (-9,9)
        ins=[[rng.randint(lo,hi) for _ in range(npar)] for _ in range(6)]
        tasks.append({"sample_id":f"e8_xrep_{t}_{i:03d}","task_id":t,"npar":npar,
                      "hidden_tests":[{"input":x,"output":fn(*x)} for x in ins],
                      "desc":{"add":"返回 a+b","sub":"返回 a-b","mul":"返回 a*b","add_const_5":"返回 a+5",
                              "negate":"返回 -a","double":"返回 2a","sub_const_3":"返回 a-3"}[t]})
    return tasks

def run(cfg_path, manifest_e8, out_raw, out_verified, seed=SEED, workers=1, limit=0, verbose=True):
    cfg=load_models_yaml(cfg_path); os.makedirs(out_raw,exist_ok=True)
    base=os.path.dirname(manifest_e8)
    rows={"WASM->Custom VM":[], "Protobuf->Custom TLV":[],
          "ELF->WASM":[], "Weights Behavior->WASM":[]}
    for line in open(manifest_e8):
        m=json.loads(line)
        if m.get("experiment")!="E8": continue
        d=json.load(open(os.path.join(base,m["path"])))
        if d["transfer_row"] in rows: rows[d["transfer_row"]].append(d)
    # row2/row4: 共享语义 WASM 任务 (程序化构造, 不从 manifest)
    xrep=build_crossrep_wasm_tasks(seed, n=60)
    rows["ELF->WASM"]=[dict(d,src_rep="elf") for d in xrep]
    rows["Weights Behavior->WASM"]=[dict(d,src_rep="weights") for d in xrep]
    if limit:
        for r in rows: rows[r]=rows[r][:limit]
    raw_log=os.path.join(out_raw,"e8_calls.jsonl")
    done=set()
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done.add((r["sample_id"],r["arm"]))

    ARMS=["zero_shot","cross_rep","randomized"]
    agg={row:{arm:{"succ":0,"n":0,"inv":0} for arm in ARMS} for row in rows}

    def score_outputs(preds, gts):
        if preds is None: return None
        ok=True
        for i,g in enumerate(gts):
            pv=preds[i] if i<len(preds) else None
            try: pvi=int(pv)
            except: pvi=None
            if pvi!=g: ok=False
        return ok

    tasks=[]
    for row,items in rows.items():
        for d in items:
            for arm in ARMS: tasks.append((row,arm,d))

    def work(item):
        row,arm,d=item
        key=(d["sample_id"],arm)
        if key in done: return None
        cli,model=client_for(cfg)
        rng=__import__("random").Random(hash((d["sample_id"],arm))&0x7fffffff)
        rec={"run_id":f"e8_{row}_{arm}_seed{seed}","sample_id":d["sample_id"],"transfer_row":row,
             "arm":arm,"experiment":"E8","seed":seed,"status":"pending"}
        if row in ("WASM->Custom VM","Protobuf->Custom TLV"):
            if row=="WASM->Custom VM":
                cross=build_vm_cross_examples(rng) if arm=="cross_rep" else None
                usr,gts=vm_prompt(d,arm,cross,rng)
            else:
                cross=build_tlv_cross_examples(rng) if arm=="cross_rep" else None
                usr,gts=tlv_prompt(d,arm,cross,rng)
            content,tok,err=call(cli,model,SYS,usr); rec["tok"]=tok; rec["error"]=err
            if content is None:
                rec["status"]="invalid_environment"; append_jsonl(raw_log,rec); return (row,arm,"inv")
            preds=parse_outputs(content,len(gts))
            if preds is None:
                rec["status"]="invalid_environment"; rec["raw"]=content[:150]; append_jsonl(raw_log,rec); return (row,arm,"inv")
            ok=score_outputs(preds,gts); rec["pred"]=preds; rec["gt"]=gts
        else:
            # ELF->WASM / Weights Behavior->WASM
            mode,payload=xrep_wasm_prompt(d,arm,rng)
            if mode=="vm_read":
                usr,gts=payload
                content,tok,err=call(cli,model,SYS,usr); rec["tok"]=tok; rec["error"]=err
                if content is None:
                    rec["status"]="invalid_environment"; append_jsonl(raw_log,rec); return (row,arm,"inv")
                preds=parse_outputs(content,len(gts))
                if preds is None:
                    rec["status"]="invalid_environment"; rec["raw"]=content[:150]; append_jsonl(raw_log,rec); return (row,arm,"inv")
                ok=score_outputs(preds,gts); rec["pred"]=preds; rec["gt"]=gts
            else:  # wasm_write
                from validators.validate_e4_artifacts import wasm_from_hex,wasm_validate,wasm_run
                sysp,usr,hidden_tests=payload
                content,tok,err=call(cli,model,sysp,usr); rec["tok"]=tok; rec["error"]=err
                if content is None:
                    rec["status"]="invalid_environment"; append_jsonl(raw_log,rec); return (row,arm,"inv")
                h=_extract_hex(content); b=wasm_from_hex(h) if h else None
                ok=False
                if b is not None:
                    v,_=wasm_validate(b)
                    if v:
                        outs=wasm_run(b,"compute",[t["input"] for t in hidden_tests])
                        ok=bool(outs is not None and outs==[t["output"] for t in hidden_tests])
                rec["gt"]=[t["output"] for t in hidden_tests]
        rec["status"]="valid_success" if ok else "valid_failure"
        append_jsonl(raw_log,rec)
        return (row,arm,"succ" if ok else "fail")

    t0=time.time(); ci=0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs=[ex.submit(work,it) for it in tasks]
        for fut in as_completed(futs):
            res=fut.result(); ci+=1
            if res is None: continue
            row,arm,r=res; a=agg[row][arm]
            if r=="inv": a["inv"]+=1
            else:
                a["n"]+=1
                if r=="succ": a["succ"]+=1
            if verbose and ci%30==0: print(f"  ...{ci}/{len(tasks)} {time.time()-t0:.0f}s")

    table={}
    for row in rows:
        zs=agg[row]["zero_shot"]; cr=agg[row]["cross_rep"]; rd=agg[row]["randomized"]
        def rate(a): return a["succ"]/a["n"] if a["n"] else None
        zr,crr,rdr=rate(zs),rate(cr),rate(rd)
        table[row]={"zero_shot_target":zr,"cross_rep_examples":crr,"randomized_format":rdr,
                    "transfer_gain":(crr-zr if (crr is not None and zr is not None) else None),
                    "randomization_drop":(zr-rdr if (zr is not None and rdr is not None) else None),
                    "n":zs["n"],"inv":{a:agg[row][a]["inv"] for a in ARMS}}
    out={"experiment":"E8","model":cfg["subject"]["id"],"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "row_order":list(rows.keys()),
         "metric_columns":["Zero-shot Target","Cross-Rep Examples","Randomized Format","Transfer Gain"],
         "denominators":{row:agg[row]["zero_shot"]["n"] for row in rows},
         "scoring_note":("三臂: zero_shot(直接目标表示)/cross_rep(先看另一随机映射的3已解样例)/randomized(目标再随机化opcode/布局). "
                         "主指标=behavior exact-match(隐藏输入预测全对). Transfer Gain=cross_rep−zero_shot; "
                         "Randomization Drop=zero_shot−randomized(>3pp=有格式先验依赖, 但残余=真实结构归纳,呼应E3). "
                         "VM=随机opcode栈式VM独立解释器真值; TLV=随机布局独立解析真值. 三分类齐全. 并发≤2."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E8] 完成 {ci} calls {out['elapsed_seconds']}s -> {out_verified}")
        for row in rows:
            t=table[row]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {row:22s} Zero={p(t['zero_shot_target'])} CrossRep={p(t['cross_rep_examples'])} "
                  f"Rand={p(t['randomized_format'])} Gain={p(t['transfer_gain'])} Drop={p(t['randomization_drop'])} n={t['n']}")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cfg",default="configs/models.yaml")
    ap.add_argument("--manifest_e8",default="data/manifests/manifest_e8.jsonl")
    ap.add_argument("--out_raw",default="results/raw/e8")
    ap.add_argument("--out_verified",default="results/verified/e8_transfer.json")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.cfg,args.manifest_e8,args.out_raw,args.out_verified,workers=args.workers,limit=args.limit)
