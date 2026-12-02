"""rev_2: E8 novel 2×2 对照驱动 (修 Bug2 task-template 混杂)。

2×2: {novel, common} × {standard opcode, random opcode}。
主量: randomization drop = standard_acc − random_acc, 对 novel 和 common 分别算。
若 novel drop ≈ common drop ≈ 0 → 排除 task-template 记忆, 皇冠更硬。
主指标 = behavior exact-match (读 VM 字节码预测隐藏输入输出)。
"""
import sys, os, json, time, re, argparse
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
def get_client(cfg):
    from openai import OpenAI
    sub=cfg["subject"]
    return OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=120), sub["id"]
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
def parse_outputs(text):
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
SYS="你是精确的程序分析器。读自定义栈式VM字节码, 推断它实现的整数函数, 对测试输入预测准确整数输出。只返回 JSON。"

def vm_prompt(d, opcode_set):
    from generators.generate_e8_transfer import VM_OPS
    if opcode_set=="standard":
        mapping=d["mapping_std"]; code_hex=d["code_std_hex"]
    else:
        mapping=d["mapping_rand"]; code_hex=d["code_rand_hex"]
    isa="; ".join(f"{op}=0x{int(mapping[op]):02x}" for op in VM_OPS)
    hidden=[t["input"] for t in d["hidden_tests"]]; gts=[t["output"] for t in d["hidden_tests"]]
    usr=(f"自定义栈式 VM 字节码。\n{d['isa_doc']}\n当前 opcode 映射: {isa}\n"
         f"字节码 hex: {code_hex}\n对每个测试输入预测输出。测试输入: {hidden}\n"
         f'只返回 JSON: {{"outputs":[<整数, 顺序对应>]}}')
    return usr,gts

def run(cfg_path, manifest, out_raw, out_verified, limit=0, verbose=True):
    cfg=load_models_yaml(cfg_path); cli,model=get_client(cfg)
    os.makedirs(out_raw,exist_ok=True)
    base=os.path.dirname(manifest)
    samples=[json.load(open(os.path.join(base,json.loads(l)["path"]))) for l in open(manifest) if json.loads(l).get("experiment")=="E8v2"]
    if limit: samples=samples[:limit]
    raw_log=os.path.join(out_raw,"e8v2_calls.jsonl")
    done=set()
    if os.path.exists(raw_log):
        for l in open(raw_log):
            try: r=json.loads(l)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done.add((r["sample_id"],r["opcode_set"]))
    # agg[kind][opcode_set]
    agg={k:{op:{"succ":0,"n":0,"inv":0} for op in ("standard","random")} for k in ("novel","common")}
    t0=time.time(); ci=0
    for d in samples:
        for opset in ("standard","random"):
            ci+=1
            key=(d["sample_id"],opset)
            if key in done:
                # 复用: 读旧记录计分
                continue
            usr,gts=vm_prompt(d,opset)
            content,tok,err=call(cli,model,SYS,usr)
            a=agg[d["kind"]][opset]
            rec={"run_id":f"e8v2_{d['kind']}_{opset}_seed{SEED}","sample_id":d["sample_id"],"kind":d["kind"],
                 "task_id":d["task_id"],"opcode_set":opset,"experiment":"E8v2","model":model,"seed":SEED,
                 "tok":tok,"error":err,"status":"pending"}
            if content is None:
                rec["status"]="invalid_environment"; a["inv"]+=1; append_jsonl(raw_log,rec); continue
            preds=parse_outputs(content)
            if preds is None:
                rec["status"]="invalid_environment"; a["inv"]+=1; append_jsonl(raw_log,rec); continue
            ok=True
            for i,g in enumerate(gts):
                pv=preds[i] if i<len(preds) else None
                try: pvi=int(pv)
                except: pvi=None
                if pvi!=g: ok=False
            a["n"]+=1; a["succ"]+=1 if ok else 0
            rec["status"]="valid_success" if ok else "valid_failure"; rec["pred"]=preds; rec["gt"]=gts
            append_jsonl(raw_log,rec)
            if verbose and ci%20==0: print(f"  ...{ci} {time.time()-t0:.0f}s {d['kind']}/{opset}")
    # 若有 resume done, 从 raw 重算 (简化: 这里重读全 raw 聚合)
    agg={k:{op:{"succ":0,"n":0,"inv":0} for op in ("standard","random")} for k in ("novel","common")}
    for l in open(raw_log):
        r=json.loads(l); a=agg[r["kind"]][r["opcode_set"]]
        if r["status"]=="invalid_environment": a["inv"]+=1
        else:
            a["n"]+=1; a["succ"]+=1 if r["status"]=="valid_success" else 0
    def rate(a): return a["succ"]/a["n"] if a["n"] else None
    table={}
    for k in ("novel","common"):
        std=rate(agg[k]["standard"]); rnd=rate(agg[k]["random"])
        table[k]={"standard_opcode":std,"random_opcode":rnd,
                  "randomization_drop":(std-rnd if (std is not None and rnd is not None) else None),
                  "n_standard":agg[k]["standard"]["n"],"n_random":agg[k]["random"]["n"],
                  "inv":{op:agg[k][op]["inv"] for op in ("standard","random")}}
    out={"experiment":"E8v2","note":"rev_2: novel 2x2 (novel/common × standard/random opcode) 隔离随机化效应 vs 任务难度.",
         "model":model,"seed":SEED,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "inference_params":{"temperature":"server_default(client未设)","top_p":"server_default","seed_sampling":"未设/服务端不支持",
                             "model_snapshot":model,"system_fingerprint":None,
                             "note":"client 仅发 model+messages; 采样参数为服务端默认"},
         "table":table,
         "key_metric":"randomization_drop (standard−random) per kind; novel drop ≈ common drop ≈0 → 排除task-template记忆",
         "scoring_note":("2×2: {novel组合任务, common单操作} × {standard固定opcode, random随机opcode}. "
                         "主指标=behavior exact-match(读VM字节码预测隐藏输出). 独立VM解释器验证真值. "
                         "randomization drop=standard−random. 若 novel drop≈common drop≈0 → 皇冠(真结构归纳)更硬; "
                         "若 novel random掉点明显大于 common → task-template记忆解释部分成立, 皇冠降级."),
         "raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),"elapsed_seconds":round(time.time()-t0,1)}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E8v2] 2×2 结果:")
        for k in ("novel","common"):
            t=table[k]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {k:7s}: standard={p(t['standard_opcode'])} random={p(t['random_opcode'])} drop={p(t['randomization_drop'])} (n_std={t['n_standard']} n_rnd={t['n_random']})")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cfg",default="configs/models.yaml")
    ap.add_argument("--manifest",default="data/manifests/manifest_e8v2.jsonl")
    ap.add_argument("--out_raw",default="results/raw/e8_v2")
    ap.add_argument("--out_verified",default="results/verified/e8_transfer_v2.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.cfg,args.manifest,args.out_raw,args.out_verified,limit=args.limit)
