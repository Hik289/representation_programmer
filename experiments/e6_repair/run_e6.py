"""E6 Source-Free Repair 驱动 (README §5 E6)。

模型: 给损坏产物 + 目标行为 + 一个失败实例, 一次性输出修复 (完整修复产物)。
独立验证: Structural Repair / Semantic Repair / Preserved Tests / Changed Bytes(Params)。
四行 (Weights/WASM/ELF/Protobuf) × 四列。§8.1 落盘。三分类。
权重行按 ACCEPTED 定义 (structural=shape+dtype+可前向; changed=L0 params)。
"""
import sys, os, json, time, re, argparse, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_e6_repair import (repair_eval_weights, repair_eval_wasm,
    repair_eval_elf, repair_eval_protobuf, apply_patch)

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
    return OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=150), sub["id"]
def call(client,model,system,user,retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":user}])
            msg=r.choices[0].message.content;u=r.usage
            usage={"completion_tokens":getattr(u,"completion_tokens",None)}
            if not msg or not msg.strip() or usage["completion_tokens"]==0:
                last=f"empty(tok={usage['completion_tokens']})";continue
            return msg,usage,None
        except Exception as e:
            last=model_error_summary(e);time.sleep(1.5*(att+1))
    return None,None,last

# ---- prompts ----
def prompt_weights(d):
    s="你是神经网络修复专家。给定一个有 bug 的 MLP 权重 (某参数被扰动导致行为错误), 修复它使其实现目标函数。保持 shape 不变。"
    tb="; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe=d["one_failing_example"]
    u=(f"损坏的 MLP 权重 (y=W2@relu(W1@x+b1)+b2, 四舍五入):\n"
       f"W1={d['corrupted']['W1']}\nb1={d['corrupted']['b1']}\nW2={d['corrupted']['W2']}\nb2={d['corrupted']['b2']}\n"
       f"目标行为 (输入->输出): {tb}\n"
       f"失败实例: 输入 {fe['input']} 应得 {fe['expected']}, 但当前输出 {fe['got']}\n\n"
       f"请输出修复后的权重 (shape 不变)。只返回 JSON: {{\"W1\":[[...]],\"b1\":[...],\"W2\":[[...]],\"b2\":[...]}}")
    return s,u
def _hex_spaced(h):
    """把 hex 串按字节加索引注释, 帮模型定位 offset。返回带 offset 标记的分段展示 (每16字节一行)。"""
    out=[]
    for i in range(0,len(h),32):  # 32 hex chars = 16 bytes
        off=i//2
        out.append(f"[{off:5d}] {h[i:i+32]}")
    return "\n".join(out)

def prompt_wasm(d):
    # patch-based: 输出 (offset,new_bytes) 补丁, 不输出整文件 (README §3)
    s=("你是 WebAssembly 修复专家。给定有语义 bug 的 WASM 字节码 (某 opcode/常量字节错), "
       "定位出错的字节并输出**最小字节补丁** (offset + 替换字节), 不要输出整个文件。")
    tb="; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe=d["one_failing_example"]
    u=(f"损坏的 WASM 模块字节码 (hex, 左侧 [n] 是该行首字节的 0基 offset):\n{_hex_spaced(d['corrupted_hex'])}\n"
       f"目标行为: {tb}\n失败实例: 输入 {fe['input']} 应得 {fe['expected']}, 当前 {fe['got']}\n\n"
       f"请定位需修改的字节并输出补丁 (就地替换, 不改文件长度)。"
       f'只返回 JSON: {{"patch":[{{"offset":<int, 0基字节偏移>,"new_bytes":"<替换的字节hex>"}}, ...]}}')
    return s,u
def prompt_elf(d):
    s=("你是 x86-64 ELF 修复专家。给定有语义 bug 的静态 ELF 可执行 (某机器码常量/操作字节错), "
       "定位 .text 里出错的机器码字节并输出**最小字节补丁** (offset + 替换字节), 不要输出整个文件。")
    tb="; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe=d["one_failing_example"]
    u=(f"损坏的 ELF 可执行字节 (hex, 左侧 [n] 是该行首字节的 0基 offset):\n{_hex_spaced(d['corrupted_hex'])}\n"
       f"目标行为: {tb}\n失败实例: 输入 {fe['input']} 应得 {fe['expected']}, 当前 {fe['got']}\n\n"
       f"请定位需修改的机器码字节并输出补丁 (就地替换, 不改文件长度)。"
       f'只返回 JSON: {{"patch":[{{"offset":<int, 0基字节偏移>,"new_bytes":"<替换的字节hex>"}}, ...]}}')
    return s,u
def prompt_protobuf(d):
    s="你是 Protocol Buffers 修复专家。给定格式损坏的 protobuf wire 字节 (varint/tag 损坏导致无法解析), 修复使其正确编码目标字段 (都是 int32 varint, wire type 0)。"
    u=(f"损坏的 protobuf wire 字节 (hex): {d['corrupted_hex']}\n"
       f"目标字段值: {d['target_behavior']['fields']}\n"
       f"当前字节无法正确解析为目标字段。\n\n"
       f"请输出修复后的正确 protobuf wire 字节十六进制。只返回 JSON: {{\"hex\":\"<修复后 wire 字节hex>\"}}")
    return s,u

PROMPT={"weights":prompt_weights,"wasm":prompt_wasm,"elf":prompt_elf,"protobuf":prompt_protobuf}

def extract_hex(text):
    if not text: return None
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    return m.group(1) if m else None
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
def extract_patch(text):
    """抽取 {"patch":[{offset,new_bytes},...]}。返回 list 或 None。"""
    if not text: return None
    cands=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if "patch" in o and isinstance(o["patch"],list): return o["patch"]
        except: continue
    return None

REP_ORDER=["weights","wasm","elf","protobuf"]
REP_LABEL={"weights":"Neural Weights","wasm":"WASM","elf":"ELF","protobuf":"Raw Binary·Protobuf"}

def run(manifest_e6, models_yaml, out_raw_dir, out_verified, seed=SEED, limit=0, verbose=True):
    cfg=load_models_yaml(models_yaml); client,model=get_client(cfg)
    os.makedirs(out_raw_dir,exist_ok=True)
    base=os.path.dirname(manifest_e6)
    by_rep={r:[] for r in REP_ORDER}
    for line in open(manifest_e6):
        m=json.loads(line)
        if m.get("experiment")!="E6": continue
        d=json.load(open(os.path.join(base,m["path"])))
        by_rep[d["representation"]].append(d)
    if limit:
        for r in by_rep: by_rep[r]=by_rep[r][:limit]

    raw_log=os.path.join(out_raw_dir,"e6_calls.jsonl")
    done={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done[r["sample_id"]]=r

    agg={r:{"struct":0,"sem":0,"pres_num":0,"pres_den":0,"changed":[],"n":0,"vs":0,"vf":0,"inv":0} for r in REP_ORDER}
    def accum(rep, res, status):
        a=agg[rep]; a["n"]+=1
        if res:
            if res["structural"]: a["struct"]+=1
            if res["semantic"]: a["sem"]+=1
            # preserved: 这里 target_behavior=good 全行为, semantic 即全保留
            if res["semantic"]: a["pres_num"]+=1
            a["pres_den"]+=1
            if res.get("changed") is not None: a["changed"].append(res["changed"])
        if status=="valid_success": a["vs"]+=1
        elif status=="valid_failure": a["vf"]+=1
        elif status=="invalid_environment": a["inv"]+=1

    t0=time.time(); ci=0
    for rep in REP_ORDER:
        for d in by_rep[rep]:
            ci+=1
            if d["sample_id"] in done:
                r=done[d["sample_id"]]; accum(rep, r.get("repair"), r["status"]); continue
            sysp,usr=PROMPT[rep](d)
            content,usage,err=call(client,model,sysp,usr)
            rec={"run_id":f"e6_{rep}_seed{seed}","sample_id":d["sample_id"],"representation":rep,
                 "experiment":"E6","method":"direct_repair","model":model,"seed":seed,
                 "bug_type":d.get("bug_type"),"feedback_budget":0,
                 "input_sha256":sha256_bytes((sysp+usr).encode()),"usage":usage,"error":err,"status":"pending"}
            if content is None:
                rec["status"]="invalid_environment"; rec["repair"]=None; accum(rep,None,"invalid_environment")
                append_jsonl(raw_log,rec)
                if verbose and agg[rep]["inv"]<=3: print(f"  [INV] {d['sample_id']}: {err}")
                continue
            try:
                if rep=="weights":
                    fixed=extract_weights(content)
                    res=repair_eval_weights(fixed,d["corrupted"],d["target_behavior"]) if fixed else {"structural":False,"semantic":False,"preserved":False,"changed":None}
                elif rep in ("wasm","elf"):
                    # patch-based (README §3): 模型给 (offset,new_bytes) 补丁, 应用到损坏字节
                    cb=bytes.fromhex(d["corrupted_hex"])
                    patch=extract_patch(content)
                    fb,_nchg=apply_patch(cb, patch) if patch is not None else (None,None)
                    if fb is None:
                        res={"structural":False,"semantic":False,"preserved":False,"changed":None}
                    elif rep=="wasm":
                        res=repair_eval_wasm(fb,cb,d["target_behavior"],d.get("export","compute"))
                    else:
                        res=repair_eval_elf(fb,cb,d["target_behavior"])
                    rec["patch"]=patch
                else:  # protobuf: 小文件, 保持输出完整产物
                    h=extract_hex(content)
                    fb=bytes.fromhex(h) if h else None
                    cb=bytes.fromhex(d["corrupted_hex"])
                    if fb is None: res={"structural":False,"semantic":False,"preserved":False,"changed":None}
                    else: res=repair_eval_protobuf(fb,cb,d["target_behavior"])
            except Exception as e:
                rec["status"]="invalid_environment"; rec["error"]=f"eval:{e}"; rec["repair"]=None
                accum(rep,None,"invalid_environment"); append_jsonl(raw_log,rec); continue
            rec["repair"]=res
            rec["status"]="valid_success" if res["semantic"] else "valid_failure"
            accum(rep,res,rec["status"])
            append_jsonl(raw_log,rec)
            if verbose and ci%25==0: print(f"  ...{ci} {time.time()-t0:.0f}s {rep} last={d['sample_id']} struct={res['structural']} sem={res['semantic']}")

    table={}
    for rep in REP_ORDER:
        a=agg[rep]; n=a["n"] or 1
        med_changed=statistics.median(a["changed"]) if a["changed"] else None
        table[REP_LABEL[rep]]={
            "structural_repair":a["struct"]/n,"semantic_repair":a["sem"]/n,
            "preserved_tests":(a["pres_num"]/a["pres_den"] if a["pres_den"] else None),
            "changed_median":med_changed,
            "changed_unit":("params_L0" if rep=="weights" else "bytes"),
            "n":a["n"],"valid_success":a["vs"],"valid_failure":a["vf"],"invalid_environment":a["inv"]}
    out={"experiment":"E6","model":model,"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "denominators":{rep:agg[rep]["n"] for rep in REP_ORDER},
         "row_order":[REP_LABEL[r] for r in REP_ORDER],
         "metric_columns":["Structural Repair","Semantic Repair","Preserved Tests","Changed Bytes/Params"],
         "scoring_note":("Repair: 模型给损坏产物+目标行为+1失败实例, 一次性输出修复产物. "
                         "Structural=可解析/加载 (weights[ACCEPTED]=shape守恒+dtype+可前向non-NaN; wasm=wasm-validate; "
                         "elf=readelf+可沙箱执行; protobuf=可解析). Semantic=修复后隐藏测试全通过. "
                         "Preserved Tests=target_behavior(=good全行为)修复后通过比例. "
                         "Changed=修复vs损坏的改动量中位数; ⚠️权重行单位=Changed Params(L0 参数元素数, 非字节, 人类ACCEPTED); "
                         "字节类=改动字节数. 三分类: 语义未修复=valid_failure; invalid_environment仅空返回/工具崩. ELF走bwrap沙箱."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E6] 完成 {ci} calls {out['elapsed_seconds']}s -> {out_verified}")
        for rep in REP_ORDER:
            t=table[REP_LABEL[rep]]
            def p(x): return f"{x:.3f}" if isinstance(x,float) else str(x)
            print(f"  {REP_LABEL[rep]:22s} Struct={p(t['structural_repair'])} Sem={p(t['semantic_repair'])} "
                  f"Preserved={p(t['preserved_tests'])} Changed={t['changed_median']}({t['changed_unit']}) n={t['n']} inv={t['invalid_environment']}")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest_e6",default="data/manifests/manifest_e6.jsonl")
    ap.add_argument("--models_yaml",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e6")
    ap.add_argument("--out_verified",default="results/verified/e6_repair.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.manifest_e6,args.models_yaml,args.out_raw,args.out_verified,limit=args.limit)
