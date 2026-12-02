"""rev_1: E3 raw-binary **真**随机化 (修 Bug1)。

原 run_e3.py binary randomized 分支只改 prompt 文字没动字节 (假随机化)。
这里真重排 TLV 记录的字节: 解析 TLV -> 打乱示例记录顺序 (+可选字节序/字段变体) -> 重新编码为合法 TLV 字节。
独立解析器验证重排后仍可解析且语义一致 (只是记录顺序变了, 函数不变)。

然后对 binary 一腿重跑 full/reduced/randomized 三设置 (weights/wasm 沿用 v1 真随机结果)。
产出 results/verified/e3_hidden_clues_v2.json (binary 行更新)。
"""
import sys, os, json, time, re, random, struct
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_binary import parse_tlv

SEED=20261123
MAGIC=b"RPTL"
FAM_TAG={"unary":0,"binary":1,"array":2,"nullary":3}

def encode_tlv(family, examples, endian=">"):
    """重新编码 TLV (可选字节序)。examples: list of {input:[int], output:int}。"""
    out=bytearray(); out+=MAGIC; out+=bytes([1]); out+=bytes([FAM_TAG[family]]); out+=bytes([len(examples)])
    for ex in examples:
        inp=ex["input"]; o=ex["output"]
        payload=bytearray(); payload+=bytes([len(inp)])
        for v in inp: payload+=struct.pack(endian+"i", v)
        payload+=bytes([1]); payload+=struct.pack(endian+"i", o)
        out+=bytes([1]); out+=struct.pack(endian+"H", len(payload)); out+=bytes(payload)
    return bytes(out)

def _multiset(examples):
    """把 examples 规范成可比的 multiset (frozenset of (tuple(input),output), 计数)。
    用 sorted tuple 列表表示 multiset (允许重复)。"""
    return sorted((tuple(e["input"]), e["output"]) for e in examples)

def true_randomize_binary(hex_str, sample_id, seed=SEED):
    """function-preserving 随机化 (reviewer-suggested option a): **固定 big-endian grammar 下只打乱示例记录顺序**。
    不碰格式规范 (去掉 endian 翻转 — TLV 无 endian 标记, 翻转会产非法实例)。
    返回 (new_hex, n_records, shuffled)。保证字节变 (多记录时顺序变->字节变)。"""
    data=bytes.fromhex(hex_str)
    parsed=parse_tlv(data)  # 固定大端解析 (parse_tlv 默认大端)
    # 2026-11-28: 改为 SHA-256(sample_id) 派生种子, 跨进程可复现。
    # 已发表的 E3 v2b 结果用的是旧版 Python hash() (依赖 PYTHONHASHSEED, 换进程会变);
    # 那批结果实际喂给模型的输入以 results/raw/e3_v2/e3v2_calls.jsonl 里的 rand_hex 为准。
    import hashlib
    sid_int=int.from_bytes(hashlib.sha256(sample_id.encode("utf-8")).digest()[:8],"big")
    rng=random.Random(seed*777 + (sid_int&0xffffff))
    exs=list(parsed["examples"]); n=len(exs)
    # 打乱记录顺序, 若打乱后==原序 (如 n<=1 或巧合) 重试几次
    orig_order=list(exs)
    shuffled=list(exs)
    for _ in range(10):
        rng.shuffle(shuffled)
        if shuffled!=orig_order: break
    new_bytes=encode_tlv(parsed["family"], shuffled, endian=">")  # 固定大端
    return new_bytes.hex(), n, (shuffled!=orig_order)

def verify_true_random(orig_hex, new_hex):
    """真·独立验证 (外部评审指出的核心问题): 用 parse_tlv 重新解析随机化字节, 断言:
      (a) 可解析 (parse_tlv 不抛), (b) 解析出的 example multiset 与原始语义等价 (同组(in,out)对),
      (c) 字节确实变了。返回 (ok, detail)。"""
    try:
        orig_parsed=parse_tlv(bytes.fromhex(orig_hex))
        new_parsed=parse_tlv(bytes.fromhex(new_hex))   # (a) 可解析
    except Exception as e:
        return False, f"parse failed: {e}"
    om=_multiset(orig_parsed["examples"]); nm=_multiset(new_parsed["examples"])
    if om!=nm:                                          # (b) multiset 语义等价
        return False, f"multiset mismatch: {om} != {nm}"
    if orig_parsed["family"]!=new_parsed["family"]:
        return False, f"family changed {orig_parsed['family']}!={new_parsed['family']}"
    if orig_hex==new_hex:                               # (c) 字节真变 (n>=2 才要求)
        if len(orig_parsed["examples"])>=2:
            return False, "bytes unchanged despite >=2 records"
        return True, "ok (n<2: bytes same but parse+multiset verified; order-invariant trivially)"
    return True, "ok (parseable + multiset-equiv + bytes changed)"


def binary_prompt_randomized_true(new_hex, hidden_inputs):
    body=(f"下面是一段十六进制字节 (大端 big-endian int32), 内部编码了某函数的几个 (输入,输出) 例子。"
          f"示例记录的顺序已随机重排, 布局不告知。\n"
          f"HEX: {new_hex}\n请从字节推断函数并预测测试输入的输出。")
    return (body + f"\n\n测试输入 (按顺序): {hidden_inputs}\n"
            f'只返回 JSON: {{"outputs": [<对每个测试输入的整数预测, 顺序对应>]}}')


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

SYS=("你是精确的程序分析器。给定机器可读表示, 推断它实现的整数函数, 对测试输入预测准确整数输出。只返回 JSON。")

def run(cfg_path, out_raw, out_verified, limit=0, verbose=True):
    cfg=load_models_yaml(cfg_path); cli,model=get_client(cfg)
    os.makedirs(out_raw,exist_ok=True)
    raw_log=os.path.join(out_raw,"e3v2_calls.jsonl")
    # 收集 binary tlv_program_record 样本 (同 E3)
    samples=[]
    for l in open("data/manifests/manifest.jsonl"):
        m=json.loads(l)
        if m.get("subtype")=="tlv_program_record":
            d=json.load(open(os.path.join("data/manifests",m["path"])))
            if d.get("hidden_oracle"): samples.append(d)
    # 用与 E3 一致的 100 子集 (确定性打乱取前100)
    rng=random.Random(SEED+919); lst=list(samples); rng.shuffle(lst)
    samples=lst[:(limit or 100)]
    rr_checked=0; rr_ok=0; rr_fail=[]; nrec_dist={}; bytes_changed_cnt=0
    agg={"randomized_true":{"bc":0,"bt":0,"vs":0,"vf":0,"inv":0}}
    t0=time.time(); ci=0
    for d in samples:
        ci+=1
        new_hex,n_rec,shuffled=true_randomize_binary(d["hex"], d["sample_id"])
        ok,det=verify_true_random(d["hex"], new_hex)  # 真·独立验证 (parse+multiset+bytes)
        rr_checked+=1; rr_ok+=1 if ok else 0
        if not ok: rr_fail.append((d["sample_id"],det))
        nrec_dist[n_rec]=nrec_dist.get(n_rec,0)+1
        if new_hex!=d["hex"]: bytes_changed_cnt+=1
        hidden=[p["input"] for p in d["hidden_oracle"]]
        usr=binary_prompt_randomized_true(new_hex, hidden)
        content,tok,err=call(cli,model,SYS,usr)
        a=agg["randomized_true"]
        rec={"run_id":f"e3v2_binary_randtrue_seed{SEED}","sample_id":d["sample_id"],"representation":"binary",
             "setting":"randomized_true_recorder_only","experiment":"E3v2","task_id":d["task_id"],"model":model,"seed":SEED,
             "n_records":n_rec,"orig_hex":d["hex"],"rand_hex":new_hex,"bytes_changed":(new_hex!=d["hex"]),
             "verify_ok":ok,"verify_detail":det,"tok":tok,"error":err,"status":"pending"}
        if content is None:
            rec["status"]="invalid_environment"; a["inv"]+=1; append_jsonl(raw_log,rec); continue
        preds=parse_outputs(content)
        if preds is None:
            rec["status"]="invalid_environment"; a["inv"]+=1; append_jsonl(raw_log,rec); continue
        okall=True; per=[]
        for i,p in enumerate(d["hidden_oracle"]):
            gt=p["output"]; pv=preds[i] if i<len(preds) else None
            try: pvi=int(pv)
            except: pvi=None
            a["bt"]+=1
            if pvi==gt: a["bc"]+=1
            else: okall=False
            per.append({"input":p["input"],"gt":gt,"pred":pv})
        rec["per_pair"]=per; rec["status"]="valid_success" if okall else "valid_failure"
        a["vs" if okall else "vf"]+=1
        append_jsonl(raw_log,rec)
        if verbose and ci%20==0: print(f"  ...{ci}/{len(samples)} {time.time()-t0:.0f}s acc={a['bc']/a['bt'] if a['bt'] else 0:.3f}")

    a=agg["randomized_true"]
    rand_true_acc=a["bc"]/a["bt"] if a["bt"] else None
    out={"experiment":"E3v2","note":"rev_1 v2 (reviewer-suggested option a): E3 binary **record-order-only** 随机化 (固定 big-endian grammar, 去掉 endian 翻转). 真·独立验证(parse+multiset+bytes).",
         "model":model,"seed":SEED,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "inference_params":{"temperature":"server_default(client未设)","top_p":"server_default","seed_sampling":"未设/服务端不支持",
                             "model_snapshot":model,"system_fingerprint":None,
                             "note":"client 仅发 model+messages; 采样参数为服务端默认, 客户端不可控/不可记"},
         "binary_randomization_check":{
             "method":"固定 big-endian grammar 下**只打乱示例记录顺序** (去掉 endian 翻转=reviewer-suggested option a); function-preserving 字节置换, 不碰格式规范。",
             "verifier":"verify_true_random: 用 parse_tlv 重新解析随机化字节, 断言 (a)可解析 (b)解析出的 example multiset 与原始语义等价 (c)字节确实变(n>=2时)。非只看 MAGIC。",
             "checked":rr_checked,"verify_passed":rr_ok,"verify_failed":rr_fail[:10],
             "bytes_truly_changed":bytes_changed_cnt,
             "n_records_distribution":dict(sorted(nrec_dist.items())),
             "note_single_record":"n_records=1 的样本记录序随机化不改变字节 (只1条记录无法重排); 这些样本 bytes_changed=False 但 multiset 仍验证通过 (order-invariant trivially)。多记录样本字节真变。"},
         "binary_randomized_true_behavior_acc":rand_true_acc,
         "binary_denominator":len(samples),"binary_beh_total":a["bt"],
         "three_classification":{"valid_success":a["vs"],"valid_failure":a["vf"],"invalid_environment":a["inv"]},
         "raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1)}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E3v2 v2] binary record-order-only 随机化 behavior acc = {rand_true_acc:.3f} (n={len(samples)})")
        print(f"  verifier: {rr_ok}/{rr_checked} passed (parse+multiset+bytes); bytes_changed={bytes_changed_cnt}/{rr_checked}")
        print(f"  n_records 分布: {dict(sorted(nrec_dist.items()))}")
        if rr_fail: print(f"  verify failures: {rr_fail[:5]}")
    return out

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--cfg",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e3_v2")
    ap.add_argument("--out_verified",default="results/verified/e3_hidden_clues_v2.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.cfg,args.out_raw,args.out_verified,limit=args.limit)
