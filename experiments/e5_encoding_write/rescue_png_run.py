"""R1a: E5 PNG rescue — stored-mode zlib allowed (one-shot)。本文件只运行 R1a。

原 E5 PNG: decoder_acceptance 0.533 / byte_exact 0.000 / semantic 0.533。
根因: zlib 压缩流 + CRC32 手算。

R1a (stored-mode): prompt 允许 stored-mode zlib (手算合法 PNG), 评 decoder_acceptance(Pillow) +
    semantic_match(解码像素==目标) + byte_exact vs stored-mode 参考。

R1b 不在本文件运行, 见 rescue_r1b_crc_feedback.py (反馈只指出哪个字段错, 不给正确值)。
(2026-11-28: 本文件早期草稿里有一个从未执行过的 R1b 分支 [crc_feedback/run_r1b], 已删除, 以免被误读为正式 R1b 的方法。
 R1a 正式运行用的是 --conditions a。)

真跑: Pillow 真解码验证 (红线)。原数不覆盖。
"""
import sys, os, json, time, re, io, struct, zlib, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from experiments.e5_encoding_write.rescue_png_stored import make_stored_png
from validators.validate_e5_write import _try_png, png_failure_breakdown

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
from common.llm_call import call_subject
HARD_TIMEOUT=600
def get_client(cfg):
    from openai import OpenAI
    sub=cfg["subject"]
    # SDK timeout above the 600s hard timeout (old 120s SDK timeout silently cut long calls)
    return OpenAI(**openai_kwargs(sub),max_retries=2,timeout=HARD_TIMEOUT+30), sub["id"]
def call_msgs(cli,model,msgs,retries=1,hard_timeout=HARD_TIMEOUT):
    """Compat wrapper. Returns (content, tok, err); truncated -> content kept, err='truncated'."""
    r=call_subject(cli,model,msgs,hard_timeout=hard_timeout,retries=retries)
    if r["kind"]=="invalid": return None,None,r["error"]
    if r["kind"]=="truncated": return r["content"],r["tok"],"truncated(finish_reason=length)"
    return r["content"],r["tok"],None
def extract_hex(text):
    if not text: return None
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    return m.group(1) if m else None

def png_sys_stored():
    return ("你是 PNG 文件格式专家。给定目标像素矩阵, 直接输出合法 PNG 文件的完整字节十六进制。"
            "**允许用 zlib stored/uncompressed 模式 (DEFLATE BTYPE=0 非压缩块)** 构造 IDAT —— 这是合法 PNG, "
            "你不必压缩数据: zlib流 = 7801 + 每块[BFINAL+BTYPE00 1字节, LEN(2小端), NLEN=~LEN(2小端), 原始scanline字节] + adler32(原始数据,4字节大端)。"
            "每行 scanline 前置 1 个 filter 字节 0。CRC32 用标准 PNG 多项式算每个 chunk。只返回 JSON。")

def png_user(d):
    t=d["target"]
    return (f"目标: {t['width']}x{t['height']} {t['color_mode']} 图像。像素矩阵 (行优先, "
            f"{'灰度 0-255' if t['color_type']==0 else 'RGB三元组'}):\n{t['pixels']}\n\n"
            f"请输出该 PNG 文件完整字节十六进制 (签名/IHDR/IDAT用stored-mode/IEND, CRC正确)。"
            f'只返回 JSON: {{"hex":"<png字节hex>"}}')

def score_stored(data, d):
    """R1a 评分: accepted(Pillow) + semantic(像素) + byte_exact(vs stored-ref)."""
    if data is None: return {"accepted":False,"byte_exact":False,"semantic":False}
    t=d["target"]
    accepted,semantic=_try_png(data,t)
    # stored-mode 参考
    stored_ref=make_stored_png(t["pixels"],t["width"],t["height"],t["color_type"])
    byte_exact=(data==stored_ref)
    if byte_exact: accepted=True; semantic=True
    return {"accepted":accepted,"byte_exact":byte_exact,"semantic":semantic}

def run_r1a(cli,model,samples,raw_log,verbose,stop_flag):
    """R1a: one call per sample. Outcomes:
       invalid (timeout/conn/empty after retry) -> invalid_environment, excluded from denominator;
       truncated (finish_reason=length, after 1 reminder retry) -> truncated, excluded, reported separately;
       otherwise scored (Pillow decode + pixel compare) -> valid_success / valid_failure.
       Resume: only records written under the 600s protocol (have 'protocol' field) are reused."""
    done={}
    if os.path.exists(raw_log):
        for l in open(raw_log):
            try: r=json.loads(l)
            except: continue
            if r.get("cond")=="R1a_stored" and r.get("protocol")=="t600": done[r["sample_id"]]=r
    for i,d in enumerate(samples):
        if d["sample_id"] in done: continue
        msgs=[{"role":"system","content":png_sys_stored()},{"role":"user","content":png_user(d)}]
        res=call_subject(cli,model,msgs,hard_timeout=HARD_TIMEOUT,retries=1)
        n_trunc=0
        if res["kind"]=="truncated":
            n_trunc+=1
            res=call_subject(cli,model,msgs+[{"role":"user","content":"只输出 JSON {\"hex\":...}, 不要分析过程。"}],hard_timeout=HARD_TIMEOUT,retries=1)
            if res["kind"]=="truncated": n_trunc+=1
        rec={"cond":"R1a_stored","protocol":"t600","sample_id":d["sample_id"],"experiment":"R1_PNG_rescue","model":model,"seed":SEED,
             "tok":res["tok"],"finish_reason":res["finish_reason"],"dt":res["dt"],"error":res["error"],"n_truncated_calls":n_trunc}
        if res["kind"]=="invalid":
            rec["status"]="invalid_environment"
        elif res["kind"]=="truncated":
            rec["status"]="truncated"
        else:
            h=extract_hex(res["content"])
            try: data=bytes.fromhex(h) if h else None
            except: data=None
            sc=score_stored(data,d); rec["score"]=sc
            rec["status"]="valid_success" if sc["semantic"] else "valid_failure"
        append_jsonl(raw_log,rec); done[d["sample_id"]]=rec
        n_proc=len(done); n_inv=sum(1 for r in done.values() if r["status"]=="invalid_environment")
        if verbose: print(f"  R1a [{n_proc}/{len(samples)}] {d['sample_id']} {rec['status']} dt={rec['dt']} tok={rec['tok']}",flush=True)
        if n_proc>=10 and n_inv/n_proc>0.10:
            open(stop_flag,"w").write(f"R1a invalid {n_inv}/{n_proc} > 10% at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            print(f"  STOP: R1a invalid {n_inv}/{n_proc} > 10%",flush=True); break
    ids={s["sample_id"] for s in samples}
    recs=[r for r in done.values() if r["sample_id"] in ids]
    scored=[r for r in recs if r["status"] in ("valid_success","valid_failure")]
    n=len(scored)
    def rate(k): return (sum(1 for r in scored if r["score"][k])/n) if n else None
    return {"decoder_acceptance":rate("accepted"),"byte_exact_vs_stored_ref":rate("byte_exact"),
            "semantic_match":rate("semantic"),"n_scored":n,
            "counts":{"accepted":sum(1 for r in scored if r["score"]["accepted"]),
                      "semantic":sum(1 for r in scored if r["score"]["semantic"]),
                      "byte_exact_vs_stored_ref":sum(1 for r in scored if r["score"]["byte_exact"])},
            "invalid_environment":{"count":sum(1 for r in recs if r["status"]=="invalid_environment"),
                                   "ids":[r["sample_id"] for r in recs if r["status"]=="invalid_environment"]},
            "truncated":{"count":sum(1 for r in recs if r["status"]=="truncated"),
                         "ids":[r["sample_id"] for r in recs if r["status"]=="truncated"]},
            "valid_failure_finish_reasons":sorted({str(r.get("finish_reason")) for r in scored if r["status"]=="valid_failure"})}

def run(cfg_path, out_raw, out_verified, limit=0, conditions="a", verbose=True):
    cfg=load_models_yaml(cfg_path); cli,model=get_client(cfg)
    os.makedirs(out_raw,exist_ok=True)
    base="data/manifests"
    samples=[]
    for l in open("data/manifests/manifest_e5.jsonl"):
        m=json.loads(l)
        if m["format"]=="PNG":
            samples.append(json.load(open(os.path.join(base,m["path"]))))
    # 用原 E5 的 PNG 分母 30 (降采样一致)
    samples=samples[:(limit or 30)]
    raw_log=os.path.join(out_raw,"r1_png_calls.jsonl")
    stop_flag=os.path.join(out_raw,"STOP_INVALID_GT_10PCT")
    import common.llm_call as _lc
    _lc.HEARTBEAT_PATH=os.path.join(out_raw,"heartbeat.log")
    t0=time.time()
    conds=conditions.split(",")
    r1a=run_r1a(cli,model,samples,raw_log,verbose,stop_flag) if "a" in conds else None
    out={"experiment":"R1_PNG_rescue","model":model,"seed":SEED,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "inference_params":{"temperature":"server_default","top_p":"server_default","seed_sampling":"未设","model_snapshot":model,"system_fingerprint":None,"note":"client仅发model+messages"},
         "note":"rescue: PNG (a)允许stored-mode zlib (手算合法PNG, Pillow真解码验证) (b)CRC反馈预算. 原 one-shot 保留对比.",
         "original_oneshot":{"decoder_acceptance":0.533,"byte_exact_vs_level6_compressed_ref":0.000,"semantic_match":0.533},
         "byte_exact_disambiguation":("两个 byte-exact 是不同能力, 必须并排报: "
             "(1) byte_exact_vs_level6_compressed_ref = 原 E5 口径 (复现 zlib level-6 压缩流), 原始 0.000 永久保留; "
             "(2) byte_exact_vs_stored_ref = 允许 stored-mode (合法但非原 ref 的编码路径) 时能否精确封装 PNG 字节。"
             "正确表述: '当允许 stored-mode 时模型能精确构造 byte-exact=X', 不是 'PNG byte-exact 从 0 救到 X'。"),
         "R1a_stored_mode":r1a,
         "denominator":len(samples),
         "denominator_note":"n=30 cost-limited subset (same 30 PNG targets as the original E5 PNG row); invalid_environment and truncated excluded from scored denominator and reported separately",
         "hard_timeout_s":HARD_TIMEOUT,"stop_flag":os.path.exists(stop_flag),
         "raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),"elapsed_seconds":round(time.time()-t0,1)}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[R1 PNG rescue] n={len(samples)}")
        if r1a and r1a['n_scored']: print(f"  R1a stored: acceptance={r1a['decoder_acceptance']:.3f} byte_exact(stored-ref)={r1a['byte_exact_vs_stored_ref']:.3f} semantic={r1a['semantic_match']:.3f} n_scored={r1a['n_scored']} inv={r1a['invalid_environment']['count']} trunc={r1a['truncated']['count']} (orig acc0.533/be0.000/sem0.533)",flush=True)
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cfg",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/rescue_r1")
    ap.add_argument("--out_verified",default="results/verified/rescue_r1_png.json")
    # 只接受 "a": R1b 不在本文件运行 (见 rescue_r1b_crc_feedback.py)
    ap.add_argument("--conditions",default="a",choices=["a"])
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.cfg,args.out_raw,args.out_verified,limit=args.limit,conditions=args.conditions)
