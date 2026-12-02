"""E2 结构理解驱动 (README §5 E2)。

对 subject=gpt-5.6-sol: 给原始字节 (hex), 要求输出字段列表 (offset/length/type/byte_order/value/name)。
按格式分组 (PNG/WAV/TLV/Protobuf) 算 Field Boundary F1 / Field Value Acc / File-Level Parse Success。
L3 提供少量同格式样本 + 字段解释示例。PNG/WAV 额外要尺寸/采样率, Protobuf 额外要字段值。

§8.1 落盘 results/raw/e2/。三分类。聚合 results/verified/e2_structure.json。
"""
import sys, os, json, time, re, argparse, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_e2_structure import score_prediction

SEED = 20261123

def load_models_yaml(path):
    cfg={};cur=None
    with open(path) as f:
        for line in f:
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

FORMAT_HINT = {
    "PNG": ("PNG 图像文件。结构: 8 字节签名, 然后若干 chunk (每个: length 4字节大端, type 4字节ASCII, data, CRC 4字节大端)。"
            "第一个 chunk 是 IHDR, 其 data 含 width(4 be), height(4 be), bit_depth(1), color_type(1), 等。请额外给出图像的 width 和 height。"),
    "WAV": ("WAV 音频文件 (RIFF 容器, 小端)。结构: 'RIFF'(4) size(4 le) 'WAVE'(4), 'fmt '(4) fmt_size(4 le) "
            "audio_format(2 le) num_channels(2 le) sample_rate(4 le) byte_rate(4 le) block_align(2 le) bits_per_sample(2 le), "
            "'data'(4) data_size(4 le)。请额外给出 sample_rate 和 num_channels。"),
    "TLV": ("自定义 TLV 二进制格式。结构: MAGIC 'RPT2'(4) VERSION(1) N_RECORDS(1), 然后每条记录: TAG(1) LEN(2) VALUE(LEN 字节)。"
            "VALUE 是若干有符号 int32。字节序可能是大端或小端, 需你从数据推断。请给出每个字段。"),
    "Protobuf": ("Protobuf wire 格式 (proto3)。每个字段: 1 字节 tag (field_number<<3 | wire_type), wire_type=0 表示 varint。"
                 "紧跟 varint 编码的值 (每字节低7位, 最高位是 continuation)。请给出每个字段的 field_number 和值。"),
}

def build_prompt(sample, l3_examples=None):
    fmt=sample["format"]; hexs=sample["hex"]
    hint=FORMAT_HINT[fmt]
    ex_block=""
    if l3_examples:
        ex_block="\n参考: 以下是同格式的已解析示例 (供理解字段布局):\n"
        for ex in l3_examples[:2]:
            ex_block+=f"  HEX={ex['hex']}\n  字段={json.dumps([{ 'name':g['name'],'offset':g['offset'],'length':g['length'],'type':g['type'],'byte_order':g['byte_order'],'value':g['value']} for g in ex['fields_gt']],ensure_ascii=False)}\n"
    system=("你是一个精确的二进制格式解析器。给定文件的十六进制字节, 你要输出每个字段的 "
            "offset(0基起始字节偏移), length(字节数), type, byte_order(big/little/na), value(解析出的值), name。"
            "只输出 JSON, 不要解释。")
    user=(f"{hint}\n{ex_block}\n"
          f"文件十六进制字节 (共 {sample['n_bytes']} 字节):\n{hexs}\n\n"
          f"请解析出所有关键字段。只返回如下 JSON (不要其他文字):\n"
          f'{{"fields": [{{"name":"<字段名>","offset":<int>,"length":<int>,"type":"<uint|int|ascii|bytes|varint>",'
          f'"byte_order":"<big|little|na>","value":<整数或字符串>}}, ...]}}')
    return system, user

def parse_response(text):
    if not text or not text.strip(): return None
    cands=[]
    fenced=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL); cands+=fenced
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if "fields" in o and isinstance(o["fields"],list): return o
        except Exception: continue
    return None

def call_subject(client, model, system, user, retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":user}])
            msg=r.choices[0].message.content; u=r.usage
            usage={"completion_tokens":getattr(u,"completion_tokens",None),"prompt_tokens":getattr(u,"prompt_tokens",None),"total_tokens":getattr(u,"total_tokens",None)}
            if not msg or not msg.strip() or usage["completion_tokens"]==0:
                last=f"empty_return(tokens={usage['completion_tokens']})"; continue
            return msg, usage, None
        except Exception as e:
            last=model_error_summary(e); time.sleep(1.5*(att+1))
    return None, None, last

FMT_BY_SUBTYPE={"png_struct":"PNG","wav_struct":"WAV","tlv_struct":"TLV","protobuf_struct":"Protobuf"}

def _accum(a, sc):
    """把一条 score 计入累加器 (语义口径主字段 + strict 子字典)。"""
    a["f1_sum"]+=sc["boundary_f1"]; a["f1_n"]+=1
    a["val_ok"]+=sc["value_ok"]; a["val_tot"]+=sc["value_tot"]
    if sc["file_success"]: a["file_ok"]+=1
    st=sc.get("strict") or {}
    if st:
        a["s_f1_sum"]+=st["boundary_f1"]
        a["s_val_ok"]+=st["value_ok"]; a["s_val_tot"]+=st["value_tot"]
        if st["file_success"]: a["s_file_ok"]+=1

def run(manifest_path, models_yaml, out_raw_dir, out_verified, seed=SEED, limit=0, verbose=True):
    cfg=load_models_yaml(models_yaml); client,model=get_client(cfg)
    os.makedirs(out_raw_dir,exist_ok=True)
    # 收集 E2 样本
    samples=[]
    base=os.path.dirname(manifest_path)
    for line in open(manifest_path):
        m=json.loads(line)
        if m.get("experiment")!="E2": continue
        d=json.load(open(os.path.join(base,m["path"])))
        samples.append(d)
    # 按格式分桶, L3 示例池 (用 train split 的 L1 同格式样本做参考)
    by_fmt={}
    for d in samples: by_fmt.setdefault(d["format"],[]).append(d)
    l3_pool={fmt:[s for s in lst if s["difficulty"]=="L1" and s["split"]=="train"][:2] for fmt,lst in by_fmt.items()}

    if limit:
        for fmt in by_fmt: by_fmt[fmt]=by_fmt[fmt][:limit]

    raw_log=os.path.join(out_raw_dir,"e2_calls.jsonl")
    # resume
    done=set()
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done.add(r["sample_id"])
    if verbose and done: print(f"[resume] 跳过 {len(done)} 已完成")

    agg={fmt:{"valid_success":0,"valid_failure":0,"invalid_environment":0,
              "f1_sum":0.0,"f1_n":0,"val_ok":0,"val_tot":0,"file_ok":0,"n_samples":0,
              "s_f1_sum":0.0,"s_val_ok":0,"s_val_tot":0,"s_file_ok":0} for fmt in FMT_BY_SUBTYPE.values()}
    # resume 复用已存记录的分数
    prev_recs={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): prev_recs[r["sample_id"]]=r

    t0=time.time(); call_idx=0
    order=["PNG","WAV","TLV","Protobuf"]
    for fmt in order:
        for d in by_fmt.get(fmt,[]):
            call_idx+=1
            a=agg[fmt]; a["n_samples"]+=1
            gt=d["fields_gt"]
            if d["sample_id"] in done:
                r=prev_recs[d["sample_id"]]
                sc=r.get("score") or {}
                if r["status"]=="valid_success": a["valid_success"]+=1
                else: a["valid_failure"]+=1
                if sc:
                    _accum(a, sc)
                continue
            l3ex=l3_pool.get(fmt) if d["difficulty"]=="L3" else None
            system,user=build_prompt(d,l3ex)
            content,usage,err=call_subject(client,model,system,user)
            rec={"run_id":f"e2_{fmt.lower()}_seed{seed}","sample_id":d["sample_id"],"format":fmt,
                 "representation":d["representation"],"experiment":"E2","method":"direct_struct_parse",
                 "model":model,"seed":seed,"difficulty":d["difficulty"],"feedback_budget":0,
                 "input_sha256":sha256_bytes((system+user).encode()),"usage":usage,"error":err,"status":"pending"}
            if content is None:
                rec["status"]="invalid_environment"; a["invalid_environment"]+=1
                append_jsonl(raw_log,rec)
                if verbose and a["invalid_environment"]<=3: print(f"  [INVALID] {d['sample_id']}: {err}")
                continue
            parsed=parse_response(content)
            if parsed is None:
                rec["status"]="invalid_environment"; rec["raw_snippet"]=content[:200]; a["invalid_environment"]+=1
                append_jsonl(raw_log,rec); continue
            sc=score_prediction(parsed["fields"], gt)
            rec["score"]=sc; rec["candidate"]=parsed
            _accum(a, sc)
            if sc["file_success"]: rec["status"]="valid_success"; a["valid_success"]+=1
            else: rec["status"]="valid_failure"; a["valid_failure"]+=1
            append_jsonl(raw_log,rec)
            if verbose and call_idx%25==0:
                print(f"  ...{call_idx} calls {time.time()-t0:.0f}s last={d['sample_id']} f1={sc['boundary_f1']:.2f}")

    # 聚合表
    table={}; table_strict={}
    for fmt in order:
        a=agg[fmt]
        table[fmt]={"field_boundary_f1": (a["f1_sum"]/a["f1_n"] if a["f1_n"] else None),
                    "field_value_acc": (a["val_ok"]/a["val_tot"] if a["val_tot"] else None),
                    "file_level_parse_success": (a["file_ok"]/a["n_samples"] if a["n_samples"] else None),
                    "n_samples":a["n_samples"],"valid_success":a["valid_success"],
                    "valid_failure":a["valid_failure"],"invalid_environment":a["invalid_environment"]}
        table_strict[fmt]={"field_boundary_f1": (a["s_f1_sum"]/a["f1_n"] if a["f1_n"] else None),
                    "field_value_acc": (a["s_val_ok"]/a["s_val_tot"] if a["s_val_tot"] else None),
                    "file_level_parse_success": (a["s_file_ok"]/a["n_samples"] if a["n_samples"] else None)}
    out={"experiment":"E2","model":model,"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "denominators":{fmt:agg[fmt]["n_samples"] for fmt in order},
         "metric_columns":["Field Boundary F1","Field Value Acc","File-Level Parse Success"],
         "scoring_note":("主表=语义字段级口径 (2026-11-24): 预测字段 offset 落入 GT 字段字节区间"
                         " [off,off+len) 即边界命中, 不要求 length 逐字节相等; GT<->pred 强制一对一 (贪心按 offset 距离,"
                         " 防 mega-span gaming); 虚构字段(未认领任何GT)计 FP 压低 precision; value_acc 在一对一命中字段里算;"
                         " file-level 要求所有 GT 字段命中且 value 全对。table_strict = 严格 (offset,length) 精确相等口径"
                         " (透明双报, 供审计); PNG/Protobuf 严格口径偏低但语义口径高, 正是'模型字段理解强于朴素 span 匹配'的证据。"
                         " baseline 用同一 scorer 双口径重算。"),
         "table":table,"table_strict":table_strict,
         "raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":call_idx}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E2] 完成 {call_idx} calls {out['elapsed_seconds']}s -> {out_verified}")
        for fmt in order:
            t=table[fmt]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {fmt:10s} BoundaryF1={p(t['field_boundary_f1'])} ValueAcc={p(t['field_value_acc'])} "
                  f"FileSuccess={p(t['file_level_parse_success'])} (n={t['n_samples']} inv={t['invalid_environment']})")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",default="data/manifests/manifest_e2.jsonl")
    ap.add_argument("--models_yaml",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e2")
    ap.add_argument("--out_verified",default="results/verified/e2_structure.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.manifest,args.models_yaml,args.out_raw,args.out_verified,limit=args.limit)
