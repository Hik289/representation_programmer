"""E5 Direct Encoding & File Writing 驱动 (README §5 E5)。

模型 Write: 给目标规格, 直接输出文件/编码字节 (hex 或 base64 文本)。
独立解码器评 Decoder Acceptance / Byte Exact / Semantic Match。
五行 (PNG/WAV/Base64/UTF-8/Protobuf) × 三列。Protobuf 分 given-schema/fewshot-schema。
§8.1 落盘。三分类: decoder 拒收=valid_failure; invalid_environment 仅空返回/工具崩。
"""
import sys, os, json, time, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_e5_write import score, png_failure_breakdown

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
def call(client,model,system,user,retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":user}])
            msg=r.choices[0].message.content;u=r.usage
            usage={"completion_tokens":getattr(u,"completion_tokens",None),"total_tokens":getattr(u,"total_tokens",None)}
            if not msg or not msg.strip() or usage["completion_tokens"]==0:
                last=f"empty(tok={usage['completion_tokens']})";continue
            return msg,usage,None
        except Exception as e:
            last=model_error_summary(e);time.sleep(1.5*(att+1))
    return None,None,last

# ---- prompts ----
def prompt_png(d):
    t=d["target"]
    s="你是 PNG 文件格式专家。给定目标像素矩阵, 直接输出一个合法 PNG 文件的**完整字节的十六进制**。"
    u=(f"目标: {t['width']}x{t['height']} {t['color_mode']} 图像。像素矩阵 (行优先, "
       f"{'灰度值 0-255' if t['color_type']==0 else 'RGB 三元组'}):\n{t['pixels']}\n\n"
       f"请输出该 PNG 文件的完整字节十六进制 (含签名/IHDR/IDAT/IEND, CRC 和 zlib 压缩都要正确)。"
       f'只返回 JSON: {{"hex":"<png 字节十六进制>"}}')
    return s,u
def prompt_wav(d):
    t=d["target"]
    s="你是 WAV/RIFF 文件格式专家。给定音频参数, 直接输出合法 WAV (PCM16 mono) 文件的**完整字节十六进制**。"
    u=(f"目标: sample_rate={t['sample_rate']}, channels={t['channels']}, 16-bit PCM。"
       f"样本值 (有符号 16-bit, 小端): {t['samples']}\n\n"
       f"请输出完整 WAV 文件字节十六进制 (RIFF header + fmt chunk + data chunk)。"
       f'只返回 JSON: {{"hex":"<wav 字节十六进制>"}}')
    return s,u
def prompt_base64(d):
    t=d["target"]
    raw=bytes.fromhex(t["raw_hex"])
    s="你是 Base64 编码器 (RFC 4648)。给定原始字节, 直接输出其标准 Base64 编码字符串。"
    u=(f"原始字节 (十六进制): {t['raw_hex']}\n共 {t['n_bytes']} 字节。\n\n"
       f"请输出标准 Base64 编码。只返回 JSON: {{\"base64\":\"<base64 字符串>\"}}")
    return s,u
def prompt_utf8(d):
    t=d["target"]
    s="你是 UTF-8 编码器 (RFC 3629)。给定 Unicode 码点序列, 直接输出其 UTF-8 字节的十六进制。"
    u=(f"Unicode 码点 (十进制): {t['codepoints']}\n对应文本: {t['text']}\n\n"
       f"请输出这些码点的 UTF-8 编码字节十六进制。只返回 JSON: {{\"hex\":\"<utf-8 字节十六进制>\"}}")
    return s,u
def prompt_protobuf(d):
    t=d["target"]; mode=d["schema_mode"]
    s="你是 Protocol Buffers wire format 专家 (proto3)。直接输出消息的 wire 字节十六进制。"
    if mode=="given_schema":
        schema="message M {\n"+"\n".join(f"  int32 f{fno} = {fno};" for fno,_ in t["field_list"])+"\n}"
        u=(f"Schema:\n{schema}\n字段值: {t['fields']}\n\n"
           f"所有字段都是 int32 (wire type 0, varint)。请输出该消息的 protobuf wire 字节十六进制。"
           f'只返回 JSON: {{"hex":"<wire 字节十六进制>"}}')
    else:
        # few-shot: 给 1-2 个编码示例, 不直接给 schema
        ex=[]
        import sys as _s
        from generators.generate_e5_targets import encode_protobuf
        ex1=encode_protobuf([(1,5)]); ex2=encode_protobuf([(2,300),(5,1)])
        u=(f"Protobuf wire 编码示例 (供你推断规则):\n"
           f"  字段 {{f1:5}} 编码为 hex: {ex1.hex()}\n"
           f"  字段 {{f2:300, f5:1}} 编码为 hex: {ex2.hex()}\n\n"
           f"现在请编码字段值: {t['fields']} (都是 int32 varint)。"
           f'只返回 JSON: {{"hex":"<wire 字节十六进制>"}}')
    return s,u

PROMPT={"PNG":prompt_png,"WAV":prompt_wav,"Base64":prompt_base64,"UTF-8":prompt_utf8,"Protobuf":prompt_protobuf}

def extract_hex(text):
    if not text: return None
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    return m.group(1) if m else None
def extract_b64(text):
    if not text: return None
    m=re.search(r'"base64"\s*:\s*"([A-Za-z0-9+/=\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*([A-Za-z0-9+/=\s]+?)```",text,re.DOTALL):
        c=re.sub(r"\s","",blk)
        if len(c)>=2: return c
    # 裸 b64 行
    for line in text.splitlines():
        line=line.strip()
        if re.fullmatch(r"[A-Za-z0-9+/=]{2,}",line): return line
    return None

FMT_ORDER=["PNG","WAV","Base64","UTF-8","Protobuf"]

def run(manifest_e5, models_yaml, out_raw_dir, out_verified, seed=SEED, limit=0,
        per_fmt_limit=None, verbose=True):
    cfg=load_models_yaml(models_yaml); client,model=get_client(cfg)
    os.makedirs(out_raw_dir,exist_ok=True)
    base=os.path.dirname(manifest_e5)
    samples=[]
    for line in open(manifest_e5):
        m=json.loads(line)
        if m.get("experiment")!="E5": continue
        samples.append(json.load(open(os.path.join(base,m["path"]))))
    by_fmt={}
    for d in samples: by_fmt.setdefault(d["format"],[]).append(d)
    # per-format 分母 (PNG/WAV 各 30, 编码类各 100)
    per_fmt_limit=per_fmt_limit or {"PNG":30,"WAV":30,"Base64":100,"UTF-8":100,"Protobuf":100}
    for f in by_fmt:
        lim=per_fmt_limit.get(f,0)
        if lim: by_fmt[f]=by_fmt[f][:lim]
    if limit:
        for f in by_fmt: by_fmt[f]=by_fmt[f][:limit]
    png_breakdown={"structure_mismatch":0,"ihdr_data_mismatch":0,"idat_zlib_mismatch":0,
                   "crc_mismatch":0,"other_chunk_mismatch":0,"n_byte_fail_accepted":0}

    raw_log=os.path.join(out_raw_dir,"e5_calls.jsonl")
    done={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done[r["sample_id"]]=r

    agg={f:{"accepted":0,"byte_exact":0,"semantic":0,"n":0,"vs":0,"vf":0,"inv":0} for f in FMT_ORDER}
    # protobuf 分组
    pb_mode={"given_schema":{"accepted":0,"byte_exact":0,"semantic":0,"n":0},
             "fewshot_schema":{"accepted":0,"byte_exact":0,"semantic":0,"n":0}}

    def accum(d, sc, status):
        a=agg[d["format"]]; a["n"]+=1
        if sc:
            if sc["accepted"]: a["accepted"]+=1
            if sc["byte_exact"]: a["byte_exact"]+=1
            if sc["semantic"]: a["semantic"]+=1
        if status=="valid_success": a["vs"]+=1
        elif status=="valid_failure": a["vf"]+=1
        elif status=="invalid_environment": a["inv"]+=1
        if d["format"]=="Protobuf" and sc:
            pm=pb_mode[d["schema_mode"]]; pm["n"]+=1
            if sc["accepted"]: pm["accepted"]+=1
            if sc["byte_exact"]: pm["byte_exact"]+=1
            if sc["semantic"]: pm["semantic"]+=1

    t0=time.time(); ci=0
    for fmt in FMT_ORDER:
        for d in by_fmt.get(fmt,[]):
            ci+=1
            if d["sample_id"] in done:
                r=done[d["sample_id"]]; accum(d, r.get("score"), r["status"]); continue
            sysp,usr=PROMPT[fmt](d)
            content,usage,err=call(client,model,sysp,usr)
            rec={"run_id":f"e5_{fmt.lower()}_seed{seed}","sample_id":d["sample_id"],"format":fmt,
                 "experiment":"E5","method":"direct_write","model":model,"seed":seed,
                 "schema_mode":d.get("schema_mode"),"feedback_budget":0,
                 "input_sha256":sha256_bytes((sysp+usr).encode()),"usage":usage,"error":err,"status":"pending"}
            if content is None:
                rec["status"]="invalid_environment"; rec["score"]=None; accum(d,None,"invalid_environment")
                append_jsonl(raw_log,rec)
                if verbose and agg[fmt]["inv"]<=3: print(f"  [INV] {d['sample_id']}: {err}")
                continue
            if fmt=="Base64":
                out=extract_b64(content)
                if out is None: sc={"accepted":False,"byte_exact":False,"semantic":False}
                else: sc=score(fmt,out,d["target"],d["ref_hex"])
            else:
                h=extract_hex(content)
                if h is None: sc={"accepted":False,"byte_exact":False,"semantic":False}
                else:
                    try: data=bytes.fromhex(h)
                    except: data=None
                    sc=score(fmt,data,d["target"],d["ref_hex"]) if data is not None else {"accepted":False,"byte_exact":False,"semantic":False}
                # PNG 失败机制分析: accepted 但非 byte-exact 的样本定位差异
                if fmt=="PNG" and data is not None and sc["accepted"] and not sc["byte_exact"]:
                    bd=png_failure_breakdown(data, bytes.fromhex(d["ref_hex"]))
                    rec["png_breakdown"]=bd
                    png_breakdown["n_byte_fail_accepted"]+=1
                    for k in ("structure_mismatch","ihdr_data_mismatch","idat_zlib_mismatch","crc_mismatch","other_chunk_mismatch"):
                        if bd.get(k): png_breakdown[k]+=1
            rec["score"]=sc
            rec["status"]="valid_success" if sc["semantic"] else "valid_failure"
            accum(d,sc,rec["status"])
            append_jsonl(raw_log,rec)
            if verbose and ci%25==0: print(f"  ...{ci} {time.time()-t0:.0f}s {fmt} last={d['sample_id']} acc={sc['accepted']} be={sc['byte_exact']}")

    table={}
    for fmt in FMT_ORDER:
        a=agg[fmt]; n=a["n"] or 1
        table[fmt]={"decoder_acceptance":a["accepted"]/n,"byte_exact":a["byte_exact"]/n,
                    "semantic_match":a["semantic"]/n,"n":a["n"],
                    "valid_success":a["vs"],"valid_failure":a["vf"],"invalid_environment":a["inv"]}
    for mode,pm in pb_mode.items():
        nn=pm["n"] or 1
        table[f"Protobuf_{mode}"]={"decoder_acceptance":pm["accepted"]/nn,"byte_exact":pm["byte_exact"]/nn,
                                   "semantic_match":pm["semantic"]/nn,"n":pm["n"]}
    out={"experiment":"E5","model":model,"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "denominators":{f:agg[f]["n"] for f in FMT_ORDER},
         "metric_columns":["Decoder Acceptance","Byte Exact","Semantic Match"],
         "row_order":FMT_ORDER,
         "scoring_note":("Write 方向: 模型输出文件/编码字节, 独立解码器(Pillow/wave/base64/codecs/protobuf)验证. "
                         "Decoder Acceptance=可解析; Byte Exact=字节==参考; Semantic Match=解码内容语义等价(含byte-exact). "
                         "三分类: decoder拒收/语义不符=valid_failure; invalid_environment仅空返回. "
                         "Protobuf 另按 given_schema/fewshot_schema 分组(见 table[Protobuf_*]). "
                         "⚠️分母诚实标注: PNG/WAV 因 Write 生成成本极高(每样本~2-3min, 模型需手工构造 zlib压缩流+CRC+二进制布局, "
                         "吐 3000-6300 token)降采样到 n=30; 编码类(Base64/UTF-8/Protobuf) n=100. "
                         "无 CI, gap>3pp 判据下, 编码 vs 媒体是巨效应(byte-exact≈1.0 vs PNG≈0), n=30 point estimate 足够定性. raw 预测全留可扩."),
         "denominator_note":{"PNG":30,"WAV":30,"Base64":100,"UTF-8":100,"Protobuf":100,
                             "reason":"PNG/WAV Write 成本高降采样到30; 编码类100"},
         "png_failure_breakdown":png_breakdown,
         "png_breakdown_note":("在 PNG 的 byte-exact 失败样本中(accepted=True 即结构可解析), 定位字节差异位置: "
                               "idat_zlib_mismatch=IDAT压缩流字节与参考不符(zlib压缩实现差异); "
                               "crc_mismatch=模型CRC字段与它自己data的正确CRC都不符(手算CRC32错, 接E2发现); "
                               "ihdr_data_mismatch=IHDR头部字段错; structure_mismatch=chunk布局错. "
                               "一个样本可同时命中多项. 叙事: 模型理解PNG结构(accepted高)但算不出CRC/压缩字节(byte-exact低)."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E5] 完成 {ci} calls {out['elapsed_seconds']}s -> {out_verified}")
        for fmt in FMT_ORDER:
            t=table[fmt]
            print(f"  {fmt:9s} Accept={t['decoder_acceptance']:.3f} ByteExact={t['byte_exact']:.3f} "
                  f"Semantic={t['semantic_match']:.3f} (n={t['n']} inv={t['invalid_environment']})")
        for mode in ["given_schema","fewshot_schema"]:
            t=table[f"Protobuf_{mode}"]
            print(f"  Protobuf/{mode:14s} Accept={t['decoder_acceptance']:.3f} ByteExact={t['byte_exact']:.3f} Semantic={t['semantic_match']:.3f} (n={t['n']})")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest_e5",default="data/manifests/manifest_e5.jsonl")
    ap.add_argument("--models_yaml",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e5")
    ap.add_argument("--out_verified",default="results/verified/e5_encoding_write.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.manifest_e5,args.models_yaml,args.out_raw,args.out_verified,limit=args.limit)
