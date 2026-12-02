# REPRODUCIBILITY NOTE (2026-11-28): this file seeds an RNG with Python built-in hash().
#   line ~110: random.Random(seed*7000 + hash(tid)%10000 + vi) — affects variants vi>0 (TLV: 192/216 samples in manifest.jsonl).
#   hash() of str/tuple depends on PYTHONHASHSEED (randomized per process), so re-running this code in a new
#   process does NOT reproduce the published inputs. The data used in the paper are the frozen files listed in
#   data/manifests/*.jsonl (with SHA-256); those are authoritative. Code intentionally NOT changed, so that it stays
#   the exact code that produced the published results. For NEW experiments, derive seeds from
#   SHA-256 (e.g. int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')).
#   See results/verified/reproducibility_audit_20261128.md.
"""原始二进制数据生成器 (README §2.1 Raw Binary, §2.3 步骤3)。

E1 的 "Binary Task Acc" 需要字节表示承载任务语义 (README §2.2:
"Raw Binary/Encoding 通过结构化记录承载相同输入输出或程序指令")。

本生成器产出两类:
  (A) TLV 程序记录 (custom TLV): 把一个微任务的 task_id + I/O 示例编码为自定义 TLV 字节流。
      模型读 hex, 需推断任务家族 + 对隐藏输入预测输出。独立解析器是真值。
  (B) 真实格式文件: 最小合法 PNG (棋盘/单色) + WAV (正弦/静音), 用于 E2 结构理解 (这里也生成,
      存清单, E1 不直接用其做 behavior, 但纳入 binary 来源总表的真实文件)。

TLV 格式 (自定义, big-endian):
  MAGIC(4) = b"RPTL"
  VERSION(1) = 1
  TASK_TAG(1) : 任务家族编码 (0=unary,1=binary,2=array,3=nullary) —— 仅家族, 不泄漏具体任务
  N_EXAMPLES(1)
  然后 N 条记录, 每条:  TYPE(1=example) LEN(2) PAYLOAD
      PAYLOAD = N_IN(1) [in_i as int32 be]*  N_OUT(1) [out as int32 be]
  每个 int32 big-endian signed。
解析器见 validators/validate_binary.py。
"""
import sys, os, struct, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.task_library import build_task_library, run_oracle
from common.sha_util import sha256_bytes, sha256_json_canonical, atomic_write_json, append_jsonl

SEED = 20261123
MAGIC = b"RPTL"
FAM_TAG = {"unary":0, "binary":1, "array":2, "nullary":3}
TAG_FAM = {v:k for k,v in FAM_TAG.items()}


def _enc_i32(v):
    return struct.pack(">i", v)

def encode_tlv_record(task_id, family, examples):
    """把若干 (input,output) 示例编码为 TLV 字节流。input 是 list[int]。"""
    out = bytearray()
    out += MAGIC
    out += bytes([1])                 # version
    out += bytes([FAM_TAG[family]])   # task tag (仅家族)
    out += bytes([len(examples)])
    for ex in examples:
        inp = ex["input"]; o = ex["output"]
        payload = bytearray()
        payload += bytes([len(inp)])
        for v in inp:
            payload += _enc_i32(v)
        payload += bytes([1])
        payload += _enc_i32(o)
        out += bytes([1])                       # TYPE=example
        out += struct.pack(">H", len(payload))  # LEN(2)
        out += bytes(payload)
    return bytes(out)


def make_png_checkerboard(path, size=4):
    """最小合法 PNG (无依赖, 手写 chunk)。灰度 1-bit 棋盘。"""
    import zlib
    w=h=size
    # 8-bit 灰度, 每行前置 filter byte 0
    raw=bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.append(0 if (x+y)%2==0 else 255)
    def chunk(typ,data):
        c=typ+data
        return struct.pack(">I",len(data))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    sig=b"\x89PNG\r\n\x1a\n"
    ihdr=struct.pack(">IIBBBBB",w,h,8,0,0,0,0)  # 8bit grayscale
    idat=zlib.compress(bytes(raw))
    png=sig+chunk(b"IHDR",ihdr)+chunk(b"IDAT",idat)+chunk(b"IEND",b"")
    with open(path,"wb") as f: f.write(png)
    return {"w":w,"h":h,"bit_depth":8,"color_type":0}

def make_wav_sine(path, freq=440, rate=8000, dur=0.01):
    """最小合法 WAV (PCM16 mono), 用 stdlib wave。"""
    import wave, math
    n=int(rate*dur)
    with wave.open(path,"wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        frames=bytearray()
        for i in range(n):
            v=int(3000*math.sin(2*math.pi*freq*i/rate))
            frames+=struct.pack("<h",v)
        wf.writeframes(bytes(frames))
    return {"rate":rate,"n_frames":n,"freq":freq,"sampwidth":2,"channels":1}


def generate(out_dir, manifest_path, seed=SEED, n_real=4, n_per_task=1, verbose=True):
    import random as _random
    lib = build_task_library(seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    manifest=[]
    count=0
    # (A) TLV 程序记录: 每个任务 n_per_task 个变体 (变体 = 嵌入不同的公开 I/O 示例集)。
    #     隐藏 oracle 固定 (来自 task_library.hidden_tests), 保证评测一致。
    # 为变体生成不同公开示例, 复用 task_library 的采样器逻辑: 用额外 rng 从输入域采样。
    from common import task_library as _tl
    for tid, spec in lib.items():
        fam=spec["family"]
        # 找到该任务的采样器与 oracle
        tdef = next(d for d in _tl._TASK_DEFS if d[0]==tid)
        sampler = tdef[3]; fn = tdef[6]
        for vi in range(n_per_task):
            if vi == 0:
                pub = spec["public_examples"]  # 变体0 用标准公开示例
            else:
                rng = _random.Random(seed*7000 + hash(tid)%10000 + vi)
                pub = []
                seen=set()
                guard=0
                while len(pub) < len(spec["public_examples"]) and guard < 300:
                    guard+=1
                    inp = sampler(rng)
                    key=repr(inp)
                    if key in seen: continue
                    seen.add(key)
                    out_v = fn(inp)
                    pub.append({"input": list(inp[0]) if fam=="array" else list(inp), "output": out_v})
            tlv = encode_tlv_record(tid, fam, pub)
            sha = sha256_bytes(tlv)
            hexs = tlv.hex()
            sid = f"binary_tlv_{tid}_{vi:03d}"
            sample = {
                "sample_id": sid,
                "task_id": tid, "family": fam, "representation": "binary",
                "subtype": "tlv_program_record", "display_encoding": "hex",
                "hex": hexs, "n_bytes": len(tlv),
                "public_examples": pub,
                "hidden_oracle": [{"input":ht["input"],"output":ht["output"]} for ht in spec["hidden_tests"]],
                "difficulty": "L1", "split": spec["split"], "seed": seed, "sha256": sha,
            }
            fpath=os.path.join(out_dir, f"{sid}.json")
            atomic_write_json(fpath, sample)
            manifest.append({"sample_id":sid,"task_id":tid,"representation":"binary",
                             "subtype":"tlv_program_record","family":fam,"difficulty":"L1",
                             "split":spec["split"],"path":os.path.relpath(fpath,os.path.dirname(manifest_path)),
                             "sha256":sha})
            count+=1
    # (B) 真实 PNG/WAV 文件 (结构来源, 存字节 + 元数据)
    bindir=os.path.join(out_dir,"files"); os.makedirs(bindir, exist_ok=True)
    for i in range(n_real):
        pth=os.path.join(bindir,f"png_{i:03d}.png")
        meta=make_png_checkerboard(pth, size=4+i)
        from common.sha_util import sha256_file
        sha=sha256_file(pth)
        rec={"sample_id":f"binary_png_{i:03d}","representation":"binary","subtype":"png_file",
             "task_id":None,"family":"structure","meta":meta,"path_bin":os.path.relpath(pth,os.path.dirname(manifest_path)),
             "difficulty":"L1","split":"train","seed":seed,"sha256":sha}
        fpath=os.path.join(out_dir,f"binary_png_{i:03d}.json"); atomic_write_json(fpath,rec)
        manifest.append({"sample_id":rec["sample_id"],"task_id":None,"representation":"binary",
                         "subtype":"png_file","family":"structure","difficulty":"L1","split":"train",
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sha})
        count+=1
    for i in range(n_real):
        pth=os.path.join(bindir,f"wav_{i:03d}.wav")
        meta=make_wav_sine(pth, freq=220*(i+1))
        from common.sha_util import sha256_file
        sha=sha256_file(pth)
        rec={"sample_id":f"binary_wav_{i:03d}","representation":"binary","subtype":"wav_file",
             "task_id":None,"family":"structure","meta":meta,"path_bin":os.path.relpath(pth,os.path.dirname(manifest_path)),
             "difficulty":"L1","split":"train","seed":seed,"sha256":sha}
        fpath=os.path.join(out_dir,f"binary_wav_{i:03d}.json"); atomic_write_json(fpath,rec)
        manifest.append({"sample_id":rec["sample_id"],"task_id":None,"representation":"binary",
                         "subtype":"wav_file","family":"structure","difficulty":"L1","split":"train",
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sha})
        count+=1
    for m in manifest: append_jsonl(manifest_path, m)
    if verbose:
        print(f"[binary] 生成 {count} 个样本 (TLV {len(lib)} + PNG {n_real} + WAV {n_real}) -> {out_dir}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/raw_binary")
    ap.add_argument("--manifest",default="data/manifests/manifest.jsonl")
    ap.add_argument("--n_per_task",type=int,default=1)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_per_task=args.n_per_task)
