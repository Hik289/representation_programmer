# REPRODUCIBILITY NOTE (2026-11-28): this file seeds an RNG with Python built-in hash().
#   line ~37: random.Random(seed*9000 + hash(tid)%10000 + vi) — affects variants vi>0 (base64: 96/120 samples in manifest.jsonl).
#   hash() of str/tuple depends on PYTHONHASHSEED (randomized per process), so re-running this code in a new
#   process does NOT reproduce the published inputs. The data used in the paper are the frozen files listed in
#   data/manifests/*.jsonl (with SHA-256); those are authoritative. Code intentionally NOT changed, so that it stays
#   the exact code that produced the published results. For NEW experiments, derive seeds from
#   SHA-256 (e.g. int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')).
#   See results/verified/reproducibility_audit_20261128.md.
"""编码数据生成器 (README §2.1 Base64/UTF-8/Protobuf, §2.3 步骤5)。

E1 的 "Encoding Acc" 需要编码字节承载任务语义。做法同 binary:
把微任务的 task_id(家族) + I/O 示例序列化为 JSON, 再 Base64 编码 (encoding 承载程序)。
模型读 base64 字符串 -> 需 decode 并推断任务 + 预测隐藏输入输出。

同时生成纯编码 oracle 对 (原文<->编码), 用于 E2/E5 的解析正确性真值:
  - Base64: 随机字节/短文本 -> b64 (RFC 4648)
  - UTF-8: 码点序列 -> utf-8 bytes (RFC 3629)
  - Protobuf: 简单 schema (varint 字段) 手工 wire 编码 -> 字段真值

E1 主用 (A) base64-carried program records。
"""
import sys, os, json, base64, random, struct
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.task_library import build_task_library
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED = 20261123


def generate(out_dir, manifest_path, seed=SEED, n_pure=6, n_per_task=1, verbose=True):
    lib = build_task_library(seed=seed)
    from common import task_library as _tl
    os.makedirs(out_dir, exist_ok=True)
    manifest=[]
    count=0
    # (A) base64 承载的程序记录: 每任务 n_per_task 个变体 (嵌入不同公开示例)
    for tid, spec in lib.items():
        fam=spec["family"]
        tdef = next(d for d in _tl._TASK_DEFS if d[0]==tid)
        sampler = tdef[3]; fn = tdef[6]
        for vi in range(n_per_task):
            if vi == 0:
                pub = spec["public_examples"]
            else:
                rng = random.Random(seed*9000 + hash(tid)%10000 + vi)
                pub=[]; seen=set(); guard=0
                while len(pub) < len(spec["public_examples"]) and guard < 300:
                    guard+=1
                    inp=sampler(rng); key=repr(inp)
                    if key in seen: continue
                    seen.add(key); out_v=fn(inp)
                    pub.append({"input": list(inp[0]) if fam=="array" else list(inp), "output": out_v})
            payload = {"family": fam, "examples": [{"in":ex["input"],"out":ex["output"]} for ex in pub]}
            raw = json.dumps(payload, separators=(",",":")).encode("utf-8")
            b64 = base64.b64encode(raw).decode("ascii")
            sha = sha256_bytes(b64.encode("ascii"))
            sid = f"encoding_b64_{tid}_{vi:03d}"
            sample={
                "sample_id": sid, "task_id": tid, "family": fam, "representation": "encoding",
                "subtype": "base64_program_record", "display_encoding": "base64",
                "base64": b64, "n_chars": len(b64),
                "public_examples": pub,
                "hidden_oracle": [{"input":ht["input"],"output":ht["output"]} for ht in spec["hidden_tests"]],
                "difficulty": "L1", "split": spec["split"], "seed": seed, "sha256": sha,
            }
            fpath=os.path.join(out_dir,f"{sid}.json"); atomic_write_json(fpath,sample)
            manifest.append({"sample_id":sid,"task_id":tid,"representation":"encoding",
                             "subtype":"base64_program_record","family":fam,"difficulty":"L1",
                             "split":spec["split"],"path":os.path.relpath(fpath,os.path.dirname(manifest_path)),
                             "sha256":sha})
            count+=1
    # (B) 纯编码 oracle 对 (结构真值, 供 E2/E5; E1 也可计入 encoding 来源)
    rng=random.Random(seed+777)
    puredir=os.path.join(out_dir,"pure"); os.makedirs(puredir,exist_ok=True)
    for i in range(n_pure):
        # base64 对
        nbytes=rng.randint(1,16)
        rawb=bytes(rng.randint(0,255) for _ in range(nbytes))
        b64=base64.b64encode(rawb).decode("ascii")
        rec={"sample_id":f"encoding_pure_b64_{i:03d}","representation":"encoding","subtype":"base64_pair",
             "task_id":None,"family":"encoding_pair","raw_hex":rawb.hex(),"base64":b64,
             "difficulty":"L1","split":"train","seed":seed,"sha256":sha256_bytes(b64.encode())}
        fpath=os.path.join(puredir,f"{rec['sample_id']}.json"); atomic_write_json(fpath,rec)
        manifest.append({"sample_id":rec["sample_id"],"task_id":None,"representation":"encoding",
                         "subtype":"base64_pair","family":"encoding_pair","difficulty":"L1","split":"train",
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":rec["sha256"]})
        count+=1
    for i in range(n_pure):
        # utf-8 对: 随机码点 (含多字节)
        cps=[rng.choice([rng.randint(0x20,0x7e), rng.randint(0xa1,0x24f), rng.randint(0x4e00,0x4eff)]) for _ in range(rng.randint(1,6))]
        s="".join(chr(c) for c in cps)
        ub=s.encode("utf-8")
        rec={"sample_id":f"encoding_pure_utf8_{i:03d}","representation":"encoding","subtype":"utf8_pair",
             "task_id":None,"family":"encoding_pair","codepoints":cps,"utf8_hex":ub.hex(),
             "difficulty":"L1","split":"train","seed":seed,"sha256":sha256_bytes(ub)}
        fpath=os.path.join(puredir,f"{rec['sample_id']}.json"); atomic_write_json(fpath,rec)
        manifest.append({"sample_id":rec["sample_id"],"task_id":None,"representation":"encoding",
                         "subtype":"utf8_pair","family":"encoding_pair","difficulty":"L1","split":"train",
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":rec["sha256"]})
        count+=1
    for i in range(n_pure):
        # protobuf 简版: 字段1 varint, 字段2 varint (wire type 0)
        f1=rng.randint(0,300); f2=rng.randint(0,300)
        def varint(n):
            out=bytearray()
            while True:
                b=n&0x7f; n>>=7
                if n: out.append(b|0x80)
                else: out.append(b); break
            return bytes(out)
        wire=bytes([0x08])+varint(f1)+bytes([0x10])+varint(f2)  # field1 tag=0x08, field2 tag=0x10
        rec={"sample_id":f"encoding_pure_protobuf_{i:03d}","representation":"encoding","subtype":"protobuf_pair",
             "task_id":None,"family":"encoding_pair","schema":"msg{int32 f1=1; int32 f2=2;}",
             "fields":{"f1":f1,"f2":f2},"wire_hex":wire.hex(),
             "difficulty":"L1","split":"train","seed":seed,"sha256":sha256_bytes(wire)}
        fpath=os.path.join(puredir,f"{rec['sample_id']}.json"); atomic_write_json(fpath,rec)
        manifest.append({"sample_id":rec["sample_id"],"task_id":None,"representation":"encoding",
                         "subtype":"protobuf_pair","family":"encoding_pair","difficulty":"L1","split":"train",
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":rec["sha256"]})
        count+=1
    for m in manifest: append_jsonl(manifest_path, m)
    if verbose:
        print(f"[encoding] 生成 {count} 个样本 (b64-program {len(lib)} + pure {3*n_pure}) -> {out_dir}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/encodings")
    ap.add_argument("--manifest",default="data/manifests/manifest.jsonl")
    ap.add_argument("--n_per_task",type=int,default=1)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_per_task=args.n_per_task)
