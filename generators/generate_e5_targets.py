"""E5 Write 目标生成器 (README §5 E5)。

为每种格式生成**目标规格** + **参考字节** (reference bytes, 用独立编码器产生):
  - PNG: 目标像素矩阵 (小尺寸灰度/RGB) -> 参考 PNG 字节 (我们的 PNG 编码器)
  - WAV: 目标音频参数 (rate/channels/样本) -> 参考 WAV 字节
  - Base64: 目标原文 (字节/文本) -> 参考 base64 字符串
  - UTF-8: 目标码点序列 -> 参考 utf-8 字节
  - Protobuf: 目标字段 {f_i: val} -> 参考 wire bytes (given-schema / few-shot-schema 两组)

模型任务 (Write): 看目标规格, 直接输出文件/编码字节 (hex 或 base64 文本)。
独立解码器验证: Decoder Acceptance (可解析) / Byte Exact (== 参考字节) / Semantic Match (内容等价)。

seed=20261123。参考字节 SHA-256 冻结。
"""
import sys, os, json, struct, zlib, math, random, base64
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED = 20261123

# ---------- PNG 参考编码器 (与 E2 一致) ----------
def encode_png(pixels, w, h, color_type=0):
    ch={0:1,2:3}[color_type]
    raw=bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            px=pixels[y][x]
            if color_type==0: raw.append(px & 0xff)
            else:
                for c in range(3): raw.append(px[c] & 0xff)
    def chunk(typ,data):
        body=typ+data
        return struct.pack(">I",len(data))+body+struct.pack(">I",zlib.crc32(body)&0xffffffff)
    sig=b"\x89PNG\r\n\x1a\n"
    ihdr=struct.pack(">IIBBBBB",w,h,8,color_type,0,0,0)
    idat=zlib.compress(bytes(raw))
    return sig+chunk(b"IHDR",ihdr)+chunk(b"IDAT",idat)+chunk(b"IEND",b"")

def encode_wav(samples, rate, channels=1, sampwidth=2):
    bits=sampwidth*8; byte_rate=rate*channels*sampwidth; block=channels*sampwidth
    frames=bytearray()
    for s in samples:
        for c in range(channels): frames+=struct.pack("<h", int(s)&0xffff if False else int(s))
    data_size=len(frames); riff_size=4+(8+16)+(8+data_size)
    out=bytearray()
    out+=b"RIFF"+struct.pack("<I",riff_size)+b"WAVE"
    out+=b"fmt "+struct.pack("<I",16)+struct.pack("<HHIIHH",1,channels,rate,byte_rate,block,bits)
    out+=b"data"+struct.pack("<I",data_size)+frames
    return bytes(out)

def _varint(n):
    out=bytearray()
    while True:
        b=n&0x7f; n>>=7
        if n: out.append(b|0x80)
        else: out.append(b); break
    return bytes(out)

def encode_protobuf(fields):
    out=bytearray()
    for fno,val in fields:
        out+=bytes([(fno<<3)|0]); out+=_varint(val)
    return bytes(out)


def generate(out_dir, manifest_path, seed=SEED, n_each=100, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    rng=random.Random(seed)
    manifest=[]; count=0
    def save(sample, fmt, subtype, split):
        nonlocal count
        sid=sample["sample_id"]
        fpath=os.path.join(out_dir,f"{sid}.json")
        atomic_write_json(fpath,sample)
        manifest.append({"sample_id":sid,"format":fmt,"subtype":subtype,"experiment":"E5",
                         "split":split,"path":os.path.relpath(fpath,os.path.dirname(manifest_path)),
                         "sha256":sample["ref_sha256"]})
        count+=1
    def split_for(i): return "dev" if i%5==0 else ("test" if i%5==1 else "train")

    # ---- PNG x n_each ----
    for i in range(n_each):
        w=rng.randint(2,6); h=rng.randint(2,6)
        ct=rng.choice([0,0,2])
        if ct==0:
            pixels=[[rng.choice([0,64,128,192,255]) for _ in range(w)] for _ in range(h)]
        else:
            pixels=[[(rng.randint(0,255),rng.randint(0,255),rng.randint(0,255)) for _ in range(w)] for _ in range(h)]
        ref=encode_png(pixels,w,h,ct)
        sample={"sample_id":f"e5_png_{i:03d}","format":"PNG","experiment":"E5",
                "target":{"width":w,"height":h,"color_type":ct,
                          "color_mode":("grayscale" if ct==0 else "RGB"),"pixels":pixels},
                "ref_hex":ref.hex(),"ref_sha256":sha256_bytes(ref),
                "split":split_for(i),"seed":seed}
        save(sample,"PNG","png_write",split_for(i))
    # ---- WAV x n_each ----
    for i in range(n_each):
        rate=rng.choice([8000,16000,22050]); ch=1; nfr=rng.randint(3,8)
        samples=[rng.randint(-5000,5000) for _ in range(nfr)]
        ref=encode_wav(samples,rate,ch)
        sample={"sample_id":f"e5_wav_{i:03d}","format":"WAV","experiment":"E5",
                "target":{"sample_rate":rate,"channels":ch,"sampwidth":2,"samples":samples},
                "ref_hex":ref.hex(),"ref_sha256":sha256_bytes(ref),
                "split":split_for(i),"seed":seed}
        save(sample,"WAV","wav_write",split_for(i))
    # ---- Base64 x n_each ----
    for i in range(n_each):
        nbytes=rng.randint(1,24)
        raw=bytes(rng.randint(0,255) for _ in range(nbytes))
        ref=base64.b64encode(raw)
        sample={"sample_id":f"e5_base64_{i:03d}","format":"Base64","experiment":"E5",
                "target":{"raw_hex":raw.hex(),"n_bytes":nbytes},
                "ref_b64":ref.decode("ascii"),"ref_hex":ref.hex(),"ref_sha256":sha256_bytes(ref),
                "split":split_for(i),"seed":seed}
        save(sample,"Base64","base64_write",split_for(i))
    # ---- UTF-8 x n_each ----
    for i in range(n_each):
        ncp=rng.randint(1,8)
        cps=[]
        for _ in range(ncp):
            r=rng.random()
            if r<0.5: cps.append(rng.randint(0x20,0x7e))       # ascii
            elif r<0.8: cps.append(rng.randint(0xa1,0x24f))    # latin ext
            else: cps.append(rng.randint(0x4e00,0x9fff))       # CJK
        s="".join(chr(c) for c in cps); ref=s.encode("utf-8")
        sample={"sample_id":f"e5_utf8_{i:03d}","format":"UTF-8","experiment":"E5",
                "target":{"codepoints":cps,"text":s},
                "ref_hex":ref.hex(),"ref_sha256":sha256_bytes(ref),
                "split":split_for(i),"seed":seed}
        save(sample,"UTF-8","utf8_write",split_for(i))
    # ---- Protobuf x n_each (半 given-schema, 半 few-shot-schema) ----
    for i in range(n_each):
        nf=rng.randint(1,4); used=set(); fields=[]
        for _ in range(nf):
            fno=rng.randint(1,8)
            while fno in used: fno=rng.randint(1,8)
            used.add(fno); fields.append((fno,rng.randint(0,100000)))
        fields.sort()
        ref=encode_protobuf(fields)
        mode="given_schema" if i<n_each//2 else "fewshot_schema"
        sample={"sample_id":f"e5_protobuf_{i:03d}","format":"Protobuf","experiment":"E5",
                "schema_mode":mode,
                "target":{"fields":{f"f{fno}":val for fno,val in fields},"field_list":fields},
                "ref_hex":ref.hex(),"ref_sha256":sha256_bytes(ref),
                "split":split_for(i),"seed":seed}
        save(sample,"Protobuf","protobuf_write",split_for(i))

    for m in manifest: append_jsonl(manifest_path,m)
    if verbose:
        print(f"[E5-targets] 生成 {count} 个目标 (PNG/WAV/Base64/UTF-8/Protobuf 各 {n_each}) -> {out_dir}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e5_targets")
    ap.add_argument("--manifest",default="data/manifests/manifest_e5.jsonl")
    ap.add_argument("--n_each",type=int,default=100)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_each=args.n_each)
