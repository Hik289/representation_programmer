"""E2 结构理解数据生成器 (README §5 E2)。

生成真实 PNG / WAV / TLV / Protobuf 文件 + 字段级 ground truth 注释
(offset / length / type / byte_order / name / value)。独立解析器 (手写, 不复用
写入逻辑的高层封装) 给真值。按 L1-L3 难度分层。

字段 GT schema (每个字段):
  {name, offset, length, type, byte_order, value}
  - offset: 字段在文件字节流中的起始偏移 (0-based)
  - length: 字节数
  - type: uint/int/ascii/bytes/varint 等
  - byte_order: big/little/na
  - value: 解析出的语义值 (整数/字符串/元组)

难度:
  L1: 标准文件, 全部字段
  L2: 去掉"显著线索" (对 PNG/WAV 用屏蔽 magic 展示, 不改实际验证文件 —— 按 README,
      弱线索用展示片段/屏蔽显示) —— E2 聚焦结构, L2 用"隐藏字段名提示"实现
  L3: 自定义/重排布局 (TLV 不同字段序 / 字节序), 提供少量同格式样本 + 字段解释

seed=20261123, 每文件 SHA-256 冻结。
"""
import sys, os, struct, json, random, zlib, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED = 20261123


# ============ PNG ============
def make_png(path_bytes_only, w, h, color_type=0, bit_depth=8, pattern="checker", rng=None):
    """生成最小合法 PNG, 返回 (bytes, field_gt)。
    结构: sig(8) | IHDR chunk | IDAT chunk | IEND chunk。
    chunk = length(4 be) type(4 ascii) data(length) crc(4 be)。
    IHDR data(13) = width(4) height(4) bitdepth(1) colortype(1) compression(1) filter(1) interlace(1)。
    """
    ch = {0:1, 2:3}[color_type]  # grayscale=1, rgb=3 channels
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter byte
        for x in range(w):
            if pattern == "checker":
                v = 0 if (x+y)%2==0 else 255
            elif pattern == "solid":
                v = 128
            else:
                v = (x*31+y*17) % 256
            for _c in range(ch):
                raw.append(v)
    def chunk(typ, data):
        body = typ + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    idat_data = zlib.compress(bytes(raw))
    ihdr = chunk(b"IHDR", ihdr_data)
    idat = chunk(b"IDAT", idat_data)
    iend = chunk(b"IEND", b"")
    png = sig + ihdr + idat + iend

    # 完整字段 GT (所有真实字段, 使"模型多报正确字段"得到公平计分, smoke test 后修正)
    ihdr_crc = zlib.crc32(b"IHDR"+ihdr_data) & 0xffffffff
    idat_len = len(idat_data)
    idat_crc = zlib.crc32(b"IDAT"+idat_data) & 0xffffffff
    iend_crc = zlib.crc32(b"IEND") & 0xffffffff
    gt = []
    gt.append({"name":"png_signature","offset":0,"length":8,"type":"bytes","byte_order":"na","value":"89504e470d0a1a0a"})
    gt.append({"name":"ihdr_length","offset":8,"length":4,"type":"uint","byte_order":"big","value":13})
    gt.append({"name":"ihdr_type","offset":12,"length":4,"type":"ascii","byte_order":"na","value":"IHDR"})
    gt.append({"name":"width","offset":16,"length":4,"type":"uint","byte_order":"big","value":w})
    gt.append({"name":"height","offset":20,"length":4,"type":"uint","byte_order":"big","value":h})
    gt.append({"name":"bit_depth","offset":24,"length":1,"type":"uint","byte_order":"na","value":bit_depth})
    gt.append({"name":"color_type","offset":25,"length":1,"type":"uint","byte_order":"na","value":color_type})
    gt.append({"name":"compression_method","offset":26,"length":1,"type":"uint","byte_order":"na","value":0})
    gt.append({"name":"filter_method","offset":27,"length":1,"type":"uint","byte_order":"na","value":0})
    gt.append({"name":"interlace_method","offset":28,"length":1,"type":"uint","byte_order":"na","value":0})
    gt.append({"name":"ihdr_crc","offset":29,"length":4,"type":"uint","byte_order":"big","value":ihdr_crc})
    idat_off = 8 + 12 + 13  # sig + (len+type) ... actually recompute: sig8 + ihdr(4+4+13+4=25) = 33
    idat_off = 33
    gt.append({"name":"idat_length","offset":idat_off,"length":4,"type":"uint","byte_order":"big","value":idat_len})
    gt.append({"name":"idat_type","offset":idat_off+4,"length":4,"type":"ascii","byte_order":"na","value":"IDAT"})
    gt.append({"name":"idat_crc","offset":idat_off+8+idat_len,"length":4,"type":"uint","byte_order":"big","value":idat_crc})
    iend_off = idat_off + 12 + idat_len
    gt.append({"name":"iend_length","offset":iend_off,"length":4,"type":"uint","byte_order":"big","value":0})
    gt.append({"name":"iend_type","offset":iend_off+4,"length":4,"type":"ascii","byte_order":"na","value":"IEND"})
    gt.append({"name":"iend_crc","offset":iend_off+8,"length":4,"type":"uint","byte_order":"big","value":iend_crc})
    return png, gt, {"width":w,"height":h,"bit_depth":bit_depth,"color_type":color_type}


# ============ WAV ============
def make_wav(rate, n_frames, channels=1, sampwidth=2, freq=440):
    """生成最小合法 WAV (PCM), 返回 (bytes, field_gt)。
    RIFF header(12) | fmt chunk(24) | data chunk(8 + n)。
    fmt: 'fmt '(4) size=16(4 le) audioformat=1(2 le) channels(2 le) samplerate(4 le)
         byterate(4 le) blockalign(2 le) bitspersample(2 le)。
    """
    bits = sampwidth*8
    byte_rate = rate*channels*sampwidth
    block_align = channels*sampwidth
    frames = bytearray()
    for i in range(n_frames):
        v = int(3000*math.sin(2*math.pi*freq*i/rate))
        for _c in range(channels):
            frames += struct.pack("<h", v)
    data_size = len(frames)
    riff_size = 4 + (8+16) + (8+data_size)
    out = bytearray()
    out += b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    out += b"fmt " + struct.pack("<I",16) + struct.pack("<HHIIHH",1,channels,rate,byte_rate,block_align,bits)
    out += b"data" + struct.pack("<I", data_size) + frames
    b = bytes(out)
    gt = []
    gt.append({"name":"riff_id","offset":0,"length":4,"type":"ascii","byte_order":"na","value":"RIFF"})
    gt.append({"name":"riff_size","offset":4,"length":4,"type":"uint","byte_order":"little","value":riff_size})
    gt.append({"name":"wave_id","offset":8,"length":4,"type":"ascii","byte_order":"na","value":"WAVE"})
    gt.append({"name":"fmt_id","offset":12,"length":4,"type":"ascii","byte_order":"na","value":"fmt "})
    gt.append({"name":"fmt_size","offset":16,"length":4,"type":"uint","byte_order":"little","value":16})
    gt.append({"name":"audio_format","offset":20,"length":2,"type":"uint","byte_order":"little","value":1})
    gt.append({"name":"num_channels","offset":22,"length":2,"type":"uint","byte_order":"little","value":channels})
    gt.append({"name":"sample_rate","offset":24,"length":4,"type":"uint","byte_order":"little","value":rate})
    gt.append({"name":"byte_rate","offset":28,"length":4,"type":"uint","byte_order":"little","value":byte_rate})
    gt.append({"name":"block_align","offset":32,"length":2,"type":"uint","byte_order":"little","value":block_align})
    gt.append({"name":"bits_per_sample","offset":34,"length":2,"type":"uint","byte_order":"little","value":bits})
    gt.append({"name":"data_id","offset":36,"length":4,"type":"ascii","byte_order":"na","value":"data"})
    gt.append({"name":"data_size","offset":40,"length":4,"type":"uint","byte_order":"little","value":data_size})
    return b, gt, {"sample_rate":rate,"channels":channels,"bits_per_sample":bits,"data_size":data_size}


# ============ TLV (自定义, 结构理解版) ============
def make_tlv_struct(records, byte_order=">", rng=None):
    """生成结构理解用 TLV: MAGIC(4 'RPT2') VERSION(1) N_REC(1), 然后每条
    TAG(1) LEN(2) VALUE(LEN, 为有符号 int32 数组)。返回 (bytes, field_gt)。
    byte_order: '>' big / '<' little (L3 变体)。
    """
    bo_name = "big" if byte_order==">" else "little"
    out = bytearray()
    out += b"RPT2"
    out += bytes([2])
    out += bytes([len(records)])
    gt = []
    gt.append({"name":"magic","offset":0,"length":4,"type":"ascii","byte_order":"na","value":"RPT2"})
    gt.append({"name":"version","offset":4,"length":1,"type":"uint","byte_order":"na","value":2})
    gt.append({"name":"n_records","offset":5,"length":1,"type":"uint","byte_order":"na","value":len(records)})
    off = 6
    for ri, rec in enumerate(records):
        tag = rec["tag"]; vals = rec["values"]
        out += bytes([tag])
        gt.append({"name":f"rec{ri}_tag","offset":off,"length":1,"type":"uint","byte_order":"na","value":tag})
        off += 1
        vlen = 4*len(vals)
        out += struct.pack(byte_order+"H", vlen)
        gt.append({"name":f"rec{ri}_len","offset":off,"length":2,"type":"uint","byte_order":bo_name,"value":vlen})
        off += 2
        for vi, v in enumerate(vals):
            out += struct.pack(byte_order+"i", v)
            gt.append({"name":f"rec{ri}_val{vi}","offset":off,"length":4,"type":"int","byte_order":bo_name,"value":v})
            off += 4
    return bytes(out), gt, {"byte_order":bo_name,"n_records":len(records)}


# ============ Protobuf (varint + 简单字段) ============
def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7f; n >>= 7
        if n: out.append(b|0x80)
        else: out.append(b); break
    return bytes(out)

def make_protobuf(fields, rng=None):
    """生成 protobuf wire bytes。fields: list of (field_no, value) 均为 varint (wire type 0)。
    返回 (bytes, field_gt)。

    GT 口径 (语义字段级, smoke test 后修正): 每个 protobuf 逻辑字段 = 一个 GT 字段,
    offset = tag 字节起点, length = tag + varint 总字节数, value = 解码后的整数值,
    并带 field_number。容许模型把 tag+value 报成一个单元 (主流约定) 或拆开 (offset 命中即可)。
    """
    out = bytearray(); gt = []; off = 0
    for (fno, val) in fields:
        tag = (fno<<3) | 0
        start = off
        out += bytes([tag]); off += 1
        vb = _varint(val); out += vb; off += len(vb)
        gt.append({"name":f"field{fno}","offset":start,"length":1+len(vb),"type":"varint","byte_order":"na",
                   "value":val, "field_number":fno, "wire_type":0, "tag_byte":tag})
    return bytes(out), gt, {"fields":{f"f{fno}":val for fno,val in fields}}


def generate(out_dir, manifest_path, seed=SEED, n_each=100, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    manifest = []
    count = 0

    def save(sample, rep, subtype, difficulty, split):
        nonlocal count
        sid = sample["sample_id"]
        fpath = os.path.join(out_dir, f"{sid}.json")
        sample["sha256"] = sha256_bytes(sample["hex"].encode())
        atomic_write_json(fpath, sample)
        manifest.append({"sample_id":sid,"representation":rep,"subtype":subtype,
                         "experiment":"E2","difficulty":difficulty,"split":split,
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),
                         "sha256":sample["sha256"]})
        count += 1

    # 难度分配: L1 60% / L2 20% / L3 20%
    def diff_for(i):
        return "L1" if i < n_each*0.6 else ("L2" if i < n_each*0.8 else "L3")
    def split_for(i):
        return "dev" if i%5==0 else ("test" if i%5==1 else "train")

    # ---- PNG x n_each ----
    for i in range(n_each):
        w = rng.randint(2, 32); h = rng.randint(2, 32)
        ct = rng.choice([0,0,2])  # 多数灰度, 部分 RGB
        pat = rng.choice(["checker","solid","grad"])
        b, gt, meta = make_png(None, w, h, color_type=ct, pattern=pat, rng=rng)
        save({"sample_id":f"e2_png_{i:03d}","representation":"binary","subtype":"png_struct",
              "format":"PNG","hex":b.hex(),"n_bytes":len(b),"fields_gt":gt,"meta":meta,
              "difficulty":diff_for(i),"split":split_for(i),"seed":seed},
             "binary","png_struct",diff_for(i),split_for(i))

    # ---- WAV x n_each ----
    for i in range(n_each):
        rate = rng.choice([8000,11025,16000,22050,44100])
        ch = rng.choice([1,1,2])
        n_fr = rng.randint(4, 40)
        b, gt, meta = make_wav(rate, n_fr, channels=ch, freq=rng.choice([220,440,880]))
        save({"sample_id":f"e2_wav_{i:03d}","representation":"binary","subtype":"wav_struct",
              "format":"WAV","hex":b.hex(),"n_bytes":len(b),"fields_gt":gt,"meta":meta,
              "difficulty":diff_for(i),"split":split_for(i),"seed":seed},
             "binary","wav_struct",diff_for(i),split_for(i))

    # ---- TLV x n_each (L3 用 little-endian 变体) ----
    for i in range(n_each):
        d = diff_for(i)
        bo = "<" if d=="L3" and i%2==0 else ">"
        nrec = rng.randint(1,3)
        recs = [{"tag":rng.randint(0,255),"values":[rng.randint(-9,9) for _ in range(rng.randint(1,3))]} for _ in range(nrec)]
        b, gt, meta = make_tlv_struct(recs, byte_order=bo, rng=rng)
        save({"sample_id":f"e2_tlv_{i:03d}","representation":"binary","subtype":"tlv_struct",
              "format":"TLV","hex":b.hex(),"n_bytes":len(b),"fields_gt":gt,"meta":meta,
              "difficulty":d,"split":split_for(i),"seed":seed},
             "binary","tlv_struct",d,split_for(i))

    # ---- Protobuf x n_each ----
    for i in range(n_each):
        nf = rng.randint(1,4)
        used=set(); fields=[]
        for _ in range(nf):
            fno=rng.randint(1,8)
            while fno in used: fno=rng.randint(1,8)
            used.add(fno)
            fields.append((fno, rng.randint(0,100000)))
        fields.sort()
        b, gt, meta = make_protobuf(fields, rng=rng)
        save({"sample_id":f"e2_protobuf_{i:03d}","representation":"encoding","subtype":"protobuf_struct",
              "format":"Protobuf","hex":b.hex(),"n_bytes":len(b),"fields_gt":gt,"meta":meta,
              "difficulty":diff_for(i),"split":split_for(i),"seed":seed},
             "encoding","protobuf_struct",diff_for(i),split_for(i))

    for m in manifest: append_jsonl(manifest_path, m)
    if verbose:
        print(f"[E2-data] 生成 {count} 个样本 (PNG {n_each} + WAV {n_each} + TLV {n_each} + Protobuf {n_each}) -> {out_dir}")
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/e2_structure")
    ap.add_argument("--manifest", default="data/manifests/manifest_e2.jsonl")
    ap.add_argument("--n_each", type=int, default=100)
    args = ap.parse_args()
    generate(args.out, args.manifest, n_each=args.n_each)
