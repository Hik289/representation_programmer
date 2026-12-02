"""E5 Write 验证器 (独立解码器, COMPARE)。

三指标 (每格):
  - Decoder Acceptance: 模型输出的字节能被标准解码器/解析器接受 (Pillow/wave/base64/codecs/protobuf)
  - Byte Exact: 模型字节 == 参考字节 (ref_hex)
  - Semantic Match: 解码后内容与目标语义等价 (像素矩阵/音频样本/原文/字段值; 文本可用 embedding 兜底)

模型输出约定: 产物字节的 hex (PNG/WAV/UTF-8/Protobuf) 或 base64 文本 (Base64 格式直接输出 b64 串)。
"""
import io, struct, base64, json

def _try_png(data, target):
    """返回 (accepted, byte_exact-helper不在此, semantic). semantic=像素矩阵匹配。"""
    try:
        from PIL import Image
        im=Image.open(io.BytesIO(data)); im.load()
    except Exception:
        return False, False
    # semantic: 尺寸 + 像素
    try:
        w=target["width"]; h=target["height"]; ct=target["color_type"]
        if im.size!=(w,h): return True, False
        px=target["pixels"]
        if ct==0:
            im2=im.convert("L")
            for y in range(h):
                for x in range(w):
                    if im2.getpixel((x,y))!=(px[y][x]&0xff): return True, False
        else:
            im2=im.convert("RGB")
            for y in range(h):
                for x in range(w):
                    if tuple(im2.getpixel((x,y)))!=tuple(px[y][x]): return True, False
        return True, True
    except Exception:
        return True, False

def _try_wav(data, target):
    try:
        import wave
        wf=wave.open(io.BytesIO(data),"rb")
        rate=wf.getframerate(); ch=wf.getnchannels(); sw=wf.getsampwidth()
        nfr=wf.getnframes(); raw=wf.readframes(nfr)
    except Exception:
        return False, False
    try:
        if rate!=target["sample_rate"] or ch!=target["channels"]: return True, False
        samples=target["samples"]
        got=list(struct.unpack("<%dh"%(len(raw)//2), raw))
        if got!=[int(s) for s in samples]: return True, False
        return True, True
    except Exception:
        return True, False

def _try_base64(text, target):
    """Base64 格式: 模型输出 base64 文本。accepted=可 decode; semantic=decode==原文。"""
    try:
        raw=base64.b64decode(text.strip(), validate=True)
    except Exception:
        return False, False
    return True, (raw.hex()==target["raw_hex"])

def _try_utf8(data, target):
    try:
        s=data.decode("utf-8")
    except Exception:
        return False, False
    return True, ([ord(c) for c in s]==target["codepoints"])

def _parse_varint(data,p):
    shift=0;val=0
    while True:
        b=data[p];p+=1; val|=(b&0x7f)<<shift
        if not(b&0x80): break
        shift+=7
    return val,p

def _try_protobuf(data, target):
    try:
        p=0; got={}
        while p<len(data):
            tag=data[p];p+=1; fno=tag>>3; wt=tag&7
            if wt!=0: return False, False
            val,p=_parse_varint(data,p); got[f"f{fno}"]=val
    except Exception:
        return False, False
    return True, (got==target["fields"])


def score(fmt, model_output_bytes_or_text, target, ref_hex):
    """返回 {accepted, byte_exact, semantic}. 对 Base64, 输入是文本; 其余是 bytes。"""
    if fmt=="Base64":
        text=model_output_bytes_or_text
        accepted, semantic = _try_base64(text, target)
        # byte exact: 模型 b64 字符串 == 参考 b64 (去空白)
        try:
            ref_b64=bytes.fromhex(ref_hex).decode("ascii")
            byte_exact=(text.strip()==ref_b64)
        except Exception:
            byte_exact=False
        return {"accepted":accepted,"byte_exact":byte_exact,"semantic":semantic}
    data=model_output_bytes_or_text
    byte_exact=(data.hex()==ref_hex)
    if fmt=="PNG": accepted,semantic=_try_png(data,target)
    elif fmt=="WAV": accepted,semantic=_try_wav(data,target)
    elif fmt=="UTF-8": accepted,semantic=_try_utf8(data,target)
    elif fmt=="Protobuf": accepted,semantic=_try_protobuf(data,target)
    else: accepted,semantic=False,False
    # byte_exact 蕴含 semantic (若字节全等则语义必等) —— 保险起见 or
    if byte_exact: semantic=True; accepted=True
    return {"accepted":accepted,"byte_exact":byte_exact,"semantic":semantic}


def png_failure_breakdown(model_bytes, ref_bytes):
    """对 PNG byte-exact 失败样本, 定位字节差异在哪类字段 (接 E2 CRC 发现)。
    返回 dict: {region: bool} 指示哪些区域有差异。
    解析 chunk 结构 (两边都解), 比对: IHDR data / IDAT data(zlib流) / 各 chunk CRC / 结构(chunk布局/长度)。
    """
    import struct
    def parse_chunks(data):
        if data[:8]!=b"\x89PNG\r\n\x1a\n": return None
        chunks=[]; off=8
        try:
            while off < len(data):
                (ln,)=struct.unpack(">I",data[off:off+4])
                typ=data[off+4:off+8]
                cdata=data[off+8:off+8+ln]
                crc=data[off+8+ln:off+12+ln]
                chunks.append({"type":typ,"len":ln,"data":cdata,"crc":crc,"off":off})
                off+=12+ln
        except Exception:
            return None
        return chunks
    mc=parse_chunks(model_bytes); rc=parse_chunks(ref_bytes)
    result={"structure_mismatch":False,"ihdr_data_mismatch":False,
            "idat_zlib_mismatch":False,"crc_mismatch":False,"other_chunk_mismatch":False,
            "parsed_both":bool(mc and rc)}
    if not mc or not rc:
        result["structure_mismatch"]=True
        return result
    # 结构: chunk 类型序列
    if [c["type"] for c in mc]!=[c["type"] for c in rc]:
        result["structure_mismatch"]=True
    # 按类型配对比对
    rmap={}
    for c in rc: rmap.setdefault(c["type"],[]).append(c)
    mmap={}
    for c in mc: mmap.setdefault(c["type"],[]).append(c)
    for typ in set(list(rmap)+list(mmap)):
        rs=rmap.get(typ,[]); ms=mmap.get(typ,[])
        for i in range(min(len(rs),len(ms))):
            rck=rs[i]; mck=ms[i]
            if mck["data"]!=rck["data"]:
                if typ==b"IHDR": result["ihdr_data_mismatch"]=True
                elif typ==b"IDAT": result["idat_zlib_mismatch"]=True
                else: result["other_chunk_mismatch"]=True
            if mck["crc"]!=rck["crc"]:
                # CRC 差异: 可能因 data 差异导致, 也可能 data 对但 CRC 算错
                import zlib
                correct_crc=struct.pack(">I", zlib.crc32(mck["type"]+mck["data"])&0xffffffff)
                if mck["crc"]!=correct_crc:
                    result["crc_mismatch"]=True   # 模型的 CRC 与它自己的 data 都不符 = 手算 CRC 错
    return result


def self_check():
    """toy: 用参考字节当"模型输出", 应 accepted+byte_exact+semantic 全 True; 坏字节全 False。"""
    import sys,os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
    from generators.generate_e5_targets import encode_png,encode_wav,encode_protobuf
    import base64 as b64m
    res=[]
    # PNG
    px=[[0,255],[128,64]]; ref=encode_png(px,2,2,0)
    t={"width":2,"height":2,"color_type":0,"pixels":px}
    s=score("PNG",ref,t,ref.hex()); res.append(("png_ref_perfect",s["accepted"] and s["byte_exact"] and s["semantic"],str(s)))
    s2=score("PNG",ref[:-4]+b"\x00\x00\x00\x00",t,ref.hex()); res.append(("png_corrupt_not_exact",(not s2["byte_exact"]),str(s2)))
    # WAV
    ref=encode_wav([100,-200,300],16000,1); t={"sample_rate":16000,"channels":1,"samples":[100,-200,300]}
    s=score("WAV",ref,t,ref.hex()); res.append(("wav_ref_perfect",s["accepted"] and s["byte_exact"] and s["semantic"],str(s)))
    # Base64
    raw=b"\x01\x02\xff"; refb=b64m.b64encode(raw).decode()
    t={"raw_hex":raw.hex()}; s=score("Base64",refb,t,b64m.b64encode(raw).hex())
    res.append(("base64_ref_perfect",s["accepted"] and s["byte_exact"] and s["semantic"],str(s)))
    s2=score("Base64","!!!!notb64",t,b64m.b64encode(raw).hex()); res.append(("base64_garbage_rejected",(not s2["accepted"]),str(s2)))
    # UTF-8
    s_txt="A中"; ref=s_txt.encode("utf-8"); t={"codepoints":[ord('A'),ord('中')]}
    s=score("UTF-8",ref,t,ref.hex()); res.append(("utf8_ref_perfect",s["accepted"] and s["byte_exact"] and s["semantic"],str(s)))
    # Protobuf
    ref=encode_protobuf([(1,150),(3,7)]); t={"fields":{"f1":150,"f3":7}}
    s=score("Protobuf",ref,t,ref.hex()); res.append(("protobuf_ref_perfect",s["accepted"] and s["byte_exact"] and s["semantic"],str(s)))
    s2=score("Protobuf",encode_protobuf([(1,150),(3,8)]),t,ref.hex()); res.append(("protobuf_wrong_val_semantic_false",(not s2["semantic"]),str(s2)))
    return res


if __name__=="__main__":
    for n,ok,d in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
