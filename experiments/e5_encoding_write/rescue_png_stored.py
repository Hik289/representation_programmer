"""R1: PNG stored-mode 编码器 (rescue) + 评分。

stored-mode PNG = DEFLATE BTYPE=0 非压缩块 (合法 PNG, 完全可手算)。
IDAT 的 zlib 流: 7801 (zlib header) + [stored blocks] + adler32(raw, 4 bytes BE)。
每个 stored block: BFINAL(1bit)+BTYPE(00) 打包进 1 字节 (最后块=01, 否则00) + LEN(2 LE) + NLEN(2 LE,=~LEN) + raw。
raw = PNG scanline 字节 (每行前置 filter byte 0)。

提供: (1) make_stored_png(pixels,w,h,ct) -> stored-mode 参考字节; (2) R1a/R1b 评分。
"""
import sys, os, struct, zlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

def _zlib_stored(raw):
    """手写 stored-mode zlib 流 (不调 zlib.compress, 证明可手算)。"""
    out=bytearray()
    out+=bytes([0x78,0x01])  # zlib header (CMF=0x78, FLG=0x01, stored 典型)
    # stored blocks, 每块最多 65535 字节
    i=0; n=len(raw)
    if n==0:
        out+=bytes([0x01,0x00,0x00,0xff,0xff])  # 单个空 final stored block
    while i<n:
        chunk=raw[i:i+65535]; i+=len(chunk)
        bfinal=1 if i>=n else 0
        out+=bytes([bfinal])                      # BFINAL + BTYPE=00
        out+=struct.pack("<H",len(chunk))         # LEN
        out+=struct.pack("<H",(~len(chunk))&0xffff) # NLEN
        out+=chunk
    out+=struct.pack(">I", zlib.adler32(raw)&0xffffffff)  # adler32 BE
    return bytes(out)

def make_stored_png(pixels, w, h, color_type=0):
    """生成 stored-mode PNG 参考字节 (手写 zlib stored, 手算 CRC)。"""
    ch={0:1,2:3}[color_type]
    raw=bytearray()
    for y in range(h):
        raw.append(0)  # filter byte
        for x in range(w):
            px=pixels[y][x]
            if color_type==0: raw.append(px&0xff)
            else:
                for c in range(3): raw.append(px[c]&0xff)
    def chunk(typ,data):
        body=typ+data
        return struct.pack(">I",len(data))+body+struct.pack(">I",zlib.crc32(body)&0xffffffff)
    sig=b"\x89PNG\r\n\x1a\n"
    ihdr=struct.pack(">IIBBBBB",w,h,8,color_type,0,0,0)
    idat=_zlib_stored(bytes(raw))
    return sig+chunk(b"IHDR",ihdr)+chunk(b"IDAT",idat)+chunk(b"IEND",b"")

def self_check():
    import io
    from PIL import Image
    res=[]
    px=[[0,255,128],[64,192,32]]
    b=make_stored_png(px,3,2,0)
    # stored zlib 可解压
    # 提取 IDAT
    import struct as _s
    off=8; idat=None
    while off<len(b):
        (ln,)=_s.unpack(">I",b[off:off+4]); typ=b[off+4:off+8]; data=b[off+8:off+8+ln]
        if typ==b"IDAT": idat=data
        off+=12+ln
    ok1=(zlib.decompress(idat) is not None)
    res.append(("stored_zlib_decompresses",ok1,""))
    # Pillow 能开 + 像素对
    im=Image.open(io.BytesIO(b)).convert("L")
    ok2=all(im.getpixel((x,y))==px[y][x] for y in range(2) for x in range(3))
    res.append(("pillow_opens_pixels_correct",ok2,f"size={im.size}"))
    # stored 流确实是 BTYPE=0 (byte[2] 低3位: bit0=BFINAL, bit1-2=BTYPE=00)
    stored_byte=idat[2]
    ok3=((stored_byte>>1)&0x3)==0  # BTYPE==0
    res.append(("is_stored_btype0",ok3,f"block_header_byte={stored_byte:08b}"))
    return res

if __name__=="__main__":
    for n,ok,d in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
