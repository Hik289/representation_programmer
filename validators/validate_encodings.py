"""独立编码验证器 (anchor_1): Base64 / UTF-8 / Protobuf(varint)。

独立实现 (不复用 generator), 用标准库交叉验证:
  - Base64: 独立 base64.b64decode 与原文比对。
  - UTF-8: 独立 bytes.decode('utf-8', strict) 与码点比对。
  - Protobuf: 独立 varint 解析器 (手写), 与字段真值比对。
"""
import base64, struct

def validate_base64(b64_str: str, expected_raw_hex: str):
    """解码 b64, 与期望原始字节比对。返回 (ok, detail)."""
    try:
        raw = base64.b64decode(b64_str, validate=True)
    except Exception as e:
        return False, f"decode error {e}"
    if raw.hex() == expected_raw_hex:
        return True, "ok"
    return False, f"{raw.hex()} != {expected_raw_hex}"

def validate_utf8(utf8_hex: str, expected_codepoints: list):
    try:
        s = bytes.fromhex(utf8_hex).decode("utf-8")
    except Exception as e:
        return False, f"decode error {e}"
    cps = [ord(c) for c in s]
    if cps == expected_codepoints:
        return True, "ok"
    return False, f"{cps} != {expected_codepoints}"

def _parse_varint(data, p):
    shift=0; val=0
    while True:
        b=data[p]; p+=1
        val |= (b&0x7f)<<shift
        if not (b&0x80): break
        shift+=7
    return val, p

def validate_protobuf(wire_hex: str, expected_fields: dict):
    """解析简单 protobuf (field1 varint, field2 varint), 与字段真值比对。"""
    data=bytes.fromhex(wire_hex); p=0; got={}
    try:
        while p < len(data):
            tag=data[p]; p+=1
            field_no=tag>>3; wtype=tag&0x7
            if wtype!=0: return False, f"unexpected wire type {wtype}"
            val,p=_parse_varint(data,p)
            got[f"f{field_no}"]=val
    except Exception as e:
        return False, f"parse error {e}"
    exp={k:v for k,v in expected_fields.items()}
    if got==exp: return True,"ok"
    return False, f"{got} != {exp}"


def self_check():
    results=[]
    # base64 正例
    raw=b"\x01\x02\xff"
    ok,det=validate_base64(base64.b64encode(raw).decode(), raw.hex())
    results.append(("base64_roundtrip", ok, det))
    # base64 负例 (错原文)
    ok2,_=validate_base64(base64.b64encode(raw).decode(), "0102fe")
    results.append(("base64_wrong_flagged",(ok2 is False),f"ok={ok2}"))
    # utf8 正例 (含中文)
    s="A中"; ub=s.encode("utf-8")
    ok3,det3=validate_utf8(ub.hex(), [ord('A'),ord('中')])
    results.append(("utf8_roundtrip", ok3, det3))
    # utf8 负例: 非法字节序列 -> decode 失败 -> ok False
    ok4,_=validate_utf8("ff", [0xff])
    results.append(("utf8_invalid_rejected",(ok4 is False),f"ok={ok4}"))
    # protobuf 正例: f1=150 (varint 9601), f2=3
    def varint(n):
        o=bytearray()
        while True:
            b=n&0x7f;n>>=7
            if n:o.append(b|0x80)
            else:o.append(b);break
        return bytes(o)
    wire=bytes([0x08])+varint(150)+bytes([0x10])+varint(3)
    ok5,det5=validate_protobuf(wire.hex(), {"f1":150,"f2":3})
    results.append(("protobuf_roundtrip", ok5, det5))
    # protobuf 负例
    ok6,_=validate_protobuf(wire.hex(), {"f1":150,"f2":99})
    results.append(("protobuf_wrong_flagged",(ok6 is False),f"ok={ok6}"))
    return results


if __name__=="__main__":
    for name, ok, det in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {det}")
