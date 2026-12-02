"""独立 TLV 解析器 + 验证器 (anchor_1)。

与 generator 分离: 这里从 MAGIC 开始独立解析字节, 不复用 generator 的编码函数,
以保证验证器真正独立 (若两边都错同样的 bug, 自检会抓不到 —— 故解析逻辑手写)。
"""
import struct

MAGIC = b"RPTL"
TAG_FAM = {0:"unary",1:"binary",2:"array",3:"nullary"}

def parse_tlv(data: bytes):
    """返回 {family, examples:[{input:[int],output:int}]}。解析失败抛 ValueError。"""
    if data[:4] != MAGIC:
        raise ValueError("bad magic")
    off = 4
    version = data[off]; off += 1
    if version != 1:
        raise ValueError(f"bad version {version}")
    tag = data[off]; off += 1
    family = TAG_FAM.get(tag)
    if family is None:
        raise ValueError(f"bad tag {tag}")
    n_ex = data[off]; off += 1
    examples = []
    for _ in range(n_ex):
        typ = data[off]; off += 1
        if typ != 1:
            raise ValueError(f"bad record type {typ}")
        (ln,) = struct.unpack(">H", data[off:off+2]); off += 2
        payload = data[off:off+ln]; off += ln
        p = 0
        n_in = payload[p]; p += 1
        ins = []
        for _ in range(n_in):
            (v,) = struct.unpack(">i", payload[p:p+4]); p += 4
            ins.append(v)
        n_out = payload[p]; p += 1
        if n_out != 1:
            raise ValueError("expect 1 output")
        (o,) = struct.unpack(">i", payload[p:p+4]); p += 4
        examples.append({"input": ins, "output": o})
    return {"family": family, "examples": examples}


def validate_tlv_roundtrip(hex_str: str, expected_family: str, expected_examples: list):
    """验证: 解析 hex 得到的 family/examples 与期望一致。返回 (ok, detail)。"""
    data = bytes.fromhex(hex_str)
    parsed = parse_tlv(data)
    if parsed["family"] != expected_family:
        return False, f"family {parsed['family']} != {expected_family}"
    got = [(tuple(e["input"]), e["output"]) for e in parsed["examples"]]
    exp = [(tuple(e["input"]), e["output"]) for e in expected_examples]
    if got != exp:
        return False, f"examples mismatch: {got} != {exp}"
    return True, "ok"


def self_check():
    """anchor_1: toy ground-truth 自检。正确 TLV -> pass; 损坏 -> fail。"""
    results = []
    # 正例: 手工构造一个已知 TLV (family=binary=1, 一个示例 add(3,4)=7)
    good = bytearray()
    good += MAGIC + bytes([1, 1, 1])        # magic, ver1, tag1(binary), 1 example
    payload = bytes([2]) + struct.pack(">i",3) + struct.pack(">i",4) + bytes([1]) + struct.pack(">i",7)
    good += bytes([1]) + struct.pack(">H", len(payload)) + payload
    ok, det = validate_tlv_roundtrip(good.hex(), "binary", [{"input":[3,4],"output":7}])
    results.append(("good_tlv_parses_correct", ok, det))
    # 负例1: magic 损坏 -> 应 fail (抛异常)
    bad = bytearray(good); bad[0] = 0x00
    try:
        parse_tlv(bytes(bad)); r=False; d="should have raised"
    except ValueError: r=True; d="correctly rejected bad magic"
    results.append(("corrupt_magic_rejected", r, d))
    # 负例2: 正确解析但期望错误 family -> 应判 fail
    ok2, det2 = validate_tlv_roundtrip(good.hex(), "unary", [{"input":[3,4],"output":7}])
    results.append(("wrong_family_flagged", (ok2 is False), f"returned ok={ok2}"))
    # 负例3: 期望错误 output -> 应判 fail
    ok3, det3 = validate_tlv_roundtrip(good.hex(), "binary", [{"input":[3,4],"output":99}])
    results.append(("wrong_output_flagged", (ok3 is False), f"returned ok={ok3}"))
    return results


if __name__ == "__main__":
    for name, ok, det in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {det}")
