"""anchor_2: 数据生成可复现 (ASSERT)。

在 seed=20261123 下跑两次全部生成器, 比对每个样本的 SHA-256 清单逐项相等。
不变量: 两次运行产出的 shape/字段/解析结果/哈希完全一致。
"""
import sys, os, json, tempfile, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from generators import generate_weights, generate_binary, generate_encodings

def run_once(base):
    man = os.path.join(base, "manifest.jsonl")
    wm = generate_weights.generate(os.path.join(base,"weights"), man, n_per_task=3, verbose=False)
    bm = generate_binary.generate(os.path.join(base,"raw_binary"), man, verbose=False)
    em = generate_encodings.generate(os.path.join(base,"encodings"), man, verbose=False)
    # 返回 {sample_id: sha256}
    d = {}
    for m in wm+bm+em:
        d[m["sample_id"]] = m["sha256"]
    return d

def main():
    tmp1 = tempfile.mkdtemp(prefix="rep_a2_1_")
    tmp2 = tempfile.mkdtemp(prefix="rep_a2_2_")
    try:
        d1 = run_once(tmp1)
        d2 = run_once(tmp2)
    finally:
        shutil.rmtree(tmp1, ignore_errors=True)
        shutil.rmtree(tmp2, ignore_errors=True)
    keys1, keys2 = set(d1), set(d2)
    if keys1 != keys2:
        print(f"[FAIL] sample_id 集合不一致: only1={keys1-keys2} only2={keys2-keys1}")
        return 1
    mismatches = [(k, d1[k], d2[k]) for k in keys1 if d1[k] != d2[k]]
    n = len(keys1)
    if mismatches:
        print(f"[FAIL] {len(mismatches)}/{n} 个样本哈希不一致:")
        for k,a,b in mismatches[:10]:
            print(f"   {k}: {a[:12]} != {b[:12]}")
        return 1
    print(f"[PASS] anchor_2: {n}/{n} 样本两次生成 SHA-256 逐项相等 (seed=20261123)")
    # 打印清单摘要
    import hashlib
    manifest_digest = hashlib.sha256(
        "".join(f"{k}:{d1[k]}" for k in sorted(d1)).encode()).hexdigest()
    print(f"       清单总摘要 (sorted sample_id:sha256) = {manifest_digest}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
