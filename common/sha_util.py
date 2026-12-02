"""SHA-256 完整性指纹 + manifest 工具 (README §2.3 步骤7, §2.4)。"""
import hashlib, json, os

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_json_canonical(obj) -> str:
    """对 JSON 可序列化对象算规范哈希 (sort_keys + 紧凑分隔)。用于数据可复现断言。"""
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_bytes(s.encode("utf-8"))

def atomic_write_json(path: str, obj):
    """原子写 (先 tmp 再 os.replace), 避免中途失败损坏。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)

def append_jsonl(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
