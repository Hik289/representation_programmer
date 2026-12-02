"""H0.mm.e8alias: two extra opcode tables for the 60 E8 novel programs (2x2: order-familiarity x operand/opcode aliasing).

Existing arms (data/e8v2_novel): standard = PUSH..HALT -> 0x01..0x07 (sequential, aliased: operands 0..9 overlap 0x01..0x07)
                                 random   = random bytes from 1..255    (unordered, almost never aliased)
New arms written here (same programs, same hidden tests):
  seq_noalias : sequential PUSH..HALT -> 0xA1..0xA7. Operand bytes in these programs are 0..9, so no operand equals an opcode.
  rand_alias  : a random permutation of the SAME byte set 0x01..0x07 in which no op keeps its standard value
                (derangement), so the set of opcode values, and hence the number of aliased operand bytes, is identical
                to the standard arm while the order/familiarity is removed.
Each program is disassembled from code_std_hex with the canonical map and re-assembled with the new map
(generators.generate_e8_transfer.vm_assemble); the reference interpreter vm_execute must reproduce every hidden-test
output on both new arms, otherwise generation fails. Mapping draws are seeded with SHA-256(sample_id | arm).
"""
import os, sys, json, hashlib, random, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from generators.generate_e8_transfer import VM_OPS, vm_assemble, vm_execute
from common.sha_util import sha256_json_canonical, atomic_write_json

CANON = {"PUSH": 1, "LOAD": 2, "ADD": 3, "SUB": 4, "MUL": 5, "NEG": 6, "HALT": 7}
SEQ_HIGH = {op: 0xA1 + i for i, op in enumerate(VM_OPS)}


def seeded(*k):
    return random.Random(int.from_bytes(hashlib.sha256("|".join(map(str, k)).encode()).digest()[:8], "big"))


def disassemble(code, mapping):
    inv = {v: k for k, v in mapping.items()}; i = 0; prog = []
    while i < len(code):
        op = inv[code[i]]; i += 1
        if op in ("PUSH", "LOAD"):
            prog.append((op, code[i])); i += 1
        else:
            prog.append((op,))
    return prog


def aliasing(code, mapping):
    inv = {v: k for k, v in mapping.items()}; ops = set(mapping.values()); i = n = a = 0
    while i < len(code):
        op = inv[code[i]]; i += 1
        if op in ("PUSH", "LOAD"):
            n += 1; a += code[i] in ops; i += 1
    return a, n


def rand_alias_map(sample_id):
    rg = seeded("e8alias", sample_id, "rand_alias")
    vals = list(CANON.values())
    while True:
        perm = vals[:]; rg.shuffle(perm)
        m = {op: perm[i] for i, op in enumerate(VM_OPS)}
        if all(m[op] != CANON[op] for op in VM_OPS):   # derangement: no op keeps its familiar value
            return m


def generate(src_manifest, out_dir, manifest_path):
    base = os.path.dirname(src_manifest)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for l in open(src_manifest):
        m = json.loads(l)
        if m.get("kind") != "novel": continue
        d = json.load(open(os.path.join(base, m["path"])))
        assert d["mapping_std"] == CANON
        prog = disassemble(bytes.fromhex(d["code_std_hex"]), CANON)
        arms = {"seq_noalias": SEQ_HIGH, "rand_alias": rand_alias_map(d["sample_id"])}
        out = {"sample_id": d["sample_id"], "kind": "novel", "task_id": d["task_id"], "npar": d["npar"],
               "experiment": "E8v3_alias", "isa_doc": d["isa_doc"], "hidden_tests": d["hidden_tests"],
               "source_sample_sha256": m["sha256"], "arms": {}}
        for arm, mp in arms.items():
            code = vm_assemble(prog, mp)
            outs = [vm_execute(code, mp, t["input"]) for t in d["hidden_tests"]]
            if outs != [t["output"] for t in d["hidden_tests"]]:
                raise SystemExit(f"reference interpreter mismatch: {d['sample_id']} {arm}")
            a, n = aliasing(code, mp)
            out["arms"][arm] = {"mapping": mp, "code_hex": code.hex(), "aliased_operand_bytes": a, "operand_bytes": n}
        # the existing two arms, for reference (not re-written)
        for arm, ck, mk in (("standard", "code_std_hex", "mapping_std"), ("random", "code_rand_hex", "mapping_rand")):
            a, n = aliasing(bytes.fromhex(d[ck]), {k: int(v) for k, v in d[mk].items()})
            out.setdefault("existing_arms_aliasing", {})[arm] = {"aliased_operand_bytes": a, "operand_bytes": n}
        out["sha256"] = sha256_json_canonical(out)
        p = os.path.join(out_dir, f"{d['sample_id']}.json"); atomic_write_json(p, out)
        rows.append({"sample_id": d["sample_id"], "kind": "novel", "task_id": d["task_id"], "experiment": "E8v3_alias",
                     "path": os.path.relpath(p, os.path.dirname(manifest_path)), "sha256": out["sha256"]})
    with open(manifest_path, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_manifest", default="data/manifests/manifest_e8v2.jsonl")
    ap.add_argument("--out", default="data/e8v3_alias")
    ap.add_argument("--manifest", default="data/manifests/manifest_e8v3_alias.jsonl")
    a = ap.parse_args()
    rows = generate(a.src_manifest, a.out, a.manifest)
    print(f"[E8v3 alias] {len(rows)} programs -> {a.out}")
