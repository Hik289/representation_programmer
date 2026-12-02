import sys, json, glob, collections, subprocess, re
sys.path.insert(0, ".")
from generators.generate_e8_transfer import vm_execute, VM_OPS
from experiments.e8_transfer.rev2_novel_run import vm_prompt, parse_outputs
from experiments.multimodel import mm_common as C

def load(task, model):
    out = []
    for f in sorted(glob.glob(f"results/raw/multimodel/{task}/{model}__{task}__rep[1-3].jsonl")):
        seen = {}
        for l in open(f):
            r = json.loads(l); seen.setdefault(r["item_id"], r)
        out += list(seen.values())
    return out

print("=" * 20, "1. E8 label / reference check")
samples = {json.loads(l)["sample_id"]: json.load(open("data/manifests/" + json.loads(l)["path"]))
           for l in open("data/manifests/manifest_e8v2.jsonl") if json.loads(l)["kind"] == "novel"}
CANON = {"PUSH": 1, "LOAD": 2, "ADD": 3, "SUB": 4, "MUL": 5, "NEG": 6, "HALT": 7}
# all 60 samples: frozen data integrity + reference interpreter on both arms
bad = 0
for sid, d in samples.items():
    gt = [t["output"] for t in d["hidden_tests"]]
    s_ok = d["mapping_std"] == CANON and [vm_execute(bytes.fromhex(d["code_std_hex"]), d["mapping_std"], t["input"]) for t in d["hidden_tests"]] == gt
    r_ok = d["mapping_rand"] != CANON and [vm_execute(bytes.fromhex(d["code_rand_hex"]), d["mapping_rand"], t["input"]) for t in d["hidden_tests"]] == gt
    bad += not (s_ok and r_ok)
print(f"all 60 novel samples: standard map == canonical 1..7, random map != canonical, reference interpreter reproduces gt on both arms: {60-bad}/60")
# prompt <-> label check on the actual stored opus records (all reps)
recs = load("e8_novel", "claude-opus-4-8")
mis = 0
for r in recs:
    d = samples[r["sample_id"]]; u = r["prompt"]["user"]
    exp_u, _ = vm_prompt(d, r["opcode_set"])
    code = d["code_std_hex"] if r["opcode_set"] == "standard" else d["code_rand_hex"]
    mp = d["mapping_std"] if r["opcode_set"] == "standard" else d["mapping_rand"]
    tbl = "; ".join(f"{op}=0x{int(mp[op]):02x}" for op in VM_OPS)
    if not (u == exp_u and f"字节码 hex: {code}" in u and tbl in u): mis += 1
print(f"opus stored prompts whose opcode table + bytecode match their opcode_set label: {len(recs)-mis}/{len(recs)}")
# manual walk-through of 3 samples
def disasm(code, mp):
    inv = {v: k for k, v in mp.items()}; i = 0; out = []
    while i < len(code):
        op = inv.get(code[i]); i += 1
        if op in ("PUSH", "LOAD"): out.append(f"{op} {code[i] if op=='LOAD' else (code[i]-256 if code[i]>=128 else code[i])}"); i += 1
        else: out.append(op)
    return " ; ".join(out)
for sid in sorted(samples)[:3]:
    d = samples[sid]; t0 = d["hidden_tests"][0]
    for arm, ck, mk in (("standard", "code_std_hex", "mapping_std"), ("random", "code_rand_hex", "mapping_rand")):
        code = bytes.fromhex(d[ck]); mp = d[mk]
        print(f"  {sid} [{arm}] map={ {k: hex(v) for k, v in mp.items()} } bytes={d[ck]}")
        print(f"      disasm: {disasm(code, mp)} | ref({t0['input']})={vm_execute(code, mp, t0['input'])} expected={t0['output']}")

print("=" * 20, "1b. opus standard-only failures")
by = {(r["rep"], r["item_id"]): r for r in recs}
fails = [r for r in recs if r["opcode_set"] == "standard" and r["status"] == "valid_failure"
         and by.get((r["rep"], r["item_id"].replace("|standard", "|random")), {}).get("status") == "valid_success"]
cat = collections.Counter(); alias_pred = 0
for r in fails:
    sc = r["score"]
    if sc["parse_fail"]: cat["parse_fail"] += 1; continue
    n_wrong = sum(1 for p, g in zip(sc["pred"], sc["gt"]) if p != g)
    cat[f"numeric_wrong({n_wrong}/{len(sc['gt'])} tests wrong)"] += 1
print(f"  opus standard-fail & random-pass pairs (all reps): {len(fails)}; categories: {dict(cat)}")
# operand/opcode aliasing: in the standard arm, operand bytes take values 0..7, i.e. the same values as opcodes 1..7
def operand_alias(code, mp):
    inv = {v: k for k, v in mp.items()}; ops = set(mp.values()); i = 0; n = a = 0
    while i < len(code):
        op = inv.get(code[i]); i += 1
        if op in ("PUSH", "LOAD"):
            n += 1; a += code[i] in ops; i += 1
    return a, n
A_std = [operand_alias(bytes.fromhex(d["code_std_hex"]), d["mapping_std"]) for d in samples.values()]
A_rnd = [operand_alias(bytes.fromhex(d["code_rand_hex"]), d["mapping_rand"]) for d in samples.values()]
print(f"  operand bytes equal to some opcode value: standard arm {sum(a for a,_ in A_std)}/{sum(n for _,n in A_std)}; random arm {sum(a for a,_ in A_rnd)}/{sum(n for _,n in A_rnd)}")
# what do the wrong standard answers correspond to? check whether opus' reasoning text mentions an opcode name for an operand byte
ex = fails[0]
print("  example", ex["item_id"], "rep", ex["rep"], "pred", ex["score"]["pred"], "gt", ex["score"]["gt"])
print("  disasm(standard):", disasm(bytes.fromhex(samples[ex["sample_id"]]["code_std_hex"]), CANON))
txt = ex["raw_output"]; print("  opus reasoning head:", repr(txt[:700]))
# per model: does the std-minus-rnd gap concentrate on samples with more aliasing?
for m in ["gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra", "claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]:
    rs = load("e8_novel", m)
    st = [r for r in rs if r["opcode_set"] == "standard"]; rn = [r for r in rs if r["opcode_set"] == "random"]
    sf = sum(r["status"] == "valid_failure" for r in st); rf = sum(r["status"] == "valid_failure" for r in rn)
    pf = sum(r["status"] == "valid_failure" and r["score"].get("parse_fail") for r in rs)
    print(f"  {m:18s} standard fail {sf}/{len(st)}  random fail {rf}/{len(rn)}  parse_fail(all arms) {pf}")

print("=" * 20, "2. Claude E4")
from experiments.e4_executable_write.run_e4 import extract_hex
from validators.validate_e4_artifacts import elf_validate, elf_run_sandboxed, temporary_elf_path
its = {i["item_id"]: i for i in C.items_e4()}
for m in ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5", "gpt-5.6-sol"]:
    rs = load("e4_elf_write", m); sc = [r for r in rs if r.get("score")]
    hp = collections.Counter(r["score"]["hidden_pass"] for r in sc)
    # extraction sanity: does the extracted hex equal the longest hex run in the output and start with ELF magic?
    ex_ok = magic = 0
    for r in sc:
        h = extract_hex(r["raw_output"]) or ""
        runs = re.findall(r"[0-9a-fA-F]{16,}", re.sub(r"\s", "", r["raw_output"]))
        ex_ok += bool(runs) and len(h) >= max(len(x) for x in runs) - 2
        magic += h.lower().startswith("7f454c46")
    print(f"  {m:18s} scored {len(sc)} valid_ELF {sum(r['score']['valid_artifact'] for r in sc)} hidden_pass_hist {dict(sorted(hp.items()))} "
          f"extracted==longest_hex_run {ex_ok}/{len(sc)} extracted_starts_with_7f454c46 {magic}/{len(sc)}")
opus = [r for r in load("e4_elf_write", "claude-opus-4-8") if r.get("score") and r["score"]["valid_artifact"]]
for r in opus[:2]:
    it = its[r["item_id"]]; t = it["d"]["hidden_tests"][0]
    h = extract_hex(r["raw_output"]); b = bytes.fromhex(h)
    with temporary_elf_path(b) as p:
        cmd = ["timeout", "6", "bwrap", "--unshare-all", "--die-with-parent", "--tmpfs", "/t", "--ro-bind", p, "/t/prog",
               "--proc", "/proc", "--chdir", "/t", "/t/prog"] + [str(x) for x in t["input"]]
        x = subprocess.run(cmd, capture_output=True, text=True, env={})
        hdr = subprocess.run(["readelf", "-h", "-l", "-W", p], capture_output=True, text=True).stdout
        entry = [l.split(":")[1].strip() for l in hdr.splitlines() if "Entry point" in l]
        loads = [l.strip() for l in hdr.splitlines() if l.strip().startswith("LOAD")]
        print(f"  opus {r['rep']}:{r['item_id']} task='{it['d']['description'][:40]}' bytes={len(b)} entry={entry} LOAD={loads}")
        print(f"     manual bwrap run args={t['input']}: rc={x.returncode} stdout={x.stdout!r} stderr={x.stderr[:80]!r} | expected stdout={t['output']}")
        print(f"     scorer elf_run_sandboxed -> {elf_run_sandboxed(p, [t['input']])}; hex head {h[:48]}... tail ...{h[-32:]}")

print("=" * 20, "3. E6 sonnet / haiku (and opus)")
from experiments.e6_repair.run_e6 import extract_patch
from validators.validate_e6_repair import apply_patch
e6 = {i["item_id"]: i for i in C.items_e6()}
for m in ["claude-sonnet-4-6", "claude-haiku-4-5", "claude-opus-4-8", "gpt-5.6-terra"]:
    rs = load("e6_elf_repair", m); cat = collections.Counter(); changed = []
    for r in rs:
        if r["status"] not in ("valid_success", "valid_failure"): cat[r["status"]] += 1; continue
        sc = r["score"]; patch = extract_patch(r["raw_output"])
        if patch is None: cat["patch_not_parsed"] += 1
        elif not sc["patch_valid"]: cat["patch_parsed_but_not_applicable(offset/hex invalid)"] += 1
        elif sc["semantic"]: cat["pass"] += 1
        elif sc["structural"]: cat["applied_loads_but_tests_fail"] += 1; changed.append(sc.get("changed_bytes"))
        else: cat["applied_but_binary_broken(not loadable/runnable)"] += 1; changed.append(sc.get("changed_bytes"))
    print(f"  {m:18s} {dict(cat)} changed_bytes(applied) median {sorted(changed)[len(changed)//2] if changed else None}")
