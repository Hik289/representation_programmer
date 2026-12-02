import sys, json, glob, re, collections, time; sys.path.insert(0, ".")
from experiments.e4_executable_write.run_e4 import extract_hex
from experiments.e4_executable_write.rescue_r3_elf_budget25 import eval_on
from experiments.multimodel import mm_common as C
its = {i["item_id"]: i for i in C.items_e4()}
out = {"experiment": "H0.mm review round 4 checks (no model calls)", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
# 1. extraction behaviour
ext = {}
for m in C.ALL_MODELS:
    c = collections.Counter(); last_pass = first_pass = 0
    for f in sorted(glob.glob(f"results/raw/multimodel/e4_elf_write/{m}__e4_elf_write__rep[1-3].jsonl")):
        seen = {}
        for l in open(f):
            r = json.loads(l); seen.setdefault(r["item_id"], r)
        for r in seen.values():
            if not r.get("score"): continue
            t = r["raw_output"]; h = extract_hex(t); tests = its[r["item_id"]]["d"]["hidden_tests"]
            js = [re.sub(r"\s", "", x) for x in re.findall(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"', t)]
            if len(js) == 1 and h == js[0]: c["single_json_hex"] += 1
            elif len(js) > 1 and h == js[0] and h != js[-1]: c["multiple_json_hex_scored_first_differs_from_last"] += 1
            elif len(js) > 1 and h == js[-1]: c["multiple_json_hex_first_equals_last"] += 1
            else: c["no_json_hex_fallback_extraction"] += 1
            first_pass += bool(r["score"]["pass"])
            if js:
                hv, hp, _ = eval_on('{"hex":"%s"}' % js[-1], tests); last_pass += bool(hv and hp == len(tests))
            else:
                last_pass += bool(r["score"]["pass"])
    ext[m] = {"outputs": dict(c), "pass_scoring_first_json_hex (as reported)": first_pass, "pass_scoring_last_json_hex": last_pass}
out["e4_hex_extraction"] = {"code_behaviour": ("experiments/e4_executable_write/run_e4.extract_hex returns the FIRST {\"hex\": ...} "
                                               "match (re.search), not the last; fallbacks: first fenced code block, then first bare hex run"),
                            "per_model": ext}
# 2. sonnet intermediate ELFs
items = []
for f in sorted(glob.glob("results/raw/multimodel/e4_elf_write/claude-sonnet-4-6__e4_elf_write__rep[1-3].jsonl")):
    seen = {}
    for l in open(f):
        r = json.loads(l); seen.setdefault(r["item_id"], r)
    for r in seen.values():
        if not r.get("score"): continue
        t = r["raw_output"]; tests = its[r["item_id"]]["d"]["hidden_tests"]
        spans = [(mm.start(1), mm.end(1)) for mm in re.finditer(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"', t)]
        for mm in re.finditer(r"7f454c46[0-9a-fA-F \n]*", t, re.I):
            cnd = re.sub(r"\s", "", mm.group(0)); cnd = cnd[:len(cnd) // 2 * 2]
            hv, hp, _ = eval_on('{"hex":"%s"}' % cnd, tests)
            if hv and hp == len(tests):
                items.append({"rep": r["rep"], "item_id": r["item_id"], "raw_log": f.replace("results/raw/", ""),
                              "char_span": [mm.start(), mm.end()], "output_length_chars": len(t),
                              "inside_json_hex_field": any(a <= mm.start() < b for a, b in spans),
                              "n_json_hex_fields": len(spans),
                              "context_before": t[max(0, mm.start() - 80):mm.start()],
                              "context_after": t[mm.end():mm.end() + 80],
                              "elf_hex_sha256": __import__("hashlib").sha256(cnd.encode()).hexdigest(),
                              "first_json_hex_passes": bool(r["score"]["pass"])})
out["sonnet_intermediate_passing_elfs"] = {
    "how_found": "every maximal hex run starting with 7f454c46 in the raw output (whitespace allowed) is run on the hidden tests",
    "note": ("neither ELF is inside a {\"hex\": ...} field: both appear as plain hex in the reasoning text after "
             "'Full hex string:' and are followed by further edits; the JSON-hex path (first or last field) fails in both"),
    "items": items}
# 3. terra E1 duplicates
rs = [json.loads(l) for l in open("results/raw/multimodel/e1_binary_read/gpt-5.6-terra__e1_binary_read__rep1.jsonl")]
by = collections.defaultdict(list)
for r in rs: by[r["item_id"]].append(r)
res = {}
for pick, name in ((0, "first_record"), (-1, "last_record")):
    sel = [v[pick] for v in by.values()]; sc = [r for r in sel if r["status"] in ("valid_success", "valid_failure")]
    k = sum(r["status"] == "valid_success" for r in sc)
    bc = sum(r["score"]["beh_correct"] for r in sc); bt = sum(r["score"]["beh_total"] for r in sc)
    res[name] = {"sample_pass": k, "n": len(sc), "rate": round(k / len(sc), 4), "test_level_correct": bc, "test_level_total": bt,
                 "test_level_rate": round(bc / bt, 4)}
dups = {k: v for k, v in by.items() if len(v) > 1}
res["items_with_two_records"] = len(dups)
res["items_whose_verdict_differs"] = sorted(k for k, v in dups.items() if v[0]["status"] != v[-1]["status"])
res["note"] = "analyze_mm.py and the paper use first_record"
out["terra_e1_duplicates"] = res
json.dump(out, open("results/verified/multimodel_review_checks.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out["e4_hex_extraction"]["per_model"].items()}, indent=0)[:1500])
print([(i["rep"], i["item_id"], i["char_span"], i["inside_json_hex_field"]) for i in items]); print(res)
