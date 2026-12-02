"""H0.mm aggregation. No model calls.

Input : results/raw/multimodel/<task>/<model>__<task>__rep<r>.jsonl
        (+ *.superseded_invalid.jsonl: invalid records that were later re-run successfully; listed, never scored)
Output: results/verified/multimodel_<task>.json (one per task) and results/verified/multimodel_summary.json

Per (model, task) cell:
  per replicate      : pass / n_scored, with n_scored = valid_success + valid_failure
                       (view A "truncated excluded": truncated and invalid_environment are left out of n and listed)
                       (view B "truncated = failure"  : truncated counted as failure; invalid still excluded)
  over replicates    : mean, min, max of the per-replicate rates
  95% CI             : bootstrap with the SAMPLE as the resampling unit. One bootstrap draw resamples the cell's samples
                       with replacement; each drawn sample contributes all of its replicate outcomes. The statistic is
                       the pooled pass rate (= mean over replicates when every replicate covers the same samples).
                       2000 draws, percentile interval, seed from SHA-256 of (task, model, view).
                       For E8 a "sample" is one VM program (sample_id); its standard- and random-opcode items stay together.
  item agreement     : for every pair of replicates, share of samples with the same verdict, and Cohen's kappa
  invalid            : count still in the cell (should be 0) + superseded invalid records (re-run later), by cause
E8 extra: per model, standard vs random opcode rates and the paired difference (standard - random) with the same
sample-level bootstrap.
E5 extra: decoder acceptance, byte-exact, all-chunk-CRC-correct rate, and CRC correctness per chunk.
"""
import os, sys, json, glob, random, hashlib, collections, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.multimodel import mm_common as C

RAW = os.path.join(C.ROOT, "results", "raw", "multimodel")
OUT = os.path.join(C.ROOT, "results", "verified")
B = 2000
TASKS = ["e4_elf_write", "e5_png_write", "e8_novel", "e6_elf_repair", "e1_binary_read", "e8_alias"]
PLANNED_REPS = {"e4_elf_write": 3, "e5_png_write": 3, "e8_novel": 2, "e6_elf_repair": 1, "e1_binary_read": 1, "e8_alias": 1}
N_ITEMS = {"e4_elf_write": 50, "e5_png_write": 30, "e8_novel": 120, "e6_elf_repair": 30, "e1_binary_read": 60, "e8_alias": 120}


def seeded(*k):
    return random.Random(int.from_bytes(hashlib.sha256("|".join(map(str, k)).encode()).digest()[:8], "big"))


def load_cell(task, model):
    reps, superseded = {}, []
    for f in sorted(glob.glob(os.path.join(RAW, task, f"{model}__{task}__rep*.jsonl"))):
        rep = int(f.split("__rep")[1].split(".")[0])
        if f.endswith(".superseded_invalid.jsonl"):
            superseded += [json.loads(l) for l in open(f)]
            continue
        recs = {}
        for l in open(f):
            r = json.loads(l)
            prev = recs.get(r["item_id"])
            if prev is None or prev["status"] == "invalid_environment":   # resume may append after an invalid one
                recs[r["item_id"]] = r
        reps[rep] = recs
    return reps, superseded


def verdict(r, view):
    """1 pass / 0 fail / None excluded."""
    s = r["status"]
    if s == "valid_success": return 1
    if s == "valid_failure": return 0
    if s == "truncated": return 0 if view == "B" else None
    return None


def sample_of(task, item_id):
    return item_id.split("|")[0] if task == "e8_novel" else item_id


def kappa(a, b):
    n = len(a)
    if n == 0: return None, None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round(po, 4), (round((po - pe) / (1 - pe), 4) if pe < 1 else None)


def boot(units, stat, key):
    """units: list of per-sample payloads; stat(list)->float or None."""
    if not units: return None
    rg = seeded("mm_boot", *key); vals = []
    for _ in range(B):
        v = stat([units[rg.randrange(len(units))] for _ in units])
        if v is not None: vals.append(v)
    if not vals: return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]


def pooled(units):
    k = sum(p for u in units for p, _ in u); n = sum(c for u in units for _, c in u)
    return k / n if n else None


def cell_view(task, model, reps, view, item_filter=None):
    per_rep = {}
    by_sample = collections.defaultdict(list)      # sample -> [(pass, counted)] across reps and items
    by_cluster = collections.defaultdict(list)     # task cluster -> [(pass, counted)] across reps, items and samples
    for rep, recs in sorted(reps.items()):
        k = n = 0
        for iid, r in recs.items():
            if item_filter and not item_filter(r): continue
            v = verdict(r, view)
            if v is None: continue
            k += v; n += 1
            by_sample[sample_of(task, iid)].append((v, 1))
            by_cluster[r["cluster"]].append((v, 1))
        per_rep[str(rep)] = {"pass": k, "n": n, "rate": round(k / n, 4) if n else None}
    rates = [x["rate"] for x in per_rep.values() if x["rate"] is not None]
    return {"per_rep": per_rep,
            "mean": round(statistics.mean(rates), 4) if rates else None,
            "min": min(rates) if rates else None, "max": max(rates) if rates else None,
            "pooled_rate": round(pooled(list(by_sample.values())), 4) if by_sample else None,
            "ci95_sample_bootstrap": boot(list(by_sample.values()), pooled, (task, model, view, bool(item_filter))),
            "ci95_cluster_bootstrap": boot(list(by_cluster.values()), pooled, ("cluster", task, model, view, bool(item_filter))),
            "n_samples": len(by_sample), "n_clusters": len(by_cluster)}


def analyse_cell(task, model):
    reps, superseded = load_cell(task, model)
    if not reps: return None
    counts = {}
    for rep, recs in sorted(reps.items()):
        c = collections.Counter(r["status"] for r in recs.values())
        counts[str(rep)] = {"items": len(recs), "items_planned": N_ITEMS[task], "valid_success": c["valid_success"],
                            "valid_failure": c["valid_failure"], "truncated": c["truncated"],
                            "invalid_environment": c["invalid_environment"],
                            "complete": len(recs) == N_ITEMS[task] and c["invalid_environment"] == 0}
    out = {"model": model, "task": task, "reps_present": sorted(reps), "reps_planned": PLANNED_REPS[task],
           "counts_by_rep": counts,
           "view_A_truncated_excluded": cell_view(task, model, reps, "A"),
           "view_B_truncated_as_failure": cell_view(task, model, reps, "B"),
           "truncated_total": sum(v["truncated"] for v in counts.values()),
           "invalid_in_cell": sum(v["invalid_environment"] for v in counts.values()),
           "superseded_invalid": {"n": len(superseded),
                                  "causes": dict(collections.Counter(
                                      ("rate_limit_429" if s.get("rate_limited") or any(a.get("rate_limited") for a in s["attempts"])
                                       else "timeout/connection") for s in superseded)),
                                  "items": sorted({f"rep{s['rep']}:{s['item_id']}" for s in superseded})}}
    # replicate-pair item agreement (view A, items scored in both reps)
    ag = {}
    rl = sorted(reps)
    for i in range(len(rl)):
        for j in range(i + 1, len(rl)):
            a, b = reps[rl[i]], reps[rl[j]]
            common = [k for k in a if k in b and verdict(a[k], "A") is not None and verdict(b[k], "A") is not None]
            po, kp = kappa([verdict(a[k], "A") for k in common], [verdict(b[k], "A") for k in common])
            ag[f"rep{rl[i]}_vs_rep{rl[j]}"] = {"n": len(common), "agreement": po, "kappa": kp}
    out["replicate_item_agreement"] = ag
    if task == "e8_novel":
        out["standard_opcode"] = cell_view(task, model, reps, "A", lambda r: r.get("opcode_set") == "standard")
        out["random_opcode"] = cell_view(task, model, reps, "A", lambda r: r.get("opcode_set") == "random")
        pairs = collections.defaultdict(list)   # sample -> [(std - rnd)] per rep
        cpairs = collections.defaultdict(list)  # task cluster -> [(std - rnd)]
        per_rep = {}
        for rep, recs in sorted(reps.items()):
            ds = []
            for iid, r in recs.items():
                if r.get("opcode_set") != "standard": continue
                r2 = recs.get(iid.replace("|standard", "|random"))
                if not r2: continue
                v1, v2 = verdict(r, "A"), verdict(r2, "A")
                if v1 is None or v2 is None: continue
                ds.append(v1 - v2); pairs[r["sample_id"]].append(v1 - v2); cpairs[r["cluster"]].append(v1 - v2)
            per_rep[str(rep)] = {"n_pairs": len(ds), "diff": round(sum(ds) / len(ds), 4) if ds else None,
                                 "std_only": ds.count(1), "rnd_only": ds.count(-1)}
        diffs = [v["diff"] for v in per_rep.values() if v["diff"] is not None]
        mean_d = lambda us: (sum(x for u in us for x in u) / sum(len(u) for u in us)) if us else None
        out["paired_standard_minus_random"] = {"per_rep": per_rep,
                                               "mean": round(statistics.mean(diffs), 4) if diffs else None,
                                               "min": min(diffs) if diffs else None, "max": max(diffs) if diffs else None,
                                               "ci95_sample_bootstrap": boot(list(pairs.values()), mean_d, (task, model, "pairdiff")),
                                               "ci95_cluster_bootstrap": boot(list(cpairs.values()), mean_d, ("cluster", task, model, "pairdiff")),
                                               "n_clusters": len(cpairs)}
    if task == "e5_png_write":
        scored = [r for recs in reps.values() for r in recs.values() if r["status"] in ("valid_success", "valid_failure")]
        chunk = collections.Counter(); chunk_n = collections.Counter()
        for r in scored:
            crc = (r.get("score") or {}).get("crc")
            if isinstance(crc, dict):
                for k, v in crc.items():
                    nm = k.split(":")[-1]; chunk_n[nm] += 1; chunk[nm] += bool(v)
        by_s = collections.defaultdict(list)
        by_c = collections.defaultdict(list)
        for r in scored:
            by_s[r["item_id"]].append((int(bool(r["score"].get("all_crc_ok"))), 1))
            by_c[r["cluster"]].append((int(bool(r["score"].get("all_crc_ok"))), 1))
        n = len(scored)
        out["png"] = {"n_scored_outputs": n,
                      "decoder_accepted_rate": round(sum(bool(r["score"].get("accepted")) for r in scored) / n, 4) if n else None,
                      "byte_exact_rate": round(sum(bool(r["score"].get("byte_exact")) for r in scored) / n, 4) if n else None,
                      "all_chunk_crc_correct_rate": round(sum(bool(r["score"].get("all_crc_ok")) for r in scored) / n, 4) if n else None,
                      "all_chunk_crc_correct_ci95_sample_bootstrap": boot(list(by_s.values()), pooled, (task, model, "crc")),
                      "all_chunk_crc_correct_ci95_cluster_bootstrap": boot(list(by_c.values()), pooled, ("cluster", task, model, "crc")),
                      "crc_correct_by_chunk": {k: {"correct": chunk[k], "n": chunk_n[k]} for k in sorted(chunk_n)},
                      "first_bad_layer": dict(collections.Counter((r.get("score") or {}).get("first_bad_layer") for r in scored))}
    return out


def e8_aliasing():
    """Operand/opcode aliasing per E8 novel program (mechanical, no model calls).
    An operand byte (the 1-byte argument of PUSH or LOAD) is 'aliased' when its value equals one of the 7 opcode bytes
    of the mapping used for that arm. Returns per-program counts and, per model, pass rates stratified by aliasing."""
    import json as _j
    base = os.path.join(C.ROOT, "data", "manifests")
    progs = {}
    for l in open(os.path.join(base, "manifest_e8v2.jsonl")):
        m = _j.loads(l)
        if m.get("kind") != "novel": continue
        d = _j.load(open(os.path.join(base, m["path"])))
        row = {"task_id": d["task_id"]}
        for arm, ck, mk in (("standard", "code_std_hex", "mapping_std"), ("random", "code_rand_hex", "mapping_rand")):
            code = bytes.fromhex(d[ck]); mp = {k: int(v) for k, v in d[mk].items()}
            inv = {v: k for k, v in mp.items()}; ops = set(mp.values()); i = n = a = 0
            while i < len(code):
                op = inv.get(code[i]); i += 1
                if op in ("PUSH", "LOAD"):
                    n += 1; a += code[i] in ops; i += 1
            row[arm] = {"operand_bytes": n, "operands_equal_to_an_opcode": a, "aliased": a > 0}
        progs[d["sample_id"]] = row
    summ = {"n_programs": len(progs),
            "programs_with_aliasing": {arm: sum(r[arm]["aliased"] for r in progs.values()) for arm in ("standard", "random")},
            "aliased_operand_bytes_total": {arm: f"{sum(r[arm]['operands_equal_to_an_opcode'] for r in progs.values())}/"
                                                 f"{sum(r[arm]['operand_bytes'] for r in progs.values())}" for arm in ("standard", "random")}}
    strat = {}
    for m in C.ALL_MODELS:
        reps, _ = load_cell("e8_novel", m)
        if not reps: continue
        acc = collections.defaultdict(lambda: [0, 0])
        for rep, recs in reps.items():
            for iid, r in recs.items():
                v = verdict(r, "A")
                if v is None: continue
                arm = r["opcode_set"]; al = progs[r["sample_id"]][arm]["aliased"]
                k = f"{arm}|{'aliased' if al else 'not_aliased'}"
                acc[k][0] += v; acc[k][1] += 1
        strat[m] = {k: {"pass": p, "n": n, "rate": round(p / n, 4) if n else None} for k, (p, n) in sorted(acc.items())}
    return {"definition": ("operand byte = the 1-byte argument of PUSH/LOAD; aliased = its value equals one of the 7 opcode "
                           "bytes of the mapping used in that arm; program aliased = at least one aliased operand byte"),
            "summary": summ, "per_program": progs,
            "pass_rate_by_arm_and_aliasing": strat,
            "note": ("counts of n are item-replicates (GPT: 2 reps; Claude: 2 reps); view A (truncated excluded; there were no "
                     "truncated or invalid E8 items)")}


def e8_alias_2x2():
    """H0.mm.e8alias 2x2: {sequential, unordered} x {aliased, not aliased} opcode tables on the same 60 programs.
    standard (seq, aliased) and random (unordered, ~not aliased) come from the E8 novel cells (all replicates);
    seq_noalias and rand_alias come from the e8_alias cells (1 replicate). Paired differences use the same program."""
    arms = {"standard": ("e8_novel", "standard"), "random": ("e8_novel", "random"),
            "seq_noalias": ("e8_alias", "seq_noalias"), "rand_alias": ("e8_alias", "rand_alias")}
    design = {"standard": "sequential 0x01-0x07, aliased (52/60 programs)", "random": "unordered, not aliased (1/60)",
              "seq_noalias": "sequential 0xA1-0xA7, not aliased (0/60)", "rand_alias": "unordered permutation of 0x01-0x07, aliased (52/60)"}
    out = {"design": design, "models": {}}
    for m in C.ALL_MODELS:
        by_arm = {}; prog_cluster = {}
        for arm, (task, op) in arms.items():
            reps, _ = load_cell(task, m)
            per_prog = collections.defaultdict(list)
            for recs in reps.values():
                for iid, r in recs.items():
                    if r.get("opcode_set") != op: continue
                    v = verdict(r, "A")
                    if v is not None: per_prog[r["sample_id"]].append(v); prog_cluster[r["sample_id"]] = r["cluster"]
            by_arm[arm] = per_prog
        if not by_arm["seq_noalias"]: continue
        cell = {}
        for arm, pp in by_arm.items():
            units = [[(v, 1) for v in vs] for vs in pp.values()]
            k = sum(sum(vs) for vs in pp.values()); n = sum(len(vs) for vs in pp.values())
            cu = collections.defaultdict(list)
            for sid, vs in pp.items(): cu[prog_cluster[sid]] += [(v, 1) for v in vs]
            cell[arm] = {"pass": k, "n": n, "rate": round(k / n, 4) if n else None,
                         "ci95_sample_bootstrap": boot(units, pooled, ("e8alias", m, arm)),
                         "ci95_cluster_bootstrap": boot(list(cu.values()), pooled, ("cluster", "e8alias", m, arm))}
        def pdiff(a, b):
            common = sorted(set(by_arm[a]) & set(by_arm[b]))
            units = [[(statistics.mean(by_arm[a][s]) - statistics.mean(by_arm[b][s]))] for s in common]
            mean = lambda us: (sum(u[0] for u in us) / len(us)) if us else None
            cu = collections.defaultdict(list)
            for s_ in common: cu[prog_cluster[s_]].append(statistics.mean(by_arm[a][s_]) - statistics.mean(by_arm[b][s_]))
            cmean = lambda us: (sum(x for u in us for x in u) / sum(len(u) for u in us)) if us else None
            return {"n_programs": len(common), "diff": round(mean(units), 4) if units else None,
                    "ci95_sample_bootstrap": boot(units, mean, ("e8alias_diff", m, a, b)),
                    "ci95_cluster_bootstrap": boot(list(cu.values()), cmean, ("cluster", "e8alias_diff", m, a, b)),
                    "n_clusters": len(cu)}
        cell["paired"] = {"aliasing_effect_seq (standard - seq_noalias)": pdiff("standard", "seq_noalias"),
                          "aliasing_effect_unordered (rand_alias - random)": pdiff("rand_alias", "random"),
                          "order_effect_aliased (standard - rand_alias)": pdiff("standard", "rand_alias"),
                          "order_effect_not_aliased (seq_noalias - random)": pdiff("seq_noalias", "random")}
        out["models"][m] = cell
    out["note"] = ("per-program outcome = mean over the replicates available for that arm (E8 novel arms: 2 replicates; "
                   "new arms: 1); bootstrap resamples programs. View A (truncated excluded).")
    return out


def _candidates(task, text):
    """All answer candidates in an output, in order, as JSON-like strings the original scorers accept.
    E4/E5: every {"hex": "..."} field. E6: every fenced JSON block, plus the outermost {...} span, that parses and has a
    list-valued "patch" (the same candidate set run_e6.extract_patch scans, which returns the first)."""
    import re as _re
    if not text: return []
    if task in ("e4_elf_write", "e5_png_write"):
        return ['{"hex":"%s"}' % _re.sub(r"\s", "", h) for h in _re.findall(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"', text)]
    out = []
    cands = _re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, _re.DOTALL)
    first = text.find("{"); last = text.rfind("}")
    if first != -1 and last > first: cands.append(text[first:last + 1])
    for c in cands:
        try:
            o = json.loads(c)
            if "patch" in o and isinstance(o["patch"], list): out.append(c)
        except Exception:
            continue
    return out


def think_extraction_sensitivity():
    """H0.mm.think: score every record of both arms under 'first' and 'last' answer-candidate rules (no model calls).
    Records with fewer than 2 candidates score identically under both rules (the stored verdict). Truncated / invalid
    records keep their status (view A excludes them, view B counts them as failures), as in the main analysis."""
    base = os.path.join(RAW, "think")
    out = {"rules": {"first": "first candidate (what the original scorers use)", "last": "last candidate"},
           "candidate_definition": ("E4/E5: {\"hex\": ...} fields; E6: fenced JSON blocks and the outermost {...} span "
                                    "that parse and contain a list-valued \"patch\""), "models": {}}
    for m in C.CLAUDE_MODELS:
        for t in C.THINK_TASKS:
            score = C.TASKS[t][1]
            items = {it["item_id"]: it for it in C.TASKS[t][0]()}
            arms = {}
            for arm in ("think", "nothink"):
                f = os.path.join(base, f"{t}__{arm}", f"{m}__{t}__{arm}__rep1.jsonl")
                recs = {}
                if os.path.exists(f):
                    for l in open(f):
                        r = json.loads(l)
                        if r["item_id"] not in recs or recs[r["item_id"]]["status"] == "invalid_environment":
                            recs[r["item_id"]] = r
                arms[arm] = recs
            if not any(arms.values()): continue
            verd = {"first": {}, "last": {}}; multi = {}
            for arm, recs in arms.items():
                nmulti = flips = 0
                for iid, r in recs.items():
                    if r["status"] not in ("valid_success", "valid_failure"):
                        for rule in verd: verd[rule][(arm, iid)] = None if r["status"] != "truncated" else "T"
                        continue
                    cands = _candidates(t, r.get("raw_output"))
                    v_first = r["status"] == "valid_success"
                    if len(cands) >= 2:
                        nmulti += 1
                        try:
                            v_last = bool(score(items[iid], cands[-1])["pass"])
                        except Exception:
                            v_last = False
                        flips += v_last != v_first
                    else:
                        v_last = v_first
                    verd["first"][(arm, iid)] = int(v_first); verd["last"][(arm, iid)] = int(v_last)
                multi[arm] = {"records_with_multiple_candidates": nmulti, "verdict_changes_first_vs_last": flips}
                if t == "e6_elf_repair":
                    # E6: the fenced block and the outermost {...} span are usually the same patch; count real alternatives
                    multi[arm]["records_with_multiple_distinct_patches"] = sum(
                        len({json.dumps(json.loads(x)["patch"], sort_keys=True) for x in _candidates(t, r.get("raw_output"))}) >= 2
                        for r in recs.values() if r["status"] in ("valid_success", "valid_failure"))
            cell = {"multiple_candidates": multi}
            for rule in ("first", "last"):
                vv = verd[rule]; res = {}
                for arm in ("think", "nothink"):
                    vals = [v for (a, _), v in vv.items() if a == arm]
                    scored = [v for v in vals if v in (0, 1)]; trunc = sum(v == "T" for v in vals)
                    res[arm] = {"pass": sum(scored), "n_A": len(scored), "n_B": len(scored) + trunc}
                for view in ("A", "B"):
                    ps = collections.defaultdict(list); pc = collections.defaultdict(list)
                    for iid, r1 in arms["think"].items():
                        if iid not in arms["nothink"]: continue
                        a, b = vv.get(("think", iid)), vv.get(("nothink", iid))
                        if view == "A" and (a not in (0, 1) or b not in (0, 1)): continue
                        if view == "B" and (a is None or b is None): continue
                        a = a if a in (0, 1) else 0; b = b if b in (0, 1) else 0
                        ps[iid].append(a - b); pc[r1["cluster"]].append(a - b)
                    md = lambda us: (sum(x for u in us for x in u) / sum(len(u) for u in us)) if us else None
                    d = md(list(ps.values()))
                    res[f"paired_{view}"] = {"n_pairs": sum(len(v) for v in ps.values()), "diff": round(d, 4) if d is not None else None,
                                             "think_only": sum(x == 1 for v in ps.values() for x in v),
                                             "nothink_only": sum(x == -1 for v in ps.values() for x in v),
                                             "ci95_cluster_bootstrap": boot(list(pc.values()), md, ("think_rule", m, t, rule, view, "cluster")),
                                             "n_clusters": len(pc)}
                cell[rule] = res
            out["models"].setdefault(m, {})[t] = cell
    return out


def think_replicates():
    """H0.mm.think.rep: claude-opus-4-8 E4, replicates 1-3 (rep1 from the main think run, rep2/rep3 from --plan think_rep).
    Per replicate and per extraction rule (first / last {"hex"} field): pass counts per arm, same-run paired difference
    (view B: truncated = failure; view A: both arms scored), cluster bootstrap CI; then mean and min-max over replicates."""
    base = os.path.join(RAW, "think"); t = "e4_elf_write"; m = "claude-opus-4-8"
    score = C.TASKS[t][1]; items = {it["item_id"]: it for it in C.TASKS[t][0]()}
    out = {"model": m, "task": t, "replicates": {}}
    for rep in (1, 2, 3):
        arms = {}
        for arm in ("think", "nothink"):
            f = os.path.join(base, f"{t}__{arm}", f"{m}__{t}__{arm}__rep{rep}.jsonl")
            recs = {}
            if os.path.exists(f):
                for l in open(f):
                    r = json.loads(l)
                    if r["item_id"] not in recs or recs[r["item_id"]]["status"] == "invalid_environment":
                        recs[r["item_id"]] = r
            arms[arm] = recs
        if not arms["think"]: continue
        R = {"items": {a: len(v) for a, v in arms.items()},
             "status": {a: dict(collections.Counter(r["status"] for r in v.values())) for a, v in arms.items()}}
        for rule in ("first", "last"):
            vv = {}
            for arm, recs in arms.items():
                for iid, r in recs.items():
                    if r["status"] == "truncated": vv[(arm, iid)] = "T"; continue
                    if r["status"] not in ("valid_success", "valid_failure"): vv[(arm, iid)] = None; continue
                    v = r["status"] == "valid_success"
                    if rule == "last":
                        c = _candidates(t, r.get("raw_output"))
                        if len(c) >= 2:
                            try: v = bool(score(items[iid], c[-1])["pass"])
                            except Exception: v = False
                    vv[(arm, iid)] = int(v)
            res = {a: {"pass": sum(1 for (x, _), v in vv.items() if x == a and v == 1),
                       "n_B": sum(1 for (x, _), v in vv.items() if x == a and v is not None)} for a in arms}
            for view in ("A", "B"):
                ps = collections.defaultdict(list); pc = collections.defaultdict(list)
                for iid, r1 in arms["think"].items():
                    if iid not in arms["nothink"]: continue
                    a, b = vv.get(("think", iid)), vv.get(("nothink", iid))
                    if a is None or b is None: continue
                    if view == "A" and (a == "T" or b == "T"): continue
                    a = a if a in (0, 1) else 0; b = b if b in (0, 1) else 0
                    ps[iid].append(a - b); pc[r1["cluster"]].append(a - b)
                md = lambda us: (sum(x for u in us for x in u) / sum(len(u) for u in us)) if us else None
                d = md(list(ps.values()))
                res[f"paired_{view}"] = {"n_pairs": sum(len(v) for v in ps.values()), "diff": round(d, 4) if d is not None else None,
                                         "think_only": sum(x == 1 for v in ps.values() for x in v),
                                         "nothink_only": sum(x == -1 for v in ps.values() for x in v),
                                         "ci95_cluster_bootstrap": boot(list(pc.values()), md, ("think_rep", rep, rule, view)),
                                         "n_clusters": len(pc)}
            R[rule] = res
        out["replicates"][str(rep)] = R
    for rule in ("first", "last"):
        for view in ("A", "B"):
            ds = [R[rule][f"paired_{view}"]["diff"] for R in out["replicates"].values() if R[rule][f"paired_{view}"]["diff"] is not None]
            out[f"summary_{rule}_{view}"] = {"n_replicates": len(ds), "diffs": ds,
                                            "mean": round(statistics.mean(ds), 4) if ds else None,
                                            "min": min(ds) if ds else None, "max": max(ds) if ds else None,
                                            "all_replicates_over_3pp": all(d > 0.03 for d in ds) if ds else None}
    # pooled over replicates, cluster bootstrap (cluster = task; all reps of a task resampled together)
    return out


def think_analysis():
    """H0.mm.think: Claude models, extended thinking on vs off, same run, same items (results/raw/multimodel/think/).
    Per (model, task): pass counts per arm (view A: truncated excluded; view B: truncated = failure), the paired difference
    think - nothink over items scored in both arms (view A) and over all items (view B), with cluster bootstrap (task
    cluster = resampling unit) and sample bootstrap; truncation counts; thinking token usage (output tokens of the think arm
    minus the nothink arm's output on the same item is not used: Anthropic reports one output_tokens figure that includes
    thinking, so we report think-arm output_tokens and, where thinking text is returned, its length)."""
    base = os.path.join(RAW, "think")
    out = {"models": {}, "note": ("thinking_budget_tokens: E4 16000, E5 16000, E6 8000 (visible answer room 16000 on top); "
                                  "nothink arm identical to H0.mm (max_tokens 16000). Items of both arms interleaved per item "
                                  "(order by SHA-256), so differences are within-run. claude-opus-4-8 returns thinking blocks "
                                  "without text; only token counts and block types are available for it.")}
    for m in C.CLAUDE_MODELS:
        for t in C.THINK_TASKS:
            arms = {}
            for arm in ("think", "nothink"):
                recs = {}
                f = os.path.join(base, f"{t}__{arm}", f"{m}__{t}__{arm}__rep1.jsonl")
                if os.path.exists(f):
                    for l in open(f):
                        r = json.loads(l)
                        if r["item_id"] not in recs or recs[r["item_id"]]["status"] == "invalid_environment":
                            recs[r["item_id"]] = r
                arms[arm] = recs
            if not arms["think"] and not arms["nothink"]: continue
            cell = {}
            for arm, recs in arms.items():
                c = collections.Counter(r["status"] for r in recs.values())
                out_toks = [r["attempts"][-1].get("out_tok") for r in recs.values() if r["attempts"] and r["attempts"][-1].get("out_tok")]
                th_chars = [r["attempts"][-1].get("thinking_chars") or 0 for r in recs.values() if r["attempts"]]
                timeouts = sum(any("hard_timeout" in (a.get("error") or "") for a in r["attempts"]) for r in recs.values())
                nA = c["valid_success"] + c["valid_failure"]; nB = nA + c["truncated"]
                # truncation type (per truncated item, from its last attempt; Anthropic reports one output_tokens figure
                # including thinking, so the split is made from the returned blocks):
                #   thinking_exhausted_no_visible_answer: no text block, or an empty one (all tokens went to thinking)
                #   visible_answer_hit_cap: a non-empty text block was being written when the cap was reached
                tt = collections.Counter()
                for r in recs.values():
                    if r["status"] != "truncated": continue
                    a = r["attempts"][-1]
                    has_text = "text" in (a.get("block_types") or []) and bool((r.get("raw_output") or "").strip())
                    tt["visible_answer_hit_cap" if has_text else "thinking_exhausted_no_visible_answer"] += 1
                # thinking-token usage: usage.output_tokens_details.thinking_tokens was logged only for calls made after
                # the 2026-11-30 23:14 JST runner restart; earlier records have output_tokens (total) only.
                split = [(r["attempts"][-1].get("thinking_tokens"), r["attempts"][-1].get("out_tok"))
                         for r in recs.values() if r["attempts"] and "thinking_tokens" in r["attempts"][-1]
                         and r["attempts"][-1].get("thinking_tokens") is not None]
                usage = {"n_items_with_thinking_token_split": len(split),
                         "n_items_total_only": len(recs) - len(split)}
                if split:
                    th = [a for a, _ in split]; vis = [b - a for a, b in split]
                    usage.update({"thinking_tokens_median": statistics.median(th), "thinking_tokens_max": max(th),
                                  "visible_tokens_median": statistics.median(vis), "visible_tokens_max": max(vis),
                                  "items_thinking_tokens_over_budget": (sum(a > (C.think_budget_for(f"{t}__{arm}") or 10**9) for a in th)
                                                                         if arm == "think" else None)})
                cell[arm] = {"items": len(recs), "pass": c["valid_success"], "fail": c["valid_failure"],
                             "truncation_type": dict(tt), "token_usage": usage,
                             "truncated": c["truncated"], "invalid": c["invalid_environment"], "hard_timeouts": timeouts,
                             "rate_A_truncated_excluded": round(c["valid_success"] / nA, 4) if nA else None,
                             "rate_B_truncated_as_failure": round(c["valid_success"] / nB, 4) if nB else None,
                             "truncation_rate": round(c["truncated"] / len(recs), 4) if recs else None,
                             "output_tokens_median": statistics.median(out_toks) if out_toks else None,
                             "output_tokens_p90": sorted(out_toks)[int(0.9 * len(out_toks))] if out_toks else None,
                             "thinking_text_chars_median": statistics.median(th_chars) if th_chars else None}
            for view in ("A", "B"):
                pairs_s = collections.defaultdict(list); pairs_c = collections.defaultdict(list)
                for iid, r1 in arms["think"].items():
                    r0 = arms["nothink"].get(iid)
                    if not r0: continue
                    v1, v0 = verdict(r1, view), verdict(r0, view)
                    if v1 is None or v0 is None: continue
                    pairs_s[iid].append(v1 - v0); pairs_c[r1["cluster"]].append(v1 - v0)
                md = lambda us: (sum(x for u in us for x in u) / sum(len(u) for u in us)) if us else None
                n = sum(len(v) for v in pairs_s.values())
                d = md(list(pairs_s.values()))
                cell[f"paired_think_minus_nothink_{view}"] = {
                    "n_pairs": n, "diff": round(d, 4) if d is not None else None,
                    "think_only": sum(x == 1 for v in pairs_s.values() for x in v),
                    "nothink_only": sum(x == -1 for v in pairs_s.values() for x in v),
                    "ci95_cluster_bootstrap": boot(list(pairs_c.values()), md, ("think", m, t, view, "cluster")),
                    "ci95_sample_bootstrap": boot(list(pairs_s.values()), md, ("think", m, t, view, "sample")),
                    "n_clusters": len(pairs_c)}
            # per-item detail for truncated think-arm items (opus E5 and any other cell)
            cell["think_truncated_items"] = [
                {"item_id": iid, "out_tok": r["attempts"][-1].get("out_tok"),
                 "thinking_tokens": r["attempts"][-1].get("thinking_tokens", "not logged (record written before the "
                                                                              "23:14 JST restart; total output_tokens only)"),
                 "visible_chars": len(r.get("raw_output") or ""), "block_types": r["attempts"][-1].get("block_types"),
                 "stop": r["attempts"][-1].get("stop"), "n_attempts": r["n_attempts"]}
                for iid, r in sorted(arms["think"].items()) if r["status"] == "truncated"]
            out["models"].setdefault(m, {})[t] = cell
    return out


def main():
    summary = {"experiment": "H0.mm multi-model replication", "timestamp": C.iso(), "models": C.ALL_MODELS,
               "planned_reps": PLANNED_REPS, "items_per_rep": N_ITEMS,
               "scope_note": ("E8 novel: 2 replicates (rep1 near ceiling for all GPT models). Priority-2 tasks (E6, E1): "
                              "1 replicate; GPT side only gpt-5.6-sol and gpt-5.6-terra (cut A). Claude max_tokens=16000; GPT "
                              "no output cap (as in the original runs)."),
               "ci_method_cluster": ("second interval (ci95_cluster_bootstrap): bootstrap over task clusters (resampling unit = "
                                     "the record's `cluster`: E4/E6/E1 task_id, E8 novel function id, E5 image size x colour type); "
                                     "a drawn cluster contributes all of its samples, items and replicates; same statistic, 2000 draws, "
                                     "95% percentile. Reported next to the sample-level interval, which is unchanged."),
               "ci_method": "bootstrap over samples (resampling unit = sample, all its replicate outcomes kept together), "
                            "2000 draws, 95% percentile; statistic = pooled pass rate",
               "views": {"A": "truncated excluded from denominator (listed)", "B": "truncated counted as failure"},
               "table": {}, "completion": {}}
    for task in TASKS:
        cells = {}
        for m in C.ALL_MODELS:
            c = analyse_cell(task, m)
            if c: cells[m] = c
        if not cells: continue
        doc = {"experiment": f"H0.mm/{task}", "timestamp": C.iso(), "raw_dir": f"results/raw/multimodel/{task}/",
               "cells": cells}
        if task == "e8_alias":
            doc["two_by_two"] = e8_alias_2x2()
            summary["e8_alias_2x2"] = doc["two_by_two"]
        if task == "e8_novel":
            doc["operand_opcode_aliasing"] = e8_aliasing()
            summary["e8_operand_opcode_aliasing"] = {k: v for k, v in doc["operand_opcode_aliasing"].items() if k != "per_program"}
        json.dump(doc, open(os.path.join(OUT, f"multimodel_{task}.json"), "w"), ensure_ascii=False, indent=1)
        summary["table"][task] = {m: {"A_mean": c["view_A_truncated_excluded"]["mean"], "A_min": c["view_A_truncated_excluded"]["min"],
                                      "A_max": c["view_A_truncated_excluded"]["max"],
                                      "A_ci95": c["view_A_truncated_excluded"]["ci95_sample_bootstrap"],
                                      "A_ci95_cluster": c["view_A_truncated_excluded"]["ci95_cluster_bootstrap"],
                                      "n_clusters": c["view_A_truncated_excluded"]["n_clusters"],
                                      "B_mean": c["view_B_truncated_as_failure"]["mean"],
                                      "B_ci95": c["view_B_truncated_as_failure"]["ci95_sample_bootstrap"],
                                      "B_ci95_cluster": c["view_B_truncated_as_failure"]["ci95_cluster_bootstrap"],
                                      "per_rep_A": {r: f"{v['pass']}/{v['n']}" for r, v in c["view_A_truncated_excluded"]["per_rep"].items()},
                                      "truncated": c["truncated_total"], "invalid_in_cell": c["invalid_in_cell"],
                                      "superseded_invalid": c["superseded_invalid"]["n"]} for m, c in cells.items()}
        if task == "e8_novel":
            summary["e8_paired_standard_minus_random"] = {m: c["paired_standard_minus_random"] for m, c in cells.items()}
        if task == "e5_png_write":
            summary["e5_png_crc"] = {m: c["png"] for m, c in cells.items()}
    if os.path.isdir(os.path.join(RAW, "think")):
        th = think_analysis()
        th["extraction_rule_sensitivity"] = think_extraction_sensitivity()
        th["opus_e4_replicates"] = think_replicates()
        json.dump({"experiment": "H0.mm.think", "timestamp": C.iso(), "raw_dir": "results/raw/multimodel/think/", **th},
                  open(os.path.join(OUT, "multimodel_think.json"), "w"), ensure_ascii=False, indent=1)
        summary["think"] = th
    # completion per vendor
    for vend, models in (("gpt", C.GPT_MODELS), ("claude", C.CLAUDE_MODELS)):
        done = tot = 0
        for task in TASKS:
            ms = models if not (vend == "gpt" and task in ("e6_elf_repair", "e1_binary_read")) else ["gpt-5.6-sol", "gpt-5.6-terra"]
            for m in ms:
                reps, _ = load_cell(task, m)
                for rep in range(1, PLANNED_REPS[task] + 1):
                    recs = reps.get(rep, {})
                    done += sum(r["status"] != "invalid_environment" for r in recs.values()); tot += N_ITEMS[task]
        summary["completion"][vend] = {"done": done, "planned": tot}
    json.dump(summary, open(os.path.join(OUT, "multimodel_summary.json"), "w"), ensure_ascii=False, indent=1)
    return summary


if __name__ == "__main__":
    s = main()
    for task, cells in s["table"].items():
        for m, c in cells.items():
            print(f"{task:15s} {m:18s} reps={c['per_rep_A']} A_mean={c['A_mean']} [{c['A_min']},{c['A_max']}] "
                  f"CI={c['A_ci95']} B_mean={c['B_mean']} trunc={c['truncated']} inv={c['invalid_in_cell']} sup={c['superseded_invalid']}")
    print("completion", s["completion"])
