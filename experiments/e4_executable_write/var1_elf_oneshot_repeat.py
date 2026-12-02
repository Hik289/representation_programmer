"""H0.var_1: source of the 10/50 same-setting gap (E4 one-shot 29/50 vs R3 budget-0 39/50 on the same 50 samples).

Two independent one-shot passes (--rep A, --rep B) run as separate processes in the same time window
(concurrency 2). Setting identical to R3 turn 0 / E4 ELF direct one-shot:
  prompt_elf_direct, readelf + bwrap hidden tests (eval_on from R3), 600s hard timeout,
  invalid (timeout/conn/empty) retried up to 3x, truncated (finish_reason=length) retried once with the R3 reminder;
  if still invalid/truncated -> sample listed separately and excluded from the denominator.
Sample set = R3 set: variants 00 and 01 of each of the 25 E4 tasks (n=50), same order as R3.
Per call we store ISO start/end timestamps, dt, tokens, finish_reason, raw output (for later comparison with server-side logs).
`--aggregate` builds results/verified/var1_elf_oneshot_repeat.json once both passes are done.
"""
import sys, os, json, time, argparse, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.sha_util import atomic_write_json
from common.llm_call import call_subject
import common.llm_call as _lc
from experiments.e4_executable_write.run_e4 import load_models_yaml, prompt_elf_direct
from experiments.e4_executable_write.rescue_r3_elf_budget25 import get_client, eval_on, HARD_TIMEOUT, MAX_INVALID_RETRY

SEED = 20261123
RAW = "results/raw/var1"


def iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def samples():
    out = []
    for l in open("data/manifests/manifest_e4.jsonl"):
        m = json.loads(l)
        if m["sample_id"].endswith(("_00", "_01")):
            out.append(json.load(open(os.path.join("data/manifests", m["path"]))))
    return out


def one_shot(cli, model, d):
    sysp, usr = prompt_elf_direct(d)
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": usr}]
    calls = []; inv = 0; tr = False
    while True:
        t_start = iso()
        res = call_subject(cli, model, msgs, hard_timeout=HARD_TIMEOUT, retries=0)
        calls.append({"start": t_start, "end": iso(), "kind": res["kind"], "dt": res["dt"], "tok": res["tok"],
                      "finish_reason": res["finish_reason"], "error": res["error"], "raw_output": res["content"]})
        if res["kind"] == "invalid":
            inv += 1
            if inv >= MAX_INVALID_RETRY: return "invalid_environment", None, calls
            continue
        if res["kind"] == "truncated":
            if tr: return "truncated", None, calls
            tr = True
            msgs = msgs + [{"role": "user", "content": "上次输出被截断。只输出 JSON {\"hex\":...}，不要分析过程。"}]
            continue
        break
    hv, hp, _ = eval_on(res["content"], d["hidden_tests"])
    return "completed", {"valid": bool(hv), "hidden_pass": hp, "hidden_total": len(d["hidden_tests"]),
                         "pass": bool(hv and hp == len(d["hidden_tests"]))}, calls


def run_rep(rep, cfg_path):
    cfg = load_models_yaml(cfg_path); cli, model = get_client(cfg)
    os.makedirs(RAW, exist_ok=True)
    _lc.HEARTBEAT_PATH = os.path.join(RAW, f"heartbeat_{rep}.log")
    log = os.path.join(RAW, f"rep{rep}.jsonl")
    done = set()
    if os.path.exists(log):
        done = {json.loads(l)["sample_id"] for l in open(log)}
    S = samples(); t0 = time.time()
    for d in S:
        if d["sample_id"] in done: continue
        outcome, ev, calls = one_shot(cli, model, d)
        rec = {"sample_id": d["sample_id"], "task_id": d["task_id"], "rep": rep, "experiment": "H0.var_1",
               "model": model, "seed": SEED, "protocol": "t600_oneshot_R3turn0", "outcome": outcome, "eval": ev, "calls": calls}
        with open(log, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  rep{rep} {d['sample_id']} {outcome} pass={ev and ev['pass']} {time.time()-t0:.0f}s", flush=True)
    atomic_write_json(os.path.join(RAW, f"rep{rep}_summary.json"),
                      {"rep": rep, "n": len(S), "finished": iso(), "elapsed_s": round(time.time() - t0, 1)})


def aggregate(out_path):
    S = [d["sample_id"] for d in samples()]
    reps = {}
    for rep in ("A", "B"):
        reps[rep] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(os.path.join(RAW, f"rep{rep}.jsonl"))}
    def passed(rec): return rec["outcome"] == "completed" and rec["eval"]["pass"]
    # reference runs on the same 50 ids
    e4 = {}
    for l in open("results/raw/e4/e4_calls.jsonl"):
        r = json.loads(l)
        if r["representation"] == "elf" and r["method"] == "direct" and r["sample_id"] in S: e4[r["sample_id"]] = bool(r.get("hidden_pass"))
    r3 = {}
    for l in open("results/raw/rescue_r3/r3_trajectories.jsonl"):
        r = json.loads(l)
        t0 = [t for t in r["turns"] if t["kind"] == "ok" and t["turn"] == 0]
        r3[r["sample_id"]] = bool(t0 and t0[0]["valid"] and t0[0]["hidden_pass"] == t0[0]["hidden_total"])
    excl = {rep: [s for s in S if reps[rep][s]["outcome"] != "completed"] for rep in reps}
    common = [s for s in S if s not in excl["A"] and s not in excl["B"]]
    runs = {"repA": {s: passed(reps["A"][s]) for s in common}, "repB": {s: passed(reps["B"][s]) for s in common},
            "E4_oneshot": {s: e4[s] for s in common if s in e4}, "R3_b0": {s: r3[s] for s in common if s in r3}}
    def pair(a, b):
        ids = [s for s in common if s in runs[a] and s in runs[b]]
        both_p = sum(1 for s in ids if runs[a][s] and runs[b][s]); both_f = sum(1 for s in ids if not runs[a][s] and not runs[b][s])
        only_a = sum(1 for s in ids if runs[a][s] and not runs[b][s]); only_b = sum(1 for s in ids if runs[b][s] and not runs[a][s])
        n = len(ids); po = (both_p + both_f) / n if n else None
        pa = (both_p + only_a) / n; pb = (both_p + only_b) / n
        pe = pa * pb + (1 - pa) * (1 - pb); kappa = (po - pe) / (1 - pe) if pe < 1 else None
        return {"n": n, "pass_a": both_p + only_a, "pass_b": both_p + only_b, "both_pass": both_p, "both_fail": both_f,
                "only_first": only_a, "only_second": only_b, "agreement": round(po, 3), "cohen_kappa": (round(kappa, 3) if kappa is not None else None)}
    pairs = {f"{a}_vs_{b}": pair(a, b) for a, b in [("repA", "repB"), ("repA", "E4_oneshot"), ("repB", "E4_oneshot"),
                                                     ("repA", "R3_b0"), ("repB", "R3_b0"), ("E4_oneshot", "R3_b0")]}
    # per-task view: tasks whose outcome flips between the two repeats
    flips = [s for s in common if runs["repA"][s] != runs["repB"][s]]
    times = [c for rep in reps for s in S for c in reps[rep][s]["calls"]]
    out = {"experiment": "H0.var_1_ELF_oneshot_repeat", "model": reps["A"][S[0]]["model"], "seed": SEED,
           "timestamp": iso(),
           "inference_params": {"temperature": "server_default (not set by client)", "top_p": "server_default", "seed_sampling": "not set",
                                "model_snapshot": reps["A"][S[0]]["model"], "system_fingerprint": None,
                                "note": "client sends model+messages only; per-call ISO start/end timestamps in raw logs"},
           "setting": "E4 ELF direct one-shot = R3 turn 0 (prompt_elf_direct, readelf+bwrap hidden tests, 600s, invalid/truncated retried then excluded)",
           "sample_set": "R3 set: variants 00 and 01 of each of 25 E4 tasks (n=50)",
           "pass_counts_on_common_ids": {k: sum(v.values()) for k, v in runs.items()}, "n_common": len(common),
           "excluded": {f"rep{r}": excl[r] for r in excl},
           "pairwise": pairs,
           "repA_vs_repB_flipped_samples": flips,
           "call_window": {"first_call": min(c["start"] for c in times), "last_call": max(c["end"] for c in times),
                           "n_calls": len(times), "invalid_calls": sum(1 for c in times if c["kind"] == "invalid"),
                           "truncated_calls": sum(1 for c in times if c["kind"] == "truncated")},
           "reference_runs": {"E4_oneshot": "results/raw/e4/e4_calls.jsonl (E4 run, earlier date)",
                              "R3_b0": "results/raw/rescue_r3/r3_trajectories.jsonl turn 0 (2026-11-28 ~00:00-01:20 JST)"},
           "raw_logs": [f"{RAW}/repA.jsonl", f"{RAW}/repB.jsonl"]}
    atomic_write_json(out_path, out)
    print(json.dumps({k: out[k] for k in ("pass_counts_on_common_ids", "n_common", "excluded", "pairwise", "call_window")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", choices=["A", "B"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out", default="results/verified/var1_elf_oneshot_repeat.json")
    a = ap.parse_args()
    if a.aggregate: aggregate(a.out)
    else: run_rep(a.rep, a.cfg)
