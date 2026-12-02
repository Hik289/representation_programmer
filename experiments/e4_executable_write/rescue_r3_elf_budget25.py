"""R3: E4 ELF direct write with feedback extended to 25 rounds (single trajectory, read at budget 0/1/10/25).

Same prompt (prompt_elf_direct), same feedback text (feedback_msg: validity + public-test pass count + <=3 failing
public examples, as in the E4 feedback leg), same validators (readelf + bwrap sandbox, hidden tests).
Original numbers kept side by side: E4 one-shot ELF 0.665 (133/200), E4 +10 feedback 0.910 (182/200).

Sample set: stratified cost-limited subset = variants 00 and 01 of each of the 25 E4 tasks (n=50, covers every task).
Call handling identical to R2: 600s hard timeout; invalid (timeout/conn/empty) retried without consuming budget (<=3),
then trajectory = invalid_environment; finish_reason=length retried once with a reminder, then trajectory = truncated;
both excluded from the denominator and listed. Invalid > 10% after >= 10 samples -> STOP flag.
"""
import sys, os, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import openai_kwargs  # endpoint/key from env vars
from common.sha_util import atomic_write_json
from common.llm_call import call_subject
from validators.validate_e4_artifacts import temporary_elf_path
import common.llm_call as _lc
from experiments.e4_executable_write.run_e4 import (load_models_yaml, prompt_elf_direct, feedback_msg, extract_hex, eval_elf)

SEED = 20261123
BUDGETS = [0, 1, 10, 25]
MAXTURN = 26
HARD_TIMEOUT = 600
MAX_INVALID_RETRY = 3
_lock = threading.Lock()


def get_client(cfg):
    from openai import OpenAI
    sub = cfg["subject"]
    return OpenAI(**openai_kwargs(sub), max_retries=2, timeout=HARD_TIMEOUT + 30), sub["id"]


def eval_on(text, tests):
    h = extract_hex(text)
    try:
        b = bytes.fromhex(h) if h else None
    except Exception:
        b = None
    if b is None: return False, 0, []
    with temporary_elf_path(b) as path:
        return eval_elf(path, tests)


def run_trajectory(cli, model, d):
    sysp, usr = prompt_elf_direct(d)
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": usr}]
    tests = d["hidden_tests"]; pub = d["public_examples"]; ntot = len(tests)
    turns = []; first_pass = None; first_valid = None; outcome = "completed"; n_inv = 0; n_trunc = 0
    for r in range(MAXTURN):
        res = None; inv = 0; tr = False
        while True:
            res = call_subject(cli, model, msgs, hard_timeout=HARD_TIMEOUT, retries=0)
            if res["kind"] == "invalid":
                n_inv += 1; inv += 1
                if inv >= MAX_INVALID_RETRY: break
                continue
            if res["kind"] == "truncated":
                n_trunc += 1
                if tr: break
                tr = True
                msgs = msgs + [{"role": "user", "content": "上次输出被截断。只输出 JSON {\"hex\":...}，不要分析过程。"}]
                continue
            break
        if res["kind"] == "invalid":
            outcome = "invalid_environment"; turns.append({"turn": r, "kind": "invalid", "error": res["error"]}); break
        if res["kind"] == "truncated":
            outcome = "truncated"; turns.append({"turn": r, "kind": "truncated", "tok": res["tok"]}); break
        hv, hp, _ = eval_on(res["content"], tests)       # hidden tests: scoring
        pv, pp, pf = eval_on(res["content"], pub)        # public tests: feedback only
        if hv and first_valid is None: first_valid = r
        turns.append({"turn": r, "kind": "ok", "dt": res["dt"], "tok": res["tok"], "finish_reason": res["finish_reason"],
                      "valid": bool(hv), "hidden_pass": hp, "hidden_total": ntot, "public_pass": pp})
        if hv and hp == ntot:
            first_pass = r; break
        msgs = msgs + [{"role": "assistant", "content": res["content"]},
                       {"role": "user", "content": feedback_msg(pv, pp, len(pub), pf)}]
    return {"outcome": outcome, "first_pass_turn": first_pass, "first_valid_turn": first_valid,
            "turns": turns, "n_invalid_calls": n_inv, "n_trunc_calls": n_trunc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/rescue_r3")
    ap.add_argument("--out_verified", default="results/verified/rescue_r3_elf_budget25.json")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    cfg = load_models_yaml(args.cfg); cli, model = get_client(cfg)
    os.makedirs(args.out_raw, exist_ok=True)
    _lc.HEARTBEAT_PATH = os.path.join(args.out_raw, "heartbeat.log")
    raw_log = os.path.join(args.out_raw, "r3_trajectories.jsonl")
    stop_flag = os.path.join(args.out_raw, "STOP_INVALID_GT_10PCT")
    samples = []
    for l in open("data/manifests/manifest_e4.jsonl"):
        m = json.loads(l)
        if m["sample_id"].endswith(("_00", "_01")):
            samples.append(json.load(open(os.path.join("data/manifests", m["path"]))))
    ids = [s["sample_id"] for s in samples]
    done = {}
    if os.path.exists(raw_log):
        for l in open(raw_log):
            r = json.loads(l); done[r["sample_id"]] = r
    todo = [s for s in samples if s["sample_id"] not in done]
    t0 = time.time(); stop = threading.Event()

    def work(d):
        if stop.is_set() or os.path.exists(stop_flag): return
        tr = run_trajectory(cli, model, d)
        rec = {"sample_id": d["sample_id"], "task_id": d["task_id"], "experiment": "R3_ELF_budget25", "model": model,
               "seed": SEED, "protocol": "t600", **tr}
        with _lock:
            with open(raw_log, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[d["sample_id"]] = rec
            n = len(done); ninv = sum(1 for x in done.values() if x["outcome"] == "invalid_environment")
            print(f"  [{n}/{len(ids)}] {d['sample_id']} outcome={tr['outcome']} first_pass={tr['first_pass_turn']} "
                  f"turns={len(tr['turns'])} {time.time()-t0:.0f}s", flush=True)
            if n >= 10 and ninv / n > 0.10 and not os.path.exists(stop_flag):
                open(stop_flag, "w").write(f"invalid {ninv}/{n} > 10% at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                stop.set()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))

    recs = [done[s] for s in ids if s in done]
    comp = [r for r in recs if r["outcome"] == "completed"]
    def at(key, b): return sum(1 for r in comp if r[key] is not None and r[key] <= b)
    table = {str(b): {"hidden_pass": {"rate": (at("first_pass_turn", b) / len(comp) if comp else None),
                                      "success": at("first_pass_turn", b), "n": len(comp)},
                      "valid_artifact": {"rate": (at("first_valid_turn", b) / len(comp) if comp else None),
                                         "success": at("first_valid_turn", b), "n": len(comp)}} for b in BUDGETS}
    out = {"experiment": "R3_ELF_write_feedback_budget25", "model": model, "seed": SEED,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "inference_params": {"temperature": "server_default", "top_p": "server_default", "seed_sampling": "not set",
                                "model_snapshot": model, "system_fingerprint": None, "note": "client sends model+messages only"},
           "condition": "E4 ELF direct write (hand-written hex, no skeleton) + execution feedback, single trajectory up to 25 feedback rounds",
           "original_settings": {"E4_one_shot": {"hidden_pass": 0.665, "n": 200},
                                 "E4_plus_10_feedback": {"hidden_pass": 0.910, "n": 200,
                                                         "note": "separate E4 run on all 200; not the same trajectories as here"}},
           "rescued_setting_at_budget": table,
           "denominator_note": "n=50 cost-limited stratified subset: variants 00 and 01 of each of the 25 E4 tasks; invalid/truncated excluded and listed",
           "invalid_environment": {"count": sum(1 for r in recs if r["outcome"] == "invalid_environment"),
                                   "ids": [r["sample_id"] for r in recs if r["outcome"] == "invalid_environment"]},
           "truncated": {"count": sum(1 for r in recs if r["outcome"] == "truncated"),
                         "ids": [r["sample_id"] for r in recs if r["outcome"] == "truncated"]},
           "never_passed_within_25": [r["sample_id"] for r in comp if r["first_pass_turn"] is None],
           "call_level": {"invalid_calls_retried": sum(r["n_invalid_calls"] for r in recs),
                          "truncated_calls": sum(r["n_trunc_calls"] for r in recs)},
           "hard_timeout_s": HARD_TIMEOUT, "workers": args.workers, "stop_flag": os.path.exists(stop_flag),
           "raw_log": os.path.relpath(raw_log, os.path.dirname(args.out_verified)),
           "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_write_json(args.out_verified, out)
    print(json.dumps({"table": table, "invalid": out["invalid_environment"]["count"], "truncated": out["truncated"]["count"],
                      "never_passed": len(out["never_passed_within_25"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
