"""R4: E2 PNG field-reading rescue — feedback that names the wrong field(s) only, never the correct value.

Diagnosis of the original E2 PNG errors (from saved E2 candidates, 100 samples):
  - 43 iend_crc + 5 width "errors" are scorer artifacts: at the same offset the model also reported a container field
    (IEND.data, length 0, value "" / IHDR.data, length 13, whole-data hex) and the scorer's nearest-offset matching
    picked the container instead of the correct field the model ALSO reported.
  - Real misreads: 11 idat_crc + 1 ihdr_crc (4 CRC bytes converted to a wrong integer).
So R4 uses a corrected field matcher (match_fields below): for each GT field, candidates whose offset is in range,
preferring exact (offset,length) match, then length == GT length, then nearest offset; zero-length fields never match.
The same matcher is used for (i) turn-0 scoring, (ii) deciding which fields to name in feedback, (iii) every later turn.

Setting: original E2 PNG prompt (FORMAT_HINT + l3 examples for L3), same 100 PNG samples, single trajectory turns 0..10,
read at budget 0/1/10. Feedback: "these fields are wrong: <names>", nothing else (no values, no offsets beyond the name).
Metrics: file_success (every GT field matched with correct value) and value_acc, both under the corrected matcher.
Original E2 PNG numbers (original scorer) kept: value_acc 0.965, file_success 49/100.
Call handling as R1b/R2/R3: 600s, invalid/truncated retried without using budget then listed and excluded; >10% invalid stops.
"""
import sys, os, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import openai_kwargs  # endpoint/key from env vars
from common.sha_util import atomic_write_json
from common.llm_call import call_subject
import common.llm_call as _lc
from experiments.e2_structure.run_e2 import load_models_yaml, build_prompt, parse_response

SEED = 20261123
BUDGETS = [0, 1, 10]
MAXTURN = 11
HARD_TIMEOUT = 600
MAX_INVALID_RETRY = 3
_lock = threading.Lock()


def get_client(cfg):
    from openai import OpenAI
    sub = cfg["subject"]
    return OpenAI(**openai_kwargs(sub), max_retries=2, timeout=HARD_TIMEOUT + 30), sub["id"]


def _val_ok(pv, g):
    gv = g["value"]
    try:
        return int(pv) == int(gv)
    except Exception:
        pass
    return str(pv).strip().lower().replace("0x", "") == str(gv).strip().lower()


def match_fields(preds, gt):
    """Corrected matcher. Returns per-GT-field {name, matched, ok}."""
    usable = [p for p in preds if isinstance(p.get("offset"), int) and isinstance(p.get("length"), int) and p["length"] > 0]
    out = []
    for g in gt:
        off, ln = g["offset"], g["length"]
        cand = [p for p in usable if off <= p["offset"] < off + ln]
        if not cand:
            out.append({"name": g["name"], "matched": False, "ok": False}); continue
        cand.sort(key=lambda p: (not (p["offset"] == off and p["length"] == ln), p["length"] != ln, abs(p["offset"] - off)))
        p = cand[0]
        out.append({"name": g["name"], "matched": True, "ok": _val_ok(p.get("value"), g)})
    return out


def score(fields, gt):
    m = match_fields(fields, gt)
    nok = sum(1 for x in m if x["ok"])
    return {"file_success": nok == len(gt), "value_ok": nok, "value_tot": len(gt),
            "wrong": [x["name"] for x in m if not x["ok"]]}


def run_trajectory(cli, model, d, l3ex):
    system, user = build_prompt(d, l3ex)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    gt = d["fields_gt"]
    turns = []; first = None; outcome = "completed"; n_inv = 0; n_trunc = 0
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
                msgs = msgs + [{"role": "user", "content": "上次输出被截断。只输出 JSON {\"fields\":[...]}，不要分析过程。"}]
                continue
            break
        if res["kind"] == "invalid":
            outcome = "invalid_environment"; turns.append({"turn": r, "kind": "invalid", "error": res["error"]}); break
        if res["kind"] == "truncated":
            outcome = "truncated"; turns.append({"turn": r, "kind": "truncated", "tok": res["tok"]}); break
        parsed = parse_response(res["content"])
        if parsed is None:
            sc = {"file_success": False, "value_ok": 0, "value_tot": len(gt), "wrong": ["(unparseable JSON)"]}
            fb = "上次输出不是合法 JSON（需要 {\"fields\":[...]}）。请重新输出全部字段。"
        else:
            sc = score(parsed["fields"], gt)
            fb = ("以下字段的值不对：" + "、".join(sc["wrong"]) + "。请重新读这些字段，输出完整的字段列表（同样的 JSON 格式）。") if sc["wrong"] else ""
        turns.append({"turn": r, "kind": "ok", "dt": res["dt"], "tok": res["tok"], "finish_reason": res["finish_reason"],
                      "score": sc, "feedback": fb, "raw_output": res["content"]})
        if sc["file_success"]:
            first = r; break
        msgs = msgs + [{"role": "assistant", "content": res["content"]}, {"role": "user", "content": fb}]
    return {"outcome": outcome, "first_success_turn": first, "turns": turns, "n_invalid_calls": n_inv, "n_trunc_calls": n_trunc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/rescue_r4")
    ap.add_argument("--out_verified", default="results/verified/rescue_r4_e2_png_field_feedback.json")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = load_models_yaml(args.cfg); cli, model = get_client(cfg)
    os.makedirs(args.out_raw, exist_ok=True)
    _lc.HEARTBEAT_PATH = os.path.join(args.out_raw, "heartbeat.log")
    raw_log = os.path.join(args.out_raw, "r4_trajectories.jsonl")
    stop_flag = os.path.join(args.out_raw, "STOP_INVALID_GT_10PCT")
    samples = []
    for l in open("data/manifests/manifest_e2.jsonl"):
        m = json.loads(l)
        if m.get("experiment") == "E2" and m["subtype"] == "png_struct":
            samples.append(json.load(open(os.path.join("data/manifests", m["path"]))))
    l3ex = [s for s in samples if s["difficulty"] == "L1" and s["split"] == "train"][:2]  # same l3 pool rule as E2
    ids = [s["sample_id"] for s in samples]
    done = {}
    if os.path.exists(raw_log):
        for l in open(raw_log):
            r = json.loads(l); done[r["sample_id"]] = r
    todo = [s for s in samples if s["sample_id"] not in done]
    t0 = time.time(); stop = threading.Event()

    def work(d):
        if stop.is_set() or os.path.exists(stop_flag): return
        tr = run_trajectory(cli, model, d, l3ex if d["difficulty"] == "L3" else None)
        rec = {"sample_id": d["sample_id"], "difficulty": d["difficulty"], "experiment": "R4_E2_PNG_field_feedback",
               "model": model, "seed": SEED, "protocol": "t600_name_only_feedback", **tr}
        with _lock:
            with open(raw_log, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[d["sample_id"]] = rec
            n = len(done); ninv = sum(1 for x in done.values() if x["outcome"] == "invalid_environment")
            if n % 5 == 0 or tr["first_success_turn"] not in (0,):
                print(f"  [{n}/{len(ids)}] {d['sample_id']} outcome={tr['outcome']} first={tr['first_success_turn']} {time.time()-t0:.0f}s", flush=True)
            if n >= 10 and ninv / n > 0.10 and not os.path.exists(stop_flag):
                open(stop_flag, "w").write(f"invalid {ninv}/{n} > 10% at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n"); stop.set()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))

    recs = [done[s] for s in ids if s in done]
    comp = [r for r in recs if r["outcome"] == "completed"]
    table = {}
    for b in BUDGETS:
        fs = sum(1 for r in comp if r["first_success_turn"] is not None and r["first_success_turn"] <= b)
        # value_acc at budget b = best-so-far turn within 0..b (max value_ok)
        vok = vtot = 0
        for r in comp:
            oks = [t["score"]["value_ok"] for t in r["turns"] if t["kind"] == "ok" and t["turn"] <= b]
            tot = [t["score"]["value_tot"] for t in r["turns"] if t["kind"] == "ok"][0]
            vok += max(oks) if oks else 0; vtot += tot
        table[str(b)] = {"file_success": {"success": fs, "n": len(comp), "rate": (fs / len(comp) if comp else None)},
                         "value_acc_best_so_far": (vok / vtot if vtot else None)}
    t0_wrong = {}
    for r in comp:
        t = [x for x in r["turns"] if x["kind"] == "ok"][0]
        for w in t["score"]["wrong"]: t0_wrong[w] = t0_wrong.get(w, 0) + 1
    out = {"experiment": "R4_E2_PNG_field_feedback_rescue", "model": model, "seed": SEED,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "inference_params": {"temperature": "server_default", "top_p": "server_default", "seed_sampling": "not set",
                                "model_snapshot": model, "system_fingerprint": None, "note": "client sends model+messages only"},
           "condition": "original E2 PNG prompt + feedback naming only the wrong field(s) (no values), single trajectory turns 0..10",
           "original_setting": {"name": "E2 PNG one-shot, original scorer", "value_acc": 0.965, "file_success": 49, "n": 100,
                                "corrected_scorer_on_same_outputs": {"file_success_zero_len_excluded": 83, "value_acc": 0.990,
                                                                     "note": "computed from saved E2 candidates; width artifacts (5) not yet removed in that recount"}},
           "rescued_setting_at_budget": table,
           "turn0_wrong_field_counts": dict(sorted(t0_wrong.items(), key=lambda x: -x[1])),
           "scorer_note": ("Corrected field matcher (match_fields): zero-length fields never match; among candidates whose offset "
                           "falls in the GT field, prefer exact (offset,length), then length==GT length, then nearest offset. "
                           "Fixes the E2 artifact where container fields (IEND.data len 0, IHDR.data len 13) shadowed the "
                           "correct field the model also reported. Same matcher for scoring and for choosing feedback fields."),
           "budget_note": "budget 0 = fresh one-shot under the corrected matcher; compare budgets within this run only (see R3 run-to-run caveat)",
           "invalid_environment": {"count": sum(1 for r in recs if r["outcome"] == "invalid_environment"),
                                   "ids": [r["sample_id"] for r in recs if r["outcome"] == "invalid_environment"]},
           "truncated": {"count": sum(1 for r in recs if r["outcome"] == "truncated"),
                         "ids": [r["sample_id"] for r in recs if r["outcome"] == "truncated"]},
           "never_success_within_10": [r["sample_id"] for r in comp if r["first_success_turn"] is None],
           "call_level": {"invalid_calls_retried": sum(r["n_invalid_calls"] for r in recs),
                          "truncated_calls": sum(r["n_trunc_calls"] for r in recs)},
           "hard_timeout_s": HARD_TIMEOUT, "workers": args.workers, "stop_flag": os.path.exists(stop_flag),
           "raw_log": os.path.relpath(raw_log, os.path.dirname(args.out_verified)),
           "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_write_json(args.out_verified, out)
    print(json.dumps({"table": table, "turn0_wrong": out["turn0_wrong_field_counts"],
                      "invalid": out["invalid_environment"]["count"], "truncated": out["truncated"]["count"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
