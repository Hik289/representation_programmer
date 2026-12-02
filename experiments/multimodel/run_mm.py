"""H0.mm lane runner. One process per API vendor (lanes = concurrent calls).

  python experiments/multimodel/run_mm.py --vendor openai    --lanes 1 [--plan full|smoke]
  python experiments/multimodel/run_mm.py --vendor anthropic --lanes 2 [--plan full|smoke]

Job order (priority 1 first, replicate-major so that partial results are balanced across models):
  rep 1..3 x {e4, e8, e5} x models, then rep 1 x {e6, e1} x models.
Each (model, task, rep) cell writes results/raw/multimodel/<task>/<model>__rep<r>.jsonl (append, resume-safe:
records with status in {valid_success, valid_failure, truncated} are skipped on restart; invalid ones are retried).
Stop rules:
  - cell invalid > 10% after >= 10 items  -> cell stopped, STOP_<cell> flag written
  - anthropic: >= 5 rate-limit errors in the last 30 attempts -> lanes reduced to 1, flag CLAUDE_429_DOWNGRADE written
"""
import os, sys, json, time, argparse, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.multimodel import mm_common as C

RAW = os.path.join(C.ROOT, "results", "raw", "multimodel")
_lock = threading.Lock()


def plan(vendor, which):
    models = C.GPT_MODELS if vendor == "openai" else C.CLAUDE_MODELS
    jobs = []
    if which == "e8alias":   # H0.mm.e8alias: 6 models x 60 programs x 2 new arms x 1 replicate
        return [(m, "e8_alias", 1) for m in models]
    if which == "think_rep":   # H0.mm.think.rep: claude-opus-4-8 E4, both arms, replicates 2 and 3 (same items, parameters, pairing rule)
        assert vendor == "anthropic"
        jobs = [("claude-opus-4-8", "e4_elf_write__pair", rep) for rep in (2, 3)]
        return jobs + [j for j in jobs]
    if which in ("think", "think_smoke"):   # H0.mm.think: Claude only; one job = both arms, alternating per item
        assert vendor == "anthropic"
        rep = 1 if which == "think" else 0
        jobs = [(m, f"{t}__pair", rep) for t in C.THINK_TASKS for m in models]
        return jobs + ([j for j in jobs] if which == "think" else [])
    if which == "smoke":
        for m in models:
            for t in ["e4_elf_write", "e8_novel", "e5_png_write", "e6_elf_repair", "e1_binary_read"]:
                jobs.append((m, t, 0))
        return jobs
    if vendor == "anthropic":
        # Claude (shared, often rate-limited account): most decisive cells first, task-major: E4 -> E5 -> E8
        for t in ("e4_elf_write", "e5_png_write", "e8_novel"):
            for rep in (1, 2, 3):
                if t == "e8_novel" and rep > E8_MAX_REP:
                    continue
                for m in models:
                    jobs.append((m, t, rep))
    else:
        for rep in (1, 2, 3):
            for t in C.PRIORITY1:
                if t == "e8_novel" and rep > E8_MAX_REP:   # speed-up 2026-11-29: E8 novel near ceiling in rep1 -> 2 reps
                    continue
                for m in models:
                    jobs.append((m, t, rep))
    p2_models = models if not SCOPE_A else [m for m in models if m in ("gpt-5.6-sol", "gpt-5.6-terra") or vendor == "anthropic"]
    for t in C.PRIORITY2:
        for m in p2_models:
            jobs.append((m, t, 1))
    # sweep: revisit every cell once (cells stopped by the invalid>10% rule or left with invalid items after an outage)
    return jobs + [j for j in jobs]


SCOPE_A = os.environ.get("MM_SCOPE_A") == "1"   # cut A: priority-2 GPT cells only for sol and terra
E8_MAX_REP = int(os.environ.get("MM_E8_MAX_REP", "3"))   # speed-up: set to 2


def cell_path(model, task, rep):
    sub = ("think_smoke" if "__" in task else "smoke") if rep == 0 else ("think/" + task if "__" in task else task)
    d = os.path.join(RAW, sub); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{model}__{task}__rep{rep}.jsonl")


def done_ids(path):
    s = set()
    if os.path.exists(path):
        for l in open(path):
            try: r = json.loads(l)
            except Exception: continue
            if r.get("status") in ("valid_success", "valid_failure", "truncated"):
                s.add(r["item_id"])
    return s


def run_item(model, task, rep, it):
    tb = C.think_budget_for(task)
    kind, f = C.call(model, it["system"], it["user"],
                     trunc_reminder=C.E4_TRUNC_REMINDER if C.base_task(task) == "e4_elf_write" else None,
                     thinking_budget=tb)
    rec = {"experiment": "H0.mm.think" if "__" in task else "H0.mm", "task": task, "model": model, "rep": rep, "item_id": it["item_id"],
           "thinking_enabled": bool(tb), "thinking_budget_tokens": tb, "thinking": f.get("thinking"),
           "sample_id": it["sample_id"], "cluster": it["cluster"], "opcode_set": it.get("opcode_set"),
           "prompt": {"system": it["system"], "user": it["user"],
                      "truncation_reminder": (C.E4_TRUNC_REMINDER if any(x.get("reminder_sent") for x in f["attempts"]) else None)},
           "attempts": f["attempts"], "raw_output": f["raw_output"], "n_attempts": len(f["attempts"])}
    if kind == "invalid":
        rec["status"] = "invalid_environment"; rec["rate_limited"] = bool(f.get("rate_limited"))
    elif kind == "truncated":
        rec["status"] = "truncated"
    else:
        try:
            sc = C.TASKS[task][1](it, f["raw_output"])
        except Exception as e:  # validator/tool crash = invalid_environment (as in the original experiments)
            rec["status"] = "invalid_environment"; rec["error"] = f"eval:{type(e).__name__}:{str(e)[:200]}"
            return rec
        rec["score"] = sc
        rec["status"] = "valid_success" if sc["pass"] else "valid_failure"
    return rec


RUNNING = set()                    # cells currently being worked on by some lane
PAUSE = threading.Event()          # set on a 429 streak: all lanes stop, nothing is retried
RL_STREAK = [0]
RL_STREAK_MAX = 3


def supersede_invalid(path):
    """Invalid records whose item now has a scored/truncated record are moved to <path>.superseded_invalid.jsonl."""
    if not os.path.exists(path): return 0
    rs = [json.loads(l) for l in open(path) if l.strip()]
    good = {r["item_id"] for r in rs if r["status"] != "invalid_environment"}
    old = [r for r in rs if r["status"] == "invalid_environment" and r["item_id"] in good]
    if not old: return 0
    keep = [r for r in rs if not (r["status"] == "invalid_environment" and r["item_id"] in good)]
    with open(path + ".superseded_invalid.jsonl", "a") as f:
        for r in old: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return len(old)


def run_cell(model, task, rep, items, limit=None, stop_evt=None):
    path = cell_path(model, task, rep)
    done = done_ids(path)
    todo = [it for it in items if it["item_id"] not in done]
    if limit: todo = todo[:limit]
    n = inv = 0
    for it in todo:
        if PAUSE.is_set() or (stop_evt is not None and stop_evt.is_set()):
            with _lock: supersede_invalid(path)
            return "stopped"
        rec = run_item(model, task, rep, it)
        with _lock:
            with open(path, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec.get("rate_limited"):
            RL_STREAK[0] += 1
            if RL_STREAK[0] >= RL_STREAK_MAX and not PAUSE.is_set():
                PAUSE.set()
                open(os.path.join(RAW, f"{C.vendor(model).upper()}_429_PAUSED"), "w").write(
                    f"{C.iso()} {RL_STREAK[0]} consecutive rate-limited items; runner paused, nothing retried\n")
                print(f"{C.iso()} PAUSE: {RL_STREAK[0]} consecutive 429 items", flush=True)
        else:
            RL_STREAK[0] = 0
        n += 1; inv += rec["status"] == "invalid_environment"
        last = rec["attempts"][-1] if rec["attempts"] else {}
        print(f"{C.iso()} {model} {task} rep{rep} {it['item_id']} {rec['status']} dt={last.get('dt')} "
              f"out_tok={last.get('out_tok')} att={rec['n_attempts']}", flush=True)
        if n >= 10 and inv / n > 0.10:
            open(os.path.join(RAW, f"STOP_{model}__{task}__rep{rep}"), "w").write(f"{C.iso()} invalid {inv}/{n}\n")
            print(f"STOP cell {model} {task} rep{rep}: invalid {inv}/{n}", flush=True)
            with _lock: supersede_invalid(path)
            return "stopped_invalid"
    with _lock:
        k = supersede_invalid(path)
    if k: print(f"{C.iso()} superseded {k} invalid record(s) in {os.path.basename(path)}", flush=True)
    return "done"


def run_pair_cell(model, base, rep, items, limit=None, stop_evt=None):
    """H0.mm.think: for each item run the thinking arm and the no-thinking arm back to back (order alternates by
    SHA-256 of the item id), so the paired comparison is within the same run and the same few minutes.
    Each arm is written to its own cell file; resume, invalid>10% and 429 rules apply per arm."""
    arms = (f"{base}__think", f"{base}__nothink")
    paths = {a: cell_path(model, a, rep) for a in arms}
    done = {a: done_ids(paths[a]) for a in arms}
    todo = [it for it in items if any(it["item_id"] not in done[a] for a in arms)]
    if limit: todo = todo[:limit]
    n = {a: 0 for a in arms}; inv = {a: 0 for a in arms}
    for it in todo:
        order = arms if C.sha_int("think_order", model, it["item_id"]) % 2 == 0 else arms[::-1]
        for a in order:
            if it["item_id"] in done[a]: continue
            if PAUSE.is_set() or (stop_evt is not None and stop_evt.is_set()):
                with _lock:
                    for x in arms: supersede_invalid(paths[x])
                return "stopped"
            rec = run_item(model, a, rep, it)
            with _lock:
                with open(paths[a], "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("rate_limited"):
                RL_STREAK[0] += 1
                if RL_STREAK[0] >= RL_STREAK_MAX and not PAUSE.is_set():
                    PAUSE.set()
                    open(os.path.join(RAW, f"{C.vendor(model).upper()}_429_PAUSED"), "w").write(
                        f"{C.iso()} {RL_STREAK[0]} consecutive rate-limited items; runner paused, nothing retried\n")
                    print(f"{C.iso()} PAUSE: {RL_STREAK[0]} consecutive 429 items", flush=True)
            else:
                RL_STREAK[0] = 0
            n[a] += 1; inv[a] += rec["status"] == "invalid_environment"
            last = rec["attempts"][-1] if rec["attempts"] else {}
            print(f"{C.iso()} {model} {a} rep{rep} {it['item_id']} {rec['status']} dt={last.get('dt')} "
                  f"out_tok={last.get('out_tok')} thinking_chars={last.get('thinking_chars')} att={rec['n_attempts']}", flush=True)
            if n[a] >= 10 and inv[a] / n[a] > 0.10:
                open(os.path.join(RAW, f"STOP_{model}__{a}__rep{rep}"), "w").write(f"{C.iso()} invalid {inv[a]}/{n[a]}\n")
                print(f"STOP cell {model} {a} rep{rep}: invalid {inv[a]}/{n[a]}", flush=True)
                with _lock:
                    for x in arms: supersede_invalid(paths[x])
                return "stopped_invalid"
    with _lock:
        for x in arms: supersede_invalid(paths[x])
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", choices=["openai", "anthropic"], required=True)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--plan", choices=["full", "smoke", "e8alias", "think", "think_smoke", "think_rep"], default="full")
    ap.add_argument("--smoke_n", type=int, default=1, help="items per (model, task) in smoke")
    a = ap.parse_args()
    # fail fast in the main thread if the API key is missing (worker threads would otherwise swallow the error)
    from common.subject import openai_kwargs, anthropic_kwargs
    (openai_kwargs if a.vendor == "openai" else anthropic_kwargs)({})
    os.makedirs(RAW, exist_ok=True)
    items = {t: C.TASKS[t][0]() for t in C.TASKS}
    jobs = plan(a.vendor, a.plan)
    print(f"{C.iso()} start vendor={a.vendor} lanes={a.lanes} plan={a.plan} jobs={len(jobs)} "
          f"items={ {t: len(v) for t, v in items.items()} }", flush=True)
    q = list(jobs); qlock = threading.Lock(); stop_lane2 = threading.Event()
    downgrade_flag = os.path.join(RAW, "CLAUDE_429_DOWNGRADE")

    def worker(lane):
        while True:
            if lane > 0 and stop_lane2.is_set():
                return
            with qlock:
                if not q: return
                # never let two lanes work on the same cell (the sweep pass re-queues every cell)
                idx = next((i for i, j in enumerate(q) if j not in RUNNING), None)
                if idx is None:
                    wait = True
                else:
                    wait = False; m, t, rep = q.pop(idx); RUNNING.add((m, t, rep))
            if wait:
                time.sleep(20); continue
            limit = a.smoke_n if a.plan in ("smoke", "think_smoke") else None
            its = items[C.base_task(t)] if t.endswith("__pair") else items[t]
            if a.plan in ("smoke", "think_smoke"):   # smoke: spread over samples deterministically (same items in both arms)
                its = sorted(its, key=lambda it: C.sha_int("smoke", m, C.base_task(t), it["item_id"]))
            try:
                if t.endswith("__pair"):
                    st = run_pair_cell(m, C.base_task(t), rep, its, limit=limit, stop_evt=stop_lane2 if lane > 0 else None)
                else:
                    st = run_cell(m, t, rep, its, limit=limit, stop_evt=stop_lane2 if lane > 0 else None)
            finally:
                with qlock: RUNNING.discard((m, t, rep))
            if st == "stopped":   # lane stopped mid-cell (downgrade or 429 pause): hand the cell back to the queue
                with qlock: q.insert(0, (m, t, rep))
                return
            if PAUSE.is_set():
                return
            print(f"{C.iso()} CELL {m} {t} rep{rep} -> {st}", flush=True)

    def watchdog():
        while any(th.is_alive() for th in threads):
            if a.vendor == "anthropic" and not stop_lane2.is_set():
                n429 = sum(C.RATE["anthropic"].events)
                if n429 >= 5:
                    stop_lane2.set()
                    open(downgrade_flag, "w").write(f"{C.iso()} {n429} rate-limit errors in last 30 attempts; lanes 2->1\n")
                    print(f"{C.iso()} DOWNGRADE lanes->1 ({n429} x 429)", flush=True)
            if a.vendor == "openai" and a.lanes > 1 and not stop_lane2.is_set():
                nbad = sum(C.BAD["openai"].events)
                if nbad >= 5:   # timeouts / connection errors / empty returns in the last 30 attempts
                    stop_lane2.set()
                    open(os.path.join(RAW, "GPT_DOWNGRADE"), "w").write(
                        f"{C.iso()} {nbad} timeout/conn/empty attempts in last 30; lanes 2->1\n")
                    print(f"{C.iso()} GPT DOWNGRADE lanes->1 ({nbad} bad attempts)", flush=True)
            time.sleep(10)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(a.lanes)]
    for th in threads: th.start()
    wd = threading.Thread(target=watchdog, daemon=True); wd.start()
    for th in threads: th.join()
    if PAUSE.is_set():
        print(f"{C.iso()} PAUSED vendor={a.vendor} (429 streak); {len(q)} jobs left", flush=True)
        return
    open(os.path.join(RAW, f"{a.vendor}_{a.plan}.DONE"), "w").write(C.iso() + "\n")
    print(f"{C.iso()} ALL DONE vendor={a.vendor} plan={a.plan}", flush=True)


if __name__ == "__main__":
    main()
