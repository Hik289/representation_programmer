"""R3 'stop at the first fully public-passing turn' analysis (no model calls).

Reads the saved R3 trajectories (results/raw/rescue_r3/r3_trajectories.jsonl). For each trajectory it finds the first
turn whose artifact passes ALL public examples (public_pass == number of public examples of that task) and classifies
what a user who stopped there would have accepted:
  hidden_all_pass  : that turn also passes all hidden tests
  false_acceptance : that turn passes all public examples but fails at least one hidden test
  never_reached    : no turn within the 25-round budget passes all public examples
The public-example count is taken from the frozen task file (data/e4_tasks), not assumed.
Writes the result into results/verified/rescue_r3_elf_budget25.json under the new key `stop_at_first_public_pass`
(existing keys are not modified).

    python experiments/e4_executable_write/r3_stop_on_public.py
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "results", "raw", "rescue_r3", "r3_trajectories.jsonl")
OUT = os.path.join(ROOT, "results", "verified", "rescue_r3_elf_budget25.json")


def n_public(sample_id):
    base = os.path.join(ROOT, "data", "manifests")
    for l in open(os.path.join(base, "manifest_e4.jsonl")):
        m = json.loads(l)
        if m["sample_id"] == sample_id:
            return len(json.load(open(os.path.join(base, m["path"])))["public_examples"])
    raise KeyError(sample_id)


def main():
    rows = [json.loads(l) for l in open(RAW)]
    res = {"hidden_all_pass": 0, "false_acceptance": 0, "never_reached": 0}
    false_items, never_items, per_item = [], [], []
    excluded = []
    for r in rows:
        if r.get("outcome") != "completed":
            excluded.append({"sample_id": r["sample_id"], "outcome": r.get("outcome")})
            continue
        npub = n_public(r["sample_id"])
        hit = next((t for t in r["turns"] if t.get("kind") == "ok" and t.get("public_pass") == npub), None)
        if hit is None:
            res["never_reached"] += 1; never_items.append(r["sample_id"]); continue
        ok = bool(hit.get("valid")) and hit.get("hidden_pass") == hit.get("hidden_total")
        res["hidden_all_pass" if ok else "false_acceptance"] += 1
        rec = {"sample_id": r["sample_id"], "stop_turn": hit["turn"], "public_pass": f"{hit['public_pass']}/{npub}",
               "hidden_pass": f"{hit['hidden_pass']}/{hit['hidden_total']}", "accepted_correctly": ok}
        per_item.append(rec)
        if not ok: false_items.append(rec)
    n = sum(res.values())
    field = {
        "definition": ("stop at the first turn whose artifact passes all public examples (public_pass == number of public "
                       "examples of the task); classify that turn by the hidden tests"),
        "source": "results/raw/rescue_r3/r3_trajectories.jsonl (no model calls)",
        "script": "experiments/e4_executable_write/r3_stop_on_public.py",
        "n_trajectories": n, "counts": res,
        "rates": {k: round(v / n, 4) for k, v in res.items()} if n else None,
        "false_acceptances": false_items, "never_reached_items": never_items,
        "excluded_trajectories": excluded,
        "stop_turn_histogram": {str(k): sum(1 for p in per_item if p["stop_turn"] == k)
                                for k in sorted({p["stop_turn"] for p in per_item})},
        "computed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    d = json.load(open(OUT))
    d["stop_at_first_public_pass"] = field
    tmp = OUT + ".tmp"
    json.dump(d, open(tmp, "w"), ensure_ascii=False, indent=2); os.replace(tmp, OUT)
    print(json.dumps({k: field[k] for k in ("n_trajectories", "counts", "false_acceptances", "never_reached_items",
                                            "excluded_trajectories", "stop_turn_histogram")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
