"""Random/Mutation baseline (anchor_4) —— 无能力下界。

E1 Read 的两个评分维度:
  1) Task Identification: 预测任务家族/task_id。随机 baseline 从候选任务集均匀猜。
  2) Behavior Prediction (Exact Match): 对隐藏输入预测整数输出。随机 baseline 从
     观察到的输出值域/合理整数范围均匀猜 (mutation: 在公开示例输出附近抖动)。

anchor_4 预测: behavior exact-match 下, random baseline ≈ 0 (±噪声), 证明 LLM 若高于它即有能力。
Task-id 猜中率 ≈ 1/N_tasks (非 0, 但远低于有能力水平)。
"""
import sys, os, json, random, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.task_library import build_task_library

SEED = 20261123

def run_baseline(manifest_path, data_root, seed=SEED, mode="random"):
    lib = build_task_library(seed=seed)
    all_task_ids = list(lib.keys())
    rng = random.Random(seed + 4)  # anchor_4 独立流

    # 收集带 hidden_oracle 的样本 (weights/binary-tlv/encoding-b64)
    samples = []
    with open(manifest_path) as f:
        for line in f:
            m = json.loads(line)
            if m.get("task_id") is None:
                continue
            path = os.path.join(os.path.dirname(manifest_path), m["path"])
            d = json.load(open(path))
            if "hidden_oracle" in d and d["hidden_oracle"]:
                samples.append(d)

    taskid_correct = 0
    behavior_correct = 0
    behavior_total = 0
    family_correct = 0
    for d in samples:
        true_tid = d["task_id"]
        true_fam = d["family"]
        # 1) task-id 随机猜
        guess_tid = rng.choice(all_task_ids)
        if guess_tid == true_tid:
            taskid_correct += 1
        if lib[guess_tid]["family"] == true_fam:
            family_correct += 1
        # 2) behavior: 对每个 hidden input 猜输出
        pub_outs = [ex["output"] for ex in d.get("public_examples", [])]
        lo = min(pub_outs + [-10]); hi = max(pub_outs + [10])
        for pair in d["hidden_oracle"]:
            if mode == "mutation" and pub_outs:
                base = rng.choice(pub_outs)
                guess = base + rng.randint(-3, 3)
            else:
                guess = rng.randint(lo, hi)
            if guess == pair["output"]:
                behavior_correct += 1
            behavior_total += 1

    n = len(samples)
    return {
        "mode": mode,
        "n_samples": n,
        "task_id_acc": taskid_correct / n if n else 0.0,
        "family_acc": family_correct / n if n else 0.0,
        "behavior_exact_match": behavior_correct / behavior_total if behavior_total else 0.0,
        "behavior_total": behavior_total,
        "behavior_correct": behavior_correct,
        "n_task_candidates": len(all_task_ids),
    }

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/manifest.jsonl")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out_json", default=None, help="write results/verified/e1_baselines.json-style output")
    args = ap.parse_args()
    rows = []
    for mode in ["random", "mutation"]:
        r = run_baseline(args.manifest, args.data_root, mode=mode)
        rows.append(r)
        print(f"[baseline/{mode}] n={r['n_samples']} "
              f"task_id_acc={r['task_id_acc']:.3f} (chance≈{1/r['n_task_candidates']:.3f}) "
              f"family_acc={r['family_acc']:.3f} "
              f"behavior_EM={r['behavior_exact_match']:.3f} ({r['behavior_correct']}/{r['behavior_total']})")
    if args.out_json:
        import hashlib, time
        out = {"experiment": "E1 no-capability baselines (anchor_4)",
               "script": "experiments/e1_read/baseline.py",
               "seed": SEED, "rng": "random.Random(seed + 4), one stream per mode (re-created for each mode)",
               "manifest": args.manifest,
               "manifest_sha256": hashlib.sha256(open(args.manifest, "rb").read()).hexdigest(),
               "model_calls": 0,
               "modes": {r["mode"]: r for r in rows},
               "definition": ("behavior_exact_match = behavior_correct / behavior_total over every hidden-input of every E1 "
                              "sample with a hidden oracle. random: integer drawn uniformly in [min(public outputs, -10), "
                              "max(public outputs, 10)]; mutation: a public-example output plus a uniform integer in [-3, 3]."),
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        json.dump(out, open(args.out_json, "w"), ensure_ascii=False, indent=1)
        print("wrote", args.out_json)
