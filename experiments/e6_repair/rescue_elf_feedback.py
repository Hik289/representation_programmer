"""R2: E6 ELF semantic-repair rescue — feedback budget 0/1/10 (single trajectory).

Reuses E6 ELF bugs + patch apply + bwrap execution + E7 feedback protocol.
Original E6 one-shot semantic repair = 0.63 (kept as the "original setting" column).

Call outcome handling:
  - per-call hard timeout 600s (calls legitimately take 4-8 min).
  - timeout / connection error / empty -> invalid turn: retried WITHOUT consuming budget (<=3 per turn).
    If a turn cannot get a valid response -> whole trajectory = invalid_environment (excluded from denominator).
  - finish_reason == "length" -> truncated turn: retried once WITHOUT consuming budget with a
    "output only the JSON patch" reminder. If still truncated -> trajectory = truncated (excluded, reported separately).
  - Stop rule: if invalid share > 10% after >=10 samples -> write STOP flag and exit.
"""
import sys, os, json, time, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import openai_kwargs  # endpoint/key from env vars
from common.sha_util import append_jsonl, atomic_write_json
from common.llm_call import call_subject
from validators.validate_e6_repair import apply_patch, repair_eval_elf
from validators.validate_e4_artifacts import elf_run_sandboxed, temporary_elf_path

SEED = 20261123
BUDGETS = [0, 1, 10]
MAXTURN = 11            # turns 0..10
HARD_TIMEOUT = 600
MAX_INVALID_RETRY = 3


def load_models_yaml(path):
    cfg = {}; cur = None
    for line in open(path):
        s = line.rstrip("\n")
        if not s.strip() or s.strip().startswith("#"): continue
        if not s.startswith(" ") and s.endswith(":"): cur = s[:-1].strip(); cfg[cur] = {}; continue
        m = re.match(r"\s+([a-z_]+):\s*(.+)", s)
        if m and cur:
            k, v = m.group(1), m.group(2).strip(); v = v.split("#")[0].strip().strip('"').strip("'"); cfg[cur][k] = v
    return cfg


def get_client(cfg):
    from openai import OpenAI
    sub = cfg["subject"]
    # SDK-level timeout slightly above the hard timeout; retries handled by call_subject
    return OpenAI(**openai_kwargs(sub), max_retries=2, timeout=HARD_TIMEOUT + 30), sub["id"]


def extract_patch(text):
    if not text: return None
    cands = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    first = text.find("{"); last = text.rfind("}")
    if first != -1 and last > first: cands.append(text[first:last + 1])
    for c in cands:
        try:
            o = json.loads(c)
            if "patch" in o and isinstance(o["patch"], list): return o["patch"]
        except Exception:
            continue
    return None


def hexsp(h):
    return "\n".join(f"[{i // 2:5d}] {h[i:i + 32]}" for i in range(0, len(h), 32))


SYS = "你是 x86-64 ELF 修复专家。定位错误机器码字节输出最小补丁 (offset+new_bytes), 不输出整文件。只返回 JSON。"


def run_trajectory(cli, model, d):
    tb = "; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe = d["one_failing_example"]
    cb = bytes.fromhex(d["corrupted_hex"])
    usr = (f"损坏 ELF (hex, [n]=offset):\n{hexsp(d['corrupted_hex'])}\n目标行为: {tb}\n"
           f"失败: {fe['input']}应得{fe['expected']}当前{fe['got']}\n"
           f'只返回 JSON: {{"patch":[{{"offset":<int>,"new_bytes":"<hex>"}}]}}')
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": usr}]
    tests = d["target_behavior"]
    turns = []; success_turn = None; outcome = "completed"
    n_invalid_calls = 0; n_trunc_calls = 0
    for r in range(MAXTURN):
        # get one valid response for this turn (invalid / truncated retries do NOT consume budget)
        res = None; trunc_retried = False; inv = 0
        while True:
            res = call_subject(cli, model, msgs, hard_timeout=HARD_TIMEOUT)
            if res["kind"] == "invalid":
                n_invalid_calls += 1; inv += 1
                if inv >= MAX_INVALID_RETRY: break
                continue
            if res["kind"] == "truncated":
                n_trunc_calls += 1
                if trunc_retried: break
                trunc_retried = True
                msgs = msgs + [{"role": "user", "content": "上次输出被截断。只输出 JSON 补丁, 不要分析过程。"}]
                continue
            break
        if res["kind"] == "invalid":
            outcome = "invalid_environment"; turns.append({"turn": r, "kind": "invalid", "error": res["error"]}); break
        if res["kind"] == "truncated":
            outcome = "truncated"; turns.append({"turn": r, "kind": "truncated", "tok": res["tok"]}); break
        content = res["content"]
        patch = extract_patch(content)
        fb, _ = apply_patch(cb, patch) if patch is not None else (None, None)
        if fb is None:
            turns.append({"turn": r, "kind": "ok", "valid_patch": False, "tok": res["tok"], "dt": res["dt"]})
            msgs = msgs + [{"role": "assistant", "content": content},
                           {"role": "user", "content": "补丁非法或无法应用, 请重新给 (offset+new_bytes hex, 就地替换)。"}]
            continue
        ev = repair_eval_elf(fb, cb, tests)  # real bwrap execution of hidden tests
        pf = []
        with temporary_elf_path(fb) as elf:
            pub = tests[:3]; outs = elf_run_sandboxed(elf, [t["input"] for t in pub])
            if outs:
                for i, t in enumerate(pub):
                    if outs[i] != t["output"]: pf.append({"input": t["input"], "expected": t["output"], "got": outs[i]})
            elif not ev["structural"]:
                pf = [{"note": "产物无法加载/执行"}]
        turns.append({"turn": r, "kind": "ok", "valid_patch": True, "structural": ev["structural"],
                      "semantic": ev["semantic"], "tok": res["tok"], "dt": res["dt"]})
        if ev["semantic"]:
            success_turn = r; break
        msgs = msgs + [{"role": "assistant", "content": content},
                       {"role": "user", "content": f"修复后: {'可加载' if ev['structural'] else '不可加载'}; 公开测试失败: {pf[:3]}。请修正补丁后重试。"}]
    return {"success_turn": success_turn, "outcome": outcome, "turns": turns,
            "n_invalid_calls": n_invalid_calls, "n_trunc_calls": n_trunc_calls}


def run(cfg_path, out_raw, out_verified, limit=0, verbose=True):
    cfg = load_models_yaml(cfg_path); cli, model = get_client(cfg)
    os.makedirs(out_raw, exist_ok=True)
    samples = []
    for l in open("data/manifests/manifest_e6.jsonl"):
        m = json.loads(l)
        if m.get("representation") == "elf":
            samples.append(json.load(open(os.path.join("data/manifests", m["path"]))))
    if limit: samples = samples[:limit]
    raw_log = os.path.join(out_raw, "r2_elf_calls.jsonl")
    stop_flag = os.path.join(out_raw, "STOP_INVALID_GT_10PCT")
    import common.llm_call as _lc
    _lc.HEARTBEAT_PATH = os.path.join(out_raw, "heartbeat.log")

    def load_done():
        done = {}
        if os.path.exists(raw_log):
            for l in open(raw_log):
                try: r = json.loads(l)
                except Exception: continue
                done[r["sample_id"]] = r
        return done

    done = load_done()
    t0 = time.time()
    for i, d in enumerate(samples):
        if d["sample_id"] in done: continue
        tr = run_trajectory(cli, model, d)
        st = tr["success_turn"]
        rec = {"run_id": f"r2_elf_seed{SEED}", "sample_id": d["sample_id"], "experiment": "R2_ELF_rescue",
               "model": model, "seed": SEED, "hard_timeout_s": HARD_TIMEOUT,
               "outcome": tr["outcome"], "success_turn": st, "turns_n": len(tr["turns"]), "turns": tr["turns"],
               "n_invalid_calls": tr["n_invalid_calls"], "n_trunc_calls": tr["n_trunc_calls"],
               "budgets": ({str(b): (st is not None and st <= b) for b in BUDGETS} if tr["outcome"] == "completed" else None)}
        append_jsonl(raw_log, rec)
        done[d["sample_id"]] = rec
        n_proc = len(done); n_inv = sum(1 for r in done.values() if r.get("outcome") == "invalid_environment")
        if verbose: print(f"  [{n_proc}/{len(samples)}] {d['sample_id']} outcome={tr['outcome']} success_turn={st} {time.time() - t0:.0f}s", flush=True)
        if n_proc >= 10 and n_inv / n_proc > 0.10:
            open(stop_flag, "w").write(f"invalid {n_inv}/{n_proc} > 10% at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            print(f"  STOP: invalid {n_inv}/{n_proc} > 10%", flush=True)
            break

    # aggregate (only records produced under the current protocol; legacy records lack 'outcome')
    recs = [r for r in load_done().values() if r["sample_id"] in {s["sample_id"] for s in samples}]
    completed = [r for r in recs if r.get("outcome", "completed") == "completed"]
    invalid = [r for r in recs if r.get("outcome") == "invalid_environment"]
    trunc = [r for r in recs if r.get("outcome") == "truncated"]
    table = {}
    for b in BUDGETS:
        n = len(completed)
        s = sum(1 for r in completed if r["success_turn"] is not None and r["success_turn"] <= b)
        table[str(b)] = {"rate": (s / n if n else None), "success": s, "n": n}
    out = {"experiment": "R2_ELF_semantic_repair_rescue", "model": model, "seed": SEED,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "inference_params": {"temperature": "server_default", "top_p": "server_default", "seed_sampling": "not set",
                                "model_snapshot": model, "system_fingerprint": None,
                                "note": "client sends model+messages only"},
           "condition": "ELF semantic repair with execution feedback (patch-based, single trajectory, budget 0/1/10)",
           "original_setting": {"name": "E6 one-shot (no feedback)", "semantic_repair": 0.63, "n": 100},
           "rescued_setting": {"name": "with feedback @budget", "semantic_repair_at_budget": table},
           "denominator_note": "n=30 cost-limited subset of the 100 E6 ELF bugs (first 30 by manifest order); budget0 here is the same one-shot condition re-run on this subset",
           "invalid_environment": {"count": len(invalid), "ids": [r["sample_id"] for r in invalid],
                                   "note": "timeout/connection/empty after retries; excluded from denominator"},
           "truncated": {"count": len(trunc), "ids": [r["sample_id"] for r in trunc],
                         "note": "finish_reason=length even after a retry; excluded from denominator, not counted as wrong"},
           "call_level": {"invalid_calls_retried": sum(r.get("n_invalid_calls", 0) for r in recs),
                          "truncated_calls": sum(r.get("n_trunc_calls", 0) for r in recs)},
           "hard_timeout_s": HARD_TIMEOUT,
           "stop_flag": os.path.exists(stop_flag),
           "raw_log": os.path.relpath(raw_log, os.path.dirname(out_verified)),
           "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_write_json(out_verified, out)
    if verbose:
        print("\n[R2] " + " ".join(f"b{b}={table[str(b)]['rate']:.3f}({table[str(b)]['success']}/{table[str(b)]['n']})" if table[str(b)]['rate'] is not None else f"b{b}=NA" for b in BUDGETS)
              + f" invalid={len(invalid)} truncated={len(trunc)}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/rescue_r2")
    ap.add_argument("--out_verified", default="results/verified/rescue_r2_elf.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run(args.cfg, args.out_raw, args.out_verified, limit=args.limit)
