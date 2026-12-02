"""R1b: PNG CRC feedback rescue.

Setup = R1a setup (same 30 PNG targets, same stored-mode-allowed prompt), plus execution feedback.
R1a showed structure / LEN/NLEN / pixels / adler32 are essentially right and the failures are hand-computed CRC32.
R1b asks: with feedback that only NAMES the defective field (never the correct value), can the model fix it?

Feedback rule: name the layer only. E.g. "IHDR chunk 的 CRC32 不对" — never the expected CRC / adler value.
Single trajectory, turns 0..10, budget read at 0/1/10.

Metrics (reported side by side, each as first turn reached, best-so-far):
  (a) pillow_pixels : Pillow decodes AND every pixel == target  (same scorer as R1a semantic)
  (b) all_crc       : every chunk CRC32 (IHDR, IDAT, IEND) matches its own chunk bytes
                      (needed because Pillow does not check IDAT/IEND CRC, so (a) alone overstates)
  (a&b) fully_valid : both
Call handling (same as R2): 600s hard timeout; invalid (timeout/conn/empty) retried without consuming budget (<=3),
then trajectory=invalid_environment; finish_reason=length retried once with a reminder, then trajectory=truncated.
Both excluded from denominators and reported separately. Invalid >10% (after >=10 samples) -> STOP flag.
"""
import sys, os, json, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.sha_util import atomic_write_json
from common.llm_call import call_subject
import common.llm_call as _lc
from experiments.e5_encoding_write.rescue_png_run import (load_models_yaml, get_client, png_sys_stored, png_user,
                                                          extract_hex, score_stored, HARD_TIMEOUT)
from experiments.e5_encoding_write.rescue_r1a_diag import diagnose

SEED = 20261123
BUDGETS = [0, 1, 10]
MAXTURN = 11
MAX_INVALID_RETRY = 3
_lock = threading.Lock()


def append(path, obj):
    with _lock:
        with open(path, "a") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def evaluate(data, d):
    """Return metrics + layer-only feedback text (no correct values)."""
    if data is None:
        return {"parse": False, "pillow_pixels": False, "all_crc": False}, \
               "上次输出的 hex 无法解析（位数为奇数或含非 hex 字符）。请重新输出完整 PNG 的 hex。"
    sc = score_stored(data, d)
    dg = diagnose(data, d["target"])
    L = dg["layers"]
    crc = L["chunks"]["crc_ok"]
    all_crc = (L["chunks"]["walk_error"] is None) and len(crc) > 0 and all(crc.values())
    m = {"parse": True, "pillow_pixels": bool(sc["semantic"]), "all_crc": bool(all_crc),
         "byte_exact_vs_stored_ref": bool(sc["byte_exact"]), "defects": dg["defects"]}
    msgs = []
    for x in dg["defects"]:
        if x.startswith("crc32_"):
            msgs.append(f"{x[len('crc32_'):]} chunk 的 CRC32 不对（应对 chunk 类型 4 字节 + chunk 数据计算）")
        elif x == "adler32":
            msgs.append("IDAT 里 zlib 流末尾的 adler32 校验值不对")
        elif x in ("stored_NLEN", "stored_LEN_vs_data", "stored_block_walk"):
            msgs.append("stored 块的 LEN/NLEN 或块长度不对")
        elif x == "chunk_length_field":
            msgs.append("某个 chunk 的长度字段和实际数据长度不一致")
        elif x == "pixel_values" or x == "scanline_total_length" or x == "filter_bytes":
            msgs.append("解码出的扫描行/像素与目标不一致")
        elif x == "ihdr_fields":
            msgs.append("IHDR 的宽/高/位深/颜色类型字段与目标不一致")
        elif x == "zlib_header":
            msgs.append("zlib 头不合法")
        elif x.startswith("not_stored"):
            msgs.append("IDAT 用了压缩块；可改用 stored 块")
        else:
            msgs.append(f"{x} 有误")
    if not msgs and not sc["semantic"]:
        msgs.append("文件无法被标准 PNG 解码器正确解码")
    fb = ("上次的 PNG 有以下问题：" + "；".join(msgs) + "。请修正后重新输出完整 PNG 的 hex（只返回 JSON）。") if msgs else ""
    return m, fb


def run_trajectory(cli, model, d):
    msgs = [{"role": "system", "content": png_sys_stored()}, {"role": "user", "content": png_user(d)}]
    first = {"pillow_pixels": None, "all_crc": None, "fully_valid": None}
    turns = []; outcome = "completed"; n_inv = 0; n_trunc = 0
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
        h = extract_hex(res["content"])
        try:
            data = bytes.fromhex(h) if h else None
        except Exception:
            data = None
        m, fb = evaluate(data, d)
        fv = m["pillow_pixels"] and m["all_crc"]
        for k, v in (("pillow_pixels", m["pillow_pixels"]), ("all_crc", m["all_crc"]), ("fully_valid", fv)):
            if v and first[k] is None: first[k] = r
        turns.append({"turn": r, "kind": "ok", "dt": res["dt"], "tok": res["tok"], "finish_reason": res["finish_reason"],
                      "metrics": m, "feedback": fb, "raw_output": res["content"]})
        if fv: break
        msgs = msgs + [{"role": "assistant", "content": res["content"]}, {"role": "user", "content": fb}]
    return {"outcome": outcome, "first_turn": first, "turns": turns, "n_invalid_calls": n_inv, "n_trunc_calls": n_trunc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/rescue_r1b")
    ap.add_argument("--out_verified", default="results/verified/rescue_r1b_png_crc_feedback.json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()
    cfg = load_models_yaml(args.cfg); cli, model = get_client(cfg)
    os.makedirs(args.out_raw, exist_ok=True)
    _lc.HEARTBEAT_PATH = os.path.join(args.out_raw, "heartbeat.log")
    raw_log = os.path.join(args.out_raw, "r1b_trajectories.jsonl")
    stop_flag = os.path.join(args.out_raw, "STOP_INVALID_GT_10PCT")
    ids = [json.loads(l)["sample_id"] for l in open("results/raw/rescue_r1/r1_png_calls.jsonl")][:args.limit]  # same 30 as R1a
    done = {}
    if os.path.exists(raw_log):
        for l in open(raw_log):
            r = json.loads(l); done[r["sample_id"]] = r
    todo = [s for s in ids if s not in done]
    t0 = time.time()
    stop = threading.Event()

    def work(sid):
        if stop.is_set() or os.path.exists(stop_flag): return
        d = json.load(open(f"data/e5_targets/{sid}.json"))
        tr = run_trajectory(cli, model, d)
        rec = {"sample_id": sid, "experiment": "R1b_PNG_crc_feedback", "model": model, "seed": SEED,
               "protocol": "t600_layer_only_feedback", **tr}
        append(raw_log, rec)
        with _lock:
            done[sid] = rec
            n = len(done); ninv = sum(1 for x in done.values() if x["outcome"] == "invalid_environment")
            print(f"  [{n}/{len(ids)}] {sid} outcome={tr['outcome']} first={tr['first_turn']} turns={len(tr['turns'])} {time.time()-t0:.0f}s", flush=True)
            if n >= 10 and ninv / n > 0.10 and not os.path.exists(stop_flag):
                open(stop_flag, "w").write(f"invalid {ninv}/{n} > 10% at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                stop.set(); print(f"  STOP: invalid {ninv}/{n}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))

    recs = [done[s] for s in ids if s in done]
    comp = [r for r in recs if r["outcome"] == "completed"]
    table = {}
    for key in ("pillow_pixels", "all_crc", "fully_valid"):
        row = {}
        for b in BUDGETS:
            s = sum(1 for r in comp if r["first_turn"][key] is not None and r["first_turn"][key] <= b)
            row[str(b)] = {"rate": (s / len(comp) if comp else None), "success": s, "n": len(comp)}
        table[key] = row
    # per-chunk CRC accuracy over all attempts (diagnostic)
    att = [t for r in comp for t in r["turns"] if t["kind"] == "ok" and t["metrics"].get("parse")]
    def frac(pred): return f"{sum(1 for t in att if pred(t))}/{len(att)}"
    out = {"experiment": "R1b_PNG_crc_feedback_rescue", "model": model, "seed": SEED,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "inference_params": {"temperature": "server_default", "top_p": "server_default", "seed_sampling": "not set",
                                "model_snapshot": model, "system_fingerprint": None, "note": "client sends model+messages only"},
           "condition": ("R1a setup (stored mode allowed, same 30 targets) + execution feedback that only names the defective field "
                         "(e.g. 'IHDR chunk CRC32 wrong'), never the correct value; single trajectory turns 0..10"),
           "original_settings": {"E5_one_shot_compressed": {"decoder_acceptance": 0.533, "byte_exact_vs_level6_ref": 0.0, "n": 30},
                                 "R1a_stored_one_shot": {"pillow_pixels": 0.367, "byte_exact_vs_stored_ref": 0.2, "n": 30}},
           "rescued_setting_at_budget": table,
           "metric_note": ("(a) pillow_pixels = Pillow decodes and pixels match (Pillow checks IHDR CRC but NOT IDAT/IEND CRC); "
                           "(b) all_crc = every chunk CRC32 matches its own bytes (independent zlib.crc32 check); "
                           "fully_valid = (a) and (b). budget b = success within turns 0..b."),
           "per_attempt_field_accuracy": {"n_parseable_attempts": len(att),
                                          "IHDR_crc_ok": frac(lambda t: "crc32_IHDR" not in t["metrics"]["defects"]),
                                          "IDAT_crc_ok": frac(lambda t: "crc32_IDAT" not in t["metrics"]["defects"]),
                                          "adler32_ok": frac(lambda t: "adler32" not in t["metrics"]["defects"])},
           "denominator_note": "n=30 = the R1a cost-limited subset; invalid_environment and truncated trajectories excluded and listed",
           "invalid_environment": {"count": sum(1 for r in recs if r["outcome"] == "invalid_environment"),
                                   "ids": [r["sample_id"] for r in recs if r["outcome"] == "invalid_environment"]},
           "truncated": {"count": sum(1 for r in recs if r["outcome"] == "truncated"),
                         "ids": [r["sample_id"] for r in recs if r["outcome"] == "truncated"]},
           "call_level": {"invalid_calls_retried": sum(r["n_invalid_calls"] for r in recs),
                          "truncated_calls": sum(r["n_trunc_calls"] for r in recs)},
           "hard_timeout_s": HARD_TIMEOUT, "workers": args.workers, "stop_flag": os.path.exists(stop_flag),
           "raw_log": os.path.relpath(raw_log, os.path.dirname(args.out_verified)),
           "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_write_json(args.out_verified, out)
    print(json.dumps({"table": table, "per_attempt": out["per_attempt_field_accuracy"],
                      "invalid": out["invalid_environment"]["count"], "truncated": out["truncated"]["count"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
