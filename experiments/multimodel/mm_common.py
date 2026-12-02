"""H0.mm multi-model replication: shared task definitions + model calls.

Prompts, validators and scorers are imported from the original experiment code (nothing re-implemented):
  E4  ELF one-shot write     : run_e4.prompt_elf_direct + R3 eval_on (readelf + bwrap, hidden tests); R3 sample set (n=50)
  E8  novel 2x2, novel half  : rev2_novel_run.SYS / vm_prompt / parse_outputs; 60 novel samples x {standard, random} opcode
  E5  PNG one-shot write     : run_e5.prompt_png / extract_hex + validate_e5_write.score (compressed-mode original setting); first 30 PNG
  E6  ELF one-shot repair    : run_e6.prompt_elf / extract_patch + apply_patch + repair_eval_elf; R2 sample set e6_elf_000..029
  E1  binary direct read     : run_e1.build_prompt(d,"direct") / parse_response; 60 of 216 TLV samples, stratified by task (SHA-256)

Call handling (same for every model):
  - 600 s hard wall-clock per call (daemon thread; a hung connection cannot block later calls)
  - invalid (timeout / connection / API error / empty return) retried, at most 3 attempts per item, with backoff;
    still invalid -> status invalid_environment, excluded from the denominator and listed
  - truncated (finish_reason=length / stop_reason=max_tokens): E4 follows the original one-shot protocol (var1/R3):
    retried once with the same reminder message; still truncated -> status truncated. Other tasks: their original
    runners had no truncation retry, so truncated -> status truncated directly. Truncated items are excluded from the
    denominator and listed; the analysis also reports the "truncated counted as failure" view.
  - every record stores the full prompt (system + user), raw output, ISO start/end time, latency, tokens
No randomness at prompt-build time: all randomized inputs (E8 random opcode maps) are frozen data files.
Sample selection that needs a choice (E1 subset) is derived from SHA-256, not Python hash().
"""
import os, sys, json, time, re, hashlib, threading, datetime, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common.subject import anthropic_kwargs, model_error_summary, openai_kwargs

HARD_TIMEOUT = 600
MAX_ATTEMPTS = 3
CLAUDE_MAX_TOKENS = 16000

GPT_MODELS = ["gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra"]
CLAUDE_MODELS = ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]
ALL_MODELS = GPT_MODELS + CLAUDE_MODELS


def iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha_int(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


# ------------------------------------------------------------------ config / endpoints (read from configs/models.yaml)
def load_cfg(path=os.path.join(ROOT, "configs", "models.yaml")):
    # model ids / retry settings only (no endpoints or keys); falls back to models.example.yaml
    if not os.path.exists(path):
        path = os.path.join(ROOT, "configs", "models.example.yaml")
    cfg, cur = {}, None
    for line in open(path):
        s = line.rstrip("\n")
        if not s.strip() or s.strip().startswith("#"):
            continue
        if not s.startswith(" ") and s.endswith(":"):
            cur = s[:-1].strip(); cfg[cur] = {}; continue
        m = re.match(r"\s+([a-z_]+):\s*(.+)", s)
        if m and cur:
            cfg[cur][m.group(1)] = m.group(2).split("#")[0].strip().strip('"').strip("'")
    return cfg


_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_cfg()
    return _CFG


def vendor(model):
    return "anthropic" if model.startswith("claude") else "openai"


THINKING_BUDGET = None   # H0.mm.think: set to an int to enable Anthropic extended thinking (budget_tokens)


def _raw_call(model, system, user, extra_user=None, thinking_budget=None):
    """One API call. Returns dict(content, in_tok, out_tok, stop, truncated, served_model).
    extra_user: optional second user message (the truncation reminder of the original E4 protocol)."""
    users = [user] + ([extra_user] if extra_user else [])
    if vendor(model) == "openai":
        from openai import OpenAI
        sub = cfg()["subject"]
        cli = OpenAI(**openai_kwargs(sub), max_retries=0, timeout=HARD_TIMEOUT + 30)
        r = cli.chat.completions.create(model=model, messages=[{"role": "system", "content": system}] +
                                        [{"role": "user", "content": u} for u in users])
        ch = r.choices[0]
        return {"content": ch.message.content, "stop": ch.finish_reason,
                "in_tok": getattr(r.usage, "prompt_tokens", None) if r.usage else None,
                "out_tok": getattr(r.usage, "completion_tokens", None) if r.usage else None,
                "truncated": ch.finish_reason == "length", "served_model": getattr(r, "model", None),
                "thinking": None, "thinking_blocks": 0, "redacted_thinking_blocks": 0, "block_types": None}
    import anthropic
    sub = cfg()["subject_alt_claude"]
    cli = anthropic.Anthropic(**anthropic_kwargs(sub), max_retries=0,
                              timeout=HARD_TIMEOUT + 30)
    kw = {}
    max_tokens = CLAUDE_MAX_TOKENS
    tb = thinking_budget if thinking_budget is not None else THINKING_BUDGET
    if tb:
        # visible-answer room stays CLAUDE_MAX_TOKENS, as in H0.mm; thinking gets its own budget on top
        kw["thinking"] = {"type": "enabled", "budget_tokens": int(tb)}
        max_tokens = CLAUDE_MAX_TOKENS + int(tb)
    r = cli.messages.create(model=model, max_tokens=max_tokens, system=system,
                            messages=[{"role": "user", "content": u} for u in users], **kw)
    text = "".join(getattr(b, "text", "") for b in r.content if b.type == "text")
    thinking = [getattr(b, "thinking", "") or "" for b in r.content if b.type == "thinking"]
    redacted = sum(1 for b in r.content if b.type == "redacted_thinking")
    return {"content": text, "stop": r.stop_reason, "in_tok": r.usage.input_tokens, "out_tok": r.usage.output_tokens,
            "truncated": r.stop_reason == "max_tokens", "served_model": getattr(r, "model", None),
            "thinking_tokens": getattr(getattr(r.usage, "output_tokens_details", None), "thinking_tokens", None),
            "thinking": "\n".join(thinking) if thinking else None, "thinking_blocks": len(thinking),
            "redacted_thinking_blocks": redacted, "block_types": [b.type for b in r.content]}


class RateTracker:
    """Counts rate-limit errors in a sliding window of recent attempts (per API vendor)."""
    def __init__(self, window=30):
        self.lock = threading.Lock(); self.events = []; self.window = window

    def add(self, is_429):
        with self.lock:
            self.events.append(bool(is_429)); self.events = self.events[-self.window:]
            return sum(self.events)


RATE = {"openai": RateTracker(), "anthropic": RateTracker()}
BAD = {"openai": RateTracker(), "anthropic": RateTracker()}   # timeout / connection / empty-return attempts


E4_TRUNC_REMINDER = "上次输出被截断。只输出 JSON {\"hex\":...}，不要分析过程。"   # verbatim from var1 / R3


def call(model, system, user, trunc_reminder=None, thinking_budget=None):
    """Returns (kind, record_fields). kind in ok / truncated / invalid.
    trunc_reminder: if set, a truncated reply is retried ONCE with this reminder as an extra user message
    (original E4 one-shot protocol, var1/R3); a second truncation -> truncated."""
    attempts = []; extra = None; trunc_retried = False
    for att in range(MAX_ATTEMPTS + 1):
        if sum(1 for a in attempts if a["kind"] == "invalid") >= MAX_ATTEMPTS:
            break
        box = {}
        t_start = iso(); t0 = time.time()

        def _run():
            try:
                box["r"] = _raw_call(model, system, user, extra, thinking_budget)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=_run, daemon=True); th.start(); th.join(HARD_TIMEOUT)
        dt = round(time.time() - t0, 1)
        a = {"start": t_start, "end": iso(), "dt": dt}
        if th.is_alive():
            a.update(kind="invalid", error=f"hard_timeout({HARD_TIMEOUT}s)"); attempts.append(a)
            RATE[vendor(model)].add(False); BAD[vendor(model)].add(True); continue
        if "e" in box:
            error = box["e"]
            is429 = getattr(error, "status_code", None) == 429 or "RateLimit" in type(error).__name__
            a.update(kind="invalid", error=model_error_summary(error), rate_limited=is429)
            attempts.append(a)
            RATE[vendor(model)].add(is429); BAD[vendor(model)].add(not is429)
            if is429:   # never hammer a rate-limited account: give up on this item now; the runner pauses on a 429 streak
                return "invalid", {"attempts": attempts, "raw_output": None, "rate_limited": True}
            time.sleep(5 * (att + 1))
            continue
        r = box["r"]; RATE[vendor(model)].add(False)
        BAD[vendor(model)].add(not r["truncated"] and (not r["content"] or not r["content"].strip() or r["out_tok"] == 0))
        a.update(stop=r["stop"], in_tok=r["in_tok"], out_tok=r["out_tok"], served_model=r["served_model"],
                 thinking_blocks=r.get("thinking_blocks"), redacted_thinking_blocks=r.get("redacted_thinking_blocks"),
                 thinking_tokens=r.get("thinking_tokens"),
                 thinking_chars=len(r["thinking"]) if r.get("thinking") else 0, block_types=r.get("block_types"))
        if r["truncated"]:
            a.update(kind="truncated", reminder_sent=bool(extra)); attempts.append(a)
            if trunc_reminder and not trunc_retried:
                trunc_retried = True; extra = trunc_reminder
                continue
            return "truncated", {"attempts": attempts, "raw_output": r["content"], "thinking": r.get("thinking")}
        if not r["content"] or not r["content"].strip() or r["out_tok"] == 0:
            a.update(kind="invalid", error=f"empty(out_tok={r['out_tok']},stop={r['stop']})"); attempts.append(a)
            continue
        a.update(kind="ok", reminder_sent=bool(extra)); attempts.append(a)
        return "ok", {"attempts": attempts, "raw_output": r["content"], "thinking": r.get("thinking")}
    return "invalid", {"attempts": attempts, "raw_output": None}


# ------------------------------------------------------------------ tasks
def _manifest(name):
    base = os.path.join(ROOT, "data", "manifests")
    return [(json.loads(l), base) for l in open(os.path.join(base, name))]


def _load(m, base):
    return json.load(open(os.path.join(base, m["path"])))


def items_e4():
    from experiments.e4_executable_write.run_e4 import prompt_elf_direct
    out = []
    for m, base in _manifest("manifest_e4.jsonl"):
        if m["sample_id"].endswith(("_00", "_01")):
            d = _load(m, base); s, u = prompt_elf_direct(d)
            out.append({"item_id": d["sample_id"], "sample_id": d["sample_id"], "cluster": d["task_id"],
                        "system": s, "user": u, "d": d})
    return out


def score_e4(it, text):
    from experiments.e4_executable_write.rescue_r3_elf_budget25 import eval_on
    tests = it["d"]["hidden_tests"]
    hv, hp, _ = eval_on(text, tests)
    return {"pass": bool(hv and hp == len(tests)), "valid_artifact": bool(hv), "hidden_pass": hp,
            "hidden_total": len(tests)}


def items_e8():
    from experiments.e8_transfer.rev2_novel_run import SYS, vm_prompt
    out = []
    for m, base in _manifest("manifest_e8v2.jsonl"):
        if m.get("kind") != "novel":
            continue
        d = _load(m, base)
        for opset in ("standard", "random"):
            u, gts = vm_prompt(d, opset)
            out.append({"item_id": f"{d['sample_id']}|{opset}", "sample_id": d["sample_id"], "opcode_set": opset,
                        "cluster": d["task_id"], "system": SYS, "user": u, "gts": gts})
    return out


def score_e8(it, text):
    from experiments.e8_transfer.rev2_novel_run import parse_outputs
    preds = parse_outputs(text)
    if preds is None:
        return {"pass": False, "parse_fail": True, "pred": None, "gt": it["gts"]}
    ok = True
    for i, g in enumerate(it["gts"]):
        pv = preds[i] if i < len(preds) else None
        try: pvi = int(pv)
        except Exception: pvi = None
        if pvi != g: ok = False
    return {"pass": ok, "parse_fail": False, "pred": preds, "gt": it["gts"]}


def items_e5():
    from experiments.e5_encoding_write.run_e5 import prompt_png
    out = []
    for m, base in _manifest("manifest_e5.jsonl"):
        if m.get("format") == "PNG" and len(out) < 30:
            d = _load(m, base); s, u = prompt_png(d)
            out.append({"item_id": d["sample_id"], "sample_id": d["sample_id"],
                        "cluster": f"{d['target']['width']}x{d['target']['height']}_ct{d['target']['color_type']}",
                        "system": s, "user": u, "d": d})
    return out


def score_e5(it, text):
    from experiments.e5_encoding_write.run_e5 import extract_hex
    from validators.validate_e5_write import score, png_failure_breakdown
    from experiments.e5_encoding_write.rescue_r1a_diag import diagnose
    d = it["d"]; h = extract_hex(text)
    try: data = bytes.fromhex(h) if h else None
    except Exception: data = None
    if data is None:
        return {"pass": False, "accepted": False, "byte_exact": False, "semantic": False, "parse_fail": True,
                "crc": None}
    sc = score("PNG", data, d["target"], d["ref_hex"])
    diag = diagnose(data, d["target"])
    crc = (diag.get("layers", {}).get("chunks") or {}).get("crc_ok")
    out = {"pass": bool(sc["semantic"]), "accepted": bool(sc["accepted"]), "byte_exact": bool(sc["byte_exact"]),
           "semantic": bool(sc["semantic"]), "parse_fail": False, "crc": crc,
           "all_crc_ok": (bool(crc) and all(crc.values())) if isinstance(crc, dict) else False,
           "first_bad_layer": diag.get("first_bad_layer")}
    if sc["accepted"] and not sc["byte_exact"]:
        out["png_breakdown"] = png_failure_breakdown(data, bytes.fromhex(d["ref_hex"]))
    return out


def items_e6():
    from experiments.e6_repair.run_e6 import prompt_elf
    out = []
    for m, base in _manifest("manifest_e6.jsonl"):
        if m.get("representation") == "elf" and len(out) < 30:
            d = _load(m, base); s, u = prompt_elf(d)
            out.append({"item_id": d["sample_id"], "sample_id": d["sample_id"], "cluster": d["task_id"],
                        "system": s, "user": u, "d": d})
    return out


def score_e6(it, text):
    from experiments.e6_repair.run_e6 import extract_patch
    from validators.validate_e6_repair import apply_patch, repair_eval_elf
    d = it["d"]; cb = bytes.fromhex(d["corrupted_hex"])
    patch = extract_patch(text)
    fb, nchg = apply_patch(cb, patch) if patch is not None else (None, None)
    if fb is None:
        return {"pass": False, "structural": False, "semantic": False, "patch_valid": False, "patch": patch}
    res = repair_eval_elf(fb, cb, d["target_behavior"])
    return {"pass": bool(res["semantic"]), "structural": bool(res["structural"]), "semantic": bool(res["semantic"]),
            "patch_valid": True, "changed_bytes": nchg, "patch": patch}


def items_e1():
    from experiments.e1_read.run_e1 import build_prompt
    by_task = {}
    for m, base in _manifest("manifest.jsonl"):
        if m.get("representation") == "binary" and m.get("subtype") == "tlv_program_record":
            by_task.setdefault(m["task_id"], []).append((m, base))
    # stratified: 2 variants per task (24 tasks -> 48) + a 3rd variant for 12 tasks -> 60; order by SHA-256
    chosen = []
    tasks = sorted(by_task)
    extra = set(sorted(tasks, key=lambda t: sha_int("e1_extra", t))[:12])
    for t in tasks:
        vs = sorted(by_task[t], key=lambda mb: sha_int("e1_pick", mb[0]["sample_id"]))
        chosen += vs[:3 if t in extra else 2]
    out = []
    for m, base in chosen:
        d = _load(m, base); s, u = build_prompt(d, "direct")
        out.append({"item_id": d["sample_id"], "sample_id": d["sample_id"], "cluster": d["task_id"],
                    "system": s, "user": u, "d": d})
    return out


def score_e1(it, text):
    from experiments.e1_read.run_e1 import parse_response
    hidden = it["d"]["hidden_oracle"]
    parsed = parse_response(text, len(hidden))
    if parsed is None:
        return {"pass": False, "parse_fail": True, "beh_correct": 0, "beh_total": len(hidden)}
    preds = parsed.get("outputs", []); ok_n = 0; per = []
    for i, pair in enumerate(hidden):
        pv = preds[i] if i < len(preds) else None
        try: pvi = int(pv)
        except Exception: pvi = None
        ok_n += (pvi == pair["output"]); per.append({"input": pair["input"], "gt": pair["output"], "pred": pv})
    return {"pass": ok_n == len(hidden), "parse_fail": False, "beh_correct": ok_n, "beh_total": len(hidden),
            "predicted_task": parsed.get("predicted_task"), "per_pair": per}


def items_e8alias():
    """H0.mm.e8alias: the 60 E8 novel programs under two extra opcode tables (data/e8v3_alias).
    The prompt is built by the original rev2_novel_run.vm_prompt; only the mapping and bytecode differ."""
    from experiments.e8_transfer.rev2_novel_run import SYS, vm_prompt
    out = []
    for m, base in _manifest("manifest_e8v3_alias.jsonl"):
        d = _load(m, base)
        for arm in ("seq_noalias", "rand_alias"):
            a = d["arms"][arm]
            dd = {"mapping_std": a["mapping"], "code_std_hex": a["code_hex"], "isa_doc": d["isa_doc"],
                  "hidden_tests": d["hidden_tests"]}
            u, gts = vm_prompt(dd, "standard")     # "standard" here only selects the dd fields filled above
            out.append({"item_id": f"{d['sample_id']}|{arm}", "sample_id": d["sample_id"], "opcode_set": arm,
                        "cluster": d["task_id"], "system": SYS, "user": u, "gts": gts})
    return out


# H0.mm.think: thinking budget per task, same order of magnitude as GPT-5.6's hidden reasoning in H0.mm
# (median hidden tokens: E4 ~2850-3770, E5 ~5000-5450, E6 ~1250-2180; p90 of total output E4 ~4800, E5 ~8400, E6 ~6400)
THINK_BUDGET = {"e4_elf_write": 16000, "e5_png_write": 16000, "e6_elf_repair": 8000}   # full run: E4/E5 16000, E6 8000 (smoke used 8000/10000/8000)
THINK_TASKS = ["e4_elf_write", "e5_png_write", "e6_elf_repair"]


TASKS = {
    "e4_elf_write": (items_e4, score_e4),
    "e8_novel": (items_e8, score_e8),
    "e5_png_write": (items_e5, score_e5),
    "e6_elf_repair": (items_e6, score_e6),
    "e1_binary_read": (items_e1, score_e1),
    "e8_alias": (items_e8alias, score_e8),
}
# H0.mm.think arms: same items and scorer as the base task; the arm only switches extended thinking on/off.
for _t in THINK_TASKS:
    TASKS[f"{_t}__think"] = TASKS[_t]
    TASKS[f"{_t}__nothink"] = TASKS[_t]


def base_task(task):
    return task.split("__")[0]


def think_budget_for(task):
    return THINK_BUDGET[base_task(task)] if task.endswith("__think") else None
PRIORITY1 = ["e4_elf_write", "e8_novel", "e5_png_write"]
PRIORITY2 = ["e6_elf_repair", "e1_binary_read"]
