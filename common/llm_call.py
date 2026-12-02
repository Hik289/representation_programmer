"""Shared subject-call helper for RESCUE runs.

- Each call runs in its own daemon thread, joined with a hard timeout (default 600s).
  A hung connection therefore cannot block later calls (the old ThreadPoolExecutor(max_workers=1)
  version queued every subsequent call behind a stuck thread).
- Returns finish_reason so callers can separate output truncation (finish_reason == "length")
  from wrong answers.
- Outcome kinds:
    "ok"         : non-empty content, finish_reason != length
    "truncated"  : finish_reason == "length" (hit output cap; NOT a wrong answer)
    "invalid"    : timeout / connection error / empty return (invalid_environment)
"""
import threading, time

from common.subject import model_error_summary


HEARTBEAT_PATH = None  # set by the runner; touched after every call attempt (an external watchdog may watch its mtime)


def _beat(tag):
    if HEARTBEAT_PATH:
        try:
            with open(HEARTBEAT_PATH, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {tag}\n")
        except Exception:
            pass


def call_subject(cli, model, messages, hard_timeout=600, retries=1):
    _beat("call_start")
    last_err = None
    for att in range(retries + 1):
        box = {}

        def _run():
            try:
                box["r"] = cli.chat.completions.create(model=model, messages=messages)
            except Exception as e:  # noqa: BLE001
                box["e"] = e

        t0 = time.time()
        th = threading.Thread(target=_run, daemon=True)
        th.start()
        th.join(hard_timeout)
        dt = round(time.time() - t0, 1)
        _beat(f"call_end dt={dt} alive={th.is_alive()}")
        if th.is_alive():
            last_err = f"hard_timeout({hard_timeout}s)"
            continue  # abandon the stuck thread; daemon, will not block later calls
        if "e" in box:
            last_err = model_error_summary(box["e"])
            time.sleep(2 * (att + 1))
            continue
        r = box["r"]
        ch = r.choices[0]
        msg = ch.message.content
        fr = getattr(ch, "finish_reason", None)
        tok = getattr(r.usage, "completion_tokens", None) if r.usage else None
        if fr == "length":
            return {"kind": "truncated", "content": msg, "tok": tok, "finish_reason": fr, "dt": dt, "error": None}
        if not msg or not msg.strip() or tok == 0:
            last_err = f"empty(tok={tok},finish={fr})"
            continue
        return {"kind": "ok", "content": msg, "tok": tok, "finish_reason": fr, "dt": dt, "error": None}
    return {"kind": "invalid", "content": None, "tok": None, "finish_reason": None, "dt": None, "error": last_err}
