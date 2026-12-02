"""R1a failure diagnosis.

The original R1a run did not store model outputs, so the 19 failures cannot be inspected directly.
This script re-runs those 19 samples with the IDENTICAL R1a prompt (same system/user text, 600s timeout),
stores the raw model output, and diagnoses each output layer by layer with an independent parser
(no reliance on Pillow's leniency):

  L0 extraction : could a hex payload be extracted from the reply? (harness-side)
  L1 signature  : 8-byte PNG signature
  L2 chunks     : chunk walk (length fields consistent with file size), chunk types, CRC32 per chunk
  L3 IHDR       : width/height/bitdepth/colortype vs target
  L4 zlib       : header (CMF/FLG, FCHECK), DEFLATE block types (stored vs compressed),
                  stored LEN/NLEN consistency, adler32 vs decompressed payload
  L5 scanlines  : payload length == h*(1+w*ch), filter bytes, pixel values vs target
  Pillow        : decode result + exception text (what the scorer actually used)

Note: these are NEW samples from the same prompt (model is stochastic), not the original failed outputs.
"""
import sys, os, io, json, re, struct, zlib, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.sha_util import append_jsonl, atomic_write_json
from common.llm_call import call_subject
import common.llm_call as _lc
from experiments.e5_encoding_write.rescue_png_run import (load_models_yaml, get_client, png_sys_stored, png_user,
                                                          extract_hex, score_stored, HARD_TIMEOUT)
from experiments.e5_encoding_write.rescue_png_stored import make_stored_png

SIG = b"\x89PNG\r\n\x1a\n"


def parse_deflate_blocks(z):
    """Walk DEFLATE blocks of a zlib payload (after 2-byte header). Only fully parses stored blocks;
    for compressed blocks records BTYPE and stops (cannot walk Huffman without decoding)."""
    out = {"blocks": [], "stored_payload": b"", "all_stored": True, "error": None, "bytes_after_blocks": None}
    p = 2
    try:
        while True:
            hdr = z[p]
            bfinal = hdr & 1
            btype = (hdr >> 1) & 3
            blk = {"offset": p, "hdr_byte": hdr, "bfinal": bfinal, "btype": btype}
            if btype != 0:
                out["all_stored"] = False
                out["blocks"].append(blk)
                break
            # stored: rest of header byte ignored, then LEN NLEN (little-endian), byte-aligned
            ln = struct.unpack("<H", z[p + 1:p + 3])[0]
            nln = struct.unpack("<H", z[p + 3:p + 5])[0]
            blk.update({"LEN": ln, "NLEN": nln, "nlen_ok": nln == ((~ln) & 0xFFFF)})
            data = z[p + 5:p + 5 + ln]
            blk["data_len_available"] = len(data)
            out["stored_payload"] += data
            out["blocks"].append(blk)
            p = p + 5 + ln
            if bfinal: break
            if p >= len(z): out["error"] = "ran out of bytes before BFINAL block"; break
        out["bytes_after_blocks"] = len(z) - p
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def diagnose(data, target):
    d = {"layers": {}, "first_bad_layer": None}
    L = d["layers"]
    def bad(name):
        if d["first_bad_layer"] is None: d["first_bad_layer"] = name
    # Pillow (what scorer uses)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data)); im.load()
        L["pillow"] = {"ok": True, "size": im.size, "mode": im.mode}
    except Exception as e:
        L["pillow"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}
    # L1 signature
    L["signature"] = {"ok": data[:8] == SIG, "got": data[:8].hex()}
    if data[:8] != SIG: bad("L1_signature")
    # L2 chunks
    chunks = []; off = 8; walk_err = None
    while off < len(data):
        if off + 8 > len(data): walk_err = f"truncated chunk header at {off}"; break
        ln = struct.unpack(">I", data[off:off + 4])[0]; tp = data[off + 4:off + 8]
        if off + 12 + ln > len(data): walk_err = f"chunk {tp!r} length {ln} exceeds file (off {off}, size {len(data)})"; break
        body = data[off + 8:off + 8 + ln]; crc = struct.unpack(">I", data[off + 8 + ln:off + 12 + ln])[0]
        chunks.append({"type": tp.decode("latin1"), "len": ln, "crc_ok": crc == (zlib.crc32(tp + body) & 0xFFFFFFFF), "body": body})
        off += 12 + ln
    L["chunks"] = {"walk_error": walk_err, "types": [c["type"] for c in chunks],
                   "crc_ok": {f"{i}:{c['type']}": c["crc_ok"] for i, c in enumerate(chunks)},
                   "trailing_bytes": (len(data) - off) if walk_err is None else None}
    if walk_err: bad("L2_chunk_length")
    elif [c["type"] for c in chunks][:1] != ["IHDR"] or "IDAT" not in [c["type"] for c in chunks] or [c["type"] for c in chunks][-1:] != ["IEND"]:
        bad("L2_chunk_types")
    elif not all(c["crc_ok"] for c in chunks):
        bad("L2_chunk_crc")
    # L3 IHDR
    ih = next((c for c in chunks if c["type"] == "IHDR"), None)
    if ih and ih["len"] == 13:
        w, h, bd, ct, cm, fm, im_ = struct.unpack(">IIBBBBB", ih["body"])
        exp = (target["width"], target["height"], 8, target["color_type"], 0, 0, 0)
        L["ihdr"] = {"got": [w, h, bd, ct, cm, fm, im_], "expected": list(exp), "ok": (w, h, bd, ct, cm, fm, im_) == exp}
        if not L["ihdr"]["ok"]: bad("L3_ihdr")
    else:
        L["ihdr"] = {"ok": False, "note": "missing or wrong-length IHDR"}; bad("L3_ihdr")
    # L4 zlib
    z = b"".join(c["body"] for c in chunks if c["type"] == "IDAT")
    zl = {}
    if len(z) >= 2:
        cmf, flg = z[0], z[1]
        zl["header"] = z[:2].hex(); zl["header_ok"] = ((cmf * 256 + flg) % 31 == 0) and (cmf & 0x0F) == 8 and not (flg & 0x20)
        blocks = parse_deflate_blocks(z)
        zl["all_stored"] = blocks["all_stored"]
        zl["btypes"] = [b["btype"] for b in blocks["blocks"]]
        zl["stored_blocks"] = [{k: v for k, v in b.items() if k in ("hdr_byte", "bfinal", "LEN", "NLEN", "nlen_ok", "data_len_available")} for b in blocks["blocks"] if b["btype"] == 0]
        zl["walk_error"] = blocks["error"]
        try:
            payload = zlib.decompress(z); zl["zlib_decompress_ok"] = True
        except Exception as e:
            payload = None; zl["zlib_decompress_ok"] = False; zl["zlib_error"] = f"{type(e).__name__}: {str(e)[:100]}"
        # adler32 check on the stored payload (works even when decompress fails due to adler mismatch)
        if blocks["all_stored"] and blocks["error"] is None and blocks["bytes_after_blocks"] is not None:
            sp = blocks["stored_payload"]
            tail = z[len(z) - blocks["bytes_after_blocks"]:]
            zl["adler_tail_len"] = len(tail)
            if len(tail) == 4:
                zl["adler_got"] = tail.hex(); zl["adler_correct"] = struct.pack(">I", zlib.adler32(sp) & 0xFFFFFFFF).hex()
                zl["adler_ok"] = zl["adler_got"] == zl["adler_correct"]
            if payload is None: payload = sp
        if not zl["header_ok"]: bad("L4_zlib_header")
        elif not blocks["all_stored"]: bad("L4_not_stored(compressed_block)")
        elif blocks["error"] or not all(b.get("nlen_ok", True) for b in blocks["blocks"]) or any(b.get("data_len_available", 0) != b.get("LEN", 0) for b in blocks["blocks"] if b["btype"] == 0):
            bad("L4_stored_LEN_NLEN")
        elif zl.get("adler_ok") is False or zl.get("adler_tail_len") not in (4, None):
            bad("L4_adler32")
    else:
        zl["note"] = "no IDAT payload"; payload = None; bad("L4_zlib_missing")
    L["zlib"] = zl
    # L5 scanlines / pixels
    ch = {0: 1, 2: 3}[target["color_type"]]; w, h = target["width"], target["height"]
    sl = {"expected_len": h * (1 + w * ch)}
    if payload is not None:
        sl["got_len"] = len(payload); sl["len_ok"] = len(payload) == sl["expected_len"]
        if sl["len_ok"]:
            rows = [payload[r * (1 + w * ch):(r + 1) * (1 + w * ch)] for r in range(h)]
            sl["filter_bytes"] = [row[0] for row in rows]
            px_bad = 0; first = None
            for y, row in enumerate(rows):
                for x in range(w):
                    got = row[1 + x * ch] if ch == 1 else tuple(row[1 + x * ch:1 + x * ch + 3])
                    exp = target["pixels"][y][x] if ch == 1 else tuple(target["pixels"][y][x])
                    if got != exp:
                        px_bad += 1
                        if first is None: first = {"x": x, "y": y, "got": got, "exp": exp}
            sl["pixel_mismatches"] = px_bad; sl["first_mismatch"] = first
            if any(f != 0 for f in sl["filter_bytes"]): bad("L5_filter_bytes")
            elif px_bad: bad("L5_pixels")
        else:
            bad("L5_scanline_len")
    L["scanlines"] = sl
    # Independent defect flags (a sample can have several). A "first bad layer" chain is misleading:
    # any wrong byte inside IDAT also breaks the IDAT CRC, which would mask the real defect underneath.
    zl = L.get("zlib", {})
    defects = []
    if not L["signature"]["ok"]: defects.append("signature")
    if L["chunks"]["walk_error"]: defects.append("chunk_length_field")
    else:
        if [c for c in L["chunks"]["types"]][:1] != ["IHDR"] or "IDAT" not in L["chunks"]["types"] or L["chunks"]["types"][-1:] != ["IEND"]:
            defects.append("chunk_types")
        for k, v in L["chunks"]["crc_ok"].items():
            if not v: defects.append("crc32_" + k.split(":")[1])
    if not L["ihdr"].get("ok"): defects.append("ihdr_fields")
    if zl.get("header_ok") is False: defects.append("zlib_header")
    if zl.get("all_stored") is False: defects.append("not_stored_mode(compressed_deflate)")
    if zl.get("walk_error"): defects.append("stored_block_walk")
    if any(b.get("nlen_ok") is False for b in zl.get("stored_blocks", [])): defects.append("stored_NLEN")
    if any(b.get("data_len_available") != b.get("LEN") for b in zl.get("stored_blocks", [])): defects.append("stored_LEN_vs_data")
    if zl.get("adler_ok") is False: defects.append("adler32")
    if zl.get("adler_tail_len") not in (4, None): defects.append("adler32_tail_length")
    if sl.get("len_ok") is False: defects.append("scanline_total_length")
    if sl.get("filter_bytes") and any(f != 0 for f in sl["filter_bytes"]): defects.append("filter_bytes")
    if sl.get("pixel_mismatches"): defects.append("pixel_values")
    d["defects"] = defects
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/rescue_r1_diag")
    ap.add_argument("--out_verified", default="results/verified/rescue_r1_png_diag.json")
    args = ap.parse_args()
    cfg = load_models_yaml(args.cfg); cli, model = get_client(cfg)
    os.makedirs(args.out_raw, exist_ok=True)
    _lc.HEARTBEAT_PATH = os.path.join(args.out_raw, "heartbeat.log")
    raw_log = os.path.join(args.out_raw, "r1_diag_calls.jsonl")
    orig = [json.loads(l) for l in open("results/raw/rescue_r1/r1_png_calls.jsonl")]
    fail_ids = [r["sample_id"] for r in orig if r["status"] == "valid_failure"]
    done = {}
    if os.path.exists(raw_log):
        for l in open(raw_log):
            r = json.loads(l); done[r["sample_id"]] = r
    for sid in fail_ids:
        if sid in done: continue
        d = json.load(open(f"data/e5_targets/{sid}.json"))
        msgs = [{"role": "system", "content": png_sys_stored()}, {"role": "user", "content": png_user(d)}]
        res = call_subject(cli, model, msgs, hard_timeout=HARD_TIMEOUT, retries=1)
        rec = {"sample_id": sid, "protocol": "t600_diag_rerun", "model": model, "kind": res["kind"],
               "finish_reason": res["finish_reason"], "tok": res["tok"], "dt": res["dt"], "error": res["error"],
               "raw_output": res["content"]}
        if res["kind"] == "ok":
            h = extract_hex(res["content"])
            rec["extracted_hex_len"] = len(h) if h else None
            data = None
            if h:
                try: data = bytes.fromhex(h)
                except Exception as e: rec["hex_decode_error"] = str(e)
            if data is None:
                rec["first_bad_layer"] = "L0_extraction"; rec["score"] = {"accepted": False, "byte_exact": False, "semantic": False}
            else:
                rec["score"] = score_stored(data, d)  # identical scorer to the original R1a run
                dg = diagnose(data, d["target"]); rec["diagnosis"] = dg; rec["first_bad_layer"] = dg["first_bad_layer"]
                rec["stored_ref_hex"] = make_stored_png(d["target"]["pixels"], d["target"]["width"], d["target"]["height"], d["target"]["color_type"]).hex()
                rec["model_hex"] = data.hex()
        append_jsonl(raw_log, rec); done[sid] = rec
        print(f"  {sid} kind={res['kind']} dt={res['dt']} defects={rec.get('diagnosis',{}).get('defects', rec.get('first_bad_layer'))} score={rec.get('score')}", flush=True)
    # aggregate
    import collections
    recs = [done[s] for s in fail_ids if s in done]
    ok = [r for r in recs if r["kind"] == "ok"]
    out = {"experiment": "R1a_failure_diagnosis", "model": model, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": ("Re-run of the 19 R1a failures with the identical prompt (600s), raw outputs stored. These are NEW samples "
                    "(stochastic model), not the original failed outputs, which were never saved. The R1a headline numbers stay "
                    "those of the original run; this file only explains failure modes."),
           "n_rerun": len(recs),
           "invalid_environment": sum(1 for r in recs if r["kind"] == "invalid"),
           "truncated": sum(1 for r in recs if r["kind"] == "truncated"),
           "rerun_scores": {"accepted": sum(1 for r in ok if r.get("score", {}).get("accepted")),
                            "semantic": sum(1 for r in ok if r.get("score", {}).get("semantic")),
                            "byte_exact_vs_stored_ref": sum(1 for r in ok if r.get("score", {}).get("byte_exact")),
                            "n_valid": len(ok)},
           "defect_counts": dict(collections.Counter(x for r in ok for x in (r.get("diagnosis", {}).get("defects") or (["hex_extraction"] if r.get("first_bad_layer") == "L0_extraction" else [])))),
           "defect_note": "independent per-layer flags; one sample can have several defects; counts are over re-run outputs that failed or passed",
           "per_sample_defects": {r["sample_id"]: (r.get("diagnosis", {}).get("defects") if r.get("diagnosis") else r.get("first_bad_layer")) for r in ok},
           "used_stored_mode": sum(1 for r in ok if r.get("diagnosis", {}).get("layers", {}).get("zlib", {}).get("all_stored")),
           "pillow_errors": dict(collections.Counter((r.get("diagnosis", {}).get("layers", {}).get("pillow", {}).get("error") or "OK").split(":")[0] for r in ok)),
           "raw_log": os.path.relpath(raw_log, os.path.dirname(args.out_verified))}
    atomic_write_json(args.out_verified, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("note",)}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
