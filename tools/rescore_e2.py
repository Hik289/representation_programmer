#!/usr/bin/env python3
"""Re-score E2 (structure recovery) from saved model outputs. No model calls.

Reads the frozen ground truth (data/e2_structure/*.json) and the saved model candidates
(results/raw/e2/e2_calls.jsonl), scores every candidate with validators/validate_e2_structure.py,
and prints the per-format table (semantic field-level criterion and the strict criterion).
Calls with status invalid_environment are excluded from the denominator, as in the paper.

    python tools/rescore_e2.py --data_root <data dir> --raw <results/raw/e2/e2_calls.jsonl>
    python tools/rescore_e2.py ... --compare results/verified/e2_structure.json   # check against the released table
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from validators.validate_e2_structure import score_prediction  # noqa: E402

FORMATS = ["PNG", "WAV", "TLV", "Protobuf"]


def table(rows, data_root, strict=False):
    out = {}
    for fmt in FORMATS:
        rs = [r for r in rows if r["format"] == fmt and r["status"] != "invalid_environment" and r.get("candidate")]
        f1, vok, vt, fs = [], 0, 0, 0
        for r in rs:
            gt = json.load(open(os.path.join(data_root, "e2_structure", r["sample_id"] + ".json")))["fields_gt"]
            sc = score_prediction(r["candidate"]["fields"], gt)
            s = sc["strict"] if strict else sc
            f1.append(s["boundary_f1"]); vok += s["value_ok"]; vt += s["value_tot"]; fs += s["file_success"]
        out[fmt] = {"field_boundary_f1": round(sum(f1) / len(f1), 4), "field_value_acc": round(vok / vt, 4),
                    "file_level_parse_success": round(fs / len(rs), 4), "file_success_count": fs, "n": len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--raw", default="results/raw/e2/e2_calls.jsonl")
    ap.add_argument("--compare", default=None, help="released e2_structure.json to compare against")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.raw)]
    sem, strict = table(rows, a.data_root), table(rows, a.data_root, strict=True)
    print(json.dumps({"semantic": sem, "strict": strict}, indent=1))
    if a.compare:
        ref = json.load(open(a.compare))
        bad = 0
        for name, mine, theirs in (("semantic", sem, ref["table_corrected_scorer"]),
                                   ("strict", strict, ref["table_strict_corrected_scorer"])):
            for fmt in FORMATS:
                for k in ("field_boundary_f1", "field_value_acc", "file_level_parse_success"):
                    if abs(mine[fmt][k] - theirs[fmt][k]) > 1e-4:
                        bad += 1; print(f"MISMATCH {name} {fmt} {k}: {mine[fmt][k]} vs {theirs[fmt][k]}")
        print("compare:", "all values match the released table" if bad == 0 else f"{bad} mismatches")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
