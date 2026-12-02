#!/usr/bin/env python3
"""Figure 7 (two-column span): where failures come from.

(a) PNG write, byte-exact mismatches among decodable files (E5):
    results/verified/e5_encoding_write.json (png_failure_breakdown).
(b) One-shot repair, structural vs. semantic (E6): results/verified/e6_repair.json.
(c) Custom TLV under strict field-order scoring (E8): counts recomputed from the raw
    call log results/raw/e8/e8_calls.jsonl (exact / order differs but value set
    correct / value error); cross-checked against the order-invariant scores in
    results/verified/e8_transfer.json.
"""
import json

from acl_style import *  # noqa: F401,F403
from matplotlib.patches import Patch

e5 = json.load(open(VERIFIED / "e5_encoding_write.json"))
e6 = json.load(open(VERIFIED / "e6_repair.json"))["table"]
e8 = json.load(open(VERIFIED / "e8_transfer.json"))["table"]["Protobuf->Custom TLV"]
calls = [json.loads(l) for l in open(ROOT / "results" / "raw" / "e8" / "e8_calls.jsonl")]

arms = [("zero_shot", "Zero-shot"), ("cross_rep", "Cross-rep."), ("randomized", "Randomized")]
exact, order_only, value_err = [], [], []
for arm, _ in arms:
    sub = [r for r in calls if r["transfer_row"] == "Protobuf->Custom TLV" and r["arm"] == arm]
    ex = sum(r["pred"] == r["gt"] for r in sub)
    oo = sum(r["pred"] != r["gt"] and sorted(r["pred"]) == sorted(r["gt"]) for r in sub)
    ve = len(sub) - ex - oo
    assert len(sub) == 100
    exact.append(ex); order_only.append(oo); value_err.append(ve)
# consistency with the verified order-invariant primary scores
for (arm, _), ex, oo, key in zip(arms, exact, order_only, ["zero_shot_target", "cross_rep_examples", "randomized_format"]):
    assert abs((ex + oo) / 100 - e8[key]) < 1e-9, (arm, ex + oo, e8[key])
assert abs(sum(exact) / 300 - np.mean([e8["strict_order"][k] for k in ["zero_shot_target", "cross_rep_examples", "randomized_format"]])) < 1e-9

W, H = SPAN, 2.95
fig = plt.figure(figsize=(W, H), layout="constrained")
axs = fig.subplots(1, 3, gridspec_kw={"width_ratios": [0.8, 1.2, 1.0]})

# ---- (a) PNG write ----
ax = axs[0]
bd = e5["png_failure_breakdown"]
n_png = e5["table"]["PNG"]["n"]
vals = [bd["idat_zlib_mismatch"], bd["crc_mismatch"]]
ax.bar([0], [vals[0]], 0.62, color=GRAY, hatch="////", edgecolor=EDGE, linewidth=0.6)
ax.bar([1], [vals[1]], 0.62, color=MAGENTA, edgecolor=EDGE, linewidth=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.5, str(v), ha="center", va="bottom", fontsize=9)
ax.set_xticks([0, 1])
ax.set_xticklabels(["zlib\nbytes", "CRC32"])
ax.set_ylim(0, 20)
ax.set_ylabel(f"Mismatching files (of {n_png})")
ax.set_title("(a) PNG write")
ax.legend(handles=[Patch(fc=GRAY, ec=EDGE, hatch="////", lw=0.6, label="Differs; may be valid"),
                   Patch(fc=MAGENTA, ec=EDGE, lw=0.6, label="Wrong CRC32")],
          loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8.5, handlelength=1.4)

# ---- (b) repair ----
ax = axs[1]
rows = [("Neural Weights", "Weights"), ("WASM", "WASM"), ("ELF", "ELF"), ("Raw Binary\u00b7Protobuf", "Protobuf")]
st = [e6[k]["structural_repair"] for k, _ in rows]
se = [e6[k]["semantic_repair"] for k, _ in rows]
y = np.arange(len(rows))[::-1]
h = 0.36
ax.barh(y + h / 2, st, h, color=BLUE, edgecolor=EDGE, linewidth=0.6)
ax.barh(y - h / 2, se, h, color=MAGENTA, hatch="\\\\\\\\", edgecolor=EDGE, linewidth=0.6)
for yi, a, b in zip(y, st, se):
    ax.text(a + 0.02, yi + h / 2, fmt2(a), va="center", ha="left", fontsize=8.5)
    ax.text(b + 0.02, yi - h / 2, fmt2(b), va="center", ha="left", fontsize=8.5)
ax.set_yticks(y)
ax.set_yticklabels([n for _, n in rows])
ax.set_xlim(0, 1.2)
ax.set_xticks([0, 0.5, 1.0])
ax.set_xticklabels(["0", ".5", "1"])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Repair success (n=100 each)")
ax.set_title("(b) One-shot repair")
ax.legend(handles=[Patch(fc=BLUE, ec=EDGE, lw=0.6, label="Structural"),
                   Patch(fc=MAGENTA, ec=EDGE, hatch="\\\\\\\\", lw=0.6, label="Semantic")],
          loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=8.5, handlelength=1.4)

# ---- (c) E8 TLV strict-order outcomes ----
ax = axs[2]
x = np.arange(3)
ax.bar(x, exact, 0.62, color=BLUE, edgecolor=EDGE, linewidth=0.6)
ax.bar(x, order_only, 0.62, bottom=exact, color=GRAY, hatch="////", edgecolor=EDGE, linewidth=0.6)
ax.bar(x, value_err, 0.62, bottom=[e + o for e, o in zip(exact, order_only)], color=MAGENTA, edgecolor=MAGENTA, linewidth=0.6)
for i in range(3):
    ax.text(x[i], exact[i] / 2, str(exact[i]), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(x[i], exact[i] + order_only[i] / 2, str(order_only[i]), ha="center", va="center", fontsize=8.5,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
ax.set_xticks(x)
ax.set_xticklabels(["Zero-\nshot", "Cross-\nrep.", "Rand-\nomized"], fontsize=8.5)
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Calls (of 100)")
ax.set_title("(c) Custom TLV, strict order")
ax.legend(handles=[Patch(fc=BLUE, ec=EDGE, lw=0.6, label="Exact"),
                   Patch(fc=GRAY, ec=EDGE, hatch="////", lw=0.6, label="Order differs, values right"),
                   Patch(fc=MAGENTA, ec=MAGENTA, lw=0.6, label=f"Value error ({sum(value_err)} of 300)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.30), frameon=False, fontsize=8.5, handlelength=1.4)

save(fig, "fig7_failure_breakdown", W, caption=f"""
Figure 7. Where failures come from (single run, no confidence intervals). (a) PNG write (E5, n={n_png}): of the byte-exact mismatches among decodable files, {vals[0]} differ in the IDAT zlib bytes, which is not by itself an error because many zlib streams decode to the same pixels, and {vals[1]} carry a CRC32 that does not match the file's own bytes, a genuine checksum error. Byte-exact match is 0 of {n_png}. (b) One-shot repair (E6, n=100 per artifact): ELF is structurally valid in every case (1.00) but semantically correct in 0.63. (c) Protobuf to custom TLV (E8) under strict field-order scoring, 100 calls per arm: {exact[0]}/{exact[1]}/{exact[2]} calls match exactly, {order_only[0]}/{order_only[1]}/{order_only[2]} differ only in field order with the value set correct (the prompt asked for tag-sorted output, the ground truth kept original order), and {sum(value_err)} of 300 has a wrong value. The order-invariant primary score is 0.99/1.00/1.00.
""")
(HERE / "fig7_failure_breakdown_layout.txt").write_text(
    "LAYOUT: two-column span (6.3 in). \\begin{figure*} \\includegraphics[width=\\textwidth]{figures/fig7_failure_breakdown.pdf}\n", encoding="utf-8")
