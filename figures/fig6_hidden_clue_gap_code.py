#!/usr/bin/env python3
"""Figure 6 (two-column span): E3 clue removal and randomization.

Full / reduced-clue / randomized accuracy for weights, raw binary and WASM.
Weights and WASM: results/verified/e3_hidden_clues.json. Raw-binary randomized
value: binary_randomized_true_behavior_acc in results/verified/e3_hidden_clues_v2.json
(record-order-only shuffle under a fixed big-endian grammar, independently verified).
Raw-binary full and reduced-clue values come from e3_hidden_clues.json.
"""
import json

from acl_style import *  # noqa: F401,F403

e3 = json.load(open(VERIFIED / "e3_hidden_clues.json"))["table"]
e3b = json.load(open(VERIFIED / "e3_hidden_clues_v2.json"))

reps = [("Weights", "Weights"), ("Raw binary", "Raw Binary"), ("WASM", "WASM")]
full = [e3[k]["full_acc"] for _, k in reps]
red = [e3[k]["reduced_clue_acc"] for _, k in reps]
rnd = [e3["Weights"]["randomized_acc"], e3b["binary_randomized_true_behavior_acc"], e3["WASM"]["randomized_acc"]]

W, H = SPAN, 2.7
fig = plt.figure(figsize=(W, H), layout="constrained")
ax = fig.add_subplot(111)
x = np.arange(3)
w = 0.26
specs = [(full, BLUE, None, "Full"),
         (red, PURPLE, "xxxx", "Reduced clue"),
         (rnd, GOLD, "////", "Randomized")]
for si, (vals, color, hatch, label) in enumerate(specs):
    off = (si - 1) * w
    ax.bar(x + off, vals, w, color=color, hatch=hatch, edgecolor=EDGE, linewidth=0.6, label=label)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.012, fmt3(v), ha="center", va="bottom", fontsize=8.5)
for xi, f, r in zip(x, full, rnd):
    d = (f - r) * 100
    sign = "\u2212" if d < -1e-9 else ("+" if d > 1e-9 else "")
    ax.text(xi, 1.14, f"Full \u2212 randomized: {sign}{abs(d):.1f} pp", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels([n for n, _ in reps])
ax.set_ylabel("Behavior exact match")
ax.set_ylim(0, 1.27)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
ax.spines["left"].set_bounds(0, 1.0)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
save(fig, "fig6_hidden_clue_gap", W, caption="""
Figure 6. Removing surface clues or randomizing the representation changes accuracy by at most 1.1 points (single run, no confidence intervals). Bars show behavior exact match for the full prompt, with names, magic bytes and mnemonics removed, and with a function-preserving randomization (hidden-unit permutation for weights, equivalent module transform for WASM, TLV record-order shuffle for raw binary). The raw-binary randomization keeps a fixed big-endian grammar and was verified by re-parsing each shuffled file; it scores 0.895 against 0.906 for the full prompt. The label above each group is full minus randomized in percentage points. The y-axis starts at zero.
""")
(HERE / "fig6_hidden_clue_gap_layout.txt").write_text(
    "LAYOUT: two-column span (6.3 in). \\begin{figure*} \\includegraphics[width=\\textwidth]{figures/fig6_hidden_clue_gap.pdf}\n", encoding="utf-8")
