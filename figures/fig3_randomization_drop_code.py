#!/usr/bin/env python3
"""Figure 3 (single column): format randomization and the novel-task control.

Left group (format randomization): custom VM opcode map and custom TLV field
layout, standard vs. randomized target specification, same operation on the same
target (results/verified/e8_transfer.json; TLV uses the order-invariant score).
Right group (task-memory control): common vs. novel VM programs, fixed vs.
random opcodes (results/verified/e8_transfer_v2.json).
"""
import json

from acl_style import *  # noqa: F401,F403

e8 = json.load(open(VERIFIED / "e8_transfer.json"))["table"]
e8v2 = json.load(open(VERIFIED / "e8_transfer_v2.json"))["table"]

labels = ["Custom\nVM", "Custom\nTLV", "Common\n(n={})".format(e8v2["common"]["n_standard"]),
          "Novel\n(n={})".format(e8v2["novel"]["n_standard"])]
std = [e8["WASM->Custom VM"]["zero_shot_target"], e8["Protobuf->Custom TLV"]["zero_shot_target"],
       e8v2["common"]["standard_opcode"], e8v2["novel"]["standard_opcode"]]
rnd = [e8["WASM->Custom VM"]["randomized_format"], e8["Protobuf->Custom TLV"]["randomized_format"],
       e8v2["common"]["random_opcode"], e8v2["novel"]["random_opcode"]]

W, H = COL, 2.9
fig = plt.figure(figsize=(W, H), layout="constrained")
ax = fig.add_subplot(111)
x = np.array([0, 1, 2.35, 3.35])
w = 0.36
ax.bar(x - w / 2, std, w, color=BLUE, edgecolor=EDGE, linewidth=0.6, label="Standard (known format, fixed opcodes)")
ax.bar(x + w / 2, rnd, w, color=GOLD, hatch="////", edgecolor=EDGE, linewidth=0.6,
       label="Randomized (new opcodes or layout)")
for xi, s, r in zip(x, std, rnd):
    ax.text(xi - w / 2, s + 0.015, fmt2(s), ha="center", va="bottom", fontsize=8)
    ax.text(xi + w / 2, r + 0.015, fmt2(r), ha="center", va="bottom", fontsize=8)
    d = (s - r) * 100
    sign = "\u2212" if d < -1e-9 else ("+" if d > 1e-9 else "")
    ax.text(xi, 1.17, f"\u0394 {sign}{abs(d):.1f} pp", ha="center", va="bottom", fontsize=8)

# group headings
for (x0, x1), name in [((x[0] - 0.45, x[1] + 0.45), "Format\nrandomization"),
                       ((x[2] - 0.45, x[3] + 0.45), "VM task\ncontrol")]:
    ax.plot([x0, x1], [1.43, 1.43], color=EDGE, lw=0.8, clip_on=False)
    ax.text((x0 + x1) / 2, 1.455, name, ha="center", va="bottom", fontsize=8.5)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlim(-0.6, 3.85)
ax.set_ylim(0, 1.3)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
ax.set_ylabel("Behavior exact match")
ax.spines["left"].set_bounds(0, 1.0)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1, frameon=False)
save(fig, "fig3_randomization_drop", W, caption="""
Figure 3. Randomizing the target format does not reduce success. Left: a custom stack VM with a newly sampled opcode map and a custom TLV format with a newly sampled field layout, each evaluated with a matching specification (standard vs. randomized target; TLV scored order-invariantly). Right: a control that crosses task type with opcode regime on the VM; common single operations (n=24) and novel compositions (n=60) both score 1.00 under fixed and random opcodes. The label above each pair is the drop, standard minus randomized, in percentage points. Single run, no confidence intervals; the y-axis starts at zero.
""")
(HERE / "fig3_randomization_drop_layout.txt").write_text(
    "LAYOUT: single column (3.03 in). \\includegraphics[width=\\columnwidth]{figures/fig3_randomization_drop.pdf}\n", encoding="utf-8")
