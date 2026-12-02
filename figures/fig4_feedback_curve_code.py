#!/usr/bin/env python3
"""Figure 4 (single column): E7 cumulative Success@Budget.

Data: results/verified/e7_feedback.json. One trajectory per task; the value at
budget b is the fraction of tasks whose first success occurs within b feedback
rounds, so every curve is non-decreasing by construction.
"""
import json

from acl_style import *  # noqa: F401,F403

e7 = json.load(open(VERIFIED / "e7_feedback.json"))
budgets = [int(b) for b in e7["budgets"]]
series = e7["col_order"]
n = e7["denominators"]
style = {
    "ELF Repair":     dict(color=MAGENTA, marker="^", ls="-", lw=2.2),
    "Weights Repair": dict(color=GOLD, marker="D", ls="-", lw=1.6),
    "Protobuf Write": dict(color=PURPLE, marker="s", ls="--", lw=1.6),
    "WASM Write":     dict(color=BLUE, marker="o", ls=":", lw=1.8),
}

W, H = COL, 3.05
fig = plt.figure(figsize=(W, H), layout="constrained")
ax = fig.add_subplot(111)
xs = np.arange(len(budgets))
for name in ["WASM Write", "Protobuf Write", "Weights Repair", "ELF Repair"]:
    ys = [e7["table"][str(b)][name] for b in budgets]
    ax.plot(xs, ys, label=f"{name} (n={n[name]})", markeredgecolor=EDGE, markeredgewidth=0.5,
            zorder=5 if name == "ELF Repair" else 3, **style[name])

elf = [e7["table"][str(b)]["ELF Repair"] for b in budgets]
last = len(elf) - 1
for i, y in enumerate(elf):
    if i >= last - 2:   # flat tail: centre the label below the point
        ax.text(xs[i], y - 0.04, fmt3(y), ha="center", va="top", fontsize=8, color=MAGENTA, fontweight="bold")
    else:               # rising part: put the label to the lower right of the point
        ax.text(xs[i] + (0.1 if i < 2 else 0.0), y - 0.035, fmt3(y), ha="left" if i < 2 else "center", va="top", fontsize=8, color=MAGENTA, fontweight="bold")

ax.set_xticks(xs)
ax.set_xticklabels([str(b) for b in budgets])
ax.set_xlabel("Feedback rounds (ordinal axis)")
ax.set_ylabel("Cumulative success")
ax.set_ylim(0.4, 1.04)
ax.set_yticks([0.4, 0.6, 0.8, 1.0])
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1, frameon=False)
save(fig, "fig4_feedback_curve", W, caption="""
Figure 4. E7 cumulative Success@Budget (single run, no confidence intervals). Each task has one trajectory of at most 50 feedback rounds; the value at budget b is the fraction of tasks first solved within b rounds, so the curves cannot decrease. The x-axis is ordinal: budgets 0, 1, 10, 25, 50 are equally spaced. ELF repair rises from 0.475 to 0.975, WASM and Protobuf writing and weights repair start at 0.90 or higher. Treat the curves as descriptive first-success trajectories.
""")
(HERE / "fig4_feedback_curve_layout.txt").write_text(
    "LAYOUT: single column (3.03 in). \\includegraphics[width=\\columnwidth]{figures/fig4_feedback_curve.pdf}\n", encoding="utf-8")
