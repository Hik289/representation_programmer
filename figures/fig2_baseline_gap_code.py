#!/usr/bin/env python3
"""Figure 2 (single column): E1 direct reading vs. the no-capability baselines.

LLM numbers: results/verified/e1_read.json (method "direct", behavior exact match).
Baselines: results/verified/e1_baselines.json (written by experiments/e1_read/baseline.py --out_json;
random 229/5152, mutation 378/5152 hidden-input predictions). The plotted value is the reported value,
rounded to 3 decimals as in the paper text.
"""
import json

from acl_style import *  # noqa: F401,F403

e1 = json.load(open(VERIFIED / "e1_read.json"))
direct = e1["table"]["direct"]
groups = [("Weights", "weights"), ("Raw binary", "binary"), ("Encoding", "encoding")]
llm = [direct[k]["behavior_exact_match"] for _, k in groups]
base = json.load(open(VERIFIED / "e1_baselines.json"))["modes"]
BASELINE_RANDOM = round(base["random"]["behavior_exact_match"], 3)
BASELINE_MUTATION = round(base["mutation"]["behavior_exact_match"], 3)
N_PRED = base["random"]["behavior_total"]

W, H = COL, 2.75
fig = plt.figure(figsize=(W, H), layout="constrained")
ax = fig.add_subplot(111)
x = np.arange(len(groups))
w = 0.27
ax.bar(x - w, llm, w, color=BLUE, edgecolor=EDGE, linewidth=0.6, label="LLM, direct read")
ax.bar(x, [BASELINE_RANDOM] * 3, w, color=GRAY, hatch="////", edgecolor=EDGE, linewidth=0.6,
       label=f"Random baseline ({BASELINE_RANDOM:.3f})")
ax.bar(x + w, [BASELINE_MUTATION] * 3, w, color=GRAY, hatch="....", edgecolor=EDGE, linewidth=0.6,
       label=f"Mutation baseline ({BASELINE_MUTATION:.3f})")
bar_value_labels(ax, x - w, llm, fontsize=8)

# gap of the weakest cell over the stronger (mutation) baseline
i_min = int(np.argmin(llm))
gap_pp = (llm[i_min] - BASELINE_MUTATION) * 100
xa = x[i_min] + w * 0.5
ax.annotate("", xy=(xa, llm[i_min] - 0.01), xytext=(xa, BASELINE_MUTATION + 0.07),
            arrowprops=dict(arrowstyle="<->", color=EDGE, lw=0.9, shrinkA=0, shrinkB=0))
ax.text(xa + 0.06, (llm[i_min] + BASELINE_MUTATION) / 2, f"+{gap_pp:.1f} pp", rotation=90,
        ha="left", va="center", fontsize=8.5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

ax.set_xticks(x)
ax.set_xticklabels([g for g, _ in groups])
ax.set_ylabel("Behavior exact match")
ax.set_ylim(0, 1.14)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1, frameon=False)
save(fig, "fig2_baseline_gap", W, caption="""
Figure 2. E1 direct reading versus no-capability baselines (single run, no confidence intervals). Blue bars are the model's behavior exact match when asked to read weights, raw binary records, or encodings with no format specification. Hatched gray bars are the random (0.044) and mutation (0.073) baselines scored with the same 5,152 hidden-input predictions. The weakest cell (raw binary, 0.933) is 86.0 points above the stronger baseline. The y-axis starts at zero.
""")
(HERE / "fig2_baseline_gap_layout.txt").write_text(
    "LAYOUT: single column (3.03 in). \\includegraphics[width=\\columnwidth]{figures/fig2_baseline_gap.pdf}\n", encoding="utf-8")
