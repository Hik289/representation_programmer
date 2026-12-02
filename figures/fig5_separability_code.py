#!/usr/bin/env python3
"""Figure 5 (two-column span): format recognition vs. structure induction.

Left: E1 direct reading, no format specification (behavior exact match;
results/verified/e1_read.json). Right: E2 field-value accuracy once the format is
described, under the corrected scorer (table_corrected_scorer in
results/verified/e2_structure.json). Custom binary/TLV is highlighted: hardest in
E1, tied easiest in E2.
"""
import json

from acl_style import *  # noqa: F401,F403

e1 = json.load(open(VERIFIED / "e1_read.json"))["table"]["direct"]
e2 = json.load(open(VERIFIED / "e2_structure.json"))["table_corrected_scorer"]

p1 = [("Weights", e1["weights"]["behavior_exact_match"], False),
      ("Binary /\nTLV", e1["binary"]["behavior_exact_match"], True),
      ("Encoding", e1["encoding"]["behavior_exact_match"], False)]
p2 = [("PNG", e2["PNG"]["field_value_acc"], False), ("WAV", e2["WAV"]["field_value_acc"], False),
      ("Binary /\nTLV", e2["TLV"]["field_value_acc"], True), ("Protobuf", e2["Protobuf"]["field_value_acc"], False)]

W, H = SPAN, 2.75
fig = plt.figure(figsize=(W, H), layout="constrained")
axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 4]}, sharey=True)
for ax, pts, title, ylabel in [
        (axes[0], p1, "(a) Behavior prediction without a schema", "Behavior exact match"),
        (axes[1], p2, "(b) Field extraction with a schema", "Field-value accuracy")]:
    xs = np.arange(len(pts))
    vals = [v for _, v, _ in pts]
    ax.bar(xs, vals, 0.62, color=[ORANGE if h else BLUE for _, _, h in pts], edgecolor=EDGE, linewidth=0.6)
    bar_value_labels(ax, xs, vals, fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([p[0] for p in pts])
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.spines["left"].set_bounds(0, 1.0)
axes[0].set_ylabel("Accuracy")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=ORANGE, ec=EDGE, lw=0.6, label="Custom binary / TLV"),
                    Patch(fc=BLUE, ec=EDGE, lw=0.6, label="Other representations")],
           loc="outside lower center", ncol=2, frameon=False)
save(fig, "fig5_separability", W, caption="""
Figure 5. Recognizing an unnamed format and parsing a described one are separable (single run, no confidence intervals). (a) E1 direct reading with no format specification: custom binary/TLV is the hardest of three representation groups (0.933). (b) E2 field-value accuracy once the layout is described, using the corrected field matcher: TLV is tied for easiest (1.000) together with WAV and Protobuf; PNG is 0.993, with the remaining misses in CRC fields. The two panels use different metrics, so compare ranks within a panel, not heights across panels. The y-axis starts at zero.
""")
(HERE / "fig5_separability_layout.txt").write_text(
    "LAYOUT: two-column span (6.3 in). \\begin{figure*} \\includegraphics[width=\\textwidth]{figures/fig5_separability.pdf}\n", encoding="utf-8")
