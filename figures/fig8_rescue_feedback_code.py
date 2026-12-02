#!/usr/bin/env python3
"""Figure 8 (two-column span): rescue runs, success vs. feedback rounds.

Each panel's coloured curves come from ONE rescue run; budgets are read from the same
trajectories, so a curve is cumulative within that run. Hollow markers in the
"orig. run" slot are one-shot numbers from earlier, separate runs; they are never
connected to the rescue curves.

(a) ELF semantic repair   results/verified/rescue_r2_elf.json
(b) PNG generation        results/verified/rescue_r1b_png_crc_feedback.json
    two criteria: Pillow opens + pixels match (lenient: Pillow does not check
    IDAT/IEND CRCs) vs. every chunk CRC32 correct (strict)
(c) ELF write             results/verified/rescue_r3_elf_budget25.json
(d) PNG field reading     results/verified/rescue_r4_e2_png_field_feedback.json
"""
import json

from acl_style import *  # noqa: F401,F403

r2 = json.load(open(VERIFIED / "rescue_r2_elf.json"))
r1 = json.load(open(VERIFIED / "rescue_r1b_png_crc_feedback.json"))
r3 = json.load(open(VERIFIED / "rescue_r3_elf_budget25.json"))
r4 = json.load(open(VERIFIED / "rescue_r4_e2_png_field_feedback.json"))
var1 = json.load(open(VERIFIED / "var1_elf_oneshot_repeat.json"))


def series(d, key=None):
    ks = sorted(d.keys(), key=int)
    return [int(k) for k in ks], [(d[k][key] if key else d[k])["rate"] for k in ks]


def n_of(d, key=None):
    k = sorted(d.keys(), key=int)[0]
    return (d[k][key] if key else d[k])["n"]


REF_X = -1.0
LABEL_FS = 8.5


def setup(ax, budgets, title, ylabel):
    n = len(budgets)
    ax.set_xlim(-1.6, n - 0.45)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xticks([REF_X] + list(range(n)))
    ax.set_xticklabels(["orig.\nrun"] + [str(b) for b in budgets])
    ax.axvline(-0.5, color="#888888", lw=0.9, ls=":", label="_sep")
    ax.set_xlabel("Feedback rounds (ordinal axis)")
    if ylabel:
        ax.set_ylabel("Success rate")
    ax.set_title(title)
    ax.spines["left"].set_bounds(0, 1.0)


def curve(ax, ys, color=BLUE, marker="o", ls="-", lab=None, dy=0.03, va="bottom", dx=0.0, ha="center", fc=None):
    xs = np.arange(len(ys))
    ax.plot(xs, ys, color=color, marker=marker, ls=ls, lw=1.8, ms=5, markeredgecolor=EDGE, markeredgewidth=0.5,
            zorder=5, label=lab)
    for x, y in zip(xs, ys):
        ax.text(x + dx, y + (dy if va == "bottom" else -dy), fmt2(y), ha=ha, va=va, fontsize=LABEL_FS,
                color=fc or "black", zorder=6)


def ref(ax, y, marker, label, below=False):
    ax.plot([REF_X], [y], marker=marker, ls="none", ms=6, mfc="white", mec=EDGE, mew=1.2, label=label, zorder=5)
    ax.text(REF_X, y + (-0.045 if below else 0.045), fmt2(y), ha="center", va="top" if below else "bottom",
            fontsize=LABEL_FS, zorder=6)



def put_legend(ax, extra=None, target=None):
    """Legend under the panel from labelled artists only (separator line is excluded)."""
    h, l = ax.get_legend_handles_labels()
    pairs = [(a, b) for a, b in zip(h, l) if not b.startswith("_")]
    if extra:
        pairs += extra
    host = target if target is not None else ax
    host.legend([a for a, _ in pairs], [b for _, b in pairs], loc="upper center", bbox_to_anchor=(0.5, 1.0),
                ncol=1, frameon=False, fontsize=8.5, handlelength=1.4, borderaxespad=0.0)


W, H = SPAN, 6.05
fig = plt.figure(figsize=(W, H), layout="constrained")
gs = fig.add_gridspec(4, 2, height_ratios=[3.0, 1.55, 3.0, 1.55], hspace=0.02)
axs = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]])
leg_axes = {(0, 0): fig.add_subplot(gs[1, 0]), (0, 1): fig.add_subplot(gs[1, 1]),
            (1, 0): fig.add_subplot(gs[3, 0]), (1, 1): fig.add_subplot(gs[3, 1])}
for la in leg_axes.values():
    la.axis("off")

# (a)
ax = axs[0, 0]
lg = leg_axes[(0, 0)]
b, y = series(r2["rescued_setting"]["semantic_repair_at_budget"])
setup(ax, b, f"(a) ELF semantic repair (n={n_of(r2['rescued_setting']['semantic_repair_at_budget'])})", True)
curve(ax, y, lab="Rescue run")
ref(ax, r2["original_setting"]["semantic_repair"], "o", f"Original one-shot (n={r2['original_setting']['n']})")
put_legend(ax, target=lg)

# (b)
ax = axs[0, 1]
lg = leg_axes[(0, 1)]
pil, crc = r1["rescued_setting_at_budget"]["pillow_pixels"], r1["rescued_setting_at_budget"]["all_crc"]
b, y_p = series(pil)
_, y_c = series(crc)
setup(ax, b, f"(b) PNG generation (n={n_of(pil)})", False)
xs = np.arange(len(b))
ax.fill_between(xs, y_c, y_p, color=GOLD, alpha=0.35, lw=0, zorder=2)
ax.plot(xs, y_p, color=BLUE, marker="o", lw=1.8, ms=5, mec=EDGE, mew=0.5, zorder=5, label="Pillow opens, pixels match")
ax.plot(xs, y_c, color=MAGENTA, marker="s", ls="--", lw=1.8, ms=5, mec=EDGE, mew=0.5, zorder=5, label="All chunk CRCs correct")
for x, p, c in zip(xs, y_p, y_c):
    ax.text(x - (0.08 if x == 0 else 0), p + 0.035, fmt2(p), ha="center", va="bottom", fontsize=LABEL_FS, zorder=6)
    ax.text(x + 0.1, c - 0.01, fmt2(c), ha="left", va="center", fontsize=LABEL_FS, color="#8E0F4E", zorder=6)
ref(ax, r1["original_settings"]["R1a_stored_one_shot"]["pillow_pixels"], "o", "Stored-mode one-shot", below=True)
ref(ax, r1["original_settings"]["E5_one_shot_compressed"]["decoder_acceptance"], "D", "Compressed one-shot")
from matplotlib.patches import Patch
h_, l_ = ax.get_legend_handles_labels()
h_.insert(2, Patch(fc=GOLD, alpha=0.35, label="Pillow accepts, a CRC is wrong"))
l_.insert(2, "Pillow accepts, a CRC is wrong")
lg.legend([a for a, b in zip(h_, l_) if not b.startswith("_")], [b for b in l_ if not b.startswith("_")], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=8.5, handlelength=1.4, borderaxespad=0.0)

# (c)
ax = axs[1, 0]
lg = leg_axes[(1, 0)]
b, y = series(r3["rescued_setting_at_budget"], key="hidden_pass")
setup(ax, b, f"(c) ELF write (n={n_of(r3['rescued_setting_at_budget'], 'hidden_pass')})", True)
curve(ax, y, lab="Rescue run")
e4_1 = r3["original_settings"]["E4_one_shot"]
e4_10 = r3["original_settings"]["E4_plus_10_feedback"]
ref(ax, e4_1["hidden_pass"], "o", f"Original one-shot (n={e4_1['n']})", below=True)
ref(ax, e4_10["hidden_pass"], "^", f"Original + 10 rounds (n={e4_10['n']})")
put_legend(ax, target=lg)

# (d)
ax = axs[1, 1]
lg = leg_axes[(1, 1)]
b, y = series(r4["rescued_setting_at_budget"], key="file_success")
setup(ax, b, f"(d) PNG field reading (n={n_of(r4['rescued_setting_at_budget'], 'file_success')})", False)
curve(ax, y, lab="Rescue run (file success)")
o = r4["original_setting"]
ref(ax, o["corrected_scorer_on_same_outputs"]["file_success"] / o["n"], "D", "Original, corrected scorer")
ref(ax, o["file_success"] / o["n"], "o", "Original, earlier scorer", below=True)
put_legend(ax, target=lg)

counts = var1["pass_counts_on_common_ids"]
save(fig, "fig8_rescue_feedback", W, caption=f"""
Figure 8. Rescue runs: success versus feedback rounds (single run per panel, no confidence intervals). Coloured curves come from one rescue run each; budgets are read from the same trajectories, so each curve is cumulative within its run. Hollow markers in the "orig. run" slot are one-shot numbers from earlier, separate runs and are deliberately not connected to the curves; compare budgets only within a rescue run. (a) ELF semantic repair, 30-bug subset: success rises from {r2['rescued_setting']['semantic_repair_at_budget']['0']['rate']:.2f} to {r2['rescued_setting']['semantic_repair_at_budget']['10']['rate']:.2f} over 0, 1, 10 rounds. (b) PNG generation, 30 targets, feedback names only the faulty field and never the correct value. Blue: Pillow opens the file and pixels match (Pillow does not verify IDAT or IEND CRCs, so this criterion is lenient). Magenta dashed: every chunk CRC32 is correct. The shaded gap is files Pillow accepts that still contain a wrong CRC (0.43 vs 0.10 at round 0, 1.00 vs 0.90 at round 10). The feedback text also states which bytes the CRC covers, which the stored-mode prompt did not, so part of the gain may come from that clarification. (c) ELF write, 50-sample subset, up to 25 rounds. (d) PNG field reading, 100 images, corrected field matcher; feedback names wrong fields only. Run-to-run noise: four runs of the identical ELF one-shot setting on the same 50 samples passed {counts['E4_oneshot']}, {counts['repA']}, {counts['R3_b0']} and {counts['repB']} samples, so one-shot levels at n=30 to 50 are not comparable across runs.
""")
(HERE / "fig8_rescue_feedback_layout.txt").write_text(
    "LAYOUT: two-column span (6.3 in). \\begin{figure*} \\includegraphics[width=\\textwidth]{figures/fig8_rescue_feedback.pdf}\n", encoding="utf-8")
