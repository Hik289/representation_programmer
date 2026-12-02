"""Shared style and helpers for the paper figures (ACL two-column layout).

Figures are produced at their final print size (single column = 3.03 in,
two-column span = 6.3 in) so that font sizes in the PDF are the sizes readers see.
All plotted numbers are read from results/verified/*.json by the figure scripts.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

COL = 3.03    # ACL single-column width (inches)
SPAN = 6.3    # ACL full text width (inches)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERIFIED = ROOT / "results" / "verified"

# One colour per concept, reused across figures (Okabe-Ito / IBM colour-blind-safe tones).
BLUE = "#648FFF"      # standard / full condition / lenient or primary criterion / rescue run
PURPLE = "#785EF0"    # reduced-clue condition
GOLD = "#FFB000"      # randomized condition
MAGENTA = "#DC267F"   # strict criterion / semantic repair / genuine error
ORANGE = "#FE6100"    # highlighted item (custom TLV)
GRAY = "#B0B0B0"      # baselines and order-only differences
EDGE = "#2B2B2B"

MIN_FONT_PT = 8.0

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "hatch.linewidth": 0.7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "savefig.dpi": 300,
})


def fmt3(v):
    return f"{v:.3f}"


def fmt2(v):
    return f"{v:.2f}"


def bar_value_labels(ax, xs, vals, fmt=fmt3, dy=0.012, fontsize=8, **kw):
    for x, v in zip(xs, vals):
        ax.text(x, v + dy, fmt(v), ha="center", va="bottom", fontsize=fontsize, **kw)


def _tick_in_view(axis, tick):
    lo, hi = sorted(axis.get_view_interval())
    loc = tick.get_loc()
    return lo - 1e-9 <= loc <= hi + 1e-9


def check_layout(fig, width_in):
    """Fail loudly if any visible text leaves the figure or is smaller than 8 pt."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    problems = []
    tick_texts = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for t in (tick.label1, tick.label2):
                    tick_texts.add(id(t))
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not s.strip() or not t.get_visible():
            continue
        if id(t) in tick_texts:
            continue
        bb = t.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            problems.append(f"text outside figure: {s!r}")
        if t.get_fontsize() < MIN_FONT_PT - 1e-6:
            problems.append(f"font < {MIN_FONT_PT} pt: {s!r} ({t.get_fontsize()})")
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks():
                if not _tick_in_view(axis, tick):
                    continue
                t = tick.label1
                if not t.get_text().strip() or not t.get_visible():
                    continue
                bb = t.get_window_extent(renderer)
                if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
                    problems.append(f"tick label outside figure: {t.get_text()!r}")
                if t.get_fontsize() < MIN_FONT_PT - 1e-6:
                    problems.append(f"tick font < {MIN_FONT_PT} pt: {t.get_text()!r}")
    assert abs(fig.get_figwidth() - width_in) < 1e-6
    if problems:
        raise AssertionError("; ".join(problems))


def check_png_border(png_path, border_px=3):
    from PIL import Image
    a = np.array(Image.open(png_path).convert("L"))
    edges = [a[:border_px], a[-border_px:], a[:, :border_px], a[:, -border_px:]]
    if min(int(e.min()) for e in edges) < 250:
        raise AssertionError(f"non-white pixels within {border_px}px of the edge in {png_path}")


def save(fig, stem, width_in, caption=None):
    """Write <stem>.pdf (vector) and <stem>.png (preview) next to this file."""
    check_layout(fig, width_in)
    pdf, png = HERE / f"{stem}.pdf", HERE / f"{stem}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=300)
    check_png_border(png)
    if caption is not None:
        (HERE / f"{stem}_caption.txt").write_text(caption.strip() + "\n", encoding="utf-8")
    print("saved", pdf.name, png.name)


def new_fig(width_in, height_in):
    return plt.figure(figsize=(width_in, height_in))
