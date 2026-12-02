"""Draw the RepresentationBench overview for the paper and repository README."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawingPath


OUTPUT = Path(__file__).resolve().parent
INK = "#1C2D43"
MUTED = "#40546A"
BLUE = "#265F9D"
VIOLET = "#5C4C88"
GREEN = "#28654C"
COLS = {
    "prompt": ("#EDF5FD", "#A6C7E6", BLUE),
    "operations": ("#F3F0FA", "#C3B6DE", VIOLET),
    "validation": ("#EDF7F1", "#A7CFBA", GREEN),
}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "pdf.fonttype": 42,
    "pdf.compression": 9,
})


def rounded(ax, x, y, w, h, *, face, edge="none", radius=8, linewidth=0.75):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=linewidth, facecolor=face, edgecolor=edge,
    ))


def label(ax, x, y, value, *, size=10.2, color=INK, bold=False, align="left", mono=False):
    return ax.text(
        x, y, value, va="center", ha=align, size=size, color=color,
        weight="bold" if bold else "regular",
        family="DejaVu Sans Mono" if mono else "DejaVu Sans",
    )


def stage(ax, x, w, letter, title, palette):
    fill, edge, accent = palette
    rounded(ax, x, 47, w, 189, face=fill, edge=edge, radius=10)
    ax.add_patch(Circle((x + 18, 221), 8.2, color=accent, linewidth=0))
    label(ax, x + 18, 221, letter, size=8.3, color="white", bold=True, align="center")
    label(ax, x + 32, 221, title, size=12.6, bold=True)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
        linewidth=1.2, shrinkA=0, shrinkB=0, color="#64778C",
    ))


def grid_thumbnail(ax, x, y):
    size = 8
    for row in range(3):
        for col in range(3):
            color = "#5792CA" if (row + col) % 2 == 0 else "#E6F1FC"
            ax.add_patch(Rectangle((x + col * size, y + row * size), size, size,
                                   facecolor=color, linewidth=0))
    ax.add_patch(Rectangle((x, y), 3 * size, 3 * size, fill=False,
                           edgecolor="#86AAC9", linewidth=0.7))


def operation(ax, y, title, source, output):
    rounded(ax, 276, y, 208, 44, face="#FFFFFF", edge="#D7CDEB", radius=6)
    label(ax, 288, y + 31.0, title, size=10.9, color=VIOLET, bold=True)
    label(ax, 288, y + 13, source, size=9.3)
    arrow(ax, 378, y + 13, 390, y + 13)
    label(ax, 396, y + 13, output, size=9.3, bold=True)


def check(ax, x, y):
    ax.add_patch(Circle((x, y), 7.1, facecolor="#D8EEE1", edgecolor="#B3D5C0", linewidth=0.65))
    ax.plot([x - 3.0, x - 0.7, x + 3.8], [y - 0.2, y - 2.7, y + 2.7],
            color=GREEN, lw=1.25, solid_capstyle="round", solid_joinstyle="round")


def main():
    fig = plt.figure(figsize=(7.6, 2.51), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 760), ylim=(0, 251))
    ax.set_axis_off()

    stage(ax, 6, 236, "a", "Task prompt", COLS["prompt"])
    stage(ax, 266, 228, "b", "Model operations", COLS["operations"])
    stage(ax, 518, 236, "c", "Independent checks", COLS["validation"])
    arrow(ax, 244, 128, 263, 128)
    arrow(ax, 496, 128, 515, 128)

    rounded(ax, 16, 122, 216, 83, face="#FFFFFF", edge="#C6DEF4")
    label(ax, 28, 190, "Supplied specification", size=10.8, color=BLUE, bold=True)
    label(ax, 28, 174, "Remapped stack VM", size=9.6)
    label(ax, 28, 156, "A7 n: push n   3C: add", size=9.0, color=MUTED, mono=True)
    for index, opcode in enumerate(["A7", "02", "A7", "03", "3C"]):
        x = 28 + 27 * index
        rounded(ax, x, 129, 22, 16, face="#E9F3FB", radius=3)
        label(ax, x + 11, 137, opcode, size=9.0, color=BLUE, bold=True, align="center", mono=True)

    rounded(ax, 16, 57, 216, 58, face="#FFFFFF", edge="#C6DEF4")
    label(ax, 28, 100, "Public-format contract", size=10.8, color=BLUE, bold=True)
    label(ax, 28, 80, "Checkerboard PNG", size=9.6)
    grid_thumbnail(ax, 193, 68)

    operation(ax, 161, "Read", "Raw artifact", "Prediction")
    operation(ax, 109, "Write", "Task contract", "Artifact")
    operation(ax, 57, "Repair", "Faulty input", "Patch")

    rounded(ax, 528, 132, 216, 73, face="#FFFFFF", edge="#C1DFCD")
    check(ax, 544, 189)
    label(ax, 558, 189, "Structure", size=10.9, color=GREEN, bold=True)
    label(ax, 540, 168, "Valid headers and fields", size=9.5)
    label(ax, 540, 151, "Correct checksums (if used)", size=9.5)

    rounded(ax, 528, 57, 216, 68, face="#FFFFFF", edge="#C1DFCD")
    check(ax, 544, 109)
    label(ax, 558, 109, "Semantics", size=10.9, color=GREEN, bold=True)
    label(ax, 540, 88, "Expected values, behavior,", size=9.5)
    label(ax, 540, 71, "or decoded content", size=9.5)

    feedback_path = DrawingPath(
        [(638, 45), (638, 31), (638, 23), (629, 23),
         (389, 23), (380, 23), (380, 31), (380, 43)],
        [DrawingPath.MOVETO, DrawingPath.LINETO, DrawingPath.CURVE3, DrawingPath.CURVE3,
         DrawingPath.LINETO, DrawingPath.CURVE3, DrawingPath.CURVE3, DrawingPath.LINETO],
    )
    ax.add_patch(FancyArrowPatch(
        path=feedback_path, arrowstyle="-|>", mutation_scale=9.5,
        linewidth=1.15, linestyle=(0, (3.4, 2.3)), color=GREEN,
    ))
    rounded(ax, 393, 13, 232, 20, face="#FFFFFF", radius=0)
    label(ax, 509, 23, "Optional validator feedback", size=9.5, color=GREEN,
          bold=True, align="center")

    fig.savefig(OUTPUT / "fig1_overview.pdf", metadata={
        "Title": "RepresentationBench overview",
        "Creator": "Matplotlib",
        "CreationDate": None,
    })
    fig.savefig(OUTPUT / "fig1_overview.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
