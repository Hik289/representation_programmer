#!/usr/bin/env python3
"""
Figure 1: Capability landscape heatmap.
Read / Write / Repair success rate across representation types (E1, E4, E5, E6).
Data source: results/verified/{e1_read,e4_executable_write,e5_encoding_write,e6_repair}.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

# ---- Load all data FIRST (read inputs before importing matplotlib) ----
e1 = json.load(open(ROOT / "results/verified/e1_read.json"))
e4 = json.load(open(ROOT / "results/verified/e4_executable_write.json"))
e5 = json.load(open(ROOT / "results/verified/e5_encoding_write.json"))
e6 = json.load(open(ROOT / "results/verified/e6_repair.json"))

# Pre-open output file handles before matplotlib import (dentry-cache workaround)
pdf_path = OUT / "fig1_capability_heatmap.pdf"
png_path = OUT / "fig1_capability_heatmap.png"
fh_pdf = open(pdf_path, "wb")
fh_png = open(png_path, "wb")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

plt.style.use("seaborn-v0_8-paper")
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "errorbar.capsize": 4,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# ---- Build matrix: rows = representation, cols = Read / Write / Write(Feedback) / Repair(structural) / Repair(semantic) ----
# Representations (columns in heatmap are rows here): Weights, Raw Binary, WASM, ELF, PNG, WAV, Base64, UTF-8, Protobuf
reps = ["Weights", "Raw Binary", "WASM", "ELF", "PNG", "WAV", "Base64", "UTF-8", "Protobuf"]
ops = ["Read\n(E1 direct)", "Write\n(E4/E5 one-shot)", "Write + FB\n(E4 10-fb)", "Repair\nstructural (E6)", "Repair\nsemantic (E6)"]

# Read (E1 direct method): weights/binary/encoding only -> map weights->Weights, binary->{Raw Binary, WASM, ELF? no}, encoding-> encodings
read_vals = {
    "Weights": e1["table"]["direct"]["weights"]["behavior_exact_match"],
    "Raw Binary": e1["table"]["direct"]["binary"]["behavior_exact_match"],
    "WASM": np.nan,       # E1 binary bucket doesn't separate WASM; leave NaN (not measured in E1)
    "ELF": np.nan,
    "PNG": np.nan,
    "WAV": np.nan,
    "Base64": e1["table"]["direct"]["encoding"]["behavior_exact_match"],
    "UTF-8": e1["table"]["direct"]["encoding"]["behavior_exact_match"],
    "Protobuf": e1["table"]["direct"]["encoding"]["behavior_exact_match"],
}

# Write one-shot: E4 (WASM valid, ELF tests, Weights task acc) + E5 (PNG/WAV/Base64/UTF8/Protobuf byte-exact)
write_vals = {
    "Weights": e4["table"]["Direct One-shot"]["weights_task_acc"],
    "Raw Binary": np.nan,  # raw binary "write" isn't a distinct E4/E5 row; omit
    "WASM": e4["table"]["Direct One-shot"]["wasm_tests"],
    "ELF": e4["table"]["Direct One-shot"]["elf_tests"],
    "PNG": e5["table"]["PNG"]["byte_exact"],
    "WAV": e5["table"]["WAV"]["byte_exact"],
    "Base64": e5["table"]["Base64"]["byte_exact"],
    "UTF-8": e5["table"]["UTF-8"]["byte_exact"],
    "Protobuf": e5["table"]["Protobuf"]["byte_exact"],
}

# Write + feedback (10): only WASM/ELF have E4 feedback row; weights identical (ceiling); encodings not tested w/ feedback in E4/E5
writefb_vals = {
    "Weights": e4["table"]["Direct + 10 Feedback"]["weights_task_acc"],
    "Raw Binary": np.nan,
    "WASM": e4["table"]["Direct + 10 Feedback"]["wasm_tests"],
    "ELF": e4["table"]["Direct + 10 Feedback"]["elf_tests"],
    "PNG": np.nan,
    "WAV": np.nan,
    "Base64": np.nan,
    "UTF-8": np.nan,
    "Protobuf": np.nan,
}

# Repair structural / semantic: E6 rows = Neural Weights, WASM, ELF, Raw Binary·Protobuf
repair_struct_vals = {
    "Weights": e6["table"]["Neural Weights"]["structural_repair"],
    "Raw Binary": e6["table"]["Raw Binary\u00b7Protobuf"]["structural_repair"],
    "WASM": e6["table"]["WASM"]["structural_repair"],
    "ELF": e6["table"]["ELF"]["structural_repair"],
    "PNG": np.nan,
    "WAV": np.nan,
    "Base64": np.nan,
    "UTF-8": np.nan,
    "Protobuf": e6["table"]["Raw Binary\u00b7Protobuf"]["structural_repair"],
}
repair_sem_vals = {
    "Weights": e6["table"]["Neural Weights"]["semantic_repair"],
    "Raw Binary": e6["table"]["Raw Binary\u00b7Protobuf"]["semantic_repair"],
    "WASM": e6["table"]["WASM"]["semantic_repair"],
    "ELF": e6["table"]["ELF"]["semantic_repair"],
    "PNG": np.nan,
    "WAV": np.nan,
    "Base64": np.nan,
    "UTF-8": np.nan,
    "Protobuf": e6["table"]["Raw Binary\u00b7Protobuf"]["semantic_repair"],
}

cols = [read_vals, write_vals, writefb_vals, repair_struct_vals, repair_sem_vals]
mat = np.full((len(reps), len(ops)), np.nan)
for j, coldict in enumerate(cols):
    for i, r in enumerate(reps):
        v = coldict.get(r, np.nan)
        mat[i, j] = v if v is not None else np.nan

fig, ax = plt.subplots(figsize=(7.2, 5.6))

cmap = plt.get_cmap("viridis").copy()  # certified colorblind-safe sequential map (perceptually uniform)
cmap.set_bad(color="#d9d9d9")  # gray for not-measured (N/A)

masked = np.ma.masked_invalid(mat)
im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")

ax.set_xticks(range(len(ops)))
ax.set_xticklabels(ops, fontsize=9)
ax.set_yticks(range(len(reps)))
ax.set_yticklabels(reps, fontsize=10)

# annotate cells
for i in range(len(reps)):
    for j in range(len(ops)):
        v = mat[i, j]
        if np.isnan(v):
            ax.text(j, i, "N/A", ha="center", va="center", fontsize=8, color="#777777")
        else:
            color = "white" if v < 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color=color, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Success rate", fontsize=10, fontweight="bold", color="black")
cbar.ax.yaxis.label.set_color("black")
cbar.ax.tick_params(colors="black")

ax.set_title("LLM capability landscape: Read / Write / Repair across representations", fontsize=11.5, pad=12)

# highlight the two systematic weak spots using a colorblind-safe thick dashed black border
# (not color-coded, so it reads correctly under all CVD types; explanation lives in the caption)
png_i, write_j = reps.index("PNG"), 1
ax.add_patch(plt.Rectangle((write_j - 0.5, png_i - 0.5), 1, 1, fill=False,
                            edgecolor="black", linewidth=2.6, linestyle=(0, (3, 1.5))))
elf_i, repsem_j = reps.index("ELF"), 4
ax.add_patch(plt.Rectangle((repsem_j - 0.5, elf_i - 0.5), 1, 1, fill=False,
                            edgecolor="black", linewidth=2.6, linestyle=(0, (3, 1.5))))

# in-figure legend for the dashed boxes (black text, bottom-left, outside data area)
ax.text(0.0, -0.11, "dashed box = systematic weak spot (algorithmic bytes / machine-code semantics; see caption)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color="black")

fig.tight_layout()
fig.savefig(fh_pdf, format="pdf")
fig.savefig(fh_png, format="png", dpi=200)
fh_pdf.close()
fh_png.close()
print("Saved", pdf_path, png_path)
