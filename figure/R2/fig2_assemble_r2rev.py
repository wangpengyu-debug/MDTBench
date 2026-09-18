#!/usr/bin/env python3
"""Assemble the revised Figure 2 as ONE matplotlib figure (no SVG stitching).

Sized to the manuscript's text block: A4 with 20.1 mm left/right margins
-> 169.9 mm (6.69 in) usable width. Insert the PDF/SVG into Word at 100 %
and every label prints at its designed point size.

Outputs (figures_r2rev/): fig2_assembled.svg / .pdf / .png (600 dpi)

Panel letters follow reading order (a, b top row; c = team-size row;
d = role-recall heatmap). If you prefer to keep the manuscript's current
c/d assignment (heatmap = c), swap the two entries in LETTERS below and
no other change is needed.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent
TABLES = SCRIPT_DIR / "tables"
OUT = SCRIPT_DIR / "figures_r2rev"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------ geometry ----
FIG_W = 6.69          # inches = 169.9 mm = A4 text width of the manuscript
FIG_H = 8.15          # leaves ~65 mm for the caption on the same page

LETTERS = {"composition": "a", "pr": "b", "teamsize": "c", "heatmap": "d"}

# ------------------------------------------------------------- palette ----
FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
    "Medical LLM": "#009E73",
    "Other": "#6B6B6B",
}
FAMILY_ORDER = ["Closed-source general", "Open-source general", "Medical LVLM"]
GRID = "#E6E6E6"
INK = "#303030"

SHORT_NAMES = {
    "gpt-5.5": "GPT-5.5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "FreedomIntelligence/HuatuoGPT-Vision-34B": "HuatuoGPT-34B",
    "ZJU-AI4H/Hulu-Med-30A3": "Hulu-Med-30A3",
    "lingshu-medical-mllm/Lingshu-32B": "Lingshu-32B",
    "meta-llama/llama-4-maverick": "Llama 4 Maverick",
    "qwen/qwen3.7-plus": "Qwen 3.7 Plus",
    "qwen/qwen3-vl-235b-a22b-instruct": "Qwen3-VL-235B",
    "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL-30B",
}


def short_name(model: str) -> str:
    return SHORT_NAMES.get(model, model.split("/")[-1].replace("_", " "))


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.labelweight": "bold",       # bold x/y axis titles everywhere
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "svg.fonttype": "none",           # keep text editable in the SVG
        "pdf.fonttype": 42,               # embed TrueType in the PDF
        "svg.hashsalt": "mdtbench-fig2",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def clean(ax, xgrid=False, ygrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.45, zorder=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def strip_title(ax, text):
    ax.set_title(text, fontsize=6.8, color=INK, pad=3.0, fontweight="normal",
                 bbox={"facecolor": "#F4F4F4", "edgecolor": "#BFBFBF",
                       "linewidth": 0.5, "boxstyle": "square,pad=0.32"})


# ----------------------------------------------------------------- data ----
def load():
    mm = pd.read_csv(TABLES / "model_metrics.csv")
    pc = pd.read_csv(TABLES / "per_case_metrics.csv")
    rl = pd.read_csv(TABLES / "role_level_metrics.csv")
    ri = pd.read_csv(TABLES / "reference_inventory.csv")
    order = pd.read_csv(TABLES / "model_order_used.csv").sort_values("plot_order")
    return mm, pc, rl, ri, list(order["model_name"])


def role_support(ri: pd.DataFrame) -> dict[str, int]:
    support: dict[str, int] = {}
    for value in ri["reference_roles_canonical"]:
        for role in set(json.loads(value)):
            support[role] = support.get(role, 0) + 1
    return support


def cluster_bootstrap(frame, col, n_boot=2000, seed=17):
    rng = np.random.default_rng(seed)
    by_case = frame.groupby("case_id")[col].agg(["sum", "count"])
    sums = by_case["sum"].to_numpy(float)
    counts = by_case["count"].to_numpy(float)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# -------------------------------------------------------------- panel a ----
def draw_composition(ax, mm, pc, order):
    comp = (pc.groupby("model_name")
              .agg(tp=("tp", "mean"), fn=("fn", "mean"), fp=("fp", "mean"))
              .reindex(order))
    meta = mm.set_index("model_name").reindex(order)
    ref_mean = float(meta["mean_reference_team_size"].mean())
    y = np.arange(len(order))[::-1]

    for yi, model in zip(y, order):
        colour = FAMILY_COLORS.get(meta.loc[model, "model_family"], FAMILY_COLORS["Other"])
        tp, fn, fp = comp.loc[model, ["tp", "fn", "fp"]]
        ax.barh(yi, tp, height=0.66, color=colour, edgecolor="white",
                linewidth=0.4, zorder=3)
        ax.barh(yi, fn, left=tp, height=0.66, color=colour, alpha=0.26,
                edgecolor="white", linewidth=0.4, zorder=3)
        ax.barh(yi, fp, left=tp + fn, height=0.66, color="#BDBDBD", alpha=0.85,
                edgecolor="white", linewidth=0.4, zorder=3)
        ax.text(tp - 0.14, yi, f"{tp:.1f}", ha="right", va="center",
                fontsize=6.0, color="white", zorder=4)
        ax.text(tp + fn - 0.14, yi, f"{fn:.1f}", ha="right", va="center",
                fontsize=6.0, color=INK, zorder=4)
        ax.text(tp + fn + fp + 0.16, yi, f"+{fp:.1f}", ha="left", va="center",
                fontsize=6.0, color="#6B6B6B", zorder=4)
        ax.text(11.15, yi, f"{meta.loc[model, 'sample_f1']:.3f}", ha="right",
                va="center", fontsize=6.3, color=INK, zorder=4)

    ax.axvline(ref_mean, color="#4D4D4D", linestyle=(0, (3, 2)), linewidth=0.7, zorder=5)
    ax.text(ref_mean - 0.1, len(order) - 0.30, f"reference team\n({ref_mean:.2f} specialists)",
            ha="right", va="bottom", fontsize=6.0, color="#4D4D4D", linespacing=1.15)
    ax.text(11.15, len(order) - 0.30, "F1", ha="right", va="bottom",
            fontsize=6.6, color=INK, fontweight="bold")

    ax.set_yticks(y, [short_name(m) for m in order])
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(0, 11.3)
    ax.set_ylim(-0.75, len(order) + 0.55)
    ax.set_xticks(np.arange(0, 9, 2))
    ax.set_xlabel("Specialists per case (mean)")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)

    handles = [Patch(facecolor="#6B6B6B", label="Recovered"),
               Patch(facecolor="#6B6B6B", alpha=0.26, label="Missed"),
               Patch(facecolor="#BDBDBD", alpha=0.85, label="Extra")]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper left",
              bbox_to_anchor=(-0.015, -0.185), handlelength=1.0,
              handleheight=0.85, columnspacing=1.0, handletextpad=0.45,
              borderaxespad=0, borderpad=0)
    ax.text(-0.015, -0.272, "Exact reference team recovered in 0.2\u20132.8% of cases",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
            color="#6B6B6B")


# -------------------------------------------------------------- panel b ----
def draw_pr(ax, mm, order):
    data = mm.set_index("model_name").reindex(order).reset_index()
    xlo, xhi = 0.545, 0.905
    ylo, yhi = 0.455, 0.815
    ax.set_box_aspect(1.0)
    ax.set_anchor("N")

    p = np.linspace(0.001, 1.0, 4000)
    for f1 in (0.55, 0.60, 0.65, 0.70, 0.75):
        denom = 2 * p - f1
        r = np.where(denom > 0, f1 * p / denom, np.nan)
        keep = (r >= ylo) & (r <= yhi) & (p >= xlo) & (p <= xhi)
        if not keep.any():
            continue
        ax.plot(p[keep], r[keep], color="#D4D4D4", linewidth=0.55, zorder=1)
        r_lab = yhi - 0.006
        p_lab = f1 * r_lab / (2 * r_lab - f1)
        if not (xlo + 0.05 <= p_lab <= xhi - 0.05):
            p_lab = xlo + 0.012
            r_lab = f1 * p_lab / (2 * p_lab - f1)
            if not (ylo + 0.02 <= r_lab <= yhi - 0.02):
                continue
        slope = -(f1 ** 2) / ((2 * p_lab - f1) ** 2)
        ax.text(p_lab, r_lab, f"F1 {f1:.2f}", color="#9A9A9A", fontsize=5.6,
                ha="center", va="center", rotation=np.degrees(np.arctan(slope)),
                rotation_mode="anchor",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35},
                zorder=2)

    diag = [max(xlo, ylo), min(xhi, yhi)]
    ax.plot(diag, diag, color="#B0B0B0", linestyle=(0, (4, 3)), linewidth=0.6, zorder=1)
    ax.text(0.640, 0.644, "precision = recall", color="#9A9A9A", fontsize=5.6,
            ha="center", va="center", rotation=45, rotation_mode="anchor",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35}, zorder=2)

    team = data["mean_predicted_team_size"].to_numpy(float)
    sizes = 14 + 56 * (team - team.min()) / np.ptp(team)
    colours = [FAMILY_COLORS.get(f, FAMILY_COLORS["Other"]) for f in data["model_family"]]
    ax.scatter(data["sample_precision"], data["sample_recall"], s=sizes,
               c=colours, edgecolors="white", linewidths=0.6, zorder=4)

    offsets = {
        "Claude Sonnet 4.6": (-7, 0), "Claude Opus 4.8": (6, 5),
        "GPT-5.5": (7, -3), "Qwen3-VL-30B": (-6, 6),
        "Gemini 3.5 Flash": (6, 0), "Hulu-Med-30A3": (-7, 3),
        "Qwen3-VL-235B": (-8, -12), "Qwen 3.7 Plus": (6, 3),
        "Lingshu-32B": (8, 2), "Llama 4 Maverick": (-4, -11),
        "HuatuoGPT-34B": (-8, 0),
    }
    wrapped = {"Claude Sonnet 4.6": "Claude\nSonnet 4.6",
               "Gemini 3.5 Flash": "Gemini\n3.5 Flash"}
    for row in data.itertuples(index=False):
        label = short_name(row.model_name)
        dx, dy = offsets.get(label, (6, 6))
        ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
        va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
        ax.annotate(wrapped.get(label, label),
                    (row.sample_precision, row.sample_recall),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.0,
                    ha=ha, va=va, color=INK, zorder=5, linespacing=1.15,
                    arrowprops={"arrowstyle": "-", "color": "#ADADAD",
                                "linewidth": 0.4, "shrinkA": 0.5, "shrinkB": 2.5})

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ax.tick_params(axis="both", pad=1.6)
    ax.set_xlabel("Sample-wise precision")
    ax.set_ylabel("Sample-wise recall")
    clean(ax)

    fam_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=3.6,
               markerfacecolor=FAMILY_COLORS[f], markeredgecolor="white",
               markeredgewidth=0.5, label=f)
        for f in FAMILY_ORDER if f in set(data["model_family"])
    ]
    fam = ax.legend(handles=fam_handles, frameon=False, loc="upper left",
                    bbox_to_anchor=(-0.34, -0.155), handletextpad=0.3,
                    labelspacing=0.28, fontsize=6.3, borderaxespad=0)
    ax.add_artist(fam)

    size_vals = np.array([team.min(), team.mean(), team.max()])
    size_markers = 14 + 56 * (size_vals - team.min()) / np.ptp(team)
    size_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=np.sqrt(s),
               markerfacecolor="#C4C4C4", markeredgecolor="white",
               markeredgewidth=0.5, label=f"{v:.1f}")
        for v, s in zip(size_vals, size_markers)
    ]
    ax.legend(handles=size_handles, title="Mean predicted team size",
              frameon=False, loc="upper right", bbox_to_anchor=(1.02, -0.155),
              ncol=3, title_fontsize=6.1, fontsize=6.2, handletextpad=0.15,
              columnspacing=0.75, borderpad=0, borderaxespad=0)


# ----------------------------------------------- panel: team-size facets ----
def draw_teamsize(ax_l, ax_r, pc):
    data = pc.copy()
    data["bin"] = np.where(data["reference_team_size"] >= 8, ">=8",
                           data["reference_team_size"].astype(int).astype(str))
    bins = ["4", "5", "6", "7", ">=8"]
    data = data[data["bin"].isin(bins)]
    n_by_bin = (data[data["model_name"] == data["model_name"].iloc[0]]
                .groupby("bin").size().reindex(bins))

    x = np.arange(len(bins))
    specs = [("f1", "Sample-wise specialist F1", ax_l, "Set-level accuracy"),
             ("missing_specialist_count", "Missed specialists per case", ax_r,
              "Omission burden")]
    for col, ylabel, ax, strip in specs:
        for family in FAMILY_ORDER:
            sub = data[data["model_family"] == family]
            if sub.empty:
                continue
            colour = FAMILY_COLORS[family]
            means, los, his = [], [], []
            for b in bins:
                cell = sub[sub["bin"] == b]
                means.append(cell[col].mean())
                lo, hi = cluster_bootstrap(cell, col)
                los.append(lo)
                his.append(hi)
            ax.fill_between(x, los, his, color=colour, alpha=0.16, linewidth=0, zorder=2)
            ax.plot(x, means, color=colour, linewidth=1.15, marker="o",
                    markersize=3.0, markerfacecolor="white",
                    markeredgecolor=colour, markeredgewidth=0.85, zorder=3)
        ax.set_xticks(x, [b.replace(">=", "\u2265") for b in bins])
        ax.set_xlim(-0.22, len(bins) - 0.78)
        ax.set_xlabel("Reference MDT team size")
        ax.set_ylabel(ylabel)
        clean(ax, ygrid=True)
        strip_title(ax, strip)

    ax_l.set_ylim(0.50, 0.80)
    ax_l.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax_r.set_ylim(0.8, 5.0)
    ax_r.set_yticks([1, 2, 3, 4, 5])

    for xi, b in zip(x, bins):
        ax_l.text(xi, 0.505, f"n={int(n_by_bin[b])}", ha="center", va="bottom",
                  fontsize=5.6, color="#8A8A8A")

    spread = (data.groupby(["model_family", "bin"])["f1"].mean()
                  .unstack()[bins].agg(lambda r: r.max() - r.min(), axis=1).max())
    ax_l.text(2.0, 0.787, f"family means vary by \u2264{spread:.02f} across team size",
              ha="center", va="top", fontsize=5.8, color="#8A8A8A")
    ax_r.annotate("omissions more than double\nfrom 4- to \u22658-member teams",
                  xy=(3.92, 4.05), xytext=(0.35, 4.35), fontsize=5.8,
                  color="#8A8A8A", ha="left", va="top", linespacing=1.25,
                  arrowprops={"arrowstyle": "->", "color": "#B0B0B0",
                              "linewidth": 0.5, "shrinkB": 4})


# -------------------------------------------------- panel: role heatmap ----
def draw_heatmap(fig, ax_bar, ax, cax, rl, ri, order):
    support = role_support(ri)
    roles12 = [r for r, _ in sorted(support.items(), key=lambda kv: -kv[1])][:12]
    mean_recall = (rl[rl["canonical_role"].isin(roles12)]
                   .groupby("canonical_role")["recall"].mean())
    roles = list(mean_recall.sort_values(ascending=False).index)

    lookup = rl.set_index(["model_name", "canonical_role"])["recall"].to_dict()
    matrix = np.array([[lookup.get((m, r), np.nan) for r in roles] for m in order])
    cmap = LinearSegmentedColormap.from_list(
        "nature_blue", ["#F2F2F2", "#BFD7EA", "#4C78A8", "#174A75"])

    x = np.arange(len(roles))
    ax_bar.bar(x, [support[r] for r in roles], width=0.62, color="#9FB6C9",
               edgecolor="white", linewidth=0.4, zorder=3)
    for xi, r in zip(x, roles):
        ax_bar.text(xi, support[r] + 24, f"{support[r]}", ha="center",
                    va="bottom", fontsize=5.7, color="#5A5A5A")
    top = max(support[r] for r in roles)
    ax_bar.set_ylim(0, top * 1.95)
    ax_bar.axvline(9.5, color="#9A9A9A", linestyle=(0, (2.5, 1.8)), linewidth=0.6, zorder=2)
    ax_bar.text(10.5, top * 1.90, "common in reference,\nrarely predicted",
                ha="center", va="top", fontsize=5.8, color="#8A8A8A",
                linespacing=1.15)
    ax_bar.set_ylabel("Reference\nsupport (n)", fontsize=6.4, linespacing=1.1,
                      fontweight="bold")
    ax_bar.tick_params(axis="y", labelsize=6.0)
    ax_bar.set_yticks([0, 350, 700])
    ax_bar.tick_params(axis="x", length=0, labelbottom=False)
    ax_bar.set_xlim(-0.55, len(roles) - 0.45)
    clean(ax_bar)
    ax_bar.spines["bottom"].set_visible(False)

    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto",
              interpolation="nearest")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                colour = "white" if matrix[i, j] >= 0.58 else "#303030"
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=6.0, color=colour)
    ax.set_xticks(x, roles)
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right",
             rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=6.3, length=0, pad=1)
    ax.set_yticks(np.arange(len(order)), [short_name(m) for m in order])
    ax.tick_params(axis="y", labelsize=6.8, length=0, pad=1.5)
    ax.set_xlabel("Canonical specialist role (ordered by mean recall)", labelpad=3)
    ax.axvline(9.5, color="#FFFFFF", linewidth=1.6, zorder=4)
    ax.axvline(9.5, color="#9A9A9A", linestyle=(0, (2.5, 1.8)), linewidth=0.6, zorder=5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    image = ax.images[0]
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Role-level recall", fontsize=6.6, fontweight="bold")
    bar.ax.tick_params(labelsize=6.0, length=1.6, width=0.5)
    bar.set_ticks([0, 0.5, 1.0])
    bar.outline.set_linewidth(0.5)


# -------------------------------------------------------------- letters ----
def add_letter(fig, axes, letter, dx=0.010, dy=0.0035, y=None):
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    x0, y1 = 1.0, 0.0
    for ax in axes:
        bb = inv.transform_bbox(ax.get_tightbbox(renderer))
        x0 = min(x0, bb.x0)
        y1 = max(y1, bb.y1)
    fig.text(max(0.003, x0 - dx), y if y is not None else min(0.988, y1 + dy),
             letter, fontsize=9, fontweight="bold", ha="left", va="bottom")


# ----------------------------------------------------------------- main ----
def main() -> None:
    configure()
    mm, pc, rl, ri, order = load()

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # Row 1: composition | precision-recall
    gs1 = fig.add_gridspec(1, 2, left=0.148, right=0.972, top=0.968,
                           bottom=0.688, width_ratios=[1.22, 1.0], wspace=0.36)
    ax_a = fig.add_subplot(gs1[0, 0])
    ax_b = fig.add_subplot(gs1[0, 1])
    draw_composition(ax_a, mm, pc, order)
    draw_pr(ax_b, mm, order)

    # Row 2: team-size facets
    gs2 = fig.add_gridspec(1, 2, left=0.088, right=0.985, top=0.556,
                           bottom=0.400, wspace=0.27)
    ax_l = fig.add_subplot(gs2[0, 0])
    ax_r = fig.add_subplot(gs2[0, 1])
    draw_teamsize(ax_l, ax_r, pc)

    fam_handles = [Line2D([0], [0], color=FAMILY_COLORS[f], linewidth=1.15,
                          marker="o", markersize=3.0, markerfacecolor="white",
                          markeredgecolor=FAMILY_COLORS[f], markeredgewidth=0.85,
                          label=f) for f in FAMILY_ORDER]
    fig.legend(handles=fam_handles, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.545, 0.362), handlelength=1.6,
               columnspacing=1.6, handletextpad=0.5, fontsize=6.6)

    # Row 3: role-recall heatmap with support bar and colorbar
    gs3 = fig.add_gridspec(2, 2, left=0.148, right=0.940, top=0.318,
                           bottom=0.104, height_ratios=[0.32, 1.0],
                           width_ratios=[1.0, 0.018], hspace=0.06, wspace=0.02)
    ax_bar = fig.add_subplot(gs3[0, 0])
    ax_h = fig.add_subplot(gs3[1, 0], sharex=ax_bar)
    cax = fig.add_subplot(gs3[1, 1])
    draw_heatmap(fig, ax_bar, ax_h, cax, rl, ri, order)

    # Panel letters (reading order; edit LETTERS at the top to change)
    fig.canvas.draw()
    add_letter(fig, [ax_a], LETTERS["composition"], y=0.9725)
    add_letter(fig, [ax_b], LETTERS["pr"], y=0.9725)
    add_letter(fig, [ax_l], LETTERS["teamsize"], dy=0.014)
    add_letter(fig, [ax_bar, ax_h], LETTERS["heatmap"])

    for name, kwargs in (("fig2_assembled.svg", {"format": "svg"}),
                         ("fig2_assembled.pdf", {"format": "pdf"}),
                         ("fig2_assembled.png", {"format": "png", "dpi": 600})):
        fig.savefig(OUT / name, metadata={"Date": None} if name.endswith(("svg",)) else None,
                    **kwargs)
        print(f"wrote {OUT / name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
