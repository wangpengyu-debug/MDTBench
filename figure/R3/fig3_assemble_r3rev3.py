#!/usr/bin/env python3
"""Figure 3 revision 3: manuscript labels and proprietary Qwen3.7-Plus.

Reads existing R3 tables and writes figures_r3rev3/fig3_assembled.{pdf,svg,png}.
Dimension and content-category labels are kept separate; colourbars identify
 their corresponding panels explicitly.
"""

from __future__ import annotations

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
TABLES = SCRIPT_DIR.parents[1] / "publication/data/r3"
OUT = SCRIPT_DIR.parents[1] / "publication/figures/main_fig4"
OUT.mkdir(parents=True, exist_ok=True)

FIG_W = 6.69            # 169.9 mm = manuscript text width
FIG_H = 7.90

LETTERS = {"gap": "a", "failure": "b", "dimensions": "c", "categories": "d"}

FONT = {
    "base": 8.5, "label": 9.0, "tick": 8.0, "legend": 8.0, "letter": 11.0,
    "inline": 7.0, "note": 7.0, "small": 6.5, "cbar": 7.0,
}

# data keys (tables/*.csv) are unchanged; FAMILY_LABEL / NAME_FIX carry the
# manuscript wording
FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
    "Other": "#6B6B6B",
}
FAMILY_ORDER = ["Closed-source general", "Open-source general", "Medical LVLM"]
FAMILY_LABEL = {
    "Closed-source general": "Proprietary general-purpose",
    "Open-source general": "Open-weight general-purpose",
    "Medical LVLM": "Medically specialised",
}
NAME_FIX = {"HuatuoGPT-34B": "HuatuoGPT-Vision-34B", "Qwen 3.7 Plus": "Qwen3.7-Plus"}
GRID = "#E6E6E6"
INK = "#303030"
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "nature_blue", ["#F2F2F2", "#BFD7EA", "#4C78A8", "#174A75"])

DIMENSION_LABELS = {
    "decision_completeness": "Decision\ncompleteness",
    "source_fidelity": "Source\nfidelity",
    "clinical_actionability": "Clinical\nactionability",
    "uncertainty_and_contingency_preservation": "Uncertainty and\ncontingency",
    "conciseness_and_structure": "Conciseness\nand structure",
}
CATEGORY_LABELS = {
    "diagnostic_consensus": "Diagnostic\nconsensus",
    "treatment_or_procedure": "Treatment or\nprocedural decisions",
    "investigation_plan": "Investigations",
    "monitoring_and_surveillance": "Monitoring and\nsurveillance",
    "follow_up": "Follow-up\narrangements",
    "referral_and_coordination": "Referrals and\ncoordination",
    "supportive_care": "Supportive\ncare",
    "uncertainty_and_contingency": "Uncertainty or\ncontingency planning",
}
ERROR_SPECS = [
    (["critical_omission"], "Critical omission", "#174A75"),
    (["important_omission"], "Important omission", "#4C78A8"),
    (["minor_omission"], "Minor omission", "#BFD7EA"),
    (["unsupported_addition"], "Unsupported addition", "#E69F00"),
    (["contradiction"], "Contradiction", "#D55E00"),
    (["uncertainty_distortion"], "Uncertainty distortion", "#CC79A7"),
    (["unsafe_recommendation", "overgeneralisation"],
     "Unsafe or overgeneralised", "#009E73"),
]
LABEL_ROT = 38


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONT["base"],
        "axes.labelsize": FONT["label"],
        "axes.labelweight": "bold",
        "axes.titlesize": FONT["base"],
        "xtick.labelsize": FONT["tick"],
        "ytick.labelsize": FONT["tick"],
        "legend.fontsize": FONT["legend"],
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "mdtbench-fig3",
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


def load():
    ms = pd.read_csv(TABLES / "r3_model_summary.csv")
    order_df = pd.read_csv(TABLES / "model_order_used.csv").sort_values("plot_order")
    order = list(order_df["model"])
    names = {m: NAME_FIX.get(n, n) for m, n in zip(order_df["model"], order_df["display_name"])}
    families = dict(zip(order_df["model"], order_df["model_family"]))
    families["qwen/qwen3.7-plus"] = "Closed-source general"
    sm_dims = pd.read_csv(
        TABLES / "r3_sample_metrics.csv",
        usecols=["model", "decision_completeness", "source_fidelity",
                 "clinical_actionability",
                 "uncertainty_and_contingency_preservation",
                 "conciseness_and_structure"])
    cs = pd.read_csv(TABLES / "r3_category_summary.csv")
    er = pd.read_csv(TABLES / "r3_error_profile.csv")
    return ms, order, names, families, sm_dims, cs, er


def metric(ms, name):
    sub = ms[ms.metric == name].set_index("model")
    return sub[["mean", "ci_low", "ci_high"]]


def annotate(ax, matrix):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                colour = "white" if matrix[i, j] >= 0.58 else "#303030"
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=FONT["inline"], color=colour)


def top_labels(ax, labels):
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=LABEL_ROT, ha="left",
             rotation_mode="anchor", fontsize=FONT["tick"], linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2)


# ------------------------------------------------ row 1 left: a, dumbbell --
def draw_gap(ax, ms, order, names, families):
    overall = metric(ms, "overall_rubric").reindex(order)
    dec = metric(ms, "decisions_rubric").reindex(order)
    fin = metric(ms, "final_rubric").reindex(order)
    diff = metric(ms, "section_difference").reindex(order)
    y = np.arange(len(order))[::-1]
    x_col = 0.875

    for yi, m in zip(y, order):
        colour = FAMILY_COLORS.get(families[m], FAMILY_COLORS["Other"])
        xf, xd = fin.loc[m, "mean"], dec.loc[m, "mean"]
        ax.plot([xf, xd], [yi, yi], color=colour, linewidth=1.8,
                solid_capstyle="round", zorder=3)
        ax.scatter([xd], [yi], s=30, facecolor=colour, edgecolor="white",
                   linewidth=0.6, zorder=5)
        ax.scatter([xf], [yi], s=30, facecolor="white", edgecolor=colour,
                   linewidth=1.0, zorder=5)
        ov, lo, hi = overall.loc[m, ["mean", "ci_low", "ci_high"]]
        ax.errorbar([ov], [yi], xerr=[[ov - lo], [hi - ov]], fmt="none",
                    ecolor="#4D4D4D", elinewidth=0.8, capsize=1.6,
                    capthick=0.6, zorder=4)
        ax.scatter([ov], [yi], s=17, marker="D", facecolor="#303030",
                   edgecolor="white", linewidth=0.4, zorder=6)
        ax.text(x_col, yi, f"{diff.loc[m, 'mean']:+.2f}".replace("-", "−"),
                ha="right", va="center", fontsize=FONT["inline"] + 0.5,
                color="#5A5A5A", zorder=4)

    ax.text(x_col, len(order) - 0.28, "FC − DAP", ha="right", va="bottom",
            fontsize=FONT["note"] + 0.5, color=INK, fontweight="bold")
    ax.set_yticks(y, [names[m] for m in order])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(0.04, 0.89)
    ax.set_ylim(-0.7, len(order) + 0.55)
    ax.set_xticks(np.arange(0.1, 0.81, 0.1))
    ax.set_xticklabels([f"{v:.1f}" for v in np.arange(0.1, 0.81, 0.1)])
    ax.set_xlabel("MDT documentation score")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)


# -------------------------------------------- row 1 right: b, error profile --
def draw_failure(ax, ms, order, names, er):
    burden = er.pivot_table(index="model", columns="error_type",
                            values="weighted_error_burden_per_100").reindex(order)
    share = metric(ms, "omission_share").reindex(order)["mean"]
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for cols, label, colour in ERROR_SPECS:
        vals = burden[cols].sum(axis=1).to_numpy()
        ax.barh(y, vals, left=left, height=0.66, color=colour,
                edgecolor="white", linewidth=0.35, label=label, zorder=3)
        left += vals
    for yi, total, s in zip(y, left, share.to_numpy()):
        ax.text(total + 1.8, yi, f"{s:.0%} omissions", ha="left", va="center",
                fontsize=FONT["inline"], color="#6B6B6B", zorder=4)

    ax.set_yticks(y, [names[m] for m in order])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(0, 136)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("Weighted error\n(per 100 positive-weight points)")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)


# ------------------------------------------- row 2: c + d heatmap block --
def draw_block(fig, ax_dstrip, ax_d, ax_bar, ax_c, cax_top, cax_bot,
               order, names, sm_dims, cs):
    dim_means = sm_dims.groupby("model").mean()
    dims = list(dim_means.mean().sort_values(ascending=False).index)
    mat_d = dim_means.reindex(order)[dims].to_numpy()

    pooled = (cs.assign(w=cs.weighted_satisfaction * cs.positive_weight_total)
                .groupby("category")
                .apply(lambda d: d.w.sum() / d.positive_weight_total.sum(),
                       include_groups=False))
    cats = list(pooled.sort_values(ascending=False).index)
    mat_c = (cs.pivot_table(index="model", columns="category",
                            values="weighted_satisfaction")
               .reindex(order)[cats].to_numpy())
    criteria = (cs.groupby("category")["applicable_criteria"].mean()
                  .round().astype(int).reindex(cats))

    # --- c: range strip (min-max of model means, pooled mean) over the heatmap
    xd = np.arange(len(dims))
    lo, hi = mat_d.min(axis=0), mat_d.max(axis=0)
    pooled_d = mat_d.mean(axis=0)
    ax_dstrip.vlines(xd, lo, hi, color="#9FB6C9", linewidth=5.0, zorder=3)
    ax_dstrip.scatter(xd, pooled_d, s=16, color="#174A75", zorder=4)
    ax_dstrip.set_ylim(0, 1.0)
    ax_dstrip.set_yticks([0, 0.5, 1.0])
    ax_dstrip.set_yticklabels(["0", "0.5", "1"])
    ax_dstrip.tick_params(axis="y", labelsize=FONT["cbar"], length=1.8,
                          width=0.5, pad=1.5)
    ax_dstrip.set_ylabel("Model means\n(min–max)", fontsize=FONT["legend"],
                         fontweight="bold", linespacing=1.1)
    top_labels(ax_dstrip, [DIMENSION_LABELS[d] for d in dims])
    # Two-line vertical headers give each dimension its own aligned column.
    plt.setp(ax_dstrip.get_xticklabels(), rotation=90, ha="left", va="center",
             rotation_mode="anchor", fontsize=7.0, linespacing=1.1)
    ax_dstrip.tick_params(axis="x", pad=5)
    ax_dstrip.set_xlim(-0.55, len(dims) - 0.45)
    clean(ax_dstrip, ygrid=True)
    ax_dstrip.spines["bottom"].set_visible(False)

    im_d = ax_d.imshow(mat_d, cmap=HEAT_CMAP, vmin=0, vmax=1, aspect="auto",
                       interpolation="nearest")
    annotate(ax_d, mat_d)
    ax_d.tick_params(axis="x", length=0, labelbottom=False)
    ax_d.set_yticks(np.arange(len(order)), [names[m] for m in order])
    ax_d.tick_params(axis="y", length=0, pad=2, labelsize=FONT["tick"])
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    ax_d.set_xlabel("Documentation dimensions\n(LLM evaluator ratings)", labelpad=5)

    # --- d: criteria-count bar over the category heatmap
    x = np.arange(len(cats))
    ax_bar.bar(x, criteria.to_numpy(), width=0.62, color="#9FB6C9",
               edgecolor="white", linewidth=0.4, zorder=3)
    for xi, n in zip(x, criteria.to_numpy()):
        ax_bar.text(xi, n + 90, f"{n:,}", ha="center", va="bottom",
                    fontsize=FONT["small"], color="#5A5A5A")
    ax_bar.set_ylim(0, criteria.max() * 1.32)
    ax_bar.set_yticks([0, 1000, 2000])
    ax_bar.set_yticklabels(["0", "1,000", "2,000"])
    ax_bar.yaxis.tick_right()          # left side is under the rotated labels
    ax_bar.yaxis.set_label_position("right")
    ax_bar.set_ylabel("Reference\ncriteria (n)", fontsize=FONT["legend"],
                      fontweight="bold", linespacing=1.1, rotation=270,
                      labelpad=14)
    ax_bar.tick_params(axis="y", labelsize=FONT["cbar"], length=1.8, width=0.5,
                       pad=1.5)
    top_labels(ax_bar, [CATEGORY_LABELS[c] for c in cats])
    plt.setp(ax_bar.get_xticklabels(), rotation=90, ha="left", va="center",
             rotation_mode="anchor", fontsize=7.0, linespacing=1.1)
    ax_bar.tick_params(axis="x", pad=5)
    ax_bar.set_xlim(-0.55, len(cats) - 0.45)
    clean(ax_bar, ygrid=True)
    ax_bar.spines["bottom"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.spines["right"].set_visible(True)

    im_c = ax_c.imshow(mat_c, cmap=HEAT_CMAP, vmin=0, vmax=1, aspect="auto",
                       interpolation="nearest")
    annotate(ax_c, mat_c)
    ax_c.tick_params(axis="y", length=0, labelleft=False)
    ax_c.tick_params(axis="x", length=0, labelbottom=False)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xlabel("Clinical content categories\n(weighted criterion satisfaction)",
                    labelpad=5)

    for cax, im, label in ((cax_top, im_d, "Panel c: Mean dimension\nrating"),
                           (cax_bot, im_c, "Panel d: Weighted criterion\nsatisfaction")):
        bar = fig.colorbar(im, cax=cax)
        bar.set_label(label, fontsize=FONT["cbar"], fontweight="bold",
                      linespacing=1.1)
        bar.ax.tick_params(labelsize=FONT["cbar"], length=1.6, width=0.5)
        bar.set_ticks([0, 0.5, 1.0])
        bar.set_ticklabels(["0", "0.5", "1"])
        bar.outline.set_linewidth(0.5)


def letter(fig, x, y, ch):
    fig.text(x, y, ch, fontsize=FONT["letter"], fontweight="bold",
             ha="left", va="bottom")


def main() -> None:
    configure()
    ms, order, names, families, sm_dims, cs, er = load()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # ---- row 1: a (dumbbell) | b (error profile)
    A_L, A_R = 0.205, 0.515
    B_L, B_R = 0.705, 0.985
    R1_TOP, R1_BOT = 0.967, 0.705
    ax_gap = fig.add_axes([A_L, R1_BOT, A_R - A_L, R1_TOP - R1_BOT])
    ax_fail = fig.add_axes([B_L, R1_BOT, B_R - B_L, 0.905 - R1_BOT])
    draw_gap(ax_gap, ms, order, names, families)
    draw_failure(ax_fail, ms, order, names, er)

    # error-type legend above b
    d_handles = [Patch(facecolor=c, label=l) for _, l, c in ERROR_SPECS]
    fig.legend(handles=d_handles, frameon=False, ncol=2, loc="lower left",
               bbox_to_anchor=(0.560, 0.910), handlelength=1.0,
               handleheight=0.85, columnspacing=0.8, handletextpad=0.4,
               fontsize=FONT["note"])

    # dumbbell keys + footnote below a
    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.6,
               markerfacecolor="#6B6B6B", markeredgecolor="white",
               markeredgewidth=0.6, label="Decisions and plan (DAP)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.6,
               markerfacecolor="white", markeredgecolor="#6B6B6B",
               markeredgewidth=1.0, label="Final conclusion (FC)"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=3.8,
               markerfacecolor="#303030", markeredgecolor="white",
               markeredgewidth=0.4, label="Overall (95% CI)"),
    ]
    xa = (A_L + A_R) / 2 - 0.02
    fig.legend(handles=marker_handles, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(xa, 0.640), handletextpad=0.3, columnspacing=0.8,
               labelspacing=0.3, fontsize=FONT["note"])
    fam_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=4.4,
               markerfacecolor=FAMILY_COLORS[f], markeredgecolor="none",
               label=FAMILY_LABEL.get(f, f)) for f in FAMILY_ORDER
    ]
    fig.legend(handles=fam_handles, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(xa, 0.594), handletextpad=0.3, columnspacing=0.8,
               labelspacing=0.3, fontsize=FONT["note"])

    # ---- row 2: c (dimensions block) | d (categories block)
    gs = fig.add_gridspec(2, 3, left=A_L, right=0.905, top=0.420, bottom=0.065,
                          height_ratios=[0.19, 1.0], width_ratios=[5, 8, 0.20],
                          hspace=0.07, wspace=0.26)
    ax_dstrip = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[1, 0], sharex=ax_dstrip)
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    sub_c = gs[1, 2].subgridspec(2, 1, hspace=0.45)
    cax_top = fig.add_subplot(sub_c[0])
    cax_bot = fig.add_subplot(sub_c[1])
    draw_block(fig, ax_dstrip, ax_d, ax_bar, ax_c, cax_top, cax_bot,
               order, names, sm_dims, cs)

    # ---- panel letters
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    letter(fig, 0.012, 0.972, LETTERS["gap"])
    fb = inv.transform_bbox(ax_fail.get_tightbbox(renderer))
    letter(fig, fb.x0 - 0.012, 0.972, LETTERS["failure"])
    letter(fig, 0.012, 0.497, LETTERS["dimensions"])
    bb = inv.transform_bbox(ax_bar.get_tightbbox(renderer))
    letter(fig, bb.x0 - 0.012, 0.497, LETTERS["categories"])

    for name, kwargs in (("fig3_assembled.svg", {"format": "svg"}),
                         ("fig3_assembled.pdf", {"format": "pdf"}),
                         ("fig3_assembled.png", {"format": "png", "dpi": 600})):
        fig.savefig(OUT / name,
                    metadata={"Date": None} if name.endswith("svg") else None,
                    **kwargs)
        print(f"wrote {OUT / name}")
    plt.close(fig)


if __name__ == "__main__":
    main()

