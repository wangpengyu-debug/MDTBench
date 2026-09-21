#!/usr/bin/env python3
"""Revised Figure 3 panels for MDTBench R3 (MDT Documentation).

a   Documentation-gap dumbbell: decisions-and-plan vs final-conclusion rubric
    score per model (family colours), overall score + 95% CI, per-model delta.
    Replaces the three-marker dot strip.
b+c Merged full-width heatmap block sharing one model axis: five evaluator
    dimensions (left) and eight weighted content categories with their
    criteria-count bar (right). Category labels sit at the top, shared by the
    bar and the heatmap (Jinman's comment); columns ordered by mean score.
d   Weighted failure profile, Okabe-Ito-aligned colours, same model order.

Each panel is a standalone SVG at final print size (88 mm / 169.9 mm).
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
TABLES = SCRIPT_DIR / "tables"
OUT = SCRIPT_DIR / "figures_r3rev"
OUT.mkdir(exist_ok=True)

HALF_W = 3.46          # 88 mm
FULL_W = 6.69          # 169.9 mm = manuscript text width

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
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "nature_blue", ["#F2F2F2", "#BFD7EA", "#4C78A8", "#174A75"])

DIMENSION_LABELS = {
    "decision_completeness": "Decision\ncompleteness",
    "source_fidelity": "Source fidelity",
    "clinical_actionability": "Clinical\nactionability",
    "uncertainty_and_contingency_preservation": "Uncertainty &\ncontingency",
    "conciseness_and_structure": "Conciseness &\nstructure",
}
CATEGORY_LABELS = {
    "diagnostic_consensus": "Diagnostic consensus",
    "treatment_or_procedure": "Treatment / procedure",
    "investigation_plan": "Investigation",
    "monitoring_and_surveillance": "Monitoring / surveillance",
    "follow_up": "Follow-up",
    "referral_and_coordination": "Referral / coordination",
    "supportive_care": "Supportive care",
    "uncertainty_and_contingency": "Uncertainty / contingency",
}
ERROR_SPECS = [  # (column keys merged, label, colour)
    (["critical_omission"], "Critical omission", "#174A75"),
    (["important_omission"], "Important omission", "#4C78A8"),
    (["minor_omission"], "Minor omission", "#BFD7EA"),
    (["unsupported_addition"], "Unsupported addition", "#E69F00"),
    (["contradiction"], "Contradiction", "#D55E00"),
    (["uncertainty_distortion"], "Uncertainty distortion", "#CC79A7"),
    (["unsafe_recommendation", "overgeneralisation"],
     "Unsafe / overgeneralised", "#009E73"),
]


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.labelweight": "bold",
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "mdtbench-r3rev",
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


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", format="svg", bbox_inches="tight",
                metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", format="png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / f'{name}.svg'}")


def load():
    ms = pd.read_csv(TABLES / "r3_model_summary.csv")
    order_df = pd.read_csv(TABLES / "model_order_used.csv").sort_values("plot_order")
    order = list(order_df["model"])
    names = dict(zip(order_df["model"], order_df["display_name"]))
    families = dict(zip(order_df["model"], order_df["model_family"]))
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


# -------------------------------------------------------------- panel a ----
def panel_a(ms, order, names, families):
    overall = metric(ms, "overall_rubric").reindex(order)
    dec = metric(ms, "decisions_rubric").reindex(order)
    fin = metric(ms, "final_rubric").reindex(order)
    diff = metric(ms, "section_difference").reindex(order)

    fig, ax = plt.subplots(figsize=(HALF_W, 3.30))
    y = np.arange(len(order))[::-1]

    for yi, m in zip(y, order):
        colour = FAMILY_COLORS.get(families[m], FAMILY_COLORS["Other"])
        xf, xd = fin.loc[m, "mean"], dec.loc[m, "mean"]
        ax.plot([xf, xd], [yi, yi], color=colour, linewidth=1.7,
                solid_capstyle="round", zorder=3)
        ax.scatter([xd], [yi], s=26, facecolor=colour, edgecolor="white",
                   linewidth=0.6, zorder=5)
        ax.scatter([xf], [yi], s=26, facecolor="white", edgecolor=colour,
                   linewidth=1.0, zorder=5)
        ov, lo, hi = overall.loc[m, ["mean", "ci_low", "ci_high"]]
        ax.errorbar([ov], [yi], xerr=[[ov - lo], [hi - ov]], fmt="none",
                    ecolor="#4D4D4D", elinewidth=0.8, capsize=1.6,
                    capthick=0.6, zorder=4)
        ax.scatter([ov], [yi], s=15, marker="D", facecolor="#303030",
                   edgecolor="white", linewidth=0.4, zorder=6)
        ax.text(0.845, yi, f"{diff.loc[m, 'mean']:+.2f}".replace("-", "\u2212"),
                ha="right", va="center", fontsize=6.2, color="#5A5A5A", zorder=4)

    ax.text(0.845, len(order) - 0.28, "\u0394 final",
            ha="right", va="bottom", fontsize=6.4, color=INK, fontweight="bold")
    ax.set_yticks(y, [names[m] for m in order])
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(0.04, 0.86)
    ax.set_ylim(-0.7, len(order) + 0.45)
    ax.set_xticks(np.arange(0.1, 0.81, 0.1))
    ax.set_xlabel("Criteria-only rubric score")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
               markerfacecolor="#6B6B6B", markeredgecolor="white",
               markeredgewidth=0.6, label="Decisions and plan"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
               markerfacecolor="white", markeredgecolor="#6B6B6B",
               markeredgewidth=1.0, label="Final conclusion"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=3.4,
               markerfacecolor="#303030", markeredgecolor="white",
               markeredgewidth=0.4, label="Overall (95% CI)"),
    ]
    fig.legend(handles=marker_handles, frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.54, 0.200),
               handletextpad=0.3, columnspacing=0.9, fontsize=6.1)
    fam_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=4.0,
               markerfacecolor=FAMILY_COLORS[f], markeredgecolor="none",
               label=f) for f in FAMILY_ORDER
    ]
    fig.legend(handles=fam_handles, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.54, 0.135), handletextpad=0.3,
               columnspacing=0.9, fontsize=6.1)
    fig.text(0.54, 0.028,
             "Final conclusion below decisions and plan for all 11 models "
             "(95% CIs exclude zero)",
             fontsize=5.9, color="#6B6B6B", ha="center", va="bottom")
    fig.subplots_adjust(bottom=0.275, top=0.985, left=0.255, right=0.985)
    save(fig, "fig3a_documentation_gap")


# ---------------------------------------------------- panel b+c combined ----
def panel_bc(order, names, sm_dims, cs):
    dim_means = sm_dims.groupby("model").mean()
    dims = list(dim_means.mean().sort_values(ascending=False).index)
    mat_b = dim_means.reindex(order)[dims].to_numpy()

    pooled = (cs.assign(w=cs.weighted_satisfaction * cs.positive_weight_total)
                .groupby("category")
                .apply(lambda d: d.w.sum() / d.positive_weight_total.sum(),
                       include_groups=False))
    cats = list(pooled.sort_values(ascending=False).index)
    piv_c = cs.pivot_table(index="model", columns="category",
                           values="weighted_satisfaction").reindex(order)[cats]
    mat_c = piv_c.to_numpy()
    low = cs.pivot_table(index="model", columns="category", values="low_support",
                         aggfunc="first").reindex(order)[cats].fillna(False).to_numpy()
    criteria = (cs.groupby("category")["applicable_criteria"].mean()
                  .round().astype(int).reindex(cats))

    fig = plt.figure(figsize=(FULL_W, 3.15))
    gs = fig.add_gridspec(
        2, 3, left=0.148, right=0.945, top=0.735, bottom=0.055,
        height_ratios=[0.34, 1.0], width_ratios=[5, 8, 0.20],
        hspace=0.10, wspace=0.21)
    ax_b = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    sub_c = gs[1, 2].subgridspec(2, 1, hspace=0.45)
    cax_top = fig.add_subplot(sub_c[0])
    cax_bot = fig.add_subplot(sub_c[1])

    def annotate(ax, matrix):
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    colour = "white" if matrix[i, j] >= 0.58 else "#303030"
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                            va="center", fontsize=6.0, color=colour)

    # left block: evaluator dimensions
    im_b = ax_b.imshow(mat_b, cmap=HEAT_CMAP, vmin=0, vmax=1, aspect="auto",
                       interpolation="nearest")
    annotate(ax_b, mat_b)
    ax_b.set_xticks(np.arange(len(dims)), [DIMENSION_LABELS[d] for d in dims])
    ax_b.xaxis.tick_top()
    plt.setp(ax_b.get_xticklabels(), rotation=38, ha="left",
             rotation_mode="anchor", fontsize=6.2, linespacing=0.95)
    ax_b.tick_params(axis="x", length=0, pad=1)
    ax_b.set_yticks(np.arange(len(order)), [names[m] for m in order])
    ax_b.tick_params(axis="y", length=0, pad=1.5, labelsize=6.8)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_xlabel("Documentation dimensions\n(direct LLM evaluation)",
                    labelpad=4)

    # right block: criteria bar on top, weighted-satisfaction heatmap below
    x = np.arange(len(cats))
    ax_bar.bar(x, criteria.to_numpy(), width=0.62, color="#9FB6C9",
               edgecolor="white", linewidth=0.4, zorder=3)
    for xi, n in zip(x, criteria.to_numpy()):
        ax_bar.text(xi, n + 90, f"{n:,}", ha="center", va="bottom",
                    fontsize=5.7, color="#5A5A5A")
    ax_bar.set_ylim(0, criteria.max() * 1.55)
    ax_bar.set_yticks([])
    ax_bar.text(0.012, 0.92, "Applicable criteria (n, model mean)",
                transform=ax_bar.transAxes, ha="left", va="top",
                fontsize=5.8, color="#8A8A8A")
    ax_bar.spines["left"].set_visible(False)
    ax_bar.set_xticks(x, [CATEGORY_LABELS[c] for c in cats])
    ax_bar.xaxis.tick_top()
    plt.setp(ax_bar.get_xticklabels(), rotation=38, ha="left",
             rotation_mode="anchor", fontsize=6.2)
    ax_bar.tick_params(axis="x", length=0, pad=1)
    ax_bar.set_xlim(-0.55, len(cats) - 0.45)
    clean(ax_bar)
    ax_bar.spines["bottom"].set_visible(False)

    im_c = ax_c.imshow(mat_c, cmap=HEAT_CMAP, vmin=0, vmax=1, aspect="auto",
                       interpolation="nearest")
    annotate(ax_c, mat_c)
    for i in range(low.shape[0]):          # low-support hatching (none fire
        for j in range(low.shape[1]):      # in the current data; rule kept)
            if low[i, j]:
                ax_c.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                               fill=False, edgecolor="#8A8A8A",
                               linewidth=0.4, hatch="///", zorder=2))
    ax_c.set_yticks(np.arange(len(order)))
    ax_c.tick_params(axis="y", length=0, labelleft=False)
    ax_c.tick_params(axis="x", length=0, labelbottom=False)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xlabel("Clinical content categories\n(weighted criterion satisfaction)",
                    labelpad=4)

    for cax, im, label in ((cax_top, im_b, "Mean dimension\nscore"),
                           (cax_bot, im_c, "Weighted\nsatisfaction")):
        bar = fig.colorbar(im, cax=cax)
        bar.set_label(label, fontsize=6.2, fontweight="bold", linespacing=1.1)
        bar.ax.tick_params(labelsize=5.9, length=1.6, width=0.5)
        bar.set_ticks([0, 0.5, 1.0])
        bar.outline.set_linewidth(0.5)

    fig.savefig(OUT / "fig3bc_dimensions_and_content.svg", format="svg",
                bbox_inches="tight", metadata={"Date": None})
    fig.savefig(OUT / "fig3bc_dimensions_and_content.png", format="png",
                dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'fig3bc_dimensions_and_content.svg'}")


# -------------------------------------------------------------- panel d ----
def panel_d(ms, order, names, er):
    burden = er.pivot_table(index="model", columns="error_type",
                            values="weighted_error_burden_per_100").reindex(order)
    share = metric(ms, "omission_share").reindex(order)["mean"]

    fig, ax = plt.subplots(figsize=(HALF_W, 3.30))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for cols, label, colour in ERROR_SPECS:
        vals = burden[cols].sum(axis=1).to_numpy()
        ax.barh(y, vals, left=left, height=0.66, color=colour,
                edgecolor="white", linewidth=0.35, label=label, zorder=3)
        left += vals
    for yi, total, s in zip(y, left, share.to_numpy()):
        ax.text(total + 1.6, yi, f"{s:.0%} omission", ha="left", va="center",
                fontsize=5.7, color="#6B6B6B", zorder=4)

    ax.set_yticks(y, [names[m] for m in order])
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("Weighted error burden\nper 100 positive-weight points")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.565, 0.905), handlelength=1.0,
               handleheight=0.85, columnspacing=0.9, handletextpad=0.4,
               fontsize=5.9)
    fig.subplots_adjust(bottom=0.135, top=0.90, left=0.255, right=0.975)
    save(fig, "fig3d_failure_profile")


def main() -> None:
    configure()
    ms, order, names, families, sm_dims, cs, er = load()
    panel_a(ms, order, names, families)
    panel_bc(order, names, sm_dims, cs)
    panel_d(ms, order, names, er)


if __name__ == "__main__":
    main()
