#!/usr/bin/env python3
"""Standalone Figure 2 from the frozen 702-case membership cohort.

Reference supports are derived from the released reference lists. All observed
team sizes are included; recall uses each model's available cases.
Outputs: publication/figures/main_fig2/fig2_assembled.{svg,pdf,png}.
"""

from __future__ import annotations

import json
from collections import Counter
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
TABLES = SCRIPT_DIR.parents[1] / "publication/data/r2"
OUT = SCRIPT_DIR.parents[1] / "publication/figures/main_fig2"
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = OUT / "source_data"
BINS = ["3", "4", "5", "6", "7", ">=8"]

# ------------------------------------------------------------ geometry ----
FIG_W = 6.69          # inches = 169.9 mm = A4 text width of the manuscript
FIG_H = 8.15          # unchanged from rev1

LETTERS = {"composition": "a", "pr": "b", "teamsize": "c", "heatmap": "d"}

# ---------------------------------------------------------------- type ----
# Manuscript body is 12 pt; these sit at ~0.65-0.9 of that so the figure
# reads at the same scale as the text when placed at 100 %.
FONT = {
    "base": 8.5,       # rc font.size
    "label": 9.0,      # axis titles (bold)
    "tick": 8.0,       # tick labels, model names
    "legend": 8.0,
    "letter": 11.0,    # panel letters (bold)
    "inline": 7.0,     # numbers printed on bars / cells, point labels
    "note": 7.0,       # grey explanatory notes
    "small": 6.5,      # iso-F1 labels, n= labels
    "strip": 8.0,      # boxed facet strips
    "cbar": 7.0,       # colourbar tick labels
}

# ------------------------------------------------------------- palette ----
# Keys are the model_family values stored in tables/*.csv (unchanged so the
# data files need no edit); FAMILY_LABEL carries the manuscript wording.
FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
    "Medical LLM": "#009E73",
    "Other": "#6B6B6B",
}
FAMILY_ORDER = ["Closed-source general", "Open-source general", "Medical LVLM"]
FAMILY_LABEL = {
    "Closed-source general": "Proprietary general-purpose",
    "Open-source general": "Open-weight general-purpose",
    "Medical LVLM": "Medically specialised",
}
GRID = "#E6E6E6"
INK = "#303030"

SHORT_NAMES = {
    "gpt-5.5": "GPT-5.5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "FreedomIntelligence/HuatuoGPT-Vision-34B": "HuatuoGPT-Vision-34B",
    "ZJU-AI4H/Hulu-Med-30A3": "Hulu-Med-30A3",
    "lingshu-medical-mllm/Lingshu-32B": "Lingshu-32B",
    "meta-llama/llama-4-maverick": "Llama 4 Maverick",
    "qwen/qwen3.7-plus": "Qwen3.7-Plus",
    "qwen/qwen3-vl-235b-a22b-instruct": "Qwen3-VL-235B",
    "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL-30B",
}
# canonical role -> manuscript spelling (data keys unchanged)
ROLE_LABEL = {"Pediatrics": "Paediatrics"}


def short_name(model: str) -> str:
    return SHORT_NAMES.get(model, model.split("/")[-1].replace("_", " "))


def role_label(role: str) -> str:
    return ROLE_LABEL.get(role, role)


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        # Liberation Sans is metric-compatible with Arial; listing it stops
        # the silent fallback to DejaVu Sans on machines without Arial.
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONT["base"],
        "axes.labelsize": FONT["label"],
        "axes.labelweight": "bold",       # bold x/y axis titles everywhere
        "axes.titlesize": FONT["strip"],
        "xtick.labelsize": FONT["tick"],
        "ytick.labelsize": FONT["tick"],
        "legend.fontsize": FONT["legend"],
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
    ax.set_title(text, fontsize=FONT["strip"], color=INK, pad=3.5, fontweight="normal",
                 bbox={"facecolor": "#F4F4F4", "edgecolor": "#BFBFBF",
                       "linewidth": 0.5, "boxstyle": "square,pad=0.32"})


# ----------------------------------------------------------------- data ----
def require(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    mm = pd.read_csv(TABLES / "model_metrics.csv")
    pc = pd.read_csv(TABLES / "per_case_metrics.csv")
    refs = pd.read_csv(TABLES / "reference_membership.csv")
    historical = pd.read_csv(TABLES / "role_level_metrics.csv")
    order = pd.read_csv(TABLES / "model_order_used.csv").sort_values("plot_order").model_name.tolist()
    require(len(refs) == refs.case_id.nunique() == 702, "Expected 702 unique reference cases")
    require(not pc.duplicated(["case_id", "model_name"]).any(), "Duplicate model-case scores")
    reference_sets = dict(zip(refs.case_id, refs.reference_roles_canonical.map(lambda x: set(json.loads(x)))))
    require(set(pc.case_id) == set(reference_sets), "Reference/evaluated cohort mismatch")
    for frame in (mm, pc):
        frame.loc[frame.model_name.eq("qwen/qwen3.7-plus"), "model_family"] = "Closed-source general"
    pred_sets = pc.predicted_roles_canonical.map(lambda x: set(json.loads(x)))
    ref_sets = pc.reference_roles_canonical.map(lambda x: set(json.loads(x)))
    require(all(r == reference_sets[c] for c, r in zip(pc.case_id, ref_sets)), "Reference content drift")
    for col, values in {
        "tp": [len(p & r) for p, r in zip(pred_sets, ref_sets)],
        "fp": [len(p - r) for p, r in zip(pred_sets, ref_sets)],
        "fn": [len(r - p) for p, r in zip(pred_sets, ref_sets)],
    }.items():
        require(np.array_equal(pc[col], values), f"Saved {col} inconsistent with role lists")
    counts = Counter(role for roles in reference_sets.values() for role in roles)
    roles = sorted(counts, key=lambda r: (-counts[r], r))[:12]
    require(set(roles) == set(historical.canonical_role), "Top-12 roles changed; review layout")
    support = pd.DataFrame({"canonical_role": roles, "support": [counts[r] for r in roles],
                            "reference_inventory_cases": 702})
    records = []
    for model in order:
        idx = pc.index[pc.model_name.eq(model)]
        for role in roles:
            ref = ref_sets.loc[idx].map(lambda x: role in x)
            pred = pred_sets.loc[idx].map(lambda x: role in x)
            n = int(ref.sum())
            tp = int((ref & pred).sum())
            records.append({"model_name": model, "canonical_role": role, "support": n,
                            "tp": tp, "fn": n - tp, "recall": tp / n if n else np.nan})
    recall = pd.DataFrame(records)
    comparison = recall.merge(historical, on=["model_name", "canonical_role"], suffixes=("_new", "_old"), validate="one_to_one")
    for col in ("support", "tp", "fn", "recall"):
        require(np.allclose(comparison[col + "_new"], comparison[col + "_old"], atol=1e-12), f"Unexpected historical recall discrepancy: {col}")
    SOURCE.mkdir(parents=True, exist_ok=True)
    support.to_csv(SOURCE / "specialty_support_702.csv", index=False)
    recall.to_csv(SOURCE / "role_recall_available_cases.csv", index=False)
    # Use the same reference denominator for the dashed team-size indicator.
    reference_mean = np.mean([len(v) for v in reference_sets.values()])
    mm["mean_reference_team_size"] = reference_mean
    audit = {"reference_cases": 702, "available_model_cases": len(pc),
             "model_case_counts": pc.groupby("model_name").size().to_dict(),
             "reference_mean_team_size": reference_mean,
             "recall_cells_reconciled_unchanged": len(recall),
             "model_f1_unchanged": True,
             "scope": "No changes to raw outputs, canonicalization, model F1 or recall. Reference support and team-size displays corrected."}
    (SOURCE / "QC.json").write_text(json.dumps(audit, indent=2) + "\n")
    return mm, pc, recall, support, order


def role_support(ri: pd.DataFrame) -> dict[str, int]:
    if "canonical_role" in ri:
        return dict(zip(ri["canonical_role"], ri["support"].astype(int)))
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
    x_f1 = 11.6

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
                fontsize=FONT["inline"], color="white", zorder=4)
        ax.text(tp + fn - 0.14, yi, f"{fn:.1f}", ha="right", va="center",
                fontsize=FONT["inline"], color=INK, zorder=4)
        ax.text(tp + fn + fp + 0.16, yi, f"+{fp:.1f}", ha="left", va="center",
                fontsize=FONT["inline"], color="#6B6B6B", zorder=4)
        ax.text(x_f1, yi, f"{meta.loc[model, 'sample_f1']:.3f}", ha="right",
                va="center", fontsize=FONT["inline"] + 0.5, color=INK, zorder=4)

    ax.axvline(ref_mean, color="#4D4D4D", linestyle=(0, (3, 2)), linewidth=0.7, zorder=5)
    ax.text(ref_mean - 0.12, len(order) - 0.25,
            f"Mean reference team size\n({ref_mean:.2f} specialties)",
            ha="right", va="bottom", fontsize=FONT["note"], color="#4D4D4D",
            linespacing=1.15)
    ax.text(x_f1, len(order) - 0.25, "Case-wise\nspecialist F1", ha="right",
            va="bottom", fontsize=FONT["note"] + 0.5, color=INK, fontweight="bold",
            linespacing=1.15)

    ax.set_yticks(y, [short_name(m) for m in order])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(0, x_f1 + 0.1)
    ax.set_ylim(-0.75, len(order) + 1.55)
    ax.set_xticks(np.arange(0, 9, 2))
    ax.set_xlabel("Specialties per case (mean)")
    clean(ax, xgrid=True)
    ax.spines["left"].set_visible(False)

    handles = [Patch(facecolor="#6B6B6B", label="Correctly predicted"),
               Patch(facecolor="#6B6B6B", alpha=0.26, label="Omitted"),
               Patch(facecolor="#BDBDBD", alpha=0.85, label="Additional")]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper left",
              bbox_to_anchor=(-0.015, -0.225), handlelength=1.0,
              handleheight=0.85, columnspacing=0.8, handletextpad=0.4, fontsize=6.2,
              borderaxespad=0, borderpad=0)
    ax.text(-0.015, -0.315,
            "Predicted and reference membership lists\nmatched exactly in 0.2–2.8% of cases\nacross models.",
            transform=ax.transAxes, ha="left", va="top", fontsize=FONT["note"],
            color="#6B6B6B", linespacing=1.2)


# -------------------------------------------------------------- panel b ----
def draw_pr(ax, mm, order):
    data = mm.set_index("model_name").reindex(order).reset_index()
    xlo, xhi = 0.555, 0.930
    ylo, yhi = 0.440, 0.815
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
        ax.text(p_lab, r_lab, f"F1 {f1:.2f}", color="#9A9A9A", fontsize=5.3,
                ha="center", va="center", rotation=np.degrees(np.arctan(slope)),
                rotation_mode="anchor",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35},
                zorder=2)

    diag = [max(xlo, ylo), min(xhi, yhi)]
    ax.plot(diag, diag, color="#B0B0B0", linestyle=(0, (4, 3)), linewidth=0.6, zorder=1)
    ax.text(0.618, 0.622, "precision = recall", color="#9A9A9A", fontsize=5.3,
            ha="center", va="center", rotation=45, rotation_mode="anchor",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35}, zorder=2)

    team = data["mean_predicted_team_size"].to_numpy(float)
    sizes = 16 + 64 * (team - team.min()) / np.ptp(team)
    colours = [FAMILY_COLORS.get(f, FAMILY_COLORS["Other"]) for f in data["model_family"]]
    ax.scatter(data["sample_precision"], data["sample_recall"], s=sizes,
               c=colours, edgecolors="white", linewidths=0.6, zorder=4)

    # label offsets in points (tuned for FONT["inline"] = 8 pt)
    offsets = {
        "Claude Sonnet 4.6": (-8, 0), "Claude Opus 4.8": (6, 7),
        "GPT-5.5": (8, 0), "Qwen3-VL-30B": (-7, 7),
        "Gemini 3.5 Flash": (0, 7), "Hulu-Med-30A3": (-8, 3),
        "Qwen3-VL-235B": (-8, 2), "Qwen3.7-Plus": (6, 0),
        "Lingshu-32B": (-6, 5), "Llama 4 Maverick": (0, -7),
        "HuatuoGPT-Vision-34B": (6, 0),
    }
    wrapped = {"Claude Sonnet 4.6": "Claude\nSonnet 4.6",
               "Claude Opus 4.8": "Claude\nOpus 4.8",
               "Gemini 3.5 Flash": "Gemini\n3.5 Flash"}
    for row in data.itertuples(index=False):
        label = short_name(row.model_name)
        dx, dy = offsets.get(label, (6, 6))
        ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
        va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
        ax.annotate(wrapped.get(label, label),
                    (row.sample_precision, row.sample_recall),
                    xytext=(dx, dy), textcoords="offset points", fontsize=5.7,
                    ha=ha, va=va, color=INK, zorder=5, linespacing=1.1,
                    arrowprops={"arrowstyle": "-", "color": "#ADADAD",
                                "linewidth": 0.4, "shrinkA": 0.5, "shrinkB": 2.5})

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ax.tick_params(axis="both", pad=1.6, labelsize=7.0)
    ax.set_xlabel("Mean case-wise precision", fontsize=8.0)
    ax.set_ylabel("Mean case-wise recall", fontsize=8.0)
    clean(ax)

    fam_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
               markerfacecolor=FAMILY_COLORS[f], markeredgecolor="white",
               markeredgewidth=0.5, label=FAMILY_LABEL.get(f, f))
        for f in FAMILY_ORDER if f in set(data["model_family"])
    ]
    fam = ax.legend(handles=fam_handles, frameon=False, loc="upper left",
                    bbox_to_anchor=(-0.40, -0.175), handletextpad=0.3,
                    labelspacing=0.3, fontsize=6.1, borderaxespad=0)
    ax.add_artist(fam)

    size_vals = np.array([team.min(), team.mean(), team.max()])
    size_markers = 16 + 64 * (size_vals - team.min()) / np.ptp(team)
    size_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=np.sqrt(s),
               markerfacecolor="#C4C4C4", markeredgecolor="white",
               markeredgewidth=0.5, label=f"{v:.1f}")
        for v, s in zip(size_vals, size_markers)
    ]
    ax.legend(handles=size_handles, title="Mean predicted\nteam size",
              frameon=False, loc="upper right", bbox_to_anchor=(1.07, -0.175),
              ncol=1, title_fontsize=6.1, fontsize=6.1,
              handletextpad=0.3, labelspacing=0.25, borderpad=0, borderaxespad=0,
              alignment="left")


# ----------------------------------------------- panel: team-size facets ----
def draw_teamsize(ax_l, ax_r, pc):
    data = pc.copy()
    data["bin"] = np.where(data.reference_team_size.ge(8), ">=8", data.reference_team_size.astype(int).astype(str))
    require(set(data.bin) <= set(BINS), "An observed team size is missing from the plot")
    unique = data[["case_id", "bin"]].drop_duplicates()
    require(len(unique) == 702, "Reference team size is not unique per case")
    supports = unique.groupby("bin").size().reindex(BINS)
    supports.rename("n_reference_cases").to_csv(SOURCE / "team_size_support_702.csv")
    x = np.arange(len(BINS))
    summaries = []
    for col, ylabel, ax, title in (
        ("f1", "Mean case-wise specialist F1", ax_l, "Specialist F1"),
        ("fn", "Mean omitted reference\nspecialties per case", ax_r, "Omissions"),
    ):
        for family in FAMILY_ORDER:
            means, lows, highs = [], [], []
            for b in BINS:
                cell = data[data.model_family.eq(family) & data.bin.eq(b)]
                require(len(cell) > 0, f"Empty family/team-size cell: {family}/{b}")
                lo, hi = cluster_bootstrap(cell, col)
                mean = cell[col].mean()
                means.append(mean); lows.append(lo); highs.append(hi)
                summaries.append({"model_family": family, "team_size": b, "metric": col,
                                  "mean": mean, "ci95_low": lo, "ci95_high": hi,
                                  "n_cases": cell.case_id.nunique(), "n_model_cases": len(cell)})
            color = FAMILY_COLORS[family]
            ax.fill_between(x, lows, highs, color=color, alpha=.16, linewidth=0)
            ax.plot(x, means, color=color, linewidth=1.15, marker="o", markersize=3.4,
                    markerfacecolor="white", markeredgewidth=.85)
        ax.set_xticks(x, ["3*", "4", "5", "6", "7", "≥8"])
        ax.set_xlim(-.22, len(BINS) - .78)
        ax.set_xlabel("Reference MDT team size")
        ax.set_ylabel(ylabel)
        clean(ax, ygrid=True)
        strip_title(ax, title)
    stats = pd.DataFrame(summaries)
    stats.to_csv(SOURCE / "family_team_size_means_ci.csv", index=False)
    ax_l.set_ylim(.50, .90)
    ax_l.set_yticks([.5, .6, .7, .8, .9])
    ax_r.set_ylim(0, 5)
    ax_r.set_yticks([0, 1, 2, 3, 4, 5])
    for i, b in enumerate(BINS):
        ax_l.text(i, .506, f"n={supports[b]}", ha="center", va="bottom", fontsize=6.3, color="#777777")
    spread = stats[stats.metric.eq("f1")].groupby("model_family")["mean"].agg(lambda s: s.max() - s.min()).max()
    ax_l.text(2.5, .887, f"Maximum within-family F1 range: {spread:.2f}",
              ha="center", va="top", fontsize=6.3, color="#777777")
    ax_r.text(2.5, 4.75, "*Three-member teams: only 2 cases", ha="center", va="top",
              fontsize=6.3, color="#777777")
    f1 = stats[stats.metric.eq("f1")].pivot(index="model_family", columns="team_size", values="mean")
    omissions = stats[stats.metric.eq("fn")].pivot(index="model_family", columns="team_size", values="mean")
    changes = pd.DataFrame({"f1_range_all_sizes": f1.max(axis=1) - f1.min(axis=1),
                            "f1_range_4plus": f1.drop(columns="3").max(axis=1) - f1.drop(columns="3").min(axis=1),
                            "omissions_8plus_over_4": omissions[">=8"] / omissions["4"]})
    changes.to_csv(SOURCE / "manuscript_family_statistics.csv")
    print("Reference cases by team size:", supports.to_dict())
    print(changes.to_string())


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
                    va="bottom", fontsize=FONT["small"], color="#5A5A5A")
    top = max(support[r] for r in roles)
    ax_bar.set_ylim(0, top * 3.0)
    ax_bar.axvline(9.5, color="#9A9A9A", linestyle=(0, (2.5, 1.8)), linewidth=0.6, zorder=2)
    ax_bar.text(10.5, top * 2.97, "Common in reference\nmembership lists,\nrarely predicted",
                ha="center", va="top", fontsize=6.0, color="#8A8A8A",
                linespacing=1.15)
    ax_bar.set_ylabel("Reference specialty\nfrequency (cases)", fontsize=6.5, linespacing=1.2,
                      fontweight="bold", rotation=0, ha="right", va="center")
    ax_bar.yaxis.set_label_coords(-0.075, 0.70)
    ax_bar.tick_params(axis="y", labelsize=FONT["cbar"])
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
                        fontsize=FONT["inline"], color=colour)
    ax.set_xticks(x, [role_label(r) for r in roles])
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right",
             rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=FONT["tick"], length=0, pad=1)
    ax.set_yticks(np.arange(len(order)), [short_name(m) for m in order])
    ax.tick_params(axis="y", labelsize=FONT["tick"], length=0, pad=2)
    ax.set_xlabel("Specialty (ordered by mean recall)", labelpad=4)
    ax.axvline(9.5, color="#FFFFFF", linewidth=1.6, zorder=4)
    ax.axvline(9.5, color="#9A9A9A", linestyle=(0, (2.5, 1.8)), linewidth=0.6, zorder=5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    image = ax.images[0]
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Specialty recall", fontsize=FONT["legend"], fontweight="bold")
    bar.ax.tick_params(labelsize=FONT["cbar"], length=1.6, width=0.5)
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
    fig.text(max(0.003, x0 - dx), y if y is not None else min(0.985, y1 + dy),
             letter, fontsize=FONT["letter"], fontweight="bold", ha="left", va="bottom")


# ----------------------------------------------------------------- main ----
def main() -> None:
    configure()
    mm, pc, rl, ri, order = load()

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # Row 1: composition | precision-recall
    gs1 = fig.add_gridspec(1, 2, left=0.205, right=0.975, top=0.964,
                           bottom=0.728, width_ratios=[1.22, 1.0], wspace=0.40)
    ax_a = fig.add_subplot(gs1[0, 0])
    ax_b = fig.add_subplot(gs1[0, 1])
    draw_composition(ax_a, mm, pc, order)
    draw_pr(ax_b, mm, order)

    # Row 2: team-size facets
    gs2 = fig.add_gridspec(1, 2, left=0.095, right=0.985, top=0.588,
                           bottom=0.452, wspace=0.30)
    ax_l = fig.add_subplot(gs2[0, 0])
    ax_r = fig.add_subplot(gs2[0, 1])
    draw_teamsize(ax_l, ax_r, pc)

    fam_handles = [Line2D([0], [0], color=FAMILY_COLORS[f], linewidth=1.15,
                          marker="o", markersize=3.4, markerfacecolor="white",
                          markeredgecolor=FAMILY_COLORS[f], markeredgewidth=0.85,
                          label=FAMILY_LABEL.get(f, f)) for f in FAMILY_ORDER]
    fig.legend(handles=fam_handles, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.54, 0.412), handlelength=1.6,
               columnspacing=1.4, handletextpad=0.5, fontsize=FONT["legend"])

    # Row 3: role-recall heatmap with support bar and colorbar
    gs3 = fig.add_gridspec(2, 2, left=0.205, right=0.935, top=0.362,
                           bottom=0.112, height_ratios=[0.30, 1.0],
                           width_ratios=[1.0, 0.018], hspace=0.06, wspace=0.02)
    ax_bar = fig.add_subplot(gs3[0, 0])
    ax_h = fig.add_subplot(gs3[1, 0], sharex=ax_bar)
    cax = fig.add_subplot(gs3[1, 1])
    draw_heatmap(fig, ax_bar, ax_h, cax, rl, ri, order)

    # Panel letters (reading order; edit LETTERS at the top to change)
    fig.canvas.draw()
    add_letter(fig, [ax_a], LETTERS["composition"], y=0.970)
    add_letter(fig, [ax_b], LETTERS["pr"], y=0.970)
    add_letter(fig, [ax_l], LETTERS["teamsize"], dy=0.016)
    add_letter(fig, [ax_bar, ax_h], LETTERS["heatmap"], y=0.372)

    for name, kwargs in (("fig2_assembled.svg", {"format": "svg"}),
                         ("fig2_assembled.pdf", {"format": "pdf"}),
                         ("fig2_assembled.png", {"format": "png", "dpi": 600})):
        fig.savefig(OUT / name, metadata={"Date": None} if name.endswith(("svg",)) else None,
                    **kwargs)
        print(f"wrote {OUT / name}")
    plt.close(fig)


if __name__ == "__main__":
    main()

