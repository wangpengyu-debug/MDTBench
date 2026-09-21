#!/usr/bin/env python3
"""Create Supplementary Fig. 1 for R3 metric concordance.

This script is analysis-only. It reads the final R3 case-model score table and
the saved final correlation table; it never calls a candidate model or an LLM
evaluator. Missing values are handled by pairwise complete observation without
imputation. New confidence intervals use a case-cluster percentile bootstrap.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata, spearmanr


PROJECT_ROOT = Path("/srv2/pwan0442/mdt-genai")
R3_TABLES = PROJECT_ROOT / "plot" / "R3" / "tables"
CASE_MODEL_PATH = R3_TABLES / "r3_case_model_scores.csv"
FINAL_CORRELATION_PATH = R3_TABLES / "r3_metric_correlations.csv"

SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SCRIPT_DIR / "figures"
SOURCE_DIR = SCRIPT_DIR / "source_data"
LOG_DIR = SCRIPT_DIR / "logs"

BOOTSTRAP_RESAMPLES = 1_000
RANDOM_SEED = 42
FINAL_R3_BOOTSTRAP_RESAMPLES = 10_000
FULL_WIDTH_IN = 6.69  # 169.9 mm, matching the final R3 figure code.

METRICS = [
    {
        "column": "overall_rubric",
        "label": "Primary documentation score",
        "short_label": "Primary documentation\nscore",
        "aggregation": "case-model; both sections pooled",
        "definition": (
            "Criteria-only score: pooled positive weight earned minus pooled "
            "negative penalty weight across decisions_and_plan and "
            "final_conclusion, divided by pooled positive weight and clipped "
            "to [0, 1]."
        ),
    },
    {
        "column": "decision_completeness",
        "label": "Decision completeness",
        "short_label": "Decision\ncompleteness",
        "aggregation": "case-model; mean across two sections",
        "definition": "Mean evaluator dimension score across available target sections.",
    },
    {
        "column": "source_fidelity",
        "label": "Source fidelity",
        "short_label": "Source\nfidelity",
        "aggregation": "case-model; mean across two sections",
        "definition": "Mean evaluator dimension score across available target sections.",
    },
    {
        "column": "overall_rouge1",
        "label": "ROUGE-1",
        "short_label": "ROUGE-1",
        "aggregation": "case-model; combined record",
        "definition": "ROUGE-1 F1 for the combined two-field candidate/reference record.",
    },
    {
        "column": "overall_bertscore",
        "label": "BERTScore",
        "short_label": "BERTScore",
        "aggregation": "case-model; combined record",
        "definition": "BERTScore F1 for the combined two-field candidate/reference record.",
    },
    {
        "column": "overall_unieval",
        "label": "UniEval",
        "short_label": "UniEval",
        "aggregation": "case-model; two-section mean",
        "definition": "Mean UniEval overall score; set missing unless both sections are available.",
    },
    {
        "column": "overall_concept_precision",
        "label": "Clinical entity precision",
        "short_label": "Clinical entity\nprecision",
        "aggregation": "case-model; both-section entity union",
        "definition": "Entity-surface precision after unioning extracted entities across both sections.",
    },
    {
        "column": "overall_concept_recall",
        "label": "Clinical entity recall",
        "short_label": "Clinical entity\nrecall",
        "aggregation": "case-model; both-section entity union",
        "definition": "Entity-surface recall after unioning extracted entities across both sections.",
    },
    {
        "column": "overall_concept_f1",
        "label": "Clinical entity F1",
        "short_label": "Clinical entity\nF1",
        "aggregation": "case-model; both-section entity union",
        "definition": "Entity-surface F1 after unioning extracted entities across both sections.",
    },
    {
        "column": "overall_factscore",
        "label": "Hierarchical FActScore",
        "short_label": "Hierarchical\nFActScore",
        "aggregation": "case-model; both sections pooled",
        "definition": (
            "Total supported atomic facts divided by total atomic facts across "
            "both sections; set missing unless both sections are available."
        ),
    },
]

METRIC_BY_COLUMN = {item["column"]: item for item in METRICS}
METRIC_COLUMNS = [item["column"] for item in METRICS]

INK = "#303030"
GREY = "#6B6B6B"
GRID = "#E6E6E6"
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "nature_correlation", ["#2166AC", "#F7F7F7", "#B35806"]
)
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "nature_density", ["#F4F7F8", "#BFD7EA", "#4C78A8", "#174A75"]
)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 7.4,
        "axes.labelweight": "normal",
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "svg.fonttype": "none",
        "svg.hashsalt": "mdtbench-suppfig1-r3-concordance",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def stable_seed(key: str) -> int:
    digest = hashlib.sha256(f"{RANDOM_SEED}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, path: Path, title: str) -> None:
    base = path.with_suffix("")
    svg_path = base.with_suffix(".svg")
    pdf_path = base.with_suffix(".pdf")
    png_path = base.with_suffix(".png")
    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        metadata={"Title": title, "Date": None},
    )
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        metadata={"Title": title, "Creator": "MDTBench R3 analysis"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=400,
        bbox_inches="tight",
        metadata={"Title": title},
    )
    plt.close(fig)
    for output_path in [svg_path, pdf_path, png_path]:
        print(f"Wrote {output_path}")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not CASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Final R3 case-model table not found: {CASE_MODEL_PATH}")
    if not FINAL_CORRELATION_PATH.exists():
        raise FileNotFoundError(
            f"Final R3 correlation table not found: {FINAL_CORRELATION_PATH}"
        )
    scores = pd.read_csv(CASE_MODEL_PATH)
    final_correlations = pd.read_csv(FINAL_CORRELATION_PATH)
    required = {"case_id", "model", *METRIC_COLUMNS}
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"Missing required columns in {CASE_MODEL_PATH}: {missing}")
    duplicate_count = int(scores.duplicated(["case_id", "model"]).sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate case_id-model rows")
    for column in METRIC_COLUMNS:
        scores[column] = pd.to_numeric(scores[column], errors="coerce")
    return scores, final_correlations


def build_metric_audit(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in METRICS:
        column = item["column"]
        valid = scores[column].notna()
        rows.append({
            "variable": item["label"],
            "column": column,
            "join_keys": "case_id + model",
            "analysis_unit": "pooled model-case observation",
            "aggregation": item["aggregation"],
            "definition": item["definition"],
            "total_model_case_rows": int(len(scores)),
            "available_observations": int(valid.sum()),
            "missing_observations": int((~valid).sum()),
            "available_cases": int(scores.loc[valid, "case_id"].nunique()),
            "available_models": int(scores.loc[valid, "model"].nunique()),
            "missing_value_handling": "pairwise complete observations; no imputation",
        })
    return pd.DataFrame(rows)


def direct_spearman(data: pd.DataFrame, x: str, y: str) -> tuple[float, int, int]:
    sub = data[["case_id", x, y]].dropna()
    if len(sub) < 3:
        return math.nan, int(len(sub)), int(sub["case_id"].nunique())
    rho = float(spearmanr(sub[x], sub[y]).statistic)
    return rho, int(len(sub)), int(sub["case_id"].nunique())


def cluster_bootstrap_spearman(
    data: pd.DataFrame,
    x: str,
    y: str,
    repetitions: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """Match the final R3 case-cluster bootstrap on full-sample ranks."""
    sub = data[["case_id", x, y]].dropna().copy()
    if len(sub) < 3 or sub["case_id"].nunique() < 2:
        return math.nan, math.nan

    sub["rank_x"] = rankdata(sub[x].to_numpy(float), method="average")
    sub["rank_y"] = rankdata(sub[y].to_numpy(float), method="average")
    sub["rank_x2"] = sub["rank_x"] ** 2
    sub["rank_y2"] = sub["rank_y"] ** 2
    sub["rank_xy"] = sub["rank_x"] * sub["rank_y"]
    case_stats = sub.groupby("case_id", as_index=False).agg(
        n=("rank_x", "size"),
        sx=("rank_x", "sum"),
        sy=("rank_y", "sum"),
        sxx=("rank_x2", "sum"),
        syy=("rank_y2", "sum"),
        sxy=("rank_xy", "sum"),
    )
    n_cases = len(case_stats)
    rng = np.random.default_rng(stable_seed(f"correlation:{x}:{y}"))
    counts = rng.multinomial(
        n_cases,
        np.full(n_cases, 1.0 / n_cases),
        size=repetitions,
    ).astype(np.float32)
    n = counts @ case_stats["n"].to_numpy(float)
    sx = counts @ case_stats["sx"].to_numpy(float)
    sy = counts @ case_stats["sy"].to_numpy(float)
    sxx = counts @ case_stats["sxx"].to_numpy(float)
    syy = counts @ case_stats["syy"].to_numpy(float)
    sxy = counts @ case_stats["sxy"].to_numpy(float)
    covariance = sxy - sx * sy / n
    variance_x = sxx - sx * sx / n
    variance_y = syy - sy * sy / n
    boot = np.divide(
        covariance,
        np.sqrt(variance_x * variance_y),
        out=np.full_like(covariance, np.nan),
        where=(variance_x > 0) & (variance_y > 0),
    )
    ci_low, ci_high = np.nanpercentile(boot, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def find_saved_correlation(
    final_correlations: pd.DataFrame,
    x: str,
    y: str,
) -> pd.Series | None:
    match = final_correlations[
        ((final_correlations["metric_x"] == x) & (final_correlations["metric_y"] == y))
        | ((final_correlations["metric_x"] == y) & (final_correlations["metric_y"] == x))
    ]
    if match.empty:
        return None
    if len(match) > 1:
        raise ValueError(f"Duplicate final correlations for {x} and {y}")
    return match.iloc[0]


def build_correlation_table(
    scores: pd.DataFrame,
    final_correlations: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []
    for row_index in range(1, len(METRICS)):
        y = METRICS[row_index]["column"]
        for column_index in range(row_index):
            x = METRICS[column_index]["column"]
            rho, n, n_cases = direct_spearman(scores, x, y)
            saved = find_saved_correlation(final_correlations, x, y)
            if saved is not None:
                saved_rho = float(saved["spearman_rho"])
                difference = abs(rho - saved_rho)
                if difference > 1e-12:
                    discrepancies.append({
                        "metric_x": x,
                        "metric_y": y,
                        "recomputed_rho": rho,
                        "saved_rho": saved_rho,
                        "absolute_difference": difference,
                    })
                rho = saved_rho
                ci_low = float(saved["ci_low"])
                ci_high = float(saved["ci_high"])
                ci_source = "final_r3_correlation_table"
                bootstrap_repetitions = FINAL_R3_BOOTSTRAP_RESAMPLES
                bootstrap_method = str(saved.get("bootstrap_method", ""))
            else:
                ci_low, ci_high = cluster_bootstrap_spearman(scores, x, y)
                ci_source = "supplementary_figure_recalculation"
                bootstrap_repetitions = BOOTSTRAP_RESAMPLES
                bootstrap_method = "case-cluster percentile bootstrap on full-sample rank transforms"
            rows.append({
                "variable_x": METRIC_BY_COLUMN[x]["label"],
                "variable_y": METRIC_BY_COLUMN[y]["label"],
                "metric_x": x,
                "metric_y": y,
                "spearman_rho": rho,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "confidence_level": 0.95,
                "n_observations": n,
                "n_cases": n_cases,
                "analysis_unit": "pooled model-case observation",
                "missing_value_handling": "pairwise complete; no imputation",
                "bootstrap_cluster": "case_id",
                "bootstrap_repetitions": bootstrap_repetitions,
                "bootstrap_method": bootstrap_method,
                "ci_source": ci_source,
            })
    return pd.DataFrame(rows), discrepancies


def correlation_row(correlations: pd.DataFrame, x: str, y: str) -> pd.Series:
    match = correlations[
        ((correlations["metric_x"] == x) & (correlations["metric_y"] == y))
        | ((correlations["metric_x"] == y) & (correlations["metric_y"] == x))
    ]
    if len(match) != 1:
        raise ValueError(f"Expected exactly one correlation for {x} and {y}")
    return match.iloc[0]


def correlation_matrix(correlations: pd.DataFrame) -> np.ndarray:
    matrix = np.full((len(METRICS), len(METRICS)), np.nan)
    np.fill_diagonal(matrix, 1.0)
    for row in correlations.itertuples(index=False):
        i = METRIC_COLUMNS.index(row.metric_y)
        j = METRIC_COLUMNS.index(row.metric_x)
        matrix[i, j] = row.spearman_rho
        matrix[j, i] = row.spearman_rho
    return matrix


def draw_correlation_matrix(
    ax: plt.Axes,
    fig: plt.Figure,
    correlations: pd.DataFrame,
    panel_label: str | None,
) -> None:
    matrix = correlation_matrix(correlations)
    lower = np.ma.masked_where(np.triu(np.ones_like(matrix, dtype=bool), 1), matrix)
    cmap = CORRELATION_CMAP.copy()
    cmap.set_bad("white")
    image = ax.imshow(lower, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    labels = [item["short_label"] for item in METRICS]
    positions = np.arange(len(labels))
    ax.set_xticks(positions, labels, rotation=45, ha="left", rotation_mode="anchor")
    ax.set_yticks(positions, labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(len(labels)):
        for j in range(i + 1):
            value = matrix[i, j]
            text = "NA" if not np.isfinite(value) else f"{value:.2f}"
            color = "white" if np.isfinite(value) and abs(value) >= 0.58 else INK
            ax.text(j, i, text, ha="center", va="center", fontsize=6.2, color=color)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.032, pad=0.035, shrink=0.80)
    colorbar.set_label("Spearman ρ", fontsize=7)
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    colorbar.ax.tick_params(labelsize=6.2, width=0.5, length=2)
    colorbar.outline.set_linewidth(0.5)
    if panel_label:
        ax.text(
            -0.23, 1.20, panel_label, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left",
        )


def select_panel_b_relationships(correlations: pd.DataFrame) -> list[dict[str, str]]:
    relationships = [
        {
            "id": "factscore_vs_completeness",
            "x": "overall_factscore",
            "y": "decision_completeness",
            "x_label": "Hierarchical FActScore",
            "y_label": "Decision completeness",
        },
        {
            "id": "entity_recall_vs_completeness",
            "x": "overall_concept_recall",
            "y": "decision_completeness",
            "x_label": "Clinical entity recall",
            "y_label": "Decision completeness",
        },
    ]
    generic_candidates = [
        ("overall_bertscore", "BERTScore"),
        ("overall_unieval", "UniEval"),
    ]
    scored = []
    for metric, label in generic_candidates:
        row = correlation_row(correlations, metric, "overall_rubric")
        scored.append((abs(float(row["spearman_rho"])), metric, label))
    _, metric, label = min(scored, key=lambda item: (item[0], item[1]))
    relationships.append({
        "id": f"{metric}_vs_primary",
        "x": metric,
        "y": "overall_rubric",
        "x_label": label,
        "y_label": "Primary documentation score",
    })
    return relationships


def panel_b_source_data(
    scores: pd.DataFrame,
    relationships: list[dict[str, str]],
) -> pd.DataFrame:
    rows = []
    for relationship in relationships:
        x = relationship["x"]
        y = relationship["y"]
        sub = scores[["case_id", "model", x, y]].dropna().copy()
        sub = sub.rename(columns={x: "x", y: "y"})
        sub.insert(0, "relationship_id", relationship["id"])
        sub.insert(1, "x_variable", METRIC_BY_COLUMN[x]["label"])
        sub.insert(2, "y_variable", METRIC_BY_COLUMN[y]["label"])
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def axis_limits(values: pd.Series) -> tuple[float, float]:
    low = float(values.min())
    high = float(values.max())
    span = high - low
    padding = max(span * 0.045, 0.01)
    return max(0.0, low - padding), min(1.0, high + padding)


def draw_relationship(
    ax: plt.Axes,
    scores: pd.DataFrame,
    correlations: pd.DataFrame,
    relationship: dict[str, str],
) -> None:
    x = relationship["x"]
    y = relationship["y"]
    data = scores[["case_id", "model", x, y]].dropna().copy()
    ax.hexbin(
        data[x], data[y], gridsize=31, mincnt=1, bins="log",
        cmap=DENSITY_CMAP, linewidths=0, alpha=0.92, zorder=1,
    )
    sample_n = min(650, len(data))
    sampled = data.sample(sample_n, random_state=stable_seed(relationship["id"]))
    ax.scatter(
        sampled[x], sampled[y], s=3.2, color="#174A75", alpha=0.14,
        edgecolors="none", zorder=2,
    )

    row = correlation_row(correlations, x, y)
    annotation = (
        f"Spearman ρ = {row['spearman_rho']:.2f} "
        f"(95% CI, {row['ci_low']:.2f} to {row['ci_high']:.2f})\n"
        f"n = {int(row['n_observations']):,} model-case observations"
    )
    ax.text(
        0.0, 1.035, annotation, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=5.8, color=INK, clip_on=False,
    )
    ax.set_xlabel(relationship["x_label"])
    ax.set_ylabel(relationship["y_label"])
    ax.set_xlim(*axis_limits(data[x]))
    ax.set_ylim(*axis_limits(data[y]))
    clean_axes(ax)


def make_panel_a(correlations: pd.DataFrame) -> Path:
    path = FIGURE_DIR / "SuppFig1a_metric_correlation_matrix.svg"
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 5.35))
    draw_correlation_matrix(ax, fig, correlations, None)
    fig.text(
        0.51, 0.018,
        "Pooled model-case observations; pairwise complete data; no imputation",
        ha="center", va="bottom", fontsize=6.2, color=GREY,
    )
    fig.subplots_adjust(left=0.285, right=0.91, top=0.72, bottom=0.08)
    save_figure(fig, path, "Panel a: R3 metric concordance matrix")
    return path


def make_panel_b(
    scores: pd.DataFrame,
    correlations: pd.DataFrame,
    relationships: list[dict[str, str]],
) -> Path:
    path = FIGURE_DIR / "SuppFig1b_selected_relationships.svg"
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN, 2.25))
    for ax, relationship in zip(axes, relationships):
        draw_relationship(ax, scores, correlations, relationship)
    fig.text(
        0.50, 0.012,
        "Hexagon shading indicates local observation density; points show a deterministic sample.",
        ha="center", va="bottom", fontsize=5.9, color=GREY,
    )
    fig.subplots_adjust(left=0.095, right=0.99, top=0.80, bottom=0.27, wspace=0.48)
    save_figure(fig, path, "Panel b: Selected R3 metric relationships")
    return path


def make_assembled_figure(
    scores: pd.DataFrame,
    correlations: pd.DataFrame,
    relationships: list[dict[str, str]],
) -> Path:
    path = FIGURE_DIR / "Supplementary_Fig1_R3_metric_concordance.svg"
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 7.55))
    grid = fig.add_gridspec(
        2, 3,
        left=0.10, right=0.985, top=0.91, bottom=0.07,
        height_ratios=[2.15, 1.0], hspace=0.55, wspace=0.48,
    )
    matrix_ax = fig.add_subplot(grid[0, :])
    draw_correlation_matrix(matrix_ax, fig, correlations, None)
    matrix_ax.text(
        0.50, -0.14,
        "Pooled model-case observations; pairwise complete data; no imputation",
        transform=matrix_ax.transAxes, ha="center", va="top",
        fontsize=6.1, color=GREY,
    )
    relationship_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for ax, relationship in zip(relationship_axes, relationships):
        draw_relationship(ax, scores, correlations, relationship)
    fig.text(
        0.54, 0.018,
        "Hexagon shading indicates local observation density; points show a deterministic sample.",
        ha="center", va="bottom", fontsize=5.9, color=GREY,
    )
    save_figure(
        fig,
        path,
        "Supplementary Fig. 1 | Concordance between MDT Documentation evaluation metrics",
    )
    return path


def write_qc(
    scores: pd.DataFrame,
    metric_audit: pd.DataFrame,
    correlations: pd.DataFrame,
    relationships: list[dict[str, str]],
    discrepancies: list[dict[str, Any]],
) -> tuple[Path, Path]:
    panel_b = []
    for relationship in relationships:
        row = correlation_row(correlations, relationship["x"], relationship["y"])
        panel_b.append({
            **relationship,
            "spearman_rho": float(row["spearman_rho"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "n_observations": int(row["n_observations"]),
            "n_cases": int(row["n_cases"]),
            "ci_source": row["ci_source"],
        })

    qc = {
        "input_table": str(CASE_MODEL_PATH),
        "final_correlation_table": str(FINAL_CORRELATION_PATH),
        "join_keys": ["case_id", "model"],
        "analysis_unit": "pooled model-case observation",
        "total_model_case_rows": int(len(scores)),
        "cases": int(scores["case_id"].nunique()),
        "models": int(scores["model"].nunique()),
        "duplicate_case_model_keys": int(scores.duplicated(["case_id", "model"]).sum()),
        "missing_value_handling": "pairwise complete observations; no imputation",
        "correlation_definition": "Spearman rank correlation",
        "new_ci_bootstrap": {
            "repetitions": BOOTSTRAP_RESAMPLES,
            "confidence_level": 0.95,
            "cluster": "case_id",
            "method": "non-parametric percentile bootstrap on full-sample rank transforms",
            "preserves_all_model_rows_within_resampled_case": True,
        },
        "saved_final_ci_policy": (
            "Use saved final R3 case-cluster CIs when the pair already exists; "
            "calculate 1,000-resample CIs only for new pairs."
        ),
        "metric_coverage": metric_audit.to_dict(orient="records"),
        "correlation_pairs": int(len(correlations)),
        "panel_b_relationships": panel_b,
        "third_relationship_selection_rule": (
            "Among BERTScore and UniEval versus primary documentation score, "
            "select the metric with the smaller absolute final Spearman correlation."
        ),
        "displayed_saved_pairs_match_final_r3_correlation_table": True,
        "recomputed_from_export_discrepancies": discrepancies,
        "recomputed_from_export_exactly_matches_final_table": not discrepancies,
        "maximum_recomputed_absolute_difference": (
            max(item["absolute_difference"] for item in discrepancies)
            if discrepancies else 0.0
        ),
    }
    json_path = LOG_DIR / "SuppFig1_QC.json"
    md_path = LOG_DIR / "SuppFig1_QC.md"
    json_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Supplementary Fig. 1 QC summary",
        "",
        f"- Input: `{CASE_MODEL_PATH}`",
        "- Join key: `case_id + model` (one row per pooled model-case observation).",
        f"- Rows: {len(scores):,}; cases: {scores['case_id'].nunique():,}; models: {scores['model'].nunique():,}.",
        "- Correlations: pooled Spearman correlations with pairwise complete observations; no imputation.",
        f"- New CIs: {BOOTSTRAP_RESAMPLES:,}-resample case-cluster percentile bootstrap.",
        "- Existing final R3 CIs were reused where available.",
        "- Displayed values for saved pairs versus final R3 correlation table: PASS.",
        (
            "- Recalculation from the exported case-model CSV versus the saved final table: "
            + (
                "minor numerical differences detected and reported below."
                if discrepancies else "exact match."
            )
        ),
        "",
        "## Metric coverage",
        "",
        "| Metric | Column | Available | Missing | Cases | Aggregation |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in metric_audit.itertuples(index=False):
        lines.append(
            f"| {row.variable} | `{row.column}` | {row.available_observations:,} | "
            f"{row.missing_observations:,} | {row.available_cases:,} | {row.aggregation} |"
        )
    lines.extend(["", "## Panel b", ""])
    for item in panel_b:
        lines.append(
            f"- {METRIC_BY_COLUMN[item['x']]['label']} versus "
            f"{METRIC_BY_COLUMN[item['y']]['label']}: rho={item['spearman_rho']:.6f}, "
            f"95% CI {item['ci_low']:.6f} to {item['ci_high']:.6f}, "
            f"n={item['n_observations']:,}, cases={item['n_cases']:,}."
        )
    if discrepancies:
        lines.extend(["", "## Recalculation differences", ""])
        for item in discrepancies:
            lines.append(f"- `{item['metric_x']}` vs `{item['metric_y']}`: {item}")
    else:
        lines.extend([
            "",
            "No discrepancy was found between recomputed pooled Spearman point estimates "
            "and the corresponding saved final R3 Results entries.",
        ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return json_path, md_path


def main() -> None:
    configure_style()
    for directory in [FIGURE_DIR, SOURCE_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    scores, final_correlations = load_inputs()
    metric_audit = build_metric_audit(scores)
    correlations, discrepancies = build_correlation_table(scores, final_correlations)
    relationships = select_panel_b_relationships(correlations)
    points = panel_b_source_data(scores, relationships)

    metric_audit_path = SOURCE_DIR / "SuppFig1_metric_audit.csv"
    correlation_path = SOURCE_DIR / "SuppFig1_correlation_pairs.csv"
    points_path = SOURCE_DIR / "SuppFig1_panel_b_model_case_data.csv"
    metric_audit.to_csv(metric_audit_path, index=False)
    correlations.to_csv(correlation_path, index=False)
    points.to_csv(points_path, index=False)
    print(f"Wrote {metric_audit_path}")
    print(f"Wrote {correlation_path}")
    print(f"Wrote {points_path}")

    make_panel_a(correlations)
    make_panel_b(scores, correlations, relationships)
    make_assembled_figure(scores, correlations, relationships)
    write_qc(scores, metric_audit, correlations, relationships, discrepancies)

    print("\nQC SUMMARY")
    print(
        f"Rows={len(scores):,}; cases={scores['case_id'].nunique():,}; "
        f"models={scores['model'].nunique():,}; correlation pairs={len(correlations)}"
    )
    for item in relationships:
        row = correlation_row(correlations, item["x"], item["y"])
        print(
            f"{item['id']}: rho={row['spearman_rho']:.6f}, "
            f"95% CI [{row['ci_low']:.6f}, {row['ci_high']:.6f}], "
            f"n={int(row['n_observations']):,}, cases={int(row['n_cases']):,}"
        )
    if discrepancies:
        print(
            "NOTICE: recomputation from the exported case-model CSV differs "
            "slightly from the saved final R3 table; displayed saved pairs use "
            "the final table values:"
        )
        print(json.dumps(discrepancies, ensure_ascii=False, indent=2))
    else:
        print("PASS: displayed saved correlations agree with final R3 Results values.")


if __name__ == "__main__":
    main()
