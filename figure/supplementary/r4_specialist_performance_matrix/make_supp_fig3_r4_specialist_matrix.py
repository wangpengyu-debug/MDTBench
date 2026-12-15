#!/usr/bin/env python3
"""Build Supplementary Fig. 3 from the frozen R4 common-turn cohort.

The figure complements the Main Fig. 4 specialist-range panel by showing
the absolute model-by-specialist means that underlie those ranges. It uses
the evaluator's R4 target_specialist field without applying any R2 role
normalization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
R4_RESULTS = PROJECT_ROOT / "publication/data/r4"
TURN_SCORES = R4_RESULTS / "turn_level_scores.csv"
MODEL_SUMMARY = R4_RESULTS / "R4_model_primary_summary.csv"
SPECIALIST_SUMMARY = R4_RESULTS / "R4_specialty_summary.csv"
R4_INPUT_AUDIT = R4_RESULTS / "R4_input_audit.json"
STALE_HEATMAP_CONFIG = R4_RESULTS / "specialist_heatmap_configuration.json"

FIGURE_DIR = PROJECT_ROOT / "publication/figures/supp_fig4"
SOURCE_DIR = PROJECT_ROOT / "publication/derived/supp_fig4"
LOG_DIR = SOURCE_DIR

FINAL_MODEL_COUNT = 11
FINAL_COMMON_TURNS = 1_722
FINAL_COMMON_CASES = 214
FINAL_PLUS_MODEL = "qwen/qwen3.7-plus"
HISTORICAL_FLASH_MODEL = "qwen/qwen3.7-flash"

INK = "#262626"
GREY = "#6F6F6F"
GRID = "#D8D8D8"
FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
}
FAMILY_LABELS = {
    "Closed-source general": "Proprietary general-purpose",
    "Open-source general": "Open-weight general-purpose",
    "Medical LVLM": "Medically specialised",
}
DISPLAY_NAME_FIX = {
    "Qwen 3.7 Plus": "Qwen3.7-Plus",
    "HuatuoGPT-34B": "HuatuoGPT-Vision-34B",
}
CMAP_NAME = "YlGnBu"
VMIN = 0.0
VMAX = 1.0

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def ensure_directories() -> None:
    for path in (FIGURE_DIR, SOURCE_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def make_turn_key(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        list(
            zip(
                frame["case_id"].astype(str),
                frame["conversation_id"].astype(str),
                frame["target_turn_id"].astype(str),
            )
        ),
        index=frame.index,
        dtype="object",
    )


def common_turn_rows(turns: pd.DataFrame) -> tuple[pd.DataFrame, set[tuple[str, str, str]]]:
    turns = turns.copy()
    turns["turn_key"] = make_turn_key(turns)
    duplicate_count = int(
        turns.duplicated(["candidate_model", "turn_key"], keep=False).sum()
    )
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count:,} duplicate model-turn rows")

    model_sets = [set(group["turn_key"]) for _, group in turns.groupby("candidate_model")]
    if not model_sets:
        raise ValueError("No candidate-model rows found")
    common_keys = set.intersection(*model_sets)
    common = turns[turns["turn_key"].isin(common_keys)].copy()
    return common, common_keys


def text_color(value: float, cmap: Any, norm: Normalize) -> str:
    r, g, b, _ = cmap(norm(value))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.48 else INK


def audit_and_prepare() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    required = [TURN_SCORES, MODEL_SUMMARY, SPECIALIST_SUMMARY, R4_INPUT_AUDIT]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required final R4 artifacts:\n" + "\n".join(missing))

    turns = pd.read_csv(TURN_SCORES)
    needed_columns = {
        "candidate_model",
        "case_id",
        "conversation_id",
        "target_turn_id",
        "target_specialist",
        "turn_role_conditioned_score",
    }
    absent = sorted(needed_columns - set(turns.columns))
    if absent:
        raise ValueError(f"Missing turn-score columns: {absent}")

    turns["target_specialist"] = turns["target_specialist"].astype(str).str.strip()
    models = set(turns["candidate_model"].dropna().astype(str))
    if len(models) != FINAL_MODEL_COUNT:
        raise ValueError(f"Expected {FINAL_MODEL_COUNT} final models; found {len(models)}")
    if HISTORICAL_FLASH_MODEL in models:
        raise ValueError("Historical Qwen3.7-Flash rows remain in the final merged dataset")
    if FINAL_PLUS_MODEL not in models:
        raise ValueError("Final Qwen3.7-Plus rows are missing")

    common, common_keys = common_turn_rows(turns)
    common_case_count = int(common["case_id"].nunique())
    if len(common_keys) != FINAL_COMMON_TURNS or common_case_count != FINAL_COMMON_CASES:
        raise ValueError(
            "Frozen common-turn cohort mismatch: "
            f"found {len(common_keys):,} turns/{common_case_count:,} cases; "
            f"expected {FINAL_COMMON_TURNS:,}/{FINAL_COMMON_CASES:,}"
        )

    model_turn_counts = common.groupby("candidate_model")["turn_key"].nunique()
    if not model_turn_counts.eq(FINAL_COMMON_TURNS).all():
        raise ValueError(f"Models do not share an identical common-turn cohort:\n{model_turn_counts}")

    primary = pd.read_csv(MODEL_SUMMARY).query("analysis_set == 'common_turn'").copy()
    if len(primary) != FINAL_MODEL_COUNT or set(primary["model"]) != models:
        raise ValueError("Final model summary roster does not match merged turn scores")
    primary = primary.sort_values("mean_role_score", ascending=False).reset_index(drop=True)
    model_order = primary["model"].tolist()
    display_name = dict(zip(primary["model"], primary["display_name"]))
    display_name = {model: DISPLAY_NAME_FIX.get(name, name) for model, name in display_name.items()}
    model_family = dict(zip(primary["model"], primary["model_family"]))
    model_family[FINAL_PLUS_MODEL] = "Closed-source general"

    input_audit = read_json(R4_INPUT_AUDIT)
    specialist_order = [str(x) for x in input_audit.get("included_specialists", [])]
    if len(specialist_order) != 10 or len(set(specialist_order)) != 10:
        raise ValueError("R4 input audit does not contain a unique top-10 specialist order")

    saved_specialist = pd.read_csv(SPECIALIST_SUMMARY).query(
        "analysis_set == 'common_turn'"
    ).copy()
    observed_specialists = set(common["target_specialist"])
    saved_specialists = set(saved_specialist["specialist"])
    if set(specialist_order) != observed_specialists or set(specialist_order) != saved_specialists:
        raise ValueError(
            "Top-10 specialist set differs across R4 input audit, merged turns, "
            "and final specialist summary"
        )

    # target_specialist is already normalized by the R4 evaluator. Do not map again.
    cells = (
        common.groupby(["candidate_model", "target_specialist"], as_index=False)
        .agg(
            mean_score=("turn_role_conditioned_score", "mean"),
            n_turns=("turn_key", "nunique"),
            n_cases=("case_id", "nunique"),
        )
        .rename(columns={"candidate_model": "model", "target_specialist": "specialist"})
    )
    if len(cells) != FINAL_MODEL_COUNT * len(specialist_order):
        raise ValueError(f"Expected 110 model-specialist cells; found {len(cells)}")

    overall = (
        common.groupby("candidate_model", as_index=False)
        .agg(
            overall_model_mean=("turn_role_conditioned_score", "mean"),
            overall_n_turns=("turn_key", "nunique"),
            overall_n_cases=("case_id", "nunique"),
        )
        .rename(columns={"candidate_model": "model"})
    )
    cells = cells.merge(overall, on="model", how="left", validate="many_to_one")
    cells["display_name"] = cells["model"].map(display_name)
    cells["model_family"] = cells["model"].map(model_family)
    cells["model_order"] = cells["model"].map({m: i + 1 for i, m in enumerate(model_order)})
    cells["specialist_order"] = cells["specialist"].map(
        {s: i + 1 for i, s in enumerate(specialist_order)}
    )
    specialist_means = cells.groupby("specialist")["mean_score"].mean()
    cells["specialist_mean_across_models"] = cells["specialist"].map(specialist_means)
    cells["analysis_set"] = "common_turn"
    cells["score_definition"] = "turn_role_conditioned_score"
    cells["support_unit"] = "eligible target turns"

    # Reconcile all 110 cells against the final Main Fig. 4 specialist summary.
    saved = saved_specialist.rename(
        columns={
            "model": "model",
            "specialist": "specialist",
            "mean_role_score": "saved_mean_score",
            "n_turns": "saved_n_turns",
            "n_cases": "saved_n_cases",
        }
    )
    reconciliation = cells.merge(
        saved[["model", "specialist", "saved_mean_score", "saved_n_turns", "saved_n_cases"]],
        on=["model", "specialist"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not reconciliation["_merge"].eq("both").all():
        raise ValueError("Final specialist summary and reconstructed cells do not align")
    specialist_max_abs_difference = float(
        (reconciliation["mean_score"] - reconciliation["saved_mean_score"]).abs().max()
    )
    specialist_support_mismatches = int(
        (
            reconciliation["n_turns"].ne(reconciliation["saved_n_turns"])
            | reconciliation["n_cases"].ne(reconciliation["saved_n_cases"])
        ).sum()
    )
    if specialist_max_abs_difference > 1e-12 or specialist_support_mismatches:
        raise ValueError(
            "Reconstructed specialist cells do not reproduce final R4 specialist summary: "
            f"max score difference={specialist_max_abs_difference:.3g}, "
            f"support mismatches={specialist_support_mismatches}"
        )

    # Reconcile the right-hand Overall column against the final model table.
    overall_check = overall.merge(
        primary[["model", "mean_role_score", "n_turns", "n_cases"]],
        on="model",
        validate="one_to_one",
    )
    overall_max_abs_difference = float(
        (overall_check["overall_model_mean"] - overall_check["mean_role_score"]).abs().max()
    )
    overall_support_mismatches = int(
        (
            overall_check["overall_n_turns"].ne(overall_check["n_turns"])
            | overall_check["overall_n_cases"].ne(overall_check["n_cases"])
        ).sum()
    )
    if overall_max_abs_difference > 1e-12 or overall_support_mismatches:
        raise ValueError(
            "Overall column does not reproduce final common-turn model summary: "
            f"max score difference={overall_max_abs_difference:.3g}, "
            f"support mismatches={overall_support_mismatches}"
        )

    support = (
        common.groupby("target_specialist", as_index=False)
        .agg(n_turns=("turn_key", "nunique"), n_cases=("case_id", "nunique"))
        .rename(columns={"target_specialist": "specialist"})
    )
    support_variation = (
        cells.groupby("specialist")
        .agg(n_turns_min=("n_turns", "min"), n_turns_max=("n_turns", "max"))
    )
    if not support_variation["n_turns_min"].eq(support_variation["n_turns_max"]).all():
        raise ValueError("Specialist target-turn support differs across models in common cohort")

    low_support_cells = 0
    if "low_support_n_turns_lt_20" in saved_specialist.columns:
        low_support_cells = int(saved_specialist["low_support_n_turns_lt_20"].fillna(False).sum())

    stale_metadata_warning = None
    if STALE_HEATMAP_CONFIG.is_file():
        old_config = read_json(STALE_HEATMAP_CONFIG)
        old_models = set(old_config.get("model_order", []))
        if HISTORICAL_FLASH_MODEL in old_models or FINAL_PLUS_MODEL not in old_models:
            stale_metadata_warning = (
                "specialist_heatmap_configuration.json retains the historical Flash roster; "
                "its model roster and cached values were not used."
            )

    qc = {
        "source_turn_scores": str(TURN_SCORES),
        "score_definition": "turn_role_conditioned_score",
        "specialist_normalization": (
            "Direct R4 evaluator target_specialist values; no R2 mapping applied."
        ),
        "model_order_definition": (
            "Descending common-turn mean_role_score from R4_model_primary_summary.csv."
        ),
        "specialist_order_source": (
            "included_specialists from R4_input_audit.json, validated against the final "
            "R4_specialty_summary.csv and merged common-turn rows."
        ),
        "models": model_order,
        "display_names": [display_name[m] for m in model_order],
        "model_families": [model_family[m] for m in model_order],
        "specialists": specialist_order,
        "n_models": len(model_order),
        "n_specialists": len(specialist_order),
        "n_cells": len(cells),
        "common_turns_per_model": len(common_keys),
        "common_cases": common_case_count,
        "common_model_turn_rows": len(common),
        "flash_rows": int(turns["candidate_model"].eq(HISTORICAL_FLASH_MODEL).sum()),
        "plus_rows": int(turns["candidate_model"].eq(FINAL_PLUS_MODEL).sum()),
        "missing_cells": int(cells["mean_score"].isna().sum()),
        "specialist_summary_max_abs_difference": specialist_max_abs_difference,
        "specialist_support_mismatches": specialist_support_mismatches,
        "overall_summary_max_abs_difference": overall_max_abs_difference,
        "overall_support_mismatches": overall_support_mismatches,
        "low_support_threshold_from_final_analysis": "n_turns < 20",
        "low_support_cells": low_support_cells,
        "support_unit_in_figure": "eligible target turns in the common-turn cohort",
        "stale_metadata_warning": stale_metadata_warning,
    }
    return cells, support, qc


def draw_heatmap(cells: pd.DataFrame, support: pd.DataFrame, qc: dict[str, Any]) -> plt.Figure:
    model_order = qc["models"]
    display_names = qc["display_names"]
    model_families = qc["model_families"]
    specialist_order = qc["specialists"]

    matrix = (
        cells.pivot(index="model", columns="specialist", values="mean_score")
        .reindex(index=model_order, columns=specialist_order)
        .to_numpy(float)
    )
    overall_by_model = (
        cells.drop_duplicates("model")
        .set_index("model")["overall_model_mean"]
        .reindex(model_order)
        .to_numpy(float)
    )
    specialist_mean = np.nanmean(matrix, axis=0)
    grand_mean = float(np.nanmean(overall_by_model))

    main_values = np.vstack([matrix, specialist_mean])
    overall_values = np.r_[overall_by_model, grand_mean][:, None]
    n_rows = len(model_order) + 1

    fig = plt.figure(figsize=(7.25, 5.75))
    ax = fig.add_axes([0.235, 0.185, 0.570, 0.655])
    ax_overall = fig.add_axes([0.832, 0.185, 0.052, 0.655], sharey=ax)
    cax = fig.add_axes([0.916, 0.245, 0.014, 0.520])

    cmap = plt.get_cmap(CMAP_NAME)
    norm = Normalize(vmin=VMIN, vmax=VMAX)
    image = ax.imshow(main_values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    ax_overall.imshow(overall_values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")

    ax.set_xticks(np.arange(len(specialist_order)))
    ax.set_xticklabels(specialist_order, rotation=38, ha="right", va="top", fontsize=6.7)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(display_names + ["Specialist mean"], fontsize=7.1)
    ax.tick_params(axis="y", length=0, pad=5)
    for tick, family in zip(ax.get_yticklabels()[:-1], model_families):
        tick.set_color(FAMILY_COLORS[family])
    ax.get_yticklabels()[-1].set_fontweight("bold")

    ax_overall.set_xticks([0])
    ax_overall.set_xticklabels(["Overall"], fontsize=7.0, fontweight="bold")
    ax_overall.tick_params(axis="x", length=0, pad=5)
    ax_overall.tick_params(axis="y", left=False, labelleft=False)

    for axis in (ax, ax_overall):
        axis.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        axis.grid(which="minor", axis="y", color="white", linewidth=0.7)
        axis.tick_params(which="minor", left=False, bottom=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(specialist_order), 1), minor=True)
    ax.grid(which="minor", axis="x", color="white", linewidth=0.7)
    ax_overall.axvline(-0.5, color=INK, linewidth=1.0, clip_on=False)
    ax.axhline(len(model_order) - 0.5, color=INK, linewidth=1.0)
    ax_overall.axhline(len(model_order) - 0.5, color=INK, linewidth=1.0)

    for row in range(n_rows):
        for column in range(len(specialist_order)):
            value = main_values[row, column]
            label = "NA" if np.isnan(value) else f"{value:.2f}"
            color = GREY if np.isnan(value) else text_color(value, cmap, norm)
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=6.15,
                color=color,
                fontweight="bold" if row == len(model_order) else "normal",
            )
        value = overall_values[row, 0]
        ax_overall.text(
            0,
            row,
            "NA" if np.isnan(value) else f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=6.15,
            color=GREY if np.isnan(value) else text_color(value, cmap, norm),
            fontweight="bold",
        )

    support_by_specialist = support.set_index("specialist")["n_turns"].to_dict()
    for column, specialist in enumerate(specialist_order):
        ax.text(
            column,
            1.018,
            f"n={int(support_by_specialist[specialist]):,}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.0,
            color=GREY,
            clip_on=False,
        )
    fig.text(
        0.235,
        0.873,
        "Specialist support (eligible target turns)",
        ha="left",
        va="bottom",
        fontsize=6.4,
        color=GREY,
    )

    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.ax.tick_params(labelsize=6.2, width=0.7, length=2)
    colorbar.set_label("Mean participation score", fontsize=6.7, labelpad=5)
    colorbar.outline.set_linewidth(0.7)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markersize=5,
            markerfacecolor=color,
            markeredgecolor="none",
            label=FAMILY_LABELS[family],
        )
        for family, color in FAMILY_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.967),
        ncol=3,
        frameon=False,
        fontsize=6.3,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    fig.text(
        0.235,
        0.930,
        "Models ordered by overall common-turn performance",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
    )
    fig.text(
        0.235,
        0.055,
        "Cells are arithmetic means on the identical common-turn cohort; no row/column normalization.",
        ha="left",
        va="bottom",
        fontsize=6.25,
        color=GREY,
    )
    return fig


def write_outputs(cells: pd.DataFrame, support: pd.DataFrame, qc: dict[str, Any]) -> None:
    source_columns = [
        "analysis_set",
        "model",
        "display_name",
        "model_family",
        "model_order",
        "specialist",
        "specialist_order",
        "mean_score",
        "n_turns",
        "n_cases",
        "overall_model_mean",
        "overall_n_turns",
        "overall_n_cases",
        "specialist_mean_across_models",
        "score_definition",
        "support_unit",
    ]
    source_path = SOURCE_DIR / "SuppFig3_model_specialist_source_data.csv"
    cells.sort_values(["model_order", "specialist_order"])[source_columns].to_csv(
        source_path, index=False
    )

    support_out = support.copy()
    support_out["support_unit"] = "eligible target turns in common-turn cohort"
    support_out["specialist_order"] = support_out["specialist"].map(
        {s: i + 1 for i, s in enumerate(qc["specialists"])}
    )
    support_out.sort_values("specialist_order").to_csv(
        SOURCE_DIR / "SuppFig3_specialist_support.csv", index=False
    )

    qc_cells = cells[
        ["model", "display_name", "specialist", "n_turns", "n_cases", "mean_score"]
    ].copy()
    qc_cells["cell_status"] = np.where(qc_cells["mean_score"].isna(), "NA", "valid")
    qc_cells.to_csv(SOURCE_DIR / "SuppFig3_cell_QC.csv", index=False)

    with (LOG_DIR / "SuppFig3_QC.json").open("w", encoding="utf-8") as handle:
        json.dump(qc, handle, ensure_ascii=False, indent=2)

    specialist_support_text = ", ".join(
        f"{row.specialist} n={int(row.n_turns):,} turns/{int(row.n_cases):,} cases"
        for row in support.set_index("specialist").loc[qc["specialists"]].reset_index().itertuples()
    )
    qc_lines = [
        "# Supplementary Fig. 3 QC",
        "",
        f"- Source: `{TURN_SCORES}`",
        "- Score: `turn_role_conditioned_score` (not longitudinal `role_quality_score`).",
        "- Specialist labels: direct R4 `target_specialist`; no R2 canonicalization.",
        f"- Final panel: {qc['n_models']} models; Flash rows={qc['flash_rows']:,}; Plus rows={qc['plus_rows']:,}.",
        f"- Common cohort: {qc['common_turns_per_model']:,} target turns/model, {qc['common_cases']:,} cases.",
        f"- Matrix: {qc['n_cells']} cells; missing={qc['missing_cells']}.",
        f"- Specialist summary reconciliation max absolute difference: {qc['specialist_summary_max_abs_difference']:.3g}.",
        f"- Overall model-summary reconciliation max absolute difference: {qc['overall_summary_max_abs_difference']:.3g}.",
        f"- Low-support cells under the pre-existing n<20 threshold: {qc['low_support_cells']}.",
        f"- Supports: {specialist_support_text}.",
        "- No imputation, significance tests, P values, or row/column normalization are used.",
    ]
    if qc.get("stale_metadata_warning"):
        qc_lines.extend(["", "## Metadata warning", "", qc["stale_metadata_warning"]])
    (LOG_DIR / "SuppFig3_QC.md").write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    caption = (
        "# Caption notes\n\n"
        "The matrix shows mean turn_role_conditioned_score for each model-specialist "
        "combination in the final common-turn cohort. Models are ordered by their "
        "overall common-turn mean. The right-hand Overall column reproduces the final "
        "R4 model summary, and the bottom Specialist mean row is the arithmetic mean "
        "of the 11 model-specific specialist means. Values are shown on a fixed 0-1 "
        "scale without row or column normalization. Support annotations are eligible "
        "target turns; case support is provided in the source data. This is a descriptive "
        "subgroup analysis; no significance tests were performed.\n"
    )
    (LOG_DIR / "SuppFig3_caption_notes.md").write_text(caption, encoding="utf-8")

    figure = draw_heatmap(cells, support, qc)
    stem = FIGURE_DIR / "Supplementary_Fig3_R4_specialist_performance_matrix"
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print(f"Wrote {source_path}")
    print(f"Wrote {LOG_DIR / 'SuppFig3_QC.md'}")
    for suffix in ("svg", "pdf", "png"):
        print(f"Wrote {stem.with_suffix('.' + suffix)}")


def main() -> None:
    ensure_directories()
    cells, support, qc = audit_and_prepare()
    write_outputs(cells, support, qc)
    print("\nQC SUMMARY")
    print(
        f"Final panel={qc['n_models']} models; common turns/model="
        f"{qc['common_turns_per_model']:,}; cases={qc['common_cases']:,}; "
        f"cells={qc['n_cells']}; missing={qc['missing_cells']}"
    )
    print(
        "PASS: all specialist cells and Overall means reproduce final R4 common-turn tables."
    )
    if qc.get("stale_metadata_warning"):
        print(f"NOTICE: {qc['stale_metadata_warning']}")


if __name__ == "__main__":
    main()
