#!/usr/bin/env python3
"""Create Supplementary Fig. 2 for R4 longitudinal-score robustness.

The script reads only the final frozen, Plus-corrected R4 turn-level score
table. It never calls a candidate model or evaluator. The primary analysis is
the common-turn intersection across the fixed 11-model panel. Effects are
paired within model-case-specialist conversations and bootstrapped by case.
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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
R4_ROOT = PROJECT_ROOT / "figure/R4"
FINAL_RESULTS = PROJECT_ROOT / "publication/data/r4"
TURN_SCORES_PATH = FINAL_RESULTS / "turn_level_scores.csv"
STALE_QC_PATH = FINAL_RESULTS / "R4_analysis_QC.json"

SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = PROJECT_ROOT / "publication/figures/supp_fig3"
SOURCE_DIR = PROJECT_ROOT / "publication/derived/supp_fig3"
LOG_DIR = SOURCE_DIR

BOOTSTRAP_ITERATIONS = 1_000
BOOTSTRAP_SEED = 20260806
FULL_WIDTH_IN = 6.69

FLASH_MODEL = "qwen/qwen3.7-flash"
PLUS_MODEL = "qwen/qwen3.7-plus"
FINAL_MODELS = [
    "FreedomIntelligence/HuatuoGPT-Vision-34B",
    "ZJU-AI4H/Hulu-Med-30A3",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "gemini-3.5-flash",
    "gpt-5.5",
    "lingshu-medical-mllm/Lingshu-32B",
    "meta-llama/llama-4-maverick",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "qwen/qwen3-vl-30b-a3b-instruct",
    PLUS_MODEL,
]

# Independently obtained by running final fig4_assemble_r4rev7.py against the
# frozen Plus turn-level table. The script stops before plotting if these drift.
MAIN_FIG4_TARGETS = {
    "second_minus_first": {
        "mean_delta": 0.013954033771106938,
        "paired_conversations_per_model": 656,
    },
    "thirdplus_minus_first": {
        "mean_delta": 0.02351569998628822,
        "paired_conversations_per_model": 255,
    },
}
EXPECTED_COMMON_TURN_KEYS = 1_722
EXPECTED_COMMON_CASES = 214
FIXED_ROLE_DENOMINATOR = 13.0

INK = "#262626"
GREY = "#777777"
LIGHT_GREY = "#E3E3E3"
GRID = "#ECECEC"
PRIMARY_COLOR = "#0072B2"
SENSITIVITY_COLOR = "#626262"

SCORE_DEFINITIONS = [
    {
        "id": "fixed_r1_r6_role_quality",
        "label": "Role-quality score (R1–R6)",
        "source_column": "role_quality_score",
        "primary": True,
        "marker": "o",
        "definition": "R1–R6 earned weight divided by the fixed denominator 13; no negative penalties.",
    },
    {
        "id": "shared_positive_criteria",
        "label": "Shared positive criteria",
        "source_column": "shared_positive_score",
        "primary": False,
        "marker": "o",
        "definition": (
            "Stored core positive components: (R1–R6 + contextual criteria) earned "
            "weight divided by core_positive_total; excludes P1–P5 and all negative penalties."
        ),
    },
    {
        "id": "core_role_conditioned",
        "label": "Core role-conditioned score",
        "source_column": "turn_core_role_conditioned_score",
        "primary": False,
        "marker": "s",
        "definition": (
            "Existing core score using R1–R6 + contextual criteria and N1–N7 penalties; "
            "excludes P1–P5 and later-only N8–N9."
        ),
    },
    {
        "id": "full_role_conditioned_composite",
        "label": "Full role-conditioned composite",
        "source_column": "turn_role_conditioned_score",
        "primary": False,
        "marker": "D",
        "definition": (
            "Existing full score using R1–R6, applicable P1–P5, contextual criteria, "
            "and applicable N1–N9 signed penalties."
        ),
    },
]
SCORE_BY_ID = {item["id"]: item for item in SCORE_DEFINITIONS}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "mdtbench-suppfig2-r4-robustness",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def stable_seed(key: str) -> int:
    digest = hashlib.sha256(f"{BOOTSTRAP_SEED}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def save_figure(fig: plt.Figure, stem: str, title: str) -> None:
    base = FIGURE_DIR / stem
    outputs = [base.with_suffix(".svg"), base.with_suffix(".pdf"), base.with_suffix(".png")]
    fig.savefig(
        outputs[0], format="svg", bbox_inches="tight",
        metadata={"Title": title, "Date": None},
    )
    fig.savefig(
        outputs[1], format="pdf", bbox_inches="tight",
        metadata={"Title": title, "Creator": "MDTBench R4 analysis"},
    )
    fig.savefig(
        outputs[2], format="png", dpi=400, bbox_inches="tight",
        metadata={"Title": title},
    )
    plt.close(fig)
    for path in outputs:
        print(f"Wrote {path}")


def load_frozen_turns() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not TURN_SCORES_PATH.exists():
        raise FileNotFoundError(f"Frozen R4 turn scores not found: {TURN_SCORES_PATH}")
    turns = pd.read_csv(TURN_SCORES_PATH)
    required = {
        "candidate_model", "case_id", "conversation_id", "target_turn_id",
        "segment_index", "role_quality_score", "core_positive_earned",
        "core_positive_total", "primary_positive_total", "progression_score",
        "turn_core_role_conditioned_score", "turn_role_conditioned_score",
    }
    missing = sorted(required - set(turns.columns))
    if missing:
        raise ValueError(f"Missing required frozen score columns: {missing}")

    actual_models = sorted(turns["candidate_model"].dropna().unique())
    if set(actual_models) != set(FINAL_MODELS):
        raise ValueError(
            "Frozen model panel mismatch.\n"
            f"Expected: {sorted(FINAL_MODELS)}\nObserved: {actual_models}"
        )
    if (turns["candidate_model"] == FLASH_MODEL).any():
        raise ValueError("Historical qwen/qwen3.7-flash rows remain in frozen input")
    if not (turns["candidate_model"] == PLUS_MODEL).any():
        raise ValueError("Final qwen/qwen3.7-plus rows are absent")

    turns["target_turn_id"] = turns["target_turn_id"].astype(str)
    turns["turn_key"] = list(zip(
        turns["case_id"].astype(str),
        turns["conversation_id"].astype(str),
        turns["target_turn_id"],
    ))
    duplicate_keys = int(turns.duplicated(["candidate_model", "turn_key"]).sum())
    if duplicate_keys:
        raise ValueError(f"Found {duplicate_keys} duplicate model-turn keys")

    model_turn_sets = [
        set(group["turn_key"])
        for _, group in turns.groupby("candidate_model", sort=True)
    ]
    common_turn_keys = set.intersection(*model_turn_sets)
    common = turns[turns["turn_key"].isin(common_turn_keys)].copy()
    common_cases = int(common["case_id"].nunique())
    if len(common_turn_keys) != EXPECTED_COMMON_TURN_KEYS or common_cases != EXPECTED_COMMON_CASES:
        raise ValueError(
            "Frozen common-turn cohort drifted: "
            f"observed {len(common_turn_keys)} turn keys/{common_cases} cases; "
            f"expected {EXPECTED_COMMON_TURN_KEYS}/{EXPECTED_COMMON_CASES}."
        )
    per_model = common.groupby("candidate_model").size()
    if not (per_model == EXPECTED_COMMON_TURN_KEYS).all():
        raise ValueError(f"Common-turn rows are unequal across models: {per_model.to_dict()}")

    common["shared_positive_score"] = np.divide(
        common["core_positive_earned"],
        common["core_positive_total"],
        out=np.full(len(common), np.nan),
        where=common["core_positive_total"].to_numpy(float) > 0,
    )
    stale_qc = json.loads(STALE_QC_PATH.read_text()) if STALE_QC_PATH.exists() else {}
    audit = {
        "source_path": str(TURN_SCORES_PATH),
        "rows_available": int(len(turns)),
        "models": actual_models,
        "flash_rows": int((turns["candidate_model"] == FLASH_MODEL).sum()),
        "plus_rows": int((turns["candidate_model"] == PLUS_MODEL).sum()),
        "union_turn_keys": int(turns["turn_key"].nunique()),
        "common_turn_keys": int(len(common_turn_keys)),
        "common_turn_rows": int(len(common)),
        "common_cases": common_cases,
        "common_turns_per_model": per_model.astype(int).to_dict(),
        "stale_qc_models": sorted((stale_qc.get("primary_model_turn_counts") or {}).keys()),
        "stale_qc_common_turn_keys": stale_qc.get("number_of_common_target_turn_keys"),
        "stale_qc_detected": (
            FLASH_MODEL in (stale_qc.get("primary_model_turn_counts") or {})
            or stale_qc.get("number_of_common_target_turn_keys") != len(common_turn_keys)
        ),
    }
    return common, audit


def build_paired_deltas(common: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = ["candidate_model", "case_id", "conversation_id"]
    for (model, case_id, conversation_id), group in common.groupby(grouping, sort=True):
        first = group[group["segment_index"].eq(1)]
        second = group[group["segment_index"].eq(2)]
        thirdplus = group[group["segment_index"].ge(3)]
        if len(first) != 1:
            continue
        for definition in SCORE_DEFINITIONS:
            column = definition["source_column"]
            first_value = float(first[column].iloc[0])
            if len(second) == 1 and pd.notna(second[column].iloc[0]):
                second_value = float(second[column].iloc[0])
                rows.append({
                    "scoring_definition": definition["id"],
                    "scoring_label": definition["label"],
                    "comparison": "second_minus_first",
                    "model": model,
                    "case_id": case_id,
                    "conversation_id": conversation_id,
                    "baseline_segment": "first",
                    "comparison_segment": "second",
                    "baseline_value": first_value,
                    "comparison_value": second_value,
                    "delta": second_value - first_value,
                })
            if len(thirdplus) and thirdplus[column].notna().all():
                thirdplus_value = float(thirdplus[column].mean())
                rows.append({
                    "scoring_definition": definition["id"],
                    "scoring_label": definition["label"],
                    "comparison": "thirdplus_minus_first",
                    "model": model,
                    "case_id": case_id,
                    "conversation_id": conversation_id,
                    "baseline_segment": "first",
                    "comparison_segment": "mean(third+)",
                    "baseline_value": first_value,
                    "comparison_value": thirdplus_value,
                    "delta": thirdplus_value - first_value,
                })

        # Progression criteria are not applicable to first turns. Compare only
        # repeated contributions with P1–P5 scores available on both sides.
        if (
            len(second) == 1
            and len(thirdplus)
            and pd.notna(second["progression_score"].iloc[0])
            and thirdplus["progression_score"].notna().all()
        ):
            second_progression = float(second["progression_score"].iloc[0])
            thirdplus_progression = float(thirdplus["progression_score"].mean())
            rows.append({
                "scoring_definition": "progression_p1_p5",
                "scoring_label": "Progression score (P1–P5)",
                "comparison": "thirdplus_minus_second",
                "model": model,
                "case_id": case_id,
                "conversation_id": conversation_id,
                "baseline_segment": "second",
                "comparison_segment": "mean(third+)",
                "baseline_value": second_progression,
                "comparison_value": thirdplus_progression,
                "delta": thirdplus_progression - second_progression,
            })
    return pd.DataFrame(rows)


def case_cluster_ci(data: pd.DataFrame, key: str) -> tuple[float, float]:
    case_stats = data.groupby("case_id", as_index=False).agg(
        value_sum=("delta", "sum"), value_n=("delta", "size")
    )
    n_cases = len(case_stats)
    if n_cases < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(stable_seed(key))
    multiplicities = rng.multinomial(
        n_cases, np.full(n_cases, 1.0 / n_cases), size=BOOTSTRAP_ITERATIONS
    ).astype(np.float32)
    numerator = multiplicities @ case_stats["value_sum"].to_numpy(float)
    denominator = multiplicities @ case_stats["value_n"].to_numpy(float)
    estimates = numerator / denominator
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def summarize_effects(deltas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = [x["id"] for x in SCORE_DEFINITIONS] + ["progression_p1_p5"]
    for (definition, comparison), group in deltas.groupby(
        ["scoring_definition", "comparison"], sort=False
    ):
        ci_low, ci_high = case_cluster_ci(group, f"{definition}:{comparison}")
        per_model = group.groupby("model").size()
        rows.append({
            "scoring_definition": definition,
            "scoring_label": group["scoring_label"].iloc[0],
            "comparison": comparison,
            "mean_delta": float(group["delta"].mean()),
            "CI_low": ci_low,
            "CI_high": ci_high,
            "paired_conversations": int(len(group)),
            "paired_conversations_per_model_min": int(per_model.min()),
            "paired_conversations_per_model_max": int(per_model.max()),
            "cases": int(group["case_id"].nunique()),
            "models": int(group["model"].nunique()),
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "bootstrap_cluster": "case_id",
            "aggregation": "pooled arithmetic mean over model-conversation deltas",
        })
    summary = pd.DataFrame(rows)
    summary["definition_order"] = summary["scoring_definition"].map(
        {value: index for index, value in enumerate(order)}
    )
    return summary.sort_values(["comparison", "definition_order"]).drop(
        columns="definition_order"
    ).reset_index(drop=True)


def reconcile_main_figure(summary: pd.DataFrame) -> dict[str, Any]:
    checks = {}
    for comparison, target in MAIN_FIG4_TARGETS.items():
        row = summary[
            (summary["scoring_definition"] == "fixed_r1_r6_role_quality")
            & (summary["comparison"] == comparison)
        ]
        if len(row) != 1:
            raise ValueError(f"Missing primary longitudinal result: {comparison}")
        row = row.iloc[0]
        observed_mean = float(row["mean_delta"])
        observed_per_model = int(row["paired_conversations_per_model_min"])
        mean_difference = abs(observed_mean - target["mean_delta"])
        support_match = (
            observed_per_model == target["paired_conversations_per_model"]
            and int(row["paired_conversations_per_model_max"]) == observed_per_model
        )
        checks[comparison] = {
            "observed_mean_delta": observed_mean,
            "main_fig4_mean_delta": target["mean_delta"],
            "absolute_difference": mean_difference,
            "observed_paired_conversations_per_model": observed_per_model,
            "main_fig4_paired_conversations_per_model": target["paired_conversations_per_model"],
            "passed": mean_difference <= 1e-12 and support_match,
        }
    if not all(item["passed"] for item in checks.values()):
        raise RuntimeError(
            "STOP: fixed R1–R6 results conflict with final Main Fig. 4a.\n"
            + json.dumps(checks, indent=2)
        )
    return checks


def denominator_qc(common: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    role_integer_error = float(np.max(np.abs(
        common["role_quality_score"] * FIXED_ROLE_DENOMINATOR
        - np.round(common["role_quality_score"] * FIXED_ROLE_DENOMINATOR)
    )))
    conversation_keys = ["candidate_model", "case_id", "conversation_id"]
    core_nunique = common.groupby(conversation_keys)["core_positive_total"].nunique()
    primary_nunique = common.groupby(conversation_keys)["primary_positive_total"].nunique()
    first = common[common["segment_index"].eq(1)]
    later = common[common["segment_index"].gt(1)]
    progression_increment = later["primary_positive_total"] - later["core_positive_total"]
    first_increment = first["primary_positive_total"] - first["core_positive_total"]

    rows = [
        {
            "check": "fixed_r1_r6_denominator",
            "status": "PASS" if role_integer_error < 1e-10 else "FAIL",
            "value": FIXED_ROLE_DENOMINATOR,
            "details": f"Maximum reconstruction error={role_integer_error:.3g}; denominator is fixed at every turn position.",
        },
        {
            "check": "shared_positive_denominator_stability",
            "status": "CAUTION" if (core_nunique > 1).any() else "PASS",
            "value": int((core_nunique > 1).sum()),
            "details": (
                f"{int((core_nunique > 1).sum()):,}/{len(core_nunique):,} model-conversations "
                "have different core_positive_total across turn positions because contextual criteria vary."
            ),
        },
        {
            "check": "full_composite_progression_denominator",
            "status": "PASS" if np.allclose(first_increment, 0) and np.allclose(progression_increment, 10) else "FAIL",
            "value": float(progression_increment.mean()),
            "details": (
                "First turns add 0 progression denominator; all later turns add 10 points "
                "for P1–P5. Full composite is sensitivity-only for turn-position effects."
            ),
        },
        {
            "check": "progression_first_turn_applicability",
            "status": "PASS" if first["progression_score"].isna().all() else "FAIL",
            "value": int(first["progression_score"].notna().sum()),
            "details": "Progression is NA on first contributions and is never assigned zero.",
        },
    ]
    details = {
        "fixed_role_denominator": FIXED_ROLE_DENOMINATOR,
        "role_score_reconstruction_max_error": role_integer_error,
        "core_positive_total_first": {
            "min": float(first["core_positive_total"].min()),
            "max": float(first["core_positive_total"].max()),
            "mean": float(first["core_positive_total"].mean()),
        },
        "core_positive_total_later": {
            "min": float(later["core_positive_total"].min()),
            "max": float(later["core_positive_total"].max()),
            "mean": float(later["core_positive_total"].mean()),
        },
        "core_denominator_varies_within_model_conversation": int((core_nunique > 1).sum()),
        "model_conversations": int(len(core_nunique)),
        "primary_denominator_varies_within_model_conversation": int((primary_nunique > 1).sum()),
        "first_progression_denominator_increment_unique": sorted(first_increment.unique().tolist()),
        "later_progression_denominator_increment_unique": sorted(progression_increment.unique().tolist()),
        "first_progression_nonmissing": int(first["progression_score"].notna().sum()),
        "later_progression_missing": int(later["progression_score"].isna().sum()),
    }
    return pd.DataFrame(rows), details


def clean_forest_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.45, zorder=0)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_axisbelow(True)


def draw_forest(
    ax: plt.Axes,
    rows: pd.DataFrame,
    panel_letter: str,
    title: str,
    xlim: tuple[float, float],
    show_primary: bool = True,
) -> None:
    if show_primary:
        definitions = SCORE_DEFINITIONS
    else:
        definitions = [{
            "id": "progression_p1_p5", "label": "Progression score (P1–P5)",
            "primary": False, "marker": "o",
        }]
    y_positions = np.arange(len(definitions))[::-1]
    ax.axvline(0, color=GREY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)

    for y, definition in zip(y_positions, definitions):
        row = rows[rows["scoring_definition"] == definition["id"]]
        if len(row) != 1:
            raise ValueError(f"Missing forest row: {definition['id']} in {title}")
        row = row.iloc[0]
        mean = float(row["mean_delta"])
        low = float(row["CI_low"])
        high = float(row["CI_high"])
        primary = bool(definition.get("primary"))
        color = PRIMARY_COLOR if primary else SENSITIVITY_COLOR
        marker_size = 5.8 if primary else 4.6
        line_width = 1.7 if primary else 1.15
        face = color if primary or definition["marker"] != "o" else "white"
        ax.plot([low, high], [y, y], color=color, linewidth=line_width,
                solid_capstyle="round", zorder=3)
        ax.plot([low, low], [y - 0.10, y + 0.10], color=color,
                linewidth=0.75, zorder=3)
        ax.plot([high, high], [y - 0.10, y + 0.10], color=color,
                linewidth=0.75, zorder=3)
        ax.plot(mean, y, marker=definition["marker"], markersize=marker_size,
                markerfacecolor=face, markeredgecolor=color,
                markeredgewidth=0.9, linestyle="none", zorder=4)
        n_text = (
            f"{int(row['paired_conversations']):,}\n"
            f"({int(row['paired_conversations_per_model_min']):,}/model)"
        )
        ax.text(1.018, y, n_text, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=5.9, color=GREY,
                linespacing=1.12, clip_on=False)

    labels = [item["label"] for item in definitions]
    ax.set_yticks(y_positions, labels)
    if show_primary:
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(PRIMARY_COLOR)
    ax.set_ylim(-0.65, len(definitions) - 0.35)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Paired change relative to first contribution")
    ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", pad=10)
    ax.text(-0.34, 1.10, panel_letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", ha="left", va="top")
    ax.text(1.018, 1.02, "Eligible model–\nconversation pairs",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=5.8, color=GREY, linespacing=1.10, clip_on=False)
    clean_forest_axis(ax)


def common_effect_xlim(summary: pd.DataFrame) -> tuple[float, float]:
    rows = summary[summary["comparison"].isin(
        ["second_minus_first", "thirdplus_minus_first"]
    )]
    low = min(float(rows["CI_low"].min()), 0.0)
    high = max(float(rows["CI_high"].max()), 0.0)
    padding = max(0.02, 0.10 * (high - low))
    step = 0.05
    return (
        math.floor((low - padding) / step) * step,
        math.ceil((high + padding) / step) * step,
    )


def progression_xlim(summary: pd.DataFrame) -> tuple[float, float]:
    row = summary[summary["comparison"] == "thirdplus_minus_second"].iloc[0]
    low = min(float(row["CI_low"]), 0.0)
    high = max(float(row["CI_high"]), 0.0)
    padding = max(0.015, 0.18 * (high - low))
    step = 0.025
    return (
        math.floor((low - padding) / step) * step,
        math.ceil((high + padding) / step) * step,
    )


def make_individual_panels(summary: pd.DataFrame) -> None:
    shared_xlim = common_effect_xlim(summary)
    specs = [
        ("second_minus_first", "a", "Second − first", "SuppFig2a_second_minus_first"),
        ("thirdplus_minus_first", "b", "Third+ − first", "SuppFig2b_thirdplus_minus_first"),
    ]
    for comparison, letter, title, stem in specs:
        fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 2.25))
        draw_forest(
            ax, summary[summary["comparison"] == comparison],
            letter, title, shared_xlim,
        )
        fig.subplots_adjust(left=0.31, right=0.80, top=0.84, bottom=0.24)
        save_figure(fig, stem, title)

    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 1.45))
    draw_forest(
        ax,
        summary[summary["comparison"] == "thirdplus_minus_second"],
        "c",
        "Progression among repeated contributions: third+ − second",
        progression_xlim(summary),
        show_primary=False,
    )
    ax.set_xlabel("Paired change in later-turn progression score")
    fig.text(0.31, 0.035, "P1–P5 are not applicable to first contributions.",
             fontsize=6.0, color=GREY, ha="left")
    fig.subplots_adjust(left=0.31, right=0.80, top=0.72, bottom=0.32)
    save_figure(fig, "SuppFig2c_progression_repeated", "Progression among repeated contributions")


def make_assembled_figure(summary: pd.DataFrame) -> None:
    shared_xlim = common_effect_xlim(summary)
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.45))
    grid = fig.add_gridspec(
        3, 1, left=0.31, right=0.80, top=0.95, bottom=0.11,
        height_ratios=[1.6, 1.6, 0.72], hspace=0.78,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[2, 0])
    draw_forest(
        ax_a, summary[summary["comparison"] == "second_minus_first"],
        "a", "Second − first", shared_xlim,
    )
    draw_forest(
        ax_b, summary[summary["comparison"] == "thirdplus_minus_first"],
        "b", "Third+ − first", shared_xlim,
    )
    draw_forest(
        ax_c, summary[summary["comparison"] == "thirdplus_minus_second"],
        "c", "Progression among repeated contributions: third+ − second",
        progression_xlim(summary), show_primary=False,
    )
    ax_c.set_xlabel("Paired change in later-turn progression score")
    fig.text(
        0.31, 0.025,
        "Fixed R1–R6 denominator = 13 at every turn. The full composite adds "
        "later-turn progression criteria and is a sensitivity endpoint.",
        fontsize=6.0, color=GREY, ha="left", va="bottom",
    )
    save_figure(
        fig,
        "Supplementary_Fig2_R4_scoring_robustness",
        "Supplementary Fig. 2 | Sensitivity of turn-position effects to alternative scoring definitions",
    )


def write_outputs(
    common: pd.DataFrame,
    deltas: pd.DataFrame,
    summary: pd.DataFrame,
    cohort_audit: dict[str, Any],
    denominator_table: pd.DataFrame,
    denominator_details: dict[str, Any],
    main_fig_checks: dict[str, Any],
) -> None:
    summary_path = SOURCE_DIR / "SuppFig2_effect_summary.csv"
    deltas_path = SOURCE_DIR / "SuppFig2_paired_conversation_deltas.csv"
    denominator_path = SOURCE_DIR / "SuppFig2_denominator_QC.csv"
    model_path = SOURCE_DIR / "SuppFig2_final_model_panel.csv"
    summary.to_csv(summary_path, index=False)
    deltas.to_csv(deltas_path, index=False)
    denominator_table.to_csv(denominator_path, index=False)
    pd.DataFrame({"model": sorted(common["candidate_model"].unique())}).to_csv(
        model_path, index=False
    )

    qc = {
        "input": str(TURN_SCORES_PATH),
        "analysis_set": "recomputed common-turn intersection",
        "model_panel": cohort_audit,
        "join_and_pairing_keys": ["candidate_model", "case_id", "conversation_id"],
        "turn_key": ["case_id", "conversation_id", "target_turn_id"],
        "second_minus_first": "segment 2 minus segment 1 within model-case-specialist conversation",
        "thirdplus_minus_first": "mean(segment >= 3) minus segment 1 within model-case-specialist conversation",
        "progression_comparison": "mean(segment >= 3) minus segment 2; first turns excluded",
        "bootstrap": {
            "iterations": BOOTSTRAP_ITERATIONS,
            "confidence_level": 0.95,
            "method": "non-parametric percentile bootstrap",
            "cluster": "case_id",
            "preserves_all_model_conversation_rows_within_case": True,
        },
        "scoring_definitions": SCORE_DEFINITIONS,
        "denominator_qc": denominator_details,
        "main_fig4_reconciliation": main_fig_checks,
        "effect_summary": summary.to_dict(orient="records"),
        "warnings": [
            "The copied R4_analysis_QC.json is stale: it still names Qwen3.7 Flash and the historical 1,708-turn common set. The actual merged turn table contains Plus, no Flash, and a 1,722-turn common set.",
            "Shared-positive contextual denominators can vary by turn; this endpoint is sensitivity-only.",
            "The full composite has turn-position-dependent applicability because P1–P5 and N8–N9 apply only to later turns.",
        ],
    }
    qc_json = LOG_DIR / "SuppFig2_QC.json"
    qc_md = LOG_DIR / "SuppFig2_QC.md"
    qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Supplementary Fig. 2 QC",
        "",
        f"- Frozen source: `{TURN_SCORES_PATH}`",
        f"- Final roster: {len(FINAL_MODELS)} models; Flash rows=0; Plus rows={cohort_audit['plus_rows']:,}.",
        f"- Common-turn cohort: {cohort_audit['common_turn_keys']:,} turn keys, {cohort_audit['common_cases']:,} cases, {cohort_audit['common_turn_rows']:,} model-turn rows.",
        "- Pairing unit: model × case × specialist conversation.",
        "- Bootstrap: 1,000 non-parametric percentile resamples clustered by case.",
        "- Main Fig. 4 R1–R6 reconciliation: PASS.",
        "- No P values, significance stars, or imputation are used.",
        "",
        "## Effect estimates",
        "",
        "| Scoring definition | Comparison | Mean delta | 95% CI | Paired conversations | Per model | Cases |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.scoring_label} | {row.comparison} | {row.mean_delta:+.4f} | "
            f"{row.CI_low:+.4f} to {row.CI_high:+.4f} | "
            f"{row.paired_conversations:,} | "
            f"{row.paired_conversations_per_model_min:,} | {row.cases:,} |"
        )
    lines.extend([
        "",
        "## Denominator/applicability QC",
        "",
        "- Fixed R1–R6 uses denominator 13 at all turn positions.",
        "- Shared-positive uses stored R + contextual positive components; contextual denominator variation is reported in the QC table.",
        "- Full composite adds 10 progression denominator points on every later turn and retains the original applicable negative penalties.",
        "- Progression P1–P5 is NA on first contributions; first is never assigned progression=0.",
        "",
        "## Metadata warning",
        "",
        "The copied `R4_analysis_QC.json` in the merged directory is stale and still reports Flash/1,708 turns. This figure derives the roster and common-turn intersection directly from the final merged turn-level file (Plus/1,722 turns).",
    ])
    qc_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    caption_path = LOG_DIR / "SuppFig2_caption_notes.md"
    caption_path.write_text(
        "# Caption notes\n\n"
        "Points show pooled arithmetic mean within-conversation changes; horizontal lines show 95% case-cluster bootstrap confidence intervals. "
        "The fixed R1–R6 role-quality score uses denominator 13 at every turn position and is the primary longitudinal endpoint. "
        "Shared-positive and core/full role-conditioned scores are sensitivity endpoints. The full composite includes progression criteria and later-only N8/N9 applicability on repeated contributions, so it must not replace the fixed-denominator primary endpoint. "
        "Panel c compares progression only among repeated contributions; progression is not defined for first contributions.\n",
        encoding="utf-8",
    )
    for path in [summary_path, deltas_path, denominator_path, model_path, qc_json, qc_md, caption_path]:
        print(f"Wrote {path}")


def main() -> None:
    configure_style()
    for directory in [FIGURE_DIR, SOURCE_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    common, cohort_audit = load_frozen_turns()
    deltas = build_paired_deltas(common)
    summary = summarize_effects(deltas)
    main_fig_checks = reconcile_main_figure(summary)
    denominator_table, denominator_details = denominator_qc(common)
    if (denominator_table["status"] == "FAIL").any():
        raise RuntimeError(
            "Denominator/applicability QC failed:\n"
            + denominator_table.to_string(index=False)
        )

    write_outputs(
        common, deltas, summary, cohort_audit, denominator_table,
        denominator_details, main_fig_checks,
    )
    make_individual_panels(summary)
    make_assembled_figure(summary)

    print("\nQC SUMMARY")
    print(
        f"Final panel={len(FINAL_MODELS)} models; common turns={cohort_audit['common_turn_keys']:,}; "
        f"cases={cohort_audit['common_cases']:,}; model-turn rows={cohort_audit['common_turn_rows']:,}"
    )
    print(summary[[
        "scoring_label", "comparison", "mean_delta", "CI_low", "CI_high",
        "paired_conversations", "cases",
    ]].to_string(index=False))
    print("PASS: fixed R1–R6 estimates exactly match final Main Fig. 4a inputs.")
    if cohort_audit["stale_qc_detected"]:
        print("NOTICE: copied merged QC metadata is stale; see SuppFig2_QC.md.")


if __name__ == "__main__":
    main()
