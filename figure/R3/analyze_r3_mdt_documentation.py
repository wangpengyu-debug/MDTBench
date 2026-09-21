# %% [markdown]
# # R3 MDT Documentation: current-results analysis
#
# This notebook analyses only results already present under
# `downstream/summarization/output/metrics/results`. It does not call any model or
# recompute upstream metrics.
#
# Primary endpoint: case-specific, criteria-only rubric score.
# Secondary endpoints: hierarchical FActScore, UniEval, scispaCy entity-surface
# overlap, ROUGE-1, and BERTScore.

# %%
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import re
import subprocess
import textwrap
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

try:
    from IPython.display import display
except ImportError:
    def display(value: Any) -> None:
        print(value.to_string(index=False) if isinstance(value, pd.DataFrame) else value)


R3_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = R3_DIR.parents[1]
RESULTS_ROOT = PROJECT_ROOT / "downstream" / "summarization" / "output" / "metrics" / "results"
EVALUATOR_ROOT = RESULTS_ROOT / "R3_mdt_documentation_evaluator"
TABLES_DIR = R3_DIR / "tables"
FIGURES_DIR = R3_DIR / "figures"
LOGS_DIR = R3_DIR / "logs"

INPUTS_PATH = EVALUATOR_ROOT / "tables" / "r3_evaluator_inputs.jsonl"
RUBRICS_PATH = EVALUATOR_ROOT / "rubrics" / "case_rubrics.jsonl"
EVALUATIONS_PATH = EVALUATOR_ROOT / "evaluations" / "r3_rubric_evaluations.jsonl"
VALIDATION_ERRORS_PATH = EVALUATOR_ROOT / "logs" / "batch_validation_errors.jsonl"
NLG_PATH = RESULTS_ROOT / "nlg" / "nlg_eval_all_models_per_sample.csv"
UNIEVAL_PATH = RESULTS_ROOT / "unieval" / "unieval_all_models_per_sample.csv"
SCISPACY_PATH = RESULTS_ROOT / "scispacy_entity_f1" / "scispacy_entity_f1_all_models_per_sample.csv"
FACTSCORE_PATH = RESULTS_ROOT / "hierarchical_factscore" / "hierarchical_factscore_field_results.csv"

RANDOM_SEED = 42
BOOTSTRAP_RESAMPLES = 10_000
STRICT_COVERAGE = False
SECTION_ORDER = ["decisions_and_plan", "final_conclusion"]

DIMENSIONS = [
    "decision_completeness",
    "source_fidelity",
    "clinical_actionability",
    "uncertainty_and_contingency_preservation",
    "conciseness_and_structure",
]
DIMENSION_LABELS = {
    "decision_completeness": "Decision\ncompleteness",
    "source_fidelity": "Source\nfidelity",
    "clinical_actionability": "Clinical\nactionability",
    "uncertainty_and_contingency_preservation": "Uncertainty &\ncontingency",
    "conciseness_and_structure": "Conciseness &\nstructure",
}

CATEGORY_ORDER = [
    "diagnostic_consensus",
    "treatment_or_procedure",
    "investigation_plan",
    "monitoring_and_surveillance",
    "follow_up",
    "referral_and_coordination",
    "supportive_care",
    "uncertainty_and_contingency",
]
CATEGORY_LABELS = {
    "diagnostic_consensus": "Diagnostic\nconsensus",
    "treatment_or_procedure": "Treatment /\nprocedure",
    "investigation_plan": "Investigation",
    "monitoring_and_surveillance": "Monitoring /\nsurveillance",
    "follow_up": "Follow-up",
    "referral_and_coordination": "Referral /\ncoordination",
    "supportive_care": "Supportive\ncare",
    "uncertainty_and_contingency": "Uncertainty /\ncontingency",
}

ERROR_TYPE_ORDER = [
    "critical_omission",
    "important_omission",
    "minor_omission",
    "unsupported_addition",
    "contradiction",
    "uncertainty_distortion",
    "unsafe_recommendation",
    "overgeneralisation",
]
ERROR_LABELS = {
    "critical_omission": "Critical omission",
    "important_omission": "Important omission",
    "minor_omission": "Minor omission",
    "unsupported_addition": "Unsupported addition",
    "contradiction": "Contradiction",
    "uncertainty_distortion": "Uncertainty distortion",
    "unsafe_recommendation": "Unsafe recommendation",
    "overgeneralisation": "Overgeneralisation",
}

FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
    "Medical LLM": "#009E73",
    "Other": "#6B6B6B",
}

MODEL_SHORT_NAMES = {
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

PALETTE = {
    "ink": "#262626",
    "grey": "#7A7A7A",
    "light_grey": "#E7E7E7",
    "blue": "#0072B2",
    "blue_light": "#9ECAE1",
    "orange": "#E69F00",
    "orange_light": "#F3C969",
    "pink": "#CC79A7",
    "olive": "#8A9A35",
}

for directory in (R3_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ## Context and methods
#
# The analysis grain is `case_id x model x section`. Missing upstream results are
# retained as missing and reported in the QC tables. Because the user requested
# analysis of currently available outputs, incomplete coverage is a warning rather
# than a fatal error (`STRICT_COVERAGE=False`).

# %%
def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(item)
    return rows


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield item


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:8]
    return (RANDOM_SEED + int(digest, 16)) % (2**32 - 1)


BOOTSTRAP_COUNT_CACHE: dict[tuple[str, ...], np.ndarray] = {}


def bootstrap_case_counts(case_ids: Iterable[Any]) -> np.ndarray:
    key = tuple(str(value) for value in case_ids)
    if key not in BOOTSTRAP_COUNT_CACHE:
        if not key:
            return np.empty((BOOTSTRAP_RESAMPLES, 0), dtype=np.uint16)
        digest = hashlib.sha256("\n".join(key).encode("utf-8")).hexdigest()[:16]
        rng = np.random.default_rng(stable_seed(f"case-bootstrap:{digest}"))
        BOOTSTRAP_COUNT_CACHE[key] = rng.multinomial(
            len(key),
            np.full(len(key), 1.0 / len(key)),
            size=BOOTSTRAP_RESAMPLES,
        ).astype(np.uint16)
    return BOOTSTRAP_COUNT_CACHE[key]


def bootstrap_mean_ci(
    values: Iterable[float],
    label: str,
    case_ids: Iterable[Any] | None = None,
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    if case_ids is None:
        finite = np.isfinite(array)
        array = array[finite]
        ids = [f"{label}:{index}" for index in range(array.size)]
    else:
        ids_all = list(case_ids)
        if len(ids_all) != len(array):
            raise ValueError("case_ids and values must have identical lengths")
        finite = np.isfinite(array)
        array = array[finite]
        ids = [ids_all[index] for index in np.flatnonzero(finite)]
    if array.size == 0:
        return math.nan, math.nan
    if array.size == 1:
        return float(array[0]), float(array[0])
    counts = bootstrap_case_counts(ids)
    estimates = counts @ array / array.size
    return tuple(float(value) for value in np.percentile(estimates, [2.5, 97.5]))


def bootstrap_ratio_ci(
    numerators: np.ndarray,
    denominators: np.ndarray,
    label: str,
    case_ids: Iterable[Any] | None = None,
) -> tuple[float, float]:
    valid = np.isfinite(numerators) & np.isfinite(denominators)
    if case_ids is None:
        ids = [f"{label}:{index}" for index in np.flatnonzero(valid)]
    else:
        ids_all = list(case_ids)
        if len(ids_all) != len(numerators):
            raise ValueError("case_ids and ratio arrays must have identical lengths")
        ids = [ids_all[index] for index in np.flatnonzero(valid)]
    numerators = numerators[valid].astype(float)
    denominators = denominators[valid].astype(float)
    if numerators.size == 0:
        return math.nan, math.nan
    counts = bootstrap_case_counts(ids)
    numerator_boot = counts @ numerators
    denominator_boot = counts @ denominators
    estimates = np.divide(
        numerator_boot,
        denominator_boot,
        out=np.full_like(numerator_boot, np.nan, dtype=float),
        where=denominator_boot > 0,
    )
    return tuple(float(value) for value in np.nanpercentile(estimates, [2.5, 97.5]))


def infer_model_family(model_name: str) -> str:
    name = model_name.lower()
    if any(token in name for token in ("huatuo", "hulu-med", "lingshu", "medical-mllm")):
        return "Medical LVLM"
    if any(token in name for token in ("gpt", "claude", "gemini")):
        return "Closed-source general"
    if any(token in name for token in ("medical-llm", "meditron", "medalpaca")):
        return "Medical LLM"
    if any(token in name for token in ("qwen", "llama", "internvl")):
        return "Open-source general"
    return "Other"


def short_model_name(model_name: str) -> str:
    return MODEL_SHORT_NAMES.get(model_name, model_name.split("/")[-1].replace("_", " "))


def criterion_applies(criterion: dict[str, Any], section: str) -> bool:
    target = normalize_text(criterion.get("target_section") or "both").lower()
    return target in {"both", section}


NEGATIVE_OMISSION_PATTERN = re.compile(
    r"\b(?:omission|omit|omits|omitted|fails? to (?:include|state|mention|document)|missing)\b",
    re.IGNORECASE,
)


def map_positive_category(criterion: dict[str, Any]) -> str:
    raw = normalize_text(criterion.get("category")).lower()
    text = normalize_text(criterion.get("criterion_text")).lower()
    direct = {
        "diagnostic_consensus": "diagnostic_consensus",
        "disease_status_or_staging": "diagnostic_consensus",
        "treatment_plan": "treatment_or_procedure",
        "investigation_plan": "investigation_plan",
        "referral_or_specialist_action": "referral_and_coordination",
        "supportive_or_rehabilitation_plan": "supportive_care",
        "uncertainty_or_contingency": "uncertainty_and_contingency",
        "source_limitation_or_not_reported": "uncertainty_and_contingency",
    }
    if raw in direct:
        return direct[raw]
    if raw == "follow_up_or_surveillance":
        if re.search(r"\bfollow[- ]?up\b|\bclinic\b|\breview\b|\bappointment\b", text):
            return "follow_up"
        return "monitoring_and_surveillance"
    if raw == "patient_specific_constraint":
        if re.search(r"\bfollow[- ]?up\b|\bsurveillance\b|\bmonitor", text):
            return "follow_up" if "follow" in text else "monitoring_and_surveillance"
        if re.search(r"\btreat|\btherap|\bprocedure|\bsurgery|\bmedication|\bdose\b", text):
            return "treatment_or_procedure"
        return "uncertainty_and_contingency"
    # Ten legacy "other" positive criteria are mapped deterministically from text.
    if re.search(r"\bdiagnos|\bstag|\bstatus\b", text):
        return "diagnostic_consensus"
    if re.search(r"\btreat|\btherap|\bprocedure|\bsurgery|\bmedication|\bdose\b", text):
        return "treatment_or_procedure"
    if re.search(r"\binvestig|\btest|\bimaging|\bbiopsy|\blaboratory\b", text):
        return "investigation_plan"
    if re.search(r"\bfollow[- ]?up\b|\breview\b", text):
        return "follow_up"
    if re.search(r"\bmonitor|\bsurveillance\b", text):
        return "monitoring_and_surveillance"
    return "supportive_care"


def map_negative_error_type(criterion: dict[str, Any]) -> str:
    raw = normalize_text(criterion.get("category")).lower()
    text = normalize_text(criterion.get("criterion_text")).lower()
    direct = {
        "unsupported_diagnosis_or_stage": "unsupported_addition",
        "unsupported_treatment": "unsupported_addition",
        "unsupported_investigation_or_follow_up": "unsupported_addition",
        "contradicted_decision": "contradiction",
        "uncertainty_overstatement": "uncertainty_distortion",
        "unsafe_or_potentially_harmful_recommendation": "unsafe_recommendation",
        "overgeneralised_or_non_actionable_summary": "overgeneralisation",
        "source_limitation_or_not_reported": "unsupported_addition",
    }
    if raw in direct:
        return direct[raw]
    # Resolve six legacy nonstandard categories from criterion wording.
    if "unsupported" in text or "not reported" in text:
        return "unsupported_addition"
    if re.search(r"\bcontradict|\bmisrepresent|\binaccurate|\bmisstate|\bdeny\b", text):
        return "contradiction"
    return "overgeneralisation"


def section_candidate_reference(row: pd.Series, section: str) -> tuple[str, str]:
    if section == "decisions_and_plan":
        return (
            normalize_text(row["candidate_decisions_and_plan"]),
            normalize_text(row["reference_decisions_and_plan"]),
        )
    return (
        normalize_text(row["candidate_final_conclusion"]),
        normalize_text(row["reference_final_conclusion"]),
    )


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "svg.fonttype": "none",
        "svg.hashsalt": "mdtbench-r3",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def clean_axes(ax: plt.Axes, axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=axis, color="#E7E7E7", linewidth=0.5, zorder=0)


def save_svg(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


configure_matplotlib()


# %% [markdown]
# ## Data loading and quality checks

# %%
required_paths = [
    INPUTS_PATH,
    RUBRICS_PATH,
    EVALUATIONS_PATH,
    NLG_PATH,
    UNIEVAL_PATH,
    SCISPACY_PATH,
    FACTSCORE_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
if missing_paths:
    raise FileNotFoundError("Missing required current-result files:\n" + "\n".join(missing_paths))

input_rows = read_jsonl(INPUTS_PATH)
inputs = pd.DataFrame(input_rows)
rubric_rows = read_jsonl(RUBRICS_PATH)
rubrics_by_case = {str(row["case_id"]): row.get("rubric", row) for row in rubric_rows}

required_input_columns = {
    "case_id",
    "model_name",
    "candidate_decisions_and_plan",
    "candidate_final_conclusion",
    "reference_decisions_and_plan",
    "reference_final_conclusion",
}
missing_columns = required_input_columns - set(inputs.columns)
if missing_columns:
    raise ValueError(f"Evaluator input is missing columns: {sorted(missing_columns)}")
if inputs.duplicated(["case_id", "model_name"]).any():
    raise ValueError("Duplicate case_id-model_name rows in evaluator inputs")
if len(rubrics_by_case) != len(rubric_rows):
    raise ValueError("Duplicate case_id rows in case rubrics")

input_key_set = set(zip(inputs["case_id"], inputs["model_name"]))
criterion_rows: list[dict[str, Any]] = []
dimension_rows: list[dict[str, Any]] = []
evaluation_keys: list[tuple[str, str]] = []
evaluation_schema_errors: list[dict[str, Any]] = []

for row in iter_jsonl(EVALUATIONS_PATH):
    case_id = str(row.get("case_id", ""))
    model_name = str(row.get("model_name", ""))
    key = (case_id, model_name)
    evaluation_keys.append(key)
    rubric = row.get("rubric") or rubrics_by_case.get(case_id, {})
    for section, evaluation_key in [
        ("decisions_and_plan", "evaluation_decisions_and_plan"),
        ("final_conclusion", "evaluation_final_conclusion"),
    ]:
        evaluation = row.get(evaluation_key) or {}
        criterion_evaluation = evaluation.get("criterion_evaluation") or {}
        positive_results = {
            str(item.get("criterion_id")): item
            for item in criterion_evaluation.get("positive_results", [])
            if isinstance(item, dict)
        }
        negative_results = {
            str(item.get("criterion_id")): item
            for item in criterion_evaluation.get("negative_results", [])
            if isinstance(item, dict)
        }
        expected_positive = {
            str(item.get("criterion_id")): item
            for item in rubric.get("positive_criteria", [])
            if isinstance(item, dict) and criterion_applies(item, section)
        }
        expected_negative = {
            str(item.get("criterion_id")): item
            for item in rubric.get("negative_criteria", [])
            if isinstance(item, dict) and criterion_applies(item, section)
        }
        errors: list[str] = []
        if set(positive_results) != set(expected_positive):
            errors.append("positive criterion IDs mismatch")
        if set(negative_results) != set(expected_negative):
            errors.append("negative criterion IDs mismatch")
        dimensions = evaluation.get("dimension_scores") or {}
        if set(dimensions) != set(DIMENSIONS):
            errors.append("dimension keys mismatch")
        elif any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= float(value) <= 1
            for value in dimensions.values()
        ):
            errors.append("dimension value outside [0,1]")
        if errors:
            evaluation_schema_errors.append({
                "case_id": case_id,
                "model": model_name,
                "section": section,
                "errors": " | ".join(errors),
            })
            continue

        for dimension, value in dimensions.items():
            dimension_rows.append({
                "case_id": case_id,
                "model": model_name,
                "section": section,
                "dimension": dimension,
                "score": float(value),
            })

        for criterion_id, criterion in expected_positive.items():
            result = positive_results[criterion_id]
            if not isinstance(result.get("satisfied"), bool):
                evaluation_schema_errors.append({
                    "case_id": case_id,
                    "model": model_name,
                    "section": section,
                    "errors": f"{criterion_id} satisfied is not Boolean",
                })
                continue
            satisfied = bool(result["satisfied"])
            importance = normalize_text(criterion.get("importance")).lower()
            weight_signed = float(criterion.get("weight", 0) or 0)
            if weight_signed <= 0:
                raise ValueError(f"Non-positive positive-criterion weight: {case_id} {criterion_id}")
            criterion_rows.append({
                "case_id": case_id,
                "model": model_name,
                "section": section,
                "criterion_id": criterion_id,
                "polarity": "positive",
                "weight": weight_signed,
                "rubric_weight_signed": weight_signed,
                "importance": importance,
                "category": normalize_text(criterion.get("category")),
                "analysis_category": map_positive_category(criterion),
                "dimension": "",
                "satisfied": satisfied,
                "violated": pd.NA,
                "evidence_in_candidate": normalize_text(result.get("evidence_in_candidate")),
                "reason": normalize_text(result.get("reason")),
                "confidence": normalize_text(result.get("confidence")),
                "criterion_text": normalize_text(criterion.get("criterion_text")),
                "error_type": "" if satisfied else f"{importance}_omission",
                "negative_omission_qc_flag": False,
            })

        for criterion_id, criterion in expected_negative.items():
            result = negative_results[criterion_id]
            if not isinstance(result.get("violated"), bool):
                evaluation_schema_errors.append({
                    "case_id": case_id,
                    "model": model_name,
                    "section": section,
                    "errors": f"{criterion_id} violated is not Boolean",
                })
                continue
            violated = bool(result["violated"])
            weight_signed = float(criterion.get("weight", 0) or 0)
            if weight_signed >= 0:
                raise ValueError(f"Non-negative negative-criterion weight: {case_id} {criterion_id}")
            criterion_text = normalize_text(criterion.get("criterion_text"))
            mapped_error = map_negative_error_type(criterion)
            criterion_rows.append({
                "case_id": case_id,
                "model": model_name,
                "section": section,
                "criterion_id": criterion_id,
                "polarity": "negative",
                "weight": abs(weight_signed),
                "rubric_weight_signed": weight_signed,
                "importance": normalize_text(criterion.get("importance")).lower(),
                "category": normalize_text(criterion.get("category")),
                "analysis_category": "",
                "dimension": "",
                "satisfied": pd.NA,
                "violated": violated,
                "evidence_in_candidate": normalize_text(result.get("evidence_in_candidate")),
                "reason": normalize_text(result.get("reason")),
                "confidence": normalize_text(result.get("confidence")),
                "criterion_text": criterion_text,
                "error_type": mapped_error if violated else "",
                "negative_omission_qc_flag": bool(NEGATIVE_OMISSION_PATTERN.search(criterion_text)),
            })

if len(evaluation_keys) != len(set(evaluation_keys)):
    raise ValueError("Duplicate case_id-model rows in validated evaluator results")
if evaluation_schema_errors:
    pd.DataFrame(evaluation_schema_errors).to_csv(
        LOGS_DIR / "evaluation_schema_errors.csv", index=False
    )
    raise ValueError(
        f"{len(evaluation_schema_errors)} validated evaluation sections failed schema checks; "
        f"see {LOGS_DIR / 'evaluation_schema_errors.csv'}"
    )

criterion_level = pd.DataFrame(criterion_rows)
dimensions_long = pd.DataFrame(dimension_rows)
if criterion_level.empty:
    raise RuntimeError("No validated criterion-level results were constructed")

coverage_rows = []
input_counts = inputs.groupby("model_name").size()
evaluation_counts = pd.Series(Counter(model for _, model in evaluation_keys))
for model in sorted(input_counts.index):
    n_expected = int(input_counts.get(model, 0))
    n_evaluated = int(evaluation_counts.get(model, 0))
    coverage_rows.append({
        "model": model,
        "model_family": infer_model_family(model),
        "expected_case_model_rows": n_expected,
        "evaluated_case_model_rows": n_evaluated,
        "missing_case_model_rows": n_expected - n_evaluated,
        "coverage_rate": n_evaluated / n_expected if n_expected else math.nan,
    })
coverage = pd.DataFrame(coverage_rows)
if STRICT_COVERAGE and coverage["missing_case_model_rows"].sum() > 0:
    raise ValueError("Incomplete evaluator coverage under STRICT_COVERAGE=True")

criterion_level.to_csv(TABLES_DIR / "r3_criterion_level.csv", index=False)
coverage.to_csv(TABLES_DIR / "r3_evaluator_coverage.csv", index=False)


# %% [markdown]
# ## Rubric, dimension, category, and failure-profile calculations

# %%
def build_section_rubric_metrics(criterion_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["case_id", "model", "section"]
    positive = criterion_df[criterion_df["polarity"] == "positive"].copy()
    negative = criterion_df[criterion_df["polarity"] == "negative"].copy()
    positive["earned_weight"] = positive["weight"] * positive["satisfied"].astype(bool).astype(float)
    positive["omitted_weight"] = positive["weight"] * (~positive["satisfied"].astype(bool)).astype(float)
    negative["penalty_weight"] = negative["weight"] * negative["violated"].astype(bool).astype(float)
    pos = positive.groupby(keys, as_index=False).agg(
        positive_weight_total=("weight", "sum"),
        positive_weight_earned=("earned_weight", "sum"),
        positive_weight_omitted=("omitted_weight", "sum"),
        positive_criteria_n=("criterion_id", "size"),
    )
    neg = negative.groupby(keys, as_index=False).agg(
        negative_penalty_weight=("penalty_weight", "sum"),
        negative_criteria_n=("criterion_id", "size"),
    )
    result = pos.merge(neg, on=keys, how="left")
    result["negative_penalty_weight"] = result["negative_penalty_weight"].fillna(0.0)
    result["negative_criteria_n"] = result["negative_criteria_n"].fillna(0).astype(int)
    result["rubric_raw_score"] = (
        result["positive_weight_earned"] - result["negative_penalty_weight"]
    ) / result["positive_weight_total"]
    result["rubric_score"] = result["rubric_raw_score"].clip(0, 1)
    result["omission_burden"] = (
        100 * result["positive_weight_omitted"] / result["positive_weight_total"]
    )
    result["commission_burden"] = (
        100 * result["negative_penalty_weight"] / result["positive_weight_total"]
    )
    return result


section_rubric = build_section_rubric_metrics(criterion_level)

dimension_wide = (
    dimensions_long.pivot_table(
        index=["case_id", "model", "section"],
        columns="dimension",
        values="score",
        aggfunc="first",
    )
    .reset_index()
)
section_rubric = section_rubric.merge(
    dimension_wide, on=["case_id", "model", "section"], how="left", validate="one_to_one"
)

case_rubric = section_rubric.groupby(["case_id", "model"], as_index=False).agg(
    positive_weight_total=("positive_weight_total", "sum"),
    positive_weight_earned=("positive_weight_earned", "sum"),
    positive_weight_omitted=("positive_weight_omitted", "sum"),
    negative_penalty_weight=("negative_penalty_weight", "sum"),
    rubric_sections=("section", "nunique"),
)
case_rubric["overall_rubric_raw"] = (
    case_rubric["positive_weight_earned"] - case_rubric["negative_penalty_weight"]
) / case_rubric["positive_weight_total"]
case_rubric["overall_rubric"] = case_rubric["overall_rubric_raw"].clip(0, 1)
case_rubric["omission_burden"] = (
    100 * case_rubric["positive_weight_omitted"] / case_rubric["positive_weight_total"]
)
case_rubric["commission_burden"] = (
    100 * case_rubric["negative_penalty_weight"] / case_rubric["positive_weight_total"]
)
case_rubric["total_error_burden"] = (
    case_rubric["omission_burden"] + case_rubric["commission_burden"]
)
case_rubric["omission_share"] = np.divide(
    case_rubric["omission_burden"],
    case_rubric["total_error_burden"],
    out=np.full(len(case_rubric), np.nan),
    where=case_rubric["total_error_burden"].to_numpy(float) > 0,
)

section_scores_wide = section_rubric.pivot(
    index=["case_id", "model"], columns="section", values="rubric_score"
).reset_index()
section_scores_wide = section_scores_wide.rename(columns={
    "decisions_and_plan": "decisions_rubric",
    "final_conclusion": "final_rubric",
})
case_rubric = case_rubric.merge(
    section_scores_wide, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_rubric["section_difference"] = (
    case_rubric["final_rubric"] - case_rubric["decisions_rubric"]
)

dimension_case = dimensions_long.groupby(
    ["case_id", "model", "dimension"], as_index=False
)["score"].mean()
dimension_case_wide = dimension_case.pivot(
    index=["case_id", "model"], columns="dimension", values="score"
).reset_index()
dimension_case_wide["completeness_fidelity_gap"] = (
    dimension_case_wide["source_fidelity"]
    - dimension_case_wide["decision_completeness"]
)
dimension_case_wide["fidelity_uncertainty_gap"] = (
    dimension_case_wide["source_fidelity"]
    - dimension_case_wide["uncertainty_and_contingency_preservation"]
)
case_rubric = case_rubric.merge(
    dimension_case_wide, on=["case_id", "model"], how="left", validate="one_to_one"
)


def build_category_summary(criterion_df: pd.DataFrame) -> pd.DataFrame:
    positive = criterion_df[criterion_df["polarity"] == "positive"].copy()
    positive["satisfied_numeric"] = positive["satisfied"].astype(bool).astype(float)
    positive["earned_weight"] = positive["weight"] * positive["satisfied_numeric"]
    rows: list[dict[str, Any]] = []
    for (model, category), group in positive.groupby(["model", "analysis_category"]):
        case_parts = group.groupby("case_id", as_index=False).agg(
            numerator=("earned_weight", "sum"),
            denominator=("weight", "sum"),
        )
        model_case_ids = sorted(
            criterion_df.loc[criterion_df["model"] == model, "case_id"].unique()
        )
        case_parts = (
            case_parts.set_index("case_id")
            .reindex(model_case_ids, fill_value=0)
            .reset_index()
        )
        ci_low, ci_high = bootstrap_ratio_ci(
            case_parts["numerator"].to_numpy(float),
            case_parts["denominator"].to_numpy(float),
            f"category:{model}:{category}",
            case_parts["case_id"],
        )
        critical = group[group["importance"] == "critical"]
        important = group[group["importance"] == "important"]
        rows.append({
            "model": model,
            "category": category,
            "applicable_cases": int(group["case_id"].nunique()),
            "applicable_criteria": int(len(group)),
            "positive_weight_total": float(group["weight"].sum()),
            "weighted_satisfaction": float(group["earned_weight"].sum() / group["weight"].sum()),
            "unweighted_satisfaction": float(group["satisfied_numeric"].mean()),
            "critical_satisfaction": float(critical["satisfied_numeric"].mean()) if len(critical) else math.nan,
            "important_satisfaction": float(important["satisfied_numeric"].mean()) if len(important) else math.nan,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "low_support": bool(group["case_id"].nunique() < 10 or len(group) < 20),
        })
    return pd.DataFrame(rows)


category_summary = build_category_summary(criterion_level)
category_summary.to_csv(TABLES_DIR / "r3_category_summary.csv", index=False)


def build_error_profile(
    criterion_df: pd.DataFrame,
    case_totals: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = criterion_df.copy()
    positive_error = (
        (work["polarity"] == "positive")
        & work["satisfied"].map(lambda value: value is False)
    )
    negative_error = (
        (work["polarity"] == "negative")
        & work["violated"].map(lambda value: value is True)
    )
    errors = work[positive_error | negative_error].copy()
    opportunities = work.copy()
    # Every positive criterion has an omission opportunity even when satisfied.
    positive_mask = opportunities["polarity"] == "positive"
    opportunities.loc[positive_mask, "error_type"] = (
        opportunities.loc[positive_mask, "importance"].astype(str) + "_omission"
    )
    negative_mask = opportunities["polarity"] == "negative"
    opportunities.loc[negative_mask, "error_type"] = opportunities.loc[negative_mask].apply(
        lambda row: map_negative_error_type({
            "category": row["category"],
            "criterion_text": row["criterion_text"],
        }),
        axis=1,
    )

    errors = errors.merge(
        case_totals[["case_id", "model", "positive_weight_total"]],
        on=["case_id", "model"],
        how="left",
        validate="many_to_one",
    )
    errors["burden_contribution"] = (
        100 * errors["weight"] / errors["positive_weight_total"]
    )
    per_case = (
        errors.groupby(["case_id", "model", "error_type"], as_index=False)
        .agg(
            error_count=("criterion_id", "size"),
            weighted_error_burden_per_100=("burden_contribution", "sum"),
        )
    )

    # Explicit expansion avoids treating absent error types as missing.
    expanded_rows = []
    lookup = per_case.set_index(["case_id", "model", "error_type"])
    for case_id, model in case_totals[["case_id", "model"]].itertuples(index=False):
        for error_type in ERROR_TYPE_ORDER:
            if (case_id, model, error_type) in lookup.index:
                source = lookup.loc[(case_id, model, error_type)]
                expanded_rows.append({
                    "case_id": case_id,
                    "model": model,
                    "error_type": error_type,
                    "error_count": int(source["error_count"]),
                    "weighted_error_burden_per_100": float(source["weighted_error_burden_per_100"]),
                })
            else:
                expanded_rows.append({
                    "case_id": case_id,
                    "model": model,
                    "error_type": error_type,
                    "error_count": 0,
                    "weighted_error_burden_per_100": 0.0,
                })
    per_case_complete = pd.DataFrame(expanded_rows)

    profile_rows = []
    opportunity_counts = opportunities.groupby(["model", "error_type"]).size().to_dict()
    error_counts = errors.groupby(["model", "error_type"]).size().to_dict()
    for (model, error_type), group in per_case_complete.groupby(["model", "error_type"]):
        values = group["weighted_error_burden_per_100"].to_numpy(float)
        ci_low, ci_high = bootstrap_mean_ci(
            values,
            f"error:{model}:{error_type}",
            group["case_id"],
        )
        opportunity_n = int(opportunity_counts.get((model, error_type), 0))
        count = int(error_counts.get((model, error_type), 0))
        profile_rows.append({
            "model": model,
            "error_type": error_type,
            "error_count": count,
            "weighted_error_burden_per_100": float(np.mean(values)),
            "opportunity_rate": count / opportunity_n if opportunity_n else math.nan,
            "opportunity_count": opportunity_n,
            "ci_low": ci_low,
            "ci_high": ci_high,
        })
    profile = pd.DataFrame(profile_rows)
    totals = profile.groupby("model")["weighted_error_burden_per_100"].transform("sum")
    profile["fraction_of_total_burden"] = np.divide(
        profile["weighted_error_burden_per_100"],
        totals,
        out=np.full(len(profile), np.nan),
        where=totals.to_numpy(float) > 0,
    )
    return per_case_complete, profile


error_per_case, error_profile = build_error_profile(criterion_level, case_rubric)
error_profile.to_csv(TABLES_DIR / "r3_error_profile.csv", index=False)


# %% [markdown]
# ## Merge available auxiliary metrics

# %%
base_section_rows = []
for row in inputs.itertuples(index=False):
    row_series = pd.Series(row._asdict())
    for section in SECTION_ORDER:
        candidate, reference = section_candidate_reference(row_series, section)
        base_section_rows.append({
            "case_id": row.case_id,
            "model": row.model_name,
            "section": section,
            "candidate_word_count": len(candidate.split()),
            "reference_word_count": len(reference.split()),
            "empty_output": not bool(candidate),
        })
sample_metrics = pd.DataFrame(base_section_rows)
sample_metrics = sample_metrics.merge(
    section_rubric.rename(columns={"model": "model"}),
    on=["case_id", "model", "section"],
    how="left",
    validate="one_to_one",
)

nlg = pd.read_csv(NLG_PATH, low_memory=False)
nlg = nlg.rename(columns={"model_name": "model", "field": "section"})
nlg_section = nlg[nlg["section"].isin(SECTION_ORDER)].copy()
nlg_keep = [
    "case_id", "model", "section", "status",
    "rouge1_p", "rouge1_r", "rouge1_f",
    "bertscore_p", "bertscore_r", "bertscore_f1",
]
nlg_section = nlg_section[nlg_keep].rename(columns={"status": "nlg_status"})
sample_metrics = sample_metrics.merge(
    nlg_section, on=["case_id", "model", "section"], how="left", validate="one_to_one"
)

unieval = pd.read_csv(UNIEVAL_PATH, low_memory=False)
unieval = unieval.rename(columns={"model_name": "model", "field": "section"})
unieval_keep = [
    "case_id", "model", "section", "status",
    "coherence", "consistency", "fluency", "relevance", "overall",
]
unieval = unieval[unieval_keep].rename(columns={
    "status": "unieval_status",
    "coherence": "unieval_coherence",
    "consistency": "unieval_consistency",
    "fluency": "unieval_fluency",
    "relevance": "unieval_relevance",
    "overall": "unieval_overall",
})
sample_metrics = sample_metrics.merge(
    unieval, on=["case_id", "model", "section"], how="left", validate="one_to_one"
)

factscore = pd.read_csv(FACTSCORE_PATH, low_memory=False)
factscore = factscore.rename(columns={"model_name": "model", "field": "section"})
factscore["n_supported_facts"] = (
    factscore["supported_by_case_report"]
    + factscore["supported_by_reference_summary_only"]
    + factscore["supported_by_discussion_only"]
)
factscore["n_unsupported_facts"] = factscore["not_reported_or_unsupported"]
factscore["n_contradicted_facts"] = factscore["contradicted_by_case_report"]
factscore["factscore_strict"] = factscore["hierarchical_factscore"]
factscore["unsupported_fact_rate"] = np.divide(
    factscore["n_unsupported_facts"] + factscore["n_contradicted_facts"],
    factscore["num_atomic_claims"],
    out=np.full(len(factscore), np.nan),
    where=factscore["num_atomic_claims"].to_numpy(float) > 0,
)
fact_keep = [
    "case_id", "model", "section", "status", "num_atomic_claims",
    "n_supported_facts", "n_unsupported_facts", "n_contradicted_facts",
    "factscore_strict", "unsupported_fact_rate", "primary_factscore",
    "unverifiable_or_too_vague",
]
factscore_section = factscore[fact_keep].rename(columns={
    "status": "factscore_status",
    "num_atomic_claims": "n_atomic_facts",
    "unverifiable_or_too_vague": "n_unverifiable_facts",
})
sample_metrics = sample_metrics.merge(
    factscore_section,
    on=["case_id", "model", "section"],
    how="left",
    validate="one_to_one",
)

scispacy_usecols = [
    "case_id", "model_name", "field", "tp", "fp", "fn", "precision", "recall", "f1",
    "hyp_entity_count", "ref_entity_count", "hyp_entities_json", "ref_entities_json",
    "entity_backend", "spacy_models", "match_mode", "include_noun_chunks", "drop_generic",
]
scispacy = pd.read_csv(SCISPACY_PATH, usecols=scispacy_usecols, low_memory=False)
scispacy = scispacy.rename(columns={
    "model_name": "model",
    "field": "section",
    "tp": "n_matched_concepts",
    "precision": "concept_precision",
    "recall": "concept_recall",
    "f1": "concept_f1",
    "hyp_entity_count": "n_candidate_concepts",
    "ref_entity_count": "n_reference_concepts",
})
scispacy_keep = [
    "case_id", "model", "section", "n_candidate_concepts",
    "n_reference_concepts", "n_matched_concepts",
    "concept_precision", "concept_recall", "concept_f1",
]
sample_metrics = sample_metrics.merge(
    scispacy[scispacy_keep],
    on=["case_id", "model", "section"],
    how="left",
    validate="one_to_one",
)

# Requested-but-unavailable section-level fields are explicit missing values.
for column in [
    "n_partial_facts",
    "factscore_soft",
    "rouge2_precision", "rouge2_recall", "rouge2_f1",
    "rougeL_precision", "rougeL_recall", "rougeL_f1",
    "over_length",
]:
    sample_metrics[column] = np.nan
sample_metrics = sample_metrics.rename(columns={
    "rouge1_p": "rouge1_precision",
    "rouge1_r": "rouge1_recall",
    "rouge1_f": "rouge1_f1",
    "bertscore_p": "bertscore_precision",
    "bertscore_r": "bertscore_recall",
})

sample_column_order = [
    "case_id", "model", "section",
    "rubric_raw_score", "rubric_score",
    *DIMENSIONS,
    "unieval_coherence", "unieval_consistency", "unieval_fluency",
    "unieval_relevance", "unieval_overall",
    "n_atomic_facts", "n_supported_facts", "n_partial_facts",
    "n_unsupported_facts", "n_contradicted_facts", "n_unverifiable_facts",
    "factscore_strict", "factscore_soft", "unsupported_fact_rate",
    "n_candidate_concepts", "n_reference_concepts", "n_matched_concepts",
    "concept_precision", "concept_recall", "concept_f1",
    "rouge1_precision", "rouge1_recall", "rouge1_f1",
    "rouge2_precision", "rouge2_recall", "rouge2_f1",
    "rougeL_precision", "rougeL_recall", "rougeL_f1",
    "bertscore_precision", "bertscore_recall", "bertscore_f1",
    "candidate_word_count", "reference_word_count",
    "empty_output", "over_length",
    "nlg_status", "unieval_status", "factscore_status",
]
sample_metrics[sample_column_order].to_csv(
    TABLES_DIR / "r3_sample_metrics.csv", index=False
)


def parse_entity_set(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    records = json.loads(str(value))
    output = set()
    for item in records:
        if isinstance(item, dict):
            output.add(json.dumps(item, ensure_ascii=False, sort_keys=True))
        else:
            output.add(json.dumps(item, ensure_ascii=False, sort_keys=True))
    return output


def entity_metrics(candidate: set[str], reference: set[str]) -> dict[str, float]:
    tp = len(candidate & reference)
    fp = len(candidate - reference)
    fn = len(reference - candidate)
    if not reference and not candidate:
        return {
            "overall_concept_precision": math.nan,
            "overall_concept_recall": math.nan,
            "overall_concept_f1": math.nan,
            "entity_tp": tp, "entity_fp": fp, "entity_fn": fn,
        }
    if not reference and candidate:
        return {
            "overall_concept_precision": 0.0,
            "overall_concept_recall": math.nan,
            "overall_concept_f1": math.nan,
            "entity_tp": tp, "entity_fp": fp, "entity_fn": fn,
        }
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "overall_concept_precision": precision,
        "overall_concept_recall": recall,
        "overall_concept_f1": f1,
        "entity_tp": tp, "entity_fp": fp, "entity_fn": fn,
    }


entity_case_rows = []
for (case_id, model), group in scispacy.groupby(["case_id", "model"]):
    candidate_union: set[str] = set()
    reference_union: set[str] = set()
    for row in group.itertuples(index=False):
        candidate_union |= parse_entity_set(row.hyp_entities_json)
        reference_union |= parse_entity_set(row.ref_entities_json)
    entity_case_rows.append({
        "case_id": case_id,
        "model": model,
        "entity_sections_available": int(group["section"].nunique()),
        **entity_metrics(candidate_union, reference_union),
    })
entity_case = pd.DataFrame(entity_case_rows)

fact_case_rows = []
for (case_id, model), group in factscore.groupby(["case_id", "model"]):
    n_atomic = float(group["num_atomic_claims"].sum())
    n_supported = float(group["n_supported_facts"].sum())
    n_unsupported = float(group["n_unsupported_facts"].sum())
    n_contradicted = float(group["n_contradicted_facts"].sum())
    complete = group["section"].nunique() == 2
    fact_case_rows.append({
        "case_id": case_id,
        "model": model,
        "factscore_sections_available": int(group["section"].nunique()),
        "n_atomic_facts_combined": n_atomic,
        "n_supported_facts_combined": n_supported,
        "n_unsupported_facts_combined": n_unsupported,
        "n_contradicted_facts_combined": n_contradicted,
        "overall_factscore": n_supported / n_atomic if complete and n_atomic > 0 else math.nan,
        "overall_unsupported_fact_rate": (
            (n_unsupported + n_contradicted) / n_atomic
            if complete and n_atomic > 0 else math.nan
        ),
    })
fact_case = pd.DataFrame(fact_case_rows)

unieval_case = (
    unieval[unieval["unieval_status"] == "ok"]
    .groupby(["case_id", "model"], as_index=False)
    .agg(
        unieval_sections_available=("section", "nunique"),
        overall_unieval=("unieval_overall", "mean"),
        overall_unieval_consistency=("unieval_consistency", "mean"),
        overall_unieval_relevance=("unieval_relevance", "mean"),
        overall_unieval_coherence=("unieval_coherence", "mean"),
        overall_unieval_fluency=("unieval_fluency", "mean"),
    )
)
for column in [
    "overall_unieval", "overall_unieval_consistency", "overall_unieval_relevance",
    "overall_unieval_coherence", "overall_unieval_fluency",
]:
    unieval_case.loc[unieval_case["unieval_sections_available"] != 2, column] = np.nan

nlg_combined = nlg[(nlg["section"] == "combined") & (nlg["status"] == "ok")].copy()
nlg_combined = nlg_combined.rename(columns={
    "rouge1_f": "overall_rouge1",
    "bertscore_f1": "overall_bertscore",
})
nlg_combined = nlg_combined[[
    "case_id", "model", "overall_rouge1", "overall_bertscore",
]]

case_model_base = inputs[["case_id", "model_name"]].rename(columns={"model_name": "model"})
case_model_scores = case_model_base.merge(
    case_rubric, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_model_scores = case_model_scores.merge(
    fact_case, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_model_scores = case_model_scores.merge(
    unieval_case, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_model_scores = case_model_scores.merge(
    entity_case, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_model_scores = case_model_scores.merge(
    nlg_combined, on=["case_id", "model"], how="left", validate="one_to_one"
)
case_model_scores["model_family"] = case_model_scores["model"].map(infer_model_family)

# ROUGE-2 and ROUGE-L were not computed by the current NLG output.
case_model_scores["overall_rouge2"] = np.nan
case_model_scores["overall_rougeL"] = np.nan

case_model_column_order = [
    "case_id", "model", "model_family",
    "overall_rubric", "overall_rubric_raw",
    "decisions_rubric", "final_rubric", "section_difference",
    *DIMENSIONS,
    "completeness_fidelity_gap", "fidelity_uncertainty_gap",
    "overall_factscore", "overall_unsupported_fact_rate",
    "overall_unieval", "overall_unieval_consistency", "overall_unieval_relevance",
    "overall_unieval_coherence", "overall_unieval_fluency",
    "overall_concept_precision", "overall_concept_recall", "overall_concept_f1",
    "overall_rouge1", "overall_rouge2", "overall_rougeL", "overall_bertscore",
    "omission_burden", "commission_burden", "total_error_burden", "omission_share",
    "rubric_sections", "factscore_sections_available", "unieval_sections_available",
    "entity_sections_available",
]
case_model_scores[case_model_column_order].to_csv(
    TABLES_DIR / "r3_case_model_scores.csv", index=False
)


# %% [markdown]
# ## Model summaries, paired comparisons, correlations, and divergence

# %%
SUMMARY_METRICS = [
    "overall_rubric", "decisions_rubric", "final_rubric", "section_difference",
    *DIMENSIONS,
    "completeness_fidelity_gap", "fidelity_uncertainty_gap",
    "overall_factscore", "overall_unsupported_fact_rate",
    "overall_unieval", "overall_unieval_consistency", "overall_unieval_relevance",
    "overall_unieval_coherence", "overall_unieval_fluency",
    "overall_concept_precision", "overall_concept_recall", "overall_concept_f1",
    "overall_rouge1", "overall_bertscore",
    "omission_burden", "commission_burden", "total_error_burden", "omission_share",
]


def summarize_models(case_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for model, group in case_df.groupby("model"):
        group = group.sort_values("case_id")
        for metric in metrics:
            raw_values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            valid = np.isfinite(raw_values)
            values = raw_values[valid]
            if values.size == 0:
                continue
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                f"summary:{model}:{metric}",
                group.loc[valid, "case_id"],
            )
            rows.append({
                "model": model,
                "model_family": infer_model_family(model),
                "metric": metric,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n_cases": int(values.size),
            })
    return pd.DataFrame(rows)


model_summary = summarize_models(case_model_scores, SUMMARY_METRICS)
model_summary.to_csv(TABLES_DIR / "r3_model_summary.csv", index=False)

overall_rows = model_summary[model_summary["metric"] == "overall_rubric"].sort_values(
    "mean", ascending=False
)
model_order = overall_rows["model"].tolist()
pd.DataFrame({
    "plot_order": np.arange(1, len(model_order) + 1),
    "model": model_order,
    "display_name": [short_model_name(model) for model in model_order],
    "model_family": [infer_model_family(model) for model in model_order],
}).to_csv(TABLES_DIR / "model_order_used.csv", index=False)


def pooled_sensitivity_table(
    criterion_df: pd.DataFrame,
    fact_df: pd.DataFrame,
    entity_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for model in model_order:
        model_criteria = criterion_df[criterion_df["model"] == model]
        pos = model_criteria[model_criteria["polarity"] == "positive"].copy()
        neg = model_criteria[model_criteria["polarity"] == "negative"].copy()
        pos_earned = float(
            (pos["weight"] * pos["satisfied"].astype(bool).astype(float)).sum()
        )
        pos_total = float(pos["weight"].sum())
        neg_penalty = float(
            (neg["weight"] * neg["violated"].astype(bool).astype(float)).sum()
        )
        model_fact = fact_df[
            (fact_df["model"] == model) & fact_df["overall_factscore"].notna()
        ]
        model_entity = entity_df[entity_df["model"] == model]
        tp = float(model_entity["entity_tp"].sum())
        fp = float(model_entity["entity_fp"].sum())
        fn = float(model_entity["entity_fn"].sum())
        p = tp / (tp + fp) if tp + fp else math.nan
        r = tp / (tp + fn) if tp + fn else math.nan
        rows.append({
            "model": model,
            "rubric_micro": np.clip((pos_earned - neg_penalty) / pos_total, 0, 1),
            "factscore_micro": (
                model_fact["n_supported_facts_combined"].sum()
                / model_fact["n_atomic_facts_combined"].sum()
                if len(model_fact) and model_fact["n_atomic_facts_combined"].sum() > 0
                else math.nan
            ),
            "entity_surface_micro_precision": p,
            "entity_surface_micro_recall": r,
            "entity_surface_micro_f1": (
                2 * p * r / (p + r)
                if np.isfinite(p) and np.isfinite(r) and p + r > 0 else math.nan
            ),
        })
    return pd.DataFrame(rows)


micro_sensitivity = pooled_sensitivity_table(criterion_level, fact_case, entity_case)
micro_sensitivity.to_csv(TABLES_DIR / "r3_micro_sensitivity.csv", index=False)

paired_rows = []
if len(model_order) >= 2:
    best_model, second_model = model_order[:2]
    paired = (
        case_model_scores[case_model_scores["model"] == best_model][["case_id", "overall_rubric"]]
        .rename(columns={"overall_rubric": "best"})
        .merge(
            case_model_scores[case_model_scores["model"] == second_model][["case_id", "overall_rubric"]]
            .rename(columns={"overall_rubric": "second"}),
            on="case_id",
            how="inner",
        )
        .dropna()
    )
    differences = paired["best"].to_numpy(float) - paired["second"].to_numpy(float)
    ci_low, ci_high = bootstrap_mean_ci(
        differences,
        f"paired:{best_model}:{second_model}",
        paired["case_id"],
    )
    paired_rows.append({
        "model_a": best_model,
        "model_b": second_model,
        "mean_difference_a_minus_b": float(np.mean(differences)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_paired_cases": int(len(differences)),
    })
paired_comparisons = pd.DataFrame(paired_rows)
paired_comparisons.to_csv(
    TABLES_DIR / "r3_paired_model_comparisons.csv", index=False
)


CORRELATION_PAIRS = [
    ("overall_factscore", "source_fidelity"),
    ("overall_factscore", "decision_completeness"),
    ("overall_factscore", "overall_rubric"),
    ("overall_unieval_consistency", "source_fidelity"),
    ("overall_unieval_relevance", "decision_completeness"),
    ("overall_unieval", "overall_rubric"),
    ("overall_concept_recall", "decision_completeness"),
    ("overall_concept_precision", "source_fidelity"),
    ("overall_concept_f1", "overall_rubric"),
    ("overall_bertscore", "overall_rubric"),
]


def cluster_bootstrap_spearman(
    data: pd.DataFrame,
    metric_x: str,
    metric_y: str,
) -> dict[str, Any]:
    sub = data[["case_id", metric_x, metric_y]].dropna().copy()
    if len(sub) < 3:
        return {
            "metric_x": metric_x, "metric_y": metric_y,
            "spearman_rho": math.nan, "ci_low": math.nan, "ci_high": math.nan,
            "n": len(sub), "n_cases": sub["case_id"].nunique(),
        }
    rho = float(spearmanr(sub[metric_x], sub[metric_y]).statistic)
    # Cluster bootstrap on full-sample rank transforms. Cases, not rows or
    # criteria, receive bootstrap multiplicities.
    sub["rank_x"] = rankdata(sub[metric_x].to_numpy(float), method="average")
    sub["rank_y"] = rankdata(sub[metric_y].to_numpy(float), method="average")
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
    rng = np.random.default_rng(stable_seed(f"correlation:{metric_x}:{metric_y}"))
    counts = rng.multinomial(
        n_cases, np.full(n_cases, 1.0 / n_cases), size=BOOTSTRAP_RESAMPLES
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
    return {
        "metric_x": metric_x,
        "metric_y": metric_y,
        "spearman_rho": rho,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": int(len(sub)),
        "n_cases": int(sub["case_id"].nunique()),
        "bootstrap_method": "case-cluster bootstrap on full-sample rank transforms",
    }


correlation_rows = [
    cluster_bootstrap_spearman(case_model_scores, x, y)
    for x, y in CORRELATION_PAIRS
]
metric_correlations = pd.DataFrame(correlation_rows)
metric_correlations.to_csv(
    TABLES_DIR / "r3_metric_correlations.csv", index=False
)


def build_divergence_cases(
    case_df: pd.DataFrame,
    criterion_df: pd.DataFrame,
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    definitions = [
        ("high_factscore_low_completeness", "overall_factscore", "decision_completeness"),
        ("high_unieval_low_rubric", "overall_unieval", "overall_rubric"),
        ("high_entity_recall_low_completeness", "overall_concept_recall", "decision_completeness"),
        ("high_bertscore_low_rubric", "overall_bertscore", "overall_rubric"),
    ]
    issue_lookup: dict[tuple[str, str], str] = {}
    issue_rows = criterion_df[
        (
            (criterion_df["polarity"] == "positive")
            & criterion_df["satisfied"].map(lambda value: value is False)
        )
        | (
            (criterion_df["polarity"] == "negative")
            & criterion_df["violated"].map(lambda value: value is True)
        )
    ]
    for key, group in issue_rows.groupby(["case_id", "model"]):
        issue_lookup[key] = json.dumps(
            group[["section", "criterion_id", "error_type", "criterion_text"]]
            .to_dict(orient="records"),
            ensure_ascii=False,
        )
    input_lookup = input_df.set_index(["case_id", "model_name"])
    rows = []
    for divergence_type, auxiliary, rubric_metric in definitions:
        eligible = case_df[["case_id", "model", auxiliary, rubric_metric]].dropna()
        if eligible.empty:
            continue
        high_cutoff = float(eligible[auxiliary].quantile(0.75))
        low_cutoff = float(eligible[rubric_metric].quantile(0.25))
        selected = eligible[
            (eligible[auxiliary] >= high_cutoff)
            & (eligible[rubric_metric] <= low_cutoff)
        ]
        for item in selected.itertuples(index=False):
            source = input_lookup.loc[(item.case_id, item.model)]
            candidate = (
                normalize_text(source["candidate_decisions_and_plan"])
                + "\n"
                + normalize_text(source["candidate_final_conclusion"])
            ).strip()
            reference = (
                normalize_text(source["reference_decisions_and_plan"])
                + "\n"
                + normalize_text(source["reference_final_conclusion"])
            ).strip()
            rows.append({
                "case_id": item.case_id,
                "model": item.model,
                "divergence_type": divergence_type,
                "auxiliary_metric": auxiliary,
                "auxiliary_value": getattr(item, auxiliary),
                "auxiliary_q75": high_cutoff,
                "rubric_dimension": rubric_metric,
                "rubric_value": getattr(item, rubric_metric),
                "rubric_q25": low_cutoff,
                "candidate": candidate,
                "reference": reference,
                "missed_or_violated_criteria": issue_lookup.get(
                    (item.case_id, item.model), "[]"
                ),
            })
    return pd.DataFrame(rows)


divergence_cases = build_divergence_cases(
    case_model_scores, criterion_level, inputs
)
divergence_cases.to_csv(TABLES_DIR / "r3_divergence_cases.csv", index=False)


# %% [markdown]
# ## Supplementary tables and reproducibility metadata

# %%
def formatted_estimate(summary: pd.DataFrame, model: str, metric: str) -> str:
    rows = summary[(summary["model"] == model) & (summary["metric"] == metric)]
    if rows.empty:
        return "NA"
    row = rows.iloc[0]
    return f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


supp1_rows = []
for model in model_order:
    supp1_rows.append({
        "Model": short_model_name(model),
        "Overall rubric": formatted_estimate(model_summary, model, "overall_rubric"),
        "Decisions rubric": formatted_estimate(model_summary, model, "decisions_rubric"),
        "Final-conclusion rubric": formatted_estimate(model_summary, model, "final_rubric"),
        "FActScore macro": formatted_estimate(model_summary, model, "overall_factscore"),
        "FActScore micro": (
            f"{micro_sensitivity.set_index('model').loc[model, 'factscore_micro']:.3f}"
            if model in set(micro_sensitivity["model"]) else "NA"
        ),
        "UniEval overall": formatted_estimate(model_summary, model, "overall_unieval"),
        "Entity-surface precision": formatted_estimate(
            model_summary, model, "overall_concept_precision"
        ),
        "Entity-surface recall": formatted_estimate(
            model_summary, model, "overall_concept_recall"
        ),
        "Entity-surface F1": formatted_estimate(
            model_summary, model, "overall_concept_f1"
        ),
        "ROUGE-1 F1": formatted_estimate(model_summary, model, "overall_rouge1"),
        "BERTScore F1": formatted_estimate(model_summary, model, "overall_bertscore"),
    })
supp1 = pd.DataFrame(supp1_rows)
supp1.to_csv(TABLES_DIR / "supp_table1_overall_model_metrics.csv", index=False)

supp2_rows = []
section_metric_pairs = [
    ("Rubric score", "rubric_score"),
    ("UniEval overall", "unieval_overall"),
    ("FActScore", "factscore_strict"),
    ("Entity-surface F1", "concept_f1"),
    ("ROUGE-1 F1", "rouge1_f1"),
    ("BERTScore F1", "bertscore_f1"),
]
for model in model_order:
    model_sections = sample_metrics[sample_metrics["model"] == model]
    for label, metric in section_metric_pairs:
        decisions = pd.to_numeric(
            model_sections.loc[
                model_sections["section"] == "decisions_and_plan", metric
            ],
            errors="coerce",
        )
        final = pd.to_numeric(
            model_sections.loc[
                model_sections["section"] == "final_conclusion", metric
            ],
            errors="coerce",
        )
        paired = (
            model_sections.pivot(index="case_id", columns="section", values=metric)
            .dropna()
        )
        differences = (
            paired["final_conclusion"] - paired["decisions_and_plan"]
            if set(SECTION_ORDER).issubset(paired.columns) else pd.Series(dtype=float)
        )
        ci_low, ci_high = bootstrap_mean_ci(
            differences,
            f"supp2:{model}:{metric}",
            differences.index,
        )
        supp2_rows.append({
            "Model": short_model_name(model),
            "Metric": label,
            "Decisions": float(decisions.mean()),
            "Final conclusion": float(final.mean()),
            "Final-minus-decisions": float(differences.mean()) if len(differences) else math.nan,
            "CI low": ci_low,
            "CI high": ci_high,
            "N paired": int(len(differences)),
        })
supp2 = pd.DataFrame(supp2_rows)
supp2.to_csv(TABLES_DIR / "supp_table2_section_specific_metrics.csv", index=False)

supp3 = error_profile.pivot(
    index="model", columns="error_type", values="opportunity_rate"
).reindex(model_order).reset_index()
supp3.to_csv(TABLES_DIR / "supp_table3_error_opportunities.csv", index=False)

available_outputs = {
    "primary_rubric": True,
    "direct_dimension_scores": True,
    "criterion_derived_dimension_scores": False,
    "hierarchical_factscore_strict": True,
    "factscore_soft_partial_credit": False,
    "unieval_section_scores": True,
    "unieval_direct_combined_record": False,
    "scispacy_entity_surface_scores": True,
    "umls_cui_concept_scores": False,
    "rouge1": True,
    "rouge2": False,
    "rougeL": False,
    "bertscore": True,
}

try:
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
except (subprocess.CalledProcessError, FileNotFoundError):
    git_commit = "unavailable"

scispacy_config_row = scispacy.iloc[0]
analysis_config = {
    "random_seed": RANDOM_SEED,
    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    "bootstrap_ci_method": "case-level percentile bootstrap",
    "correlation_bootstrap_method": "case-cluster bootstrap on full-sample rank transforms",
    "strict_coverage": STRICT_COVERAGE,
    "rubric_score_formula": "clip((positive_weight_earned - negative_penalty_weight) / positive_weight_total, 0, 1)",
    "overall_rubric_pooling": "pool criteria across decisions_and_plan and final_conclusion",
    "weight_mapping": {
        "positive": "stored positive weight",
        "negative": "absolute magnitude of stored negative weight",
    },
    "category_order": CATEGORY_ORDER,
    "dimension_order": DIMENSIONS,
    "negative_error_mapping": {
        "unsupported_diagnosis_or_stage": "unsupported_addition",
        "unsupported_treatment": "unsupported_addition",
        "unsupported_investigation_or_follow_up": "unsupported_addition",
        "contradicted_decision": "contradiction",
        "uncertainty_overstatement": "uncertainty_distortion",
        "unsafe_or_potentially_harmful_recommendation": "unsafe_recommendation",
        "overgeneralised_or_non_actionable_summary": "overgeneralisation",
    },
    "factscore_definition": (
        "strict support = Supported by case report + reference summary only + discussion only; "
        "partial support is unavailable"
    ),
    "unieval_case_combination": "arithmetic mean of the two available section scores; no direct combined-record UniEval was run",
    "scispacy_version": (
        importlib.metadata.version("scispacy")
        if importlib.util.find_spec("scispacy") else "not installed in analysis environment"
    ),
    "scispacy_model": str(scispacy_config_row["spacy_models"]),
    "scispacy_entity_backend": str(scispacy_config_row["entity_backend"]),
    "scispacy_match_mode": str(scispacy_config_row["match_mode"]),
    "umls_linker_settings": "not used; metric is entity-surface overlap",
    "unieval_checkpoint": "MingZhong/unieval-sum",
    "factscore_evaluator_and_prompt_version": "gpt-4o-mini; version not recorded in result rows",
    "rouge_package_version": (
        importlib.metadata.version("rouge-score")
        if importlib.util.find_spec("rouge_score") else "not installed in analysis environment"
    ),
    "rouge_stemming": True,
    "bertscore_package_version": (
        importlib.metadata.version("bert-score")
        if importlib.util.find_spec("bert_score") else "not installed in analysis environment"
    ),
    "bertscore_backbone_and_revision": "package default for lang=en; exact revision not recorded in result rows",
    "input_file_paths": [str(path) for path in required_paths],
    "input_file_hashes": {str(path): file_sha256(path) for path in required_paths},
    "available_outputs": available_outputs,
    "analysis_code_commit": git_commit,
    "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
}
with (R3_DIR / "analysis_config.json").open("w", encoding="utf-8") as handle:
    json.dump(analysis_config, handle, ensure_ascii=False, indent=2)
    handle.write("\n")


# %% [markdown]
# ## Figures

# %%
def summary_lookup(metric: str) -> pd.DataFrame:
    return (
        model_summary[model_summary["metric"] == metric]
        .set_index("model")
        .reindex(model_order)
        .reset_index()
    )


def plot_fig3a(path: Path) -> None:
    metrics = [
        ("overall_rubric", "Overall", "D", PALETTE["ink"], 0.0),
        ("decisions_rubric", "Decisions and plan", "o", PALETTE["blue"], -0.18),
        ("final_rubric", "Final conclusion", "^", PALETTE["orange"], 0.18),
    ]
    y = np.arange(len(model_order))
    fig, ax = plt.subplots(figsize=(7.7, max(4.2, 0.43 * len(model_order) + 1.0)))
    for metric, label, marker, color, offset in metrics:
        data = summary_lookup(metric)
        values = data["mean"].to_numpy(float)
        low = data["ci_low"].to_numpy(float)
        high = data["ci_high"].to_numpy(float)
        ax.errorbar(
            values,
            y + offset,
            xerr=np.vstack([values - low, high - values]),
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2.0,
            capthick=0.7,
            zorder=2,
        )
        ax.scatter(
            values,
            y + offset,
            marker=marker,
            s=36 if marker == "D" else 30,
            facecolor=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=label,
        )
    ax.set_yticks(y, [short_model_name(model) for model in model_order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Criteria-only rubric score")
    ax.set_ylabel("Model")
    clean_axes(ax, axis="x")
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Overall MDT documentation performance",
        x=0.12, y=0.99, ha="left", fontweight="bold", fontsize=9,
    )
    fig.text(
        0.12, 0.955,
        "Mean and 95% case-bootstrap CI; models ordered by pooled overall score",
        fontsize=7, color=PALETTE["grey"], ha="left", va="top",
    )
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.12, top=0.89)
    save_svg(fig, path)


def plot_heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    column_labels: list[str],
    title: str,
    subtitle: str,
    colorbar_label: str,
    path: Path,
    low_support: np.ndarray | None = None,
) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "nature_blue", ["#F4F4F4", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    )
    fig, ax = plt.subplots(
        figsize=(max(8.0, 1.05 * len(column_labels)), max(4.2, 0.42 * len(row_labels) + 1.0))
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(column_labels)), column_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if low_support is not None and low_support[i, j]:
                ax.add_patch(Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor="#E8E8E8", edgecolor="#8A8A8A",
                    linewidth=0.4, hatch="///", zorder=2,
                ))
            if np.isfinite(value):
                color = "white" if value >= 0.58 and not (
                    low_support is not None and low_support[i, j]
                ) else PALETTE["ink"]
                suffix = "*" if low_support is not None and low_support[i, j] else ""
                ax.text(j, i, f"{value:.2f}{suffix}", ha="center", va="center", fontsize=5.8, color=color, zorder=3)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.025)
    colorbar.set_label(colorbar_label)
    colorbar.outline.set_linewidth(0.6)
    ax.set_title(title, loc="left", fontweight="bold", pad=18)
    ax.text(
        0, 1.01, subtitle,
        transform=ax.transAxes, fontsize=7, color=PALETTE["grey"], va="bottom",
    )
    fig.subplots_adjust(left=0.22, bottom=0.18, right=0.93)
    save_svg(fig, path)


def plot_fig3b(path: Path) -> None:
    means = (
        case_model_scores.groupby("model")[DIMENSIONS]
        .mean()
        .reindex(model_order)
    )
    plot_heatmap(
        means.to_numpy(float),
        [short_model_name(model) for model in model_order],
        [DIMENSION_LABELS[dimension] for dimension in DIMENSIONS],
        "Clinical documentation dimensions",
        "Validated direct evaluator scores; fixed 0-1 colour scale",
        "Mean score",
        path,
    )


def plot_fig3c(path: Path) -> None:
    matrix_df = category_summary.pivot(
        index="model", columns="category", values="weighted_satisfaction"
    ).reindex(index=model_order, columns=CATEGORY_ORDER)
    support_df = category_summary.pivot(
        index="model", columns="category", values="applicable_criteria"
    ).reindex(index=model_order, columns=CATEGORY_ORDER)
    cases_df = category_summary.pivot(
        index="model", columns="category", values="applicable_cases"
    ).reindex(index=model_order, columns=CATEGORY_ORDER)
    low_support = (support_df.to_numpy(float) < 20) | (cases_df.to_numpy(float) < 10)
    rubric_support = (
        criterion_level[criterion_level["polarity"] == "positive"]
        .drop_duplicates(["case_id", "section", "criterion_id"])
        .groupby("analysis_category")
        .size()
        .reindex(CATEGORY_ORDER, fill_value=0)
    )
    cmap = LinearSegmentedColormap.from_list(
        "nature_blue", ["#F4F4F4", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    )
    fig = plt.figure(figsize=(10.0, max(5.2, 0.42 * len(model_order) + 1.8)))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 4.8], hspace=0.08)
    top = fig.add_subplot(grid[0])
    ax = fig.add_subplot(grid[1])
    x = np.arange(len(CATEGORY_ORDER))
    top.bar(x, rubric_support.to_numpy(), color=PALETTE["blue_light"], edgecolor=PALETTE["blue"], linewidth=0.5)
    top.set_ylabel("Criteria", fontsize=7)
    top.set_xticks([])
    clean_axes(top, axis="y")
    fig.suptitle(
        "Preservation of clinical content categories",
        x=0.10, y=0.99, ha="left", fontweight="bold", fontsize=9,
    )
    fig.text(
        0.10, 0.955,
        "Weighted positive-criterion satisfaction; * hatched cells have <10 cases or <20 criteria",
        fontsize=7, color=PALETTE["grey"], ha="left", va="top",
    )
    image = ax.imshow(
        matrix_df.to_numpy(float), cmap=cmap, vmin=0, vmax=1,
        aspect="auto", interpolation="nearest",
    )
    ax.set_xticks(x, [CATEGORY_LABELS[value] for value in CATEGORY_ORDER])
    ax.set_yticks(
        np.arange(len(model_order)),
        [short_model_name(model) for model in model_order],
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    matrix = matrix_df.to_numpy(float)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if low_support[i, j]:
                ax.add_patch(Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor="#E8E8E8", edgecolor="#8A8A8A",
                    linewidth=0.4, hatch="///", zorder=2,
                ))
            value = matrix[i, j]
            if np.isfinite(value):
                color = "white" if value >= 0.58 and not low_support[i, j] else PALETTE["ink"]
                ax.text(j, i, f"{value:.2f}{'*' if low_support[i, j] else ''}", ha="center", va="center", fontsize=5.5, color=color, zorder=3)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Weighted satisfaction")
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.20, bottom=0.16, right=0.93, top=0.88)
    save_svg(fig, path)


def plot_fig3d(path: Path) -> None:
    plot_profile = error_profile.copy()
    # The main specification combines unsafe recommendation and overgeneralisation.
    plot_profile["plot_error_type"] = plot_profile["error_type"].replace({
        "unsafe_recommendation": "unsafe_or_overgeneralisation",
        "overgeneralisation": "unsafe_or_overgeneralisation",
    })
    pivot = (
        plot_profile.groupby(["model", "plot_error_type"])["weighted_error_burden_per_100"]
        .sum()
        .unstack(fill_value=0)
        .reindex(model_order)
    )
    plot_order = [
        "critical_omission", "important_omission", "minor_omission",
        "unsupported_addition", "contradiction", "uncertainty_distortion",
        "unsafe_or_overgeneralisation",
    ]
    colors = {
        "critical_omission": "#174A75",
        "important_omission": "#4C78A8",
        "minor_omission": "#9ECAE1",
        "unsupported_addition": "#E69F00",
        "contradiction": "#D55E00",
        "uncertainty_distortion": "#CC79A7",
        "unsafe_or_overgeneralisation": "#8A9A35",
    }
    labels = {
        **ERROR_LABELS,
        "unsafe_or_overgeneralisation": "Unsafe / overgeneralised",
    }
    fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.43 * len(model_order) + 1.1)))
    left = np.zeros(len(model_order))
    y = np.arange(len(model_order))
    for error_type in plot_order:
        values = pivot.get(error_type, pd.Series(0, index=model_order)).to_numpy(float)
        ax.barh(
            y, values, left=left, color=colors[error_type],
            edgecolor="white", linewidth=0.45, height=0.68,
            label=labels[error_type], zorder=2,
        )
        left += values
    omission_share = case_model_scores.groupby("model")["omission_share"].mean().reindex(model_order)
    for i, (total, share) in enumerate(zip(left, omission_share)):
        if np.isfinite(total) and np.isfinite(share):
            ax.text(total + max(left.max() * 0.012, 0.15), i, f"{100*share:.0f}% omission", va="center", fontsize=6, color=PALETTE["grey"])
    ax.set_yticks(y, [short_model_name(model) for model in model_order])
    ax.invert_yaxis()
    ax.set_xlabel("Weighted error burden per 100 positive-weight points")
    ax.set_ylabel("Model")
    ax.set_xlim(0, left.max() * 1.22 if left.max() > 0 else 1)
    clean_axes(ax, axis="x")
    ax.legend(
        frameon=False, ncol=2, loc="lower right",
        bbox_to_anchor=(1.0, 1.005), borderaxespad=0,
    )
    ax.set_title("Weighted documentation failure profile", loc="left", fontweight="bold", pad=28)
    ax.text(
        0, 1.01,
        "Bar length represents total burden; bars are not normalised to 100%",
        transform=ax.transAxes, fontsize=7, color=PALETTE["grey"], va="bottom",
    )
    save_svg(fig, path)


def plot_extended_metric_heatmap(path: Path) -> None:
    metrics = [
        ("overall_rubric", "Rubric"),
        ("overall_factscore", "FActScore"),
        ("overall_unieval", "UniEval"),
        ("overall_concept_precision", "Entity P"),
        ("overall_concept_recall", "Entity R"),
        ("overall_concept_f1", "Entity F1"),
        ("overall_rouge1", "ROUGE-1"),
        ("overall_bertscore", "BERTScore"),
    ]
    raw = np.full((len(model_order), len(metrics)), np.nan)
    rank_color = np.full_like(raw, np.nan)
    for j, (metric, _) in enumerate(metrics):
        rows = summary_lookup(metric).set_index("model").reindex(model_order)
        raw[:, j] = rows["mean"].to_numpy(float)
        valid = np.isfinite(raw[:, j])
        if valid.sum() > 1:
            rank_color[valid, j] = (
                rankdata(raw[valid, j], method="average") - 1
            ) / (valid.sum() - 1)
        elif valid.sum() == 1:
            rank_color[valid, j] = 1.0
    cmap = LinearSegmentedColormap.from_list(
        "rank_blue", ["#F4F4F4", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    )
    fig, ax = plt.subplots(figsize=(9.2, max(4.5, 0.42 * len(model_order) + 1.1)))
    image = ax.imshow(rank_color, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)), [label for _, label in metrics])
    ax.set_yticks(np.arange(len(model_order)), [short_model_name(model) for model in model_order])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            if np.isfinite(raw[i, j]):
                color = "white" if rank_color[i, j] >= 0.58 else PALETTE["ink"]
                ax.text(j, i, f"{raw[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color=color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Within-metric model rank")
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Lowest", "Highest"])
    colorbar.outline.set_linewidth(0.6)
    ax.set_title("All available R3 metrics by model", loc="left", fontweight="bold", pad=18)
    ax.text(
        0, 1.01,
        "Cells print raw model means; colour encodes rank within each metric",
        transform=ax.transAxes, fontsize=7, color=PALETTE["grey"], va="bottom",
    )
    fig.subplots_adjust(left=0.20, bottom=0.14, right=0.93)
    save_svg(fig, path)


def plot_extended_correlation_matrix(path: Path) -> None:
    metrics = [
        ("overall_rubric", "Rubric"),
        ("decision_completeness", "Completeness"),
        ("source_fidelity", "Fidelity"),
        ("overall_factscore", "FActScore"),
        ("overall_unieval_consistency", "UniEval\nconsistency"),
        ("overall_unieval_relevance", "UniEval\nrelevance"),
        ("overall_concept_recall", "Entity recall"),
        ("overall_concept_f1", "Entity F1"),
        ("overall_bertscore", "BERTScore"),
    ]
    columns = [metric for metric, _ in metrics]
    correlation = case_model_scores[columns].corr(method="spearman", min_periods=20)
    matrix = correlation.to_numpy(float)
    cmap = LinearSegmentedColormap.from_list(
        "blue_orange_diverging", ["#2166AC", "#F7F7F7", "#B35806"]
    )
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    image = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    labels = [label for _, label in metrics]
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(value) >= 0.58 else PALETTE["ink"],
                )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.03)
    colorbar.set_label("Spearman rho")
    colorbar.outline.set_linewidth(0.6)
    ax.set_title("Metric correlation matrix", loc="left", fontweight="bold", pad=18)
    ax.text(
        0, 1.01,
        "Case-model observations; pairwise complete data",
        transform=ax.transAxes, fontsize=7, color=PALETTE["grey"], va="bottom",
    )
    save_svg(fig, path)


def divergence_key(auxiliary: str, rubric_metric: str) -> str:
    mapping = {
        ("overall_factscore", "decision_completeness"): "high_factscore_low_completeness",
        ("overall_unieval", "overall_rubric"): "high_unieval_low_rubric",
        ("overall_concept_recall", "decision_completeness"): "high_entity_recall_low_completeness",
        ("overall_bertscore", "overall_rubric"): "high_bertscore_low_rubric",
    }
    return mapping[(auxiliary, rubric_metric)]


def plot_dissociation_panel(
    ax: plt.Axes,
    x_metric: str,
    y_metric: str,
    x_label: str,
    y_label: str,
    panel_label: str,
) -> None:
    data = case_model_scores[["case_id", "model", "model_family", x_metric, y_metric]].dropna()
    colors = data["model_family"].map(FAMILY_COLORS).fillna(FAMILY_COLORS["Other"])
    ax.scatter(
        data[x_metric], data[y_metric], s=7, c=colors,
        alpha=0.20, edgecolors="none", rasterized=False, zorder=1,
    )
    divergence_type = divergence_key(x_metric, y_metric)
    highlighted = divergence_cases[divergence_cases["divergence_type"] == divergence_type]
    if not highlighted.empty:
        highlight_data = data.merge(
            highlighted[["case_id", "model"]].drop_duplicates(),
            on=["case_id", "model"],
            how="inner",
        )
        ax.scatter(
            highlight_data[x_metric], highlight_data[y_metric],
            s=17, facecolors="none", edgecolors=PALETTE["pink"],
            linewidths=0.55, alpha=0.8, zorder=2,
        )
    means = data.groupby(["model", "model_family"], as_index=False)[[x_metric, y_metric]].mean()
    ax.scatter(
        means[x_metric], means[y_metric],
        s=42,
        c=means["model_family"].map(FAMILY_COLORS).fillna(FAMILY_COLORS["Other"]),
        edgecolors="white", linewidths=0.7, zorder=3,
    )
    correlation = metric_correlations[
        (metric_correlations["metric_x"] == x_metric)
        & (metric_correlations["metric_y"] == y_metric)
    ]
    if not correlation.empty:
        row = correlation.iloc[0]
        note = f"rho={row['spearman_rho']:.2f} [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
        ax.text(0.03, 0.96, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    clean_axes(ax, axis="both")
    ax.text(-0.14, 1.04, panel_label, transform=ax.transAxes, fontweight="bold", fontsize=9)


def plot_extended_dissociation(path: Path) -> None:
    panels = [
        ("overall_factscore", "decision_completeness", "FActScore", "Decision completeness", "a"),
        ("overall_unieval", "overall_rubric", "UniEval overall", "Overall rubric", "b"),
        ("overall_concept_recall", "decision_completeness", "Entity-surface recall", "Decision completeness", "c"),
        ("overall_bertscore", "overall_rubric", "BERTScore F1", "Overall rubric", "d"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.0), sharex=False, sharey=False)
    for ax, panel in zip(axes.flat, panels):
        plot_dissociation_panel(ax, *panel)
    family_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5,
            markerfacecolor=color, markeredgecolor="white", label=family,
        )
        for family, color in FAMILY_COLORS.items()
        if family in set(case_model_scores["model_family"])
    ]
    family_handles.append(
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5,
            markerfacecolor="none", markeredgecolor=PALETTE["pink"],
            label="High auxiliary / low rubric",
        )
    )
    fig.legend(
        handles=family_handles, frameon=False, ncol=3,
        loc="upper center", bbox_to_anchor=(0.5, 1.01),
    )
    fig.suptitle("Metric-rubric dissociation", x=0.08, y=1.045, ha="left", fontweight="bold", fontsize=10)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.08, top=0.91, wspace=0.28, hspace=0.30)
    save_svg(fig, path)


plot_fig3a(FIGURES_DIR / "fig3a_overall_mdt_documentation_performance.svg")
plot_fig3b(FIGURES_DIR / "fig3b_clinical_documentation_dimensions.svg")
plot_fig3c(FIGURES_DIR / "fig3c_clinical_content_preservation.svg")
plot_fig3d(FIGURES_DIR / "fig3d_weighted_failure_profile.svg")
plot_extended_metric_heatmap(FIGURES_DIR / "extended_data_fig1_all_metric_heatmap.svg")
plot_extended_correlation_matrix(FIGURES_DIR / "extended_data_fig2_metric_correlation_matrix.svg")
plot_extended_dissociation(FIGURES_DIR / "extended_data_fig3_metric_rubric_dissociation.svg")


# %% [markdown]
# ## Quality-control report

# %%
validation_error_count = (
    sum(1 for _ in VALIDATION_ERRORS_PATH.open("r", encoding="utf-8"))
    if VALIDATION_ERRORS_PATH.exists() else 0
)
negative_unique = (
    criterion_level[criterion_level["polarity"] == "negative"]
    .drop_duplicates(["case_id", "criterion_id"])
)
possible_negative_omissions = negative_unique[
    negative_unique["negative_omission_qc_flag"]
]
possible_negative_omissions.to_csv(
    LOGS_DIR / "negative_criteria_possible_omissions.csv", index=False
)
nonstandard_negative = negative_unique[
    ~negative_unique["category"].isin({
        "unsupported_diagnosis_or_stage",
        "unsupported_treatment",
        "unsupported_investigation_or_follow_up",
        "contradicted_decision",
        "uncertainty_overstatement",
        "unsafe_or_potentially_harmful_recommendation",
        "overgeneralised_or_non_actionable_summary",
    })
]
nonstandard_negative.to_csv(
    LOGS_DIR / "nonstandard_negative_categories.csv", index=False
)

metric_coverage_rows = []
for metric, field, data in [
    ("rubric", "both sections", case_model_scores["overall_rubric"]),
    ("hierarchical_factscore", "both sections pooled", case_model_scores["overall_factscore"]),
    ("unieval", "two-section mean", case_model_scores["overall_unieval"]),
    ("scispacy_entity_surface", "both-section union", case_model_scores["overall_concept_f1"]),
    ("rouge1", "combined record", case_model_scores["overall_rouge1"]),
    ("bertscore", "combined record", case_model_scores["overall_bertscore"]),
]:
    metric_coverage_rows.append({
        "metric": metric,
        "aggregation": field,
        "available_case_model_rows": int(data.notna().sum()),
        "total_case_model_rows": int(len(case_model_scores)),
        "coverage_rate": float(data.notna().mean()),
    })
metric_coverage = pd.DataFrame(metric_coverage_rows)
metric_coverage.to_csv(TABLES_DIR / "r3_metric_coverage.csv", index=False)

qc_lines = [
    "# R3 analysis QC report",
    "",
    f"- Analysis timestamp: {analysis_config['analysis_timestamp']}",
    f"- Evaluator input rows: {len(inputs):,}",
    f"- Validated evaluation rows: {len(evaluation_keys):,}",
    f"- Missing evaluator rows relative to inputs: {len(input_key_set - set(evaluation_keys)):,}",
    f"- Validated criterion-level rows: {len(criterion_level):,}",
    f"- Rubric cases: {len(rubrics_by_case):,}",
    f"- Batch validation-error rows retained upstream: {validation_error_count:,}",
    f"- Possible negative criteria containing omission wording: {len(possible_negative_omissions):,}",
    f"- Nonstandard negative-category criteria: {len(nonstandard_negative):,}",
    "",
    "## Coverage by model",
    "",
    coverage.to_markdown(index=False, floatfmt=".3f"),
    "",
    "## Metric coverage",
    "",
    metric_coverage.to_markdown(index=False, floatfmt=".3f"),
    "",
    "## Interpretation",
    "",
    "- Current-result analysis is intentionally available-case rather than complete-case.",
    "- Paired best-versus-second comparison uses only intersecting case IDs.",
    "- Possible omission wording in negative rubrics is exported for review; validated violated negative criteria still require candidate evidence.",
    "- scispaCy results are entity-surface overlap, not UMLS CUI concept scores.",
    "- ROUGE-2, ROUGE-L, partial-credit FActScore, and direct combined-record UniEval are unavailable.",
]
(LOGS_DIR / "qc_report.md").write_text("\n".join(qc_lines) + "\n", encoding="utf-8")


# %% [markdown]
# ## Results and takeaways

# %%
leaderboard = (
    model_summary[model_summary["metric"].isin([
        "overall_rubric", "decisions_rubric", "final_rubric"
    ])]
    .pivot(index="model", columns="metric", values="mean")
    .reindex(model_order)
    .reset_index()
)
leaderboard["model"] = leaderboard["model"].map(short_model_name)
print("R3 evaluator coverage:", f"{len(evaluation_keys):,}/{len(inputs):,} case-model rows")
print("Primary rubric leaderboard:")
display(leaderboard.round(3))
print("Metric coverage:")
display(metric_coverage.round(3))
print("Generated SVG figures:")
for path in sorted(FIGURES_DIR.glob("*.svg")):
    print(" -", path)

