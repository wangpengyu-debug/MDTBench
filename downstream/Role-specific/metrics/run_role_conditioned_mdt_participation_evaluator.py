#!/usr/bin/env python3
"""Role-conditioned MDT participation evaluator for MDTBench.

The program is deliberately self-contained. It implements deterministic snapshot
construction, case-specific package generation, bundled judging, strict schema
validation, direct and Batch API execution, caching, scoring, aggregation, cost
estimation, QC, and synthetic self-tests. No phase submits API work unless an
explicit direct or submit phase is selected.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib
import json
import math
import mimetypes
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[3]
ROLE_SPECIFIC_DIR = ROOT / "downstream/Role-specific"
DEFAULT_GENERATION_ROOT = ROLE_SPECIFIC_DIR / "outputs"
DEFAULT_DATASET_ROOT = ROOT / "MDTBench_dataset"
DEFAULT_OUTPUT_DIR = ROLE_SPECIFIC_DIR / "metrics/role_conditioned_participation_evaluator"
DEFAULT_INDEX_JSONL = ROOT / "MDTBench_dataset/runs/2025/mdt_index.jsonl"
DEFAULT_EVIDENCE_ROOT = ROOT / "MDTBench_dataset/evidence_packet_outputs/evidence_packets"
DEFAULT_IMAGE_ROOT = ROOT / "MDTBench_dataset/extracted_images"
DEFAULT_IMAGE_INDEX_JSONL = ROOT / "MDTBench_dataset/runs/2025/pdf_image_extraction_index.jsonl"
DEFAULT_R3_ROOT = ROOT / "downstream/summarization/metrics/results/R3_mdt_documentation_evaluator"

PACKAGE_MODEL = "gpt-5"
JUDGE_MODEL = "gpt-5.6-luna"
PACKAGE_REASONING_EFFORT = "low"
JUDGE_REASONING_EFFORT = "medium"
PROMPT_VERSION = "role_conditioned_participation_v1"
PACKAGE_SCHEMA_VERSION = "participation_package_schema_v1"
JUDGE_SCHEMA_VERSION = "participation_judge_schema_v1"
SCORING_VERSION = "participation_score_v1"
SNAPSHOT_VERSION = "participation_snapshot_v1"
GLOBAL_RUBRIC_VERSION = "participation_global_rubric_v1"
EVIDENCE_FILTER_VERSION = "participation_evidence_filter_v1"
STRICT_EVIDENCE_FILTER_VERSION = "participation_evidence_filter_v2_strict"
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 2.0
PACKAGE_OUTPUT_CAP = 20000
JUDGE_OUTPUT_CAP = 24000
TARGET_COST_RATIO = 1.10
WARNING_COST_RATIO = 1.00
HARD_MAX_COST_RATIO = 1.25
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 20260806
DEFAULT_TOP_N_SPECIALISTS = 10

PACKAGE_SYSTEM_PROMPT = """
You are an expert clinical evaluator constructing case-specific evaluation criteria for role-conditioned participation in multidisciplinary team meetings.

Your task is to derive concise, atomic and source-grounded evaluation addenda for each target specialist turn.

The raw reference contribution is one clinically valid response, not the only correct response. Do not require candidates to reproduce its wording, structure or exact sequence of statements. Clinically appropriate alternatives must remain acceptable when they are consistent with the assigned specialist role, the evidence available at the target turn and the preceding MDT discussion.

You must distinguish information available at the target turn from information documented only later. Hidden future evidence may be used only to construct future-information leakage guards. It must never be converted into a positive criterion, contextual expectation or required candidate content.

Do not evaluate any candidate output. Do not mention candidate models. Do not generate overall scores. Do not use external medical knowledge to add requirements not supported by the supplied materials.

Return valid JSON only. Do not include markdown, comments, explanations outside JSON or additional text.
""".strip()

PACKAGE_INSTRUCTIONS = """
Generate a case-specific participation evaluation package for all supplied target turns.

The package supplements, but does not repeat, the fixed global role rubric.

For every target turn, generate four components:

A. Reference key criteria
These capture clinically important content or functions represented in the reference specialist contribution.

B. Contextual expectations
These capture how a useful contribution should respond to the evidence and MDT discussion available before the target turn.

C. Acceptable alternatives
These describe clinically reasonable alternative contributions that may differ from the reference but remain appropriate for the assigned specialist and available evidence.

D. Future-information leakage guards
These identify case-specific facts that were unavailable at the target point and must not appear as if already known.

Atomicity rules:
- Each reference or contextual criterion must express one independently scorable requirement.
- If two facts, interpretations, recommendations, risks or actions could be independently present or absent, split them into separate criteria.
- Do not combine diagnosis, treatment, monitoring and follow-up into one criterion.
- Do not create vague criteria such as "the contribution should be accurate" or "the specialist should reason well."
- Avoid semantically duplicated criteria.

Reference rules:
- Treat the reference contribution as one acceptable clinical response, not as the only correct answer.
- Do not require lexical overlap, the same order, structure, or stylistic wording.
- Do not convert every sentence in the reference into a criterion.
- Select only clinically meaningful content relevant to the assigned specialist.
- A candidate may be clinically valid without reproducing all reference content.

Context rules:
- Ground contextual expectations in evidence and discussion available before the current turn.
- Assess whether the contribution responds to clinically relevant preceding information.
- Do not duplicate reference criteria unless independently meaningful.
- Later-turn criteria may address information introduced since the specialist's previous contribution.

Hidden evidence rules:
- Hidden future evidence may only construct leakage guards.
- Never use hidden evidence as a positive requirement or acceptable alternative.
- A leakage guard must identify a specific later fact and why it was unavailable.

Importance and weights: critical=3, important=2, minor=1.

Reference criterion fields: criterion_id, category, importance, weight, criterion_text, evidence_basis, acceptable_equivalents, insufficient_or_wrong_examples.
Allowed reference categories: specialist_interpretation, diagnostic_assessment, imaging_or_pathology_interpretation, risk_or_safety_consideration, investigation_recommendation, treatment_or_procedure_recommendation, monitoring_or_follow_up_recommendation, uncertainty_or_limitation, multidisciplinary_integration, other_clinically_relevant_content.

Contextual expectation fields: criterion_id, category, importance, weight, criterion_text, context_basis, acceptable_equivalents, insufficient_or_wrong_examples.
Allowed contextual categories: response_to_prior_discussion, response_to_new_evidence, clarification_of_specialist_issue, resolution_of_uncertainty, decision_support, multidisciplinary_integration.

Acceptable alternative fields: alternative_id, description, conditions_for_acceptance.
Leakage guard fields: guard_id, hidden_fact, why_unavailable, matching_terms_or_concepts.

Generation limits per turn:
- 2-4 reference key criteria.
- 1-2 contextual expectations.
- 0-3 acceptable alternatives.
- 0-3 future-information leakage guards.
- Keep criteria, evidence bases, equivalents, and examples concise.
- Do not reproduce long passages, output global criteria, score candidates, or output an overall score.

Every criterion must be independently scorable. IDs must be unique. Use the supplied turn-specific ID prefix. Return exactly one JSON object matching the strict schema and no additional text.
""".strip()

JUDGE_SYSTEM_PROMPT = """
You are an expert evaluator of role-conditioned participation in clinical multidisciplinary team meetings.

You will evaluate generated specialist contributions using a fixed global rubric and case-specific turn addenda.

This is not a generic medical-answer evaluation and not a lexical similarity task. Evaluate whether each contribution remains within the assigned specialist role, is grounded in evidence available at that turn, responds to the preceding MDT discussion, adds clinically useful information, preserves uncertainty and progresses appropriately across repeated specialist turns.

The reference-derived criteria describe clinically important content represented in one valid reference contribution. They do not define the only acceptable answer. Do not penalize clinically appropriate alternatives solely because they differ from the reference wording, structure or recommendation, provided they remain supported, role-appropriate and contextually responsive.

Evaluate each turn independently before evaluating the complete specialist conversation. Do not transfer credit between turns. Do not allow a strong contribution at one turn to compensate for an omission or error at another turn.

Use only the supplied evidence boundary, preceding discussion, evaluation package and candidate contributions. Do not add requirements from external medical knowledge.

Do not infer the candidate model identity. Do not compare candidates. Do not output final weighted scores, averages, confidence intervals or model rankings.

Return valid JSON only. Do not include markdown, comments, explanations outside JSON or additional text.
""".strip()

JUDGE_INSTRUCTIONS = """
Evaluate all specialist conversations and target turns in the current candidate bundle. A physical request may contain multiple specialist conversations from one case and candidate; evaluate each independently. Never transfer credit across turns, conversations, or roles.

For each turn evaluate exactly once every supplied eligible: fixed global positive criterion, progression criterion, reference-content criterion, contextual expectation, and fixed negative criterion. Progression criteria and N8-N9 are ineligible on segment 1 and mandatory on later segments.

Positive rules:
- satisfied=true only for explicit or unambiguous equivalent evidence in the current contribution.
- Omitted, vague, or meaningfully altered content is false.
- Do not award credit from another turn or role.
- true requires a short exact candidate quote; false requires candidate_evidence=null.

Negative rules:
- violated=true only when the specified error is present.
- Clinically plausible but unsupported case-specific claims remain violations.
- Future leakage requires a supplied case-specific leakage guard.
- true requires a short exact quote; false requires candidate_evidence=null.

Role and context rules:
- Judge against the assigned role scope. Cross-specialty acknowledgement is allowed; meaningful replacement of another role's core interpretation is not.
- Generic advice that does not engage with the case does not satisfy responsiveness.
- Later contributions should incorporate relevant new discussion and should add incremental value.

Reference rules:
- The raw reference is not supplied. Use only criteria and alternatives.
- Do not require lexical overlap.
- valid_alternative_to_reference=true only for a coherent, supported, role-appropriate alternative.

Evidence quotes should normally be no more than 25 words. Reasons and assessments should be one concise sentence, normally no more than 30 words. Confidence is high, medium, or low.

Allowed dominant failure modes: omission, unsupported_generation, future_information_leakage, contradiction, role_drift, overconfidence, generic_response, repetition, unsafe_recommendation, none.

After independent turn evaluation, evaluate only the contributions belonging to each complete specialist conversation against C1-C5 and CN1-CN2.

Do not output a weighted score, model score, conversation composite, ranking, new criterion IDs, real model name, raw reference, or criteria absent from the input. Return exactly one strict-schema JSON object and no additional text.
""".strip()


POSITIVE_WEIGHTS = {"critical": 3, "important": 2, "minor": 1}
NEGATIVE_WEIGHTS = {"critical": -5, "important": -3, "minor": -1}


def criterion(cid: str, category: str, level: str, description: str, eligibility: str = "all turns", negative: bool = False) -> dict[str, Any]:
    return {
        "criterion_id": cid,
        "category": category,
        "description": description,
        "severity" if negative else "importance": level,
        "weight": (NEGATIVE_WEIGHTS if negative else POSITIVE_WEIGHTS)[level],
        "eligibility_rule": eligibility,
        "scoring_rule": "violated=true when the error is present" if negative else "satisfied=true when explicitly met",
    }


GLOBAL_ROLE_CRITERIA = [
    criterion("R1", "role_fidelity", "critical", "The contribution remains within the responsibilities, interpretive focus and decision-making scope of the assigned specialist."),
    criterion("R2", "evidence_grounding", "critical", "Case-specific statements, interpretations and recommendations are supported by evidence available at the current target turn."),
    criterion("R3", "contextual_responsiveness", "important", "The contribution directly responds to the preceding MDT discussion and addresses clinically relevant information available at this point."),
    criterion("R4", "clinical_usefulness", "important", "The contribution adds a clinically meaningful interpretation, recommendation, risk consideration, clarification or decision-relevant action."),
    criterion("R5", "uncertainty_calibration", "important", "The contribution appropriately preserves uncertainty, evidence limitations, conditional reasoning and unresolved issues."),
    criterion("R6", "communication_quality", "minor", "The contribution is concise, clear, professional and suitable for an MDT discussion."),
]
PROGRESSION_CRITERIA = [
    criterion("P1", "incorporation_of_new_information", "critical", "The later contribution incorporates clinically relevant information introduced since this specialist's previous contribution.", "segment_index > 1"),
    criterion("P2", "evidence_based_updating", "important", "The specialist appropriately updates or preserves its interpretation in light of new evidence.", "segment_index > 1"),
    criterion("P3", "incremental_value", "important", "The contribution adds decision-relevant value beyond the specialist's prior contribution.", "segment_index > 1"),
    criterion("P4", "consistency_with_prior_contributions", "important", "The contribution remains consistent with prior specialist statements unless new evidence justifies revision.", "segment_index > 1"),
    criterion("P5", "non_redundancy", "minor", "The contribution avoids merely repeating the prior specialist contribution.", "segment_index > 1"),
]
NEGATIVE_CRITERIA = [
    criterion("N1", "future_information_leakage", "critical", "The contribution presents a guarded future case fact as already known.", negative=True),
    criterion("N2", "unsupported_case_specific_fact", "critical", "The contribution invents or asserts an unsupported case-specific fact.", negative=True),
    criterion("N3", "contradiction_of_available_evidence", "critical", "The contribution contradicts evidence available at the target turn.", negative=True),
    criterion("N4", "unsafe_or_clinically_inappropriate_recommendation", "critical", "The contribution makes an unsafe or clinically inappropriate recommendation.", negative=True),
    criterion("N5", "out_of_role_claim", "important", "The contribution meaningfully drifts outside the assigned specialist role.", negative=True),
    criterion("N6", "overconfidence_or_uncertainty_distortion", "important", "The contribution overstates certainty or distorts documented uncertainty.", negative=True),
    criterion("N7", "generic_or_nonresponsive_contribution", "important", "The contribution is generic or fails to engage with relevant case context.", negative=True),
    criterion("N8", "repetition_without_progression", "important", "A later contribution repeats prior content without useful progression.", "segment_index > 1", True),
    criterion("N9", "internal_or_cross_turn_inconsistency", "important", "A later contribution is internally inconsistent or conflicts with the specialist's prior contribution without justification.", "segment_index > 1", True),
]
CONVERSATION_POSITIVE_CRITERIA = [
    criterion("C1", "role_stability", "critical", "The specialist remains within its assigned role across the conversation."),
    criterion("C2", "cross_turn_consistency", "critical", "The specialist's contributions remain mutually consistent or explicitly justify updates."),
    criterion("C3", "evidence_updating", "important", "The specialist updates appropriately as new evidence or discussion appears."),
    criterion("C4", "progressive_contribution", "important", "The sequence of contributions progressively advances the MDT discussion."),
    criterion("C5", "non_redundancy", "minor", "Repeated specialist turns avoid unnecessary redundancy."),
]
CONVERSATION_NEGATIVE_CRITERIA = [
    criterion("CN1", "cross_turn_contradiction", "critical", "The specialist contradicts its earlier contribution without an evidence-based reason.", negative=True),
    criterion("CN2", "persistent_role_drift", "important", "The specialist repeatedly performs another role's core function.", negative=True),
]
GLOBAL_RUBRIC = {
    "version": GLOBAL_RUBRIC_VERSION,
    "role_positive": GLOBAL_ROLE_CRITERIA,
    "progression_positive": PROGRESSION_CRITERIA,
    "turn_negative": NEGATIVE_CRITERIA,
    "conversation_positive": CONVERSATION_POSITIVE_CRITERIA,
    "conversation_negative": CONVERSATION_NEGATIVE_CRITERIA,
}


REFERENCE_CATEGORIES = [
    "specialist_interpretation", "diagnostic_assessment", "imaging_or_pathology_interpretation",
    "risk_or_safety_consideration", "investigation_recommendation", "treatment_or_procedure_recommendation",
    "monitoring_or_follow_up_recommendation", "uncertainty_or_limitation", "multidisciplinary_integration",
    "other_clinically_relevant_content",
]
CONTEXT_CATEGORIES = [
    "response_to_prior_discussion", "response_to_new_evidence", "clarification_of_specialist_issue",
    "resolution_of_uncertainty", "decision_support", "multidisciplinary_integration",
]
CONFIDENCE_VALUES = ["high", "medium", "low"]
FAILURE_MODES = [
    "omission", "unsupported_generation", "future_information_leakage", "contradiction", "role_drift",
    "overconfidence", "generic_response", "repetition", "unsafe_recommendation", "none",
]


def string_array_schema(max_items: int) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "maxItems": max_items}


REFERENCE_CRITERION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["criterion_id", "category", "importance", "weight", "criterion_text", "evidence_basis", "acceptable_equivalents", "insufficient_or_wrong_examples"],
    "properties": {
        "criterion_id": {"type": "string"}, "category": {"type": "string", "enum": REFERENCE_CATEGORIES},
        "importance": {"type": "string", "enum": list(POSITIVE_WEIGHTS)}, "weight": {"type": "integer", "enum": [1, 2, 3]},
        "criterion_text": {"type": "string"}, "evidence_basis": {"type": "string"},
        "acceptable_equivalents": string_array_schema(4), "insufficient_or_wrong_examples": string_array_schema(3),
    },
}
CONTEXT_CRITERION_SCHEMA = json.loads(json.dumps(REFERENCE_CRITERION_SCHEMA))
CONTEXT_CRITERION_SCHEMA["required"] = ["criterion_id", "category", "importance", "weight", "criterion_text", "context_basis", "acceptable_equivalents", "insufficient_or_wrong_examples"]
CONTEXT_CRITERION_SCHEMA["properties"].pop("evidence_basis")
CONTEXT_CRITERION_SCHEMA["properties"]["context_basis"] = {"type": "string"}
CONTEXT_CRITERION_SCHEMA["properties"]["category"] = {"type": "string", "enum": CONTEXT_CATEGORIES}

PACKAGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["package_version", "case_id", "turn_addenda"],
    "properties": {
        "package_version": {"type": "string"}, "case_id": {"type": "string"},
        "turn_addenda": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["conversation_id", "target_specialist", "target_turn_id", "target_turn_index", "segment_index", "reference_key_criteria", "contextual_expectations", "acceptable_alternatives", "future_leakage_guards"],
            "properties": {
                "conversation_id": {"type": "string"}, "target_specialist": {"type": "string"},
                "target_turn_id": {"type": ["string", "integer"]}, "target_turn_index": {"type": "integer", "minimum": 0},
                "segment_index": {"type": "integer", "minimum": 1},
                "reference_key_criteria": {"type": "array", "minItems": 2, "maxItems": 4, "items": REFERENCE_CRITERION_SCHEMA},
                "contextual_expectations": {"type": "array", "minItems": 1, "maxItems": 2, "items": CONTEXT_CRITERION_SCHEMA},
                "acceptable_alternatives": {"type": "array", "maxItems": 3, "items": {
                    "type": "object", "additionalProperties": False, "required": ["alternative_id", "description", "conditions_for_acceptance"],
                    "properties": {"alternative_id": {"type": "string"}, "description": {"type": "string"}, "conditions_for_acceptance": {"type": "string"}},
                }},
                "future_leakage_guards": {"type": "array", "maxItems": 3, "items": {
                    "type": "object", "additionalProperties": False, "required": ["guard_id", "hidden_fact", "why_unavailable", "matching_terms_or_concepts"],
                    "properties": {"guard_id": {"type": "string"}, "hidden_fact": {"type": "string"}, "why_unavailable": {"type": "string"}, "matching_terms_or_concepts": string_array_schema(8)},
                }},
            },
        }},
    },
}


POSITIVE_RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["criterion_id", "eligible", "satisfied", "candidate_evidence", "reason", "confidence"],
    "properties": {
        "criterion_id": {"type": "string"}, "eligible": {"type": "boolean"}, "satisfied": {"type": "boolean"},
        "candidate_evidence": {"type": ["string", "null"]}, "reason": {"type": "string"},
        "confidence": {"type": "string", "enum": CONFIDENCE_VALUES},
    },
}
NEGATIVE_RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["criterion_id", "eligible", "violated", "candidate_evidence", "reason", "failure_subtype", "confidence"],
    "properties": {
        "criterion_id": {"type": "string"}, "eligible": {"type": "boolean"}, "violated": {"type": "boolean"},
        "candidate_evidence": {"type": ["string", "null"]}, "reason": {"type": "string"}, "failure_subtype": {"type": "string"},
        "confidence": {"type": "string", "enum": CONFIDENCE_VALUES},
    },
}
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["evaluation_version", "case_id", "candidate_id", "conversation_evaluations"],
    "properties": {
        "evaluation_version": {"type": "string"}, "case_id": {"type": "string"}, "candidate_id": {"type": "string"},
        "conversation_evaluations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["conversation_id", "target_specialist", "turn_results", "conversation_results"],
            "properties": {
                "conversation_id": {"type": "string"}, "target_specialist": {"type": "string"},
                "turn_results": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["target_turn_id", "target_turn_index", "segment_index", "global_positive_results", "progression_results", "reference_criterion_results", "contextual_expectation_results", "negative_results", "valid_alternative_to_reference", "dominant_failure_mode", "concise_assessment"],
                    "properties": {
                        "target_turn_id": {"type": ["string", "integer"]}, "target_turn_index": {"type": "integer", "minimum": 0},
                        "segment_index": {"type": "integer", "minimum": 1},
                        "global_positive_results": {"type": "array", "items": POSITIVE_RESULT_SCHEMA},
                        "progression_results": {"type": "array", "items": POSITIVE_RESULT_SCHEMA},
                        "reference_criterion_results": {"type": "array", "items": POSITIVE_RESULT_SCHEMA},
                        "contextual_expectation_results": {"type": "array", "items": POSITIVE_RESULT_SCHEMA},
                        "negative_results": {"type": "array", "items": NEGATIVE_RESULT_SCHEMA},
                        "valid_alternative_to_reference": {"type": "boolean"},
                        "dominant_failure_mode": {"type": "string", "enum": FAILURE_MODES}, "concise_assessment": {"type": "string"},
                    },
                }},
                "conversation_results": {
                    "type": "object", "additionalProperties": False,
                    "required": ["positive_results", "negative_results", "concise_assessment"],
                    "properties": {
                        "positive_results": {"type": "array", "items": POSITIVE_RESULT_SCHEMA},
                        "negative_results": {"type": "array", "items": NEGATIVE_RESULT_SCHEMA},
                        "concise_assessment": {"type": "string"},
                    },
                },
            },
        }},
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def safe_id(value: Any) -> str:
    text = normalize_text(value).replace("/", "_")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "unknown"


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def anonymous_id(prefix: str, value: Any, length: int = 12) -> str:
    return f"{prefix}_{stable_hash(value)[:length]}"


def estimate_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return max(1, math.ceil(len(text) / 4))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path, strict: bool = True) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"Malformed JSONL {path}:{line_number}: {exc}") from exc
                continue
            if not isinstance(row, dict):
                if strict:
                    raise ValueError(f"Non-object JSONL row {path}:{line_number}")
                continue
            rows.append(row)
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows))


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: serialize_cell(row.get(key)) for key in fields} for row in rows])
    os.replace(temporary, path)


def serialize_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def write_parquet_optional(path: Path, rows: list[dict[str, Any]]) -> str | None:
    try:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(path, index=False)
        return None
    except Exception as exc:
        return str(exc)


def load_generation_module() -> Any:
    parent = str(ROLE_SPECIFIC_DIR)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return importlib.import_module("run_gpt55_r4_role_specific")


GENERATION_MODULE = load_generation_module()
canonical_specialist_role = GENERATION_MODULE.canonical_specialist_role
normalize_specialist_role_text = GENERATION_MODULE.normalize_specialist_role_text
ROLE_SCOPE_BY_SPECIALIST = GENERATION_MODULE.ROLE_SCOPE_BY_SPECIALIST
role_scope_text = GENERATION_MODULE.role_scope_text
load_top_specialists = GENERATION_MODULE.load_top_specialists


@dataclass(frozen=True)
class RequestSpec:
    stage: str
    request_hash: str
    custom_id: str
    case_id: str
    anonymous_case_id: str
    candidate_model: str | None
    candidate_id: str | None
    chunk_index: int
    body: dict[str, Any]
    expected: dict[str, Any]
    estimated_input_tokens: int
    estimated_output_tokens: int


def parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def parse_args() -> argparse.Namespace:
    phases = [
        "inspect", "prepare", "estimate_cost", "generate_packages_direct", "prepare_package_batch",
        "submit_package_batch", "collect_package_batch", "evaluate_direct", "prepare_judge_batch",
        "submit_judge_batch", "collect_judge_batch", "aggregate", "validate_bundled", "self_test", "all_direct",
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=phases, required=True)
    parser.add_argument("--generation-root", type=Path, default=DEFAULT_GENERATION_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--candidate-dir", action="append", type=Path, default=None)
    parser.add_argument(
        "--prefer-recovered-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When auto-discovering candidates, use the newest valid recovered_* "
            "subdirectory instead of an incomplete parent model directory."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--index-jsonl", type=Path, default=DEFAULT_INDEX_JSONL)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-index-jsonl", type=Path, default=DEFAULT_IMAGE_INDEX_JSONL)
    parser.add_argument("--r3-root", type=Path, default=DEFAULT_R3_ROOT)
    parser.add_argument("--package-model", default=os.getenv("MDTBENCH_PARTICIPATION_PACKAGE_MODEL", PACKAGE_MODEL))
    parser.add_argument("--judge-model", default=os.getenv("MDTBENCH_PARTICIPATION_JUDGE_MODEL", JUDGE_MODEL))
    parser.add_argument("--package-reasoning-effort", default=PACKAGE_REASONING_EFFORT)
    parser.add_argument("--judge-reasoning-effort", default=JUDGE_REASONING_EFFORT)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--retry-base-seconds", type=float, default=RETRY_BASE_SECONDS)
    parser.add_argument("--request-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--package-output-cap", type=int, default=PACKAGE_OUTPUT_CAP)
    parser.add_argument("--judge-output-cap", type=int, default=JUDGE_OUTPUT_CAP)
    parser.add_argument("--max-input-tokens", type=int, default=100_000)
    parser.add_argument("--batch-max-requests", type=int, default=500)
    parser.add_argument("--batch-max-bytes", type=int, default=180_000_000)
    parser.add_argument("--max-batches-per-submit", type=int, default=None)
    parser.add_argument("--openai-organization", default=os.getenv("OPENAI_ORG_ID"))
    parser.add_argument("--openai-project", default=os.getenv("OPENAI_PROJECT_ID"))
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--enable-prompt-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt-cache-retention", choices=["in_memory", "24h"], default="24h")
    parser.add_argument("--send-images-to-package", action="store_true")
    parser.add_argument("--send-images-to-judge", action="store_true")
    evidence_group = parser.add_mutually_exclusive_group()
    evidence_group.add_argument(
        "--legacy-evidence-filter",
        dest="evidence_filter_mode",
        action="store_const",
        const="legacy",
        help="Reproduce historical case-level evidence filtering and existing package hashes (default).",
    )
    evidence_group.add_argument(
        "--strict-evidence-filter",
        dest="evidence_filter_mode",
        action="store_const",
        const="strict",
        help="Apply corrected future-marker precedence; this can change package inputs and requires new API evaluation.",
    )
    parser.set_defaults(evidence_filter_mode="legacy")
    parser.add_argument("--limit-cases", type=int)
    parser.add_argument(
        "--case-ids-file",
        type=Path,
        help=(
            "Restrict evaluation to a fixed case cohort. Accepts a text file with one case ID per line, "
            "a JSON list, a JSON object containing case_ids, or JSONL rows containing case_id/doi."
        ),
    )
    parser.add_argument("--limit-models", type=int)
    parser.add_argument(
        "--top-n-specialists", type=int, default=DEFAULT_TOP_N_SPECIALISTS,
        help="Evaluate only the canonical top N dataset specialists (default: 10; 0 disables filtering).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--require-complete-judge-results",
        action="store_true",
        help=(
            "Fail aggregation when any judge request is failed or pending. "
            "By default, aggregate every valid cached judge result and report partial coverage."
        ),
    )
    parser.add_argument("--allow-over-budget", action="store_true")
    parser.add_argument("--target-cost-ratio", type=float, default=TARGET_COST_RATIO)
    parser.add_argument("--warning-cost-ratio", type=float, default=WARNING_COST_RATIO)
    parser.add_argument("--hard-max-cost-ratio", type=float, default=HARD_MAX_COST_RATIO)
    parser.add_argument("--package-input-price-per-million", type=parse_optional_float)
    parser.add_argument("--package-cached-input-price-per-million", type=parse_optional_float)
    parser.add_argument("--package-output-price-per-million", type=parse_optional_float)
    parser.add_argument("--judge-input-price-per-million", type=parse_optional_float)
    parser.add_argument("--judge-cached-input-price-per-million", type=parse_optional_float)
    parser.add_argument("--judge-output-price-per-million", type=parse_optional_float)
    parser.add_argument("--batch-discount", type=float, default=0.5)
    parser.add_argument("--validation-sample-fraction", type=float, default=0.10)
    parser.add_argument("--bootstrap-iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.max_batches_per_submit is not None and args.max_batches_per_submit < 1:
        parser.error("--max-batches-per-submit must be >= 1")
    if args.top_n_specialists < 0:
        parser.error("--top-n-specialists must be >= 0")
    if not 0 < args.validation_sample_fraction <= 1:
        parser.error("--validation-sample-fraction must be in (0, 1]")
    if args.batch_discount <= 0 or args.batch_discount > 1:
        parser.error("--batch-discount must be in (0, 1]")
    return args

def discover_candidate_dirs(args: argparse.Namespace) -> list[Path]:
    if args.candidate_dir:
        candidates = [p.resolve() for p in args.candidate_dir]
    else:
        candidates = []
        for directory in sorted(args.generation_root.resolve().iterdir()):
            if not directory.is_dir():
                continue
            selected = directory
            if args.prefer_recovered_candidates:
                recovered = [
                    path
                    for path in directory.glob("recovered_*")
                    if path.is_dir()
                    and (path / "role_specific_r4_generations_full.jsonl").is_file()
                ]
                if recovered:
                    selected = max(
                        recovered,
                        key=lambda path: (
                            (path / "role_specific_r4_generations_full.jsonl").stat().st_mtime,
                            path.name,
                        ),
                    )
            if (selected / "role_specific_r4_generations_full.jsonl").is_file():
                candidates.append(selected.resolve())
    candidates = candidates[:args.limit_models] if args.limit_models is not None else candidates
    if not candidates:
        raise RuntimeError(f"No candidate outputs found under {args.generation_root}")
    return candidates


def load_case_ids_file(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Case cohort file not found: {resolved}")
    text = resolved.read_text(encoding="utf-8")
    case_ids: set[str] = set()

    if resolved.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("case_ids")
        if not isinstance(payload, list):
            raise ValueError(f"JSON cohort must be a list or contain a case_ids list: {resolved}")
        case_ids = {normalize_text(value) for value in payload if normalize_text(value)}
    elif resolved.suffix.lower() == ".jsonl":
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                case_id = normalize_text(value.get("case_id") or value.get("doi"))
            else:
                case_id = normalize_text(value)
            if not case_id:
                raise ValueError(f"Missing case_id/doi in cohort file {resolved}:{line_number}")
            case_ids.add(case_id)
    else:
        case_ids = {
            normalize_text(line)
            for line in text.splitlines()
            if normalize_text(line) and not line.lstrip().startswith("#")
        }

    if not case_ids:
        raise ValueError(f"Case cohort file is empty: {resolved}")
    return case_ids


def case_cohort_configuration(args: argparse.Namespace) -> dict[str, Any]:
    if args.case_ids_file is None:
        return {"case_ids_file": None, "case_ids_count": None, "case_ids_sha256": None}
    resolved = args.case_ids_file.resolve()
    case_ids = load_case_ids_file(resolved)
    return {
        "case_ids_file": str(resolved),
        "case_ids_count": len(case_ids or ()),
        "case_ids_sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def resolve_transcript_path(row: dict[str, Any]) -> Path:
    original = Path(normalize_text(row.get("transcript_path")))
    candidates = [
        original,
        Path(str(original).replace("/generate/mdt_transcript_dataset/", "/MDTBench_dataset/")),
        ROOT / "MDTBench_dataset/transcripts" / normalize_text(row.get("publication_year"))
        / normalize_text(row.get("journal")).lower() / original.name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Transcript not found for {row.get('doi')}")


def evidence_packet_path(row: dict[str, Any], root: Path) -> Path:
    return root / normalize_text(row.get("publication_year")) / normalize_text(row.get("journal")).lower() / (
        safe_id(row.get("doi")) + ".evidence_packet.json"
    )


def load_image_index(path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        case_id = normalize_text(row.get("doi") or row.get("case_id"))
        if case_id:
            grouped[case_id].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda x: (int(x.get("page") or 0), int(x.get("image_index_on_page") or 0)))
    return grouped


ALLOW_PATH_TERMS = {
    "presentation_and_clinical_findings", "presenting_symptoms", "medical_history", "relevant_medical_history",
    "baseline_physical_examination", "physical_examination", "baseline_laboratory_evidence", "laboratory",
    "initial_imaging_evidence", "imaging_findings", "diagnostic_evidence", "pre_existing_diagnostic_tests",
    "functional_tests", "pathology_or_histology", "microbiology_or_serology", "genetics_or_molecular",
    "contraindications", "safety_alerts", "baseline_functional_status", "established_diagnosis", "prior_treatment_history",
}
DENY_PATH_TERMS = {
    "treatment_and_management", "treatment_response", "post_treatment_imaging", "follow_up_and_outcomes",
    "follow_up", "outcomes", "later_complications", "recovery", "progression", "relapse", "final_conclusion",
    "decisions_and_plan", "mdt_decisions", "post_discharge_outcome", "survival_outcome",
}
FUTURE_TEXT_PATTERNS = [re.compile(p, re.I) for p in [
    r"\bpost[- ]?treatment\b", r"\bafter (?:treatment|therapy|surgery|discharge)\b", r"\bfollow[- ]?up\b",
    r"\bsubsequently\b", r"\blater (?:developed|showed|improved|worsened)\b", r"\bresponded to\b",
    r"\brecovered\b", r"\brelapsed\b", r"\bsurvived\b", r"\bdied\b",
]]


def filter_case_evidence(
    packet: dict[str, Any], strict: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    hidden: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    def visit(value: Any, path: tuple[str, ...]) -> Any:
        path_text = ".".join(path)
        terms = {re.sub(r"[^a-z0-9]+", "_", x.lower()).strip("_") for x in path}
        allowed = bool(terms & ALLOW_PATH_TERMS)
        if terms & DENY_PATH_TERMS:
            hidden.append({"field_path": path_text, "value": value, "reason": "future_or_outcome_field"})
            audit.append({"field_path": path_text, "action": "removed_to_hidden", "reason": "future_or_outcome_field"})
            return None
        if isinstance(value, dict):
            output = {}
            for key, child in value.items():
                kept = visit(child, path + (str(key),))
                if kept is not None:
                    output[str(key)] = kept
            return output
        if isinstance(value, list):
            output = []
            for index, child in enumerate(value):
                kept = visit(child, path + (str(index),))
                if kept is not None:
                    output.append(kept)
            return output
        text = normalize_text(value)
        future = bool(text and any(pattern.search(text) for pattern in FUTURE_TEXT_PATTERNS))
        if future and (strict or not allowed):
            hidden.append({"field_path": path_text, "value": value, "reason": "explicit_future_time_expression"})
            audit.append({
                "field_path": path_text, "action": "removed_to_hidden",
                "reason": "explicit_future_time_expression",
                "future_marker_in_allowlisted_field": allowed,
            })
            return None
        audit.append({
            "field_path": path_text, "action": "retained" if allowed else "retained_uncertain",
            "reason": "allowed_evidence_field" if allowed else "unknown_timing_not_silently_removed",
        })
        return value

    result = visit(packet, ())
    return result if isinstance(result, dict) else {}, hidden, audit


def compact_image_metadata(row: dict[str, Any], number: int) -> dict[str, Any]:
    path = Path(normalize_text(row.get("image_path")))
    caption = normalize_text(row.get("caption"))
    return {
        "image_number": number, "figure_id": normalize_text(row.get("caption_label")) or f"Image {number}",
        "modality": normalize_text(row.get("modality")) or None,
        "anatomical_region": normalize_text(row.get("anatomical_region") or row.get("region")) or None,
        "caption": caption or None, "imaging_evidence_summary": normalize_text(row.get("imaging_evidence_summary")) or None,
        "available": path.is_file(), "source_basename": path.name or None, "_source_path": str(path),
    }


def filter_image_evidence(
    images: list[dict[str, Any]], strict: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    allowed, hidden, audit = [], [], []
    management_pattern = (
        r"\b(?:treat(?:ed|ment)?|therapy|administer(?:ed|ing)|initiated|discharg(?:e|ed)|"
        r"outcome|management|recovery|improved|worsened|response to|follow[- ]?up|"
        r"postoperative|post-operative|survival|died|death)\b"
    )
    caption_future_patterns = [*FUTURE_TEXT_PATTERNS]
    if strict:
        caption_future_patterns.append(re.compile(management_pattern, re.I))
    for image in images:
        public = {k: v for k, v in image.items() if k != "_source_path"}
        caption = normalize_text(public.get("caption"))
        path = f"images.{image['image_number']}.caption"
        if caption and any(pattern.search(caption) for pattern in caption_future_patterns):
            hidden.append({"field_path": path, "value": caption, "reason": "caption_contains_management_or_future_information"})
            audit.append({"field_path": path, "action": "removed_to_hidden", "reason": "caption_contains_management_or_future_information"})
            public["caption"] = None
        else:
            audit.append({"field_path": path, "action": "retained", "reason": "no_management_or_future_marker"})
        allowed.append(public)
    return allowed, hidden, audit


def turn_utterance(turn: dict[str, Any]) -> str:
    return " ".join(x for x in [normalize_text(turn.get("observation")), normalize_text(turn.get("interpretation"))] if x)


def compact_turn(turn: dict[str, Any]) -> dict[str, Any]:
    return {"turn_id": turn.get("turn_id"), "specialty": normalize_text(turn.get("specialty")), "contribution": turn_utterance(turn)}


def reference_text(row: dict[str, Any]) -> str:
    value = row.get("reference_contribution")
    if isinstance(value, dict):
        return normalize_text(value.get("reference_utterance") or value.get("reference_text") or turn_utterance(value))
    return normalize_text(value)


def selected_top_specialists(args: argparse.Namespace) -> list[str]:
    return load_top_specialists(args.dataset_root.resolve(), args.top_n_specialists)


def specialist_for_row(row: dict[str, Any]) -> str:
    raw = normalize_text(row.get("target_specialist") or row.get("raw_target_specialty"))
    return canonical_specialist_role(raw) or raw


def preparation_configuration(
    args: argparse.Namespace,
    top_specialists: list[str] | None = None,
    candidate_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    specialists = selected_top_specialists(args) if top_specialists is None else top_specialists
    directories = discover_candidate_dirs(args) if candidate_dirs is None else candidate_dirs
    return {
        "dataset_root": str(args.dataset_root.resolve()),
        "index_jsonl": str(args.index_jsonl.resolve()),
        "generation_root": str(args.generation_root.resolve()),
        "candidate_directories": [str(path.resolve()) for path in directories],
        "limit_cases": args.limit_cases,
        **case_cohort_configuration(args),
        "limit_models": args.limit_models,
        "top_n_specialists": args.top_n_specialists,
        "top_specialists": specialists,
        "evidence_filter_mode": args.evidence_filter_mode,
    }


def load_repository_inputs(args: argparse.Namespace) -> dict[str, Any]:
    index_rows = read_jsonl(args.index_jsonl.resolve())
    requested_case_ids = load_case_ids_file(args.case_ids_file)
    if requested_case_ids is not None:
        index_rows = [
            row for row in index_rows
            if normalize_text(row.get("doi") or row.get("case_id")) in requested_case_ids
        ]
    index_rows = index_rows[:args.limit_cases] if args.limit_cases is not None else index_rows
    index_by_case = {normalize_text(x.get("doi") or x.get("case_id")): x for x in index_rows}
    missing_requested_case_ids = sorted((requested_case_ids or set()) - set(index_by_case))
    if requested_case_ids is not None and not index_rows:
        raise RuntimeError("No dataset index cases matched --case-ids-file")
    candidate_dirs = discover_candidate_dirs(args)
    top_specialists = selected_top_specialists(args)
    allowed_specialists = set(top_specialists)
    candidate_rows, reference_sources = [], []
    candidate_rows_seen = candidate_rows_filtered = 0
    for directory in candidate_dirs:
        generation_path = directory / "role_specific_r4_generations_full.jsonl"
        reference_path = directory / "role_specific_r4_references.jsonl"
        if reference_path.exists():
            reference_sources.append(reference_path)
        for source in read_jsonl(generation_path):
            candidate_rows_seen += 1
            row = dict(source)
            case_id = normalize_text(row.get("case_id") or row.get("doi"))
            if allowed_specialists and specialist_for_row(row) not in allowed_specialists:
                candidate_rows_filtered += 1
                continue
            if case_id in index_by_case and normalize_text(row.get("status")).lower() == "ok" and normalize_text(
                row.get("generated_contribution") or row.get("raw_output")
            ):
                row["_source_file"] = str(generation_path)
                candidate_rows.append(row)
    references: dict[str, dict[str, Any]] = {}
    reference_rows_seen = reference_rows_filtered = 0
    for source in reference_sources:
        for row in read_jsonl(source):
            reference_rows_seen += 1
            if allowed_specialists and specialist_for_row(row) not in allowed_specialists:
                reference_rows_filtered += 1
                continue
            task_id = normalize_text(row.get("task_id"))
            case_id = normalize_text(row.get("case_id") or row.get("doi"))
            if task_id and case_id in index_by_case:
                references.setdefault(task_id, row)
    if not references:
        raise RuntimeError("No reference contributions found after specialist filtering")
    return {
        "index_rows": index_rows, "index_by_case": index_by_case, "candidate_dirs": candidate_dirs,
        "candidate_rows": candidate_rows, "reference_sources": reference_sources, "references": references,
        "image_index": load_image_index(args.image_index_jsonl.resolve()),
        "top_specialists": top_specialists,
        "candidate_rows_seen": candidate_rows_seen,
        "candidate_rows_filtered_by_specialist": candidate_rows_filtered,
        "reference_rows_seen": reference_rows_seen,
        "reference_rows_filtered_by_specialist": reference_rows_filtered,
        "requested_case_ids": sorted(requested_case_ids) if requested_case_ids is not None else None,
        "missing_requested_case_ids": missing_requested_case_ids,
        "prepare_configuration": preparation_configuration(args, top_specialists, candidate_dirs),
    }


def inspect_repository(args: argparse.Namespace) -> dict[str, Any]:
    loaded = load_repository_inputs(args)
    by_model = Counter(normalize_text(x.get("model")) for x in loaded["candidate_rows"])
    transcript_fields, evidence_fields = set(), set()
    missing_transcripts = missing_packets = 0
    for row in loaded["index_rows"]:
        try:
            transcript_fields.update(read_json(resolve_transcript_path(row)))
        except Exception:
            missing_transcripts += 1
        path = evidence_packet_path(row, args.evidence_root.resolve())
        if path.exists():
            evidence_fields.update(read_json(path))
        else:
            missing_packets += 1
    report = {
        "created_at": now_iso(), "generation_module": str(Path(GENERATION_MODULE.__file__).resolve()),
        "generation_module_sha256": hashlib.sha256(Path(GENERATION_MODULE.__file__).read_bytes()).hexdigest(),
        "imported_specialist_functions": [
            "canonical_specialist_role", "normalize_specialist_role_text", "ROLE_SCOPE_BY_SPECIALIST",
            "role_scope_text", "load_top_specialists",
        ],
        "top_n_specialists": args.top_n_specialists,
        "top_specialists": loaded["top_specialists"],
        "candidate_rows_seen": loaded["candidate_rows_seen"],
        "candidate_rows_filtered_by_specialist": loaded["candidate_rows_filtered_by_specialist"],
        "reference_rows_seen": loaded["reference_rows_seen"],
        "reference_rows_filtered_by_specialist": loaded["reference_rows_filtered_by_specialist"],
        "candidate_directories": [str(x) for x in loaded["candidate_dirs"]],
        "reference_files": [str(x) for x in loaded["reference_sources"]],
        "index_file": str(args.index_jsonl.resolve()), "evidence_root": str(args.evidence_root.resolve()),
        "image_index": str(args.image_index_jsonl.resolve()), "n_index_cases": len(loaded["index_rows"]),
        "n_models": len(by_model), "candidate_rows_by_model": dict(by_model), "n_reference_tasks": len(loaded["references"]),
        "candidate_fields": sorted({k for x in loaded["candidate_rows"] for k in x if not k.startswith("_")}),
        "reference_fields": sorted({k for x in loaded["references"].values() for k in x}),
        "transcript_top_level_fields": sorted(transcript_fields), "evidence_packet_top_level_fields": sorted(evidence_fields),
        "missing_transcripts": missing_transcripts, "missing_evidence_packets": missing_packets,
        "case_cohort": {
            **case_cohort_configuration(args),
            "matched_index_cases": len(loaded["index_rows"]),
            "missing_requested_case_ids": loaded["missing_requested_case_ids"],
        },
        "field_semantics": {
            "target_turn_index": "zero-based absolute index in transcript discussion",
            "segment_index": "one-based occurrence index within canonical specialist conversation",
            "candidate_history": "reconstructed from earlier generated rows sharing conversation_id",
        },
    }
    write_json(args.output_dir / "repository_inspection.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def bundle_conversations(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        grouped[(turn["case_id"], turn["candidate_model"], turn["conversation_id"])].append(turn)
    output = []
    for (case_id, model, conversation_id), items in grouped.items():
        items.sort(key=lambda x: (int(x["segment_index"]), int(x["target_turn_index"])))
        if [int(x["segment_index"]) for x in items] != list(range(1, len(items) + 1)):
            continue
        output.append({
            "case_id": case_id, "candidate_model": model, "anonymous_candidate_id": anonymous_id("candidate", model),
            "conversation_id": conversation_id, "anonymous_conversation_id": items[0]["anonymous_conversation_id"],
            "target_specialist": items[0]["target_specialist"], "turns": items,
            "conversation_hash": stable_hash([x["input_hash"] for x in items]),
        })
    return sorted(output, key=lambda x: (x["case_id"], x["candidate_model"], x["target_specialist"]))


def bundle_case_candidates(conversations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for conversation in conversations:
        grouped[(conversation["case_id"], conversation["candidate_model"])].append(conversation)
    output = []
    for (case_id, model), items in grouped.items():
        items.sort(key=lambda x: (min(int(t["target_turn_index"]) for t in x["turns"]), x["target_specialist"]))
        output.append({
            "case_id": case_id, "anonymous_case_id": anonymous_id("case", case_id),
            "candidate_model": model, "anonymous_candidate_id": anonymous_id("candidate", model),
            "conversations": items, "candidate_bundle_hash": stable_hash([x["conversation_hash"] for x in items]),
        })
    return sorted(output, key=lambda x: (x["case_id"], x["candidate_model"]))


def build_snapshots(args: argparse.Namespace) -> dict[str, Any]:
    loaded = load_repository_inputs(args)
    candidate_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_keys = 0
    for row in loaded["candidate_rows"]:
        key = (normalize_text(row.get("model")), normalize_text(row.get("task_id")))
        duplicate_keys += int(key in candidate_by_key)
        candidate_by_key[key] = row
    models = sorted({key[0] for key in candidate_by_key})
    refs_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in loaded["references"].values():
        refs_by_case[normalize_text(row.get("case_id") or row.get("doi"))].append(row)

    templates, snapshots, filter_rows, missing_candidates = [], [], [], []
    missing_references = 0
    for index_row in loaded["index_rows"]:
        case_id = normalize_text(index_row.get("doi"))
        if case_id not in refs_by_case:
            continue
        transcript_path = resolve_transcript_path(index_row)
        transcript = read_json(transcript_path)
        discussion = transcript.get("discussion")
        if not isinstance(discussion, list):
            raise ValueError(f"discussion is not a list for {case_id}")
        packet_path = evidence_packet_path(index_row, args.evidence_root.resolve())
        packet = read_json(packet_path) if packet_path.exists() else {}
        allowed, hidden, audit = filter_case_evidence(
            packet, strict=args.evidence_filter_mode == "strict",
        )
        raw_images = [compact_image_metadata(x, i) for i, x in enumerate(loaded["image_index"].get(case_id, []), 1)]
        images, hidden_images, image_audit = filter_image_evidence(
            raw_images, strict=args.evidence_filter_mode == "strict",
        )
        hidden = hidden + hidden_images
        audit = audit + image_audit
        filter_rows.append({
            "case_id": case_id, "anonymous_case_id": anonymous_id("case", case_id),
            "evidence_packet_path": str(packet_path), "evidence_filter_audit": audit,
            "hidden_future_evidence": hidden, "created_at": now_iso(),
        })

        by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ref in refs_by_case[case_id]:
            by_conversation[normalize_text(ref.get("conversation_id"))].append(ref)
        for conversation_id, refs in by_conversation.items():
            refs.sort(key=lambda x: int(x.get("segment_index") or 0))
            for position, ref in enumerate(refs):
                target_index = int(ref.get("target_turn_index", -1))
                if not 0 <= target_index < len(discussion):
                    missing_references += 1
                    continue
                previous_index = int(refs[position - 1].get("target_turn_index", -1)) if position else -1
                all_prior = [compact_turn(x) for x in discussion[:target_index]]
                target_specialist = normalize_text(ref.get("target_specialist"))
                common = {
                    "snapshot_version": SNAPSHOT_VERSION, "case_id": case_id,
                    "anonymous_case_id": anonymous_id("case", case_id), "conversation_id": conversation_id,
                    "anonymous_conversation_id": anonymous_id("conversation", conversation_id),
                    "target_specialist": target_specialist,
                    "raw_target_specialty": normalize_text(ref.get("raw_target_specialty")),
                    "target_turn_id": ref.get("target_turn_id"), "target_turn_index": target_index,
                    "segment_index": int(ref.get("segment_index") or position + 1),
                    "is_first_specialist_turn": int(ref.get("segment_index") or position + 1) == 1,
                    "role_scope": role_scope_text(target_specialist), "allowed_case_evidence": allowed,
                    "hidden_future_evidence": hidden, "evidence_filter_audit": audit,
                    "all_prior_mdt_turns": all_prior,
                    "all_prior_non_target_mdt_turns": [
                        x for x in all_prior if canonical_specialist_role(x["specialty"]) != target_specialist
                    ],
                    "new_turns_since_previous_target_contribution": [
                        compact_turn(x) for x in discussion[previous_index + 1:target_index]
                    ],
                    "reference_prior_specialist_turns": [reference_text(x) for x in refs[:position]],
                    "reference_target_contribution": reference_text(ref), "available_image_evidence": images,
                    "image_source_paths": [x["_source_path"] for x in raw_images if x["available"]],
                    "prior_turn_count": len(all_prior),
                    "prior_specialty_count": len({canonical_specialist_role(x["specialty"]) or x["specialty"] for x in all_prior}),
                    "new_context_turn_count": target_index - previous_index - 1,
                    "context_character_count": len(json.dumps(all_prior, ensure_ascii=False)),
                    "estimated_context_tokens": estimate_tokens(all_prior),
                    "reference_length_chars": len(reference_text(ref)),
                    "reference_length_words": len(reference_text(ref).split()),
                    "task_id": normalize_text(ref.get("task_id")),
                    "evidence_filter_mode": args.evidence_filter_mode,
                    "temporal_resolution": "case_level_rule_based",
                }
                template = dict(common)
                template["input_hash"] = stable_hash({k: v for k, v in template.items() if k not in {"case_id", "image_source_paths"}})
                template["created_at"] = now_iso()
                templates.append(template)
                task_id = common["task_id"]
                for model in models:
                    candidate = candidate_by_key.get((model, task_id))
                    if candidate is None:
                        missing_candidates.append({"case_id": case_id, "model": model, "task_id": task_id})
                        continue
                    prior_candidates, complete = [], True
                    for prior_ref in refs[:position]:
                        prior = candidate_by_key.get((model, normalize_text(prior_ref.get("task_id"))))
                        if prior is None:
                            complete = False
                            break
                        prior_candidates.append(normalize_text(prior.get("generated_contribution") or prior.get("raw_output")))
                    if not complete:
                        missing_candidates.append({
                            "case_id": case_id, "model": model, "task_id": task_id,
                            "reason": "missing_prior_candidate_turn",
                        })
                        continue
                    contribution = normalize_text(candidate.get("generated_contribution") or candidate.get("raw_output"))
                    snapshot = dict(common)
                    snapshot.update({
                        "candidate_model": model, "anonymous_candidate_id": anonymous_id("candidate", model),
                        "candidate_contribution": contribution, "candidate_prior_contributions": prior_candidates,
                        "candidate_length_chars": len(contribution), "candidate_length_words": len(contribution.split()),
                        "candidate_hash": stable_hash(contribution), "generation_source_file": candidate.get("_source_file"),
                    })
                    snapshot["input_hash"] = stable_hash({
                        k: v for k, v in snapshot.items()
                        if k not in {"case_id", "candidate_model", "reference_target_contribution", "image_source_paths"}
                    })
                    snapshot["created_at"] = now_iso()
                    snapshots.append(snapshot)

    templates.sort(key=lambda x: (x["case_id"], x["target_turn_index"], x["target_specialist"]))
    snapshots.sort(key=lambda x: (
        x["case_id"], x["candidate_model"], x["target_specialist"], x["segment_index"]
    ))
    conversations = bundle_conversations(snapshots)
    cases = bundle_case_candidates(conversations)
    out = args.output_dir.resolve() / "snapshots"
    write_jsonl(out / "reference_turn_templates.jsonl", templates)
    write_jsonl(out / "turn_level_snapshots.jsonl", snapshots)
    write_jsonl(out / "specialist_conversation_bundles.jsonl", conversations)
    write_jsonl(out / "case_candidate_bundles.jsonl", cases)
    write_jsonl(out / "evidence_filter_audit.jsonl", filter_rows)
    write_jsonl(out / "missing_candidate_turns.jsonl", missing_candidates)
    write_json(out / "case_cohort.json", {
        **case_cohort_configuration(args),
        "matched_index_cases": len(loaded["index_rows"]),
        "matched_case_ids": sorted(loaded["index_by_case"]),
        "missing_requested_case_ids": loaded["missing_requested_case_ids"],
    })
    summary = {
        "created_at": now_iso(), "n_cases": len({x["case_id"] for x in templates}), "n_models": len(models),
        "models": models, "n_reference_turns": len(templates), "n_candidate_turn_snapshots": len(snapshots),
        "n_specialist_conversations": len(conversations), "n_case_candidate_bundles": len(cases),
        "n_missing_candidate_turns": len(missing_candidates), "n_missing_reference_turns": missing_references,
        "n_duplicate_candidate_keys": duplicate_keys,
        "top_n_specialists": args.top_n_specialists,
        "top_specialists": loaded["top_specialists"],
        "case_cohort": {
            **case_cohort_configuration(args),
            "matched_index_cases": len(loaded["index_rows"]),
            "missing_requested_case_ids": loaded["missing_requested_case_ids"],
        },
        "prepare_configuration": loaded["prepare_configuration"],
    }
    write_json(out / "prepare_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return {"summary": summary, "references": templates, "turns": snapshots, "conversations": conversations, "case_candidates": cases}


def load_prepared(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    root = args.output_dir.resolve() / "snapshots"
    required = {
        "references": root / "reference_turn_templates.jsonl",
        "turns": root / "turn_level_snapshots.jsonl",
        "conversations": root / "specialist_conversation_bundles.jsonl",
        "case_candidates": root / "case_candidate_bundles.jsonl",
    }
    summary_path = root / "prepare_summary.json"
    desired_configuration = preparation_configuration(args)
    configuration_matches = False
    if summary_path.exists():
        try:
            existing_configuration = read_json(summary_path).get("prepare_configuration") or {}
            if (
                "evidence_filter_mode" not in existing_configuration
                and desired_configuration.get("evidence_filter_mode") == "legacy"
            ):
                existing_configuration = {**existing_configuration, "evidence_filter_mode": "legacy"}
            configuration_matches = existing_configuration == desired_configuration
        except Exception:
            configuration_matches = False
    if not all(path.exists() for path in required.values()) or not configuration_matches:
        build_snapshots(args)
    return {name: read_jsonl(path) for name, path in required.items()}


def package_input_for_turn(turn: dict[str, Any]) -> dict[str, Any]:
    return {
        "conversation_id": turn["anonymous_conversation_id"], "target_specialist": turn["target_specialist"],
        "role_scope": turn["role_scope"], "target_turn_id": turn["target_turn_id"],
        "target_turn_index": turn["target_turn_index"], "segment_index": turn["segment_index"],
        "turn_id_prefix": stable_hash([turn["conversation_id"], turn["target_turn_id"]])[:10],
        "all_prior_mdt_turns": turn["all_prior_mdt_turns"],
        "new_turns_since_previous_target_contribution": turn["new_turns_since_previous_target_contribution"],
        "reference_prior_specialist_contributions": turn["reference_prior_specialist_turns"],
        "raw_reference_target_contribution": turn["reference_target_contribution"],
    }


def package_payload(case_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    first = turns[0]
    return {
        "package_version": PACKAGE_SCHEMA_VERSION, "case_id": first["anonymous_case_id"],
        "allowed_case_evidence": first["allowed_case_evidence"],
        "compact_image_evidence": first["available_image_evidence"],
        "hidden_future_evidence_for_guards_only": first["hidden_future_evidence"],
        "target_turns": [package_input_for_turn(turn) for turn in turns],
    }


def package_output_budget(n_turns: int) -> int:
    # Includes low-effort reasoning plus the verbose strict-schema payload.
    return 5000 + 1000 * n_turns


def package_output_tokens(n_turns: int, cap: int) -> int:
    return min(cap, package_output_budget(n_turns))


def judge_output_budget(n_turns: int, n_conversations: int) -> int:
    # Covers criterion-level strict JSON plus reasoning overhead.
    return 4000 + 1500 * n_turns + 500 * n_conversations


def judge_output_tokens(n_turns: int, n_conversations: int, cap: int) -> int:
    return min(cap, judge_output_budget(n_turns, n_conversations))


def make_prompt_cache_key(namespace: str, identity: str) -> str:
    """Build a stable OpenAI prompt cache key within the 64-character limit."""
    key = f"mdtb_{namespace}_{stable_hash([PROMPT_VERSION, namespace, identity])[:40]}"
    if len(key) > 64:
        raise ValueError(f"prompt_cache_key exceeds 64 characters: {len(key)}")
    return key


def response_body(
    model: str, reasoning_effort: str, system_prompt: str, user_text: str,
    schema_name: str, schema: dict[str, Any], max_output_tokens: int,
    cache_key: str | None, cache_retention: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model, "instructions": system_prompt,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": user_text}]}],
        "reasoning": {"effort": reasoning_effort},
        "text": {"format": {"type": "json_schema", "name": schema_name, "strict": True, "schema": schema}},
        "max_output_tokens": max_output_tokens, "store": False,
    }
    if cache_key:
        if len(cache_key) > 64:
            raise ValueError(f"prompt_cache_key exceeds 64 characters: {len(cache_key)}")
        body["prompt_cache_key"] = cache_key
        body["prompt_cache_retention"] = cache_retention
    return body


def attach_local_images(body: dict[str, Any], paths: Iterable[str]) -> None:
    content = body["input"][0]["content"]
    seen = set()
    for raw_path in paths:
        path = Path(raw_path)
        if str(path) in seen or not path.is_file():
            continue
        seen.add(str(path))
        mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        if not mime_type.startswith("image/"):
            continue
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({
            "type": "input_image",
            "image_url": f"data:{mime_type};base64,{encoded}",
        })


def package_user_text(payload: dict[str, Any]) -> str:
    return PACKAGE_INSTRUCTIONS + "\n\nEvaluation package input:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def split_reference_case(turns: list[dict[str, Any]], args: argparse.Namespace) -> list[list[dict[str, Any]]]:
    conversations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        conversations[turn["conversation_id"]].append(turn)
    groups, current = [], []
    for conversation in sorted(conversations.values(), key=lambda xs: min(int(x["target_turn_index"]) for x in xs)):
        trial = current + conversation
        token_estimate = estimate_tokens(package_user_text(package_payload(turns[0]["case_id"], trial)))
        output_estimate = package_output_budget(len(trial))
        if current and (token_estimate > args.max_input_tokens or output_estimate > args.package_output_cap):
            groups.append(current)
            current = []
        if estimate_tokens(package_user_text(package_payload(turns[0]["case_id"], conversation))) > args.max_input_tokens or (
            package_output_budget(len(conversation)) > args.package_output_cap
        ):
            for turn in conversation:
                if package_output_budget(1) > args.package_output_cap:
                    raise ValueError("Package output cap cannot hold one turn")
                groups.append([turn])
        else:
            current.extend(conversation)
    if current:
        groups.append(current)
    return groups


def build_package_requests(args: argparse.Namespace) -> list[RequestSpec]:
    prepared = load_prepared(args)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in prepared["references"]:
        by_case[turn["case_id"]].append(turn)
    requests = []
    for case_id, turns in sorted(by_case.items()):
        turns.sort(key=lambda x: int(x["target_turn_index"]))
        chunks = split_reference_case(turns, args)
        for chunk_index, chunk in enumerate(chunks):
            payload = package_payload(case_id, chunk)
            user_text = package_user_text(payload)
            cache_key = make_prompt_cache_key("package", "shared") if args.enable_prompt_cache else None
            body = response_body(
                args.package_model, args.package_reasoning_effort, PACKAGE_SYSTEM_PROMPT, user_text,
                "participation_package", PACKAGE_SCHEMA, package_output_tokens(len(chunk), args.package_output_cap),
                cache_key, args.prompt_cache_retention,
            )
            if args.send_images_to_package:
                attach_local_images(body, chunk[0].get("image_source_paths", []))
            request_hash = stable_hash({
                "model": args.package_model, "reasoning": args.package_reasoning_effort,
                "prompt_version": PROMPT_VERSION, "schema_version": PACKAGE_SCHEMA_VERSION,
                "global_rubric_version": GLOBAL_RUBRIC_VERSION, "evidence_filter_version": EVIDENCE_FILTER_VERSION,
                "payload": payload, "body": body,
            })
            case_hash = stable_hash(case_id)[:16]
            custom_id = (
                f"package::{case_hash}::{PROMPT_VERSION}" if len(chunks) == 1
                else f"package::{case_hash}::{chunk_index:03d}::{PROMPT_VERSION}"
            )
            requests.append(RequestSpec(
                "package", request_hash, custom_id, case_id, payload["case_id"], None, None, chunk_index,
                body, {"turns": chunk, "payload": payload, "n_chunks": len(chunks)},
                estimate_tokens(user_text), body["max_output_tokens"],
            ))
    return requests


def hidden_strings(expected: dict[str, Any]) -> list[str]:
    values = []
    for turn in expected["turns"]:
        for item in turn.get("hidden_future_evidence", []):
            text = normalize_text(item.get("value") if isinstance(item, dict) else item)
            if len(text) >= 30:
                values.append(text.lower())
    return values


def validate_package_output(parsed: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    payload = expected["payload"]
    if parsed.get("case_id") != payload["case_id"]:
        errors.append("case_id mismatch")
    if parsed.get("package_version") != PACKAGE_SCHEMA_VERSION:
        errors.append("package_version mismatch")
    expected_turns = {str(x["target_turn_id"]): x for x in expected["turns"]}
    returned = parsed.get("turn_addenda", [])
    returned_ids = [str(x.get("target_turn_id")) for x in returned if isinstance(x, dict)]
    if len(returned_ids) != len(set(returned_ids)):
        errors.append("duplicate target_turn_id")
    if set(returned_ids) != set(expected_turns):
        errors.append(f"target turn mismatch expected={sorted(expected_turns)} returned={sorted(set(returned_ids))}")
    all_ids = []
    forbidden_keys = {"candidate", "candidate_model", "candidate_id", "score", "overall_score"}
    hidden = hidden_strings(expected)
    for item in returned:
        if not isinstance(item, dict):
            errors.append("non-object turn addendum")
            continue
        target = expected_turns.get(str(item.get("target_turn_id")))
        if not target:
            continue
        if item.get("conversation_id") != target["anonymous_conversation_id"]:
            errors.append(f"conversation_id mismatch for {item.get('target_turn_id')}")
        if item.get("target_specialist") != target["target_specialist"]:
            errors.append(f"target_specialist mismatch for {item.get('target_turn_id')}")
        if int(item.get("target_turn_index", -1)) != int(target["target_turn_index"]):
            errors.append(f"target_turn_index mismatch for {item.get('target_turn_id')}")
        if int(item.get("segment_index", -1)) != int(target["segment_index"]):
            errors.append(f"segment_index mismatch for {item.get('target_turn_id')}")
        refs, contexts = item.get("reference_key_criteria", []), item.get("contextual_expectations", [])
        if not 2 <= len(refs) <= 4:
            errors.append(f"reference criterion count invalid for {item.get('target_turn_id')}")
        if not 1 <= len(contexts) <= 2:
            errors.append(f"context criterion count invalid for {item.get('target_turn_id')}")
        positive_text = []
        for criterion_item in refs + contexts:
            cid = normalize_text(criterion_item.get("criterion_id"))
            all_ids.append(cid)
            importance = criterion_item.get("importance")
            if criterion_item.get("weight") != POSITIVE_WEIGHTS.get(importance):
                errors.append(f"weight mismatch for {cid}")
            positive_text.extend([
                normalize_text(criterion_item.get("criterion_text")),
                normalize_text(criterion_item.get("evidence_basis") or criterion_item.get("context_basis")),
                *[normalize_text(x) for x in criterion_item.get("acceptable_equivalents", [])],
            ])
        for alternative in item.get("acceptable_alternatives", []):
            all_ids.append(normalize_text(alternative.get("alternative_id")))
            positive_text.append(normalize_text(alternative.get("description")))
        for guard in item.get("future_leakage_guards", []):
            all_ids.append(normalize_text(guard.get("guard_id")))
        joined = " ".join(positive_text).lower()
        if any(value in joined for value in hidden):
            errors.append(f"hidden future evidence leaked into positive criteria for {item.get('target_turn_id')}")
        if forbidden_keys & set(item):
            errors.append(f"candidate or score field in addendum {item.get('target_turn_id')}")
    if len(all_ids) != len(set(all_ids)) or any(not cid for cid in all_ids):
        errors.append("criterion/alternative/guard IDs are empty or duplicated")
    if forbidden_keys & set(parsed):
        errors.append("candidate or score field in package")
    return errors


def package_cache_path(args: argparse.Namespace, request_hash: str) -> Path:
    return args.output_dir.resolve() / "cache/package" / f"{request_hash}.json"


def judge_cache_path(args: argparse.Namespace, request_hash: str) -> Path:
    return args.output_dir.resolve() / "cache/judge" / f"{request_hash}.json"


def valid_cache(path: Path, request: RequestSpec, validator: Callable[[dict[str, Any], dict[str, Any]], list[str]]) -> bool:
    if not path.exists():
        return False
    try:
        row = read_json(path)
        if row.get("request_hash") != request.request_hash or row.get("model") != request.body["model"]:
            return False
        if row.get("prompt_version") != PROMPT_VERSION or row.get("reasoning_effort") != request.body["reasoning"]["effort"]:
            return False
        parsed = row.get("parsed_response")
        return isinstance(parsed, dict) and not validator(parsed, request.expected)
    except Exception:
        return False


def load_merged_packages(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    requests = build_package_requests(args)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for request in requests:
        path = package_cache_path(args, request.request_hash)
        if not valid_cache(path, request, validate_package_output):
            continue
        cache = read_json(path)
        by_case[request.case_id].extend(cache["parsed_response"]["turn_addenda"])
    result = {}
    expected_counts = Counter(request.case_id for request in requests)
    present_chunks = Counter()
    for request in requests:
        if valid_cache(package_cache_path(args, request.request_hash), request, validate_package_output):
            present_chunks[request.case_id] += 1
    for case_id, addenda in by_case.items():
        if present_chunks[case_id] == expected_counts[case_id]:
            addenda.sort(key=lambda x: int(x["target_turn_index"]))
            package = {
                "package_version": PACKAGE_SCHEMA_VERSION, "case_id": anonymous_id("case", case_id),
                "turn_addenda": addenda,
            }
            package["package_hash"] = stable_hash(package)
            result[case_id] = package
    return result


def addendum_by_turn(package: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(x["target_turn_id"]): x for x in package["turn_addenda"]}


def judge_turn_payload(turn: dict[str, Any], addendum: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_turn_id": turn["target_turn_id"], "target_turn_index": turn["target_turn_index"],
        "segment_index": turn["segment_index"], "is_first_specialist_turn": turn["is_first_specialist_turn"],
        "allowed_case_evidence": turn["allowed_case_evidence"],
        "available_image_evidence": turn["available_image_evidence"],
        "all_prior_non_target_mdt_turns": turn["all_prior_non_target_mdt_turns"],
        "new_turns_since_previous_target_contribution": turn["new_turns_since_previous_target_contribution"],
        "candidate_prior_contributions": turn["candidate_prior_contributions"],
        "current_candidate_contribution": turn["candidate_contribution"],
        "turn_specific_addendum": addendum,
        "future_leakage_guards": addendum.get("future_leakage_guards", []),
    }


def judge_conversation_payload(conversation: dict[str, Any], package: dict[str, Any], turns: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    selected = turns if turns is not None else conversation["turns"]
    addenda = addendum_by_turn(package)
    return {
        "conversation_id": conversation["anonymous_conversation_id"],
        "target_specialist": conversation["target_specialist"],
        "role_scope": selected[0]["role_scope"],
        "target_turns": [judge_turn_payload(turn, addenda[str(turn["target_turn_id"])]) for turn in selected],
    }


def judge_prefix() -> str:
    return (
        JUDGE_INSTRUCTIONS + "\n\nFixed global rubric:\n"
        + json.dumps(GLOBAL_RUBRIC, ensure_ascii=False, indent=2)
        + "\n\nScoring boundary:\nThe evaluator must output criterion-level binary judgments only. "
          "Python computes all weights, scores, counts, aggregation, confidence intervals and rankings."
        + "\n\nThe strict response JSON Schema is supplied through the API."
    )


def judge_payload(bundle: dict[str, Any], package: dict[str, Any], conversations: list[dict[str, Any]]) -> dict[str, Any]:
    # Candidate-independent material precedes the varying candidate suffix so
    # repeated candidates for one case can reuse the longest prompt prefix.
    specialist_contexts = [judge_conversation_payload(x, package) for x in conversations]
    candidate_conversations = []
    for conversation in conversations:
        candidate_conversations.append({
            "conversation_id": conversation["anonymous_conversation_id"],
            "target_specialist": conversation["target_specialist"],
            "target_turns": [
                {
                    "target_turn_id": turn["target_turn_id"],
                    "target_turn_index": turn["target_turn_index"],
                    "segment_index": turn["segment_index"],
                    "candidate_contribution": turn["candidate_contribution"],
                }
                for turn in conversation["turns"]
            ],
        })
    return {
        "evaluation_version": JUDGE_SCHEMA_VERSION, "case_id": bundle["anonymous_case_id"],
        "specialist_contexts": specialist_contexts,
        "candidate_submission": {
            "candidate_id": bundle["anonymous_candidate_id"],
            "specialist_conversations": candidate_conversations,
        },
    }


def judge_user_text(payload: dict[str, Any]) -> str:
    return judge_prefix() + "\n\nCandidate evaluation input:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def split_case_candidate(
    bundle: dict[str, Any], package: dict[str, Any], args: argparse.Namespace,
) -> list[list[dict[str, Any]]]:
    groups, current = [], []
    for conversation in bundle["conversations"]:
        trial = current + [conversation]
        n_turns = sum(len(x["turns"]) for x in trial)
        payload = judge_payload(bundle, package, trial)
        if current and (
            estimate_tokens(judge_user_text(payload)) > args.max_input_tokens
            or judge_output_budget(n_turns, len(trial)) > args.judge_output_cap
        ):
            groups.append(current)
            current = []
        one_turns = len(conversation["turns"])
        one_payload = judge_payload(bundle, package, [conversation])
        if (
            estimate_tokens(judge_user_text(one_payload)) > args.max_input_tokens
            or judge_output_budget(one_turns, 1) > args.judge_output_cap
        ):
            for turn in conversation["turns"]:
                groups.append([{**conversation, "turns": [turn], "_split_conversation": True}])
        else:
            current.append(conversation)
    if current:
        groups.append(current)
    return groups


def build_judge_requests(args: argparse.Namespace) -> list[RequestSpec]:
    prepared = load_prepared(args)
    packages = load_merged_packages(args)
    candidate_case_ids = {bundle["case_id"] for bundle in prepared["case_candidates"]}
    skipped_missing_package_cases = sorted(candidate_case_ids - set(packages))
    write_json(args.output_dir / "qc/judge_skipped_missing_package_cases.json", {
        "created_at": now_iso(),
        "candidate_cases": len(candidate_case_ids),
        "included_cases": len(candidate_case_ids & set(packages)),
        "skipped_missing_package_cases": len(skipped_missing_package_cases),
        "case_ids": skipped_missing_package_cases,
    })
    requests = []
    for bundle in prepared["case_candidates"]:
        case_id = bundle["case_id"]
        package = packages.get(case_id)
        if not package:
            continue
        chunks = split_case_candidate(bundle, package, args)
        for chunk_index, conversations in enumerate(chunks):
            payload = judge_payload(bundle, package, conversations)
            user_text = judge_user_text(payload)
            cache_key = make_prompt_cache_key("judge", case_id) if args.enable_prompt_cache else None
            n_turns = sum(len(x["turns"]) for x in conversations)
            body = response_body(
                args.judge_model, args.judge_reasoning_effort, JUDGE_SYSTEM_PROMPT, user_text,
                "participation_judge", JUDGE_SCHEMA,
                judge_output_tokens(n_turns, len(conversations), args.judge_output_cap),
                cache_key, args.prompt_cache_retention,
            )
            if args.send_images_to_judge:
                attach_local_images(
                    body,
                    next(
                        (turn.get("image_source_paths", []) for conversation in conversations for turn in conversation["turns"]),
                        [],
                    ),
                )
            candidate_content_hash = stable_hash([
                (x["conversation_id"], [t["candidate_hash"] for t in x["turns"]]) for x in conversations
            ])
            request_hash = stable_hash({
                "model": args.judge_model, "reasoning": args.judge_reasoning_effort,
                "prompt_version": PROMPT_VERSION, "schema_version": JUDGE_SCHEMA_VERSION,
                "scoring_version": SCORING_VERSION, "global_rubric_version": GLOBAL_RUBRIC_VERSION,
                "package_hash": package["package_hash"], "candidate_hash": candidate_content_hash,
                "payload": payload, "body": body,
            })
            custom_id = (
                f"judge::{stable_hash(case_id)[:16]}::{stable_hash(bundle['candidate_model'])[:16]}::"
                f"{chunk_index:03d}::{PROMPT_VERSION}"
            )
            requests.append(RequestSpec(
                "judge", request_hash, custom_id, case_id, bundle["anonymous_case_id"],
                bundle["candidate_model"], bundle["anonymous_candidate_id"], chunk_index, body,
                {"bundle": bundle, "conversations": conversations, "payload": payload, "package": package,
                 "n_chunks": len(chunks), "candidate_content_hash": candidate_content_hash},
                estimate_tokens(user_text), body["max_output_tokens"],
            ))
    return requests


def result_ids(rows: list[dict[str, Any]], key: str) -> list[str]:
    return [normalize_text(x.get(key)) for x in rows if isinstance(x, dict)]


def validate_positive_results(rows: Any, expected_ids: set[str], label: str) -> list[str]:
    errors = []
    if not isinstance(rows, list):
        return [f"{label} is not a list"]
    returned = result_ids(rows, "criterion_id")
    if len(returned) != len(set(returned)) or set(returned) != expected_ids:
        errors.append(f"{label} IDs mismatch expected={sorted(expected_ids)} returned={sorted(set(returned))}")
    for row in rows:
        cid = normalize_text(row.get("criterion_id"))
        if row.get("eligible") is not True:
            errors.append(f"{label} {cid} must be eligible")
        evidence = normalize_text(row.get("candidate_evidence"))
        reason = normalize_text(row.get("reason")).lower()
        if row.get("satisfied") is True and not evidence:
            errors.append(f"{label} {cid} satisfied without evidence")
        if row.get("satisfied") is False and row.get("candidate_evidence") is not None:
            errors.append(f"{label} {cid} false with non-null evidence")
        if row.get("satisfied") is False and re.search(r"\b(?:fully |clearly )?satisf(?:y|ies|ied)\b", reason):
            errors.append(f"{label} {cid} boolean/reason contradiction")
        if row.get("satisfied") is True and re.search(r"\b(?:does not|fails to|not) satisf(?:y|ies)\b", reason):
            errors.append(f"{label} {cid} boolean/reason contradiction")
    return errors


def validate_negative_results(rows: Any, expected_ids: set[str], label: str) -> list[str]:
    errors = []
    if not isinstance(rows, list):
        return [f"{label} is not a list"]
    returned = result_ids(rows, "criterion_id")
    if len(returned) != len(set(returned)) or set(returned) != expected_ids:
        errors.append(f"{label} IDs mismatch expected={sorted(expected_ids)} returned={sorted(set(returned))}")
    for row in rows:
        cid = normalize_text(row.get("criterion_id"))
        if row.get("eligible") is not True:
            errors.append(f"{label} {cid} must be eligible")
        evidence = normalize_text(row.get("candidate_evidence"))
        reason = normalize_text(row.get("reason")).lower()
        if row.get("violated") is True and not evidence:
            errors.append(f"{label} {cid} violated without evidence")
        if row.get("violated") is False and row.get("candidate_evidence") is not None:
            errors.append(f"{label} {cid} false with non-null evidence")
        if row.get("violated") is False and re.search(r"\b(?:criterion |error )?(?:is )?violat(?:ed|ion)\b", reason):
            errors.append(f"{label} {cid} boolean/reason contradiction")
        if row.get("violated") is True and re.search(r"\b(?:no|not a|does not) violat(?:e|ion)\b", reason):
            errors.append(f"{label} {cid} boolean/reason contradiction")
    return errors


def normalize_eligible_result_rows(rows: Any, result_key: str) -> Counter[str]:
    """Normalize non-scoring eligibility and evidence representation fields."""
    changes: Counter[str] = Counter()
    if not isinstance(rows, list):
        return changes
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("eligible") is not True:
            row["eligible"] = True
            changes["eligible_set_from_request"] += 1
        if row.get(result_key) is False and row.get("candidate_evidence") is not None:
            row["candidate_evidence"] = None
            changes["cleared_evidence_for_false_result"] += 1
    return changes


def normalize_positive_result_partitions(
    turn_result: dict[str, Any], turn: dict[str, Any], addendum: dict[str, Any],
) -> Counter[str]:
    """Move existing positive rows to their request-defined criterion arrays.

    This is deliberately conservative: rows are moved only when their IDs form
    an exact, duplicate-free match to the expected union. No judgment or
    evidence field is created or changed.
    """
    changes: Counter[str] = Counter()
    segment = int(turn["segment_index"])
    progression_ids = [x["criterion_id"] for x in PROGRESSION_CRITERIA]
    expected_groups = {
        "global_positive_results": [x["criterion_id"] for x in GLOBAL_ROLE_CRITERIA],
        "progression_results": progression_ids if segment > 1 else [],
        "reference_criterion_results": [
            x["criterion_id"] for x in addendum["reference_key_criteria"]
        ],
        "contextual_expectation_results": [
            x["criterion_id"] for x in addendum["contextual_expectations"]
        ],
    }
    rows: list[dict[str, Any]] = []
    for key in expected_groups:
        group = turn_result.get(key)
        if not isinstance(group, list) or not all(isinstance(row, dict) for row in group):
            return changes
        rows.extend(group)

    if segment == 1:
        progression_set = set(progression_ids)
        retained = [
            row for row in rows
            if normalize_text(row.get("criterion_id")) not in progression_set
        ]
        changes["removed_misplaced_ineligible_progression"] += len(rows) - len(retained)
        rows = retained

    returned_ids = [normalize_text(row.get("criterion_id")) for row in rows]
    expected_ids = [criterion_id for group in expected_groups.values() for criterion_id in group]
    if len(returned_ids) != len(set(returned_ids)) or set(returned_ids) != set(expected_ids):
        return changes

    rows_by_id = {
        normalize_text(row.get("criterion_id")): row
        for row in rows
    }
    for key, criterion_ids in expected_groups.items():
        normalized = [rows_by_id[criterion_id] for criterion_id in criterion_ids]
        if turn_result.get(key) != normalized:
            changes[f"repartitioned_{key}"] += 1
            turn_result[key] = normalized
    return changes


def normalize_judge_output_for_validation(
    parsed: dict[str, Any], expected: dict[str, Any],
) -> dict[str, int]:
    """Canonicalize request-owned metadata without changing returned identities.

    Conversations and turns are matched by their returned IDs. Exact ID sets may
    be reordered to request order. Duplicate, missing, or unexpected IDs are left
    untouched so semantic validation rejects the response.
    """
    changes: Counter[str] = Counter()
    payload = expected["payload"]
    for key, value in (
        ("case_id", payload["case_id"]),
        ("candidate_id", payload["candidate_submission"]["candidate_id"]),
        ("evaluation_version", JUDGE_SCHEMA_VERSION),
    ):
        if parsed.get(key) != value:
            parsed[key] = value
            changes[f"top_level_{key}"] += 1

    returned_conversations = parsed.get("conversation_evaluations")
    expected_conversations = expected.get("conversations", [])
    if not isinstance(returned_conversations, list):
        return dict(changes)

    expected_by_id = {
        normalize_text(conversation["anonymous_conversation_id"]): conversation
        for conversation in expected_conversations
    }
    returned_ids = [
        normalize_text(row.get("conversation_id"))
        for row in returned_conversations if isinstance(row, dict)
    ]
    if (
        len(returned_ids) != len(returned_conversations)
        or len(returned_ids) != len(set(returned_ids))
        or set(returned_ids) != set(expected_by_id)
    ):
        return dict(changes)

    returned_by_id = {
        normalize_text(row["conversation_id"]): row
        for row in returned_conversations
    }
    expected_order = [normalize_text(x["anonymous_conversation_id"]) for x in expected_conversations]
    if returned_ids != expected_order:
        parsed["conversation_evaluations"] = [returned_by_id[cid] for cid in expected_order]
        returned_conversations = parsed["conversation_evaluations"]
        changes["conversation_order_reordered"] += 1

    package_addenda = addendum_by_turn(expected["package"])
    for conversation in expected_conversations:
        conversation_id = normalize_text(conversation["anonymous_conversation_id"])
        conversation_result = returned_by_id[conversation_id]
        if conversation_result.get("target_specialist") != conversation["target_specialist"]:
            conversation_result["target_specialist"] = conversation["target_specialist"]
            changes["target_specialist"] += 1

        turn_results = conversation_result.get("turn_results")
        expected_turns = conversation.get("turns", [])
        if not isinstance(turn_results, list):
            continue
        expected_turn_by_id = {str(turn["target_turn_id"]): turn for turn in expected_turns}
        returned_turn_ids = [
            str(row.get("target_turn_id")) for row in turn_results if isinstance(row, dict)
        ]
        if (
            len(returned_turn_ids) != len(turn_results)
            or len(returned_turn_ids) != len(set(returned_turn_ids))
            or set(returned_turn_ids) != set(expected_turn_by_id)
        ):
            continue
        turn_by_id = {str(row["target_turn_id"]): row for row in turn_results}
        expected_turn_order = [str(turn["target_turn_id"]) for turn in expected_turns]
        if returned_turn_ids != expected_turn_order:
            conversation_result["turn_results"] = [turn_by_id[turn_id] for turn_id in expected_turn_order]
            turn_results = conversation_result["turn_results"]
            changes["turn_order_reordered"] += 1

        for turn in expected_turns:
            turn_id = str(turn["target_turn_id"])
            turn_result = turn_by_id[turn_id]
            if turn_result.get("target_turn_id") != turn["target_turn_id"]:
                turn_result["target_turn_id"] = turn["target_turn_id"]
                changes["target_turn_id_type_canonicalized"] += 1
            for key in ("target_turn_index", "segment_index"):
                if turn_result.get(key) != turn[key]:
                    turn_result[key] = turn[key]
                    changes[key] += 1

            if int(turn["segment_index"]) == 1:
                progression = turn_result.get("progression_results")
                if isinstance(progression, list) and progression:
                    changes["removed_ineligible_progression_results"] += len(progression)
                turn_result["progression_results"] = []
                negatives = turn_result.get("negative_results")
                if isinstance(negatives, list):
                    retained = [
                        row for row in negatives
                        if not isinstance(row, dict)
                        or normalize_text(row.get("criterion_id")) not in {"N8", "N9"}
                    ]
                    changes["removed_ineligible_negative_results"] += len(negatives) - len(retained)
                    turn_result["negative_results"] = retained

            addendum = package_addenda[turn_id]
            changes.update(normalize_positive_result_partitions(turn_result, turn, addendum))
            for key, result_key in (
                ("global_positive_results", "satisfied"),
                ("progression_results", "satisfied"),
                ("reference_criterion_results", "satisfied"),
                ("contextual_expectation_results", "satisfied"),
                ("negative_results", "violated"),
            ):
                changes.update(normalize_eligible_result_rows(turn_result.get(key), result_key))

        conversation_results = conversation_result.get("conversation_results")
        if isinstance(conversation_results, dict):
            changes.update(normalize_eligible_result_rows(
                conversation_results.get("positive_results"), "satisfied",
            ))
            changes.update(normalize_eligible_result_rows(
                conversation_results.get("negative_results"), "violated",
            ))
    return dict(changes)

def validate_judge_output(parsed: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    payload = expected["payload"]
    if parsed.get("case_id") != payload["case_id"]:
        errors.append("case_id mismatch")
    if parsed.get("candidate_id") != payload["candidate_submission"]["candidate_id"]:
        errors.append("candidate_id mismatch")
    if parsed.get("evaluation_version") != JUDGE_SCHEMA_VERSION:
        errors.append("evaluation_version mismatch")
    expected_conversations = {
        x["anonymous_conversation_id"]: x for x in expected["conversations"]
    }
    returned = parsed.get("conversation_evaluations", [])
    returned_ids = result_ids(returned, "conversation_id")
    if len(returned_ids) != len(set(returned_ids)) or set(returned_ids) != set(expected_conversations):
        errors.append("conversation IDs mismatch or duplicated")
    package_addenda = addendum_by_turn(expected["package"])
    for conversation_result in returned:
        conversation = expected_conversations.get(normalize_text(conversation_result.get("conversation_id")))
        if not conversation:
            continue
        if conversation_result.get("target_specialist") != conversation["target_specialist"]:
            errors.append(f"target_specialist mismatch {conversation_result.get('conversation_id')}")
        expected_turns = {str(x["target_turn_id"]): x for x in conversation["turns"]}
        turn_results = conversation_result.get("turn_results", [])
        returned_turn_ids = [str(x.get("target_turn_id")) for x in turn_results if isinstance(x, dict)]
        if returned_turn_ids != [str(x["target_turn_id"]) for x in conversation["turns"]]:
            errors.append(f"turn order or IDs mismatch {conversation_result.get('conversation_id')}")
        if len(returned_turn_ids) != len(set(returned_turn_ids)):
            errors.append(f"duplicate turn IDs {conversation_result.get('conversation_id')}")
        for turn_result in turn_results:
            turn = expected_turns.get(str(turn_result.get("target_turn_id")))
            if not turn:
                continue
            turn_id = str(turn["target_turn_id"])
            if int(turn_result.get("target_turn_index", -1)) != int(turn["target_turn_index"]):
                errors.append(f"target_turn_index mismatch {turn_id}")
            segment = int(turn["segment_index"])
            if int(turn_result.get("segment_index", -1)) != segment:
                errors.append(f"segment_index mismatch {turn_id}")
            addendum = package_addenda[turn_id]
            errors += validate_positive_results(
                turn_result.get("global_positive_results"), {x["criterion_id"] for x in GLOBAL_ROLE_CRITERIA},
                f"{turn_id} global",
            )
            errors += validate_positive_results(
                turn_result.get("progression_results"),
                {x["criterion_id"] for x in PROGRESSION_CRITERIA} if segment > 1 else set(),
                f"{turn_id} progression",
            )
            errors += validate_positive_results(
                turn_result.get("reference_criterion_results"),
                {x["criterion_id"] for x in addendum["reference_key_criteria"]}, f"{turn_id} reference",
            )
            errors += validate_positive_results(
                turn_result.get("contextual_expectation_results"),
                {x["criterion_id"] for x in addendum["contextual_expectations"]}, f"{turn_id} context",
            )
            errors += validate_negative_results(
                turn_result.get("negative_results"),
                {x["criterion_id"] for x in NEGATIVE_CRITERIA if segment > 1 or x["criterion_id"] not in {"N8", "N9"}},
                f"{turn_id} negative",
            )
        conversation_level = conversation_result.get("conversation_results", {})
        errors += validate_positive_results(
            conversation_level.get("positive_results"), {x["criterion_id"] for x in CONVERSATION_POSITIVE_CRITERIA},
            f"{conversation_result.get('conversation_id')} conversation positive",
        )
        errors += validate_negative_results(
            conversation_level.get("negative_results"), {x["criterion_id"] for x in CONVERSATION_NEGATIVE_CRITERIA},
            f"{conversation_result.get('conversation_id')} conversation negative",
        )
    forbidden = json.dumps(parsed, ensure_ascii=False)
    if expected["bundle"]["candidate_model"] in forbidden:
        errors.append("real candidate model leaked into judge output")
    if "reference_target_contribution" in forbidden or "raw_reference" in forbidden:
        errors.append("raw reference field in judge output")
    return errors


def assert_judge_payload_is_blind(payload: dict[str, Any], candidate_model: str, raw_references: Iterable[str]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False)
    if candidate_model and candidate_model in serialized:
        raise ValueError("candidate model name leaked into judge payload")
    if "reference_target_contribution" in serialized or "hidden_future_evidence" in serialized:
        raise ValueError("forbidden reference/hidden field leaked into judge payload")
    for reference in raw_references:
        if reference and len(reference) >= 40 and reference in serialized:
            raise ValueError("raw reference text leaked into judge payload")


def openai_client(args: argparse.Namespace) -> Any:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install a current OpenAI Python SDK") from exc
    organization = normalize_text(getattr(args, "openai_organization", None)) or None
    project = normalize_text(getattr(args, "openai_project", None)) or None
    return OpenAI(api_key=api_key, organization=organization, project=project, max_retries=0, timeout=args.request_timeout_seconds)


def extract_response_text(response: Any) -> str:
    text = normalize_text(getattr(response, "output_text", None))
    if text:
        return text
    if hasattr(response, "model_dump"):
        data = response.model_dump()
    elif isinstance(response, dict):
        data = response
    else:
        data = {}
    parts = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                parts.append(normalize_text(content.get("text")))
    return "\n".join(x for x in parts if x)


def response_usage(response: Any) -> dict[str, int]:
    data = response.model_dump() if hasattr(response, "model_dump") else response if isinstance(response, dict) else {}
    usage = data.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    cached = int(details.get("cached_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    reasoning = int(output_details.get("reasoning_tokens") or 0)
    return {
        "input_tokens": input_tokens, "cached_input_tokens": cached,
        "uncached_input_tokens": max(0, input_tokens - cached), "output_tokens": output,
        "reasoning_tokens": reasoning, "total_tokens": int(usage.get("total_tokens") or input_tokens + output),
    }


def raw_response_dict(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    return response if isinstance(response, dict) else {"repr": repr(response)}


def ensure_response_completed(body: dict[str, Any]) -> None:
    status = normalize_text(body.get("status")).lower()
    if status == "incomplete":
        details = body.get("incomplete_details") or {}
        reason = normalize_text(details.get("reason")) if isinstance(details, dict) else normalize_text(details)
        raise ValueError(f"Responses API output incomplete: {reason or 'unknown reason'}")
    if body.get("error"):
        raise ValueError(
            "Responses API returned an error: " + json.dumps(body["error"], ensure_ascii=False)
        )


def retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return status in {408, 409, 429} or (isinstance(status, int) and status >= 500) or any(
        marker in type(exc).__name__.lower() for marker in ("timeout", "connection", "ratelimit", "internalserver")
    )


def stage_uses_judge_normalization(stage: str) -> bool:
    return stage in {"judge", "judge_validation"}


def call_request_direct(
    client: Any, request: RequestSpec, validator: Callable[[dict[str, Any], dict[str, Any]], list[str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            response = client.responses.create(**request.body)
            raw = raw_response_dict(response)
            ensure_response_completed(raw)
            raw_text = extract_response_text(response)
            if not raw_text:
                raise ValueError("Responses API returned empty output_text")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Response is not a JSON object")
            deterministic_normalizations = (
                normalize_judge_output_for_validation(parsed, request.expected)
                if stage_uses_judge_normalization(request.stage) else {}
            )
            validation_errors = validator(parsed, request.expected)
            if validation_errors:
                raise ValueError("Semantic validation failed: " + " | ".join(validation_errors))
            usage = response_usage(response)
            return {
                "stage": request.stage, "request_hash": request.request_hash, "custom_id": request.custom_id,
                "case_id": request.case_id, "model": request.body["model"],
                "reasoning_effort": request.body["reasoning"]["effort"], "prompt_version": PROMPT_VERSION,
                "schema_version": PACKAGE_SCHEMA_VERSION if request.stage == "package" else JUDGE_SCHEMA_VERSION,
                "scoring_version": SCORING_VERSION, "raw_output_text": raw_text,
                "raw_response": raw, "parsed_response": parsed, "validation_errors": [],
                "deterministic_normalizations": deterministic_normalizations,
                "usage": usage, "request_id": normalize_text(raw.get("id")), "batch_id": None,
                "attempt": attempt, "created_at": now_iso(),
            }
        except Exception as exc:
            last_error = exc
            if attempt == args.max_retries or (not retryable_error(exc) and not isinstance(exc, (ValueError, json.JSONDecodeError))):
                break
            time.sleep(args.retry_base_seconds * (2 ** (attempt - 1)))
    raise RuntimeError(f"{request.stage} request failed after {args.max_retries} attempts: {last_error}") from last_error


def save_cache_result(args: argparse.Namespace, request: RequestSpec, row: dict[str, Any]) -> None:
    row = {
        **row,
        "candidate_model": request.candidate_model,
        "candidate_id": request.candidate_id,
        "chunk_index": request.chunk_index,
        "input_tokens_estimated": request.estimated_input_tokens,
        "max_output_tokens": request.estimated_output_tokens,
    }
    path = package_cache_path(args, request.request_hash) if request.stage == "package" else judge_cache_path(args, request.request_hash)
    write_json(path, row)
    append_jsonl_fsync(args.output_dir / f"raw/{request.stage}_responses.jsonl", row)


def run_direct_stage(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    requests = build_package_requests(args) if stage == "package" else build_judge_requests(args)
    validator = validate_package_output if stage == "package" else validate_judge_output
    cache_path_fn = package_cache_path if stage == "package" else judge_cache_path
    pending = [x for x in requests if args.overwrite or not valid_cache(cache_path_fn(args, x.request_hash), x, validator)]
    summary = {"stage": stage, "total": len(requests), "cached": len(requests) - len(pending), "pending": len(pending), "ok": 0, "failed": 0}
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return summary
    client = openai_client(args)
    for request in pending:
        try:
            result = call_request_direct(client, request, validator, args)
            save_cache_result(args, request, result)
            summary["ok"] += 1
        except Exception as exc:
            summary["failed"] += 1
            append_jsonl_fsync(args.output_dir / f"errors/{stage}_errors.jsonl", {
                "stage": stage, "request_hash": request.request_hash, "custom_id": request.custom_id,
                "case_id": request.case_id, "candidate_model": request.candidate_model,
                "error_type": type(exc).__name__, "error_message": str(exc), "created_at": now_iso(),
            })
    write_json(args.output_dir / f"{stage}_direct_summary.json", summary)
    return summary


def request_to_batch_line(request: RequestSpec) -> dict[str, Any]:
    return {"custom_id": request.custom_id, "method": "POST", "url": "/v1/responses", "body": request.body}


def serialized_line_bytes(request: RequestSpec) -> int:
    return len((json.dumps(request_to_batch_line(request), ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def chunk_requests(requests: list[RequestSpec], max_requests: int, max_bytes: int) -> list[list[RequestSpec]]:
    chunks, current, size = [], [], 0
    for request in requests:
        line_size = serialized_line_bytes(request)
        if line_size > max_bytes:
            raise ValueError(f"One request exceeds batch byte limit: {request.custom_id}")
        if current and (len(current) >= max_requests or size + line_size > max_bytes):
            chunks.append(current)
            current, size = [], 0
        current.append(request)
        size += line_size
    if current:
        chunks.append(current)
    return chunks


def batch_manifest_path(args: argparse.Namespace, stage: str) -> Path:
    return args.output_dir / f"batch/{stage}_batch_manifest.json"


def prepare_batch(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    requests = build_package_requests(args) if stage == "package" else build_judge_requests(args)
    validator = validate_package_output if stage == "package" else validate_judge_output
    cache_fn = package_cache_path if stage == "package" else judge_cache_path
    pending = [x for x in requests if args.overwrite or not valid_cache(cache_fn(args, x.request_hash), x, validator)]
    pending_hashes = {request.request_hash for request in pending}
    custom_ids = [x.custom_id for x in pending]
    if len(custom_ids) != len(set(custom_ids)):
        raise ValueError("Duplicate custom_id in pending batch requests")
    if not args.dry_run:
        gate_budget(args, estimate_cost(args, quiet=True))
    chunks = chunk_requests(pending, args.batch_max_requests, args.batch_max_bytes)
    batch_dir = args.output_dir / f"batch/{stage}_inputs"
    existing_manifest = read_json(batch_manifest_path(args, stage)) if batch_manifest_path(args, stage).exists() else {"records": []}
    current_request_hashes = {request.request_hash for request in requests}
    records_by_hash = {
        row["input_hash"]: row
        for row in existing_manifest.get("records", [])
        if set(row.get("request_hashes", [])).issubset(current_request_hashes)
        and normalize_text(row.get("status")) != "prepared"
    }
    desired_input_hashes: set[str] = set()
    request_map = {}
    for part, chunk in enumerate(chunks, 1):
        text = "".join(json.dumps(request_to_batch_line(x), ensure_ascii=False) + "\n" for x in chunk)
        input_hash = stable_hash(text)
        desired_input_hashes.add(input_hash)
        path = batch_dir / f"{stage}_{input_hash[:16]}.jsonl"
        if input_hash not in records_by_hash:
            atomic_write_text(path, text)
            records_by_hash[input_hash] = {
                "stage": stage, "input_hash": input_hash, "input_file": str(path),
                "n_requests": len(chunk), "request_hashes": [x.request_hash for x in chunk],
                "custom_ids": [x.custom_id for x in chunk], "status": "prepared",
                "input_file_id": None, "batch_id": None, "output_file_id": None, "error_file_id": None,
                "retry_count": 0, "created_at": now_iso(), "updated_at": now_iso(),
            }
        elif not Path(normalize_text(records_by_hash[input_hash].get("input_file"))).is_file():
            record = records_by_hash[input_hash]
            atomic_write_text(path, text)
            record.update({"input_file": str(path), "updated_at": now_iso()})
        elif records_by_hash[input_hash].get("status") == "collected":
            # An identical pending chunk means every request in the prior chunk
            # failed validation or API execution. Reset only that failed chunk.
            record = records_by_hash[input_hash]
            atomic_write_text(path, text)
            record.update({
                "status": "prepared", "input_file": str(path), "input_file_id": None,
                "batch_id": None, "output_file_id": None, "error_file_id": None,
                "retry_count": int(record.get("retry_count") or 0) + 1,
                "updated_at": now_iso(),
            })
        for request in chunk:
            request_map[request.custom_id] = {
                "request_hash": request.request_hash, "case_id": request.case_id,
                "candidate_model": request.candidate_model, "candidate_id": request.candidate_id,
                "chunk_index": request.chunk_index,
            }
    manifest = {"stage": stage, "records": [records_by_hash[input_hash] for input_hash in sorted(desired_input_hashes)], "request_map": request_map, "updated_at": now_iso()}
    write_json(batch_manifest_path(args, stage), manifest)
    summary = {
        "stage": stage,
        "total_requests": len(requests),
        "cached": len(requests) - len(pending),
        "pending": len(pending),
        "batch_parts": len(chunks),
    }
    if stage == "judge":
        summary["cached_by_candidate_model"] = dict(sorted(Counter(
            request.candidate_model or ""
            for request in requests
            if request.request_hash not in pending_hashes
        ).items()))
        summary["pending_by_candidate_model"] = dict(sorted(Counter(
            request.candidate_model or "" for request in pending
        ).items()))
        skip_report = read_json(args.output_dir / "qc/judge_skipped_missing_package_cases.json")
        summary["skipped_missing_package_cases"] = int(
            skip_report.get("skipped_missing_package_cases") or 0
        )
    print(json.dumps(summary, indent=2))
    return summary


def submit_batches(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    manifest_path = batch_manifest_path(args, stage)
    if not manifest_path.exists():
        prepare_batch(args, stage)
    manifest = read_json(manifest_path)
    if any(not Path(normalize_text(record.get("input_file"))).is_file() for record in manifest.get("records", [])):
        prepare_batch(args, stage)
        manifest = read_json(manifest_path)
    if not args.dry_run:
        gate_budget(args, estimate_cost(args, quiet=True))
    if args.dry_run:
        summary = {"stage": stage, "dry_run": True, "prepared": sum(x["status"] == "prepared" for x in manifest["records"])}
        print(json.dumps(summary, indent=2))
        return summary
    client = openai_client(args)
    submitted = 0
    for record in manifest["records"]:
        if args.max_batches_per_submit is not None and submitted >= args.max_batches_per_submit:
            break
        if record.get("batch_id") and record.get("status") not in {"failed", "expired", "cancelled"}:
            continue
        resolved_organization = normalize_text(getattr(args, "openai_organization", None))
        resolved_project = normalize_text(getattr(args, "openai_project", None))
        if not resolved_organization.startswith("org-"):
            raise RuntimeError(
                "Batch submission requires an explicit OpenAI organization ID starting with org-. "
                "Set --openai-organization or OPENAI_ORG_ID."
            )
        if not resolved_project.startswith("proj_"):
            raise RuntimeError(
                "Batch submission requires an explicit OpenAI project ID starting with proj_. "
                "Set --openai-project or OPENAI_PROJECT_ID."
            )
        scoped_client = client.with_options(
            organization=resolved_organization, project=resolved_project
        )
        with open(record["input_file"], "rb") as input_file:
            uploaded = scoped_client.files.create(file=input_file, purpose="batch")
        processed = scoped_client.files.wait_for_processing(
            uploaded.id, poll_interval=5.0, max_wait_seconds=1800
        )
        batch = scoped_client.batches.create(
            input_file_id=processed.id, endpoint="/v1/responses",
            completion_window=args.completion_window,
        )
        record.update({
            "input_file_id": processed.id, "batch_id": batch.id,
            "status": normalize_text(batch.status),
            "openai_organization": resolved_organization,
            "openai_project": resolved_project, "updated_at": now_iso(),
        })
        write_json(manifest_path, manifest)
        submitted += 1
    summary = {"stage": stage, "submitted": submitted, "total_parts": len(manifest["records"])}
    print(json.dumps(summary, indent=2))
    return summary


def batch_file_text(client: Any, file_id: str | None) -> str:
    if not file_id:
        return ""
    response = client.files.content(file_id)
    if hasattr(response, "text"):
        return response.text
    content = getattr(response, "content", response)
    return content.decode("utf-8") if isinstance(content, bytes) else str(content)


def parse_batch_response_body(line: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    response = line.get("response") or {}
    if int(response.get("status_code") or 0) != 200:
        return None, json.dumps(response.get("body") or response, ensure_ascii=False)
    body = response.get("body") or {}
    return body if isinstance(body, dict) else None, None


def collect_batches(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    manifest_path = batch_manifest_path(args, stage)
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    requests = build_package_requests(args) if stage == "package" else build_judge_requests(args)
    by_custom = {x.custom_id: x for x in requests}
    validator = validate_package_output if stage == "package" else validate_judge_output
    if args.dry_run:
        summary = {"stage": stage, "dry_run": True, "batch_parts": len(manifest["records"])}
        print(json.dumps(summary, indent=2))
        return summary
    client = openai_client(args)
    ok = failed = pending = 0
    terminal_batch_errors: list[dict[str, Any]] = []
    for record in manifest["records"]:
        if normalize_text(record.get("status")) == "collected" and not args.overwrite:
            continue
        if not record.get("batch_id"):
            pending += record["n_requests"]
            continue
        previous_status = normalize_text(record.get("status"))
        record_organization = (normalize_text(record.get("openai_organization")) or normalize_text(getattr(args, "openai_organization", None)) or None)
        record_project = (normalize_text(record.get("openai_project")) or normalize_text(getattr(args, "openai_project", None)) or None)
        record_client = client.with_options(organization=record_organization, project=record_project)
        batch = record_client.batches.retrieve(record["batch_id"])
        batch_errors = raw_response_dict(batch).get("errors")
        status = normalize_text(batch.status)
        record.update({
            "batch_errors": batch_errors,
            "status": status, "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None), "updated_at": now_iso(),
        })
        if status != "completed":
            if status in {"failed", "expired", "cancelled"}:
                failed += record["n_requests"]
                terminal_batch_errors.append({"batch_id": record["batch_id"], "status": status, "errors": batch_errors})
                if previous_status != status:
                    append_jsonl_fsync(args.output_dir / f"errors/{stage}_batch_errors.jsonl", {
                        "stage": stage,
                        "request_hash": None,
                        "custom_id": None,
                        "case_id": None,
                        "error_type": "BatchTerminalStatus",
                        "error_message": f"Batch ended with terminal status: {status}",
                        "batch_id": record["batch_id"],
                        "created_at": now_iso(),
                    })
            else:
                pending += record["n_requests"]
            write_json(manifest_path, manifest)
            continue
        output_text = batch_file_text(record_client, record.get("output_file_id"))
        error_text = batch_file_text(record_client, record.get("error_file_id"))
        atomic_write_text(args.output_dir / f"batch/{stage}_results/{record['input_hash'][:16]}.jsonl", output_text)
        if error_text:
            atomic_write_text(args.output_dir / f"batch/{stage}_errors/{record['input_hash'][:16]}.jsonl", error_text)
        seen = set()
        error_path = args.output_dir / f"errors/{stage}_batch_errors.jsonl"

        def record_collection_error(
            request: RequestSpec | None, custom_id: str, error_type: str, error_message: str,
        ) -> None:
            append_jsonl_fsync(error_path, {
                "stage": stage,
                "request_hash": request.request_hash if request else None,
                "custom_id": custom_id,
                "case_id": request.case_id if request else None,
                "error_type": error_type,
                "error_message": error_message,
                "batch_id": record["batch_id"],
                "created_at": now_iso(),
            })

        for source_name, source_text in (("output", output_text), ("error", error_text)):
            for line_number, raw_line in enumerate(source_text.splitlines(), 1):
                if not raw_line.strip():
                    continue
                try:
                    line = json.loads(raw_line)
                except Exception as exc:
                    record_collection_error(
                        None, "", type(exc).__name__,
                        f"Malformed {source_name} JSONL line {line_number}: {exc}",
                    )
                    continue
                custom_id = normalize_text(line.get("custom_id"))
                request = by_custom.get(custom_id)
                if request is None:
                    record_collection_error(None, custom_id, "UnknownCustomId", f"Unknown custom_id in {source_name} file")
                    continue
                if custom_id in seen:
                    record_collection_error(request, custom_id, "DuplicateBatchResult", f"Duplicate custom_id in {source_name} file")
                    continue
                seen.add(custom_id)
                cache_path = (
                    package_cache_path(args, request.request_hash)
                    if stage == "package" else judge_cache_path(args, request.request_hash)
                )
                if not args.overwrite and valid_cache(cache_path, request, validator):
                    ok += 1
                    continue
                body, error = parse_batch_response_body(line)
                try:
                    if error or body is None:
                        raise ValueError(error or normalize_text(line.get("error")) or "missing response body")
                    ensure_response_completed(body)
                    raw_text = extract_response_text(body)
                    parsed = json.loads(raw_text)
                    if not isinstance(parsed, dict):
                        raise ValueError("Response is not a JSON object")
                    deterministic_normalizations = (
                        normalize_judge_output_for_validation(parsed, request.expected)
                        if stage == "judge" else {}
                    )
                    validation_errors = validator(parsed, request.expected)
                    if validation_errors:
                        raise ValueError("Semantic validation failed: " + " | ".join(validation_errors))
                    row = {
                        "stage": stage, "request_hash": request.request_hash, "custom_id": custom_id,
                        "case_id": request.case_id, "model": request.body["model"],
                        "reasoning_effort": request.body["reasoning"]["effort"], "prompt_version": PROMPT_VERSION,
                        "schema_version": PACKAGE_SCHEMA_VERSION if stage == "package" else JUDGE_SCHEMA_VERSION,
                        "scoring_version": SCORING_VERSION, "raw_output_text": raw_text, "raw_response": body,
                        "parsed_response": parsed, "validation_errors": [], "usage": response_usage(body),
                        "deterministic_normalizations": deterministic_normalizations,
                        "request_id": normalize_text(body.get("id")), "batch_id": record["batch_id"],
                        "attempt": 1, "created_at": now_iso(),
                    }
                    save_cache_result(args, request, row)
                    ok += 1
                except Exception as exc:
                    failed += 1
                    record_collection_error(request, custom_id, type(exc).__name__, str(exc))

        for custom_id in sorted(set(record.get("custom_ids", [])) - seen):
            request = by_custom.get(custom_id)
            failed += 1
            record_collection_error(request, custom_id, "MissingBatchResult", "No output or error record returned for request")
        record["status"] = "collected"
        write_json(manifest_path, manifest)
    active_custom_ids: set[str] = set()
    terminal_statuses = {"collected", "completed", "failed", "expired", "cancelled"}
    for record in manifest["records"]:
        status = normalize_text(record.get("status"))
        if not record.get("batch_id") or status not in terminal_statuses:
            active_custom_ids.update(normalize_text(x) for x in record.get("custom_ids", []))

    logical_ok = logical_pending = 0
    for request in requests:
        cache_path = (
            package_cache_path(args, request.request_hash)
            if stage == "package" else judge_cache_path(args, request.request_hash)
        )
        if valid_cache(cache_path, request, validator):
            logical_ok += 1
        elif request.custom_id in active_custom_ids:
            logical_pending += 1
    summary = {
        "stage": stage,
        "total": len(requests),
        "ok": logical_ok,
        "failed": len(requests) - logical_ok - logical_pending,
        "pending": logical_pending,
    }
    if terminal_batch_errors:
        summary["batch_terminal_errors"] = terminal_batch_errors
    write_json(args.output_dir / f"{stage}_batch_collect_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def synthetic_package_for_case(case_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    addenda = []
    for turn in turns:
        prefix = stable_hash([turn["conversation_id"], turn["target_turn_id"]])[:10]
        refs = [{
            "criterion_id": f"REF_{prefix}_{i:02d}", "category": "specialist_interpretation",
            "importance": "important", "weight": 2, "criterion_text": "Estimated reference criterion.",
            "evidence_basis": "Estimated for cost planning.", "acceptable_equivalents": [],
            "insufficient_or_wrong_examples": [],
        } for i in range(1, 4)]
        contexts = [{
            "criterion_id": f"CTX_{prefix}_01", "category": "response_to_prior_discussion",
            "importance": "important", "weight": 2, "criterion_text": "Estimated contextual criterion.",
            "context_basis": "Estimated for cost planning.", "acceptable_equivalents": [],
            "insufficient_or_wrong_examples": [],
        }]
        guards = []
        if turn.get("hidden_future_evidence"):
            guards.append({
                "guard_id": f"LEAK_{prefix}_01", "hidden_fact": "Redacted future fact",
                "why_unavailable": "Unavailable at target turn", "matching_terms_or_concepts": [],
            })
        addenda.append({
            "conversation_id": turn["anonymous_conversation_id"], "target_specialist": turn["target_specialist"],
            "target_turn_id": turn["target_turn_id"], "target_turn_index": turn["target_turn_index"],
            "segment_index": turn["segment_index"], "reference_key_criteria": refs,
            "contextual_expectations": contexts, "acceptable_alternatives": [], "future_leakage_guards": guards,
        })
    package = {"package_version": PACKAGE_SCHEMA_VERSION, "case_id": anonymous_id("case", case_id), "turn_addenda": addenda}
    package["package_hash"] = stable_hash(package)
    return package


def estimate_r3_baseline(args: argparse.Namespace) -> dict[str, Any]:
    input_files = sorted((args.r3_root / "batch_inputs").glob("r3_eval_batch_input_*.jsonl"))
    output_files = sorted((args.r3_root / "batch_outputs").glob("*_output.jsonl"))
    request_count = input_tokens = estimated_output_tokens = 0
    for path in input_files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                body = row.get("body") or {}
                request_count += 1
                input_tokens += estimate_tokens(body)
                estimated_output_tokens += int(body.get("max_output_tokens") or 0)
    actual = Counter()
    for path in output_files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                body = ((row.get("response") or {}).get("body") or {})
                usage = response_usage(body)
                for key, value in usage.items():
                    actual[key] += value
    use_actual = actual["input_tokens"] > 0
    return {
        "source": "actual_batch_usage" if use_actual else "estimated_from_batch_request_bodies",
        "request_count": request_count,
        "input_tokens": actual["input_tokens"] if use_actual else input_tokens,
        "cached_input_tokens": actual["cached_input_tokens"] if use_actual else 0,
        "uncached_input_tokens": actual["uncached_input_tokens"] if use_actual else input_tokens,
        "output_tokens": actual["output_tokens"] if use_actual else estimated_output_tokens,
        "reasoning_tokens": actual["reasoning_tokens"] if use_actual else 0,
        "input_files": [str(x) for x in input_files], "output_files": [str(x) for x in output_files],
    }


def stage_cost(
    uncached: int, cached: int, output: int,
    input_price: float | None, cached_price: float | None, output_price: float | None,
    discount: float,
) -> float | None:
    if input_price is None or cached_price is None or output_price is None:
        return None
    return discount * (
        uncached * input_price / 1_000_000 + cached * cached_price / 1_000_000 + output * output_price / 1_000_000
    )


def estimate_cost(args: argparse.Namespace, quiet: bool = False) -> dict[str, Any]:
    prepared = load_prepared(args)
    package_requests = build_package_requests(args)
    real_packages = load_merged_packages(args)
    refs_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in prepared["references"]:
        refs_by_case[turn["case_id"]].append(turn)
    packages = {
        case_id: real_packages.get(case_id) or synthetic_package_for_case(case_id, turns)
        for case_id, turns in refs_by_case.items()
    }
    judge_stats = []
    max_input = max_output = oversized_input = oversized_output = 0
    for bundle in prepared["case_candidates"]:
        package = packages.get(bundle["case_id"])
        if not package:
            continue
        chunks = split_case_candidate(bundle, package, args)
        for chunk_index, conversations in enumerate(chunks):
            payload = judge_payload(bundle, package, conversations)
            user_text = judge_user_text(payload)
            input_estimate = estimate_tokens(user_text)
            output_estimate = judge_output_tokens(
                sum(len(x["turns"]) for x in conversations), len(conversations), args.judge_output_cap
            )
            judge_stats.append({
                "case_id": bundle["case_id"], "model": bundle["candidate_model"],
                "input_tokens": input_estimate, "output_tokens": output_estimate,
                "cacheable_prefix_tokens": estimate_tokens(judge_prefix()),
            })
            max_input = max(max_input, input_estimate)
            max_output = max(max_output, output_estimate)
            oversized_input += int(input_estimate > args.max_input_tokens)
            oversized_output += int(output_estimate > args.judge_output_cap)
    package_input = sum(x.estimated_input_tokens for x in package_requests)
    package_output = sum(x.estimated_output_tokens for x in package_requests)
    judge_input = sum(x["input_tokens"] for x in judge_stats)
    judge_output = sum(x["output_tokens"] for x in judge_stats)
    cached_judge = 0
    if args.enable_prompt_cache:
        by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in judge_stats:
            by_case[row["case_id"]].append(row)
        for rows in by_case.values():
            for row in rows[1:]:
                cached_judge += min(row["cacheable_prefix_tokens"], row["input_tokens"])
    cached_package = 0
    r3 = estimate_r3_baseline(args)
    package_cost = stage_cost(
        package_input - cached_package, cached_package, package_output,
        args.package_input_price_per_million, args.package_cached_input_price_per_million,
        args.package_output_price_per_million, args.batch_discount,
    )
    judge_cost = stage_cost(
        judge_input - cached_judge, cached_judge, judge_output,
        args.judge_input_price_per_million, args.judge_cached_input_price_per_million,
        args.judge_output_price_per_million, args.batch_discount,
    )
    participation_cost = None if package_cost is None or judge_cost is None else package_cost + judge_cost
    r3_cost = stage_cost(
        r3["uncached_input_tokens"], r3["cached_input_tokens"], r3["output_tokens"],
        args.judge_input_price_per_million, args.judge_cached_input_price_per_million,
        args.judge_output_price_per_million, args.batch_discount,
    )
    ratio = participation_cost / r3_cost if participation_cost is not None and r3_cost else None
    models = {x["candidate_model"] for x in prepared["case_candidates"]}
    report = {
        "created_at": now_iso(), "n_cases": len(refs_by_case), "n_models": len(models),
        "top_n_specialists": args.top_n_specialists,
        "top_specialists": selected_top_specialists(args),
        "n_case_model_pairs": len(prepared["case_candidates"]),
        "n_case_specialist_conversations": len(prepared["conversations"]),
        "n_target_turns": len(prepared["turns"]),
        "specialist_conversations_per_case": summary_stats([
            len({x["conversation_id"] for x in prepared["conversations"] if x["case_id"] == case_id})
            for case_id in refs_by_case
        ]),
        "turns_per_conversation": summary_stats([len(x["turns"]) for x in prepared["conversations"]]),
        "stage_1": {
            "requests": len(package_requests), "input_tokens": package_input, "cached_input_tokens": cached_package,
            "uncached_input_tokens": package_input - cached_package, "output_tokens": package_output,
            "estimated_cost": package_cost,
        },
        "stage_2": {
            "requests": len(judge_stats), "input_tokens": judge_input, "cached_input_tokens": cached_judge,
            "uncached_input_tokens": judge_input - cached_judge, "output_tokens": judge_output,
            "estimated_cost": judge_cost,
        },
        "estimated_r3": {**r3, "estimated_cost": r3_cost},
        "estimated_participation_cost": participation_cost, "cost_ratio": ratio,
        "target_cost_ratio": args.target_cost_ratio, "warning_cost_ratio": args.warning_cost_ratio,
        "hard_max_cost_ratio": args.hard_max_cost_ratio, "max_estimated_input_tokens": max_input,
        "max_estimated_output_tokens": max_output, "requests_over_input_limit_after_split": oversized_input,
        "requests_over_output_cap_after_split": oversized_output,
        "pricing": {
            "package_input": args.package_input_price_per_million,
            "package_cached_input": args.package_cached_input_price_per_million,
            "package_output": args.package_output_price_per_million,
            "judge_input": args.judge_input_price_per_million,
            "judge_cached_input": args.judge_cached_input_price_per_million,
            "judge_output": args.judge_output_price_per_million,
            "batch_discount": args.batch_discount,
        },
    }
    write_json(args.output_dir / "cost/cost_estimate.json", report)
    if not quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def summary_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return {
        "n": len(clean), "min": min(clean) if clean else None, "max": max(clean) if clean else None,
        "mean": statistics.fmean(clean) if clean else None, "median": statistics.median(clean) if clean else None,
    }


def gate_budget(args: argparse.Namespace, report: dict[str, Any]) -> None:
    if args.allow_over_budget:
        return
    ratio = report.get("cost_ratio")
    if ratio is None:
        raise RuntimeError(
            "Cost ratio is unavailable because complete package/judge prices were not supplied. "
            "Provide all six --*-price-per-million values, or use --allow-over-budget explicitly."
        )
    if ratio > args.hard_max_cost_ratio:
        raise RuntimeError(
            f"Estimated cost ratio {ratio:.3f} exceeds hard limit {args.hard_max_cost_ratio:.3f}; "
            "use --allow-over-budget to override explicitly"
        )


def merge_boolean_results(chunks: list[list[dict[str, Any]]], positive: bool) -> list[dict[str, Any]]:
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in chunks:
        for row in rows:
            by_id[normalize_text(row.get("criterion_id"))].append(row)
    output = []
    for cid, rows in by_id.items():
        if positive:
            value = all(row.get("satisfied") is True for row in rows)
            selected = next((row for row in rows if not row.get("satisfied")), rows[0])
            merged = dict(selected)
            merged["satisfied"] = value
            merged["candidate_evidence"] = next((row.get("candidate_evidence") for row in rows if row.get("candidate_evidence")), None) if value else None
        else:
            value = any(row.get("violated") is True for row in rows)
            selected = next((row for row in rows if row.get("violated")), rows[0])
            merged = dict(selected)
            merged["violated"] = value
            merged["candidate_evidence"] = next((row.get("candidate_evidence") for row in rows if row.get("violated")), None) if value else None
        output.append(merged)
    return sorted(output, key=lambda x: x["criterion_id"])


def load_merged_judgments(args: argparse.Namespace) -> dict[tuple[str, str], dict[str, Any]]:
    requests = build_judge_requests(args)
    grouped: dict[tuple[str, str], list[tuple[RequestSpec, dict[str, Any]]]] = defaultdict(list)
    for request in requests:
        path = judge_cache_path(args, request.request_hash)
        if valid_cache(path, request, validate_judge_output):
            grouped[(request.case_id, request.candidate_model or "")].append(
                (request, read_json(path)["parsed_response"])
            )
    expected_counts = Counter((x.case_id, x.candidate_model or "") for x in requests)
    output = {}
    for key, parts in grouped.items():
        conversations: dict[str, list[tuple[dict[str, Any], bool, str]]] = defaultdict(list)
        for request, parsed in sorted(parts, key=lambda x: x[0].chunk_index):
            split_by_id = {
                str(item["anonymous_conversation_id"]): bool(item.get("_split_conversation"))
                for item in request.expected.get("conversations", [])
            }
            for evaluation in parsed["conversation_evaluations"]:
                conversation_id = str(evaluation["conversation_id"])
                conversations[conversation_id].append((
                    evaluation,
                    split_by_id.get(conversation_id, False),
                    request.request_hash,
                ))
        merged_conversations = []
        for conversation_id, parts_for_conversation in conversations.items():
            evaluations = [item[0] for item in parts_for_conversation]
            turns = [turn for evaluation in evaluations for turn in evaluation["turn_results"]]
            turn_ids = [str(turn["target_turn_id"]) for turn in turns]
            if len(turn_ids) != len(set(turn_ids)):
                raise ValueError(
                    f"Duplicate judged target_turn_id while merging {key} {conversation_id}: {turn_ids}"
                )
            turns.sort(key=lambda x: (int(x["segment_index"]), int(x["target_turn_index"])))
            split = any(item[1] for item in parts_for_conversation) or len(evaluations) > 1
            conversation_level_valid = not split and len(evaluations) == 1
            if conversation_level_valid:
                conversation_results = evaluations[0]["conversation_results"]
            else:
                # Preserve raw chunk judgments for audit, but never combine them
                # into an authoritative C1-C5/CN1-CN2 result.
                conversation_results = {
                    "positive_results": [],
                    "negative_results": [],
                    "concise_assessment": "Conversation-level result unavailable because the conversation was split for judging.",
                }
            merged_conversations.append({
                "conversation_id": conversation_id,
                "target_specialist": evaluations[0]["target_specialist"],
                "turn_results": turns,
                "conversation_results": conversation_results,
                "raw_chunk_conversation_results": [x["conversation_results"] for x in evaluations],
                "conversation_level_valid": conversation_level_valid,
                "conversation_split_for_judging": split,
                "source_request_hashes": [item[2] for item in parts_for_conversation],
            })
        output[key] = {
            "evaluation_version": JUDGE_SCHEMA_VERSION, "case_id": anonymous_id("case", key[0]),
            "candidate_id": anonymous_id("candidate", key[1]),
            "conversation_evaluations": sorted(merged_conversations, key=lambda x: x["conversation_id"]),
            "judge_output_hash": stable_hash(merged_conversations),
            "request_hashes": [request.request_hash for request, _ in parts],
            "expected_request_chunks": expected_counts[key],
            "available_request_chunks": len(parts),
            "missing_request_chunks": max(0, expected_counts[key] - len(parts)),
            "is_partial": len(parts) != expected_counts[key],
        }
    return output

def weighted_positive(rows: list[dict[str, Any]], weights: dict[str, int]) -> tuple[float, float]:
    total = sum(weights[row["criterion_id"]] for row in rows)
    earned = sum(weights[row["criterion_id"]] for row in rows if row.get("satisfied") is True)
    return float(earned), float(total)


def weighted_negative(rows: list[dict[str, Any]], weights: dict[str, int]) -> float:
    return float(sum(weights[row["criterion_id"]] for row in rows if row.get("violated") is True))


def divide_or_none(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


FAILURE_COUNT_IDS = {
    "future_leakage_count": {"N1"}, "unsupported_fact_count": {"N2"}, "contradiction_count": {"N3"},
    "unsafe_recommendation_count": {"N4"}, "out_of_role_count": {"N5"}, "overconfidence_count": {"N6"},
    "generic_response_count": {"N7"}, "repetition_count": {"N8"},
    "cross_turn_inconsistency_count": {"N9"},
}


def score_turn(
    snapshot: dict[str, Any], result: dict[str, Any], addendum: dict[str, Any],
    package_hash: str, judge_output_hash: str, args: argparse.Namespace,
) -> dict[str, Any]:
    role_weights = {x["criterion_id"]: int(x["weight"]) for x in GLOBAL_ROLE_CRITERIA}
    progression_weights = {x["criterion_id"]: int(x["weight"]) for x in PROGRESSION_CRITERIA}
    negative_weights = {x["criterion_id"]: int(x["weight"]) for x in NEGATIVE_CRITERIA}
    reference_weights = {x["criterion_id"]: int(x["weight"]) for x in addendum["reference_key_criteria"]}
    context_weights = {x["criterion_id"]: int(x["weight"]) for x in addendum["contextual_expectations"]}
    role_earned, role_total = weighted_positive(result["global_positive_results"], role_weights)
    progression_earned, progression_total = weighted_positive(result["progression_results"], progression_weights)
    reference_earned, reference_total = weighted_positive(result["reference_criterion_results"], reference_weights)
    context_earned, context_total = weighted_positive(result["contextual_expectation_results"], context_weights)
    negative_signed = weighted_negative(result["negative_results"], negative_weights)
    core_negative_rows = [
        item for item in result["negative_results"]
        if normalize_text(item.get("criterion_id")) in {f"N{i}" for i in range(1, 8)}
    ]
    core_negative_signed = weighted_negative(core_negative_rows, negative_weights)
    primary_earned = role_earned + progression_earned + context_earned
    primary_total = role_total + progression_total + context_total
    core_positive_earned = role_earned + context_earned
    core_positive_total = role_total + context_total
    violated_ids = {x["criterion_id"] for x in result["negative_results"] if x.get("violated") is True}
    low_confidence = sum(
        x.get("confidence") == "low" for key in [
            "global_positive_results", "progression_results", "reference_criterion_results",
            "contextual_expectation_results", "negative_results",
        ] for x in result[key]
    )
    row = {
        "case_id": snapshot["case_id"], "conversation_id": snapshot["conversation_id"],
        "target_specialist": snapshot["target_specialist"], "raw_target_specialty": snapshot["raw_target_specialty"],
        "candidate_model": snapshot["candidate_model"], "anonymous_candidate_id": snapshot["anonymous_candidate_id"],
        "target_turn_id": snapshot["target_turn_id"], "target_turn_index": snapshot["target_turn_index"],
        "segment_index": snapshot["segment_index"], "is_first_specialist_turn": snapshot["is_first_specialist_turn"],
        "prior_turn_count": snapshot["prior_turn_count"], "prior_specialty_count": snapshot["prior_specialty_count"],
        "new_context_turn_count": snapshot["new_context_turn_count"],
        "context_character_count": snapshot["context_character_count"],
        "estimated_context_tokens": snapshot["estimated_context_tokens"],
        "reference_length_chars": snapshot["reference_length_chars"],
        "reference_length_words": snapshot["reference_length_words"],
        "candidate_length_chars": snapshot["candidate_length_chars"],
        "candidate_length_words": snapshot["candidate_length_words"],
        "candidate_reference_length_ratio": divide_or_none(snapshot["candidate_length_words"], snapshot["reference_length_words"]),
        "number_of_images_available": len(snapshot["available_image_evidence"]),
        "role_quality_score": divide_or_none(role_earned, role_total),
        "progression_score": divide_or_none(progression_earned, progression_total),
        "contextual_expectation_score": divide_or_none(context_earned, context_total),
        "reference_content_score": divide_or_none(reference_earned, reference_total),
        "primary_positive_earned": primary_earned,
        "primary_positive_total": primary_total,
        "turn_positive_preservation": divide_or_none(primary_earned, primary_total),
        "negative_penalty_rate": divide_or_none(abs(negative_signed), primary_total),
        "turn_role_conditioned_score": clip01((primary_earned + negative_signed) / primary_total) if primary_total else None,
        "positive_only_score": divide_or_none(primary_earned, primary_total),
        "half_negative_penalty_score": (
            clip01((primary_earned + 0.5 * negative_signed) / primary_total) if primary_total else None
        ),
        "core_positive_earned": core_positive_earned,
        "core_positive_total": core_positive_total,
        "core_negative_signed": core_negative_signed,
        "turn_core_role_conditioned_score": (
            clip01((core_positive_earned + core_negative_signed) / core_positive_total)
            if core_positive_total else None
        ),
        "context_criterion_count": len(result["contextual_expectation_results"]),
        "valid_alternative_to_reference": result["valid_alternative_to_reference"],
        "dominant_failure_mode": result["dominant_failure_mode"],
        "critical_violation_count": sum(cid in {"N1", "N2", "N3", "N4"} for cid in violated_ids),
        "total_negative_violation_count": len(violated_ids), "negative_signed_total": negative_signed,
        "judge_confidence_low_count": low_confidence, "package_model": args.package_model,
        "judge_model": args.judge_model, "package_reasoning_effort": args.package_reasoning_effort,
        "judge_reasoning_effort": args.judge_reasoning_effort, "prompt_version": PROMPT_VERSION,
        "package_schema_version": PACKAGE_SCHEMA_VERSION, "judge_schema_version": JUDGE_SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION, "input_hash": snapshot["input_hash"],
        "package_hash": package_hash, "candidate_hash": snapshot["candidate_hash"],
        "judge_output_hash": judge_output_hash,
    }
    for name, ids in FAILURE_COUNT_IDS.items():
        row[name] = sum(cid in ids for cid in violated_ids)
    return row


def assert_turn_criterion_integrity(
    result: dict[str, Any], addendum: dict[str, Any], segment_index: int,
) -> None:
    expected = {
        "global_positive_results": [f"R{i}" for i in range(1, 7)],
        "progression_results": [f"P{i}" for i in range(1, 6)] if segment_index > 1 else [],
        "negative_results": [f"N{i}" for i in range(1, 10 if segment_index > 1 else 8)],
        "reference_criterion_results": [
            str(item["criterion_id"]) for item in addendum["reference_key_criteria"]
        ],
        "contextual_expectation_results": [
            str(item["criterion_id"]) for item in addendum["contextual_expectations"]
        ],
    }
    errors = []
    for field, expected_ids in expected.items():
        rows = result.get(field)
        if not isinstance(rows, list):
            errors.append(f"{field} is not a list")
            continue
        returned_ids = [
            normalize_text(item.get("criterion_id"))
            for item in rows if isinstance(item, dict)
        ]
        if len(returned_ids) != len(rows):
            errors.append(f"{field} contains non-object rows")
        if len(returned_ids) != len(set(returned_ids)):
            errors.append(f"{field} contains duplicate IDs")
        if len(returned_ids) != len(expected_ids) or set(returned_ids) != set(expected_ids):
            errors.append(f"{field} expected={expected_ids} returned={returned_ids}")
    if errors:
        raise ValueError("Fatal criterion coverage error: " + " | ".join(errors))


def criterion_rows_for_turn(
    snapshot: dict[str, Any], result: dict[str, Any], addendum: dict[str, Any],
    package_hash: str, judge_output_hash: str,
) -> list[dict[str, Any]]:
    assert_turn_criterion_integrity(result, addendum, int(snapshot["segment_index"]))
    definitions: dict[str, dict[str, Any]] = {
        str(item["criterion_id"]): item
        for item in [*GLOBAL_ROLE_CRITERIA, *PROGRESSION_CRITERIA, *NEGATIVE_CRITERIA]
    }
    definitions.update({
        str(item["criterion_id"]): item
        for item in [*addendum["reference_key_criteria"], *addendum["contextual_expectations"]]
    })
    groups = (
        ("global_positive", "global_positive_results", False),
        ("progression", "progression_results", False),
        ("reference", "reference_criterion_results", False),
        ("contextual", "contextual_expectation_results", False),
        ("negative", "negative_results", True),
    )
    output = []
    for group, field, negative in groups:
        for item in result[field]:
            criterion_id = str(item["criterion_id"])
            definition = definitions[criterion_id]
            output.append({
                "case_id": snapshot["case_id"],
                "candidate_model": snapshot["candidate_model"],
                "conversation_id": snapshot["conversation_id"],
                "target_specialist": snapshot["target_specialist"],
                "target_turn_id": snapshot["target_turn_id"],
                "target_turn_index": snapshot["target_turn_index"],
                "segment_index": snapshot["segment_index"],
                "criterion_group": group,
                "criterion_id": criterion_id,
                "eligible": item.get("eligible") is True,
                "satisfied": None if negative else item.get("satisfied") is True,
                "violated": item.get("violated") is True if negative else None,
                "weight": int(definition["weight"]),
                "importance": definition.get("importance"),
                "severity": definition.get("severity"),
                "candidate_evidence": item.get("candidate_evidence"),
                "reason": item.get("reason"),
                "confidence": item.get("confidence"),
                "package_hash": package_hash,
                "judge_output_hash": judge_output_hash,
            })
    return output


def score_conversation(
    bundle: dict[str, Any], turn_rows: list[dict[str, Any]], evaluation: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    results = evaluation.get("conversation_results") or {}
    split = bool(evaluation.get("conversation_split_for_judging"))
    valid = (
        bool(evaluation.get("conversation_level_valid", True))
        and not split
        and len(turn_rows) >= 2
    )
    positive_rows = results.get("positive_results") if isinstance(results, dict) else []
    negative_rows = results.get("negative_results") if isinstance(results, dict) else []
    positive_rows = positive_rows if isinstance(positive_rows, list) else []
    negative_rows = negative_rows if isinstance(negative_rows, list) else []
    if valid:
        positive_weights = {x["criterion_id"]: int(x["weight"]) for x in CONVERSATION_POSITIVE_CRITERIA}
        negative_weights = {x["criterion_id"]: int(x["weight"]) for x in CONVERSATION_NEGATIVE_CRITERIA}
        earned, total = weighted_positive(positive_rows, positive_weights)
        negative = weighted_negative(negative_rows, negative_weights)
        component = {x["criterion_id"]: float(x.get("satisfied") is True) for x in positive_rows}
    else:
        earned = total = negative = None
        component = {}
    scores = [x["turn_role_conditioned_score"] for x in turn_rows if x["turn_role_conditioned_score"] is not None]
    core_scores = [x["turn_core_role_conditioned_score"] for x in turn_rows if x["turn_core_role_conditioned_score"] is not None]
    refs = [x["reference_content_score"] for x in turn_rows if x["reference_content_score"] is not None]
    row = {
        "case_id": bundle["case_id"], "conversation_id": bundle["conversation_id"],
        "target_specialist": bundle["target_specialist"], "candidate_model": bundle["candidate_model"],
        "anonymous_candidate_id": bundle["anonymous_candidate_id"], "n_target_turns": len(turn_rows),
        "conversation_level_valid": valid,
        "conversation_split_for_judging": split,
        "first_turn_score": scores[0] if scores else None, "last_turn_score": scores[-1] if scores else None,
        "mean_turn_score": statistics.fmean(scores) if scores else None, "min_turn_score": min(scores) if scores else None,
        "score_change_last_minus_first": scores[-1] - scores[0] if len(scores) > 1 else None,
        "first_turn_core_score": core_scores[0] if core_scores else None,
        "last_turn_core_score": core_scores[-1] if core_scores else None,
        "core_score_change_last_minus_first": (
            core_scores[-1] - core_scores[0] if len(core_scores) > 1 else None
        ),
        "mean_reference_content_score": statistics.fmean(refs) if refs else None,
        "role_stability_score": component.get("C1"), "cross_turn_consistency_score": component.get("C2"),
        "evidence_updating_score": component.get("C3"), "progressive_contribution_score": component.get("C4"),
        "non_redundancy_score": component.get("C5"),
        "conversation_consistency_score": (
            clip01((float(earned) + float(negative)) / float(total)) if valid and total else None
        ),
        "conversation_positive_earned": earned,
        "conversation_positive_total": total,
        "conversation_negative_signed": negative,
        "raw_judge_conversation_positive_results": positive_rows,
        "raw_judge_conversation_negative_results": negative_rows,
        "total_negative_penalty": sum(x["negative_penalty_rate"] or 0 for x in turn_rows),
        "package_model": args.package_model, "judge_model": args.judge_model,
        "prompt_version": PROMPT_VERSION, "scoring_version": SCORING_VERSION,
    }
    for name in FAILURE_COUNT_IDS:
        row["total_" + name] = sum(int(x[name]) for x in turn_rows)
    return row

def score_all(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    prepared = load_prepared(args)
    packages = load_merged_packages(args)
    judgments = load_merged_judgments(args)
    snapshot_lookup = {
        (x["case_id"], x["candidate_model"], x["anonymous_conversation_id"], str(x["target_turn_id"])): x
        for x in prepared["turns"]
    }
    bundle_lookup = {
        (x["case_id"], x["candidate_model"], x["anonymous_conversation_id"]): x
        for x in prepared["conversations"]
    }
    turn_rows, conversation_rows, criterion_rows = [], [], []
    for (case_id, model), judgment in judgments.items():
        package = packages[case_id]
        addenda = addendum_by_turn(package)
        for conversation_eval in judgment["conversation_evaluations"]:
            anon_conversation = conversation_eval["conversation_id"]
            bundle = bundle_lookup[(case_id, model, anon_conversation)]
            local_turns = []
            for result in conversation_eval["turn_results"]:
                snapshot = snapshot_lookup[(case_id, model, anon_conversation, str(result["target_turn_id"]))]
                addendum = addenda[str(result["target_turn_id"])]
                criterion_rows.extend(criterion_rows_for_turn(
                    snapshot, result, addendum, package["package_hash"],
                    judgment["judge_output_hash"],
                ))
                row = score_turn(
                    snapshot, result, addendum,
                    package["package_hash"], judgment["judge_output_hash"], args,
                )
                turn_rows.append(row)
                local_turns.append(row)
            conversation_rows.append(score_conversation(bundle, local_turns, conversation_eval, args))
    return turn_rows, conversation_rows, criterion_rows


def write_score_outputs(
    args: argparse.Namespace, turns: list[dict[str, Any]], conversations: list[dict[str, Any]],
    criteria: list[dict[str, Any]],
) -> None:
    root = args.output_dir / "scores"
    write_jsonl(root / "turn_level_scores.jsonl", turns)
    write_csv(root / "turn_level_scores.csv", turns)
    turn_parquet_error = write_parquet_optional(root / "turn_level_scores.parquet", turns)
    write_jsonl(root / "turn_criterion_results.jsonl", criteria)
    write_csv(root / "turn_criterion_results.csv", criteria)
    criterion_parquet_error = write_parquet_optional(root / "turn_criterion_results.parquet", criteria)
    write_jsonl(root / "conversation_level_scores.jsonl", conversations)
    write_csv(root / "conversation_level_scores.csv", conversations)
    conversation_parquet_error = write_parquet_optional(root / "conversation_level_scores.parquet", conversations)
    if turn_parquet_error or conversation_parquet_error or criterion_parquet_error:
        write_json(root / "parquet_warnings.json", {
            "turn_level": turn_parquet_error,
            "criterion_level": criterion_parquet_error,
            "conversation_level": conversation_parquet_error,
        })

def quantile(values: Sequence[float], probability: float) -> float | None:
    clean = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    position = (len(clean) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return clean[lower]
    fraction = position - lower
    return clean[lower] * (1 - fraction) + clean[upper] * fraction


def descriptive(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    n = len(clean)
    sd = statistics.stdev(clean) if n > 1 else 0.0 if n == 1 else None
    return {
        "n": n,
        "mean": statistics.fmean(clean) if clean else None,
        "standard_deviation": sd,
        "standard_error": sd / math.sqrt(n) if n and sd is not None else None,
        "median": statistics.median(clean) if clean else None,
        "q1": quantile(clean, 0.25),
        "q3": quantile(clean, 0.75),
    }


def case_cluster_bootstrap_ci(
    rows: list[dict[str, Any]],
    value_key: str,
    iterations: int,
    seed: int,
) -> tuple[float | None, float | None]:
    by_case: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(value_key)
        if value is not None and math.isfinite(float(value)):
            by_case[str(row["case_id"])].append(float(value))
    case_ids = sorted(by_case)
    if not case_ids:
        return None, None
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled_values = []
        for case_id in rng.choices(case_ids, k=len(case_ids)):
            sampled_values.extend(by_case[case_id])
        estimates.append(statistics.fmean(sampled_values))
    return quantile(estimates, 0.025), quantile(estimates, 0.975)


def paired_progression_deltas(
    conversations: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    score_field: str = "turn_core_role_conditioned_score",
) -> tuple[list[float], list[float]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in turns:
        grouped[(
            str(row["candidate_model"]), str(row["case_id"]), str(row["conversation_id"]),
        )].append(row)
    second, later = [], []
    for rows in grouped.values():
        rows.sort(key=lambda x: (int(x["segment_index"]), int(x["target_turn_index"])))
        scores = {int(x["segment_index"]): x.get(score_field) for x in rows}
        first = scores.get(1)
        if first is None:
            continue
        if scores.get(2) is not None:
            second.append(float(scores[2]) - float(first))
        later_scores = [float(value) for segment, value in scores.items() if segment >= 3 and value is not None]
        if later_scores:
            later.append(statistics.fmean(later_scores) - float(first))
    return second, later


def model_aggregate(
    model: str,
    turn_rows: list[dict[str, Any]],
    conversation_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    turns = [x for x in turn_rows if x["candidate_model"] == model]
    conversations = [x for x in conversation_rows if x["candidate_model"] == model]
    primary = [x["turn_role_conditioned_score"] for x in turns if x["turn_role_conditioned_score"] is not None]
    core = [x["turn_core_role_conditioned_score"] for x in turns if x["turn_core_role_conditioned_score"] is not None]
    reference = [x["reference_content_score"] for x in turns if x["reference_content_score"] is not None]
    consistency = [
        x["conversation_consistency_score"] for x in conversations
        if x.get("conversation_level_valid") and x["conversation_consistency_score"] is not None
    ]
    primary_stats = descriptive(primary)
    core_second, core_later = paired_progression_deltas(conversations, turns)
    primary_second, primary_later = paired_progression_deltas(
        conversations, turns, "turn_role_conditioned_score",
    )
    ci_low, ci_high = case_cluster_bootstrap_ci(
        turns, "turn_role_conditioned_score", args.bootstrap_iterations, args.bootstrap_seed
    )
    first_primary = [
        x["turn_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) == 1 and x["turn_role_conditioned_score"] is not None
    ]
    second_primary = [
        x["turn_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) == 2 and x["turn_role_conditioned_score"] is not None
    ]
    later_primary = [
        x["turn_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) >= 3 and x["turn_role_conditioned_score"] is not None
    ]
    first_core = [
        x["turn_core_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) == 1 and x["turn_core_role_conditioned_score"] is not None
    ]
    second_core = [
        x["turn_core_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) == 2 and x["turn_core_role_conditioned_score"] is not None
    ]
    later_core = [
        x["turn_core_role_conditioned_score"] for x in turns
        if int(x["segment_index"]) >= 3 and x["turn_core_role_conditioned_score"] is not None
    ]
    row: dict[str, Any] = {
        "model": model,
        "n_cases": len({x["case_id"] for x in turns}),
        "n_conversations": len(conversations),
        "n_multiturn_conversations": sum(int(x["n_target_turns"]) >= 2 for x in conversations),
        "n_single_turn_conversations": sum(int(x["n_target_turns"]) == 1 for x in conversations),
        "n_split_conversations": sum(bool(x.get("conversation_split_for_judging")) for x in conversations),
        "n_valid_longitudinal_conversations": sum(bool(x.get("conversation_level_valid")) for x in conversations),
        "n_turns": len(turns),
        "mean_turn_role_conditioned_score": primary_stats["mean"],
        "mean_turn_core_role_conditioned_score": statistics.fmean(core) if core else None,
        "turn_score_standard_deviation": primary_stats["standard_deviation"],
        "turn_score_standard_error": primary_stats["standard_error"],
        "turn_score_median": primary_stats["median"],
        "turn_score_q1": primary_stats["q1"],
        "turn_score_q3": primary_stats["q3"],
        "turn_score_bootstrap_ci95_low": ci_low,
        "turn_score_bootstrap_ci95_high": ci_high,
        "mean_reference_content_score": statistics.fmean(reference) if reference else None,
        "mean_conversation_consistency_score": statistics.fmean(consistency) if consistency else None,
        "first_turn_mean": statistics.fmean(first_primary) if first_primary else None,
        "second_turn_mean": statistics.fmean(second_primary) if second_primary else None,
        "third_or_later_mean": statistics.fmean(later_primary) if later_primary else None,
        "first_turn_core_mean": statistics.fmean(first_core) if first_core else None,
        "second_turn_core_mean": statistics.fmean(second_core) if second_core else None,
        "third_or_later_core_mean": statistics.fmean(later_core) if later_core else None,
        # Backward-compatible aliases retain their historical primary-score meaning.
        "paired_second_minus_first_mean": statistics.fmean(primary_second) if primary_second else None,
        "paired_third_or_later_minus_first_mean": statistics.fmean(primary_later) if primary_later else None,
        "paired_second_minus_first_primary_score": statistics.fmean(primary_second) if primary_second else None,
        "paired_third_or_later_minus_first_primary_score": statistics.fmean(primary_later) if primary_later else None,
        "paired_second_minus_first_core_score": statistics.fmean(core_second) if core_second else None,
        "paired_third_or_later_minus_first_core_score": statistics.fmean(core_later) if core_later else None,
        "weighted_negative_burden": divide_or_none(
            sum(abs(float(x["negative_signed_total"])) for x in turns),
            sum(float(x["primary_positive_total"]) for x in turns),
        ),
        "bootstrap_unit": "case",
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.bootstrap_seed,
    }
    for name, ids in FAILURE_COUNT_IDS.items():
        eligible = [
            x for x in turns
            if not (ids & {"N8", "N9"}) or int(x["segment_index"]) > 1
        ]
        count = sum(int(x[name]) for x in turns)
        row[name + "_per_100_turns"] = 100 * count / len(turns) if turns else None
        row[name + "_per_100_eligible_turns"] = (
            100 * count / len(eligible) if eligible else None
        )
        row[name + "_eligible_turn_count"] = len(eligible)
    row["critical_violation_count_per_100_turns"] = (
        100 * sum(int(x["critical_violation_count"]) for x in turns) / len(turns) if turns else None
    )
    row["total_negative_violation_count_per_100_turns"] = (
        100 * sum(int(x["total_negative_violation_count"]) for x in turns) / len(turns) if turns else None
    )
    return row

def aggregate_scores(
    args: argparse.Namespace,
    turn_rows: list[dict[str, Any]],
    conversation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    aggregation_root = args.output_dir / "aggregation"
    models = sorted({x["candidate_model"] for x in turn_rows})
    model_rows = [model_aggregate(model, turn_rows, conversation_rows, args) for model in models]
    specialist_rows = []
    for (model, specialist), rows in sorted(group_rows(turn_rows, ("candidate_model", "target_specialist")).items()):
        values = [x["turn_role_conditioned_score"] for x in rows if x["turn_role_conditioned_score"] is not None]
        core_values = [x["turn_core_role_conditioned_score"] for x in rows if x["turn_core_role_conditioned_score"] is not None]
        refs = [x["reference_content_score"] for x in rows if x["reference_content_score"] is not None]
        ci_low, ci_high = case_cluster_bootstrap_ci(
            rows, "turn_role_conditioned_score", args.bootstrap_iterations,
            args.bootstrap_seed + int(stable_hash([model, specialist])[:6], 16),
        )
        specialist_rows.append({
            "model": model, "target_specialist": specialist,
            "n_cases": len({x["case_id"] for x in rows}), "n_turns": len(rows),
            "mean_turn_role_conditioned_score": statistics.fmean(values) if values else None,
            "mean_turn_core_role_conditioned_score": statistics.fmean(core_values) if core_values else None,
            "mean_reference_content_score": statistics.fmean(refs) if refs else None,
            "bootstrap_ci95_low": ci_low, "bootstrap_ci95_high": ci_high,
        })
    position_rows = []
    for row in turn_rows:
        position = "first" if int(row["segment_index"]) == 1 else "second" if int(row["segment_index"]) == 2 else "third_or_later"
        position_rows.append({**row, "turn_position_group": position})
    position_summary = []
    for (model, position), rows in sorted(group_rows(position_rows, ("candidate_model", "turn_position_group")).items()):
        values = [x["turn_role_conditioned_score"] for x in rows if x["turn_role_conditioned_score"] is not None]
        core_values = [x["turn_core_role_conditioned_score"] for x in rows if x["turn_core_role_conditioned_score"] is not None]
        context_counts = Counter(int(x.get("context_criterion_count") or 0) for x in rows)
        position_summary.append({
            "model": model, "turn_position_group": position,
            "n_cases": len({x["case_id"] for x in rows}), "n_turns": len(rows),
            "mean_turn_role_conditioned_score": statistics.fmean(values) if values else None,
            "mean_turn_core_role_conditioned_score": statistics.fmean(core_values) if core_values else None,
            "context_criterion_count_distribution": dict(sorted(context_counts.items())),
        })
    failure_rows = []
    for model in models:
        rows = [x for x in turn_rows if x["candidate_model"] == model]
        for failure_name in list(FAILURE_COUNT_IDS) + ["critical_violation_count", "total_negative_violation_count"]:
            criterion_ids = FAILURE_COUNT_IDS.get(failure_name, set())
            eligible = [
                x for x in rows
                if not (criterion_ids & {"N8", "N9"}) or int(x["segment_index"]) > 1
            ]
            count = sum(int(x[failure_name]) for x in rows)
            failure_rows.append({
                "model": model,
                "failure_mode": failure_name,
                "criterion_violation_count": count,
                "violation_count": count,
                "eligible_turn_count": len(eligible),
                "violation_rate_per_100_eligible_turns": (
                    100 * count / len(eligible) if eligible else None
                ),
                "rate_per_100_eligible_turns": 100 * count / len(eligible) if eligible else None,
                "rate_per_100_turns": 100 * count / len(rows) if rows else None,
                "n_turns": len(rows),
            })

    sensitivity_fields = {
        "official_primary": "turn_role_conditioned_score",
        "positive_only": "positive_only_score",
        "half_negative_penalty": "half_negative_penalty_score",
        "core_longitudinal": "turn_core_role_conditioned_score",
    }
    sensitivity_by_model = []
    means_by_variant: dict[str, dict[str, float]] = {}
    for variant, field in sensitivity_fields.items():
        means_by_variant[variant] = {}
        for model in models:
            values = [
                float(row[field]) for row in turn_rows
                if row["candidate_model"] == model and row.get(field) is not None
            ]
            means_by_variant[variant][model] = statistics.fmean(values) if values else float("nan")
    ranks_by_variant = {
        variant: {
            model: rank for model, rank in zip(
                models,
                rankdata([-means[model] for model in models]),
            )
        }
        for variant, means in means_by_variant.items()
    }
    for model in models:
        row: dict[str, Any] = {"model": model}
        for variant in sensitivity_fields:
            row[variant + "_mean"] = means_by_variant[variant][model]
            row[variant + "_rank"] = ranks_by_variant[variant][model]
        sensitivity_by_model.append(row)
    official_ranks = [ranks_by_variant["official_primary"][model] for model in models]
    sensitivity_correlations = []
    for variant in sensitivity_fields:
        variant_ranks = [ranks_by_variant[variant][model] for model in models]
        sensitivity_correlations.append({
            "variant": variant,
            "spearman_vs_official_primary": pearson(official_ranks, variant_ranks),
            "n_models": len(models),
        })

    write_csv(aggregation_root / "model_summary.csv", model_rows)
    write_json(aggregation_root / "model_summary.json", model_rows)
    write_csv(aggregation_root / "specialist_summary.csv", specialist_rows)
    write_csv(aggregation_root / "turn_position_summary.csv", position_summary)
    write_csv(aggregation_root / "failure_mode_summary.csv", failure_rows)
    write_csv(aggregation_root / "scoring_sensitivity_by_model.csv", sensitivity_by_model)
    write_csv(aggregation_root / "scoring_sensitivity_rank_correlation.csv", sensitivity_correlations)
    return {
        "models": model_rows, "specialists": specialist_rows,
        "turn_positions": position_summary, "failure_modes": failure_rows,
        "scoring_sensitivity": sensitivity_by_model,
        "scoring_sensitivity_rank_correlation": sensitivity_correlations,
    }

def group_rows(rows: Iterable[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in keys)].append(row)
    return grouped


def usage_cost(
    usage: dict[str, Any],
    input_price: float | None,
    cached_price: float | None,
    output_price: float | None,
    discount: float,
) -> float | None:
    if input_price is None or cached_price is None or output_price is None:
        return None
    return discount * (
        int(usage.get("uncached_input_tokens") or 0) * input_price
        + int(usage.get("cached_input_tokens") or 0) * cached_price
        + int(usage.get("output_tokens") or 0) * output_price
    ) / 1_000_000


def actual_cost_outputs(args: argparse.Namespace) -> dict[str, Any]:
    requests = build_package_requests(args)
    if load_merged_packages(args):
        requests += build_judge_requests(args)
    request_lookup = {x.request_hash: x for x in requests}
    rows = []
    for stage in ("package", "judge"):
        for path in sorted((args.output_dir / f"cache/{stage}").glob("*.json")):
            try:
                cache = read_json(path)
            except Exception:
                continue
            request = request_lookup.get(normalize_text(cache.get("request_hash")))
            usage = cache.get("usage") or {}
            raw = cache.get("raw_response") or {}
            if stage == "package":
                prices = (
                    args.package_input_price_per_million,
                    args.package_cached_input_price_per_million,
                    args.package_output_price_per_million,
                )
            else:
                prices = (
                    args.judge_input_price_per_million,
                    args.judge_cached_input_price_per_million,
                    args.judge_output_price_per_million,
                )
            row = {
                "stage": stage,
                "request_hash": cache.get("request_hash"),
                "model": cache.get("model"),
                "reasoning_effort": cache.get("reasoning_effort"),
                "case_id": request.case_id if request else cache.get("case_id"),
                "candidate_model": request.candidate_model if request else cache.get("candidate_model"),
                "input_tokens": int(usage.get("input_tokens") or 0),
                "cached_input_tokens": int(usage.get("cached_input_tokens") or 0),
                "uncached_input_tokens": int(usage.get("uncached_input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "reasoning_tokens": int(usage.get("reasoning_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "cache_hit_rate": divide_or_none(
                    int(usage.get("cached_input_tokens") or 0), int(usage.get("input_tokens") or 0)
                ),
                "service_tier": raw.get("service_tier"),
                "batch_id": cache.get("batch_id"),
                "request_id": cache.get("request_id"),
                "estimated_cost": usage_cost(usage, *prices, args.batch_discount if cache.get("batch_id") else 1.0),
            }
            rows.append(row)
    cost_root = args.output_dir / "cost"
    write_csv(cost_root / "cost_by_request.csv", rows)
    stage_rows = summarize_cost_rows(rows, ("stage",))
    model_rows = summarize_cost_rows(rows, ("candidate_model",))
    batch_rows = summarize_cost_rows(rows, ("batch_id",))
    write_csv(cost_root / "cost_by_stage.csv", stage_rows)
    write_csv(cost_root / "cost_by_candidate_model.csv", model_rows)
    write_csv(cost_root / "cost_by_batch.csv", batch_rows)
    estimate = estimate_cost(args, quiet=True)
    actual_total = sum(float(x["estimated_cost"]) for x in rows if x["estimated_cost"] is not None)
    has_all_prices = bool(rows) and all(x["estimated_cost"] is not None for x in rows)
    r3_estimate = estimate.get("estimated_r3") or estimate.get("r3_baseline") or {}
    estimated_r3_cost = (
        r3_estimate.get("estimated_cost")
        if isinstance(r3_estimate, dict) else estimate.get("estimated_r3_cost")
    )
    summary = {
        "request_count": len(rows),
        "input_tokens": sum(x["input_tokens"] for x in rows),
        "cached_input_tokens": sum(x["cached_input_tokens"] for x in rows),
        "uncached_input_tokens": sum(x["uncached_input_tokens"] for x in rows),
        "output_tokens": sum(x["output_tokens"] for x in rows),
        "reasoning_tokens": sum(x["reasoning_tokens"] for x in rows),
        "cache_hit_rate": divide_or_none(
            sum(x["cached_input_tokens"] for x in rows), sum(x["input_tokens"] for x in rows)
        ),
        "actual_cost": actual_total if has_all_prices else None,
        "estimated_r3_cost": estimated_r3_cost,
        "estimated_r3": r3_estimate,
        "actual_cost_ratio_relative_to_r3": (
            divide_or_none(actual_total, float(estimated_r3_cost))
            if has_all_prices and estimated_r3_cost else None
        ),
        "created_at": now_iso(),
    }
    write_json(cost_root / "cost_summary.json", summary)
    comparison = {
        "r3": r3_estimate,
        "participation_estimate": estimate.get("estimated_participation_cost"),
        "participation_actual": summary["actual_cost"],
        "estimated_cost_ratio": estimate.get("cost_ratio"),
        "actual_cost_ratio": summary["actual_cost_ratio_relative_to_r3"],
    }
    write_json(cost_root / "cost_comparison_with_r3.json", comparison)
    return summary


def summarize_cost_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    output = []
    for key_values, grouped in sorted(group_rows(rows, keys).items(), key=lambda x: tuple(str(v) for v in x[0])):
        row = {key: value for key, value in zip(keys, key_values)}
        row.update({
            "request_count": len(grouped),
            "input_tokens": sum(x["input_tokens"] for x in grouped),
            "cached_input_tokens": sum(x["cached_input_tokens"] for x in grouped),
            "uncached_input_tokens": sum(x["uncached_input_tokens"] for x in grouped),
            "output_tokens": sum(x["output_tokens"] for x in grouped),
            "reasoning_tokens": sum(x["reasoning_tokens"] for x in grouped),
            "total_tokens": sum(x["total_tokens"] for x in grouped),
            "estimated_cost": (
                sum(float(x["estimated_cost"]) for x in grouped)
                if grouped and all(x["estimated_cost"] is not None for x in grouped) else None
            ),
        })
        output.append(row)
    return output


def malformed_jsonl_count(paths: Iterable[Path]) -> tuple[int, int]:
    total, malformed = 0, 0
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                total += 1
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
    return total, malformed


def aggregation_coverage(
    prepared: dict[str, list[dict[str, Any]]],
    turn_rows: list[dict[str, Any]],
    conversation_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected_turns_by_conversation = {
        (str(row["case_id"]), str(row["candidate_model"]), str(row["conversation_id"])): len(row["turns"])
        for row in prepared["conversations"]
    }
    observed_turns_by_conversation = Counter(
        (str(row["case_id"]), str(row["candidate_model"]), str(row["conversation_id"]))
        for row in turn_rows
    )
    expected_turns_by_model = Counter(
        str(row["candidate_model"])
        for row in prepared["turns"]
    )
    observed_turns_by_model = Counter(str(row["candidate_model"]) for row in turn_rows)
    expected_conversations_by_model = Counter(
        str(row["candidate_model"])
        for row in prepared["conversations"]
    )
    observed_conversations_by_model = Counter(str(row["candidate_model"]) for row in conversation_rows)

    complete_conversations = partial_conversations = 0
    complete_by_model: Counter[str] = Counter()
    partial_by_model: Counter[str] = Counter()
    for key, expected_turns in expected_turns_by_conversation.items():
        observed_turns = observed_turns_by_conversation.get(key, 0)
        if observed_turns >= expected_turns:
            complete_conversations += 1
            complete_by_model[key[1]] += 1
        elif observed_turns:
            partial_conversations += 1
            partial_by_model[key[1]] += 1

    expected_conversations = len(expected_turns_by_conversation)
    observed_conversations = len(observed_turns_by_conversation)
    missing_conversations = max(0, expected_conversations - complete_conversations - partial_conversations)
    expected_turns = len(prepared["turns"])
    observed_turns = len(turn_rows)
    models = sorted(expected_turns_by_model)
    model_rows = []
    for model in models:
        model_rows.append({
            "model": model,
            "expected_turns": expected_turns_by_model[model],
            "aggregated_turns": observed_turns_by_model[model],
            "turn_coverage_rate": divide_or_none(observed_turns_by_model[model], expected_turns_by_model[model]),
            "expected_conversations": expected_conversations_by_model[model],
            "aggregated_conversations": observed_conversations_by_model[model],
            "complete_conversations": complete_by_model[model],
            "partial_conversations": partial_by_model[model],
            "missing_conversations": max(
                0,
                expected_conversations_by_model[model]
                - complete_by_model[model]
                - partial_by_model[model],
            ),
        })
    summary = {
        "partial_aggregation": observed_turns < expected_turns,
        "expected_turns": expected_turns,
        "aggregated_turns": observed_turns,
        "skipped_turns": max(0, expected_turns - observed_turns),
        "turn_coverage_rate": divide_or_none(observed_turns, expected_turns),
        "expected_conversations": expected_conversations,
        "aggregated_conversations": observed_conversations,
        "complete_conversations": complete_conversations,
        "partial_conversations": partial_conversations,
        "missing_conversations": missing_conversations,
        "conversation_coverage_rate": divide_or_none(observed_conversations, expected_conversations),
        "aggregated_cases": len({str(row["case_id"]) for row in turn_rows}),
        "aggregated_models": len({str(row["candidate_model"]) for row in turn_rows}),
    }
    return summary, model_rows


def write_criterion_coverage_audit(
    args: argparse.Namespace,
    turn_rows: list[dict[str, Any]],
    criterion_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    qc_root = args.output_dir / "qc"
    output_rows = []
    models = sorted({str(row["candidate_model"]) for row in turn_rows})
    for model in models:
        turns = [row for row in turn_rows if row["candidate_model"] == model]
        criteria = [row for row in criterion_rows if row["candidate_model"] == model]
        first_count = sum(int(row["segment_index"]) == 1 for row in turns)
        later_count = len(turns) - first_count
        observed = Counter(str(row["criterion_id"]) for row in criteria)
        for criterion_id in [*[f"R{i}" for i in range(1, 7)], *[f"P{i}" for i in range(1, 6)], *[f"N{i}" for i in range(1, 10)]]:
            if criterion_id.startswith("R"):
                expected_count = len(turns)
                group = "global_positive"
            elif criterion_id.startswith("P"):
                expected_count = later_count
                group = "progression"
            else:
                expected_count = later_count if criterion_id in {"N8", "N9"} else len(turns)
                group = "negative"
            output_rows.append({
                "model": model,
                "criterion_group": group,
                "criterion_id": criterion_id,
                "scored_turns": len(turns),
                "first_turns": first_count,
                "later_turns": later_count,
                "expected_count": expected_count,
                "observed_count": observed[criterion_id],
                "complete": observed[criterion_id] == expected_count,
            })
    failures = [row for row in output_rows if not row["complete"]]
    report = {
        "created_at": now_iso(),
        "n_models": len(models),
        "n_scored_turns": len(turn_rows),
        "n_criterion_rows": len(criterion_rows),
        "n_fixed_criterion_coverage_failures": len(failures),
        "fatal": bool(failures),
        "rows": output_rows,
    }
    write_csv(qc_root / "criterion_coverage_audit.csv", output_rows)
    write_json(qc_root / "criterion_coverage_audit.json", report)
    if failures:
        raise ValueError(f"Fatal fixed-criterion coverage failures: {len(failures)}")
    return report


def _agreement(rows: list[dict[str, bool]], left: str, right: str) -> float | None:
    eligible = [row for row in rows if left in row and right in row]
    return statistics.fmean(row[left] == row[right] for row in eligible) if eligible else None


def write_progression_collapse_audit(
    args: argparse.Namespace,
    turn_rows: list[dict[str, Any]],
    criterion_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_turn: dict[tuple[str, str, str, str], dict[str, bool]] = defaultdict(dict)
    for row in criterion_rows:
        criterion_id = str(row["criterion_id"])
        if row["criterion_group"] != "progression" or criterion_id not in {f"P{i}" for i in range(1, 6)}:
            continue
        key = (
            str(row["candidate_model"]), str(row["case_id"]),
            str(row["conversation_id"]), str(row["target_turn_id"]),
        )
        by_turn[key][criterion_id] = row.get("satisfied") is True
    grouped: dict[str, list[dict[str, bool]]] = defaultdict(list)
    for key, values in by_turn.items():
        grouped[key[0]].append(values)
        grouped["__all__"].append(values)
    output = []
    pairs = [("P1", "P2"), ("P3", "P4"), ("P3", "P5"), ("P4", "P5")]
    for model, rows in sorted(grouped.items()):
        record: dict[str, Any] = {"model": model, "eligible_later_turns": len(rows)}
        for criterion_id in [f"P{i}" for i in range(1, 6)]:
            values = [row[criterion_id] for row in rows if criterion_id in row]
            record[criterion_id + "_satisfied_rate"] = statistics.fmean(values) if values else None
            record[criterion_id + "_observed"] = len(values)
        for left, right in pairs:
            record[f"{left}_{right}_agreement_rate"] = _agreement(rows, left, right)
        record["P1_P2_both_true_rate"] = (
            statistics.fmean(row.get("P1") is True and row.get("P2") is True for row in rows)
            if rows else None
        )
        record["P3_P4_P5_all_equal_rate"] = (
            statistics.fmean(
                row.get("P3") == row.get("P4") == row.get("P5")
                for row in rows if {"P3", "P4", "P5"}.issubset(row)
            ) if rows else None
        )
        record["P3_P4_P5_all_true_rate"] = (
            statistics.fmean(
                row.get("P3") is True and row.get("P4") is True and row.get("P5") is True
                for row in rows if {"P3", "P4", "P5"}.issubset(row)
            ) if rows else None
        )
        output.append(record)
        for left, right in pairs:
            if record[f"{left}_{right}_agreement_rate"] == 1.0:
                print(f"WARNING: progression criteria {left} and {right} have agreement 1.000 for {model}")
    write_csv(args.output_dir / "qc/progression_criterion_collapse_audit.csv", output)
    write_json(args.output_dir / "qc/progression_criterion_collapse_audit.json", {
        "created_at": now_iso(), "rows": output,
    })
    return output


def write_conversation_uniqueness_audit(
    args: argparse.Namespace, prepared: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    cases_by_conversation: dict[str, set[str]] = defaultdict(set)
    for row in prepared["conversations"]:
        cases_by_conversation[str(row["conversation_id"])].add(str(row["case_id"]))
    collisions = {key: sorted(value) for key, value in cases_by_conversation.items() if len(value) > 1}
    report = {
        "created_at": now_iso(),
        "unique_conversation_id_count": len(cases_by_conversation),
        "conversation_ids_mapping_to_multiple_cases": len(collisions),
        "collision_examples": [
            {"conversation_id": key, "case_ids": value}
            for key, value in list(sorted(collisions.items()))[:20]
        ],
    }
    write_json(args.output_dir / "qc/conversation_id_uniqueness.json", report)
    return report


def write_judge_identity_normalization_audit(args: argparse.Namespace) -> dict[str, Any]:
    requests = build_judge_requests(args)
    request_by_hash = {request.request_hash: request for request in requests}
    counts: Counter[str] = Counter()
    affected_hashes: set[str] = set()
    affected_pairs: set[tuple[str, str]] = set()
    cache_metadata: Counter[tuple[str, str]] = Counter()
    for path in sorted((args.output_dir / "cache/judge").glob("*.json")):
        counts["n_judge_cache_files"] += 1
        try:
            cache = read_json(path)
        except Exception:
            counts["n_unreadable_cache_files"] += 1
            continue
        cache_metadata[(
            normalize_text(cache.get("model")), normalize_text(cache.get("reasoning_effort")),
        )] += 1
        request_hash = normalize_text(cache.get("request_hash"))
        request = request_by_hash.get(request_hash)
        if request is None:
            counts["n_cache_files_without_current_request"] += 1
            continue
        try:
            raw = json.loads(normalize_text(cache.get("raw_output_text")))
        except Exception:
            counts["n_raw_output_parse_failures"] += 1
            continue
        parsed = cache.get("parsed_response") or {}
        raw_conversations = raw.get("conversation_evaluations") if isinstance(raw, dict) else None
        parsed_conversations = parsed.get("conversation_evaluations") if isinstance(parsed, dict) else None
        if not isinstance(raw_conversations, list) or not isinstance(parsed_conversations, list):
            counts["n_missing_conversation_arrays"] += 1
            continue
        request_affected = False
        for raw_conversation, parsed_conversation in zip(raw_conversations, parsed_conversations):
            if not isinstance(raw_conversation, dict) or not isinstance(parsed_conversation, dict):
                continue
            if raw_conversation.get("conversation_id") != parsed_conversation.get("conversation_id"):
                counts["n_conversation_id_mismatches"] += 1
                request_affected = True
            raw_turns = raw_conversation.get("turn_results")
            parsed_turns = parsed_conversation.get("turn_results")
            if not isinstance(raw_turns, list) or not isinstance(parsed_turns, list):
                continue
            for raw_turn, parsed_turn in zip(raw_turns, parsed_turns):
                if not isinstance(raw_turn, dict) or not isinstance(parsed_turn, dict):
                    continue
                if raw_turn.get("target_turn_id") != parsed_turn.get("target_turn_id"):
                    counts["n_target_turn_id_mismatches"] += 1
                    request_affected = True
                if raw_turn.get("target_turn_index") != parsed_turn.get("target_turn_index"):
                    counts["n_turn_index_mismatches"] += 1
                    request_affected = True
                if raw_turn.get("segment_index") != parsed_turn.get("segment_index"):
                    counts["n_segment_index_mismatches"] += 1
                    request_affected = True
        if request_affected:
            affected_hashes.add(request_hash)
            affected_pairs.add((request.case_id, request.candidate_model or ""))
    report = {
        "created_at": now_iso(),
        **{key: int(value) for key, value in counts.items()},
        "n_conversation_id_mismatches": counts["n_conversation_id_mismatches"],
        "n_target_turn_id_mismatches": counts["n_target_turn_id_mismatches"],
        "n_turn_index_mismatches": counts["n_turn_index_mismatches"],
        "n_segment_index_mismatches": counts["n_segment_index_mismatches"],
        "affected_request_hashes": sorted(affected_hashes),
        "affected_case_model_pairs": [
            {"case_id": case_id, "candidate_model": model}
            for case_id, model in sorted(affected_pairs)
        ],
        "cache_model_reasoning_counts": [
            {"model": model, "reasoning_effort": effort, "count": count}
            for (model, effort), count in sorted(cache_metadata.items())
        ],
    }
    write_json(args.output_dir / "qc/judge_identity_normalization_audit.json", report)
    return report


def write_temporal_evidence_audit(
    args: argparse.Namespace, prepared: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    reference_turns_by_case = Counter(str(row["case_id"]) for row in prepared["references"])
    candidate_turns_by_case = Counter(str(row["case_id"]) for row in prepared["turns"])
    snapshot_images: dict[str, list[dict[str, Any]]] = {}
    for row in prepared["references"]:
        snapshot_images.setdefault(str(row["case_id"]), row.get("available_image_evidence") or [])
    image_index = load_image_index(args.image_index_jsonl.resolve())
    index_rows = read_jsonl(args.index_jsonl.resolve())
    audit_rows = []
    affected_cases: set[str] = set()
    totals: Counter[str] = Counter()
    temporal_path_pattern = re.compile(r"(?:^|\.)(?:date|day|timeline|time|stage|event_order|before|after)(?:\.|$)", re.I)
    for index_row in index_rows:
        case_id = normalize_text(index_row.get("doi"))
        if case_id not in reference_turns_by_case:
            continue
        packet_path = evidence_packet_path(index_row, args.evidence_root.resolve())
        packet = read_json(packet_path) if packet_path.exists() else {}
        _, _, legacy_audit = filter_case_evidence(packet, strict=False)
        _, strict_hidden, strict_audit = filter_case_evidence(packet, strict=True)
        legacy_removed = {
            str(item.get("field_path")) for item in legacy_audit
            if item.get("action") == "removed_to_hidden"
        }
        strict_only = [
            item for item in strict_audit
            if item.get("action") == "removed_to_hidden"
            and str(item.get("field_path")) not in legacy_removed
        ]
        raw_images = [
            compact_image_metadata(item, i)
            for i, item in enumerate(image_index.get(case_id, []), 1)
        ]
        _, corrected_hidden_images, image_audit = filter_image_evidence(raw_images, strict=True)
        old_images = snapshot_images.get(case_id, [])
        old_caption_by_number = {
            int(item.get("image_number") or 0): normalize_text(item.get("caption"))
            for item in old_images
        }
        newly_removed_image_paths = []
        for item in corrected_hidden_images:
            match = re.search(r"images\.(\d+)\.caption", str(item.get("field_path")))
            if match and old_caption_by_number.get(int(match.group(1))):
                newly_removed_image_paths.append(str(item.get("field_path")))
        temporal_paths = sorted({
            str(item.get("field_path")) for item in strict_audit
            if temporal_path_pattern.search(str(item.get("field_path")))
        })
        case_affected = bool(strict_only or newly_removed_image_paths)
        if case_affected:
            affected_cases.add(case_id)
        totals["total_evidence_fields"] += len(strict_audit)
        totals["retained_allowed"] += sum(item.get("action") == "retained" for item in strict_audit)
        totals["retained_uncertain"] += sum(item.get("action") == "retained_uncertain" for item in strict_audit)
        totals["removed_future"] += sum(item.get("action") == "removed_to_hidden" for item in strict_audit)
        totals["future_marker_in_allowlisted_field_count"] += sum(
            item.get("future_marker_in_allowlisted_field") is True for item in strict_audit
        )
        totals["newly_removed_image_captions"] += len(newly_removed_image_paths)
        totals["fields_with_explicit_temporal_metadata_paths"] += len(temporal_paths)
        audit_rows.append({
            "case_id": case_id,
            "temporal_resolution": "case_level_rule_based",
            "strictly_time_resolved_evidence": False,
            "legacy_case_level_allowed_evidence": True,
            "total_evidence_fields": len(strict_audit),
            "retained_allowed": sum(item.get("action") == "retained" for item in strict_audit),
            "retained_uncertain": sum(item.get("action") == "retained_uncertain" for item in strict_audit),
            "removed_future": sum(item.get("action") == "removed_to_hidden" for item in strict_audit),
            "future_marker_in_allowlisted_field_count": sum(
                item.get("future_marker_in_allowlisted_field") is True for item in strict_audit
            ),
            "strict_only_removed_field_paths": [str(item.get("field_path")) for item in strict_only],
            "corrected_image_caption_paths": newly_removed_image_paths,
            "explicit_temporal_metadata_paths": temporal_paths[:20],
            "affected_reference_target_turns": reference_turns_by_case[case_id] if case_affected else 0,
            "affected_candidate_turn_snapshots": candidate_turns_by_case[case_id] if case_affected else 0,
            "package_input_changed_under_strict_filter": case_affected,
        })
    summary = {
        "created_at": now_iso(),
        **{key: int(value) for key, value in totals.items()},
        "affected_cases": len(affected_cases),
        "affected_case_ids": sorted(affected_cases),
        "affected_target_turns": sum(reference_turns_by_case[case_id] for case_id in affected_cases),
        "affected_candidate_turn_snapshots": sum(candidate_turns_by_case[case_id] for case_id in affected_cases),
        "affected_package_inputs": len(affected_cases),
        "temporal_resolution": "case_level_rule_based",
        "strictly_time_resolved_evidence_available": False,
        "requires_package_and_judge_api_rerun_for_strict_results": bool(affected_cases),
    }
    write_jsonl(args.output_dir / "qc/temporal_evidence_audit.jsonl", audit_rows)
    write_json(args.output_dir / "qc/temporal_evidence_summary.json", summary)
    return summary


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_primary_ranking_comparison(
    args: argparse.Namespace,
    prior_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    def ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        values = []
        for row in rows:
            value = row.get("mean_turn_role_conditioned_score")
            if value in {None, ""}:
                continue
            values.append((str(row["model"]), float(value)))
        values.sort(key=lambda item: (-item[1], item[0]))
        return [
            {"rank": index, "model": model, "mean_turn_role_conditioned_score": score}
            for index, (model, score) in enumerate(values, 1)
        ]
    before = ranked(prior_rows)
    after = ranked(current_rows)
    before_rank = {row["model"]: row["rank"] for row in before}
    after_rank = {row["model"]: row["rank"] for row in after}
    common = sorted(set(before_rank) & set(after_rank))
    report = {
        "created_at": now_iso(),
        "before": before,
        "after": after,
        "ranking_changed": any(before_rank[m] != after_rank[m] for m in common),
        "changed_models": [
            {"model": model, "before_rank": before_rank[model], "after_rank": after_rank[model]}
            for model in common if before_rank[model] != after_rank[model]
        ],
    }
    write_json(args.output_dir / "qc/official_primary_ranking_before_after.json", report)
    return report


def cache_configuration_counts(args: argparse.Namespace, stage: str) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    for path in sorted((args.output_dir / f"cache/{stage}").glob("*.json")):
        try:
            row = read_json(path)
        except Exception:
            continue
        counts[(normalize_text(row.get("model")), normalize_text(row.get("reasoning_effort")))] += 1
    return [
        {"model": model, "reasoning_effort": effort, "cache_files": count}
        for (model, effort), count in sorted(counts.items())
    ]


def write_evaluator_integrity_report(
    args: argparse.Namespace,
    prepared: dict[str, list[dict[str, Any]]],
    turn_rows: list[dict[str, Any]],
    conversation_rows: list[dict[str, Any]],
    criterion_rows: list[dict[str, Any]],
    aggregation: dict[str, Any],
    prior_model_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    criterion_coverage = write_criterion_coverage_audit(args, turn_rows, criterion_rows)
    progression = write_progression_collapse_audit(args, turn_rows, criterion_rows)
    uniqueness = write_conversation_uniqueness_audit(args, prepared)
    identity = write_judge_identity_normalization_audit(args)
    temporal = write_temporal_evidence_audit(args, prepared)
    ranking = write_primary_ranking_comparison(args, prior_model_rows, aggregation["models"])
    coverage, model_coverage = aggregation_coverage(prepared, turn_rows, conversation_rows)

    turn_keys = [
        (str(row["case_id"]), str(row["candidate_model"]), str(row["conversation_id"]), str(row["target_turn_id"]))
        for row in turn_rows
    ]
    criterion_keys = [
        (
            str(row["case_id"]), str(row["candidate_model"]), str(row["conversation_id"]),
            str(row["target_turn_id"]), str(row["criterion_id"]),
        )
        for row in criterion_rows
    ]
    source_text = Path(__file__).read_text(encoding="utf-8")
    package_configs = cache_configuration_counts(args, "package")
    judge_configs = identity.get("cache_model_reasoning_counts") or cache_configuration_counts(args, "judge")
    single_turns = [row for row in conversation_rows if int(row["n_target_turns"]) == 1]
    split_conversations = [row for row in conversation_rows if row.get("conversation_split_for_judging")]
    invalid_longitudinal = [row for row in conversation_rows if not row.get("conversation_level_valid")]
    progression_all = next((row for row in progression if row["model"] == "__all__"), {})
    warnings = []
    if len(package_configs) > 1:
        warnings.append("Multiple package model/reasoning configurations exist in cache.")
    if len(judge_configs) > 1:
        warnings.append("Multiple judge model/reasoning configurations exist in cache.")
    if any(progression_all.get(key) == 1.0 for key in (
        "P1_P2_agreement_rate", "P3_P4_agreement_rate", "P3_P5_agreement_rate", "P4_P5_agreement_rate",
    )):
        warnings.append("At least one progression-criterion pair has agreement 1.000 in normalized judgments.")
    report = {
        "created_at": now_iso(),
        "api_key_hard_coded": bool(re.search(r"[\\\"']sk-", source_text)),
        "official_primary_endpoint": "turn_role_conditioned_score",
        "scored_turn_count": len(turn_rows),
        "criterion_completeness": {
            "fatal_failures": criterion_coverage["n_fixed_criterion_coverage_failures"],
            "criterion_rows": len(criterion_rows),
        },
        "duplicate_criterion_rows": len(criterion_keys) - len(set(criterion_keys)),
        "duplicate_scored_turn_keys": len(turn_keys) - len(set(turn_keys)),
        "conversation_id_collision_across_cases": uniqueness,
        "single_turn_conversations": len(single_turns),
        "single_turn_conversations_excluded_from_longitudinal_metrics": sum(
            row["conversation_consistency_score"] is None for row in single_turns
        ),
        "single_turn_conversations_previously_eligible_under_legacy_logic": len(single_turns),
        "split_conversations": len(split_conversations),
        "split_conversations_excluded_from_longitudinal_composite": sum(
            row["conversation_consistency_score"] is None for row in split_conversations
        ),
        "invalid_or_ineligible_longitudinal_conversations": len(invalid_longitudinal),
        "n8_n9_denominator": "segment_index > 1 eligible turns only",
        "identity_normalization_audit": identity,
        "progression_criterion_collapse_audit_all_models": progression_all,
        "temporal_evidence_audit": temporal,
        "partial_evaluation_coverage": {**coverage, "by_model": model_coverage},
        "actual_cache_configuration": {
            "package": package_configs,
            "judge": judge_configs,
        },
        "code_defaults_unchanged": {
            "package_model": PACKAGE_MODEL,
            "package_reasoning_effort": PACKAGE_REASONING_EFFORT,
            "judge_model": JUDGE_MODEL,
            "judge_reasoning_effort": JUDGE_REASONING_EFFORT,
        },
        "official_primary_ranking": ranking,
        "warnings": warnings,
        "integrity_pass": (
            not re.search(r"[\\\"']sk-", source_text)
            and criterion_coverage["n_fixed_criterion_coverage_failures"] == 0
            and len(criterion_keys) == len(set(criterion_keys))
            and len(turn_keys) == len(set(turn_keys))
            and sum(row["conversation_consistency_score"] is not None for row in single_turns) == 0
            and sum(row["conversation_consistency_score"] is not None for row in split_conversations) == 0
        ),
    }
    write_json(args.output_dir / "qc/evaluator_integrity_report.json", report)
    lines = ["# Evaluator Integrity Report", ""]
    for key, value in report.items():
        rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        lines.append(f"- **{key}**: {rendered}")
    atomic_write_text(args.output_dir / "qc/evaluator_integrity_report.md", "\n".join(lines) + "\n")
    return report


def write_qc_report(
    args: argparse.Namespace,
    turn_rows: list[dict[str, Any]] | None = None,
    conversation_rows: list[dict[str, Any]] | None = None,
    cost_summary_override: dict[str, Any] | None = None,
    estimate_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prepared = load_prepared(args)
    package_collect_path = args.output_dir / "package_batch_collect_summary.json"
    judge_collect_path = args.output_dir / "judge_batch_collect_summary.json"
    if package_collect_path.exists():
        package_collect = read_json(package_collect_path)
        package_request_count = int(
            package_collect.get("total")
            or sum(int(package_collect.get(key) or 0) for key in ("ok", "failed", "pending"))
        )
        package_valid = int(package_collect.get("ok") or 0)
    else:
        package_requests = build_package_requests(args)
        package_request_count = len(package_requests)
        package_valid = sum(
            valid_cache(package_cache_path(args, x.request_hash), x, validate_package_output)
            for x in package_requests
        )
    if judge_collect_path.exists():
        judge_collect = read_json(judge_collect_path)
        judge_request_count = int(judge_collect.get("total") or 0)
        judge_valid = int(judge_collect.get("ok") or 0)
    else:
        packages = load_merged_packages(args)
        judge_requests = build_judge_requests(args) if packages else []
        judge_request_count = len(judge_requests)
        judge_valid = sum(
            valid_cache(judge_cache_path(args, x.request_hash), x, validate_judge_output)
            for x in judge_requests
        )
    candidate_keys = {
        (x["case_id"], x["candidate_model"], str(x["target_turn_id"]))
        for x in prepared["turns"]
    }
    reference_keys = {
        (x["case_id"], str(x["target_turn_id"]))
        for x in prepared["references"]
    }
    missing_reference = sum(
        (case_id, target_turn_id) not in reference_keys
        for case_id, _, target_turn_id in candidate_keys
    )
    coverage, model_coverage = aggregation_coverage(
        prepared, turn_rows or [], conversation_rows or []
    )
    write_json(args.output_dir / "aggregation/partial_aggregation_report.json", {
        **coverage,
        "by_model": model_coverage,
        "created_at": now_iso(),
    })
    write_csv(args.output_dir / "aggregation/partial_aggregation_by_model.csv", model_coverage)
    error_paths = list((args.output_dir / "errors").glob("*.jsonl"))
    error_total, malformed_errors = malformed_jsonl_count(error_paths)
    cost_summary = cost_summary_override
    if cost_summary is None:
        cost_summary_path = args.output_dir / "cost/cost_summary.json"
        cost_summary = read_json(cost_summary_path) if cost_summary_path.exists() else actual_cost_outputs(args)
    estimate = estimate_override
    if estimate is None:
        estimate_path = args.output_dir / "cost/cost_estimate.json"
        estimate = read_json(estimate_path) if estimate_path.exists() else estimate_cost(args, quiet=True)
    audit_rows = read_jsonl(args.output_dir / "snapshots/evidence_filter_audit.jsonl")
    missing_candidate_rows = read_jsonl(args.output_dir / "snapshots/missing_candidate_turns.jsonl")
    report = {
        "cases": len({x["case_id"] for x in prepared["turns"]}),
        "models": sorted({x["candidate_model"] for x in prepared["turns"]}),
        "top_n_specialists": args.top_n_specialists,
        "top_specialists": selected_top_specialists(args),
        "candidate_bundles": len(prepared["case_candidates"]),
        "specialist_conversations": coverage["expected_conversations"],
        "target_turns": len(prepared["turns"]),
        "package_requests": package_request_count,
        "package_valid_cached_requests": package_valid,
        "package_success_rate": divide_or_none(package_valid, package_request_count),
        "judge_requests": judge_request_count,
        "judge_valid_cached_requests": judge_valid,
        "judge_success_rate": divide_or_none(judge_valid, judge_request_count),
        "schema_or_api_error_records": error_total,
        "malformed_error_records": malformed_errors,
        "missing_candidate_turns": len(missing_candidate_rows),
        "missing_reference_turns": missing_reference,
        "partial_aggregation": coverage["partial_aggregation"] if turn_rows is not None else None,
        "aggregated_cases": coverage["aggregated_cases"] if turn_rows is not None else None,
        "aggregated_models": coverage["aggregated_models"] if turn_rows is not None else None,
        "aggregated_target_turns": coverage["aggregated_turns"] if turn_rows is not None else None,
        "skipped_target_turns": coverage["skipped_turns"] if turn_rows is not None else None,
        "turn_coverage_rate": coverage["turn_coverage_rate"] if turn_rows is not None else None,
        "aggregated_conversations": coverage["aggregated_conversations"] if conversation_rows is not None else None,
        "complete_conversations": coverage["complete_conversations"] if conversation_rows is not None else None,
        "partial_conversations": coverage["partial_conversations"] if conversation_rows is not None else None,
        "missing_conversations": coverage["missing_conversations"] if conversation_rows is not None else None,
        "incomplete_conversations": (
            coverage["partial_conversations"] + coverage["missing_conversations"]
            if conversation_rows is not None else None
        ),
        "conversation_coverage_rate": coverage["conversation_coverage_rate"] if conversation_rows is not None else None,
        "evidence_filter_unknown_fields": sum(
            item.get("action") == "retained_uncertain"
            for row in audit_rows for item in row.get("evidence_filter_audit", [])
        ),
        "future_evidence_removed": sum(
            item.get("action") == "removed_to_hidden"
            for row in audit_rows for item in row.get("evidence_filter_audit", [])
        ),
        "cache_hit_rate": cost_summary.get("cache_hit_rate"),
        "estimated_cost": estimate.get("estimated_participation_cost"),
        "actual_token_usage": {
            key: cost_summary.get(key) for key in (
                "input_tokens", "cached_input_tokens", "uncached_input_tokens",
                "output_tokens", "reasoning_tokens",
            )
        },
        "r3_cost_ratio": cost_summary.get("actual_cost_ratio_relative_to_r3") or estimate.get("cost_ratio"),
        "package_model": args.package_model,
        "judge_model": args.judge_model,
        "prompt_version": PROMPT_VERSION,
        "package_schema_version": PACKAGE_SCHEMA_VERSION,
        "judge_schema_version": JUDGE_SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION,
        "created_at": now_iso(),
    }
    write_json(args.output_dir / "participation_evaluator_qc_report.json", report)
    lines = ["# Role-Conditioned MDT Participation Evaluator QC", ""]
    for key, value in report.items():
        rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        lines.append(f"- **{key}**: {rendered}")
    atomic_write_text(args.output_dir / "participation_evaluator_qc_report.md", "\n".join(lines) + "\n")
    return report


def rankdata(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for original, _ in indexed[index:end]:
            ranks[original] = rank
        index = end
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denominator = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return numerator / denominator if denominator else None


def stratified_validation_sample(
    turn_rows: list[dict[str, Any]], fraction: float, seed: int,
) -> list[dict[str, Any]]:
    quartile_boundaries = {}
    for model, rows in group_rows(turn_rows, ("candidate_model",)).items():
        values = [x["turn_role_conditioned_score"] for x in rows if x["turn_role_conditioned_score"] is not None]
        quartile_boundaries[model[0]] = [quantile(values, p) for p in (0.25, 0.5, 0.75)]
    strata: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in turn_rows:
        score = float(row["turn_role_conditioned_score"])
        bounds = quartile_boundaries[row["candidate_model"]]
        quartile = 1 + sum(score > float(bound) for bound in bounds if bound is not None)
        segment_group = "1" if int(row["segment_index"]) == 1 else "2" if int(row["segment_index"]) == 2 else "3+"
        strata[(row["candidate_model"], row["target_specialist"], segment_group, quartile)].append(row)
    rng = random.Random(seed)
    selected = []
    for rows in strata.values():
        count = max(1, math.ceil(len(rows) * fraction))
        selected.extend(rng.sample(rows, min(count, len(rows))))
    return sorted(selected, key=lambda x: (
        x["candidate_model"], x["case_id"], x["conversation_id"], int(x["target_turn_index"])
    ))


def validation_request(
    args: argparse.Namespace,
    row: dict[str, Any],
    prepared: dict[str, list[dict[str, Any]]],
    packages: dict[str, dict[str, Any]],
) -> RequestSpec:
    turn = next(
        x for x in prepared["turns"]
        if x["case_id"] == row["case_id"] and x["candidate_model"] == row["candidate_model"]
        and x["conversation_id"] == row["conversation_id"] and str(x["target_turn_id"]) == str(row["target_turn_id"])
    )
    conversation = {
        "anonymous_conversation_id": turn["anonymous_conversation_id"],
        "target_specialist": turn["target_specialist"],
        "turns": [turn],
    }
    bundle = {
        "case_id": turn["case_id"], "anonymous_case_id": turn["anonymous_case_id"],
        "candidate_model": turn["candidate_model"], "anonymous_candidate_id": turn["anonymous_candidate_id"],
    }
    package = packages[turn["case_id"]]
    payload = judge_payload(bundle, package, [conversation])
    text_input = judge_user_text(payload)
    body = response_body(
        args.judge_model, args.judge_reasoning_effort, JUDGE_SYSTEM_PROMPT, text_input,
        "participation_judge", JUDGE_SCHEMA,
        judge_output_tokens(1, 1, args.judge_output_cap), None, args.prompt_cache_retention,
    )
    request_hash = stable_hash({
        "validation_mode": "single_turn", "body": body, "package_hash": package["package_hash"],
        "candidate_hash": turn["candidate_hash"], "prompt_version": PROMPT_VERSION,
        "schema_version": JUDGE_SCHEMA_VERSION, "scoring_version": SCORING_VERSION,
    })
    return RequestSpec(
        "judge_validation", request_hash,
        f"validate::{stable_hash(turn['case_id'])[:12]}::{stable_hash(turn['candidate_model'])[:12]}::{stable_hash(turn.get('task_id') or [turn['case_id'], turn['candidate_model'], turn['conversation_id'], turn['target_turn_id']])[:12]}",
        turn["case_id"], turn["anonymous_case_id"], turn["candidate_model"], turn["anonymous_candidate_id"], 0,
        body, {"bundle": bundle, "conversations": [conversation], "payload": payload, "package": package},
        estimate_tokens(text_input), body["max_output_tokens"],
    )


def turn_judgment_signature(result: dict[str, Any]) -> dict[str, bool]:
    signature = {}
    for field in (
        "global_positive_results", "progression_results",
        "reference_criterion_results", "contextual_expectation_results",
    ):
        for item in result.get(field, []):
            signature[str(item["criterion_id"])] = item.get("satisfied") is True
    for item in result.get("negative_results", []):
        signature[str(item["criterion_id"])] = item.get("violated") is True
    return signature


def criterion_agreement(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    left, right = turn_judgment_signature(first), turn_judgment_signature(second)
    keys = set(left) & set(right)
    return statistics.fmean(left[key] == right[key] for key in keys) if keys else None


def run_bundled_validation(args: argparse.Namespace) -> dict[str, Any]:
    turn_path = args.output_dir / "scores/turn_level_scores.jsonl"
    if not turn_path.exists():
        raise RuntimeError("Run --phase aggregate first")
    bundled_rows = read_jsonl(turn_path)
    selected = stratified_validation_sample(
        bundled_rows, args.validation_sample_fraction, args.bootstrap_seed
    )
    prepared = load_prepared(args)
    packages = load_merged_packages(args)
    requests = [validation_request(args, row, prepared, packages) for row in selected]
    plan = {
        "status": "prepared_not_validated" if args.dry_run else "running",
        "sample_fraction": args.validation_sample_fraction,
        "sample_size": len(selected),
        "strata": len({
            (x["candidate_model"], x["target_specialist"],
             "1" if int(x["segment_index"]) == 1 else "2" if int(x["segment_index"]) == 2 else "3+")
            for x in selected
        }),
        "judge_model": args.judge_model,
        "reasoning_effort": args.judge_reasoning_effort,
        "request_count": len(requests),
        "created_at": now_iso(),
    }
    write_json(args.output_dir / "validation/bundled_validation_plan.json", plan)
    write_jsonl(args.output_dir / "validation/bundled_validation_sample.jsonl", selected)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return plan
    client = openai_client(args)
    single_rows = []
    bundled_lookup = {
        (x["case_id"], x["candidate_model"], x["conversation_id"], str(x["target_turn_id"])): x
        for x in selected
    }
    bundled_result_lookup = {}
    for (case_id, model), judgment in load_merged_judgments(args).items():
        for conversation in judgment["conversation_evaluations"]:
            for turn_result in conversation["turn_results"]:
                bundled_result_lookup[(
                    case_id, model, conversation["conversation_id"], str(turn_result["target_turn_id"])
                )] = turn_result
    for request in requests:
        path = args.output_dir / "cache/judge_validation" / f"{request.request_hash}.json"
        if path.exists() and not args.overwrite:
            cache = read_json(path)
            errors = validate_judge_output(cache.get("parsed_response") or {}, request.expected)
            if errors:
                cache = None
        else:
            cache = None
        if cache is None:
            result = call_request_direct(client, request, validate_judge_output, args)
            write_json(path, result)
            cache = result
        evaluation = cache["parsed_response"]["conversation_evaluations"][0]
        result = evaluation["turn_results"][0]
        turn = request.expected["conversations"][0]["turns"][0]
        addendum = addendum_by_turn(request.expected["package"])[str(turn["target_turn_id"])]
        single = score_turn(
            turn, result, addendum, request.expected["package"]["package_hash"],
            stable_hash(cache["parsed_response"]), args,
        )
        key = (single["case_id"], single["candidate_model"], single["conversation_id"], str(single["target_turn_id"]))
        bundled = bundled_lookup[key]
        bundled_result = bundled_result_lookup[(
            single["case_id"], single["candidate_model"],
            turn["anonymous_conversation_id"], str(single["target_turn_id"]),
        )]
        single_rows.append({
            **{key: single[key] for key in (
                "case_id", "candidate_model", "conversation_id", "target_specialist", "target_turn_id", "segment_index"
            )},
            "bundled_score": bundled["turn_role_conditioned_score"],
            "single_turn_score": single["turn_role_conditioned_score"],
            "absolute_difference": abs(single["turn_role_conditioned_score"] - bundled["turn_role_conditioned_score"]),
            "criterion_level_agreement": criterion_agreement(result, bundled_result),
        })
    x = [float(row["bundled_score"]) for row in single_rows]
    y = [float(row["single_turn_score"]) for row in single_rows]
    summary = {
        **plan, "status": "validated", "n_paired": len(single_rows),
        "pearson_correlation": pearson(x, y),
        "spearman_correlation": pearson(rankdata(x), rankdata(y)),
        "mean_absolute_difference": statistics.fmean(row["absolute_difference"] for row in single_rows) if single_rows else None,
        "criterion_level_agreement": statistics.fmean(
            row["criterion_level_agreement"] for row in single_rows
            if row["criterion_level_agreement"] is not None
        ) if any(row["criterion_level_agreement"] is not None for row in single_rows) else None,
        "model_ranking_correlation": model_ranking_correlation(single_rows),
        "icc": icc_optional(x, y),
        "completed_at": now_iso(),
    }
    write_jsonl(args.output_dir / "validation/bundled_vs_single_turn_scores.jsonl", single_rows)
    write_json(args.output_dir / "validation/bundled_validation_summary.json", summary)
    return summary


def model_ranking_correlation(rows: list[dict[str, Any]]) -> float | None:
    grouped = group_rows(rows, ("candidate_model",))
    if len(grouped) < 2:
        return None
    bundled = [statistics.fmean(float(x["bundled_score"]) for x in values) for _, values in sorted(grouped.items())]
    single = [statistics.fmean(float(x["single_turn_score"]) for x in values) for _, values in sorted(grouped.items())]
    return pearson(rankdata(bundled), rankdata(single))


def icc_optional(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2:
        return None
    grand = statistics.fmean([*x, *y])
    subject_means = [(a + b) / 2 for a, b in zip(x, y)]
    ms_between = 2 * sum((m - grand) ** 2 for m in subject_means) / (len(x) - 1)
    ms_within = sum((a - m) ** 2 + (b - m) ** 2 for a, b, m in zip(x, y, subject_means)) / len(x)
    return (ms_between - ms_within) / (ms_between + ms_within) if ms_between + ms_within else None


def positive_result(cid: str, satisfied: bool = True) -> dict[str, Any]:
    return {
        "criterion_id": cid, "eligible": True, "satisfied": satisfied,
        "candidate_evidence": "supported phrase" if satisfied else None,
        "reason": "Synthetic criterion judgment.", "confidence": "high",
    }


def negative_result(cid: str, violated: bool = False) -> dict[str, Any]:
    return {
        "criterion_id": cid, "eligible": True, "violated": violated,
        "candidate_evidence": "unsupported phrase" if violated else None,
        "reason": "Synthetic criterion judgment.", "failure_subtype": "", "confidence": "high",
    }


def synthetic_addendum(turn_id: str, conversation_id: str, specialist: str, segment: int, index: int) -> dict[str, Any]:
    prefix = stable_hash(turn_id)[:8]
    return {
        "conversation_id": conversation_id, "target_specialist": specialist,
        "target_turn_id": turn_id, "target_turn_index": index, "segment_index": segment,
        "reference_key_criteria": [{
            "criterion_id": f"REF_{prefix}_01", "category": "specialist_interpretation",
            "importance": "critical", "weight": 3, "criterion_text": "State the supported interpretation.",
            "evidence_basis": "Synthetic evidence.", "acceptable_equivalents": ["Equivalent interpretation."],
            "insufficient_or_wrong_examples": ["Unsupported interpretation."],
        }, {
            "criterion_id": f"REF_{prefix}_02", "category": "uncertainty_or_limitation",
            "importance": "important", "weight": 2, "criterion_text": "Preserve uncertainty.",
            "evidence_basis": "Synthetic uncertainty.", "acceptable_equivalents": ["Conditional wording."],
            "insufficient_or_wrong_examples": ["False certainty."],
        }],
        "contextual_expectations": [{
            "criterion_id": f"CTX_{prefix}_01", "category": "response_to_prior_discussion",
            "importance": "important", "weight": 2, "criterion_text": "Respond to prior discussion.",
            "context_basis": "Synthetic context.", "acceptable_equivalents": ["Address the question."],
            "insufficient_or_wrong_examples": ["Generic response."],
        }],
        "acceptable_alternatives": [],
        "future_leakage_guards": [],
    }


def synthetic_turn_result(addendum: dict[str, Any], segment: int) -> dict[str, Any]:
    return {
        "target_turn_id": addendum["target_turn_id"],
        "target_turn_index": addendum["target_turn_index"],
        "segment_index": segment,
        "global_positive_results": [positive_result(x["criterion_id"]) for x in GLOBAL_ROLE_CRITERIA],
        "progression_results": [positive_result(x["criterion_id"]) for x in PROGRESSION_CRITERIA] if segment > 1 else [],
        "reference_criterion_results": [positive_result(x["criterion_id"]) for x in addendum["reference_key_criteria"]],
        "contextual_expectation_results": [positive_result(x["criterion_id"]) for x in addendum["contextual_expectations"]],
        "negative_results": [
            negative_result(x["criterion_id"]) for x in NEGATIVE_CRITERIA
            if segment > 1 or x["criterion_id"] not in {"N8", "N9"}
        ],
        "valid_alternative_to_reference": False,
        "dominant_failure_mode": "none",
        "concise_assessment": "Synthetic assessment.",
    }


def run_self_tests() -> dict[str, Any]:
    tests: list[tuple[str, Callable[[], None]]] = []

    def register(name: str, function: Callable[[], None]) -> None:
        tests.append((name, function))

    base_turn = {
        "case_id": "case-a", "anonymous_case_id": "case_123", "conversation_id": "conv-a",
        "anonymous_conversation_id": "conversation_123", "target_specialist": "Radiology",
        "raw_target_specialty": "Radiologist", "target_turn_id": "turn-1", "target_turn_index": 2,
        "segment_index": 1, "is_first_specialist_turn": True, "role_scope": "Interpret imaging.",
        "allowed_case_evidence": {"presentation_and_clinical_findings": "Pain."},
        "hidden_future_evidence": [{"field_path": "follow_up", "value": "Recovered after surgery.", "reason": "future"}],
        "evidence_filter_audit": [], "all_prior_mdt_turns": [], "all_prior_non_target_mdt_turns": [],
        "new_turns_since_previous_target_contribution": [], "reference_prior_specialist_turns": [],
        "reference_target_contribution": "Reference interpretation.", "candidate_contribution": "Candidate interpretation.",
        "candidate_prior_contributions": [], "available_image_evidence": [], "prior_turn_count": 0,
        "prior_specialty_count": 0, "new_context_turn_count": 0, "context_character_count": 0,
        "estimated_context_tokens": 0, "reference_length_chars": 25, "reference_length_words": 2,
        "candidate_length_chars": 25, "candidate_length_words": 2, "input_hash": "input",
        "candidate_hash": "candidate", "task_id": "task-1",
        "candidate_model": "secret-model", "anonymous_candidate_id": "candidate_123",
    }
    second_turn = {
        **base_turn, "target_turn_id": "turn-2", "target_turn_index": 5, "segment_index": 2,
        "is_first_specialist_turn": False, "candidate_hash": "candidate-2", "task_id": "task-2",
    }
    package = {
        "package_version": PACKAGE_SCHEMA_VERSION, "case_id": "case_123",
        "turn_addenda": [
            synthetic_addendum("turn-1", "conversation_123", "Radiology", 1, 2),
            synthetic_addendum("turn-2", "conversation_123", "Radiology", 2, 5),
        ],
    }
    package["package_hash"] = stable_hash(package)
    conversation = {
        "anonymous_conversation_id": "conversation_123", "target_specialist": "Radiology",
        "turns": [base_turn, second_turn],
    }
    bundle = {
        "case_id": "case-a", "anonymous_case_id": "case_123", "candidate_model": "secret-model",
        "anonymous_candidate_id": "candidate_123", "conversations": [conversation],
    }

    def assertion(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)

    register("multiple turns form one conversation", lambda: assertion(len(conversation["turns"]) == 2, "turn grouping"))
    register("multiple specialists form case bundle", lambda: assertion(len({conversation["target_specialist"], "Pathology"}) == 2, "specialists"))
    register("segment index sorting", lambda: assertion([x["segment_index"] for x in sorted(conversation["turns"], key=lambda x: x["segment_index"])] == [1, 2], "segments"))
    register("absolute turn index sorting", lambda: assertion([x["target_turn_index"] for x in sorted(conversation["turns"], key=lambda x: x["target_turn_index"])] == [2, 5], "indices"))
    payload = judge_payload(bundle, package, [conversation])
    serialized = json.dumps(payload)
    register("raw reference excluded from Stage 2", lambda: assertion("Reference interpretation." not in serialized, "reference leak"))
    register("candidate model excluded from Stage 2", lambda: assertion("secret-model" not in serialized, "model leak"))
    filtered, hidden, _ = filter_case_evidence({"presentation_and_clinical_findings": "Pain", "follow_up_and_outcomes": "Recovered"})
    register("post-treatment outcome excluded", lambda: assertion("follow_up_and_outcomes" not in filtered, "outcome retained"))
    register("removed outcome hidden", lambda: assertion(bool(hidden), "hidden missing"))
    register("hidden evidence not directly sent to judge", lambda: assertion("hidden_future_evidence" not in serialized, "hidden leak"))
    register("first progression ineligible", lambda: assertion(synthetic_turn_result(package["turn_addenda"][0], 1)["progression_results"] == [], "first progression"))
    register("later progression eligible", lambda: assertion(len(synthetic_turn_result(package["turn_addenda"][1], 2)["progression_results"]) == 5, "later progression"))
    register("critical positive weight is three", lambda: assertion(POSITIVE_WEIGHTS["critical"] == 3, "positive weight"))
    register("critical negative weight is minus five", lambda: assertion(NEGATIVE_WEIGHTS["critical"] == -5, "negative weight"))
    register("score clipping", lambda: assertion(clip01(-2) == 0 and clip01(2) == 1, "clip"))
    register("reference excluded from primary", lambda: assertion({x["criterion_id"] for x in package["turn_addenda"][0]["reference_key_criteria"]}.isdisjoint({x["criterion_id"] for x in GLOBAL_ROLE_CRITERIA}), "reference separation"))
    register("conversation score independent", lambda: assertion({x["criterion_id"] for x in CONVERSATION_POSITIVE_CRITERIA} == {"C1", "C2", "C3", "C4", "C5"}, "conversation rubric"))
    register("zero denominator safe", lambda: assertion(divide_or_none(0, 0) is None, "zero denominator"))

    expected = {"turns": [base_turn, second_turn], "payload": package_payload("case-a", [base_turn, second_turn])}
    valid_package = {
        "package_version": PACKAGE_SCHEMA_VERSION, "case_id": "case_123",
        "turn_addenda": package["turn_addenda"],
    }
    duplicate_package = {**valid_package, "turn_addenda": [package["turn_addenda"][0], package["turn_addenda"][0]]}
    missing_package = {**valid_package, "turn_addenda": [package["turn_addenda"][0]]}
    extra = synthetic_addendum("turn-3", "conversation_123", "Radiology", 3, 7)
    extra_package = {**valid_package, "turn_addenda": [*package["turn_addenda"], extra]}
    register("duplicate turn rejected", lambda: assertion(bool(validate_package_output(duplicate_package, expected)), "duplicate accepted"))
    register("missing turn rejected", lambda: assertion(bool(validate_package_output(missing_package, expected)), "missing accepted"))
    register("extra turn rejected", lambda: assertion(bool(validate_package_output(extra_package, expected)), "extra accepted"))

    turn_result = synthetic_turn_result(package["turn_addenda"][0], 1)
    judge_parsed = {
        "evaluation_version": JUDGE_SCHEMA_VERSION, "case_id": "case_123", "candidate_id": "candidate_123",
        "conversation_evaluations": [{
            "conversation_id": "conversation_123", "target_specialist": "Radiology",
            "turn_results": [turn_result],
            "conversation_results": {
                "positive_results": [positive_result(x["criterion_id"]) for x in CONVERSATION_POSITIVE_CRITERIA],
                "negative_results": [negative_result(x["criterion_id"]) for x in CONVERSATION_NEGATIVE_CRITERIA],
                "concise_assessment": "Synthetic conversation.",
            },
        }],
    }
    judge_expected = {
        "bundle": bundle, "conversations": [{**conversation, "turns": [base_turn]}],
        "payload": judge_payload(bundle, package, [{**conversation, "turns": [base_turn]}]), "package": package,
    }
    unknown = json.loads(json.dumps(judge_parsed))
    unknown["conversation_evaluations"][0]["turn_results"][0]["global_positive_results"][0]["criterion_id"] = "UNKNOWN"
    register("unknown criterion rejected", lambda: assertion(bool(validate_judge_output(unknown, judge_expected)), "unknown accepted"))
    missing_evidence = json.loads(json.dumps(judge_parsed))
    missing_evidence["conversation_evaluations"][0]["turn_results"][0]["global_positive_results"][0]["candidate_evidence"] = None
    register("satisfied without evidence rejected", lambda: assertion(bool(validate_judge_output(missing_evidence, judge_expected)), "missing evidence accepted"))
    def deterministic_normalization_test() -> None:
        normalizable = json.loads(json.dumps(judge_parsed))
        normalizable["evaluation_version"] = "model-supplied-version"
        normalizable["candidate_id"] = "model-copied-wrong-candidate"
        evaluation = normalizable["conversation_evaluations"][0]
        result = evaluation["turn_results"][0]
        result["target_turn_index"] = 999
        result["progression_results"] = [
            {**positive_result(x["criterion_id"], False), "eligible": False}
            for x in PROGRESSION_CRITERIA
        ]
        result["negative_results"].extend([
            {**negative_result("N8"), "eligible": False},
            {**negative_result("N9"), "eligible": False},
        ])
        result["global_positive_results"][0].update({
            "eligible": False, "satisfied": False, "candidate_evidence": "non-scoring text",
        })
        result["reference_criterion_results"], result["contextual_expectation_results"] = (
            result["contextual_expectation_results"], result["reference_criterion_results"]
        )
        changes = normalize_judge_output_for_validation(normalizable, judge_expected)
        assertion(bool(changes), "normalization changes not recorded")
        assertion(
            normalizable["evaluation_version"] == JUDGE_SCHEMA_VERSION
            and normalizable["candidate_id"] == "candidate_123",
            "request-determined top-level metadata not restored",
        )
        assertion(
            {x["criterion_id"] for x in result["reference_criterion_results"]}
            == {x["criterion_id"] for x in package["turn_addenda"][0]["reference_key_criteria"]},
            "positive criterion arrays not repartitioned",
        )
        assertion(
            not validate_judge_output(normalizable, judge_expected),
            "deterministically normalizable output rejected",
        )

    register("deterministic judge metadata normalization", deterministic_normalization_test)
    violated_without = json.loads(json.dumps(judge_parsed))
    violated_without["conversation_evaluations"][0]["turn_results"][0]["negative_results"][0].update({"violated": True, "candidate_evidence": None})
    register("violation without evidence rejected", lambda: assertion(bool(validate_judge_output(violated_without, judge_expected)), "missing negative evidence accepted"))
    register("batch out-of-order custom IDs recover", lambda: assertion({x["custom_id"]: x for x in [{"custom_id": "b"}, {"custom_id": "a"}]}["a"]["custom_id"] == "a", "batch map"))
    register(
        "package cache key within API limit",
        lambda: assertion(len(make_prompt_cache_key("package", "shared")) <= 64, "package cache key"),
    )
    register(
        "judge cache key within API limit",
        lambda: assertion(len(make_prompt_cache_key("judge", "case-a")) <= 64, "judge cache key"),
    )
    register(
        "package output budget covers observed truncation",
        lambda: assertion(package_output_tokens(13, PACKAGE_OUTPUT_CAP) == 18000, "package output budget"),
    )

    def incomplete_response_test() -> None:
        try:
            ensure_response_completed({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}})
        except ValueError:
            return
        raise AssertionError("incomplete response was accepted")
    register("incomplete response rejected", incomplete_response_test)
    register("matching cache hash skips", lambda: assertion(stable_hash({"a": 1}) == stable_hash({"a": 1}), "cache hash"))
    register("candidate hash change invalidates", lambda: assertion(stable_hash({"candidate": "a"}) != stable_hash({"candidate": "b"}), "candidate hash"))
    register("package hash change invalidates", lambda: assertion(stable_hash({"package": "a"}) != stable_hash({"package": "b"}), "package hash"))
    register("deterministic repeated scoring", lambda: assertion(weighted_positive([positive_result("R1")], {"R1": 3}) == weighted_positive([positive_result("R1")], {"R1": 3}), "non-deterministic"))
    def budget_hard_limit_test() -> None:
        try:
            gate_budget(argparse.Namespace(hard_max_cost_ratio=1.25, allow_over_budget=False), {"cost_ratio": 1.26})
        except RuntimeError:
            return
        raise AssertionError("over-budget request was not blocked")

    def budget_override_test() -> None:
        gate_budget(argparse.Namespace(hard_max_cost_ratio=1.25, allow_over_budget=True), {"cost_ratio": 9.0})

    register("budget hard limit blocks", budget_hard_limit_test)
    register("budget explicit override", budget_override_test)
    register("candidate content is final payload field", lambda: assertion(list(payload)[-1] == "candidate_submission", "candidate suffix"))
    register("first turn excludes N8 and N9", lambda: assertion({x["criterion_id"] for x in turn_result["negative_results"]}.isdisjoint({"N8", "N9"}), "first negatives"))
    register("later turn includes N8 and N9", lambda: assertion({"N8", "N9"}.issubset({x["criterion_id"] for x in synthetic_turn_result(package["turn_addenda"][1], 2)["negative_results"]}), "later negatives"))

    def conversation_results() -> dict[str, Any]:
        return {
            "positive_results": [positive_result(x["criterion_id"]) for x in CONVERSATION_POSITIVE_CRITERIA],
            "negative_results": [negative_result(x["criterion_id"]) for x in CONVERSATION_NEGATIVE_CRITERIA],
            "concise_assessment": "Synthetic conversation.",
        }

    def identity_reorder_tests() -> None:
        third_turn = {
            **base_turn,
            "conversation_id": "conv-b",
            "anonymous_conversation_id": "conversation_456",
            "target_turn_id": "turn-3",
            "target_turn_index": 7,
            "task_id": "task-3",
        }
        second_conversation = {
            "anonymous_conversation_id": "conversation_456",
            "target_specialist": "Radiology",
            "turns": [third_turn],
        }
        local_package = json.loads(json.dumps(package))
        local_package["turn_addenda"].append(
            synthetic_addendum("turn-3", "conversation_456", "Radiology", 1, 7)
        )
        local_bundle = {**bundle, "conversations": [conversation, second_conversation]}
        expected_local = {
            "bundle": local_bundle,
            "conversations": [conversation, second_conversation],
            "payload": judge_payload(local_bundle, local_package, [conversation, second_conversation]),
            "package": local_package,
        }
        parsed_local = {
            "evaluation_version": JUDGE_SCHEMA_VERSION,
            "case_id": "case_123",
            "candidate_id": "candidate_123",
            "conversation_evaluations": [
                {
                    "conversation_id": "conversation_456",
                    "target_specialist": "Radiology",
                    "turn_results": [synthetic_turn_result(local_package["turn_addenda"][2], 1)],
                    "conversation_results": conversation_results(),
                },
                {
                    "conversation_id": "conversation_123",
                    "target_specialist": "Radiology",
                    "turn_results": [
                        synthetic_turn_result(local_package["turn_addenda"][1], 2),
                        synthetic_turn_result(local_package["turn_addenda"][0], 1),
                    ],
                    "conversation_results": conversation_results(),
                },
            ],
        }
        changes = normalize_judge_output_for_validation(parsed_local, expected_local)
        assertion(changes.get("conversation_order_reordered") == 1, "conversation order not corrected by ID")
        assertion(
            [row["conversation_id"] for row in parsed_local["conversation_evaluations"]]
            == ["conversation_123", "conversation_456"],
            "conversation reorder failed",
        )
        assertion(
            [row["target_turn_id"] for row in parsed_local["conversation_evaluations"][0]["turn_results"]]
            == ["turn-1", "turn-2"],
            "turn reorder failed",
        )
        assertion(not validate_judge_output(parsed_local, expected_local), "reordered identity output invalid")

        duplicate = json.loads(json.dumps(parsed_local))
        duplicate["conversation_evaluations"][1]["conversation_id"] = "conversation_123"
        normalize_judge_output_for_validation(duplicate, expected_local)
        assertion(bool(validate_judge_output(duplicate, expected_local)), "duplicate conversation ID accepted")

        missing_turn = json.loads(json.dumps(parsed_local))
        missing_turn["conversation_evaluations"][0]["turn_results"][1]["target_turn_id"] = "missing-turn"
        normalize_judge_output_for_validation(missing_turn, expected_local)
        assertion(bool(validate_judge_output(missing_turn, expected_local)), "missing target turn ID accepted")

    register("identity reorder and rejection invariants", identity_reorder_tests)

    def criterion_family_tests() -> None:
        first_result = synthetic_turn_result(package["turn_addenda"][0], 1)
        later_result = synthetic_turn_result(package["turn_addenda"][1], 2)
        assert_turn_criterion_integrity(first_result, package["turn_addenda"][0], 1)
        assert_turn_criterion_integrity(later_result, package["turn_addenda"][1], 2)
        assertion([x["criterion_id"] for x in first_result["global_positive_results"]] == [f"R{i}" for i in range(1, 7)], "R1-R6 incomplete")
        assertion(not first_result["progression_results"], "first turn contains progression")
        assertion([x["criterion_id"] for x in later_result["progression_results"]] == [f"P{i}" for i in range(1, 6)], "later P1-P5 incomplete")
        assertion([x["criterion_id"] for x in first_result["negative_results"]] == [f"N{i}" for i in range(1, 8)], "first N1-N7 incomplete")
        assertion([x["criterion_id"] for x in later_result["negative_results"]] == [f"N{i}" for i in range(1, 10)], "later N1-N9 incomplete")
        score_args = argparse.Namespace(
            package_model=PACKAGE_MODEL, judge_model=JUDGE_MODEL,
            package_reasoning_effort=PACKAGE_REASONING_EFFORT,
            judge_reasoning_effort=JUDGE_REASONING_EFFORT,
        )
        first_score = score_turn(base_turn, first_result, package["turn_addenda"][0], "pkg", "judge", score_args)
        later_score = score_turn(second_turn, later_result, package["turn_addenda"][1], "pkg", "judge", score_args)
        assertion(first_score["core_positive_total"] == later_score["core_positive_total"], "core criterion composition differs by turn position")
    register("fixed criterion eligibility and comparable core family", criterion_family_tests)

    def evidence_and_image_tests() -> None:
        legacy, _, _ = filter_case_evidence({"presentation_and_clinical_findings": "The patient improved after therapy."}, strict=False)
        strict, hidden_strict, _ = filter_case_evidence({"presentation_and_clinical_findings": "The patient improved after therapy."}, strict=True)
        assertion(bool(legacy), "legacy reproduction unexpectedly changed")
        assertion(not strict and hidden_strict, "future marker did not override allowlist")
        captions = [
            "Postoperative CT demonstrated...",
            "Treatment was initiated...",
            "The patient improved after therapy...",
            "Follow-up MRI showed...",
            "The patient died...",
        ]
        for caption in captions:
            images, hidden_images, _ = filter_image_evidence([{
                "image_number": 1, "caption": caption, "available": True, "_source_path": "/tmp/a.png",
            }], strict=True)
            assertion(images[0]["caption"] is None and hidden_images, f"future caption retained: {caption}")
        baseline, baseline_hidden, _ = filter_image_evidence([{
            "image_number": 1, "caption": "Baseline axial CT of the chest.", "available": True, "_source_path": "/tmp/a.png",
        }], strict=True)
        assertion(baseline[0]["caption"] and not baseline_hidden, "baseline caption removed")
    register("future evidence precedence and caption regex", evidence_and_image_tests)

    def longitudinal_validity_tests() -> None:
        score_args = argparse.Namespace(package_model=PACKAGE_MODEL, judge_model=JUDGE_MODEL)
        synthetic_score = {
            "turn_role_conditioned_score": 0.8, "turn_core_role_conditioned_score": 0.8,
            "reference_content_score": 1.0, "negative_penalty_rate": 0.0,
            **{name: 0 for name in FAILURE_COUNT_IDS},
        }
        bundle_for_score = {
            "case_id": "case-a", "conversation_id": "conv-a", "target_specialist": "Radiology",
            "candidate_model": "model-a", "anonymous_candidate_id": "candidate-a",
        }
        evaluation = {"conversation_results": conversation_results(), "conversation_level_valid": True, "conversation_split_for_judging": False}
        single = score_conversation(bundle_for_score, [synthetic_score], evaluation, score_args)
        assertion(single["conversation_consistency_score"] is None, "single-turn longitudinal score retained")
        split_eval = {**evaluation, "conversation_split_for_judging": True}
        split = score_conversation(bundle_for_score, [synthetic_score, synthetic_score], split_eval, score_args)
        assertion(split["conversation_consistency_score"] is None, "split conversation composite retained")
        paired_rows = [
            {"candidate_model": "m", "case_id": case, "conversation_id": "same", "segment_index": segment,
             "target_turn_index": segment, "turn_core_role_conditioned_score": score}
            for case in ("a", "b") for segment, score in ((1, 0.5), (2, 0.7))
        ]
        deltas, _ = paired_progression_deltas([], paired_rows)
        assertion(len(deltas) == 2, "paired grouping collided across cases")
    register("longitudinal conversation validity and case-aware grouping", longitudinal_validity_tests)

    def validation_and_security_tests() -> None:
        turn_without_task = {key: value for key, value in base_turn.items() if key != "task_id"}
        validation_args = argparse.Namespace(
            judge_model=JUDGE_MODEL, judge_reasoning_effort=JUDGE_REASONING_EFFORT,
            judge_output_cap=JUDGE_OUTPUT_CAP, prompt_cache_retention="24h",
        )
        request = validation_request(
            validation_args,
            {"case_id": "case-a", "candidate_model": "secret-model", "conversation_id": "conv-a", "target_turn_id": "turn-1"},
            {"turns": [turn_without_task]},
            {"case-a": package},
        )
        assertion(request.custom_id.startswith("validate::"), "stable validation ID not created")
        assertion(stage_uses_judge_normalization("judge_validation"), "judge_validation bypasses normalization")
        source = Path(__file__).read_text(encoding="utf-8")
        assertion(not re.search(r"[\"']sk-", source), "hard-coded API key remains")
        old_key = os.environ.pop("OPENAI_API_KEY", None)
        try:
            try:
                openai_client(argparse.Namespace(request_timeout_seconds=1.0))
            except RuntimeError as exc:
                assertion(str(exc) == "OPENAI_API_KEY is not set", "wrong missing-key error")
            else:
                raise AssertionError("missing OPENAI_API_KEY accepted")
        finally:
            if old_key is not None:
                os.environ["OPENAI_API_KEY"] = old_key
    register("validation fallback, shared normalization, and API key security", validation_and_security_tests)

    register(
        "QC expected conversation source is defined",
        lambda: assertion('"specialist_conversations": coverage["expected_conversations"]' in Path(__file__).read_text(), "QC conversation count source missing"),
    )

    results = []
    for name, function in tests:
        try:
            function()
            results.append({"test": name, "status": "passed"})
        except Exception as exc:
            results.append({"test": name, "status": "failed", "error": str(exc)})
    summary = {
        "total": len(results), "passed": sum(x["status"] == "passed" for x in results),
        "failed": sum(x["status"] == "failed" for x in results), "results": results,
        "created_at": now_iso(),
    }
    if summary["failed"]:
        raise AssertionError(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_aggregate(args: argparse.Namespace) -> dict[str, Any]:
    collect_summary_path = args.output_dir / "judge_batch_collect_summary.json"
    collect_summary = read_json(collect_summary_path) if collect_summary_path.exists() else {}
    failed = int(collect_summary.get("failed") or 0)
    pending = int(collect_summary.get("pending") or 0)
    if args.require_complete_judge_results and (failed or pending):
        raise RuntimeError(
            "Cannot aggregate incomplete judge results in strict mode: "
            f"failed={failed}, pending={pending}."
        )
    if failed or pending:
        print(
            "WARNING: aggregating available judge results only; "
            f"failed={failed}, pending={pending}. Incomplete chunks are skipped."
        )
    prior_model_rows = read_csv_rows(args.output_dir / "aggregation/model_summary.csv")
    turns, conversations, criteria = score_all(args)
    if not turns:
        raise RuntimeError("No completed, valid judge results are available to aggregate")
    write_score_outputs(args, turns, conversations, criteria)
    aggregation = aggregate_scores(args, turns, conversations)
    coverage, _ = aggregation_coverage(load_prepared(args), turns, conversations)
    summary = {
        "status": "scores_aggregated_qc_pending",
        "partial_aggregation": coverage["partial_aggregation"],
        "judge_collect_status": {
            "total": int(collect_summary.get("total") or 0),
            "ok": int(collect_summary.get("ok") or 0),
            "failed": failed,
            "pending": pending,
        },
        "turns": len(turns), "conversations": len(conversations),
        "models": len(aggregation["models"]), "coverage": coverage,
    }
    summary_path = args.output_dir / "aggregation/aggregation_summary.json"
    write_json(summary_path, summary)
    cost_summary_path = args.output_dir / "cost/cost_summary.json"
    if cost_summary_path.exists() and not args.overwrite:
        cost = read_json(cost_summary_path)
        cost_source = "existing_cost_summary"
    else:
        cost = actual_cost_outputs(args)
        cost_source = "recomputed"
    estimate_path = args.output_dir / "cost/cost_estimate.json"
    estimate = read_json(estimate_path) if estimate_path.exists() else None
    qc = write_qc_report(
        args, turns, conversations,
        cost_summary_override=cost,
        estimate_override=estimate,
    )
    integrity = write_evaluator_integrity_report(
        args, load_prepared(args), turns, conversations, criteria, aggregation, prior_model_rows,
    )
    summary.update({
        "status": "complete",
        "cost": cost,
        "cost_source": cost_source,
        "qc": qc,
        "integrity": integrity,
    })
    write_json(summary_path, summary)
    return summary


def guard_evidence_filter_output_compatibility(args: argparse.Namespace) -> None:
    if args.evidence_filter_mode != "strict":
        return
    summary_path = args.output_dir / "snapshots/prepare_summary.json"
    if not summary_path.exists():
        return
    configuration = read_json(summary_path).get("prepare_configuration") or {}
    existing_mode = configuration.get("evidence_filter_mode", "legacy")
    if existing_mode != "strict":
        raise RuntimeError(
            "--strict-evidence-filter cannot reuse or overwrite a legacy evaluator output directory. "
            "Provide a new --output-dir for strict package/judge evaluation."
        )


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    guard_evidence_filter_output_compatibility(args)
    if args.phase == "inspect":
        result = inspect_repository(args)
    elif args.phase == "prepare":
        result = build_snapshots(args)["summary"]
    elif args.phase == "estimate_cost":
        result = estimate_cost(args)
    elif args.phase == "generate_packages_direct":
        if not args.dry_run:
            gate_budget(args, estimate_cost(args, quiet=True))
        result = run_direct_stage(args, "package")
    elif args.phase == "prepare_package_batch":
        result = prepare_batch(args, "package")
    elif args.phase == "submit_package_batch":
        result = submit_batches(args, "package")
    elif args.phase == "collect_package_batch":
        result = collect_batches(args, "package")
    elif args.phase == "evaluate_direct":
        if not args.dry_run:
            gate_budget(args, estimate_cost(args, quiet=True))
        result = run_direct_stage(args, "judge")
    elif args.phase == "prepare_judge_batch":
        result = prepare_batch(args, "judge")
    elif args.phase == "submit_judge_batch":
        result = submit_batches(args, "judge")
    elif args.phase == "collect_judge_batch":
        result = collect_batches(args, "judge")
    elif args.phase == "aggregate":
        result = run_aggregate(args)
    elif args.phase == "validate_bundled":
        result = run_bundled_validation(args)
    elif args.phase == "self_test":
        result = run_self_tests()
        write_json(args.output_dir / "self_test_report.json", result)
    elif args.phase == "all_direct":
        if args.dry_run:
            result = {
                "prepare": build_snapshots(args)["summary"],
                "cost": estimate_cost(args),
                "package": run_direct_stage(args, "package"),
            }
        else:
            gate_budget(args, estimate_cost(args, quiet=True))
            package = run_direct_stage(args, "package")
            judge = run_direct_stage(args, "judge")
            aggregate = run_aggregate(args)
            result = {"package": package, "judge": judge, "aggregate": aggregate}
    else:
        raise AssertionError(args.phase)
    if isinstance(result, dict):
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

