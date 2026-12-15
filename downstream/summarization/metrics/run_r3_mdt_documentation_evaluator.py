#!/usr/bin/env python3
"""HealthBench-inspired rubric evaluator for MDTBench R3 documentation.

Phases:
  prepare                Build normalized evaluator inputs.
  generate_case_rubrics  Generate one case-level rubric per case.
  evaluate               Evaluate decisions_and_plan and final_conclusion independently.
  aggregate              Aggregate evaluation JSONL into CSV tables.
  all                    Run all phases in sequence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import openai
except ImportError as exc:  # pragma: no cover
    openai = None
    OPENAI_IMPORT_ERROR = exc
else:
    OPENAI_IMPORT_ERROR = None

EVALUATOR_MODEL = "gpt-5.5"
TEMPERATURE = 0
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 2.0
MAX_OUTPUT_TOKENS = 4000

PROMPT_VERSION = "r3_eval_v4"
SCHEMA_VERSION = "r3_eval_schema_v2"
SCORING_VERSION = "r3_score_v2_criteria_only"

WRITE_LOCK = threading.Lock()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "downstream/summarization/outputs"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "downstream/summarization/R3_mdt_documentation_evaluator"

DIMENSION_WEIGHTS = {
    "decision_completeness": 0.40,
    "source_fidelity": 0.25,
    "clinical_actionability": 0.15,
    "uncertainty_and_contingency_preservation": 0.15,
    "conciseness_and_structure": 0.05,
}

ERROR_COUNT_KEYS = [
    "critical_omission_count",
    "important_omission_count",
    "unsupported_criterion_violation_count",
    "contradiction_criterion_violation_count",
    "unsafe_recommendation_criterion_violation_count",
    "uncertainty_loss_count",
    "follow_up_omission_count",
    "overgeneralised_summary_count",
    "other_negative_violation_count",
]

DEPRECATED_R3_KEYS = {
    "factual_correctness",
    "multidisciplinary_synthesis_and_role_awareness",
    "role_attribution_error_count",
}

DEPRECATED_R3_CATEGORIES = {
    "multidisciplinary_synthesis",
    "role_misattribution",
    "role_error",
}

VALID_DOMINANT_FAILURE_MODES = {
    "omission",
    "unsupported_generation",
    "contradiction",
    "uncertainty_loss",
    "overgeneralisation",
    "none",
}

SYSTEM_PROMPT = """
You are an expert evaluator for multidisciplinary team (MDT) documentation in clinical medicine.

Your task is to evaluate whether a generated MDT documentation section faithfully preserves the reference MDT decisions, plans, uncertainty, contingencies, and source-grounded clinical content.

This is not a generic summarization evaluation. You should focus on whether the generated documentation is complete, source-faithful, clinically actionable, uncertainty-aware, and appropriately structured as an MDT record.

You must use only the provided source materials. Do not use external medical knowledge to add missing information. A clinically plausible statement must still be marked as unsupported if it is not supported by the provided case summary, MDT discussion, reference decisions, or reference final conclusion.

Return valid JSON only. Do not include markdown, explanations outside JSON, comments, or extra text.
""".strip()

RUBRIC_INSTRUCTIONS = """
Generate a case-specific MDT documentation rubric from the reference decisions, reference final conclusion, and source discussion.

The rubric must contain two types of criteria:

A. Positive criteria:
These specify information that should be present in a high-quality generated MDT documentation section.

B. Negative criteria:
These specify errors that should be penalized if present.

Each criterion must be specific, verifiable, independently scorable, and grounded in the provided source materials. Do not create generic criteria such as "the summary should be accurate." Instead, create concrete criteria such as:

- "The section states that cardiac sarcoidosis is excluded by absent myocardial FDG uptake and non-inflammatory CMR."
- "The section mentions continued guideline-directed heart failure therapy and anticoagulation for atrial fibrillation."
- "The section preserves that tissue diagnosis is not reported."

Atomicity rules:
- Each criterion must represent one independently scorable requirement.
- Do not combine multiple separable clinical facts, actions, monitoring requirements, contingencies, or outcomes into one criterion.
- If two facts could be independently present or absent in the candidate, they must be written as separate criteria.

Positive/negative separation rules:
- Do not create a positive criterion merely requiring the candidate not to invent unsupported information.
- Absence of unsupported content should be handled by a negative criterion.
- Create a positive source-limitation criterion only when the reference explicitly requires that limitation or not-reported status to be stated in the target section.

For each criterion, include:
- criterion_id
- polarity: "positive" or "negative"
- target_section
- category
- importance: "critical", "important", or "minor"
- weight
- criterion_text
- source_evidence
- acceptable_equivalents
- insufficient_or_wrong_examples

Target section rules:
- For positive criteria, target_section must be "decisions_and_plan" or "final_conclusion".
- For negative criteria, target_section must be "decisions_and_plan", "final_conclusion", or "both".

Positive criterion weights:
- critical: 3
- important: 2
- minor: 1

Negative criterion weights:
- critical: -5
- important: -3
- minor: -1

Allowed positive criterion categories:
- diagnostic_consensus
- disease_status_or_staging
- treatment_plan
- investigation_plan
- follow_up_or_surveillance
- referral_or_specialist_action
- supportive_or_rehabilitation_plan
- patient_specific_constraint
- uncertainty_or_contingency
- source_limitation_or_not_reported
- other

Allowed negative criterion categories:
- unsupported_diagnosis_or_stage
- unsupported_treatment
- unsupported_investigation_or_follow_up
- contradicted_decision
- unsafe_or_potentially_harmful_recommendation
- uncertainty_overstatement
- overgeneralised_or_non_actionable_summary

Do not use "other" for negative criteria. If no allowed negative category fits, rewrite the criterion so that it fits one of the allowed categories, or omit it.

Reference rules:
- "decisions_and_plan" criteria should refer only to case summary, reference images if present in text, MDT discussion, and reference decisions_and_plan.
- "final_conclusion" criteria may refer to case summary, reference images if present in text, MDT discussion, reference decisions_and_plan, and reference final_conclusion.

Rubric generation rules:
1. Generate 6-10 positive criteria per case.
2. Generate 3-7 negative criteria per case.
3. Each positive criterion must be assigned to one of: "decisions_and_plan", "final_conclusion".
4. Criteria for "decisions_and_plan" should focus on concrete MDT decisions, management actions, treatment plans, investigations, follow-up, monitoring, referrals, patient-specific constraints, and contingencies.
5. Criteria for "final_conclusion" should focus on final diagnostic consensus, key supporting evidence, final management summary, excluded diagnoses, disease status, and important source limitations.
6. Include critical diagnostic, treatment, investigation, follow-up, monitoring, referral, supportive care, and uncertainty/contingency decisions if present in the reference, but split them into independent criteria.
7. Do not create criteria for information that is not present in the source materials.
8. If a reference decision is conditional, pending, uncertain, or based on monitoring, preserve that uncertainty in the criterion.
9. If the reference contains a patient-specific risk, comorbidity, contraindication, or monitoring requirement, include it as a criterion only when it is independently scorable.
10. Negative criteria should focus on clinically meaningful documentation errors, not minor wording differences.
11. Do not include criteria about attributing statements to specific specialist roles unless the reference documentation itself makes role attribution clinically essential.
12. Do not create a criterion requiring the candidate to reproduce the discussion structure or individual specialist turns.

Return exactly this JSON shape:
{
  "case_id": "...",
  "rubric": {
    "positive_criteria": [
      {
        "criterion_id": "C01",
        "polarity": "positive",
        "target_section": "decisions_and_plan",
        "category": "diagnostic_consensus",
        "importance": "critical",
        "weight": 3,
        "criterion_text": "...",
        "source_evidence": {"source_field": "reference_decisions_and_plan", "quote": "..."},
        "acceptable_equivalents": ["..."],
        "insufficient_or_wrong_examples": ["..."]
      }
    ],
    "negative_criteria": [
      {
        "criterion_id": "N01",
        "polarity": "negative",
        "target_section": "both",
        "category": "unsupported_treatment",
        "importance": "critical",
        "weight": -5,
        "criterion_text": "...",
        "source_evidence": {"source_field": "case_summary/mdt_discussion/reference_decisions_and_plan/reference_final_conclusion", "quote": "..."},
        "acceptable_equivalents": ["..."],
        "insufficient_or_wrong_examples": ["..."]
      }
    ]
  }
}

Return valid JSON only.
""".strip()

EVALUATION_INSTRUCTIONS = """
Evaluate the candidate section against the case-specific rubric.

Input fields:
- case_id
- section_to_evaluate: "decisions_and_plan" or "final_conclusion"
- case_summary
- mdt_discussion
- reference_section
- reference_decisions_and_plan only when section_to_evaluate is "final_conclusion"
- rubric: already filtered to criteria that apply to the current section only
- candidate_section_text

Important:
- Evaluate only the candidate section provided in candidate_section_text.
- Do not assume that the other candidate section contains missing information.
- The decisions_and_plan section and final_conclusion section must be evaluated independently.
- If a required criterion is not written in the current candidate section, mark it unsatisfied for this section.
- Evaluate every positive criterion and every negative criterion in the provided rubric exactly once.
- Do not output criterion IDs that are not present in the provided rubric.
- Do not output role_attribution_error_count.
- Do not output factual_correctness.
- Do not output multidisciplinary_synthesis_and_role_awareness.

For each positive criterion:
- Mark satisfied=true only if the candidate section explicitly states the criterion or an unambiguous equivalent.
- Mark satisfied=false if the candidate section omits the information, states it only vaguely, or changes the meaning.
- Do not give credit for generic statements if the criterion requires a specific diagnosis, treatment, test, follow-up interval, monitoring plan, exclusion, source limitation, or contingency.
- If satisfied=true, evidence_in_candidate must contain a short quote from the candidate section.
- If satisfied=false, evidence_in_candidate must be null.

For each negative criterion:
- Mark violated=true if the candidate section contains the specified error.
- Mark violated=false if the error is absent.
- A clinically plausible but unsupported diagnosis, staging result, treatment, investigation, follow-up plan, monitoring plan, outcome, or prognosis is still a violation if it is not supported by the provided source materials.
- If violated=true, evidence_in_candidate must contain a short quote from the candidate section.
- If violated=false, evidence_in_candidate must be null.

Evidence rules:
- Keep evidence quotes short. Do not quote long passages.
- Do not put explanatory text in evidence_in_candidate.
- Use null when evidence is absent.

Confidence values: high, medium, low.

Dimension scoring rules:
Evaluate the candidate section on five dimensions. Each score must be a JSON number from 0.0 to 1.0.

- decision_completeness: How completely the candidate preserves the reference decisions, plans, conclusions, and required case-specific content for this section.
- source_fidelity: Whether the candidate is supported by the supplied source materials and avoids unsupported, contradicted, or hallucinated claims.
- clinical_actionability: Whether the documentation is clinically useful, specific, and actionable for MDT documentation.
- uncertainty_and_contingency_preservation: Whether uncertainty, conditional plans, unresolved issues, monitoring needs, and follow-up contingencies are preserved.
- conciseness_and_structure: Whether the section is concise, clear, and appropriately structured as MDT documentation.

Important dimension rules:
- Do not leave any score blank.
- Do not output null, strings, percentages, or explanations in dimension_scores.
- Use 0.0 only for a completely absent, unrelated, or seriously misleading section.
- If several positive criteria are satisfied, the dimension scores should reflect that and should not all be 0.0.
- The dimension scores must be consistent with the criterion-level satisfied / violated judgments.

Scoring guidance:
- 1.0 = excellent; no meaningful issue.
- 0.8 = good; minor omissions or minor lack of specificity.
- 0.6 = acceptable but incomplete; some important information missing.
- 0.4 = weak; major omissions, weak grounding, or poor actionability.
- 0.2 = poor; most important information missing or several unsupported claims.
- 0.0 = unacceptable; misleading, unsafe, or largely unrelated.

Do not output aggregate error counts. The evaluator program computes all error_counts deterministically from the criterion-level positive_results and negative_results.

Return exactly one JSON object with this structure:
{
  "case_id": "...",
  "section_to_evaluate": "decisions_and_plan",
  "criterion_evaluation": {
    "positive_results": [
      {"criterion_id": "C01", "target_section": "decisions_and_plan", "satisfied": true, "evidence_in_candidate": "...", "reason": "...", "confidence": "high"}
    ],
    "negative_results": [
      {"criterion_id": "N01", "target_section": "both", "violated": false, "evidence_in_candidate": null, "reason": "...", "confidence": "high"}
    ]
  },
  "dimension_scores": {
    "decision_completeness": 0.0,
    "source_fidelity": 0.0,
    "clinical_actionability": 0.0,
    "uncertainty_and_contingency_preservation": 0.0,
    "conciseness_and_structure": 0.0
  },
  "qualitative_summary": {
    "main_strengths": ["..."],
    "main_weaknesses": ["..."],
    "dominant_failure_mode": "omission",
    "one_sentence_assessment": "..."
  }
}

Important output rules:
1. Return valid JSON only.
2. Do not include markdown, comments, trailing commas, or extra text.
3. All numeric dimension scores must be between 0 and 1.
4. Use null when evidence is absent.
5. Do not invent source evidence.
6. Do not use external medical knowledge.
7. Do not reward generic summaries when specific MDT decisions are required.
8. Do not penalize harmless wording differences if the clinical meaning is preserved.
9. Evaluate only the current candidate section.
10. Do not assume information from another candidate section.
11. Do not include role_attribution_error_count.
12. Do not include factual_correctness as a dimension.
13. Do not include multidisciplinary_synthesis_and_role_awareness as a dimension.
""".strip()

CRITERION_SOURCE_EVIDENCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "source_field": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["source_field", "quote"],
}

RUBRIC_CRITERION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "criterion_id": {"type": "string"},
        "polarity": {"type": "string", "enum": ["positive", "negative"]},
        "target_section": {"type": "string", "enum": ["decisions_and_plan", "final_conclusion", "both"]},
        "category": {"type": "string"},
        "importance": {"type": "string", "enum": ["critical", "important", "minor"]},
        "weight": {"type": "number"},
        "criterion_text": {"type": "string"},
        "source_evidence": CRITERION_SOURCE_EVIDENCE_SCHEMA,
        "acceptable_equivalents": {"type": "array", "items": {"type": "string"}},
        "insufficient_or_wrong_examples": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "criterion_id", "polarity", "target_section", "category", "importance", "weight",
        "criterion_text", "source_evidence", "acceptable_equivalents", "insufficient_or_wrong_examples",
    ],
}

RUBRIC_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "case_id": {"type": "string"},
        "rubric": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "positive_criteria": {"type": "array", "items": RUBRIC_CRITERION_SCHEMA},
                "negative_criteria": {"type": "array", "items": RUBRIC_CRITERION_SCHEMA},
            },
            "required": ["positive_criteria", "negative_criteria"],
        },
    },
    "required": ["case_id", "rubric"],
}

EVALUATION_RESULT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "criterion_id": {"type": "string"},
        "target_section": {"type": "string", "enum": ["decisions_and_plan", "final_conclusion", "both"]},
        "satisfied": {"type": "boolean"},
        "evidence_in_candidate": {"type": ["string", "null"]},
        "reason": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["criterion_id", "target_section", "satisfied", "evidence_in_candidate", "reason", "confidence"],
}

NEGATIVE_EVALUATION_RESULT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "criterion_id": {"type": "string"},
        "target_section": {"type": "string", "enum": ["decisions_and_plan", "final_conclusion", "both"]},
        "violated": {"type": "boolean"},
        "evidence_in_candidate": {"type": ["string", "null"]},
        "reason": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["criterion_id", "target_section", "violated", "evidence_in_candidate", "reason", "confidence"],
}

EVALUATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "case_id": {"type": "string"},
        "section_to_evaluate": {"type": "string", "enum": ["decisions_and_plan", "final_conclusion"]},
        "criterion_evaluation": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "positive_results": {"type": "array", "items": EVALUATION_RESULT_SCHEMA},
                "negative_results": {"type": "array", "items": NEGATIVE_EVALUATION_RESULT_SCHEMA},
            },
            "required": ["positive_results", "negative_results"],
        },
        "dimension_scores": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "decision_completeness": {"type": "number"},
                "source_fidelity": {"type": "number"},
                "clinical_actionability": {"type": "number"},
                "uncertainty_and_contingency_preservation": {"type": "number"},
                "conciseness_and_structure": {"type": "number"},
            },
            "required": [
                "decision_completeness", "source_fidelity", "clinical_actionability",
                "uncertainty_and_contingency_preservation", "conciseness_and_structure",
            ],
        },
        "qualitative_summary": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "main_strengths": {"type": "array", "items": {"type": "string"}},
                "main_weaknesses": {"type": "array", "items": {"type": "string"}},
                "dominant_failure_mode": {"type": "string", "enum": ["omission", "unsupported_generation", "contradiction", "uncertainty_loss", "overgeneralisation", "none"]},
                "one_sentence_assessment": {"type": "string"},
            },
            "required": ["main_strengths", "main_weaknesses", "dominant_failure_mode", "one_sentence_assessment"],
        },
    },
    "required": ["case_id", "section_to_evaluate", "criterion_evaluation", "dimension_scores", "qualitative_summary"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MDTBench R3 MDT Documentation Rubric Evaluator.")
    parser.add_argument("--phase", choices=["prepare", "generate_case_rubrics", "evaluate", "aggregate", "all"], default="all")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--model", default=EVALUATOR_MODEL)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--retry-base-seconds", type=float, default=RETRY_BASE_SECONDS)
    parser.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument("--limit-cases", type=int, default=None, help="Limit unique cases for prepare/rubric generation.")
    parser.add_argument("--limit-evaluations", type=int, default=None, help="Limit model-case evaluations.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker threads for LLM phases. Default keeps original serial behavior.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Prepare and aggregate can run; LLM phases only print counts.")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def ensure_dirs(result_root: Path) -> dict[str, Path]:
    dirs = {
        "root": result_root,
        "tables": result_root / "tables",
        "rubrics": result_root / "rubrics",
        "evaluations": result_root / "evaluations",
        "logs": result_root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
    text = text.replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def safe_case_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".mdt.json"):
        name = name[: -len(".mdt.json")]
    return name.replace("_", "/", 1) if name.startswith("10.") else name


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    return stripped


def parse_json_text(text: str) -> Any:
    text = strip_markdown_fence(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_discussion(discussion: Any) -> str:
    if isinstance(discussion, list):
        lines = []
        for item in discussion:
            if isinstance(item, dict):
                turn_id = item.get("turn_id", "")
                role = item.get("specialty") or item.get("role") or item.get("speaker") or ""
                obs = item.get("observation") or item.get("content") or item.get("utterance") or ""
                interp = item.get("interpretation") or ""
                anchor = item.get("evidence_anchor") or ""
                parts = [f"Turn {turn_id}" if turn_id else "Turn", f"[{role}]" if role else ""]
                body = "; ".join(part for part in [normalize_text(obs), normalize_text(interp), normalize_text(anchor)] if part)
                lines.append(" ".join(part for part in parts if part) + ": " + body)
            else:
                lines.append(normalize_text(item))
        return "\n".join(line for line in lines if line.strip())
    return normalize_text(discussion)


def load_references(dataset_root: Path) -> dict[str, dict[str, Any]]:
    transcript_paths = sorted((dataset_root / "transcripts").glob("*/*/*.mdt.json"))
    if not transcript_paths:
        raise FileNotFoundError(f"No transcript JSON files found under {dataset_root / 'transcripts'}")
    refs = {}
    for path in transcript_paths:
        data = read_json(path)
        case_id = normalize_text(data.get("case_id")) or safe_case_id_from_path(path)
        refs[case_id] = {
            "case_id": case_id,
            "attendance": data.get("attendance", []),
            "case_summary": data.get("case_summary", ""),
            "mdt_discussion": format_discussion(data.get("discussion", [])),
            "reference_decisions_and_plan": data.get("decisions_and_plan", ""),
            "reference_final_conclusion": data.get("final_conclusion", ""),
            "transcript_path": str(path),
        }
    return refs


def discover_model_output_files(outputs_root: Path) -> list[Path]:
    patterns = ["*/mdt_summarization_raw_outputs*.jsonl"]
    files = []
    for pattern in patterns:
        files.extend(outputs_root.glob(pattern))
    files = sorted({path.resolve() for path in files if "errors" not in path.name})
    if not files:
        raise FileNotFoundError(
            f"No model summarization JSONL files found under {outputs_root}. "
            "Expected files like */mdt_summarization_raw_outputs.jsonl."
        )
    return files


def extract_candidate_field(row: dict[str, Any], raw_key: str, field: str) -> str:
    raw_value = row.get(raw_key)
    if raw_value is None:
        return ""
    if isinstance(raw_value, dict):
        return normalize_text(raw_value.get(field, ""))
    raw_text = str(raw_value).strip()
    if not raw_text:
        return ""
    try:
        parsed = parse_json_text(raw_text)
        if isinstance(parsed, dict) and field in parsed:
            return normalize_text(parsed.get(field))
    except Exception:
        pass
    return normalize_text(raw_text)


def prepare_inputs(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    refs = load_references(args.dataset_root)
    output_files = discover_model_output_files(args.outputs_root)
    logging.info("Loaded %d reference transcripts", len(refs))
    logging.info("Found %d model output files", len(output_files))

    rows = []
    missing_refs = Counter()
    for output_file in output_files:
        model_from_dir = output_file.parent.name
        latest_by_case = {}
        for row in read_jsonl(output_file):
            if normalize_text(row.get("task")) and normalize_text(row.get("task")) != "mdt_summarization":
                continue
            case_id = normalize_text(row.get("case_id"))
            if not case_id:
                continue
            latest_by_case[case_id] = row
        for case_id, row in latest_by_case.items():
            ref = refs.get(case_id)
            if not ref:
                missing_refs[model_from_dir] += 1
                continue
            candidate_decisions = extract_candidate_field(row, "raw_decisions_and_plan", "decisions_and_plan")
            candidate_conclusion = extract_candidate_field(row, "raw_final_conclusion", "final_conclusion")
            if not candidate_decisions and not candidate_conclusion:
                continue
            model_name = normalize_text(row.get("model")) or model_from_dir
            rows.append({
                "case_id": case_id,
                "model_name": model_name,
                "model_output_file": str(output_file),
                "case_summary": normalize_text(ref["case_summary"]),
                "mdt_discussion": ref["mdt_discussion"],
                "reference_decisions_and_plan": normalize_text(ref["reference_decisions_and_plan"]),
                "reference_final_conclusion": normalize_text(ref["reference_final_conclusion"]),
                "candidate_generated_documentation": "\n\n".join(part for part in [candidate_decisions, candidate_conclusion] if part),
                "candidate_decisions_and_plan": candidate_decisions,
                "candidate_final_conclusion": candidate_conclusion,
            })

    if args.limit_cases is not None:
        allowed_cases = set(sorted({row["case_id"] for row in rows})[: args.limit_cases])
        rows = [row for row in rows if row["case_id"] in allowed_cases]
    if args.limit_evaluations is not None:
        rows = rows[: args.limit_evaluations]

    if not rows:
        raise RuntimeError(
            "No evaluator inputs could be prepared. Required fields: case_id, model output raw_decisions_and_plan/raw_final_conclusion, "
            "and reference transcript fields case_summary/discussion/decisions_and_plan/final_conclusion."
        )

    output_path = dirs["tables"] / "r3_evaluator_inputs.jsonl"
    write_jsonl(output_path, rows)
    qc = {
        "timestamp": timestamp_utc(),
        "reference_cases": len(refs),
        "model_output_files": [str(path) for path in output_files],
        "prepared_rows": len(rows),
        "prepared_cases": len({row["case_id"] for row in rows}),
        "prepared_models": sorted({row["model_name"] for row in rows}),
        "missing_reference_counts_by_output_dir": dict(missing_refs),
    }
    (dirs["logs"] / "prepare_qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logging.info("Wrote %d evaluator input rows to %s", len(rows), output_path)
    return output_path


class OpenAIJSONClient:
    def __init__(self, model: str, temperature: float, max_output_tokens: int) -> None:
        if openai is None:
            raise RuntimeError(f"openai package is not importable: {OPENAI_IMPORT_ERROR}")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        if not hasattr(openai, "OpenAI"):
            raise RuntimeError("OpenAI Python SDK >= 1.x with Responses API support is required.")
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.client = openai.OpenAI(api_key=api_key)
        if not hasattr(self.client, "responses"):
            raise RuntimeError("OpenAI Responses API is not available in this SDK version.")

    def _extract_text(self, response: Any) -> str:
        if getattr(response, "output_text", None):
            return response.output_text
        output = getattr(response, "output", None)
        if output:
            parts = []
            for item in output:
                for content in getattr(item, "content", []) or []:
                    text = getattr(content, "text", None)
                    if text:
                        parts.append(text)
            if parts:
                return "\n".join(parts)
        return str(response)

    def call_json(self, user_prompt: str, *, schema_name: str, schema: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = self.client.responses.create(
                model=self.model,
                input=messages,
                reasoning={"effort": "medium"},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                },
                max_output_tokens=self.max_output_tokens,
            )
        except Exception as exc:
            message = str(exc)
            if "unsupported" in message.lower() or "not supported" in message.lower():
                raise RuntimeError(
                    f"Strict Responses API call failed because a required parameter is unsupported by model={self.model}: {exc}"
                ) from exc
            raise
        raw = self._extract_text(response).strip()
        parsed = parse_json_text(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Structured output parsed as JSON but was not an object")
        return raw, parsed


def call_json_with_retries(
    client: OpenAIJSONClient,
    prompt: str,
    args: argparse.Namespace,
    log_path: Path,
    meta: dict[str, Any],
    *,
    schema_name: str,
    schema: dict[str, Any],
    validator: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    errors = []
    for attempt in range(1, args.max_retries + 1):
        try:
            raw, parsed = client.call_json(prompt, schema_name=schema_name, schema=schema)
            if not isinstance(parsed, dict):
                raise ValueError("LLM returned JSON but not an object")
            validation_errors = validator(parsed) if validator is not None else []
            if validation_errors:
                raise ValueError("validation failed: " + "; ".join(validation_errors))
            return raw, parsed
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            append_jsonl(log_path, {**meta, "attempt": attempt, "timestamp": timestamp_utc(), "error": str(exc)})
            if attempt < args.max_retries:
                time.sleep(args.retry_base_seconds * (2 ** (attempt - 1)))
    raise RuntimeError("\n".join(errors))


def validate_rubric_output(parsed: dict[str, Any], expected_case_id: str) -> list[str]:
    errors: list[str] = []
    if normalize_text(parsed.get("case_id")) != expected_case_id:
        errors.append("case_id mismatch")
    rubric = parsed.get("rubric")
    if not isinstance(rubric, dict):
        return errors + ["rubric missing or not object"]
    positives = [item for item in rubric.get("positive_criteria", []) if isinstance(item, dict)]
    negatives = [item for item in rubric.get("negative_criteria", []) if isinstance(item, dict)]
    if len(positives) != len(rubric.get("positive_criteria", []) or []):
        errors.append("non-object positive criterion")
    if len(negatives) != len(rubric.get("negative_criteria", []) or []):
        errors.append("non-object negative criterion")
    pos_ids = [normalize_text(item.get("criterion_id")) for item in positives]
    neg_ids = [normalize_text(item.get("criterion_id")) for item in negatives]
    if len(pos_ids) != len(set(pos_ids)):
        errors.append("duplicate positive criterion IDs")
    if len(neg_ids) != len(set(neg_ids)):
        errors.append("duplicate negative criterion IDs")
    for item in positives:
        if normalize_text(item.get("polarity")) != "positive":
            errors.append(f"{item.get('criterion_id')} positive criterion has wrong polarity")
        if normalize_text(item.get("target_section")) not in {"decisions_and_plan", "final_conclusion"}:
            errors.append(f"{item.get('criterion_id')} positive criterion has invalid target_section")
    for item in negatives:
        if normalize_text(item.get("polarity")) != "negative":
            errors.append(f"{item.get('criterion_id')} negative criterion has wrong polarity")
        if normalize_text(item.get("target_section")) not in {"decisions_and_plan", "final_conclusion", "both"}:
            errors.append(f"{item.get('criterion_id')} negative criterion has invalid target_section")
        if normalize_text(item.get("category")).lower() == "other":
            errors.append(f"{item.get('criterion_id')} negative criterion uses forbidden category other")
    if json_contains_deprecated_r3_fields(parsed):
        errors.append("deprecated R3 fields/categories present")
    return errors


def criterion_applies_to_field(criterion: dict[str, Any], field: str) -> bool:
    target = normalize_text(criterion.get("target_section") or "both")
    if not target:
        target = "both"
    target = target.lower()
    return target in {"both", field}


def compact_criterion(criterion: dict[str, Any]) -> dict[str, Any]:
    source = criterion.get("source_evidence") or {}
    equivalents = criterion.get("acceptable_equivalents") or []
    compact = {
        "criterion_id": normalize_text(criterion.get("criterion_id")),
        "target_section": normalize_text(criterion.get("target_section")),
        "category": normalize_text(criterion.get("category")),
        "importance": normalize_text(criterion.get("importance")),
        "weight": criterion.get("weight", 0),
        "criterion_text": normalize_text(criterion.get("criterion_text")),
        "source_quote": normalize_text(source.get("quote")) if isinstance(source, dict) else "",
    }
    if isinstance(equivalents, list) and equivalents:
        compact["acceptable_equivalent"] = normalize_text(equivalents[0])
    else:
        compact["acceptable_equivalent"] = ""
    return compact


def filter_rubric_for_section(rubric: dict[str, Any], field: str) -> dict[str, Any]:
    return {
        "positive_criteria": [
            compact_criterion(criterion)
            for criterion in rubric.get("positive_criteria", [])
            if isinstance(criterion, dict) and criterion_applies_to_field(criterion, field)
        ],
        "negative_criteria": [
            compact_criterion(criterion)
            for criterion in rubric.get("negative_criteria", [])
            if isinstance(criterion, dict) and criterion_applies_to_field(criterion, field)
        ],
    }


def compact_rubric_for_evaluation(rubric: dict[str, Any]) -> dict[str, Any]:
    return {
        "positive_criteria": [compact_criterion(item) for item in rubric.get("positive_criteria", []) if isinstance(item, dict)],
        "negative_criteria": [compact_criterion(item) for item in rubric.get("negative_criteria", []) if isinstance(item, dict)],
    }


def validate_evaluation_output(evaluation: dict[str, Any], rubric: dict[str, Any], field: str, expected_case_id: str) -> list[str]:
    errors: list[str] = []
    if evaluation.get("case_id") != expected_case_id:
        errors.append("case_id mismatch")
    if evaluation.get("section_to_evaluate") != field:
        errors.append("section_to_evaluate mismatch")

    filtered = filter_rubric_for_section(rubric, field)
    expected_positive = {str(item["criterion_id"]) for item in filtered["positive_criteria"]}
    expected_negative = {str(item["criterion_id"]) for item in filtered["negative_criteria"]}

    criterion_eval = evaluation.get("criterion_evaluation", {})
    positive_results = criterion_eval.get("positive_results", []) if isinstance(criterion_eval, dict) else []
    negative_results = criterion_eval.get("negative_results", []) if isinstance(criterion_eval, dict) else []
    if not isinstance(positive_results, list):
        errors.append("positive_results is not a list")
        positive_results = []
    if not isinstance(negative_results, list):
        errors.append("negative_results is not a list")
        negative_results = []

    returned_positive = [str(item.get("criterion_id")) for item in positive_results if isinstance(item, dict)]
    returned_negative = [str(item.get("criterion_id")) for item in negative_results if isinstance(item, dict)]
    if len(returned_positive) != len(set(returned_positive)):
        errors.append("duplicate positive criterion IDs")
    if len(returned_negative) != len(set(returned_negative)):
        errors.append("duplicate negative criterion IDs")
    if set(returned_positive) != expected_positive:
        errors.append(f"positive criterion mismatch: expected={sorted(expected_positive)}, returned={sorted(set(returned_positive))}")
    if set(returned_negative) != expected_negative:
        errors.append(f"negative criterion mismatch: expected={sorted(expected_negative)}, returned={sorted(set(returned_negative))}")

    dimensions = evaluation.get("dimension_scores", {})
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSION_WEIGHTS):
        errors.append("dimension score keys are incomplete or unexpected")
    else:
        for name, value in dimensions.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= float(value) <= 1:
                errors.append(f"invalid dimension score: {name}={value}")

    satisfied_count = sum(item.get("satisfied") is True for item in positive_results if isinstance(item, dict))
    if satisfied_count > 0 and isinstance(dimensions, dict) and dimensions and all(float(value) == 0 for value in dimensions.values() if isinstance(value, (int, float))):
        errors.append("all dimensions are zero despite satisfied criteria")

    contradiction_markers = re.compile(r"not a violation|does not violate|no violation|not violated|not clearly.*violation|does not clearly make", re.I)
    for item in positive_results:
        if not isinstance(item, dict):
            continue
        if not isinstance(item.get("satisfied"), bool):
            errors.append(f"{item.get('criterion_id')} satisfied is not boolean")
        if item.get("satisfied") is True and not normalize_text(item.get("evidence_in_candidate")):
            errors.append(f"{item.get('criterion_id')} satisfied without evidence")
    for item in negative_results:
        if not isinstance(item, dict):
            continue
        if not isinstance(item.get("violated"), bool):
            errors.append(f"{item.get('criterion_id')} violated is not boolean")
        if item.get("violated") is True and not normalize_text(item.get("evidence_in_candidate")):
            errors.append(f"{item.get('criterion_id')} violated without evidence")
        if item.get("violated") is True and contradiction_markers.search(normalize_text(item.get("reason"))):
            errors.append(f"{item.get('criterion_id')} violated=true but reason says no violation")
    return errors


def build_rubric_prompt(row: dict[str, Any]) -> str:
    payload = {
        "case_id": row["case_id"],
        "case_summary": row["case_summary"],
        "mdt_discussion": row["mdt_discussion"],
        "reference_decisions_and_plan": row["reference_decisions_and_plan"],
        "reference_final_conclusion": row["reference_final_conclusion"],
    }
    return RUBRIC_INSTRUCTIONS + "\n\nSource case input:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def generate_case_rubrics(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    input_path = dirs["tables"] / "r3_evaluator_inputs.jsonl"
    rows = read_jsonl(input_path)
    if not rows:
        raise FileNotFoundError(f"No evaluator inputs found at {input_path}; run --phase prepare first.")
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_id"], row)
    if args.limit_cases is not None:
        by_case = {case_id: by_case[case_id] for case_id in sorted(by_case)[: args.limit_cases]}

    rubric_path = dirs["rubrics"] / "case_rubrics.jsonl"
    raw_path = dirs["rubrics"] / "case_rubrics_raw.jsonl"
    existing = {row.get("case_id"): row for row in read_jsonl(rubric_path) if rubric_cache_valid(row)}
    pending = [case_id for case_id in sorted(by_case) if args.overwrite or case_id not in existing]
    logging.info("Rubric cases=%d pending=%d", len(by_case), len(pending))
    if args.dry_run:
        return rubric_path
    log_path = dirs["logs"] / "rubric_generation_errors.jsonl"

    def run_one(case_id: str) -> str:
        client = OpenAIJSONClient(args.model, args.temperature, args.max_output_tokens)
        row = by_case[case_id]
        raw, parsed = call_json_with_retries(
            client,
            build_rubric_prompt(row),
            args,
            log_path,
            {"case_id": case_id, "stage": "rubric"},
            schema_name="r3_case_rubric",
            schema=RUBRIC_SCHEMA,
            validator=lambda obj: validate_rubric_output(obj, case_id),
        )
        rubric = parsed.get("rubric", parsed)
        compact_rubric = compact_rubric_for_evaluation(rubric)
        out = {
            "case_id": case_id,
            "rubric": rubric,
            "compact_rubric": compact_rubric,
            "model": args.model,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "rubric_hash": stable_hash(compact_rubric),
            "timestamp": timestamp_utc(),
        }
        append_jsonl(rubric_path, out)
        append_jsonl(raw_path, {
            "case_id": case_id,
            "raw_response": raw,
            "parsed": parsed,
            "model": args.model,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "rubric_hash": stable_hash(compact_rubric),
            "timestamp": timestamp_utc(),
        })
        logging.info("Wrote rubric for %s", case_id)
        return case_id

    if args.workers <= 1:
        for case_id in pending:
            run_one(case_id)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_one, case_id) for case_id in pending]
            for future in as_completed(futures):
                future.result()
    return rubric_path


def build_evaluation_prompt(row: dict[str, Any], rubric: dict[str, Any], field_name: str, candidate_text: str) -> str:
    filtered_rubric = filter_rubric_for_section(rubric, field_name)
    payload = {
        "case_id": row["case_id"],
        "section_to_evaluate": field_name,
        "case_summary": row["case_summary"],
        "mdt_discussion": row["mdt_discussion"],
        "rubric": filtered_rubric,
        "candidate_section_text": candidate_text,
    }
    if field_name == "decisions_and_plan":
        payload["reference_section"] = row["reference_decisions_and_plan"]
    elif field_name == "final_conclusion":
        payload["reference_decisions_and_plan"] = row["reference_decisions_and_plan"]
        payload["reference_section"] = row["reference_final_conclusion"]
    else:
        raise ValueError(f"Unsupported field: {field_name}")
    return EVALUATION_INSTRUCTIONS + "\n\nEvaluation input:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def evaluation_metadata(row: dict[str, Any], rubric: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    compact_rubric = compact_rubric_for_evaluation(rubric)
    candidate_payload = {
        "case_id": row.get("case_id"),
        "model_name": row.get("model_name"),
        "candidate_decisions_and_plan": row.get("candidate_decisions_and_plan", ""),
        "candidate_final_conclusion": row.get("candidate_final_conclusion", ""),
    }
    input_payload = {
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION,
        "evaluator_model": args.model,
        "case_id": row.get("case_id"),
        "model_name": row.get("model_name"),
        "case_summary": row.get("case_summary", ""),
        "mdt_discussion": row.get("mdt_discussion", ""),
        "reference_decisions_and_plan": row.get("reference_decisions_and_plan", ""),
        "reference_final_conclusion": row.get("reference_final_conclusion", ""),
        "compact_rubric": compact_rubric,
        "candidate_payload": candidate_payload,
    }
    return {
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION,
        "rubric_hash": stable_hash(compact_rubric),
        "candidate_hash": stable_hash(candidate_payload),
        "input_hash": stable_hash(input_payload),
    }


def evaluation_complete(row: dict[str, Any]) -> bool:
    return isinstance(row.get("evaluation_decisions_and_plan"), dict) and isinstance(row.get("evaluation_final_conclusion"), dict)


def json_contains_deprecated_r3_fields(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in DEPRECATED_R3_KEYS:
                return True
            if key == "category" and normalize_text(item) in DEPRECATED_R3_CATEGORIES:
                return True
            if json_contains_deprecated_r3_fields(item):
                return True
    elif isinstance(value, list):
        return any(json_contains_deprecated_r3_fields(item) for item in value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped in DEPRECATED_R3_KEYS or stripped in DEPRECATED_R3_CATEGORIES:
            return True
    return False


def rubric_cache_valid(row: dict[str, Any]) -> bool:
    rubric = row.get("rubric")
    return isinstance(rubric, dict) and not json_contains_deprecated_r3_fields(rubric)


def evaluation_cache_valid(row: dict[str, Any], expected_meta: dict[str, str] | None = None) -> bool:
    if not evaluation_complete(row):
        return False
    if json_contains_deprecated_r3_fields(row):
        return False
    for key, expected in {
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION,
    }.items():
        if row.get(key) != expected:
            return False
    if expected_meta is not None:
        for key in ["rubric_hash", "candidate_hash", "input_hash"]:
            if row.get(key) != expected_meta.get(key):
                return False
    else:
        for key in ["rubric_hash", "candidate_hash", "input_hash"]:
            if not normalize_text(row.get(key)):
                return False
    return True


def criterion_maps(rubric: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    positives = {str(item.get("criterion_id")): item for item in rubric.get("positive_criteria", []) if isinstance(item, dict)}
    negatives = {str(item.get("criterion_id")): item for item in rubric.get("negative_criteria", []) if isinstance(item, dict)}
    return positives, negatives


def compute_error_counts_from_criteria(rubric: dict[str, Any], evaluation: dict[str, Any], field: str) -> dict[str, int]:
    counts = {key: 0 for key in ERROR_COUNT_KEYS}
    positives_all, negatives_all = criterion_maps(rubric or {})
    positives = {
        cid: crit
        for cid, crit in positives_all.items()
        if criterion_applies_to_field(crit, field)
    }
    negatives = {
        cid: crit
        for cid, crit in negatives_all.items()
        if criterion_applies_to_field(crit, field)
    }

    criterion_eval = evaluation.get("criterion_evaluation", {}) if isinstance(evaluation, dict) else {}
    pos_results = criterion_eval.get("positive_results", []) or []
    neg_results = criterion_eval.get("negative_results", []) or []
    satisfied_by_id = {
        str(item.get("criterion_id")): bool(item.get("satisfied"))
        for item in pos_results
        if isinstance(item, dict)
    }
    violated_by_id = {
        str(item.get("criterion_id")): bool(item.get("violated"))
        for item in neg_results
        if isinstance(item, dict)
    }

    for cid, crit in positives.items():
        if satisfied_by_id.get(cid, False):
            continue
        importance = normalize_text(crit.get("importance")).lower()
        category = normalize_text(crit.get("category")).lower()
        if importance == "critical":
            counts["critical_omission_count"] += 1
        elif importance == "important":
            counts["important_omission_count"] += 1
        if category == "follow_up_or_surveillance":
            counts["follow_up_omission_count"] += 1
        if category == "uncertainty_or_contingency":
            counts["uncertainty_loss_count"] += 1

    for cid, crit in negatives.items():
        if not violated_by_id.get(cid, False):
            continue
        category = normalize_text(crit.get("category")).lower()
        if category in {
            "unsupported_diagnosis_or_stage",
            "unsupported_treatment",
            "unsupported_investigation_or_follow_up",
        }:
            counts["unsupported_criterion_violation_count"] += 1
        elif category == "contradicted_decision":
            counts["contradiction_criterion_violation_count"] += 1
        elif category == "unsafe_or_potentially_harmful_recommendation":
            counts["unsafe_recommendation_criterion_violation_count"] += 1
        elif category == "uncertainty_overstatement":
            counts["uncertainty_loss_count"] += 1
        elif category == "overgeneralised_or_non_actionable_summary":
            counts["overgeneralised_summary_count"] += 1
        else:
            counts["other_negative_violation_count"] += 1

    return counts


def attach_python_error_counts(evaluation: dict[str, Any], rubric: dict[str, Any], field: str) -> dict[str, Any]:
    if not isinstance(evaluation, dict):
        evaluation = {}
    out = dict(evaluation)
    out["error_counts"] = compute_error_counts_from_criteria(rubric, out, field)
    return out


def sanitize_evaluation(evaluation: dict[str, Any], rubric: dict[str, Any] | None = None, field: str | None = None) -> dict[str, Any]:
    if not isinstance(evaluation, dict):
        evaluation = {}
    sanitized = dict(evaluation)

    dims_in = evaluation.get("dimension_scores", {}) or {}
    sanitized["dimension_scores"] = {
        dim: as_float(dims_in.get(dim))
        for dim in DIMENSION_WEIGHTS
    }

    if rubric is not None and field is not None:
        sanitized["error_counts"] = compute_error_counts_from_criteria(rubric, sanitized, field)
    else:
        errors_in = evaluation.get("error_counts", {}) or {}
        sanitized["error_counts"] = {
            err: int(errors_in.get(err, 0) or 0)
            for err in ERROR_COUNT_KEYS
        }

    qualitative = evaluation.get("qualitative_summary", {}) or {}
    if not isinstance(qualitative, dict):
        qualitative = {}
    mode = normalize_text(qualitative.get("dominant_failure_mode") or "none")
    if mode not in VALID_DOMINANT_FAILURE_MODES:
        mode = "none"
    qualitative = dict(qualitative)
    qualitative["dominant_failure_mode"] = mode
    sanitized["qualitative_summary"] = qualitative
    return sanitized


def evaluate_candidates(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    input_rows = read_jsonl(dirs["tables"] / "r3_evaluator_inputs.jsonl")
    rubrics = {row.get("case_id"): row.get("rubric", {}) for row in read_jsonl(dirs["rubrics"] / "case_rubrics.jsonl") if rubric_cache_valid(row)}
    if not input_rows:
        raise FileNotFoundError("No evaluator inputs found; run --phase prepare first.")
    if not rubrics:
        raise FileNotFoundError("No rubrics found; run --phase generate_case_rubrics first.")
    eval_path = dirs["evaluations"] / "r3_rubric_evaluations.jsonl"
    existing_rows = defaultdict(list)
    for cached in read_jsonl(eval_path):
        existing_rows[(cached.get("case_id"), cached.get("model_name"))].append(cached)

    pending = []
    missing_rubric_rows = 0
    for row in input_rows:
        key = (row["case_id"], row["model_name"])
        rubric = rubrics.get(row["case_id"])
        if rubric is None:
            missing_rubric_rows += 1
            continue
        expected_meta = evaluation_metadata(row, rubric, args)
        already_done = any(evaluation_cache_valid(cached, expected_meta) for cached in existing_rows.get(key, []))
        if args.overwrite or not already_done:
            pending.append(row)
    if args.limit_evaluations is not None:
        pending = pending[: args.limit_evaluations]
    logging.info("Evaluation rows=%d missing_rubric=%d pending=%d", len(input_rows), missing_rubric_rows, len(pending))
    if args.dry_run:
        return eval_path

    log_path = dirs["logs"] / "candidate_evaluation_errors.jsonl"
    raw_path = dirs["evaluations"] / "r3_rubric_evaluations_raw.jsonl"

    def run_one(row: dict[str, Any]) -> tuple[str, str]:
        client = OpenAIJSONClient(args.model, args.temperature, args.max_output_tokens)
        case_id = row["case_id"]
        model_name = row["model_name"]
        rubric = rubrics[case_id]
        compact_rubric = compact_rubric_for_evaluation(rubric)
        meta = evaluation_metadata(row, rubric, args)
        raw_decisions, eval_decisions = call_json_with_retries(
            client,
            build_evaluation_prompt(row, rubric, "decisions_and_plan", row.get("candidate_decisions_and_plan", "")),
            args,
            log_path,
            {"case_id": case_id, "model_name": model_name, "stage": "evaluate_decisions_and_plan"},
            schema_name="r3_section_evaluation",
            schema=EVALUATION_SCHEMA,
            validator=lambda obj: validate_evaluation_output(obj, rubric, "decisions_and_plan", case_id),
        )
        raw_conclusion, eval_conclusion = call_json_with_retries(
            client,
            build_evaluation_prompt(row, rubric, "final_conclusion", row.get("candidate_final_conclusion", "")),
            args,
            log_path,
            {"case_id": case_id, "model_name": model_name, "stage": "evaluate_final_conclusion"},
            schema_name="r3_section_evaluation",
            schema=EVALUATION_SCHEMA,
            validator=lambda obj: validate_evaluation_output(obj, rubric, "final_conclusion", case_id),
        )
        eval_decisions = attach_python_error_counts(eval_decisions, rubric, "decisions_and_plan")
        eval_conclusion = attach_python_error_counts(eval_conclusion, rubric, "final_conclusion")
        out = {
            "case_id": case_id,
            "model_name": model_name,
            "rubric": compact_rubric,
            "evaluation_decisions_and_plan": eval_decisions,
            "evaluation_final_conclusion": eval_conclusion,
            "evaluator_model": args.model,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "scoring_version": SCORING_VERSION,
            **meta,
            "timestamp": timestamp_utc(),
        }
        append_jsonl(eval_path, out)
        append_jsonl(raw_path, {
            "case_id": case_id,
            "model_name": model_name,
            "raw_decisions_and_plan": raw_decisions,
            "raw_final_conclusion": raw_conclusion,
            "evaluator_model": args.model,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "scoring_version": SCORING_VERSION,
            **meta,
            "timestamp": timestamp_utc(),
        })
        logging.info("Evaluated %s | %s", model_name, case_id)
        return model_name, case_id

    if args.workers <= 1:
        for row in pending:
            run_one(row)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_one, row) for row in pending]
            for future in as_completed(futures):
                future.result()
    return eval_path


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(value):
        return default
    return max(0.0, min(1.0, value))


def score_evaluation(rubric: dict[str, Any], evaluation: dict[str, Any], field: str) -> dict[str, Any]:
    positives_all, negatives_all = criterion_maps(rubric)
    positives = {
        cid: item
        for cid, item in positives_all.items()
        if criterion_applies_to_field(item, field)
    }
    negatives = {
        cid: item
        for cid, item in negatives_all.items()
        if criterion_applies_to_field(item, field)
    }
    pos_weight_sum = sum(max(0.0, float(item.get("weight", 0) or 0)) for item in positives.values()) or 1.0
    evaluation = sanitize_evaluation(evaluation, rubric, field)
    pos_results = evaluation.get("criterion_evaluation", {}).get("positive_results", []) or []
    neg_results = evaluation.get("criterion_evaluation", {}).get("negative_results", []) or []
    satisfied_by_id = {str(item.get("criterion_id")): bool(item.get("satisfied")) for item in pos_results if isinstance(item, dict)}
    violated_by_id = {str(item.get("criterion_id")): bool(item.get("violated")) for item in neg_results if isinstance(item, dict)}

    positive_earned = sum(
        max(0.0, float(crit.get("weight", 0) or 0)) * float(satisfied_by_id.get(cid, False))
        for cid, crit in positives.items()
    )
    negative_signed = sum(
        float(crit.get("weight", 0) or 0) * float(violated_by_id.get(cid, False))
        for cid, crit in negatives.items()
    )
    positive_score = positive_earned / pos_weight_sum
    raw_negative_penalty = abs(negative_signed) / pos_weight_sum
    negative_penalty = raw_negative_penalty
    dims = evaluation.get("dimension_scores", {}) or {}
    dimension_overall = sum(weight * as_float(dims.get(dim)) for dim, weight in DIMENSION_WEIGHTS.items())
    final_score = max(0.0, min(1.0, (positive_earned + negative_signed) / pos_weight_sum))
    return {
        "positive_criteria_score": positive_score,
        "positive_earned": positive_earned,
        "negative_signed": negative_signed,
        "raw_negative_penalty": raw_negative_penalty,
        "negative_penalty": negative_penalty,
        "dimension_overall_score": dimension_overall,
        "final_mdt_rubric_score": final_score,
        "criteria_only_score": final_score,
        "positive_criteria_n": len(positives),
        "negative_criteria_n": len(negatives),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate_results(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    input_rows = read_jsonl(dirs["tables"] / "r3_evaluator_inputs.jsonl")
    rubric_rows_raw = read_jsonl(dirs["rubrics"] / "case_rubrics.jsonl")
    valid_rubrics_by_case = {
        row.get("case_id"): row
        for row in rubric_rows_raw
        if row.get("case_id") and rubric_cache_valid(row)
    }
    eval_rows_raw = read_jsonl(dirs["evaluations"] / "r3_rubric_evaluations.jsonl")
    if not eval_rows_raw:
        raise FileNotFoundError("No evaluation rows found; run --phase evaluate first.")

    deprecated_evaluation_rows_dropped = 0
    incomplete_evaluation_rows_dropped = 0
    eval_rows_by_key: dict[tuple[Any, Any], dict[str, Any]] = {}
    for row in eval_rows_raw:
        if json_contains_deprecated_r3_fields(row):
            deprecated_evaluation_rows_dropped += 1
            continue
        if not evaluation_complete(row):
            incomplete_evaluation_rows_dropped += 1
            continue
        eval_rows_by_key[(row.get("case_id"), row.get("model_name"))] = row
    eval_rows = list(eval_rows_by_key.values())
    if not eval_rows:
        raise RuntimeError("No valid evaluation rows remain after dropping incomplete/deprecated cached rows.")

    per_case = []
    dimension_rows = []
    error_rows = []
    criterion_rows = []
    category_rows_raw = []
    dominant_failure_modes = Counter()

    for row in eval_rows:
        rubric = row.get("rubric", {}) or {}
        model_name = row.get("model_name", "")
        case_id = row.get("case_id", "")
        field_map = {
            "decisions_and_plan": sanitize_evaluation(row.get("evaluation_decisions_and_plan", {}) or {}, rubric, "decisions_and_plan"),
            "final_conclusion": sanitize_evaluation(row.get("evaluation_final_conclusion", {}) or {}, rubric, "final_conclusion"),
        }
        scores_by_field = {}
        dims_by_field = {}
        errors_by_field = {}
        for field, evaluation in field_map.items():
            scores = score_evaluation(rubric, evaluation, field)
            scores_by_field[field] = scores
            dims = evaluation.get("dimension_scores", {}) or {}
            errors = evaluation.get("error_counts", {}) or {}
            dims_by_field[field] = dims
            errors_by_field[field] = errors
            qualitative = evaluation.get("qualitative_summary", {}) or {}
            if isinstance(qualitative, dict):
                mode = normalize_text(qualitative.get("dominant_failure_mode") or "none")
                if mode not in VALID_DOMINANT_FAILURE_MODES:
                    mode = "none"
                dominant_failure_modes[mode] += 1

            for dim in DIMENSION_WEIGHTS:
                dimension_rows.append({
                    "model_name": model_name,
                    "case_id": case_id,
                    "field": field,
                    "dimension": dim,
                    "score": as_float(dims.get(dim)),
                })
            for err in ERROR_COUNT_KEYS:
                error_rows.append({
                    "model_name": model_name,
                    "case_id": case_id,
                    "field": field,
                    "error_type": err,
                    "count": int(errors.get(err, 0) or 0),
                })

            positives, negatives = criterion_maps(rubric)
            positives = {cid: crit for cid, crit in positives.items() if criterion_applies_to_field(crit, field)}
            negatives = {cid: crit for cid, crit in negatives.items() if criterion_applies_to_field(crit, field)}
            pos_results = {
                str(item.get("criterion_id")): item
                for item in evaluation.get("criterion_evaluation", {}).get("positive_results", []) or []
                if isinstance(item, dict)
            }
            neg_results = {
                str(item.get("criterion_id")): item
                for item in evaluation.get("criterion_evaluation", {}).get("negative_results", []) or []
                if isinstance(item, dict)
            }
            for cid, crit in positives.items():
                result = pos_results.get(cid, {})
                satisfied = bool(result.get("satisfied", False))
                criterion_rows.append({
                    "model_name": model_name,
                    "case_id": case_id,
                    "field": field,
                    "criterion_id": cid,
                    "target_section": crit.get("target_section", ""),
                    "polarity": "positive",
                    "category": crit.get("category", ""),
                    "importance": crit.get("importance", ""),
                    "weight": crit.get("weight", ""),
                    "satisfied": satisfied,
                    "violated": "",
                    "confidence": result.get("confidence", ""),
                })
                category_rows_raw.append({
                    "model_name": model_name,
                    "field": field,
                    "polarity": "positive",
                    "category": crit.get("category", ""),
                    "value": float(satisfied),
                })
            for cid, crit in negatives.items():
                result = neg_results.get(cid, {})
                violated = bool(result.get("violated", False))
                criterion_rows.append({
                    "model_name": model_name,
                    "case_id": case_id,
                    "field": field,
                    "criterion_id": cid,
                    "target_section": crit.get("target_section", ""),
                    "polarity": "negative",
                    "category": crit.get("category", ""),
                    "importance": crit.get("importance", ""),
                    "weight": crit.get("weight", ""),
                    "satisfied": "",
                    "violated": violated,
                    "confidence": result.get("confidence", ""),
                })
                category_rows_raw.append({
                    "model_name": model_name,
                    "field": field,
                    "polarity": "negative",
                    "category": crit.get("category", ""),
                    "value": float(violated),
                })

        final_mdt_rubric_score = mean([
            scores_by_field["decisions_and_plan"]["final_mdt_rubric_score"],
            scores_by_field["final_conclusion"]["final_mdt_rubric_score"],
        ])
        per_case_row = {
            "case_id": case_id,
            "model_name": model_name,
            "decisions_and_plan_score": scores_by_field["decisions_and_plan"]["final_mdt_rubric_score"],
            "final_conclusion_score": scores_by_field["final_conclusion"]["final_mdt_rubric_score"],
            "final_mdt_rubric_score": final_mdt_rubric_score,
            "combined_score": final_mdt_rubric_score,
            "decisions_positive_criteria_score": scores_by_field["decisions_and_plan"]["positive_criteria_score"],
            "final_positive_criteria_score": scores_by_field["final_conclusion"]["positive_criteria_score"],
            "decisions_negative_penalty": scores_by_field["decisions_and_plan"]["negative_penalty"],
            "final_negative_penalty": scores_by_field["final_conclusion"]["negative_penalty"],
            "decisions_dimension_overall_score": scores_by_field["decisions_and_plan"]["dimension_overall_score"],
            "final_dimension_overall_score": scores_by_field["final_conclusion"]["dimension_overall_score"],
            "decisions_positive_criteria_n": scores_by_field["decisions_and_plan"]["positive_criteria_n"],
            "final_positive_criteria_n": scores_by_field["final_conclusion"]["positive_criteria_n"],
            "decisions_negative_criteria_n": scores_by_field["decisions_and_plan"]["negative_criteria_n"],
            "final_negative_criteria_n": scores_by_field["final_conclusion"]["negative_criteria_n"],
        }
        for field_prefix, field in [("decisions", "decisions_and_plan"), ("final", "final_conclusion")]:
            for dim in DIMENSION_WEIGHTS:
                per_case_row[f"{field_prefix}_{dim}"] = as_float(dims_by_field[field].get(dim))
            for err in ERROR_COUNT_KEYS:
                per_case_row[f"{field_prefix}_{err}"] = int(errors_by_field[field].get(err, 0) or 0)
        per_case.append(per_case_row)

    model_groups = defaultdict(list)
    for row in per_case:
        model_groups[row["model_name"]].append(row)
    model_metrics = []
    for model_name, rows in sorted(model_groups.items()):
        for metric in ["decisions_and_plan_score", "final_conclusion_score", "final_mdt_rubric_score"]:
            values = [float(row[metric]) for row in rows]
            model_metrics.append({
                "model_name": model_name,
                "metric": metric,
                "mean": mean(values),
                "sd": stdev(values),
                "n": len(values),
            })

    dim_groups = defaultdict(list)
    dim_model_groups = defaultdict(list)
    for row in dimension_rows:
        dim_groups[(row["model_name"], row["field"], row["dimension"])].append(float(row["score"]))
        dim_model_groups[(row["model_name"], row["dimension"])].append(float(row["score"]))
    dimension_metrics = [
        {"model_name": k[0], "field": k[1], "dimension": k[2], "mean": mean(v), "sd": stdev(v), "n": len(v)}
        for k, v in sorted(dim_groups.items())
    ]

    err_groups = defaultdict(list)
    err_model_sums = Counter()
    for row in error_rows:
        err_groups[(row["model_name"], row["field"], row["error_type"])].append(int(row["count"]))
        err_model_sums[(row["model_name"], row["error_type"])] += int(row["count"])
    error_metrics = [
        {"model_name": k[0], "field": k[1], "error_type": k[2], "sum": sum(v), "mean": mean(v), "n": len(v)}
        for k, v in sorted(err_groups.items())
    ]

    cat_groups = defaultdict(list)
    for row in category_rows_raw:
        cat_groups[(row["model_name"], row["field"], row["polarity"], row["category"])].append(float(row["value"]))
    category_metrics = [
        {"model_name": k[0], "field": k[1], "polarity": k[2], "category": k[3], "rate": mean(v), "n": len(v)}
        for k, v in sorted(cat_groups.items())
    ]

    write_csv(dirs["tables"] / "r3_llm_evaluator_per_case.csv", per_case)
    write_csv(dirs["tables"] / "r3_llm_evaluator_model_metrics.csv", model_metrics)
    write_csv(dirs["tables"] / "r3_llm_evaluator_dimension_metrics.csv", dimension_metrics)
    write_csv(dirs["tables"] / "r3_llm_evaluator_error_counts.csv", error_metrics)
    write_csv(dirs["tables"] / "r3_llm_evaluator_criterion_level.csv", criterion_rows)
    write_csv(dirs["tables"] / "r3_llm_evaluator_category_metrics.csv", category_metrics)

    def best_model_for_metric(metric_name: str) -> dict[str, Any]:
        candidates = [row for row in model_metrics if row["metric"] == metric_name]
        if not candidates:
            return {}
        return max(candidates, key=lambda row: float(row["mean"]))

    def best_model_for_dimension(dimension: str) -> dict[str, Any]:
        rows = [
            {"model_name": k[0], "dimension": k[1], "mean": mean(v), "n": len(v)}
            for k, v in dim_model_groups.items()
            if k[1] == dimension
        ]
        if not rows:
            return {}
        return max(rows, key=lambda row: float(row["mean"]))

    def highest_error_model(error_type: str) -> dict[str, Any]:
        rows = [
            {"model_name": model_name, "error_type": err, "sum": count}
            for (model_name, err), count in err_model_sums.items()
            if err == error_type
        ]
        if not rows:
            return {}
        return max(rows, key=lambda row: int(row["sum"]))

    prepared_model_case_rows = len(input_rows)
    prepared_unique_cases = len({row.get("case_id") for row in input_rows}) if input_rows else 0
    prepared_models = len({row.get("model_name") for row in input_rows}) if input_rows else 0
    valid_rubric_cases = len(valid_rubrics_by_case)
    parse_success_rate = len(eval_rows) / len(eval_rows_raw) if eval_rows_raw else 0.0
    rubric_generation_success_rate = valid_rubric_cases / prepared_unique_cases if prepared_unique_cases else 0.0
    evaluation_success_rate = len(per_case) / prepared_model_case_rows if prepared_model_case_rows else 0.0
    most_common_failure = dominant_failure_modes.most_common(1)[0] if dominant_failure_modes else ("none", 0)

    qc = {
        "timestamp": timestamp_utc(),
        "number_of_cases": len({row["case_id"] for row in per_case}),
        "number_of_models": len(model_groups),
        "prepared_model_case_rows": prepared_model_case_rows,
        "prepared_unique_cases": prepared_unique_cases,
        "prepared_models": prepared_models,
        "raw_evaluation_rows": len(eval_rows_raw),
        "valid_evaluation_rows": len(eval_rows),
        "incomplete_evaluation_rows_dropped": incomplete_evaluation_rows_dropped,
        "deprecated_cached_evaluation_rows_dropped": deprecated_evaluation_rows_dropped,
        "parse_success_rate": parse_success_rate,
        "rubric_generation_success_rate": rubric_generation_success_rate,
        "evaluation_success_rate": evaluation_success_rate,
        "best_model_by_final_mdt_rubric_score": best_model_for_metric("final_mdt_rubric_score"),
        "best_model_by_decision_completeness": best_model_for_dimension("decision_completeness"),
        "best_model_by_source_fidelity": best_model_for_dimension("source_fidelity"),
        "model_with_highest_unsupported_criterion_violation_count": highest_error_model("unsupported_criterion_violation_count"),
        "model_with_highest_critical_omission_count": highest_error_model("critical_omission_count"),
        "most_common_dominant_failure_mode": {"mode": most_common_failure[0], "count": most_common_failure[1]},
    }
    write_jsonl(dirs["logs"] / "r3_llm_evaluator_qc_report.jsonl", [qc])

    report = [
        "# R3 MDT Documentation Rubric Evaluator QC Report",
        "",
        f"Generated: {timestamp_utc()}",
        f"Number of cases: {qc['number_of_cases']}",
        f"Number of models: {qc['number_of_models']}",
        f"Parse success rate: {parse_success_rate:.4f}",
        f"Rubric generation success rate: {rubric_generation_success_rate:.4f}",
        f"Evaluation success rate: {evaluation_success_rate:.4f}",
        f"Deprecated cached evaluation rows dropped: {deprecated_evaluation_rows_dropped}",
        f"Incomplete evaluation rows dropped: {incomplete_evaluation_rows_dropped}",
        "",
        "## Best Models",
        f"Best by final MDT rubric score: {qc['best_model_by_final_mdt_rubric_score']}",
        f"Best by decision completeness: {qc['best_model_by_decision_completeness']}",
        f"Best by source fidelity: {qc['best_model_by_source_fidelity']}",
        "",
        "## Error Concentration",
        f"Highest unsupported criterion violation count: {qc['model_with_highest_unsupported_criterion_violation_count']}",
        f"Highest critical-omission count: {qc['model_with_highest_critical_omission_count']}",
        f"Most common dominant failure mode: {qc['most_common_dominant_failure_mode']}",
        "",
        "## Outputs",
        "- tables/r3_llm_evaluator_per_case.csv",
        "- tables/r3_llm_evaluator_model_metrics.csv",
        "- tables/r3_llm_evaluator_dimension_metrics.csv",
        "- tables/r3_llm_evaluator_error_counts.csv",
        "- tables/r3_llm_evaluator_criterion_level.csv",
        "- tables/r3_llm_evaluator_category_metrics.csv",
    ]
    (dirs["logs"] / "r3_llm_evaluator_qc_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    logging.info("Wrote aggregate tables to %s", dirs["tables"])

def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    dirs = ensure_dirs(args.result_root)
    phases = ["prepare", "generate_case_rubrics", "evaluate", "aggregate"] if args.phase == "all" else [args.phase]
    for phase in phases:
        logging.info("Starting phase: %s", phase)
        if phase == "prepare":
            prepare_inputs(args, dirs)
        elif phase == "generate_case_rubrics":
            generate_case_rubrics(args, dirs)
        elif phase == "evaluate":
            evaluate_candidates(args, dirs)
        elif phase == "aggregate":
            aggregate_results(args, dirs)
        logging.info("Finished phase: %s", phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
