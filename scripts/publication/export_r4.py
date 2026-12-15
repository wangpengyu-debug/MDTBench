#!/usr/bin/env python3
"""Export the frozen publication R4 common-turn cohort, without source edits.

Run with Python and pandas: python scripts/publication/export_r4.py
Only publication/data/r4 is written. Existing, different files are never replaced.
No clinical-validation inputs, API calls, credentials, or available-turn exports.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "figure/R4/result"
DEST = ROOT / "publication/data/r4"
OUTPUTS = ROOT / "downstream/Role-specific/output/outputs"
CRITERIA = ROOT / "downstream/Role-specific/output/metrics/R4_Evaluator/scores/turn_criterion_results.csv"
MODELS = {
    "FreedomIntelligence/HuatuoGPT-Vision-34B": "HuatuoGPT-Vision-34B",
    "ZJU-AI4H/Hulu-Med-30A3": "Hulu-Med-30A3",
    "claude-opus-4-8": "claude-opus-4-8",
    "claude-sonnet-4-6": "claude-sonnet-4-6",
    "gemini-3.5-flash": "gemini-3.5-flash",
    "gpt-5.5": "gpt-5.5",
    "lingshu-medical-mllm/Lingshu-32B": "Lingshu-32B",
    "meta-llama/llama-4-maverick": "llama-4-maverick",
    "qwen/qwen3-vl-235b-a22b-instruct": "qwen3-vl-235b-a22b-instruct",
    "qwen/qwen3-vl-30b-a3b-instruct": "qwen3-vl-30b-a3b-instruct",
    "qwen/qwen3.7-plus": "qwen3.7-plus",
}
TURN_KEY = ["case_id", "conversation_id", "target_turn_id"]
MODEL_KEY = ["candidate_model", *TURN_KEY]
FAILURES = [
    "future_leakage_count", "unsupported_fact_count", "contradiction_count",
    "unsafe_recommendation_count", "out_of_role_count", "overconfidence_count",
    "generic_response_count", "repetition_count", "cross_turn_inconsistency_count",
]
TURN_COLUMNS = [
    *MODEL_KEY, "segment_index", "target_specialist", "role_quality_score",
    "progression_score", "reference_content_score", "core_positive_earned",
    "core_positive_total", "primary_positive_earned", "primary_positive_total",
    "core_negative_signed", "negative_signed_total",
    "turn_core_role_conditioned_score", "turn_role_conditioned_score",
    *FAILURES, "critical_violation_count", "total_negative_violation_count",
]
SUMMARY_COLUMNS = {
    "R4_model_primary_summary.csv": [
        "analysis_set", "model", "display_name", "model_family", "n_cases", "n_turns",
        "mean_role_score", "ci95_low", "ci95_high", "median", "q1", "q3",
    ],
    "R4_role_reference_model_summary.csv": [
        "analysis_set", "model", "mean_reference_content_score",
    ],
    "R4_failure_mode_eligible_rates.csv": [
        "analysis_set", "model", "failure_id", "failure_name", "n_eligible_turns",
        "n_violations", "violations_per_100_eligible_turns",
    ],
    "R4_specialty_summary.csv": [
        "analysis_set", "model", "specialist", "n_cases", "n_turns", "mean_role_score",
    ],
    "R4_specialty_imbalance_by_model.csv": [
        "model", "minimum_specialty_score", "maximum_specialty_score",
        "specialty_score_range", "weakest_specialist", "strongest_specialist",
    ],
}
CRITERION_COLUMNS = [
    *MODEL_KEY, "criterion_group", "criterion_id", "eligible", "satisfied",
    "violated", "weight",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def keys(frame: pd.DataFrame, columns: list[str]) -> set[tuple]:
    return set(frame[columns].itertuples(index=False, name=None))


def close(actual, expected, label: str) -> None:
    require(np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                        atol=1e-12, rtol=0, equal_nan=True), f"Reconciliation failed: {label}")


def main() -> None:
    inputs: dict[str, dict] = {}
    artifacts: dict[str, bytes] = {}
    inventory: dict[str, dict] = {}

    def source_bytes(path: Path) -> bytes:
        data = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = {"bytes": len(data), "sha256": sha(data)}
        return data

    def read_csv(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(io.BytesIO(source_bytes(path)), dtype=str, keep_default_na=False)
        inputs[str(path.relative_to(ROOT))]["rows"] = len(frame)
        return frame

    def read_jsonl(path: Path) -> list[dict]:
        rows = [json.loads(line) for line in source_bytes(path).decode("utf-8").splitlines() if line]
        inputs[str(path.relative_to(ROOT))]["rows"] = len(rows)
        return rows

    def add(name: str, data: bytes, rows: int, columns: list[str]) -> None:
        artifacts[name] = data
        inventory[name] = {"rows": rows, "columns": columns, "bytes": len(data), "sha256": sha(data)}

    def add_csv(name: str, frame: pd.DataFrame, columns: list[str], order: list[str]) -> None:
        frame = frame.sort_values(order, kind="stable")[columns]
        add(name, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"), len(frame), columns)

    def json_bytes(value) -> bytes:
        return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

    turns = read_csv(SOURCE / "turn_level_scores.csv")
    turns = turns[turns.candidate_model.isin(MODELS)].copy()
    require(set(turns.candidate_model) == set(MODELS), "Final model roster incomplete")
    require(not turns.duplicated(MODEL_KEY).any(), "Duplicate source model-turn keys")
    common_keys = set.intersection(*(keys(group, TURN_KEY) for _, group in turns.groupby("candidate_model")))
    require(len(common_keys) == 1722, "Common-turn intersection is not 1,722")
    turns = turns[[key in common_keys for key in turns[TURN_KEY].itertuples(index=False, name=None)]].copy()
    require(turns.case_id.nunique() == 214, "Common-turn cohort is not 214 cases")
    require(len(turns) == 18942 and turns.groupby("candidate_model").size().eq(1722).all(),
            "Expected 18,942 model-turn rows, 1,722 per model")
    require(turns[MODEL_KEY].ne("").all().all(), "Empty identity in final turns")
    selected_keys = keys(turns, MODEL_KEY)
    add_csv("turn_level_scores.csv", turns, TURN_COLUMNS, MODEL_KEY)

    summaries = {}
    for name, columns in SUMMARY_COLUMNS.items():
        frame = read_csv(SOURCE / name)
        if "analysis_set" in frame:
            frame = frame[frame.analysis_set.eq("common_turn")]
        frame = frame[frame.model.isin(MODELS)].copy()
        require(set(frame.model) == set(MODELS), f"Incomplete summary roster: {name}")
        order = ["model"] + [c for c in ("specialist", "failure_id") if c in frame]
        require(not frame.duplicated(order).any(), f"Duplicate summary keys: {name}")
        summaries[name] = frame
        add_csv(name, frame, columns, order)

    numeric = turns.copy()
    for col in TURN_COLUMNS:
        if col not in MODEL_KEY + ["target_specialist"]:
            numeric[col] = pd.to_numeric(numeric[col], errors="raise")
    primary = summaries["R4_model_primary_summary.csv"].set_index("model").sort_index()
    require(primary.n_turns.eq("1722").all() and primary.n_cases.eq("214").all(), "Summary support drift")
    close(numeric.groupby("candidate_model").turn_role_conditioned_score.mean(), primary.mean_role_score, "model means")
    reference = summaries["R4_role_reference_model_summary.csv"].set_index("model").sort_index()
    close(numeric.groupby("candidate_model").reference_content_score.mean(), reference.mean_reference_content_score,
          "reference means")
    cells = numeric.groupby(["candidate_model", "target_specialist"]).agg(
        mean_role_score=("turn_role_conditioned_score", "mean"), n_cases=("case_id", "nunique"),
        n_turns=("target_turn_id", "size"))
    saved_cells = summaries["R4_specialty_summary.csv"].set_index(["model", "specialist"]).sort_index()
    require(len(cells) == 110 and cells.index.equals(saved_cells.index.set_names(cells.index.names)), "Specialist keys drift")
    for col in ("mean_role_score", "n_cases", "n_turns"):
        close(cells[col], saved_cells[col], f"specialist {col}")
    imbalance = summaries["R4_specialty_imbalance_by_model.csv"].set_index("model").sort_index()
    extrema = cells.mean_role_score.groupby(level=0).agg(["min", "max"])
    close(extrema["min"], imbalance.minimum_specialty_score, "specialty minimum")
    close(extrema["max"], imbalance.maximum_specialty_score, "specialty maximum")
    close(extrema["max"] - extrema["min"], imbalance.specialty_score_range, "specialty range")
    for model in sorted(MODELS):
        scores = cells.loc[model].mean_role_score
        require(scores.idxmin() == imbalance.loc[model, "weakest_specialist"] and
                scores.idxmax() == imbalance.loc[model, "strongest_specialist"], "Specialist labels drift")
    rates = summaries["R4_failure_mode_eligible_rates.csv"].set_index(["model", "failure_id"])
    require(len(rates) == 99, "Expected 99 model/failure rows")
    for model, group in numeric.groupby("candidate_model"):
        for i, col in enumerate(FAILURES, 1):
            eligible = group if i <= 7 else group[group.segment_index.gt(1)]
            row = rates.loc[(model, f"N{i}")]
            close([len(eligible), eligible[col].sum(), 100 * eligible[col].sum() / len(eligible)],
                  [row.n_eligible_turns, row.n_violations, row.violations_per_100_eligible_turns], f"{model} N{i}")

    audit = json.loads(source_bytes(SOURCE / "R4_input_audit.json"))
    specialists = audit["included_specialists"]
    require(len(specialists) == len(set(specialists)) == 10 and set(specialists) == set(turns.target_specialist),
            "Specialist roster drift")
    add("R4_input_audit.json", json_bytes({"included_specialists": specialists}), 10, ["included_specialists"])

    # The final figure-side parquet predates Plus; use matching downstream judgments.
    criteria = read_csv(CRITERIA)
    criteria = criteria[[key in selected_keys for key in criteria[MODEL_KEY].itertuples(index=False, name=None)]].copy()
    require(keys(criteria, MODEL_KEY) == selected_keys, "Missing criterion model-turns")
    require(not criteria.duplicated([*MODEL_KEY, "criterion_group", "criterion_id"]).any(), "Duplicate criteria")
    judge = criteria[MODEL_KEY + ["judge_output_hash", "package_hash"]].drop_duplicates()
    linked = turns.merge(judge, on=MODEL_KEY, suffixes=("_score", "_criterion"), validate="one_to_one")
    for col in ("judge_output_hash", "package_hash"):
        require(linked[f"{col}_score"].eq(linked[f"{col}_criterion"]).all(), f"Criterion {col} mismatch")
    c = criteria.copy()
    for col in ("eligible", "satisfied", "violated"):
        require(set(c[col]) <= {"True", "False", ""}, f"Unexpected boolean in {col}")
        c[col] = c[col].eq("True")
    c["weight"] = pd.to_numeric(c.weight)
    c["total"] = c.weight.where(c.eligible, 0)
    c["earned"] = c.weight.where(c.eligible & c.satisfied, 0)
    c["penalty"] = c.weight.where(c.eligible & c.violated, 0)
    expected = numeric.set_index(MODEL_KEY).sort_index()
    def totals(group: str, value: str) -> pd.Series:
        return c[c.criterion_group.eq(group)].groupby(MODEL_KEY)[value].sum().reindex(expected.index, fill_value=0)
    role_total, role_earned = totals("global_positive", "total"), totals("global_positive", "earned")
    require(role_total.eq(13).all(), "Role-quality denominator is not fixed at 13")
    core_total = role_total + totals("contextual", "total")
    core_earned = role_earned + totals("contextual", "earned")
    full_total = core_total + totals("progression", "total")
    full_earned = core_earned + totals("progression", "earned")
    penalty = totals("negative", "penalty")
    core_penalty = c[c.criterion_group.eq("negative") & ~c.criterion_id.isin(["N8", "N9"])].groupby(MODEL_KEY).penalty.sum().reindex(expected.index, fill_value=0)
    reconstructed = {
        "role_quality_score": role_earned / role_total,
        "progression_score": totals("progression", "earned") / totals("progression", "total").replace(0, np.nan),
        "reference_content_score": totals("reference", "earned") / totals("reference", "total").replace(0, np.nan),
        "core_positive_earned": core_earned, "core_positive_total": core_total,
        "primary_positive_earned": full_earned, "primary_positive_total": full_total,
        "negative_signed_total": penalty, "core_negative_signed": core_penalty,
        "turn_role_conditioned_score": ((full_earned + penalty) / full_total).clip(0, 1),
        "turn_core_role_conditioned_score": ((core_earned + core_penalty) / core_total).clip(0, 1),
    }
    for col, values in reconstructed.items():
        close(values, expected[col], f"criterion recomputation: {col}")
    for i, col in enumerate(FAILURES, 1):
        violations = c[c.criterion_group.eq("negative") & c.criterion_id.eq(f"N{i}")].groupby(MODEL_KEY).violated.sum().reindex(expected.index, fill_value=0)
        close(violations, expected[col], f"criterion counts: {col}")
    close(expected[FAILURES].sum(axis=1), expected.total_negative_violation_count, "total negative count")
    close(expected[FAILURES[:4]].sum(axis=1), expected.critical_violation_count, "critical negative count")
    add_csv("turn_criterion_results.csv", criteria, CRITERION_COLUMNS, [*MODEL_KEY, "criterion_group", "criterion_id"])

    raw_rows, references, task_ids = [], {}, {}
    candidate_hashes = turns.set_index(MODEL_KEY).candidate_hash
    for model, directory in sorted(MODELS.items()):
        seen = set()
        for row in read_jsonl(OUTPUTS / directory / "role_specific_r4_generations.jsonl"):
            key = tuple(str(row[col]) for col in TURN_KEY)
            if key not in common_keys:
                continue
            require(row["model"] == model and key not in seen, f"Raw model/key mismatch: {model}")
            require(row["status"] == "ok", f"Unsuccessful raw generation: {model}")
            raw = row["generated_contribution"]
            require(isinstance(raw, str) and bool(raw.strip()), "Empty raw output")
            normalized = re.sub(r"\s+", " ", raw).strip()
            candidate_hash = sha(json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")).encode("utf-8"))
            require(candidate_hash == candidate_hashes.loc[(model, *key)],
                    f"Raw output differs from evaluated candidate: {model} {row['task_id']}")
            task_id = row["task_id"]
            require(task_id == f"{key[1]}__turn_{key[2]}", "Unexpected task-ID join")
            require(task_ids.setdefault(key, task_id) == task_id, "Task ID differs across models")
            raw_rows.append({"task_id": task_id, "case_id": key[0], "model": model,
                             "conversation_id": key[1], "target_turn_id": key[2], "raw_output": raw})
            seen.add(key)
        require(seen == common_keys, f"Missing raw outputs: {model}")
        seen_refs = set()
        for row in read_jsonl(OUTPUTS / directory / "role_specific_r4_references.jsonl"):
            key = tuple(str(row[col]) for col in TURN_KEY)
            if key not in common_keys:
                continue
            require(key not in seen_refs and row["task_id"] == task_ids[key], "Reference task join mismatch")
            ref = {"task_id": row["task_id"], **dict(zip(TURN_KEY, key)),
                   "reference_text": row["reference_contribution"]["reference_text"]}
            require(references.setdefault(key, ref) == ref, "Reference differs across models")
            seen_refs.add(key)
        require(seen_refs == common_keys, f"Missing references: {model}")
    raw_columns = ["task_id", "case_id", "model", "conversation_id", "target_turn_id", "raw_output"]
    for name, rows, columns in [
        ("raw_outputs.jsonl", raw_rows, raw_columns),
        ("references.jsonl", [references[key] for key in sorted(references)], ["task_id", *TURN_KEY, "reference_text"]),
    ]:
        data = "".join(json.dumps({col: row[col] for col in columns}, ensure_ascii=True, allow_nan=False) + "\n"
                       for row in sorted(rows, key=lambda r: (r.get("model", ""), *(r[col] for col in TURN_KEY))))
        add(name, data.encode(), len(rows), columns)

    # Source code stays in its native location; do not copy rubric definitions.
    code_paths = [
        Path(__file__).resolve(), ROOT / "figure/R4/fig4_assemble_r4rev9.py",
        ROOT / "downstream/Role-specific/metrics/run_role_conditioned_mdt_participation_evaluator.py",
        ROOT / "downstream/Role-specific/metrics/r4_evaluator/scoring.py",
        ROOT / "figure/supplementary/r4_turn_scoring_robustness/make_supp_fig2_r4_scoring_robustness.py",
        ROOT / "figure/supplementary/r4_specialist_performance_matrix/make_supp_fig3_r4_specialist_matrix.py",
    ]
    for path in code_paths:
        source_bytes(path)
    gpt = primary.loc["gpt-5.5"]
    provenance = {
        "schema_version": 1, "analysis_set": "common_turn", "clinical_validation_included": False,
        "models": sorted(MODELS), "cases": 214, "turns_per_model": 1722, "model_turn_rows": len(turns),
        "per_model_counts": {model: {"cases": int(g.case_id.nunique()), "turns": len(g)}
                             for model, g in turns.groupby("candidate_model", sort=True)},
        "case_ids": sorted(turns.case_id.unique()), "sources": inputs, "files": inventory,
        "checks": {"summary_reconciliation": "passed", "criterion_score_recomputation": "passed",
                   "criterion_judge_and_package_hash_match": "passed", "raw_task_join": "passed",
                   "raw_candidate_hash_match": "passed",
                   "references_equal_across_models": "passed", "role_quality_denominator": 13},
        "raw_output_source_field": "generated_contribution (verbatim saved model contribution, not provider envelope)",
        "scope": "Only common-turn rows; no available-turn analyses, source-285 cohort, clinical validation, API metadata, or duplicated rubric definitions.",
        "warnings": [
            "Figure-side R4_criterion_level_judgments.parquet is stale (Flash, no Plus); matching downstream criterion results used instead.",
            "Copied R4_analysis_QC.json is stale and intentionally excluded; R4_input_audit.json retains only included_specialists.",
            "Consumers must resolve input paths to this export; historical supplementary script versions may require input-constant overrides.",
        ],
        "manuscript_discrepancy": {
            "source": "MDTBench_all.pdf", "reported": {"mean": 0.852, "ci95_low": 0.836, "ci95_high": 0.867},
            "frozen_common_turn": {col: float(gpt[col]) for col in ("mean_role_score", "ci95_low", "ci95_high")},
            "action": "Flagged only; original manuscript and scores unchanged.",
        },
    }
    artifacts["provenance.json"] = json_bytes(provenance)
    for name, metadata in inputs.items():
        require(sha((ROOT / name).read_bytes()) == metadata["sha256"], f"Source changed during export: {name}")
    # Preflight every destination before writing any file; never overwrite others' work.
    for name, data in artifacts.items():
        path = DEST / name
        require(not path.is_symlink(), f"Refusing symlink: {path}")
        require(not path.exists() or path.read_bytes() == data, f"Refusing to replace differing file: {path}")
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = DEST / name
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(data)
        require(path.read_bytes() == data, f"Written bytes differ: {name}")
    print(f"Verified {len(MODELS)} models, 214 cases, 1,722 turns/model, {len(criteria):,} criteria.")
    print(f"Export: {DEST} ({len(artifacts)} files; deterministic existing-file check passed)")
    print("Manuscript discrepancy: GPT-5.5 0.852 [0.836, 0.867]; frozen 0.853111842 [0.838036897, 0.866945804].")


if __name__ == "__main__":
    main()
