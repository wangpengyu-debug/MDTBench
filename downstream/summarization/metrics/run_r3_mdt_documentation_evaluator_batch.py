#!/usr/bin/env python3
"""Batch API runner for MDTBench R3 documentation evaluator evaluation phase.

This script reuses the prompt, schema, validation, cache, and scoring helpers from
`downstream/summarization/metrics/run_r3_mdt_documentation_evaluator.py`, but only
implements the evaluation phase through OpenAI Batch API.

Workflow:
  1. prepare   Build JSONL batch request files for pending section evaluations.
  2. submit    Upload prepared request files and create Batch API jobs.
  3. status    Print current batch statuses.
  4. retrieve  Download completed batch output/error files.
  5. finalize  Validate outputs and append completed model-case rows.
  6. all       Run prepare + submit. Retrieval/finalization must be run after completion.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
from collections import defaultdict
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVALUATOR_SCRIPT = PROJECT_ROOT / "downstream/summarization/metrics/run_r3_mdt_documentation_evaluator.py"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "downstream/summarization/outputs"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "downstream/summarization/R3_mdt_documentation_evaluator_batch"
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_MAX_OUTPUT_TOKENS = 4000
BATCH_ENDPOINT = "/v1/responses"


def load_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("r3_eval", EVALUATOR_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load evaluator module from {EVALUATOR_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r3_eval"] = module
    spec.loader.exec_module(module)
    return module


E = load_eval_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run R3 MDT documentation evaluation through OpenAI Batch API.")
    parser.add_argument("--action", choices=["prepare", "submit", "status", "retrieve", "finalize", "all"], default="prepare")
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT, help="Directory where batch inputs, downloaded outputs, and finalized evaluations are written.")
    parser.add_argument("--source-result-root", type=Path, default=None, help="Optional existing evaluator result directory to read tables/ and rubrics/ from.")
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--reasoning-effort", default="medium", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--limit-evaluations", type=int, default=None, help="Limit pending model-case rows before creating section requests.")
    parser.add_argument("--max-requests-per-file", type=int, default=45000)
    parser.add_argument("--max-file-mb", type=float, default=180.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(result_root: Path, source_result_root: Path | None = None) -> dict[str, Path]:
    source_root = source_result_root or result_root
    dirs = {
        "root": result_root,
        "tables": source_root / "tables",
        "rubrics": source_root / "rubrics",
        "evaluations": result_root / "evaluations",
        "logs": result_root / "logs",
        "batch_inputs": result_root / "batch_inputs",
        "batch_outputs": result_root / "batch_outputs",
    }
    for key in ["root", "evaluations", "logs", "batch_inputs", "batch_outputs"]:
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


def get_openai_client() -> Any:
    if openai is None:
        raise RuntimeError(f"openai package is not importable: {OPENAI_IMPORT_ERROR}")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    if not hasattr(openai, "OpenAI"):
        raise RuntimeError("OpenAI Python SDK >= 1.x is required for Batch API.")
    return openai.OpenAI(api_key=api_key)


def safe_custom_part(value: Any) -> str:
    text = E.normalize_text(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return text[:120] or "unknown"


def custom_id_for(row: dict[str, Any], field: str, meta: dict[str, str]) -> str:
    case_part = safe_custom_part(row.get("case_id"))
    model_part = safe_custom_part(row.get("model_name"))
    hash_part = meta["input_hash"][:16]
    return f"r3eval__{case_part}__{model_part}__{field}__{hash_part}"


def response_body(prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "input": [
            {"role": "system", "content": E.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "reasoning": {"effort": args.reasoning_effort},
        "text": {
            "format": {
                "type": "json_schema",
                "name": "r3_section_evaluation",
                "strict": True,
                "schema": E.EVALUATION_SCHEMA,
            }
        },
        "max_output_tokens": args.max_output_tokens,
    }


def make_request(row: dict[str, Any], rubric: dict[str, Any], field: str, args: argparse.Namespace) -> tuple[str, dict[str, Any], dict[str, Any]]:
    candidate_key = "candidate_decisions_and_plan" if field == "decisions_and_plan" else "candidate_final_conclusion"
    prompt = E.build_evaluation_prompt(row, rubric, field, row.get(candidate_key, ""))
    meta = E.evaluation_metadata(row, rubric, args)
    custom_id = custom_id_for(row, field, meta)
    request = {
        "custom_id": custom_id,
        "method": "POST",
        "url": BATCH_ENDPOINT,
        "body": response_body(prompt, args),
    }
    map_row = {
        "custom_id": custom_id,
        "case_id": row["case_id"],
        "model_name": row["model_name"],
        "field": field,
        "prompt_version": E.PROMPT_VERSION,
        "schema_version": E.SCHEMA_VERSION,
        "scoring_version": E.SCORING_VERSION,
        **meta,
    }
    return custom_id, request, map_row


def load_inputs_and_rubrics(dirs: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    input_rows = E.read_jsonl(dirs["tables"] / "r3_evaluator_inputs.jsonl")
    rubric_rows = E.read_jsonl(dirs["rubrics"] / "case_rubrics.jsonl")
    rubrics = {
        row.get("case_id"): row.get("rubric", {})
        for row in rubric_rows
        if row.get("case_id") and E.rubric_cache_valid(row)
    }
    if not input_rows:
        raise FileNotFoundError(f"No evaluator inputs found at {dirs['tables'] / 'r3_evaluator_inputs.jsonl'}")
    if not rubrics:
        raise FileNotFoundError(f"No rubrics found at {dirs['rubrics'] / 'case_rubrics.jsonl'}")
    return input_rows, rubrics


def pending_rows(args: argparse.Namespace, dirs: dict[str, Path]) -> list[dict[str, Any]]:
    input_rows, rubrics = load_inputs_and_rubrics(dirs)
    eval_path = dirs["evaluations"] / "r3_rubric_evaluations.jsonl"
    existing_rows = defaultdict(list)
    for cached in E.read_jsonl(eval_path):
        existing_rows[(cached.get("case_id"), cached.get("model_name"))].append(cached)

    pending = []
    missing_rubric = 0
    for row in input_rows:
        rubric = rubrics.get(row["case_id"])
        if rubric is None:
            missing_rubric += 1
            continue
        expected_meta = E.evaluation_metadata(row, rubric, args)
        key = (row["case_id"], row["model_name"])
        already_done = any(E.evaluation_cache_valid(cached, expected_meta) for cached in existing_rows.get(key, []))
        if args.overwrite or not already_done:
            pending.append(row)
    if args.limit_evaluations is not None:
        pending = pending[: args.limit_evaluations]
    logging.info("Prepared pending model-case rows=%d missing_rubric=%d", len(pending), missing_rubric)
    return pending


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_batches(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    rows = pending_rows(args, dirs)
    _, rubrics = load_inputs_and_rubrics(dirs)
    map_path = dirs["batch_inputs"] / "batch_request_map.jsonl"
    manifest_path = dirs["batch_inputs"] / "batch_manifest.jsonl"
    max_bytes = int(args.max_file_mb * 1024 * 1024)

    request_files: list[dict[str, Any]] = []
    request_map_rows: list[dict[str, Any]] = []
    file_index = 0
    current_path = dirs["batch_inputs"] / f"r3_eval_batch_input_{file_index:04d}.jsonl"
    current_handle = None
    current_bytes = 0
    current_requests = 0

    def open_new_file() -> None:
        nonlocal file_index, current_path, current_handle, current_bytes, current_requests
        if current_handle is not None:
            current_handle.close()
            request_files[-1]["size_bytes"] = current_path.stat().st_size
        current_path = dirs["batch_inputs"] / f"r3_eval_batch_input_{file_index:04d}.jsonl"
        current_handle = current_path.open("w", encoding="utf-8")
        request_files.append({"input_path": str(current_path), "request_count": 0, "size_bytes": 0})
        current_bytes = 0
        current_requests = 0
        file_index += 1

    if args.dry_run:
        estimated_requests = len(rows) * 2
        logging.info("Dry run: would create %d section requests from %d model-case rows", estimated_requests, len(rows))
        return

    open_new_file()
    for row in rows:
        rubric = rubrics[row["case_id"]]
        for field in ["decisions_and_plan", "final_conclusion"]:
            _, request, map_row = make_request(row, rubric, field, args)
            line = json.dumps(request, ensure_ascii=False) + "\n"
            encoded_len = len(line.encode("utf-8"))
            if current_requests > 0 and (current_requests >= args.max_requests_per_file or current_bytes + encoded_len > max_bytes):
                open_new_file()
            assert current_handle is not None
            current_handle.write(line)
            current_bytes += encoded_len
            current_requests += 1
            request_files[-1]["request_count"] += 1
            request_map_rows.append(map_row)
    if current_handle is not None:
        current_handle.close()
        request_files[-1]["size_bytes"] = current_path.stat().st_size

    write_jsonl(map_path, request_map_rows)
    for item in request_files:
        item.update({
            "status": "prepared",
            "model": args.model,
            "endpoint": BATCH_ENDPOINT,
            "completion_window": args.completion_window,
            "created_at": now_iso(),
        })
    write_jsonl(manifest_path, request_files)
    total_requests = sum(item["request_count"] for item in request_files)
    logging.info("Wrote %d batch input files with %d section requests", len(request_files), total_requests)
    logging.info("Manifest: %s", manifest_path)
    logging.info("Request map: %s", map_path)


def read_manifest(dirs: dict[str, Path]) -> list[dict[str, Any]]:
    path = dirs["batch_inputs"] / "batch_manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No batch manifest found at {path}; run --action prepare first.")
    return E.read_jsonl(path)


def write_manifest(dirs: dict[str, Path], rows: list[dict[str, Any]]) -> None:
    write_jsonl(dirs["batch_inputs"] / "batch_manifest.jsonl", rows)


def obj_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return json.loads(json.dumps(value, default=lambda obj: getattr(obj, "__dict__", str(obj))))


def submit_batches(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    client = get_openai_client()
    manifest = read_manifest(dirs)
    updated = []
    for item in manifest:
        if item.get("batch_id") and not args.overwrite:
            logging.info("Already submitted: %s batch_id=%s", item["input_path"], item["batch_id"])
            updated.append(item)
            continue
        input_path = Path(item["input_path"])
        if args.dry_run:
            logging.info("Dry run: would upload and submit %s", input_path)
            updated.append(item)
            continue
        with input_path.open("rb") as handle:
            uploaded = client.files.create(file=handle, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint=BATCH_ENDPOINT,
            completion_window=args.completion_window,
            metadata={
                "task": "r3_mdt_documentation_evaluation",
                "model": args.model,
                "prompt_version": E.PROMPT_VERSION,
                "schema_version": E.SCHEMA_VERSION,
                "scoring_version": E.SCORING_VERSION,
            },
        )
        batch_dict = obj_to_dict(batch)
        item.update({
            "file_id": uploaded.id,
            "batch_id": batch.id,
            "status": batch_dict.get("status", "submitted"),
            "submitted_at": now_iso(),
            "batch_object": batch_dict,
        })
        logging.info("Submitted %s -> file_id=%s batch_id=%s", input_path, uploaded.id, batch.id)
        updated.append(item)
    write_manifest(dirs, updated)


def status_batches(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    client = get_openai_client()
    manifest = read_manifest(dirs)
    updated = []
    for item in manifest:
        batch_id = item.get("batch_id")
        if not batch_id:
            logging.info("Not submitted: %s", item.get("input_path"))
            updated.append(item)
            continue
        batch = client.batches.retrieve(batch_id)
        batch_dict = obj_to_dict(batch)
        item.update({
            "status": batch_dict.get("status"),
            "output_file_id": batch_dict.get("output_file_id"),
            "error_file_id": batch_dict.get("error_file_id"),
            "request_counts": batch_dict.get("request_counts"),
            "last_status_at": now_iso(),
            "batch_object": batch_dict,
        })
        logging.info("%s status=%s counts=%s output=%s error=%s", batch_id, item.get("status"), item.get("request_counts"), item.get("output_file_id"), item.get("error_file_id"))
        updated.append(item)
    write_manifest(dirs, updated)


def download_file_content(client: Any, file_id: str, path: Path) -> None:
    content = client.files.content(file_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(content, "write_to_file"):
        content.write_to_file(str(path))
        return
    data = None
    if hasattr(content, "read"):
        data = content.read()
    elif hasattr(content, "content"):
        data = content.content
    elif isinstance(content, (bytes, bytearray)):
        data = bytes(content)
    if data is None:
        data = str(content).encode("utf-8")
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)


def retrieve_batches(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    client = get_openai_client()
    manifest = read_manifest(dirs)
    updated = []
    for item in manifest:
        batch_id = item.get("batch_id")
        if not batch_id:
            updated.append(item)
            continue
        batch = client.batches.retrieve(batch_id)
        batch_dict = obj_to_dict(batch)
        item.update({
            "status": batch_dict.get("status"),
            "output_file_id": batch_dict.get("output_file_id"),
            "error_file_id": batch_dict.get("error_file_id"),
            "request_counts": batch_dict.get("request_counts"),
            "last_status_at": now_iso(),
            "batch_object": batch_dict,
        })
        if args.dry_run:
            logging.info("Dry run: would retrieve files for %s status=%s", batch_id, item.get("status"))
            updated.append(item)
            continue
        if item.get("output_file_id"):
            out_path = dirs["batch_outputs"] / f"{batch_id}_output.jsonl"
            if args.overwrite or not out_path.exists():
                download_file_content(client, item["output_file_id"], out_path)
            item["downloaded_output_path"] = str(out_path)
            logging.info("Downloaded output for %s -> %s", batch_id, out_path)
        if item.get("error_file_id"):
            err_path = dirs["batch_outputs"] / f"{batch_id}_errors.jsonl"
            if args.overwrite or not err_path.exists():
                download_file_content(client, item["error_file_id"], err_path)
            item["downloaded_error_path"] = str(err_path)
            logging.info("Downloaded errors for %s -> %s", batch_id, err_path)
        updated.append(item)
    write_manifest(dirs, updated)


def extract_response_text_from_body(body: dict[str, Any]) -> str:
    if body.get("output_text"):
        return body["output_text"]
    output = body.get("output") or []
    parts = []
    for item in output:
        for content in item.get("content", []) or []:
            text = content.get("text")
            if text:
                parts.append(text)
    if parts:
        return "\n".join(parts)
    return json.dumps(body, ensure_ascii=False)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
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
            yield value


def finalize_batches(args: argparse.Namespace, dirs: dict[str, Path]) -> None:
    input_rows, rubrics = load_inputs_and_rubrics(dirs)
    rows_by_key = {(row["case_id"], row["model_name"]): row for row in input_rows}
    request_map = {row["custom_id"]: row for row in E.read_jsonl(dirs["batch_inputs"] / "batch_request_map.jsonl")}
    manifest = read_manifest(dirs)
    output_paths = [Path(item["downloaded_output_path"]) for item in manifest if item.get("downloaded_output_path")]
    error_paths = [Path(item["downloaded_error_path"]) for item in manifest if item.get("downloaded_error_path")]
    if not output_paths and not error_paths:
        raise FileNotFoundError("No downloaded batch output/error files found; run --action retrieve first.")

    eval_path = dirs["evaluations"] / "r3_rubric_evaluations.jsonl"
    raw_path = dirs["evaluations"] / "r3_rubric_evaluations_raw.jsonl"
    validation_error_path = dirs["logs"] / "batch_validation_errors.jsonl"
    request_error_path = dirs["logs"] / "batch_request_errors.jsonl"

    existing_rows = defaultdict(list)
    for cached in E.read_jsonl(eval_path):
        existing_rows[(cached.get("case_id"), cached.get("model_name"))].append(cached)

    parsed_sections: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    raw_sections: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    valid_sections = 0
    invalid_sections = 0
    request_errors = 0

    for path in output_paths:
        for line in iter_jsonl(path):
            custom_id = line.get("custom_id")
            meta = request_map.get(custom_id)
            if not meta:
                E.append_jsonl(validation_error_path, {"custom_id": custom_id, "error": "custom_id not found in request map", "timestamp": now_iso()})
                invalid_sections += 1
                continue
            if line.get("error"):
                E.append_jsonl(request_error_path, {**meta, "batch_error": line.get("error"), "timestamp": now_iso()})
                request_errors += 1
                continue
            response = line.get("response") or {}
            if response.get("status_code") != 200:
                E.append_jsonl(request_error_path, {**meta, "status_code": response.get("status_code"), "response": response, "timestamp": now_iso()})
                request_errors += 1
                continue
            body = response.get("body") or {}
            raw = extract_response_text_from_body(body).strip()
            try:
                parsed = E.parse_json_text(raw)
                row_key = (meta["case_id"], meta["model_name"])
                rubric = rubrics[meta["case_id"]]
                errors = E.validate_evaluation_output(parsed, rubric, meta["field"], meta["case_id"])
                if errors:
                    raise ValueError("; ".join(errors))
                parsed = E.attach_python_error_counts(parsed, rubric, meta["field"])
            except Exception as exc:
                E.append_jsonl(validation_error_path, {**meta, "raw_output": raw, "error": str(exc), "timestamp": now_iso()})
                invalid_sections += 1
                continue
            parsed_sections[row_key][meta["field"]] = parsed
            raw_sections[row_key][meta["field"]] = raw
            valid_sections += 1

    for path in error_paths:
        for line in iter_jsonl(path):
            custom_id = line.get("custom_id")
            meta = request_map.get(custom_id, {"custom_id": custom_id})
            E.append_jsonl(request_error_path, {**meta, "batch_error": line.get("error"), "timestamp": now_iso()})
            request_errors += 1

    completed_rows = 0
    skipped_existing = 0
    incomplete_pairs = 0
    for key, sections in parsed_sections.items():
        if "decisions_and_plan" not in sections or "final_conclusion" not in sections:
            incomplete_pairs += 1
            continue
        row = rows_by_key.get(key)
        if not row:
            E.append_jsonl(validation_error_path, {"case_id": key[0], "model_name": key[1], "error": "model-case not found in evaluator inputs", "timestamp": now_iso()})
            continue
        rubric = rubrics[key[0]]
        meta = E.evaluation_metadata(row, rubric, args)
        if not args.overwrite and any(E.evaluation_cache_valid(cached, meta) for cached in existing_rows.get(key, [])):
            skipped_existing += 1
            continue
        compact_rubric = E.compact_rubric_for_evaluation(rubric)
        out = {
            "case_id": key[0],
            "model_name": key[1],
            "rubric": compact_rubric,
            "evaluation_decisions_and_plan": sections["decisions_and_plan"],
            "evaluation_final_conclusion": sections["final_conclusion"],
            "evaluator_model": args.model,
            "prompt_version": E.PROMPT_VERSION,
            "schema_version": E.SCHEMA_VERSION,
            "scoring_version": E.SCORING_VERSION,
            **meta,
            "timestamp": now_iso(),
        }
        E.append_jsonl(eval_path, out)
        E.append_jsonl(raw_path, {
            "case_id": key[0],
            "model_name": key[1],
            "raw_decisions_and_plan": raw_sections[key]["decisions_and_plan"],
            "raw_final_conclusion": raw_sections[key]["final_conclusion"],
            "evaluator_model": args.model,
            "prompt_version": E.PROMPT_VERSION,
            "schema_version": E.SCHEMA_VERSION,
            "scoring_version": E.SCORING_VERSION,
            **meta,
            "timestamp": now_iso(),
        })
        completed_rows += 1

    summary = {
        "timestamp": now_iso(),
        "valid_sections": valid_sections,
        "invalid_sections": invalid_sections,
        "request_errors": request_errors,
        "completed_model_case_rows": completed_rows,
        "incomplete_pairs": incomplete_pairs,
        "skipped_existing": skipped_existing,
        "output_jsonl": str(eval_path),
        "raw_output_jsonl": str(raw_path),
        "validation_errors_jsonl": str(validation_error_path),
        "request_errors_jsonl": str(request_error_path),
    }
    E.write_jsonl(dirs["logs"] / "batch_finalize_summary.jsonl", [summary])
    logging.info("Finalize summary: %s", summary)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    dirs = ensure_dirs(args.result_root, args.source_result_root)
    if args.action in {"prepare", "all"}:
        prepare_batches(args, dirs)
    if args.action in {"submit", "all"}:
        submit_batches(args, dirs)
    if args.action == "status":
        status_batches(args, dirs)
    if args.action == "retrieve":
        retrieve_batches(args, dirs)
    if args.action == "finalize":
        finalize_batches(args, dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
