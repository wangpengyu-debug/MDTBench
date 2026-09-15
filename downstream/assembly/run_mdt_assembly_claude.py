#!/usr/bin/env python3
"""Generate raw Claude predictions for MDT specialist assembly."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import mimetypes
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

DEFAULT_MODEL_NAME = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
TASK_NAME = "mdt_assembly"
SUPPORTED_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
MAX_ANTHROPIC_BASE64_IMAGE_BYTES = 10 * 1024 * 1024

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs/claude-sonnet-4-6/mdt_assembly_raw_outputs.jsonl"
DEFAULT_ERRORS = SCRIPT_DIR / "outputs/claude-sonnet-4-6/mdt_assembly_errors.jsonl"

SYSTEM_PROMPT = """You are a clinical multidisciplinary team triage assistant. Your task is to identify which specialist roles should attend an MDT discussion based only on the provided case summary and case-report images. Do not use unavailable information. Do not infer roles from the benchmark label. Only include clinically justified roles."""


@dataclass(frozen=True)
class ImageRecord:
    figure_id: str
    path: Path
    page: Optional[int]
    image_index_on_page: Optional[int]


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    case_summary: str
    image_modalities: list[str]
    anatomical_regions: list[str]
    images: list[ImageRecord]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Claude on MDTBench task 1: MDT assembly / specialist routing."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=(
            "Anthropic model ID "
            f"(default: {DEFAULT_MODEL_NAME}; override with ANTHROPIC_MODEL)"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"MDTBench dataset root (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Successful raw-output JSONL (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=None,
        help=f"Error JSONL (default: {DEFAULT_ERRORS})",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Maximum number of pending cases to process.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Only process transcripts from this publication year.",
    )
    parser.add_argument(
        "--max-images-per-case",
        type=int,
        default=0,
        help="Maximum images sent per case; use 0 for no limit (default: 0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate cases already present in the output JSONL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate case loading and image encoding without calling the API or writing results.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum API attempts per case, including the first attempt (default: 3).",
    )
    parser.add_argument(
        "--retry-base-seconds",
        type=float,
        default=2.0,
        help="Initial exponential-backoff delay in seconds (default: 2).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1200,
        help="Maximum response tokens (default: 1200).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args()

    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be at least 1")
    if args.year is not None and args.year < 1:
        parser.error("--year must be a positive integer")
    if args.max_images_per_case < 0:
        parser.error("--max-images-per-case cannot be negative")
    if args.max_attempts < 1 or args.max_attempts > 3:
        parser.error("--max-attempts must be between 1 and 3")
    if args.retry_base_seconds < 0:
        parser.error("--retry-base-seconds cannot be negative")
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be at least 1")
    if not args.model.strip():
        parser.error("--model cannot be empty")
    return args


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = "\n".join(str(item) for item in value if item is not None)
    elif not isinstance(value, str):
        value = str(value)
    value = value.replace("\u00ad", "")
    return re.sub(r"\s+", " ", value).strip()


def safe_case_filename(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", normalize_text(value))
    return text.strip("_") or "unknown"


def split_metadata(value: Any) -> list[str]:
    text = normalize_text(value)
    if not text or text.lower() == "nan":
        return []
    parts = re.split(r"[|;,]", text)
    return list(dict.fromkeys(part.strip() for part in parts if part.strip()))


def parse_optional_int(value: Any) -> Optional[int]:
    text = normalize_text(value)
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def resolve_project_path(
    path_value: Any,
    relative_value: Any,
    project_root: Path,
    dataset_root: Path,
) -> Optional[Path]:
    candidates: list[Path] = []
    path_text = normalize_text(path_value)
    relative_text = normalize_text(relative_value)

    if path_text and path_text.lower() != "nan":
        candidates.append(Path(path_text).expanduser())
        marker = "MDTBench_dataset/"
        if marker in path_text:
            candidates.append(dataset_root / path_text.split(marker, 1)[1])
    if relative_text and relative_text.lower() != "nan":
        relative_path = Path(relative_text)
        candidates.append(relative_path)
        candidates.append(project_root / relative_path)
        marker = "MDTBench_dataset/"
        if marker in relative_text:
            candidates.append(dataset_root / relative_text.split(marker, 1)[1])

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0] if candidates else None


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Ignoring malformed JSONL line %s:%d: %s", path, line_number, exc)
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def upsert_jsonl(path: Path, row: dict[str, Any], key: str) -> None:
    rows = [existing for existing in read_jsonl(path) if existing.get(key) != row.get(key)]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for existing in rows:
            handle.write(json.dumps(existing, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(path)


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_sort_key(image: ImageRecord) -> tuple[int, int, str]:
    return (
        image.page if image.page is not None else sys.maxsize,
        image.image_index_on_page if image.image_index_on_page is not None else sys.maxsize,
        image.figure_id,
    )


def load_images_by_case(
    dataset_root: Path,
    publication_year: Optional[int] = None,
) -> dict[str, list[ImageRecord]]:
    images_by_case: dict[str, list[ImageRecord]] = {}
    project_root = dataset_root.parent
    if publication_year is None:
        index_paths = sorted((dataset_root / "runs").glob("*/pdf_image_extraction_index.csv"))
    else:
        index_paths = [
            dataset_root / "runs" / str(publication_year) / "pdf_image_extraction_index.csv"
        ]
        index_paths = [path for path in index_paths if path.exists()]
    for index_path in index_paths:
        with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                case_id = normalize_text(row.get("doi"))
                if not case_id:
                    continue
                path = resolve_project_path(
                    row.get("image_path"),
                    row.get("image_path_relative"),
                    project_root,
                    dataset_root,
                )
                if path is None:
                    continue
                page = parse_optional_int(row.get("page"))
                image_index = parse_optional_int(row.get("image_index_on_page"))
                fallback_id = (
                    f"page{page}_image{image_index}"
                    if page is not None and image_index is not None
                    else f"image_{len(images_by_case.get(case_id, [])) + 1}"
                )
                figure_id = normalize_text(row.get("caption_label")) or fallback_id
                images_by_case.setdefault(case_id, []).append(
                    ImageRecord(
                        figure_id=figure_id,
                        path=path,
                        page=page,
                        image_index_on_page=image_index,
                    )
                )
    for images in images_by_case.values():
        images.sort(key=image_sort_key)
    return images_by_case


def resolve_transcript_path(row: dict[str, Any], dataset_root: Path) -> Path:
    project_root = dataset_root.parent
    resolved = resolve_project_path(
        row.get("transcript_path"),
        row.get("transcript_path_relative"),
        project_root,
        dataset_root,
    )
    if resolved is not None and resolved.exists():
        return resolved

    publication_year = normalize_text(row.get("publication_year"))
    journal = normalize_text(row.get("journal")).lower() or "unknown"
    case_id = normalize_text(row.get("doi"))
    return (
        dataset_root
        / "transcripts"
        / publication_year
        / journal
        / f"{safe_case_filename(case_id)}.mdt.json"
    )


def iter_cases(
    dataset_root: Path,
    publication_year: Optional[int] = None,
) -> Iterable[tuple[str, Optional[CaseRecord], Optional[Exception]]]:
    images_by_case = load_images_by_case(dataset_root, publication_year)
    seen_case_ids: set[str] = set()
    if publication_year is None:
        index_paths = sorted((dataset_root / "runs").glob("*/mdt_index.csv"))
    else:
        index_paths = [dataset_root / "runs" / str(publication_year) / "mdt_index.csv"]
        index_paths = [path for path in index_paths if path.exists()]
    if not index_paths:
        year_detail = f" for year {publication_year}" if publication_year is not None else ""
        raise FileNotFoundError(
            f"No mdt_index.csv found{year_detail} under {dataset_root / 'runs'}"
        )

    for index_path in index_paths:
        with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                status = normalize_text(row.get("status")).lower()
                if status and status != "ok":
                    continue
                case_id = normalize_text(row.get("doi"))
                if not case_id or case_id in seen_case_ids:
                    continue
                seen_case_ids.add(case_id)
                case_images = images_by_case.get(case_id, [])
                if not case_images:
                    yield case_id, CaseRecord(
                        case_id=case_id,
                        case_summary="",
                        image_modalities=split_metadata(row.get("imaging_modalities")),
                        anatomical_regions=split_metadata(row.get("domains")),
                        images=[],
                    ), None
                    continue

                try:
                    transcript_path = resolve_transcript_path(row, dataset_root)
                    if not transcript_path.exists():
                        raise FileNotFoundError(
                            f"Transcript not found for case {case_id}: {transcript_path}"
                        )
                    transcript = read_json(transcript_path)
                    case_summary = normalize_text(transcript.get("case_summary"))
                    if not case_summary:
                        raise ValueError(f"case_summary is empty for case {case_id}")

                    case = CaseRecord(
                        case_id=case_id,
                        case_summary=case_summary,
                        image_modalities=split_metadata(row.get("imaging_modalities")),
                        anatomical_regions=split_metadata(row.get("domains")),
                        images=case_images,
                    )
                except Exception as exc:
                    yield case_id, None, exc
                    continue
                yield case_id, case, None


def build_case_prompt(case: CaseRecord) -> str:
    modalities = ", ".join(case.image_modalities) if case.image_modalities else "Not provided"
    regions = ", ".join(case.anatomical_regions) if case.anatomical_regions else "Not provided"
    return f"""You are given a clinical case summary and all available case-report images.

Task:
Predict the specialist roles that should attend the MDT meeting for this case.

Input:

Case summary: {case.case_summary}

Images:
All available case-report images are attached below. Each image is preceded by its available figure ID.
Case-level image modalities: {modalities}
Case-level anatomical regions/domains: {regions}

Instructions:

Output only the predicted specialist roles.
Use concise role names, e.g. Radiology, Medical Oncology, Surgery, Pathology, Pulmonology, Neurology, Urology, Breast Surgery, Radiation Oncology.
Include a role only if it is clinically justified by the case evidence.
Do not include a specialist solely because an imaging modality is present unless that specialist is relevant for interpretation or management.
Do not include explanations unless the model naturally gives them; we will save the raw output exactly as returned.
Do not mention uncertainty policies or limitations unless needed.

Expected output format:
Return one valid JSON object only. Do not include markdown fences or text before or after the JSON.
The object must contain a predicted_specialists array, and every array item must be a specialist role string.

Required output format:
{{
  "predicted_specialists": [
    "Radiology",
    "Pulmonology",
    "Cardiology",
    "Nuclear Medicine"
  ]
}}"""


def image_to_base64_source(path: Path) -> dict[str, str]:
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
        raise ValueError(f"Unsupported image type {mime_type}")
    encoded_bytes = base64.b64encode(path.read_bytes())
    if len(encoded_bytes) > MAX_ANTHROPIC_BASE64_IMAGE_BYTES:
        raise ValueError(
            "base64-encoded image exceeds Anthropic's 10 MB limit "
            f"({len(encoded_bytes)} bytes): {path}"
        )
    encoded = encoded_bytes.decode("ascii")
    return {"type": "base64", "media_type": mime_type, "data": encoded}


def build_multimodal_content(
    case: CaseRecord,
    max_images_per_case: int,
) -> tuple[list[dict[str, Any]], int]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": build_case_prompt(case)}
    ]
    selected_images = (
        case.images
        if max_images_per_case == 0
        else case.images[:max_images_per_case]
    )
    if max_images_per_case and len(case.images) > max_images_per_case:
        logging.warning(
            "Case %s has %d images; sending the first %d",
            case.case_id,
            len(case.images),
            max_images_per_case,
        )

    sent_count = 0
    for image_number, image in enumerate(selected_images, start=1):
        if not image.path.exists() or not image.path.is_file():
            logging.warning(
                "Case %s image is missing; continuing without it: %s",
                case.case_id,
                image.path,
            )
            continue
        try:
            image_source = image_to_base64_source(image.path)
        except (OSError, ValueError) as exc:
            logging.warning(
                "Case %s image could not be read; continuing without it: %s (%s)",
                case.case_id,
                image.path,
                exc,
            )
            continue
        content.append(
            {
                "type": "text",
                "text": f"Image {image_number} metadata: figure_id={image.figure_id}",
            }
        )
        content.append({"type": "image", "source": image_source})
        sent_count += 1
    return content, sent_count


def create_anthropic_client() -> Any:
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError(
            "The Anthropic Python SDK is not installed. Install it with: "
            "python -m pip install -U anthropic"
        ) from exc
    client_class = getattr(anthropic, "Anthropic", None)
    if client_class is None:
        version = getattr(anthropic, "__version__", "unknown")
        raise RuntimeError(
            "This script requires a modern Anthropic Python SDK with the Messages API. "
            f"Installed version: {version}. Upgrade with: "
            "python -m pip install -U anthropic"
        )
    return client_class(api_key=api_key, max_retries=0)


class ModelOutputValidationError(RuntimeError):
    """Raised when the model response does not match the required JSON format."""


def validate_model_output(raw_output: str) -> None:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ModelOutputValidationError(
            f"Model output is not valid JSON: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ModelOutputValidationError("Model output must be a JSON object")
    if "predicted_specialists" not in parsed:
        raise ModelOutputValidationError(
            "Model output is missing the predicted_specialists field"
        )
    predicted = parsed["predicted_specialists"]
    if not isinstance(predicted, list):
        raise ModelOutputValidationError("predicted_specialists must be a JSON array")
    if not all(isinstance(role, str) and role.strip() for role in predicted):
        raise ModelOutputValidationError(
            "Every predicted_specialists item must be a non-empty string"
        )


def is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, ModelOutputValidationError):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in {408, 409, 429}:
        return True
    if isinstance(status_code, int) and status_code >= 500:
        return True
    error_name = type(exc).__name__.lower()
    return any(
        marker in error_name
        for marker in ("connection", "timeout", "ratelimit", "internalserver")
    )


def call_claude(
    client: Any,
    model: str,
    content: list[dict[str, Any]],
    max_attempts: int,
    retry_base_seconds: float,
    max_output_tokens: int,
) -> str:
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.messages.create(
                model=model,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_output_tokens,
                # temperature=0
            )
            raw_output = "".join(
                block.text
                for block in getattr(response, "content", [])
                if getattr(block, "type", None) == "text"
            )
            if not raw_output.strip():
                stop_reason = getattr(response, "stop_reason", None)
                usage = getattr(response, "usage", None)
                raise ModelOutputValidationError(
                    "Anthropic Messages API returned no text content. "
                    f"stop_reason={stop_reason!r}, usage={usage!r}. Increase "
                    "--max-output-tokens if stop_reason was 'max_tokens'."
                )
            validate_model_output(raw_output)
            return raw_output
        except Exception as exc:
            if attempt >= max_attempts or not is_retryable_error(exc):
                raise
            delay = retry_base_seconds * (2 ** (attempt - 1))
            logging.warning(
                "Retryable API or output-validation error on attempt %d/%d: %s; "
                "retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("Anthropic retry loop exited unexpectedly")


def error_record(case_id: str, exc: Exception) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "timestamp": timestamp_utc(),
    }


def run(args: argparse.Namespace) -> int:
    dataset_root = args.dataset_root.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    errors_path = (
        args.errors.expanduser().resolve()
        if args.errors is not None
        else output_path.parent / DEFAULT_ERRORS.name
    )
    existing_rows = read_jsonl(output_path)
    completed_case_ids = {
        normalize_text(row.get("case_id"))
        for row in existing_rows
        if normalize_text(row.get("case_id"))
        and normalize_text(row.get("raw_output"))
    }

    logging.info("Dataset root: %s", dataset_root)
    logging.info("Model: %s", args.model)
    logging.info("Publication year filter: %s", args.year or "all years")
    logging.info("Output: %s", output_path)
    logging.info("Errors: %s", errors_path)
    logging.info(
        "Resume state: %d completed cases; overwrite=%s",
        len(completed_case_ids),
        args.overwrite,
    )

    client = None if args.dry_run else create_anthropic_client()
    processed = 0
    skipped = 0
    skipped_no_images = 0
    successful = 0
    failed = 0

    try:
        cases = iter_cases(dataset_root, args.year)
        for case_id, case, load_error in cases:
            if case_id in completed_case_ids and not args.overwrite:
                skipped += 1
                continue

            if load_error is not None or case is None:
                if args.max_cases is not None and processed >= args.max_cases:
                    break
                processed += 1
                failed += 1
                error = load_error or RuntimeError("Unknown case-loading error")
                logging.error("Case %s could not be loaded: %s", case_id, error)
                if not args.dry_run:
                    append_jsonl(errors_path, error_record(case_id, error))
                continue

            if not case.images:
                skipped_no_images += 1
                logging.info("Skipping case %s: no corresponding images", case.case_id)
                continue
            if args.max_cases is not None and processed >= args.max_cases:
                break

            processed += 1
            logging.info(
                "[%d] Case %s: %d indexed images",
                processed,
                case.case_id,
                len(case.images),
            )
            try:
                content, images_sent = build_multimodal_content(
                    case,
                    args.max_images_per_case,
                )
                if images_sent == 0:
                    processed -= 1
                    skipped_no_images += 1
                    logging.info(
                        "Skipping case %s: no readable corresponding images",
                        case.case_id,
                    )
                    continue
                if args.dry_run:
                    logging.info(
                        "DRY RUN case=%s images_sent=%d modalities=%s regions=%s",
                        case.case_id,
                        images_sent,
                        case.image_modalities or ["not provided"],
                        case.anatomical_regions or ["not provided"],
                    )
                    successful += 1
                    continue

                raw_output = call_claude(
                    client=client,
                    model=args.model,
                    content=content,
                    max_attempts=args.max_attempts,
                    retry_base_seconds=args.retry_base_seconds,
                    max_output_tokens=args.max_output_tokens,
                )
                result = {
                    "case_id": case.case_id,
                    "model": args.model,
                    "task": TASK_NAME,
                    "timestamp": timestamp_utc(),
                    "raw_output": raw_output,
                }
                # Upsert also replaces an older empty or failed result for this case.
                upsert_jsonl(output_path, result, key="case_id")
                completed_case_ids.add(case.case_id)
                successful += 1
                logging.info(
                    "Saved case %s (%d images sent)",
                    case.case_id,
                    images_sent,
                )
            except Exception as exc:
                failed += 1
                logging.exception("Case %s failed", case.case_id)
                if not args.dry_run:
                    append_jsonl(errors_path, error_record(case.case_id, exc))
    except Exception as exc:
        logging.exception("Dataset iteration failed")
        if not args.dry_run:
            append_jsonl(errors_path, error_record("__dataset__", exc))
        return 1

    logging.info(
        "Finished: processed=%d successful=%d failed=%d skipped_existing=%d "
        "skipped_no_images=%d dry_run=%s",
        processed,
        successful,
        failed,
        skipped,
        skipped_no_images,
        args.dry_run,
    )
    return 0 if failed == 0 else 2


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
