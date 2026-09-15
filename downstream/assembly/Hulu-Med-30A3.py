from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


# Paths are derived from this file so the script remains portable between servers.
PROJECT_ROOT = Path(
    os.environ.get("MDT_GENAI_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
CLASSIFICATION_DIR = PROJECT_ROOT / "downstream" / "Classification"
DATASET_ROOT = Path(
    os.environ.get("MDT_DATASET_ROOT", PROJECT_ROOT / "MDTBench_dataset")
).expanduser()
MODEL_PATH = Path(
    os.environ.get("HULU_MED_MODEL_PATH", PROJECT_ROOT / "checkpoints" / "Hulu-Med-30A3")
).expanduser()

MODEL_NAME = "ZJU-AI4H/Hulu-Med-30A3"
TASK_NAME = "mdt_assembly"

OUTPUT_DIR = CLASSIFICATION_DIR / "outputs" / "hulu_med_30a3"
OUTPUT_JSONL = OUTPUT_DIR / "mdt_assembly_raw_outputs.jsonl"
ERRORS_JSONL = OUTPUT_DIR / "mdt_assembly_errors.jsonl"

# Set TARGET_YEAR to None to process all years.
TARGET_YEAR: Optional[int] = 2025
MAX_CASES: Optional[int] = None
MAX_IMAGES_PER_CASE = 0  # 0 means all available images.
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 2.0
MAX_OUTPUT_TOKENS = 1200
OVERWRITE = False
DRY_RUN = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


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
    images: list[ImageRecord]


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
        candidates.extend([relative_path, project_root / relative_path])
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
                logging.warning(
                    "Ignoring malformed JSONL line %s:%d: %s",
                    path,
                    line_number,
                    exc,
                )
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
        candidate = dataset_root / "runs" / str(publication_year) / "pdf_image_extraction_index.csv"
        index_paths = [candidate] if candidate.exists() else []

    for index_path in index_paths:
        with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                case_id = normalize_text(row.get("doi"))
                if not case_id:
                    continue
                image_path = resolve_project_path(
                    row.get("image_path"),
                    row.get("image_path_relative"),
                    project_root,
                    dataset_root,
                )
                if image_path is None:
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
                        path=image_path,
                        page=page,
                        image_index_on_page=image_index,
                    )
                )
    for images in images_by_case.values():
        images.sort(key=image_sort_key)
    return images_by_case


def resolve_transcript_path(row: dict[str, Any], dataset_root: Path) -> Path:
    resolved = resolve_project_path(
        row.get("transcript_path"),
        row.get("transcript_path_relative"),
        dataset_root.parent,
        dataset_root,
    )
    if resolved is not None and resolved.exists():
        return resolved
    return (
        dataset_root
        / "transcripts"
        / normalize_text(row.get("publication_year"))
        / (normalize_text(row.get("journal")).lower() or "unknown")
        / f"{safe_case_filename(row.get('doi'))}.mdt.json"
    )


def iter_cases(
    dataset_root: Path,
    publication_year: Optional[int] = None,
) -> Iterable[tuple[str, Optional[CaseRecord], Optional[Exception]]]:
    images_by_case = load_images_by_case(dataset_root, publication_year)
    if publication_year is None:
        index_paths = sorted((dataset_root / "runs").glob("*/mdt_index.csv"))
    else:
        candidate = dataset_root / "runs" / str(publication_year) / "mdt_index.csv"
        index_paths = [candidate] if candidate.exists() else []
    if not index_paths:
        year_detail = f" for year {publication_year}" if publication_year is not None else ""
        raise FileNotFoundError(
            f"No mdt_index.csv found{year_detail} under {dataset_root / 'runs'}"
        )

    seen_case_ids: set[str] = set()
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
                    yield case_id, CaseRecord(case_id=case_id, case_summary="", images=[]), None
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
                        images=case_images,
                    )
                except Exception as exc:
                    yield case_id, None, exc
                    continue
                yield case_id, case, None


def build_case_prompt(case: CaseRecord) -> str:
    # Kept byte-for-byte equivalent to Qwen_3.7_plus.py apart from interpolation.
    return f"""You are given a clinical case summary and all available case-report images.

Task:
Predict the specialist roles that should attend the MDT meeting for this case.

Input:

Case summary: {case.case_summary}

Images:
All available case-report images are attached below. Each image is preceded by its available figure ID.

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


def select_readable_images(
    case: CaseRecord,
    max_images_per_case: int,
) -> list[ImageRecord]:
    selected = case.images if max_images_per_case == 0 else case.images[:max_images_per_case]
    if max_images_per_case and len(case.images) > max_images_per_case:
        logging.warning(
            "Case %s has %d images; sending the first %d",
            case.case_id,
            len(case.images),
            max_images_per_case,
        )

    readable: list[ImageRecord] = []
    for image in selected:
        if not image.path.exists() or not image.path.is_file():
            logging.warning("Case %s image is missing: %s", case.case_id, image.path)
            continue
        readable.append(image)
    return readable


def build_local_messages(
    case: CaseRecord,
    selected_images: list[ImageRecord],
) -> list[dict[str, Any]]:
    # The text/image order matches build_openrouter_content in Qwen_3.7_plus.py:
    # prompt, figure metadata, image, figure metadata, image, ...
    content: list[dict[str, Any]] = [
        {"type": "text", "text": build_case_prompt(case)}
    ]
    for image_number, image in enumerate(selected_images, start=1):
        content.append(
            {
                "type": "text",
                "text": f"Image {image_number} metadata: figure_id={image.figure_id}",
            }
        )
        content.append({"type": "image"})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


class ModelOutputValidationError(RuntimeError):
    """Raised when the model response does not match the required JSON format."""


def validate_model_output(raw_output: str) -> None:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ModelOutputValidationError(
            f"Model output is not valid JSON: {exc.msg} at line "
            f"{exc.lineno} column {exc.colno}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ModelOutputValidationError("Model output must be a JSON object")
    if "predicted_specialists" not in parsed:
        raise ModelOutputValidationError("Model output is missing predicted_specialists")
    predicted = parsed["predicted_specialists"]
    if not isinstance(predicted, list):
        raise ModelOutputValidationError("predicted_specialists must be a JSON array")
    if not all(isinstance(role, str) and role.strip() for role in predicted):
        raise ModelOutputValidationError(
            "Every predicted_specialists item must be a non-empty string"
        )


def load_local_model(model_path: Path) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Hulu-Med requires torch, transformers>=4.57.3, Pillow, and accelerate. "
            "Please run this script in the same environment as test.ipynb."
        ) from exc

    model_path = model_path.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")

    logging.info("Loading processor from %s", model_path)
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    logging.info("Loading Hulu-Med model (this may take several minutes)")
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return processor, model


def call_hulu_med(
    processor: Any,
    model: Any,
    case: CaseRecord,
    selected_images: list[ImageRecord],
    max_attempts: int,
    retry_base_seconds: float,
    max_output_tokens: int,
) -> str:
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Hulu-Med inference requires torch and Pillow") from exc

    messages = build_local_messages(case, selected_images)
    for attempt in range(1, max_attempts + 1):
        images: list[Any] = []
        inputs = None
        generated_ids = None
        try:
            for image_record in selected_images:
                with Image.open(image_record.path) as image:
                    images.append(image.convert("RGB"))

            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            )
            input_device = next(model.parameters()).device
            inputs = inputs.to(input_device)

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_output_tokens,
                    do_sample=False,
                )

            # do_sample=False is the deterministic Transformers equivalent of
            # temperature=0; passing literal 0.0 can fail validation in some versions.
            prompt_length = inputs["input_ids"].shape[1]
            generated_only = generated_ids[:, prompt_length:]
            raw_output = processor.batch_decode(
                generated_only,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            if not raw_output:
                raise ModelOutputValidationError("The model returned an empty response")
            validate_model_output(raw_output)
            return raw_output
        except ModelOutputValidationError as exc:
            if attempt >= max_attempts:
                raise
            delay = retry_base_seconds * (2 ** (attempt - 1))
            logging.warning(
                "Invalid model output on attempt %d/%d: %s; retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
        finally:
            for image in images:
                image.close()
            del inputs, generated_ids
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError("Local inference retry loop exited unexpectedly")


def error_record(case_id: str, exc: Exception) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "timestamp": timestamp_utc(),
    }


def run_hulu_med_evaluation(
    model_path: Path = MODEL_PATH,
    dataset_root: Path = DATASET_ROOT,
    output_path: Path = OUTPUT_JSONL,
    errors_path: Path = ERRORS_JSONL,
    publication_year: Optional[int] = TARGET_YEAR,
    max_cases: Optional[int] = MAX_CASES,
    max_images_per_case: int = MAX_IMAGES_PER_CASE,
    max_attempts: int = MAX_ATTEMPTS,
    retry_base_seconds: float = RETRY_BASE_SECONDS,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    overwrite: bool = OVERWRITE,
    dry_run: bool = DRY_RUN,
) -> dict[str, int]:
    model_path = model_path.expanduser().resolve()
    dataset_root = dataset_root.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    errors_path = errors_path.expanduser().resolve()

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.touch(exist_ok=True)
        errors_path.touch(exist_ok=True)

    completed_case_ids = {
        normalize_text(row.get("case_id"))
        for row in read_jsonl(output_path)
        if normalize_text(row.get("case_id")) and normalize_text(row.get("raw_output"))
    }
    logging.info("Dataset root: %s", dataset_root)
    logging.info("Model: %s", MODEL_NAME)
    logging.info("Model path: %s", model_path)
    logging.info(
        "Publication year filter: %s",
        publication_year if publication_year is not None else "all years",
    )
    logging.info("Output: %s", output_path)
    logging.info("Errors: %s", errors_path)
    logging.info(
        "Resume state: %d completed cases; overwrite=%s",
        len(completed_case_ids),
        overwrite,
    )

    processor = model = None
    processed = skipped_existing = skipped_no_images = successful = failed = 0
    try:
        for case_id, case, load_error in iter_cases(dataset_root, publication_year):
            if case_id in completed_case_ids and not overwrite:
                skipped_existing += 1
                continue
            if load_error is not None or case is None:
                if max_cases is not None and processed >= max_cases:
                    break
                processed += 1
                failed += 1
                error = load_error or RuntimeError("Unknown case-loading error")
                logging.error("Case %s could not be loaded: %s", case_id, error)
                if not dry_run:
                    append_jsonl(errors_path, error_record(case_id, error))
                continue
            if not case.images:
                skipped_no_images += 1
                logging.info("Skipping case %s: no corresponding images", case.case_id)
                continue
            if max_cases is not None and processed >= max_cases:
                break

            processed += 1
            logging.info(
                "[%d] Case %s: %d indexed images",
                processed,
                case.case_id,
                len(case.images),
            )
            try:
                selected_images = select_readable_images(case, max_images_per_case)
                if not selected_images:
                    processed -= 1
                    skipped_no_images += 1
                    logging.info("Skipping case %s: no readable images", case.case_id)
                    continue
                if dry_run:
                    logging.info(
                        "DRY RUN case=%s images_sent=%d",
                        case.case_id,
                        len(selected_images),
                    )
                    successful += 1
                    continue
                if processor is None or model is None:
                    processor, model = load_local_model(model_path)
                raw_output = call_hulu_med(
                    processor=processor,
                    model=model,
                    case=case,
                    selected_images=selected_images,
                    max_attempts=max_attempts,
                    retry_base_seconds=retry_base_seconds,
                    max_output_tokens=max_output_tokens,
                )
                result = {
                    "case_id": case.case_id,
                    "model": MODEL_NAME,
                    "task": TASK_NAME,
                    "timestamp": timestamp_utc(),
                    "raw_output": raw_output,
                }
                upsert_jsonl(output_path, result, key="case_id")
                completed_case_ids.add(case.case_id)
                successful += 1
                logging.info(
                    "Saved case %s (%d images sent)",
                    case.case_id,
                    len(selected_images),
                )
            except Exception as exc:
                failed += 1
                logging.exception("Case %s failed", case.case_id)
                if not dry_run:
                    append_jsonl(errors_path, error_record(case.case_id, exc))
    except Exception as exc:
        failed += 1
        logging.exception("Dataset iteration failed")
        if not dry_run:
            append_jsonl(errors_path, error_record("__dataset__", exc))

    summary = {
        "processed": processed,
        "successful": successful,
        "failed": failed,
        "skipped_existing": skipped_existing,
        "skipped_no_images": skipped_no_images,
    }
    logging.info(
        "Finished: processed=%d successful=%d failed=%d "
        "skipped_existing=%d skipped_no_images=%d dry_run=%s",
        processed,
        successful,
        failed,
        skipped_existing,
        skipped_no_images,
        dry_run,
    )
    return summary


def optional_int(value: str) -> Optional[int]:
    if value.lower() in {"none", "all"}:
        return None
    return int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Hulu-Med-30A3 on the MDT specialist classification task."
    )
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSONL)
    parser.add_argument("--errors", type=Path, default=ERRORS_JSONL)
    parser.add_argument(
        "--year",
        type=optional_int,
        default=TARGET_YEAR,
        help="Publication year, or 'all' to process every year.",
    )
    parser.add_argument("--max-cases", type=optional_int, default=MAX_CASES)
    parser.add_argument("--max-images-per-case", type=int, default=MAX_IMAGES_PER_CASE)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE)
    parser.add_argument("--dry-run", action="store_true", default=DRY_RUN)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_images_per_case < 0:
        raise ValueError("--max-images-per-case must be >= 0")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1")
    if args.max_output_tokens < 1:
        raise ValueError("--max-output-tokens must be >= 1")

    summary = run_hulu_med_evaluation(
        model_path=args.model_path,
        dataset_root=args.dataset_root,
        output_path=args.output,
        errors_path=args.errors,
        publication_year=args.year,
        max_cases=args.max_cases,
        max_images_per_case=args.max_images_per_case,
        max_attempts=args.max_attempts,
        max_output_tokens=args.max_output_tokens,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
