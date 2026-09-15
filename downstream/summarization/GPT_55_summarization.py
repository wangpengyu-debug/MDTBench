#!/usr/bin/env python3
"""Generate raw GPT-5.5 outputs for MDTBench summarization fields.

The script reads MDTBench transcripts and generates two fields with two separate
API calls per case:
  1. decisions_and_plan
  2. final_conclusion

Only attendance, case_summary, and discussion are sent to the model. Reference
decisions_and_plan and final_conclusion fields are deliberately excluded.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openai

MODEL_NAME = "gpt-5.5"
TASK_NAME = "mdt_summarization"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs/gpt55/mdt_summarization_raw_outputs.jsonl"
DEFAULT_ERRORS = SCRIPT_DIR / "outputs/gpt55/mdt_summarization_errors.jsonl"

from dotenv import load_dotenv
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

SYSTEM_PROMPT = """
You are a senior clinical MDT documentation assistant.

Use only the supplied attendance, case_summary, and discussion.
Do not use any reference decisions_and_plan, reference final_conclusion, source case report, ground truth label, or benchmark answer.
Do not invent diagnoses, investigations, treatments, outcomes, dates, follow-up, or specialist opinions.
Preserve uncertainty when the source discussion is uncertain.
If a detail is not stated or supported by the source, do not include it.
Write in clear clinical English.
Return valid JSON only, with no markdown, no explanations, and no extra keys.
""".strip()


def decision_prompt(case_payload: str) -> str:
    return f"""
Generate the MDT field `decisions_and_plan` from the source MDT input below.

Required output:
{{"decisions_and_plan": "..."}}

Definition:
`decisions_and_plan` summarizes what the MDT agreed to do.

Requirements:

* Include the consensus diagnosis or working diagnosis only when needed to explain the plan.
* Include management decisions, planned treatment, further investigations, referrals, surveillance, follow-up, and unresolved uncertainties if they are explicitly discussed.
* Mention alternatives only if the discussion explicitly addresses them.
* Do not add guideline-based recommendations or external medical knowledge.
* Use one concise clinical paragraph.
* Return valid JSON only.

Source MDT input:
{case_payload}
""".strip()


def conclusion_prompt(case_payload: str) -> str:
    return f"""
Generate the MDT field `final_conclusion` from the source MDT input below.

Required output:
{{"final_conclusion": "..."}}

Definition:
`final_conclusion` summarizes the final integrated clinical interpretation of the MDT discussion.

Requirements:

* State the final diagnosis, best-supported conclusion, or remaining diagnostic uncertainty.
* Include the key supporting evidence from the discussion.
* Include treatment outcome or follow-up status only if it is provided.
* Do not repeat detailed management steps unless essential to the conclusion.
* Do not add guideline-based recommendations or external medical knowledge.
* Use one concise clinical paragraph.
* Return valid JSON only.

Source MDT input:
{case_payload}
""".strip()


def parse_args() -> argparse.Namespace:
    env_year = os.getenv("PUBLICATION_YEAR") or os.getenv("YEAR")
    env_limit = os.getenv("LIMIT")
    # print(env_year, env_limit)
    # exit()

    parser = argparse.ArgumentParser(
        description="Run GPT-5.5 on MDTBench decisions_and_plan and final_conclusion generation."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"MDTBench dataset root (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=int(env_year) if env_year else None,
        help="Only process transcripts from this publication year.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.getenv("OUTPUT_PATH", str(DEFAULT_OUTPUT))),
        help=f"Successful/partial raw-output JSONL (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=Path(os.getenv("ERROR_PATH", str(DEFAULT_ERRORS))),
        help=f"Error JSONL (default: {DEFAULT_ERRORS})",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=int(env_limit) if env_limit else None,
        help="Maximum discovered cases to consider.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=os.getenv("OVERWRITE", "0") in {"1", "true", "True", "yes", "YES"},
        help="Regenerate both fields even if valid raw outputs already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=os.getenv("DRY_RUN", "0") in {"1", "true", "True", "yes", "YES"},
        help="Validate discovery/resume state without calling the API or writing results.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=int(os.getenv("OPENAI_MAX_RETRIES", "3")),
        help="Maximum attempts per field, including JSON-validation retries (default: 3).",
    )
    parser.add_argument(
        "--retry-base-seconds",
        type=float,
        default=float(os.getenv("OPENAI_RETRY_BASE_SECONDS", "2")),
        help="Initial exponential-backoff delay in seconds (default: 2).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "1200")),
        help="Maximum response tokens (default: 1200).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", MODEL_NAME),
        help=f"OpenAI model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=os.getenv("LOG_LEVEL", "INFO"),
    )
    args = parser.parse_args()

    if args.year is not None and args.year < 1:
        parser.error("--year must be a positive integer")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be at least 1")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    if args.retry_base_seconds < 0:
        parser.error("--retry-base-seconds cannot be negative")
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be at least 1")
    return args


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\u00ad", "")
    return re.sub(r"\s+", " ", value).strip()


def safe_case_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".mdt.json"):
        name = name[: -len(".mdt.json")]
    return name.replace("_", "/", 1) if name.startswith("10.") else name


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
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


def latest_rows_by_case(path: Path) -> dict[str, dict[str, Any]]:
    rows_by_case: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        case_id = normalize_text(row.get("case_id"))
        if case_id:
            rows_by_case[case_id] = row
    return rows_by_case


def upsert_jsonl(path: Path, row: dict[str, Any], key: str = "case_id") -> None:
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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ensure_jsonl_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)


def emit(message: str) -> None:
    print(message, flush=True)


def discover_transcripts(dataset_root: Path, year: int | None) -> list[Path]:
    transcripts_root = dataset_root / "transcripts"
    if year is None:
        base = transcripts_root
        pattern = "*/*/*.mdt.json"
    else:
        base = transcripts_root / str(year)
        pattern = "*/*.mdt.json"
    if not base.exists():
        raise FileNotFoundError(f"Transcript directory does not exist: {base}")
    return sorted(base.glob(pattern))


def transcript_metadata(transcript_path: Path) -> dict[str, Any]:
    year_text = transcript_path.parent.parent.name
    try:
        publication_year: int | str = int(year_text)
    except ValueError:
        publication_year = year_text
    return {
        "case_id": safe_case_id_from_path(transcript_path),
        "publication_year": publication_year,
        "journal": transcript_path.parent.name,
        "transcript_path": str(transcript_path),
    }


def load_case_payload(transcript_path: Path) -> str:
    data = read_json(transcript_path)
    case_inputs = {
        "attendance": data.get("attendance", []),
        "case_summary": data.get("case_summary", ""),
        "discussion": data.get("discussion", []),
    }
    return json.dumps(case_inputs, ensure_ascii=False, indent=2)


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    return stripped


def validate_json_field(raw_output: Any, expected_field: str) -> tuple[bool, str]:
    text = normalize_text(raw_output)
    if not text:
        return False, "empty output"
    try:
        parsed = json.loads(strip_markdown_fence(str(raw_output)))
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return False, "JSON is not an object"
    if expected_field not in parsed:
        return False, f"missing expected key: {expected_field}"
    if parsed.get(expected_field) in (None, ""):
        return False, f"empty expected key: {expected_field}"
    return True, ""


def output_status(row: dict[str, Any]) -> str:
    has_decision = validate_json_field(row.get("raw_decisions_and_plan"), "decisions_and_plan")[0]
    has_conclusion = validate_json_field(row.get("raw_final_conclusion"), "final_conclusion")[0]
    if has_decision and has_conclusion:
        return "ok"
    if has_decision or has_conclusion:
        return "partial"
    return "pending"


def extract_text_from_response(response: Any) -> str:
    if isinstance(response, dict):
        if "output_text" in response:
            return response.get("output_text") or ""
        if "choices" in response:
            return response["choices"][0]["message"].get("content") or ""

    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        if isinstance(message, dict):
            return message.get("content") or ""
        if message is not None:
            return getattr(message, "content", "") or ""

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

    return ""


class OpenAIClient:
    def __init__(self, model: str, max_output_tokens: int) -> None:
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.openai_version = getattr(openai, "__version__", "0")
        try:
            self.openai_major_version = int(str(self.openai_version).split(".", 1)[0])
        except ValueError:
            self.openai_major_version = 1

        api_key = API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        self.client = None
        if self.openai_major_version >= 1:
            if not hasattr(openai, "OpenAI"):
                raise RuntimeError(f"openai {self.openai_version} does not expose OpenAI client")
            self.client = openai.OpenAI(api_key=api_key)
        else:
            openai.api_key = api_key
            if os.getenv("OPENAI_API_BASE"):
                openai.api_base = os.getenv("OPENAI_API_BASE")

    def call_once(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        variants = []
        if self.openai_major_version >= 1:
            if self.client is not None and hasattr(self.client, "responses"):
                variants.extend(
                    [
                        (
                            "responses_json",
                            lambda: self.client.responses.create(
                                model=self.model,
                                input=messages,
                                text={"format": {"type": "json_object"}},
                                max_output_tokens=self.max_output_tokens,
                            ),
                        ),
                        (
                            "responses_plain",
                            lambda: self.client.responses.create(
                                model=self.model,
                                input=messages,
                                max_output_tokens=self.max_output_tokens,
                            ),
                        ),
                    ]
                )
            if self.client is not None and hasattr(self.client, "chat"):
                variants.extend(
                    [
                        (
                            "chat_json",
                            lambda: self.client.chat.completions.create(
                                model=self.model,
                                messages=messages,
                                response_format={"type": "json_object"},
                                max_completion_tokens=self.max_output_tokens,
                            ),
                        ),
                        (
                            "chat_plain",
                            lambda: self.client.chat.completions.create(
                                model=self.model,
                                messages=messages,
                                max_completion_tokens=self.max_output_tokens,
                            ),
                        ),
                    ]
                )
        else:
            variants.extend(
                [
                    (
                        "legacy_chat_json",
                        lambda: openai.ChatCompletion.create(
                            model=self.model,
                            messages=messages,
                            response_format={"type": "json_object"},
                            max_tokens=self.max_output_tokens,
                        ),
                    ),
                    (
                        "legacy_chat_plain",
                        lambda: openai.ChatCompletion.create(
                            model=self.model,
                            messages=messages,
                            max_tokens=self.max_output_tokens,
                        ),
                    ),
                ]
            )

        if not variants:
            raise RuntimeError(f"No supported OpenAI API interface found for openai {self.openai_version}.")

        errors = []
        for api_name, create_response in variants:
            try:
                return extract_text_from_response(create_response()).strip()
            except Exception as exc:
                errors.append(f"{api_name}: {type(exc).__name__}: {exc}")
        raise RuntimeError("; ".join(errors))


def call_openai_valid_json(
    client: OpenAIClient,
    prompt: str,
    expected_field: str,
    max_attempts: int,
    retry_base_seconds: float,
) -> str:
    errors = []
    for attempt in range(1, max_attempts + 1):
        try:
            raw_output = client.call_once(SYSTEM_PROMPT, prompt)
            valid, validation_error = validate_json_field(raw_output, expected_field)
            if valid:
                return raw_output
            raise ValueError(validation_error)
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < max_attempts:
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))
    raise RuntimeError("\n".join(errors))


def write_field_error(
    errors_path: Path,
    metadata: dict[str, Any],
    model: str,
    field: str,
    exc: Exception,
) -> None:
    append_jsonl(
        errors_path,
        {
            **metadata,
            "model": model,
            "task": TASK_NAME,
            "field": field,
            "timestamp": timestamp_utc(),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        },
    )


def needs_field(row: dict[str, Any] | None, output_key: str, expected_field: str, overwrite: bool) -> bool:
    if overwrite:
        return True
    if not row:
        return True
    valid, _ = validate_json_field(row.get(output_key), expected_field)
    return not valid


def process_transcript(
    transcript_path: Path,
    existing_row: dict[str, Any] | None,
    client: OpenAIClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metadata = transcript_metadata(transcript_path)
    row = dict(existing_row or {})
    row.update(
        {
            **metadata,
            "model": args.model,
            "task": TASK_NAME,
        }
    )

    need_decision = needs_field(row, "raw_decisions_and_plan", "decisions_and_plan", args.overwrite)
    need_conclusion = needs_field(row, "raw_final_conclusion", "final_conclusion", args.overwrite)
    if not need_decision and not need_conclusion:
        row["status"] = "ok"
        return row

    case_payload = load_case_payload(transcript_path)

    if need_decision:
        emit(f"[CALL] {metadata['case_id']} decisions_and_plan")
        try:
            row["raw_decisions_and_plan"] = call_openai_valid_json(
                client=client,
                prompt=decision_prompt(case_payload),
                expected_field="decisions_and_plan",
                max_attempts=args.max_attempts,
                retry_base_seconds=args.retry_base_seconds,
            )
            row["decisions_and_plan_timestamp"] = timestamp_utc()
            row["status"] = output_status(row)
            upsert_jsonl(args.output, row)
            emit(f"[SAVED] {metadata['case_id']} decisions_and_plan -> {args.output}")
        except Exception as exc:
            row["status"] = output_status(row)
            write_field_error(args.errors, metadata, args.model, "decisions_and_plan", exc)
            emit(f"[ERROR] {metadata['case_id']} decisions_and_plan: {type(exc).__name__}: {exc}")

    if need_conclusion:
        emit(f"[CALL] {metadata['case_id']} final_conclusion")
        try:
            row["raw_final_conclusion"] = call_openai_valid_json(
                client=client,
                prompt=conclusion_prompt(case_payload),
                expected_field="final_conclusion",
                max_attempts=args.max_attempts,
                retry_base_seconds=args.retry_base_seconds,
            )
            row["final_conclusion_timestamp"] = timestamp_utc()
            row["status"] = output_status(row)
            upsert_jsonl(args.output, row)
            emit(f"[SAVED] {metadata['case_id']} final_conclusion -> {args.output}")
        except Exception as exc:
            row["status"] = output_status(row)
            write_field_error(args.errors, metadata, args.model, "final_conclusion", exc)
            emit(f"[ERROR] {metadata['case_id']} final_conclusion: {type(exc).__name__}: {exc}")

    row["timestamp"] = timestamp_utc()
    row["status"] = output_status(row)
    if row["status"] != "pending":
        upsert_jsonl(args.output, row)
    return row


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    ensure_jsonl_file(args.output)
    ensure_jsonl_file(args.errors)

    transcripts = discover_transcripts(args.dataset_root, args.year)
    if args.max_cases is not None:
        transcripts = transcripts[: args.max_cases]

    existing = latest_rows_by_case(args.output)
    todo = []
    for transcript_path in transcripts:
        case_id = transcript_metadata(transcript_path)["case_id"]
        row = existing.get(case_id)
        if args.overwrite or needs_field(row, "raw_decisions_and_plan", "decisions_and_plan", False) or needs_field(
            row, "raw_final_conclusion", "final_conclusion", False
        ):
            todo.append(transcript_path)
    skipped = len(transcripts) - len(todo)

    logging.info("Dataset root: %s", args.dataset_root)
    logging.info("Model: %s", args.model)
    logging.info("Year: %s", args.year if args.year else "ALL")
    logging.info("Discovered transcripts: %d", len(transcripts))
    logging.info("Pending transcripts: %d", len(todo))
    logging.info("Skipped transcripts: %d", skipped)
    logging.info("Output: %s", args.output)
    logging.info("Errors: %s", args.errors)
    emit(
        f"[START] model={args.model} year={args.year if args.year else 'ALL'} "
        f"discovered={len(transcripts)} pending={len(todo)} skipped={skipped}"
    )
    emit(f"[OUTPUT] {args.output}")
    emit(f"[ERRORS] {args.errors}")

    if args.dry_run:
        for transcript_path in todo[:10]:
            metadata = transcript_metadata(transcript_path)
            row = existing.get(metadata["case_id"])
            need_decisions = needs_field(row, "raw_decisions_and_plan", "decisions_and_plan", args.overwrite)
            need_conclusion = needs_field(row, "raw_final_conclusion", "final_conclusion", args.overwrite)
            logging.info(
                "DRY RUN case_id=%s need_decisions=%s need_conclusion=%s path=%s",
                metadata["case_id"],
                need_decisions,
                need_conclusion,
                transcript_path,
            )
            emit(
                f"[DRY-RUN] {metadata['case_id']} "
                f"need_decisions={need_decisions} need_conclusion={need_conclusion} path={transcript_path}"
            )
        return 0

    client = OpenAIClient(model=args.model, max_output_tokens=args.max_output_tokens)

    completed = 0
    for transcript_path in todo:
        metadata = transcript_metadata(transcript_path)
        try:
            row = process_transcript(
                transcript_path=transcript_path,
                existing_row=existing.get(metadata["case_id"]),
                client=client,
                args=args,
            )
            existing[metadata["case_id"]] = row
            completed += int(row.get("status") == "ok")
            logging.info("Finished %s status=%s", metadata["case_id"], row.get("status"))
            emit(f"[DONE] {metadata['case_id']} status={row.get('status')}")
        except Exception as exc:
            logging.exception("Failed %s", metadata["case_id"])
            append_jsonl(
                args.errors,
                {
                    **metadata,
                    "model": args.model,
                    "task": TASK_NAME,
                    "timestamp": timestamp_utc(),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
            )
            emit(f"[ERROR] {metadata['case_id']}: {type(exc).__name__}: {exc}")
        # break
    logging.info("Completed ok in this run: %d", completed)
    emit(f"[FINISH] completed_ok={completed} skipped={skipped} output={args.output} errors={args.errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
