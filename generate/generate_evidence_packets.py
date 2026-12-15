#!/usr/bin/env python3
"""Generate MDTBench R4 evidence packets from original case-report PDFs.

This script mirrors the year-scoped generation pattern used by generate.py:
- select cases from generate/year_filtered_after_2019/index.csv for one year;
- keep the corresponding transcript path in the output index when available;
- attach the original case-report PDF to the GPT-5 Responses API call;
- validate the returned JSON before saving;
- upsert an index row after every case so interrupted runs can resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTERED_INDEX_CSV = ROOT / "generate" / "year_filtered_after_2019" / "index.csv"
DEFAULT_DATASET_ROOT = ROOT / "generate" / "mdt_transcript_dataset"
DEFAULT_MODEL = "gpt-5"
DEFAULT_RETRIES = 3
DEFAULT_SLEEP_SEC = 0.25

PROMPT_EVIDENCE_PACKET = """
You are an expert clinical information extraction assistant for MDTBench.

Your task is to read an original case report PDF and extract a structured shared diagnostic evidence packet for downstream specialist role-play generation.

The evidence packet should provide source-grounded clinical facts that help a model generate accurate specialist contributions from a specified role.

This is not a summary-writing task. Do not produce a narrative case summary. Extract only concise, source-grounded evidence items from the original PDF.

Return valid JSON only. Do not include markdown, comments, explanations, or any text outside JSON.

================================================================================
INPUTS
================================================================================

You will be given:

1. One original case report PDF.

Definitions:

- The attached PDF is the original case report source.
- Do not require or output case_id, DOI, journal, publication year, PDF filename, source metadata, extracted text, figure captions, table text, attendance, or case summary.
- Bibliographic metadata, file identifiers, case summary, images, attendance and specialist role instructions will be handled outside this prompt by the pipeline code.

================================================================================
MAIN OBJECTIVE
================================================================================

Generate one shared diagnostic evidence packet:

1. global_evidence_packet
   A compact case-level diagnostic evidence packet available to all specialists.

Important:

- Extract only source facts that are useful for understanding the patient's presentation, clinical findings, diagnostic work-up and test findings.
- Prefer facts that are specific, numerical, test-based, diagnostic, examination-based, imaging-based, pathology-based, microbiology-based, molecular/genetic, or functional-test-based.
- Do not extract treatment-related, follow-up-related, outcome-related, complication-related, prognosis-related, management-related, or uncertainty-related information.
- Do not extract general disease background, epidemiology, literature review, guideline discussion, learning points, or textbook-style statements.
- Do not include generated MDT discussion, reference MDT specialist turns, decisions_and_plan, final_conclusion, or evaluation rubrics.
- Do not infer facts using external medical knowledge.
- Use only facts supported by the original PDF.

================================================================================
PDF EXTRACTION RULES
================================================================================

Use only information contained in the attached PDF.

Allowed source sections:

- case presentation;
- investigations;
- clinical examination findings;
- laboratory results;
- microbiology and serology results;
- functional tests;
- pathology and histology findings;
- genetics and molecular testing;
- diagnostic tables;
- diagnostic figure captions or diagnostic image descriptions when they are part of the diagnostic work-up.

Excluded source sections:

- summary or abstract;
- background or introduction;
- differential diagnosis;
- treatment;
- outcome and follow-up;
- discussion;
- conclusion;
- learning points;
- references;
- author contributions;
- patient perspective;
- consent or publication metadata.

If a PDF section mixes diagnostic facts with treatment, follow-up, outcome, complication, discussion, management recommendation, or interpretation, extract only the diagnostic facts and exclude all treatment/follow-up/outcome/complication/discussion/management content.

Prioritise source facts that are:

- specific;
- numerical;
- test-based;
- diagnostic;
- examination-based;
- imaging-based;
- pathology-based;
- microbiology-based;
- molecular/genetic;
- functional-test-based.

Preserve numerical values, units, test names, imaging test names, organisms, variants, mutation names, antibody names and pathology terms exactly when available.

For figures and tables:

- Extract only diagnostic findings from figure captions or tables.
- Do not create a separate figure or imaging section.
- Do not output image modality metadata fields such as modality_or_type.
- Do not output figure-level metadata unless the figure identifier is necessary to keep the evidence traceable.
- Do not invent visual findings if the image is unclear or not explicitly described.
- Do not extract treatment, follow-up, outcome, complication, prognosis, management recommendation, or uncertainty-related information from figures or tables.

Do not use external medical knowledge.
Do not infer unsupported diagnoses, treatments, mechanisms, prognosis, follow-up plans, management plans, or future outcomes.
Do not include generated MDT discussion, reference MDT specialist turns, decisions_and_plan, final_conclusion, or evaluation rubrics.

================================================================================
GLOBAL EVIDENCE PACKET
================================================================================

The global_evidence_packet must contain exactly these two sections:

1. presentation_and_clinical_findings
2. diagnostic_evidence

Use this structure:

{
  "presentation_and_clinical_findings": [],
  "diagnostic_evidence": {
    "laboratory": [],
    "microbiology_or_serology": [],
    "imaging_findings": [],
    "functional_tests": [],
    "pathology_or_histology": [],
    "genetics_or_molecular": [],
    "other_tests": []
  }
}

Section guidance:

- presentation_and_clinical_findings:
  Include only presenting symptoms, relevant history available at presentation, physical examination findings and clinically relevant signs reported before diagnostic decisions.

- diagnostic_evidence:
  Include diagnostic test findings only. This may include laboratory values, microbiology, serology, CSF, PFT, EEG, EMG/NCS, ECG, echocardiography, imaging findings, pathology, histology, genetic testing, molecular testing, functional tests and relevant negative diagnostic tests.

Do not include:

- key timeline;
- specialist-specific evidence packets;
- differential diagnosis;
- treatment or management;
- treatment response;
- follow-up or outcome;
- complications;
- prognosis;
- discussion-derived interpretation;
- uncertainty or limitations;
- figure_and_imaging_evidence as a separate section;
- modality metadata as a separate field;
- role-specific filtering or role-specific evidence selection.

================================================================================
ANTI-LEAKAGE RULES
================================================================================

Do not include:

- Reference MDT specialist turns.
- Generated MDT discussion.
- Generated decisions_and_plan.
- Generated final_conclusion.
- Evaluation rubrics.
- A sentence saying what any specialist should say.
- Treatment-related information.
- Management-related information.
- Follow-up-related information.
- Outcome-related information.
- Complication-related information.
- Prognosis-related information.
- Uncertainty-related information.
- Differential diagnosis text.
- Discussion-derived interpretation.
- General disease background or literature review.
- External medical facts not present in the PDF.
- Any unsupported interpretation that cannot be traced to the PDF.

Allowed:

- Original case-presentation facts.
- Physical examination findings.
- Diagnostic laboratory values.
- Microbiology and serology results.
- Genetic and molecular results.
- Pathology and histology findings.
- Imaging findings described as part of diagnostic work-up.
- Diagnostic figure captions.
- Diagnostic table values.
- Relevant negative diagnostic tests.

================================================================================
OUTPUT JSON SCHEMA
================================================================================

Return exactly one JSON object with this structure:

{
  "global_evidence_packet": {
    "presentation_and_clinical_findings": [],
    "diagnostic_evidence": {
      "laboratory": [],
      "microbiology_or_serology": [],
      "imaging_findings": [],
      "functional_tests": [],
      "pathology_or_histology": [],
      "genetics_or_molecular": [],
      "other_tests": []
    }
  },
  "extraction_metadata": {
    "source_sections_used": [],
    "source_sections_excluded": [
      "summary_or_abstract",
      "background_or_introduction",
      "differential_diagnosis",
      "treatment",
      "outcome_and_follow_up",
      "discussion",
      "conclusion",
      "learning_points",
    ],
    "contains_reference_mdt_turns": false,
    "contains_generated_decisions_and_plan": false,
    "contains_generated_final_conclusion": false,
    "contains_treatment_related_information": false,
    "contains_management_related_information": false,
    "contains_follow_up_related_information": false,
    "contains_outcome_related_information": false,
    "contains_complication_related_information": false,
    "contains_uncertainty_related_information": false,
    "contains_specialist_specific_packets": false,
    "notes": []
  }
}

================================================================================
OUTPUT RULES
================================================================================

1. Return valid JSON only.
2. Do not include markdown.
3. Do not include comments.
4. Do not include trailing commas.
5. Do not output case_id or source_metadata.
6. Do not output or refer to case_summary.
7. Do not output or refer to attendance.
8. Do not output specialist_evidence_packets.
9. Preserve numerical values, units, test names, organisms, variants and mutation names exactly when available.
10. Use concise evidence statements.
11. Each evidence item should usually be one concise sentence.
12. Avoid long paragraphs.
13. Split complex findings into separate evidence items.
14. If a section has no evidence, return an empty array or empty object as appropriate.
15. Do not invent any diagnosis, treatment, test result, imaging finding, pathology finding, genetic result, outcome, follow-up, complication, prognosis, management plan, or uncertainty statement.
16. The output must be reusable for downstream specialist generation and must not leak reference MDT target turns.
17. The output must not contain treatment-related, management-related, follow-up-related, outcome-related, complication-related or uncertainty-related information.
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate R4 source evidence packets from case-report PDFs.")
    parser.add_argument("--year", type=int, required=True, help="Publication year to process. Each run targets exactly one year.")
    parser.add_argument("--filtered-index-csv", type=Path, default=DEFAULT_FILTERED_INDEX_CSV)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--journal", action="append", default=None, help="Optional journal filter. Can repeat, e.g. --journal bmj --journal jmcr")
    parser.add_argument("--limit", type=int, default=0, help="Limit selected cases for testing. 0 means no limit.")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--sleep-sec", type=float, default=DEFAULT_SLEEP_SEC)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate packets even if index has an ok row and packet file exists.")
    parser.add_argument("--dry-run", action="store_true", help="List selected cases without calling the API.")
    return parser.parse_args()


def validate_target_year(year: Any) -> int:
    if isinstance(year, bool):
        raise ValueError("year must be a single integer year, not a boolean")
    year_int = int(year)
    if year_int < 1900 or year_int > 2100:
        raise ValueError(f"Invalid year: {year_int}")
    return year_int


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha1_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_filtered_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def normalize_journal_filter(journals: Optional[Iterable[str]]) -> Optional[Set[str]]:
    if journals is None:
        return None
    normalized = {str(j).strip().lower() for j in journals if str(j).strip()}
    return normalized or None


def load_cases_for_year(index_csv: Path, target_year: int, journal_filter: Optional[Iterable[str]], limit: int) -> List[Dict[str, str]]:
    journals = normalize_journal_filter(journal_filter)
    selected: List[Dict[str, str]] = []
    for row in read_filtered_index(index_csv):
        try:
            year = int(str(row.get("publication_year", "")).strip())
        except ValueError:
            continue
        journal = str(row.get("journal", "")).strip().lower()
        if year != target_year:
            continue
        if journals is not None and journal not in journals:
            continue
        selected.append(dict(row))
    selected.sort(key=lambda r: (str(r.get("journal", "")), str(r.get("doi", "")), str(r.get("pdf", ""))))
    if limit and limit > 0:
        selected = selected[:limit]
    return selected


def choose_pdf_path(row: Dict[str, str]) -> Path:
    for key in ("output_pdf", "source_pdf", "pdf_path"):
        value = str(row.get(key, "")).strip()
        if value:
            path = Path(value)
            if path.exists():
                return path.resolve()
    value = str(row.get("output_pdf") or row.get("source_pdf") or row.get("pdf_path") or "")
    return Path(value).resolve() if value else Path("")


def transcript_path_for_row(row: Dict[str, str], dataset_root: Path, target_year: int) -> Path:
    journal = safe_filename(row.get("journal", "unknown") or "unknown")
    doi = row.get("doi") or Path(row.get("pdf", "case")).stem
    return dataset_root / "transcripts" / str(target_year) / journal / f"{safe_filename(doi)}.mdt.json"


def evidence_packet_path_for_row(row: Dict[str, str], dataset_root: Path, target_year: int) -> Path:
    journal = safe_filename(row.get("journal", "unknown") or "unknown")
    doi = row.get("doi") or Path(row.get("pdf", "case")).stem
    return dataset_root / "evidence_packets" / str(target_year) / journal / f"{safe_filename(doi)}.evidence_packet.json"


def year_paths(dataset_root: Path, target_year: int) -> Dict[str, Path]:
    year_root = dataset_root / "runs" / str(target_year)
    return {
        "year_root": year_root,
        "index_csv": year_root / "evidence_packet_index.csv",
        "index_jsonl": year_root / "evidence_packet_index.jsonl",
        "raw_error_dir": year_root / "evidence_packet_raw_errors",
        "packet_root": dataset_root / "evidence_packets" / str(target_year),
    }


def ensure_output_dirs(paths: Dict[str, Path]) -> None:
    for path in paths.values():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def build_prompt() -> str:
    return PROMPT_EVIDENCE_PACKET


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    return stripped


def parse_json_output(raw: str) -> Any:
    raw = strip_markdown_fence(raw or "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def require_list(value: Any, label: str) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")


def require_dict(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def validate_evidence_packet(obj: Any) -> Dict[str, Any]:
    packet = require_dict(obj, "root")
    allowed_top = {"global_evidence_packet", "extraction_metadata"}
    extra_top = set(packet) - allowed_top
    missing_top = allowed_top - set(packet)
    if extra_top:
        raise ValueError(f"unexpected top-level keys: {sorted(extra_top)}")
    if missing_top:
        raise ValueError(f"missing top-level keys: {sorted(missing_top)}")

    global_packet = require_dict(packet.get("global_evidence_packet"), "global_evidence_packet")
    expected_global = {
        "presentation_and_clinical_findings",
        "diagnostic_evidence",
    }
    if set(global_packet) != expected_global:
        raise ValueError("global_evidence_packet keys do not match required schema")
    require_list(global_packet["presentation_and_clinical_findings"], "global_evidence_packet.presentation_and_clinical_findings")

    diagnostic = require_dict(global_packet["diagnostic_evidence"], "diagnostic_evidence")
    expected_diag = {
        "laboratory",
        "microbiology_or_serology",
        "imaging_findings",
        "functional_tests",
        "pathology_or_histology",
        "genetics_or_molecular",
        "other_tests",
    }
    if set(diagnostic) != expected_diag:
        raise ValueError("diagnostic_evidence keys do not match required schema")
    for key in expected_diag:
        require_list(diagnostic[key], f"diagnostic_evidence.{key}")

    metadata = require_dict(packet.get("extraction_metadata"), "extraction_metadata")
    expected_meta = {
        "source_sections_used",
        "source_sections_excluded",
        "contains_reference_mdt_turns",
        "contains_generated_decisions_and_plan",
        "contains_generated_final_conclusion",
        "contains_treatment_related_information",
        "contains_management_related_information",
        "contains_follow_up_related_information",
        "contains_outcome_related_information",
        "contains_complication_related_information",
        "contains_uncertainty_related_information",
        "contains_specialist_specific_packets",
        "notes",
    }
    if set(metadata) != expected_meta:
        raise ValueError("extraction_metadata keys do not match required schema")
    require_list(metadata["source_sections_used"], "extraction_metadata.source_sections_used")
    require_list(metadata["source_sections_excluded"], "extraction_metadata.source_sections_excluded")
    require_list(metadata["notes"], "extraction_metadata.notes")
    false_flags = [
        "contains_reference_mdt_turns",
        "contains_generated_decisions_and_plan",
        "contains_generated_final_conclusion",
        "contains_treatment_related_information",
        "contains_management_related_information",
        "contains_follow_up_related_information",
        "contains_outcome_related_information",
        "contains_complication_related_information",
        "contains_uncertainty_related_information",
        "contains_specialist_specific_packets",
    ]
    for flag in false_flags:
        if metadata.get(flag) is not False:
            raise ValueError(f"{flag} must be false")
    return packet

def save_packet(path: Path, packet_obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(packet_obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def index_fieldnames() -> List[str]:
    return [
        "doi",
        "journal",
        "publication_year",
        "pdf",
        "pdf_path",
        "source_pdf",
        "filtered_output_pdf",
        "transcript_path",
        "evidence_packet_path",
        "domains",
        "imaging_modalities",
        "other_modalities",
        "total_modalities_n",
        "kept_imaging_ge_2",
        "kept_total_3_4_5",
        "status",
        "error",
        "pdf_sha1",
        "file_size_bytes",
        "mtime",
        "model",
        "created_at",
    ]


def build_index_row(
    row: Dict[str, str],
    *,
    pdf_path: Path,
    transcript_path: Path,
    packet_path: Path,
    status: str,
    model: str,
    error: str = "",
    pdf_sha1: str = "",
) -> Dict[str, Any]:
    try:
        stat = pdf_path.stat() if pdf_path.exists() else None
    except Exception:
        stat = None
    return {
        "doi": row.get("doi", ""),
        "journal": row.get("journal", ""),
        "publication_year": row.get("publication_year", ""),
        "pdf": row.get("pdf", ""),
        "pdf_path": str(pdf_path),
        "source_pdf": row.get("source_pdf", ""),
        "filtered_output_pdf": row.get("output_pdf", ""),
        "transcript_path": str(transcript_path) if transcript_path else "",
        "evidence_packet_path": str(packet_path) if packet_path else "",
        "domains": row.get("domains", ""),
        "imaging_modalities": row.get("imaging_modalities", ""),
        "other_modalities": row.get("other_modalities", ""),
        "total_modalities_n": row.get("total_modalities_n", ""),
        "kept_imaging_ge_2": row.get("kept_imaging_ge_2", ""),
        "kept_total_3_4_5": row.get("kept_total_3_4_5", ""),
        "status": status,
        "error": error,
        "pdf_sha1": pdf_sha1,
        "file_size_bytes": stat.st_size if stat else "",
        "mtime": stat.st_mtime if stat else "",
        "model": model,
        "created_at": now_iso(),
    }


def read_index_rows(index_csv: Path, index_jsonl: Path) -> List[Dict[str, Any]]:
    if index_csv.exists():
        try:
            with index_csv.open("r", newline="", encoding="utf-8-sig") as f:
                return [dict(row) for row in csv.DictReader(f)]
        except Exception:
            pass
    rows: List[Dict[str, Any]] = []
    if index_jsonl.exists():
        with index_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def write_index_files(index_csv: Path, index_jsonl: Path, rows: List[Dict[str, Any]]) -> None:
    fields = index_fieldnames()
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    index_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with index_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    with index_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({key: row.get(key, "") for key in fields}, ensure_ascii=False) + "\n")


def upsert_index_row(index_csv: Path, index_jsonl: Path, row: Dict[str, Any]) -> None:
    doi = str(row.get("doi", "")).strip()
    rows = read_index_rows(index_csv, index_jsonl)
    if doi:
        rows = [existing for existing in rows if str(existing.get("doi", "")).strip() != doi]
    rows.append(row)
    write_index_files(index_csv, index_jsonl, rows)


def load_done_dois(index_csv: Path) -> Set[str]:
    if not index_csv.exists():
        return set()
    done: Set[str] = set()
    try:
        with index_csv.open("r", newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if str(row.get("status", "")).strip() != "ok":
                    continue
                doi = str(row.get("doi", "")).strip()
                packet_path = Path(str(row.get("evidence_packet_path", "")).strip())
                if doi and packet_path.exists():
                    done.add(doi)
    except Exception:
        return set()
    return done


def save_raw_error(raw_error_dir: Path, row: Dict[str, str], raw: str) -> Path:
    doi = row.get("doi") or row.get("pdf") or "unknown"
    path = raw_error_dir / f"{safe_filename(doi)}.evidence_packet.raw.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw or "", encoding="utf-8")
    return path


def get_client() -> Any:
    if OpenAI is None:
        raise RuntimeError("The OpenAI Python SDK is required. Install/upgrade `openai` first.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Export it before running evidence packet generation.")
    if api_key.strip() in {"key_here", "your_key_here", "your_api_key_here", "YOUR_API_KEY"}:
        raise RuntimeError("OPENAI_API_KEY is still a placeholder value.")
    return OpenAI(api_key=api_key)


def upload_pdf_get_file_id(client: Any, pdf_path: Path) -> str:
    with pdf_path.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="user_data")
    return uploaded.id


def extract_response_text(response: Any) -> str:
    if getattr(response, "output_text", None):
        return response.output_text
    output = getattr(response, "output", None)
    if output:
        parts: List[str] = []
        for item in output:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    parts.append(text)
        if parts:
            return "\n".join(parts)
    return str(response)


def call_model_with_pdf(client: Any, file_id: str, prompt: str, model: str) -> str:
    response = client.responses.create(
        model=model,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_file", "file_id": file_id},
                {"type": "input_text", "text": prompt},
            ],
        }],
    )
    return extract_response_text(response).strip()


def generate_for_year(args: argparse.Namespace) -> None:
    target_year = validate_target_year(args.year)
    paths = year_paths(args.dataset_root, target_year)
    ensure_output_dirs(paths)
    rows = load_cases_for_year(args.filtered_index_csv, target_year, args.journal, args.limit)
    done = load_done_dois(paths["index_csv"])

    print("Target publication year:", target_year)
    print("Input index:", args.filtered_index_csv)
    print("Rows selected:", len(rows))
    print("Already done for this year:", len(done))
    print("Evidence packet root:", paths["packet_root"])
    print("Year index CSV:", paths["index_csv"])

    if args.dry_run:
        for row in rows[:20]:
            print(row.get("publication_year"), row.get("journal"), row.get("doi"), choose_pdf_path(row))
        print("Dry run complete; no API calls made.")
        return

    iterator = rows
    if tqdm is not None:
        iterator = tqdm(rows, total=len(rows), desc=f"Evidence packets {target_year}")

    client = get_client()

    for row in iterator:
        doi = str(row.get("doi", "")).strip() or Path(row.get("pdf", "unknown")).stem
        pdf_path = choose_pdf_path(row)
        transcript_path = transcript_path_for_row(row, args.dataset_root, target_year)
        packet_path = evidence_packet_path_for_row(row, args.dataset_root, target_year)

        if doi in done and packet_path.exists() and not args.overwrite:
            continue

        if not pdf_path.exists():
            fail = build_index_row(row, pdf_path=pdf_path, transcript_path=transcript_path, packet_path=packet_path, status="missing_pdf", error="pdf_not_found", model=args.model)
            upsert_index_row(paths["index_csv"], paths["index_jsonl"], fail)
            continue

        try:
            pdf_sha1 = sha1_of_file(pdf_path)
            sha1_err = ""
        except Exception as exc:
            pdf_sha1 = ""
            sha1_err = f"sha1_error: {exc}"

        prompt = build_prompt()
        raw = ""
        last_err: Optional[Exception] = None
        file_id: Optional[str] = None
        for attempt in range(1, args.max_retries + 1):
            try:
                if file_id is None:
                    file_id = upload_pdf_get_file_id(client, pdf_path)
                raw = call_model_with_pdf(client, file_id, prompt, args.model)
                parsed = parse_json_output(raw)
                packet = validate_evidence_packet(parsed)
                save_packet(packet_path, packet)
                ok = build_index_row(row, pdf_path=pdf_path, transcript_path=transcript_path, packet_path=packet_path, status="ok", error=sha1_err, pdf_sha1=pdf_sha1, model=args.model)
                upsert_index_row(paths["index_csv"], paths["index_jsonl"], ok)
                done.add(doi)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * attempt)

        if last_err is not None:
            raw_path = ""
            if raw:
                try:
                    raw_path = str(save_raw_error(paths["raw_error_dir"], row, raw))
                except Exception:
                    raw_path = ""
            error_text = str(last_err)
            if sha1_err:
                error_text = f"{sha1_err} | {error_text}"
            if raw_path:
                error_text = f"{error_text} | raw_output={raw_path}"
            fail = build_index_row(row, pdf_path=pdf_path, transcript_path=transcript_path, packet_path=packet_path, status="error", error=error_text, pdf_sha1=pdf_sha1, model=args.model)
            upsert_index_row(paths["index_csv"], paths["index_jsonl"], fail)

        time.sleep(args.sleep_sec)

    print("Done.")
    print("Year index CSV:", paths["index_csv"])
    print("Year index JSONL:", paths["index_jsonl"])
    print("Evidence packets:", paths["packet_root"])


def main() -> int:
    args = parse_args()
    generate_for_year(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
