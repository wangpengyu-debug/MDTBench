#!/usr/bin/env python3
"""Hierarchical FActScore-style evaluation for MDT documentation.

This script evaluates generated `decisions_and_plan` and `final_conclusion`
sections using a per-case hierarchical knowledge source:

Primary source:
  - original case-report PDF full text
Secondary source:
  - reference case_summary plus the matching reference section
Derived contextual source:
  - reference MDT discussion

It uses GPT-4o-mini as the LLM engine for both atomic claim extraction and
claim attribution. It does not require the original FActScore repository,
MedCPT, FAISS, or a global knowledge source.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = ROOT / "MDTBench_dataset"
DEFAULT_OUTPUTS_ROOT = ROOT / "downstream/summarization/outputs"
DEFAULT_RESULT_ROOT = ROOT / "downstream/summarization/metrics/results/hierarchical_factscore"
DEFAULT_FILTERED_INDEX_CSV = ROOT / "generate/year_filtered_after_2019/index.csv"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_FIELDS = ("decisions_and_plan", "final_conclusion")

ATTRIBUTION_LABELS = [
    "Supported by case report",
    "Supported by reference summary only",
    "Supported by discussion only",
    "Contradicted by case report",
    "Not reported / unsupported",
    "Unverifiable / too vague",
]

SUPPORTED_LABELS = {
    "Supported by case report",
    "Supported by reference summary only",
    "Supported by discussion only",
}

PRIMARY_SUPPORTED_LABELS = {"Supported by case report"}

SYSTEM_JSON_PROMPT = """You are a careful clinical factuality evaluator. Use only the provided text. Return valid JSON only, with no markdown or extra text."""

CLAIM_EXTRACTION_PROMPT = """
Split the generated MDT documentation section into atomic factual claims.

Rules:
- Extract only clinically meaningful factual claims.
- Each claim must be independently verifiable.
- Preserve numerical values, doses, dates, durations, test names, diagnoses, treatments, and outcomes exactly when present.
- Do not add facts not stated in the generated text.
- Do not include purely stylistic statements.
- If the section is empty, return an empty list.

Return exactly this JSON shape:
{
  "atomic_claims": [
    {"claim_id": "C1", "claim": "..."}
  ]
}

Generated section:
{generated_text}
""".strip()

ATTRIBUTION_PROMPT = """
You are evaluating atomic claims from a generated MDT documentation section.

Knowledge source hierarchy:
1. Primary source: case report full text / PDF snippets.
2. Secondary source: reference summary snippets.
3. Derived contextual source: MDT discussion snippets.

For each claim, assign exactly one label:
- Supported by case report
- Supported by reference summary only
- Supported by discussion only
- Contradicted by case report
- Not reported / unsupported
- Unverifiable / too vague

Label rules:
- Use "Supported by case report" if the case-report snippets directly support the claim. Use this even if another source also supports it.
- Use "Contradicted by case report" if the case-report snippets directly contradict the claim.
- Use "Supported by reference summary only" if the claim is not supported by the case-report snippets but is supported by the reference summary snippets.
- Use "Supported by discussion only" if the claim is not supported by the case-report or reference summary snippets but is supported by MDT discussion snippets.
- Use "Not reported / unsupported" if no provided source supports the claim and it is not directly contradicted by the case report.
- Use "Unverifiable / too vague" if the claim is too broad, vague, or non-specific to verify against the evidence.

Evidence rules:
- Quote a short evidence phrase when supported or contradicted.
- Do not use external medical knowledge.
- Do not infer missing details.
- Keep rationales brief.

Return exactly this JSON shape:
{
  "claim_attributions": [
    {
      "claim_id": "C1",
      "claim": "...",
      "label": "Supported by case report",
      "evidence_source": "case_report | reference_summary | discussion | none",
      "evidence_quote": "... or null",
      "rationale": "..."
    }
  ]
}

Claims and retrieved evidence:
{payload}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hierarchical FActScore-style evaluation for MDT summarization outputs.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--filtered-index-csv", type=Path, default=DEFAULT_FILTERED_INDEX_CSV)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fields", default=",".join(DEFAULT_FIELDS))
    parser.add_argument("--year", type=int, default=None, help="Optional publication-year filter.")
    parser.add_argument("--only-model", action="append", default=None, help="Evaluate only this model output directory. Can repeat.")
    parser.add_argument("--max-cases", type=int, default=None, help="Limit unique cases per model output file.")
    parser.add_argument("--max-items", type=int, default=None, help="Limit field-level model-case items overall after filtering.")
    parser.add_argument("--num-shards", type=int, default=1, help="Split selected field-level items into N shards for parallel runs.")
    parser.add_argument("--shard-index", type=int, default=0, help="Zero-based shard index to run when --num-shards is greater than 1.")
    parser.add_argument("--merge-shards", action="store_true", help="Merge shard_*_of_* result directories under --result-root, then exit.")
    parser.add_argument("--max-claims", type=int, default=40, help="Maximum atomic claims per field after extraction.")
    parser.add_argument("--claim-batch-size", type=int, default=8)
    parser.add_argument("--top-k-per-source", type=int, default=5)
    parser.add_argument("--chunk-words", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=60)
    parser.add_argument("--max-pdf-chars", type=int, default=120000)
    parser.add_argument("--max-source-chars", type=int, default=12000, help="Max characters per source before chunking.")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-base-sec", type=float, default=1.5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(level: str, message: str, current_level: str = "INFO") -> None:
    levels = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
    if levels[level] >= levels.get(current_level, 20):
        print(f"{now_iso()} {level} {message}")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = text.replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_") or "unknown"


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    return stripped


def parse_json_text(text: str) -> Any:
    stripped = strip_markdown_fence(text or "")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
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
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_case_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".mdt.json"):
        name = name[: -len(".mdt.json")]
    return name.replace("_", "/", 1) if name.startswith("10.") else name


def format_discussion(discussion: Any) -> str:
    if isinstance(discussion, list):
        lines = []
        for item in discussion:
            if isinstance(item, dict):
                turn_id = item.get("turn_id", "")
                role = item.get("specialty") or item.get("role") or item.get("speaker") or ""
                obs = normalize_text(item.get("observation") or item.get("content") or item.get("utterance") or "")
                interp = normalize_text(item.get("interpretation") or "")
                anchor = normalize_text(item.get("evidence_anchor") or "")
                parts = [f"Turn {turn_id}" if turn_id else "Turn", f"[{role}]" if role else ""]
                body = "; ".join(part for part in [obs, interp, anchor] if part)
                lines.append(" ".join(part for part in parts if part) + ": " + body)
            else:
                lines.append(normalize_text(item))
        return "\n".join(line for line in lines if line.strip())
    return normalize_text(discussion)


def load_references(dataset_root: Path) -> dict[str, dict[str, Any]]:
    transcript_paths = sorted((dataset_root / "transcripts").glob("*/*/*.mdt.json"))
    if not transcript_paths:
        raise FileNotFoundError(f"No transcripts found under {dataset_root / 'transcripts'}")
    refs = {}
    for path in transcript_paths:
        data = read_json(path)
        case_id = normalize_text(data.get("case_id")) or safe_case_id_from_path(path)
        refs[case_id] = {
            "case_id": case_id,
            "publication_year": path.parts[-3],
            "journal": path.parts[-2],
            "transcript_path": str(path),
            "case_summary": normalize_text(data.get("case_summary", "")),
            "discussion": format_discussion(data.get("discussion", [])),
            "decisions_and_plan": normalize_text(data.get("decisions_and_plan", "")),
            "final_conclusion": normalize_text(data.get("final_conclusion", "")),
        }
    return refs


def discover_output_files(outputs_root: Path, only_models: set[str] | None) -> list[Path]:
    files = sorted(p.resolve() for p in outputs_root.glob("*/mdt_summarization_raw_outputs*.jsonl") if "error" not in p.name.lower())
    if only_models:
        files = [p for p in files if p.parent.name in only_models]
    if not files:
        raise FileNotFoundError(f"No summarization output files found under {outputs_root}")
    return files


def extract_candidate_field(row: dict[str, Any], field: str) -> str:
    raw_key = f"raw_{field}"
    raw_value = row.get(raw_key)
    if raw_value is None:
        raw_value = row.get(field)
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


def latest_rows_by_case(output_file: Path) -> dict[str, dict[str, Any]]:
    latest = {}
    for row in read_jsonl(output_file):
        task = normalize_text(row.get("task"))
        if task and task != "mdt_summarization":
            continue
        case_id = normalize_text(row.get("case_id"))
        if not case_id:
            continue
        latest[case_id] = row
    return latest


def load_pdf_index(dataset_root: Path, filtered_index_csv: Path) -> dict[str, dict[str, Any]]:
    index_paths = list((dataset_root / "runs").glob("*/mdt_index.csv"))
    if filtered_index_csv.exists():
        index_paths.append(filtered_index_csv)
    pdf_by_case: dict[str, dict[str, Any]] = {}
    for path in index_paths:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    case_id = normalize_text(row.get("doi"))
                    if not case_id:
                        continue
                    pdf_by_case.setdefault(case_id, dict(row))
        except Exception:
            continue
    return pdf_by_case


def choose_pdf_path(row: dict[str, Any] | None) -> Path | None:
    if not row:
        return None
    for key in ("pdf_path", "filtered_output_pdf", "output_pdf", "source_pdf"):
        value = normalize_text(row.get(key))
        if value:
            path = Path(value)
            if path.exists():
                return path.resolve()
    return None


def extract_pdf_text(pdf_path: Path, cache_path: Path, max_chars: int) -> str:
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="ignore")[:max_chars]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    text = normalize_text(result.stdout)
    cache_path.write_text(text, encoding="utf-8")
    return text[:max_chars]


def chunk_words(text: str, chunk_words_n: int, overlap_words: int) -> list[str]:
    words = normalize_text(text).split()
    if not words:
        return []
    step = max(1, chunk_words_n - overlap_words)
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_words_n]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + chunk_words_n >= len(words):
            break
    return chunks


def tokenize_for_retrieval(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+./%-]*", text.lower())
    stop = {
        "the", "and", "or", "a", "an", "of", "to", "in", "for", "with", "on", "by", "was", "were", "is", "are",
        "that", "this", "from", "as", "at", "it", "he", "she", "his", "her", "patient", "case", "mdt", "team",
        "reported", "noted", "showed", "shows", "had", "has", "have", "be", "been", "which", "while", "after",
    }
    return [t for t in tokens if len(t) > 2 and t not in stop]


def score_chunk(query_tokens: list[str], chunk: str) -> float:
    if not query_tokens:
        return 0.0
    chunk_tokens = tokenize_for_retrieval(chunk)
    if not chunk_tokens:
        return 0.0
    counts = Counter(chunk_tokens)
    overlap = sum(min(2, counts.get(token, 0)) for token in set(query_tokens))
    rare_bonus = sum(1 for token in set(query_tokens) if any(ch.isdigit() for ch in token) and counts.get(token, 0))
    return overlap / math.sqrt(len(chunk_tokens)) + 0.5 * rare_bonus


def retrieve_chunks(claim: str, source_chunks: list[dict[str, str]], top_k: int) -> list[dict[str, str]]:
    query_tokens = tokenize_for_retrieval(claim)
    scored = []
    for chunk in source_chunks:
        score = score_chunk(query_tokens, chunk["text"])
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored and source_chunks:
        scored = [(0.0, source_chunks[0])]
    return [{**chunk, "retrieval_score": round(score, 6)} for score, chunk in scored[:top_k]]


def build_source_chunks(
    *,
    case_id: str,
    ref: dict[str, Any],
    field: str,
    pdf_path: Path | None,
    result_root: Path,
    args: argparse.Namespace,
) -> dict[str, list[dict[str, str]]]:
    pdf_text = ""
    if pdf_path is not None and pdf_path.exists():
        pdf_cache = result_root / "knowledge_sources" / safe_filename(case_id) / "case_report_pdftotext.txt"
        pdf_text = extract_pdf_text(pdf_path, pdf_cache, args.max_pdf_chars)

    reference_summary_parts = [
        "Reference case_summary:\n" + normalize_text(ref.get("case_summary", "")),
        f"Reference {field}:\n" + normalize_text(ref.get(field, "")),
    ]
    reference_summary = "\n\n".join(part for part in reference_summary_parts if part.strip())[: args.max_source_chars]
    discussion = normalize_text(ref.get("discussion", ""))[: args.max_source_chars]

    sources = {
        "case_report": pdf_text,
        "reference_summary": reference_summary,
        "discussion": discussion,
    }
    source_chunks: dict[str, list[dict[str, str]]] = {}
    for source_type, text in sources.items():
        chunks = chunk_words(text, args.chunk_words, args.chunk_overlap)
        source_chunks[source_type] = [
            {"source_type": source_type, "chunk_id": f"{source_type}_{i}", "text": chunk}
            for i, chunk in enumerate(chunks)
        ]
    return source_chunks


def get_openai_client() -> Any:
    if OpenAI is None:
        raise RuntimeError("openai package is required. Install/upgrade openai first.")
    api_key = OPENAI_API_KEY
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key)


def extract_response_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        if isinstance(message, dict):
            return message.get("content") or ""
        return getattr(message, "content", "") or ""
    return str(response)


def call_json(client: Any, *, model: str, user_prompt: str, max_tokens: int, retries: int, retry_base_sec: float) -> dict[str, Any]:
    errors = []
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_JSON_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            raw = extract_response_text(response)
            parsed = parse_json_text(raw)
            if not isinstance(parsed, dict):
                raise ValueError("LLM returned JSON but not an object")
            return parsed
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < retries:
                time.sleep(retry_base_sec * (2 ** (attempt - 1)))
    raise RuntimeError("; ".join(errors))


def extract_atomic_claims(client: Any, text: str, args: argparse.Namespace) -> list[dict[str, str]]:
    prompt = CLAIM_EXTRACTION_PROMPT.replace("{generated_text}", text)
    parsed = call_json(client, model=args.model, user_prompt=prompt, max_tokens=2500, retries=args.max_retries, retry_base_sec=args.retry_base_sec)
    claims_raw = parsed.get("atomic_claims", [])
    claims = []
    if isinstance(claims_raw, list):
        for i, item in enumerate(claims_raw, 1):
            if isinstance(item, dict):
                claim = normalize_text(item.get("claim"))
                claim_id = normalize_text(item.get("claim_id")) or f"C{i}"
            else:
                claim = normalize_text(item)
                claim_id = f"C{i}"
            if claim:
                claims.append({"claim_id": claim_id, "claim": claim})
    return claims[: args.max_claims]


def normalize_label(label: str) -> str:
    label = normalize_text(label)
    if label in ATTRIBUTION_LABELS:
        return label
    label_lower = label.lower()
    for valid in ATTRIBUTION_LABELS:
        if valid.lower() == label_lower:
            return valid
    if "case report" in label_lower and "contrad" in label_lower:
        return "Contradicted by case report"
    if "case report" in label_lower and "support" in label_lower:
        return "Supported by case report"
    if "reference" in label_lower and "support" in label_lower:
        return "Supported by reference summary only"
    if "discussion" in label_lower and "support" in label_lower:
        return "Supported by discussion only"
    if "vague" in label_lower or "unverifiable" in label_lower:
        return "Unverifiable / too vague"
    return "Not reported / unsupported"


def attribute_claims_batch(client: Any, claims: list[dict[str, str]], source_chunks: dict[str, list[dict[str, str]]], args: argparse.Namespace) -> list[dict[str, Any]]:
    payload_claims = []
    for claim in claims:
        evidence = {
            source_type: retrieve_chunks(claim["claim"], chunks, args.top_k_per_source)
            for source_type, chunks in source_chunks.items()
        }
        payload_claims.append({"claim_id": claim["claim_id"], "claim": claim["claim"], "evidence": evidence})
    prompt = ATTRIBUTION_PROMPT.replace("{payload}", json.dumps({"claims": payload_claims}, ensure_ascii=False, indent=2))
    parsed = call_json(client, model=args.model, user_prompt=prompt, max_tokens=4500, retries=args.max_retries, retry_base_sec=args.retry_base_sec)
    rows = []
    raw_rows = parsed.get("claim_attributions", [])
    by_claim = {claim["claim_id"]: claim for claim in claims}
    if isinstance(raw_rows, list):
        for item in raw_rows:
            if not isinstance(item, dict):
                continue
            claim_id = normalize_text(item.get("claim_id"))
            claim_text = normalize_text(item.get("claim")) or normalize_text(by_claim.get(claim_id, {}).get("claim"))
            label = normalize_label(item.get("label", ""))
            rows.append({
                "claim_id": claim_id,
                "claim": claim_text,
                "label": label,
                "evidence_source": normalize_text(item.get("evidence_source")) or "none",
                "evidence_quote": item.get("evidence_quote"),
                "rationale": normalize_text(item.get("rationale")),
            })
    seen = {row["claim_id"] for row in rows}
    for claim in claims:
        if claim["claim_id"] not in seen:
            rows.append({
                "claim_id": claim["claim_id"],
                "claim": claim["claim"],
                "label": "Not reported / unsupported",
                "evidence_source": "none",
                "evidence_quote": None,
                "rationale": "No attribution returned by judge.",
            })
    return rows


def attribute_claims(client: Any, claims: list[dict[str, str]], source_chunks: dict[str, list[dict[str, str]]], args: argparse.Namespace) -> list[dict[str, Any]]:
    attributions = []
    for start in range(0, len(claims), args.claim_batch_size):
        batch = claims[start : start + args.claim_batch_size]
        attributions.extend(attribute_claims_batch(client, batch, source_chunks, args))
    return attributions


def compute_scores(attributions: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(attributions)
    label_counts = Counter(row.get("label") for row in attributions)
    primary_supported = label_counts["Supported by case report"]
    hierarchical_supported = sum(label_counts[label] for label in SUPPORTED_LABELS)
    contradicted = label_counts["Contradicted by case report"]
    unsupported = label_counts["Not reported / unsupported"]
    vague = label_counts["Unverifiable / too vague"]
    return {
        "num_atomic_claims": n,
        "supported_by_case_report": primary_supported,
        "supported_by_reference_summary_only": label_counts["Supported by reference summary only"],
        "supported_by_discussion_only": label_counts["Supported by discussion only"],
        "contradicted_by_case_report": contradicted,
        "not_reported_or_unsupported": unsupported,
        "unverifiable_or_too_vague": vague,
        "primary_factscore": primary_supported / n if n else 0.0,
        "hierarchical_factscore": hierarchical_supported / n if n else 0.0,
        "contradiction_rate": contradicted / n if n else 0.0,
        "unsupported_rate": unsupported / n if n else 0.0,
        "unverifiable_rate": vague / n if n else 0.0,
    }


def build_eval_items(output_file: Path, refs: dict[str, dict[str, Any]], fields: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    latest = latest_rows_by_case(output_file)
    if args.max_cases is not None:
        allowed = set(sorted(latest)[: args.max_cases])
        latest = {case_id: row for case_id, row in latest.items() if case_id in allowed}
    items = []
    for case_id, row in latest.items():
        ref = refs.get(case_id)
        if not ref:
            continue
        year = row.get("publication_year") or ref.get("publication_year")
        if args.year is not None and str(year) != str(args.year):
            continue
        model_name = normalize_text(row.get("model")) or output_file.parent.name
        for field in fields:
            candidate_text = extract_candidate_field(row, field)
            if not candidate_text:
                continue
            items.append({
                "model_output_dir": output_file.parent.name,
                "model_output_file": str(output_file),
                "model_name": model_name,
                "case_id": case_id,
                "publication_year": year,
                "journal": row.get("journal") or ref.get("journal"),
                "field": field,
                "candidate_text": candidate_text,
                "reference_text": ref.get(field, ""),
                "transcript_path": row.get("transcript_path") or ref.get("transcript_path"),
            })
            if args.max_items is not None and len(items) >= args.max_items:
                return items
    return items


def field_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return normalize_text(row.get("model_output_dir")), normalize_text(row.get("case_id")), normalize_text(row.get("field"))


def load_existing_field_results(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {field_key(row): row for row in read_jsonl(path) if normalize_text(row.get("status")) == "ok"}


def atomic_file_for_item(result_root: Path, item: dict[str, Any]) -> Path:
    return result_root / "atomic_by_case" / safe_filename(item["model_output_dir"]) / f"{safe_filename(item['case_id'])}.{safe_filename(item['field'])}.atomic.json"


def evaluate_item(
    *,
    client: Any,
    item: dict[str, Any],
    ref: dict[str, Any],
    pdf_path: Path | None,
    result_root: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_chunks = build_source_chunks(
        case_id=item["case_id"],
        ref=ref,
        field=item["field"],
        pdf_path=pdf_path,
        result_root=result_root,
        args=args,
    )
    claims = extract_atomic_claims(client, item["candidate_text"], args)
    attributions = attribute_claims(client, claims, source_chunks, args) if claims else []
    scores = compute_scores(attributions)
    field_result = {
        "timestamp": now_iso(),
        "status": "ok",
        "metric": "hierarchical_factscore",
        "llm_engine": args.model,
        "model_output_dir": item["model_output_dir"],
        "model_name": item["model_name"],
        "model_output_file": item["model_output_file"],
        "case_id": item["case_id"],
        "publication_year": item.get("publication_year"),
        "journal": item.get("journal"),
        "field": item["field"],
        "transcript_path": item.get("transcript_path"),
        "pdf_path": str(pdf_path) if pdf_path else "",
        **scores,
    }
    atomic_rows = []
    for i, row in enumerate(attributions):
        atomic_rows.append({
            "timestamp": now_iso(),
            "metric": "hierarchical_factscore",
            "llm_engine": args.model,
            "model_output_dir": item["model_output_dir"],
            "model_name": item["model_name"],
            "case_id": item["case_id"],
            "publication_year": item.get("publication_year"),
            "journal": item.get("journal"),
            "field": item["field"],
            "atomic_claim_index": i,
            **row,
        })
    return field_result, atomic_rows



def merge_shard_outputs(result_root: Path) -> None:
    shard_dirs = sorted(path for path in result_root.glob("shard_*_of_*") if path.is_dir())
    if not shard_dirs:
        raise FileNotFoundError(f"No shard result directories found under {result_root}")

    field_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    atomic_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for shard_dir in shard_dirs:
        for row in read_jsonl(shard_dir / "hierarchical_factscore_field_results.jsonl"):
            field_by_key[field_key(row)] = row
        atomic_rows.extend(read_jsonl(shard_dir / "hierarchical_factscore_atomic_results.jsonl"))
        failed_rows.extend(read_jsonl(shard_dir / "hierarchical_factscore_failed_items.jsonl"))

    result_root.mkdir(parents=True, exist_ok=True)
    field_rows = list(field_by_key.values())
    summary_rows = summarize_field_results(field_rows)
    field_results_path = result_root / "hierarchical_factscore_field_results.jsonl"
    atomic_results_path = result_root / "hierarchical_factscore_atomic_results.jsonl"
    failed_path = result_root / "hierarchical_factscore_failed_items.jsonl"
    field_csv_path = result_root / "hierarchical_factscore_field_results.csv"
    summary_csv_path = result_root / "hierarchical_factscore_summary.csv"

    write_jsonl(field_results_path, field_rows)
    write_jsonl(atomic_results_path, atomic_rows)
    write_jsonl(failed_path, failed_rows)
    write_csv(field_csv_path, field_rows)
    write_csv(summary_csv_path, summary_rows)
    write_json(result_root / "hierarchical_factscore_summary.json", {
        "timestamp": now_iso(),
        "metric": "hierarchical_factscore",
        "merge_source_dirs": [str(path) for path in shard_dirs],
        "num_field_results": len(field_rows),
        "num_atomic_results": len(atomic_rows),
        "num_failed_items": len(failed_rows),
        "field_results_jsonl": str(field_results_path),
        "field_results_csv": str(field_csv_path),
        "atomic_results_jsonl": str(atomic_results_path),
        "summary_csv": str(summary_csv_path),
        "summary": summary_rows,
    })
    print(f"Merged {len(shard_dirs)} shard directories.")
    print("Field results:", field_results_path)
    print("Summary:", summary_csv_path)


def summarize_field_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        if normalize_text(row.get("status")) != "ok":
            continue
        groups[(row.get("model_output_dir"), row.get("model_name"), row.get("field"))].append(row)
    summary = []
    for (model_output_dir, model_name, field), group in sorted(groups.items()):
        metrics = ["primary_factscore", "hierarchical_factscore", "contradiction_rate", "unsupported_rate", "unverifiable_rate"]
        out = {
            "model_output_dir": model_output_dir,
            "model_name": model_name,
            "field": field,
            "n": len(group),
            "num_atomic_claims_sum": sum(int(row.get("num_atomic_claims", 0) or 0) for row in group),
        }
        for metric in metrics:
            values = [float(row.get(metric, 0.0) or 0.0) for row in group]
            out[f"{metric}_mean"] = sum(values) / len(values) if values else 0.0
            out[f"{metric}_median"] = statistics.median(values) if values else 0.0
            out[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        for count_key in [
            "supported_by_case_report",
            "supported_by_reference_summary_only",
            "supported_by_discussion_only",
            "contradicted_by_case_report",
            "not_reported_or_unsupported",
            "unverifiable_or_too_vague",
        ]:
            out[f"{count_key}_sum"] = sum(int(row.get(count_key, 0) or 0) for row in group)
        summary.append(out)
    return summary


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    if args.merge_shards:
        merge_shard_outputs(args.result_root)
        return 0

    fields = [field.strip() for field in args.fields.split(",") if field.strip()]
    unsupported_fields = sorted(set(fields) - set(DEFAULT_FIELDS))
    if unsupported_fields:
        raise ValueError(f"Unsupported fields: {unsupported_fields}")

    result_root = args.result_root
    if args.num_shards > 1:
        result_root = result_root / f"shard_{args.shard_index:03d}_of_{args.num_shards:03d}"
    result_root.mkdir(parents=True, exist_ok=True)
    field_results_path = result_root / "hierarchical_factscore_field_results.jsonl"
    atomic_results_path = result_root / "hierarchical_factscore_atomic_results.jsonl"
    failed_path = result_root / "hierarchical_factscore_failed_items.jsonl"
    summary_csv_path = result_root / "hierarchical_factscore_summary.csv"
    field_csv_path = result_root / "hierarchical_factscore_field_results.csv"

    refs = load_references(args.dataset_root)
    pdf_index = load_pdf_index(args.dataset_root, args.filtered_index_csv)
    only_models = set(args.only_model) if args.only_model else None
    output_files = discover_output_files(args.outputs_root, only_models)

    all_items = []
    for output_file in output_files:
        all_items.extend(build_eval_items(output_file, refs, fields, args))
        if args.max_items is not None and len(all_items) >= args.max_items:
            all_items = all_items[: args.max_items]
            break

    unsharded_item_count = len(all_items)
    if args.num_shards > 1:
        all_items = [item for idx, item in enumerate(all_items) if idx % args.num_shards == args.shard_index]

    print(f"References loaded: {len(refs)}")
    print(f"PDF index rows: {len(pdf_index)}")
    print(f"Model output files: {len(output_files)}")
    print(f"Field-level items selected before sharding: {unsharded_item_count}")
    if args.num_shards > 1:
        print(f"Shard: {args.shard_index}/{args.num_shards} | field-level items in shard: {len(all_items)}")
    else:
        print(f"Field-level items selected: {len(all_items)}")
    print(f"Result root: {result_root}")

    if args.dry_run:
        for item in all_items[:20]:
            pdf_path = choose_pdf_path(pdf_index.get(item["case_id"]))
            print(item["model_output_dir"], item["case_id"], item["field"], pdf_path)
        print("Dry run complete; no API calls made.")
        return 0

    client = get_openai_client()
    existing = {} if args.overwrite else load_existing_field_results(field_results_path)
    field_results_by_key = {} if args.overwrite else dict(existing)

    # Rebuild the failure log for each run so resolved errors from earlier runs
    # do not keep appearing in the final summary. Completed field results are
    # still preserved unless --overwrite is used.
    paths_to_clear = [failed_path]
    if args.overwrite:
        paths_to_clear.extend([field_results_path, atomic_results_path, field_csv_path, summary_csv_path])
    for path in paths_to_clear:
        if path.exists():
            path.unlink()

    iterator: Iterable[dict[str, Any]] = all_items
    if tqdm is not None:
        iterator = tqdm(all_items, total=len(all_items), desc="Hierarchical FActScore")

    for item in iterator:
        key = field_key(item)
        if key in existing and not args.overwrite:
            continue
        ref = refs.get(item["case_id"])
        if not ref:
            append_jsonl(failed_path, {**item, "timestamp": now_iso(), "status": "missing_reference", "error": "reference transcript not found"})
            continue
        pdf_path = choose_pdf_path(pdf_index.get(item["case_id"]))
        if pdf_path is None or not pdf_path.exists():
            append_jsonl(failed_path, {**item, "timestamp": now_iso(), "status": "missing_pdf", "error": "case report PDF not found"})
            continue
        try:
            field_result, atomic_rows = evaluate_item(client=client, item=item, ref=ref, pdf_path=pdf_path, result_root=result_root, args=args)
            atomic_file = atomic_file_for_item(result_root, item)
            write_json(atomic_file, {"field_result": field_result, "atomic_results": atomic_rows})
            field_result["atomic_results_path"] = str(atomic_file)
            field_results_by_key[key] = field_result
            for atomic_row in atomic_rows:
                append_jsonl(atomic_results_path, {**atomic_row, "atomic_results_path": str(atomic_file)})
            write_jsonl(field_results_path, list(field_results_by_key.values()))
            write_csv(field_csv_path, list(field_results_by_key.values()))
            summary_rows = summarize_field_results(list(field_results_by_key.values()))
            write_csv(summary_csv_path, summary_rows)
        except Exception as exc:
            append_jsonl(failed_path, {**item, "timestamp": now_iso(), "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            continue

    final_rows = list(field_results_by_key.values())
    write_jsonl(field_results_path, final_rows)
    write_csv(field_csv_path, final_rows)
    summary_rows = summarize_field_results(final_rows)
    write_csv(summary_csv_path, summary_rows)
    write_json(result_root / "hierarchical_factscore_summary.json", {
        "timestamp": now_iso(),
        "metric": "hierarchical_factscore",
        "llm_engine": args.model,
        "fields": fields,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "num_field_results": len(final_rows),
        "num_failed_items": len(read_jsonl(failed_path)),
        "field_results_jsonl": str(field_results_path),
        "field_results_csv": str(field_csv_path),
        "atomic_results_jsonl": str(atomic_results_path),
        "summary_csv": str(summary_csv_path),
        "summary": summary_rows,
    })
    print("Done.")
    print("Field results:", field_results_path)
    print("Summary:", summary_csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
