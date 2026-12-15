#!/usr/bin/env python3
"""Compute entity-level F1 for MDT summarization outputs with scispaCy.

This script is a local, no-OpenAI alternative to the MedGraph-F1 notebook.
It extracts biomedical entity mentions from the reference and generated
`decisions_and_plan` / `final_conclusion` fields, then computes exact-match
entity precision, recall, and F1.

The metric here is surface-form entity F1 by default. It does not perform
PrimeKG linking, semantic disambiguation, or LLM-based entity cleanup.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "downstream/summarization/outputs"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "downstream/summarization/metrics/results/scispacy_entity_f1"
DEFAULT_FIELDS = ("decisions_and_plan", "final_conclusion")

# Use several scispaCy models if available. The broad scientific model captures
# many biomedical mentions; the domain-specific NER models add disease, chemical,
# gene/protein, cell, anatomy, and organism-style labels when installed.
DEFAULT_SPACY_MODELS = (
    "en_core_sci_scibert",
    "en_core_sci_lg",
    "en_core_sci_md",
    "en_core_sci_sm",
    "en_ner_bc5cdr_md",
    "en_ner_bionlp13cg_md",
    "en_ner_jnlpba_md",
    "en_ner_craft_md",
)

GENERIC_ENTITY_STOPLIST = {
    "case",
    "cases",
    "patient",
    "patients",
    "figure",
    "fig",
    "table",
    "image",
    "images",
    "panel",
    "panels",
    "finding",
    "findings",
    "result",
    "results",
    "diagnosis",
    "diagnoses",
    "management",
    "plan",
    "follow up",
    "follow-up",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run scispaCy entity F1 for MDTBench summarization outputs."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument(
        "--spacy-models",
        default=",".join(DEFAULT_SPACY_MODELS),
        help="Comma-separated spaCy/scispaCy model names or paths. Installed models are unioned.",
    )
    parser.add_argument(
        "--fields",
        default=",".join(DEFAULT_FIELDS),
        help="Comma-separated fields to evaluate. Default: decisions_and_plan,final_conclusion.",
    )
    parser.add_argument(
        "--match-mode",
        choices=["text", "text_label"],
        default="text",
        help="Entity matching key. `text` ignores model-specific labels; `text_label` includes them.",
    )
    parser.add_argument(
        "--include-noun-chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also include noun chunks from models that provide a parser. Default: true.",
    )
    parser.add_argument(
        "--drop-generic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop a small stoplist of generic entities such as patient/case/figure. Default: false.",
    )
    parser.add_argument("--max-span-words", type=int, default=12)
    parser.add_argument("--max-text-chars", type=int, default=200000)
    parser.add_argument("--only-model", action="append", default=None, help="Evaluate only this output directory name. Can repeat.")
    parser.add_argument("--max-cases", type=int, default=None, help="Limit unique cases per output file.")
    parser.add_argument("--max-records", type=int, default=None, help="Limit field-level rows per output file.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute rows already present in per-model outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs and planned row counts without loading scispaCy.")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Skipping malformed JSONL line %s:%d: %s", path, line_number, exc)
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
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
    stripped = strip_markdown_fence(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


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


def load_references(dataset_root: Path) -> dict[str, dict[str, Any]]:
    transcript_root = dataset_root / "transcripts"
    transcript_paths = sorted(transcript_root.glob("*/*/*.mdt.json"))
    if not transcript_paths:
        raise FileNotFoundError(f"No transcript JSON files found under {transcript_root}")
    references: dict[str, dict[str, Any]] = {}
    for path in transcript_paths:
        data = read_json(path)
        case_id = normalize_text(data.get("case_id")) or safe_case_id_from_path(path)
        references[case_id] = {
            "case_id": case_id,
            "publication_year": path.parts[-3],
            "journal": path.parts[-2],
            "transcript_path": str(path),
            "decisions_and_plan": normalize_text(data.get("decisions_and_plan", "")),
            "final_conclusion": normalize_text(data.get("final_conclusion", "")),
        }
    return references


def discover_output_files(outputs_root: Path, only_models: set[str] | None) -> list[Path]:
    files = sorted(
        path.resolve()
        for path in outputs_root.glob("*/mdt_summarization_raw_outputs*.jsonl")
        if "error" not in path.name.lower()
    )
    if only_models:
        files = [path for path in files if path.parent.name in only_models]
    if not files:
        raise FileNotFoundError(f"No summarization output JSONL files found under {outputs_root}")
    return files


def latest_rows_by_case(output_file: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(output_file):
        task = normalize_text(row.get("task"))
        if task and task != "mdt_summarization":
            continue
        case_id = normalize_text(row.get("case_id"))
        if not case_id:
            continue
        latest[case_id] = row
    return latest


def make_output_suffix(output_file: Path) -> str:
    default_stem = "mdt_summarization_raw_outputs"
    if output_file.stem == default_stem:
        return ""
    suffix = output_file.stem.replace(default_stem, "").strip("_")
    return f"_{suffix}" if suffix else ""


def normalize_entity_text(text: Any) -> str:
    value = normalize_text(text)
    value = re.sub(r"<\s*figure[^>]*>", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"\bfig(?:ure)?\.?\s*[0-9]+[a-z]?(?:[-\u2013][a-z])?\b", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"^[^\w]+|[^\w]+$", "", value)
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def is_keepable_entity(entity_text: str, max_span_words: int, drop_generic: bool) -> bool:
    if not entity_text:
        return False
    if drop_generic and entity_text in GENERIC_ENTITY_STOPLIST:
        return False
    if len(entity_text) < 2:
        return False
    if len(entity_text.split()) > max_span_words:
        return False
    if re.fullmatch(r"[\d\W_]+", entity_text):
        return False
    if re.fullmatch(r"(?:[a-z]\s*){1,2}", entity_text):
        return False
    return True


class ScispaCyEntityExtractor:
    def __init__(
        self,
        model_names: list[str],
        include_noun_chunks: bool,
        match_mode: str,
        max_span_words: int,
        max_text_chars: int,
        drop_generic: bool,
    ) -> None:
        try:
            import spacy  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "spaCy/scispaCy could not be imported because a dependency is missing: "
                f"{type(exc).__name__}: {exc}. Install spaCy, scispaCy, and at least one "
                "scispaCy model, then rerun this script. Example: install a model such as "
                "en_core_sci_scibert and pass --spacy-models en_core_sci_scibert."
            ) from exc

        self.include_noun_chunks = include_noun_chunks
        self.match_mode = match_mode
        self.max_span_words = max_span_words
        self.max_text_chars = max_text_chars
        self.drop_generic = drop_generic
        self.models: list[tuple[str, Any]] = []
        load_errors: dict[str, str] = {}

        import spacy

        for model_name in model_names:
            if not model_name:
                continue
            try:
                nlp = spacy.load(model_name)
                nlp.max_length = max(nlp.max_length, max_text_chars + 1000)
                self.models.append((model_name, nlp))
                logging.info("Loaded spaCy model: %s", model_name)
            except Exception as exc:
                load_errors[model_name] = f"{type(exc).__name__}: {exc}"
                logging.warning("Could not load spaCy model %s: %s", model_name, exc)

        if not self.models:
            tried = ", ".join(model_names)
            details = json.dumps(load_errors, ensure_ascii=False, indent=2)
            raise RuntimeError(
                f"No spaCy/scispaCy models could be loaded. Tried: {tried}\n"
                f"Load errors:\n{details}\n"
                "Install one or more scispaCy model packages, or pass local model paths with --spacy-models."
            )

    @property
    def loaded_model_names(self) -> list[str]:
        return [name for name, _ in self.models]

    def _key(self, text: str, label: str) -> tuple[str, str] | str:
        if self.match_mode == "text_label":
            return (text, label.lower().strip() or "entity")
        return text

    def extract(self, text: str) -> dict[str, Any]:
        text = normalize_text(text)
        if not text:
            return {"entity_set": set(), "entities": []}
        text = text[: self.max_text_chars]

        by_key: dict[Any, dict[str, Any]] = {}
        for model_name, nlp in self.models:
            doc = nlp(text)
            spans = []
            for ent in doc.ents:
                spans.append(("ner", ent.text, ent.label_, ent.start_char, ent.end_char))
            if self.include_noun_chunks:
                try:
                    for chunk in doc.noun_chunks:
                        spans.append(("noun_chunk", chunk.text, "NOUN_CHUNK", chunk.start_char, chunk.end_char))
                except Exception:
                    pass

            for source, span_text, label, start_char, end_char in spans:
                normalized = normalize_entity_text(span_text)
                if not is_keepable_entity(normalized, self.max_span_words, self.drop_generic):
                    continue
                key = self._key(normalized, label)
                existing = by_key.get(key)
                record = {
                    "text": normalized,
                    "label": label or "ENTITY",
                    "source": source,
                    "model": model_name,
                    "start_char": int(start_char),
                    "end_char": int(end_char),
                    "surface": normalize_text(span_text),
                }
                if existing is None:
                    by_key[key] = record
                else:
                    existing.setdefault("sources", [])
                    existing["sources"].append(
                        {"source": source, "model": model_name, "label": label or "ENTITY"}
                    )

        entity_set = set(by_key.keys())
        entities = sorted(by_key.values(), key=lambda item: (item["text"], item["label"], item["model"]))
        return {"entity_set": entity_set, "entities": entities}


def entity_key_to_jsonable(value: Any) -> dict[str, str]:
    if isinstance(value, tuple):
        return {"text": str(value[0]), "label": str(value[1])}
    return {"text": str(value)}


def entity_set_to_json(entity_set: set[Any]) -> str:
    records = [entity_key_to_jsonable(value) for value in sorted(entity_set, key=str)]
    return json.dumps(records, ensure_ascii=False)


def compute_entity_f1(reference_entities: set[Any], hypothesis_entities: set[Any]) -> dict[str, Any]:
    tp_items = reference_entities & hypothesis_entities
    fp_items = hypothesis_entities - reference_entities
    fn_items = reference_entities - hypothesis_entities
    tp = len(tp_items)
    fp = len(fp_items)
    fn = len(fn_items)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp_items": tp_items,
        "fp_items": fp_items,
        "fn_items": fn_items,
    }


def build_eval_items(
    output_file: Path,
    references: dict[str, dict[str, Any]],
    fields: list[str],
    max_cases: int | None,
    max_records: int | None,
) -> list[dict[str, Any]]:
    rows_by_case = latest_rows_by_case(output_file)
    if max_cases is not None:
        allowed = set(sorted(rows_by_case.keys())[:max_cases])
        rows_by_case = {case_id: row for case_id, row in rows_by_case.items() if case_id in allowed}

    items: list[dict[str, Any]] = []
    missing_reference = 0
    for case_id, row in rows_by_case.items():
        reference = references.get(case_id)
        if reference is None:
            missing_reference += 1
            continue
        model_name = normalize_text(row.get("model")) or output_file.parent.name
        for field in fields:
            ref_text = normalize_text(reference.get(field, ""))
            hyp_text = extract_candidate_field(row, field)
            if not ref_text and not hyp_text:
                continue
            items.append(
                {
                    "model_name": model_name,
                    "model_output_dir": output_file.parent.name,
                    "model_output_file": str(output_file),
                    "case_id": case_id,
                    "publication_year": row.get("publication_year") or reference.get("publication_year"),
                    "journal": row.get("journal") or reference.get("journal"),
                    "transcript_path": row.get("transcript_path") or reference.get("transcript_path"),
                    "field": field,
                    "reference_text": ref_text,
                    "hypothesis_text": hyp_text,
                }
            )
            if max_records is not None and len(items) >= max_records:
                break
        if max_records is not None and len(items) >= max_records:
            break

    if missing_reference:
        logging.warning("%s: skipped %d rows without matching reference transcript", output_file, missing_reference)
    return items


def load_existing_results(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def result_key(row: dict[str, Any]) -> tuple[str, str]:
    return normalize_text(row.get("case_id")), normalize_text(row.get("field"))


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                normalize_text(row.get("model_output_dir")),
                normalize_text(row.get("model_name")),
                normalize_text(row.get("model_output_file")),
                normalize_text(row.get("field")),
            )
        ].append(row)

    summary: list[dict[str, Any]] = []
    for (model_output_dir, model_name, model_output_file, field), group in sorted(groups.items()):
        n = len(group)
        metric_values = {
            metric: [float(row.get(metric, 0.0) or 0.0) for row in group]
            for metric in ["precision", "recall", "f1"]
        }
        sum_tp = sum(int(float(row.get("tp", 0) or 0)) for row in group)
        sum_fp = sum(int(float(row.get("fp", 0) or 0)) for row in group)
        sum_fn = sum(int(float(row.get("fn", 0) or 0)) for row in group)
        micro_precision = sum_tp / (sum_tp + sum_fp) if (sum_tp + sum_fp) else 0.0
        micro_recall = sum_tp / (sum_tp + sum_fn) if (sum_tp + sum_fn) else 0.0
        micro_f1 = (
            2 * micro_precision * micro_recall / (micro_precision + micro_recall)
            if (micro_precision + micro_recall)
            else 0.0
        )
        item = {
            "model_output_dir": model_output_dir,
            "model_name": model_name,
            "model_output_file": model_output_file,
            "field": field,
            "n": n,
            "macro_precision_mean": statistics.mean(metric_values["precision"]) if n else 0.0,
            "macro_recall_mean": statistics.mean(metric_values["recall"]) if n else 0.0,
            "macro_f1_mean": statistics.mean(metric_values["f1"]) if n else 0.0,
            "macro_f1_std": statistics.stdev(metric_values["f1"]) if n > 1 else 0.0,
            "macro_f1_median": statistics.median(metric_values["f1"]) if n else 0.0,
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": micro_f1,
            "tp_sum": sum_tp,
            "fp_sum": sum_fp,
            "fn_sum": sum_fn,
            "ref_entity_count_mean": statistics.mean(float(row.get("ref_entity_count", 0) or 0) for row in group),
            "hyp_entity_count_mean": statistics.mean(float(row.get("hyp_entity_count", 0) or 0) for row in group),
        }
        summary.append(item)
    return summary


def evaluate_output_file(
    output_file: Path,
    references: dict[str, dict[str, Any]],
    extractor: ScispaCyEntityExtractor,
    fields: list[str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_suffix = make_output_suffix(output_file)
    metric_dir = output_file.parent / "scispacy_entity_f1_eval"
    csv_path = metric_dir / f"scispacy_entity_f1{output_suffix}_per_sample.csv"
    jsonl_path = metric_dir / f"scispacy_entity_f1{output_suffix}_per_sample.jsonl"
    full_jsonl_path = metric_dir / f"scispacy_entity_f1{output_suffix}_per_sample_full.jsonl"
    summary_csv_path = metric_dir / f"scispacy_entity_f1{output_suffix}_summary.csv"
    summary_json_path = metric_dir / f"scispacy_entity_f1{output_suffix}_summary.json"

    items = build_eval_items(output_file, references, fields, args.max_cases, args.max_records)
    logging.info("%s: %d field-level rows to evaluate", output_file, len(items))

    if args.overwrite:
        for path in [csv_path, jsonl_path, full_jsonl_path, summary_csv_path, summary_json_path]:
            if path.exists():
                path.unlink()

    existing_rows = [] if args.overwrite else load_existing_results(csv_path)
    existing_by_key = {result_key(row): row for row in existing_rows}
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = dict(existing_by_key)

    text_cache: dict[tuple[str, str], dict[str, Any]] = {}
    computed = 0
    skipped = 0

    for item in items:
        key = result_key(item)
        if key in existing_by_key and not args.overwrite:
            skipped += 1
            continue

        ref_cache_key = ("ref", item["field"], item["reference_text"])
        hyp_cache_key = ("hyp", item["field"], item["hypothesis_text"])
        if ref_cache_key not in text_cache:
            text_cache[ref_cache_key] = extractor.extract(item["reference_text"])
        if hyp_cache_key not in text_cache:
            text_cache[hyp_cache_key] = extractor.extract(item["hypothesis_text"])

        ref = text_cache[ref_cache_key]
        hyp = text_cache[hyp_cache_key]
        scores = compute_entity_f1(ref["entity_set"], hyp["entity_set"])

        result = {
            "timestamp": timestamp_utc(),
            "metric": "scispacy_entity_f1",
            "entity_backend": "scispacy",
            "spacy_models": "|".join(extractor.loaded_model_names),
            "match_mode": args.match_mode,
            "include_noun_chunks": bool(args.include_noun_chunks),
            "drop_generic": bool(args.drop_generic),
            "model_output_dir": item["model_output_dir"],
            "model_name": item["model_name"],
            "model_output_file": item["model_output_file"],
            "case_id": item["case_id"],
            "publication_year": item["publication_year"],
            "journal": item["journal"],
            "transcript_path": item["transcript_path"],
            "field": item["field"],
            "tp": scores["tp"],
            "fp": scores["fp"],
            "fn": scores["fn"],
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1"],
            "ref_entity_count": len(ref["entity_set"]),
            "hyp_entity_count": len(hyp["entity_set"]),
            "ref_raw_entity_count": len(ref["entities"]),
            "hyp_raw_entity_count": len(hyp["entities"]),
            "tp_entities_json": entity_set_to_json(scores["tp_items"]),
            "fp_entities_json": entity_set_to_json(scores["fp_items"]),
            "fn_entities_json": entity_set_to_json(scores["fn_items"]),
            "ref_entities_json": entity_set_to_json(ref["entity_set"]),
            "hyp_entities_json": entity_set_to_json(hyp["entity_set"]),
        }
        full_result = {
            **result,
            "reference_text": item["reference_text"],
            "hypothesis_text": item["hypothesis_text"],
            "ref_raw_entities": ref["entities"],
            "hyp_raw_entities": hyp["entities"],
        }

        rows_by_key[key] = result
        append_jsonl(jsonl_path, result)
        append_jsonl(full_jsonl_path, full_result)
        computed += 1

        if computed % 25 == 0:
            write_csv(csv_path, list(rows_by_key.values()))

    rows = list(rows_by_key.values())
    write_csv(csv_path, rows)
    # Keep JSONL compact and deduplicated even after overwrite/reruns.
    write_jsonl(jsonl_path, rows)
    summary = summarize_rows(rows)
    write_csv(summary_csv_path, summary)
    write_json(summary_json_path, {
        "timestamp": timestamp_utc(),
        "metric": "scispacy_entity_f1",
        "output_file": str(output_file),
        "spacy_models": extractor.loaded_model_names,
        "match_mode": args.match_mode,
        "include_noun_chunks": bool(args.include_noun_chunks),
        "drop_generic": bool(args.drop_generic),
        "computed_rows_this_run": computed,
        "skipped_existing_rows": skipped,
        "summary": summary,
    })

    logging.info("Saved per-sample CSV: %s", csv_path)
    logging.info("Saved summary CSV: %s", summary_csv_path)
    return rows, summary


def write_aggregate_outputs(result_root: Path, all_rows: list[dict[str, Any]], all_summary: list[dict[str, Any]]) -> None:
    result_root.mkdir(parents=True, exist_ok=True)
    all_csv = result_root / "scispacy_entity_f1_all_models_per_sample.csv"
    all_jsonl = result_root / "scispacy_entity_f1_all_models_per_sample.jsonl"
    summary_csv = result_root / "scispacy_entity_f1_all_models_summary.csv"
    summary_json = result_root / "scispacy_entity_f1_all_models_summary.json"
    write_csv(all_csv, all_rows)
    write_jsonl(all_jsonl, all_rows)
    write_csv(summary_csv, all_summary)
    write_json(summary_json, {
        "timestamp": timestamp_utc(),
        "metric": "scispacy_entity_f1",
        "per_sample_csv": str(all_csv),
        "per_sample_jsonl": str(all_jsonl),
        "summary_csv": str(summary_csv),
        "summary": all_summary,
    })
    logging.info("Saved aggregate per-sample CSV: %s", all_csv)
    logging.info("Saved aggregate summary CSV: %s", summary_csv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    fields = [field.strip() for field in args.fields.split(",") if field.strip()]
    invalid_fields = sorted(set(fields) - set(DEFAULT_FIELDS))
    if invalid_fields:
        raise ValueError(f"Unsupported fields: {invalid_fields}. Supported: {list(DEFAULT_FIELDS)}")

    only_models = set(args.only_model) if args.only_model else None
    references = load_references(args.dataset_root)
    output_files = discover_output_files(args.outputs_root, only_models)
    logging.info("Loaded %d reference transcripts", len(references))
    logging.info("Found %d model output files", len(output_files))

    planned = []
    for output_file in output_files:
        items = build_eval_items(output_file, references, fields, args.max_cases, args.max_records)
        planned.append({
            "model_output_dir": output_file.parent.name,
            "output_file": str(output_file),
            "field_level_rows": len(items),
            "cases": len({item["case_id"] for item in items}),
        })
    for item in planned:
        logging.info(
            "Plan: %-35s rows=%s cases=%s file=%s",
            item["model_output_dir"],
            item["field_level_rows"],
            item["cases"],
            item["output_file"],
        )
    if args.dry_run:
        write_json(args.result_root / "scispacy_entity_f1_dry_run_plan.json", {
            "timestamp": timestamp_utc(),
            "references": len(references),
            "fields": fields,
            "planned_outputs": planned,
        })
        logging.info("Dry run complete. No scispaCy model was loaded.")
        return

    model_names = [name.strip() for name in args.spacy_models.split(",") if name.strip()]
    extractor = ScispaCyEntityExtractor(
        model_names=model_names,
        include_noun_chunks=args.include_noun_chunks,
        match_mode=args.match_mode,
        max_span_words=args.max_span_words,
        max_text_chars=args.max_text_chars,
        drop_generic=args.drop_generic,
    )

    all_rows: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    for output_file in output_files:
        rows, summary = evaluate_output_file(output_file, references, extractor, fields, args)
        all_rows.extend(rows)
        all_summary.extend(summary)
        write_aggregate_outputs(args.result_root, all_rows, all_summary)

    write_aggregate_outputs(args.result_root, all_rows, all_summary)


if __name__ == "__main__":
    main()
