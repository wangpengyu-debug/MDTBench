#!/usr/bin/env python3
"""Run MDTBench role-specific contribution generation with GPT-5.5.

Experiment design:
- Only the top-ranked canonical specialist roles are evaluated (top 10 by default).
- Each `(case_id, specialist)` is one multi-turn Responses API conversation.
- Ready conversations are submitted through the OpenAI Batch API in sequential
  waves because later specialist turns depend on earlier generated responses.
- The first request places the case summary, full evidence packet, and images in
  an exact per-case prefix shared across specialists, followed by the assigned
  role, its responsibilities, and transcript turns before the target turn.
- Later batch waves use `previous_response_id` and include only new intervening turns.
- A stable opaque per-case prompt cache key improves reuse of the shared prefix.
- Reference target turns are excluded from model input and stored separately.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import mimetypes
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = ROOT / "MDTBench_dataset"
DEFAULT_INDEX_JSONL = ROOT / "MDTBench_dataset/runs/2025/mdt_index.jsonl"
DEFAULT_IMAGE_ROOT = ROOT / "MDTBench_dataset/extracted_images"
DEFAULT_IMAGE_INDEX_JSONL = ROOT / "MDTBench_dataset/runs/2025/pdf_image_extraction_index.jsonl"
DEFAULT_EVIDENCE_ROOT = ROOT / "MDTBench_dataset/evidence_packet_outputs/evidence_packets"
DEFAULT_OUTPUT_DIR = ROOT / "downstream/Role-specific/outputs/gpt55_r4_top10"
DEFAULT_MODEL = "gpt-5.5"
DEFAULT_TOP_N_SPECIALISTS = 10

PROMPT_VERSION = "r4_top10_cached_v2"
GENERATION_MODE = "r4_responses_multiturn_top10_cached_natural_v2"

ROLE_SYSTEM_PROMPT = """
You are an expert clinical multidisciplinary team (MDT) participant.
Act only as the assigned specialist and produce that specialist's next spoken
MDT contribution. Use clinical expertise to interpret the supplied evidence, but
do not use hidden references or invent case-specific facts, results, treatments,
outcomes, or history. Distinguish evidence from interpretation or recommendation.
Return one concise natural-language paragraph, normally no more than 120 words.
Do not return JSON, markdown, bullets, speaker labels, IDs, or other metadata.
""".strip()

ROLE_SCOPE_BY_SPECIALIST = {
    "Radiology": "Radiology: speaks only about imaging modality, image quality, limitations, imaging findings, and imaging-based differentials. Radiology does not choose antimicrobial, chemotherapy, or operative treatment and does not claim microbiology or pathology results.",
    "Interventional Radiology": "Interventional Radiology: speaks about image-guided procedural feasibility, access route, procedural risks, drainage/embolization/biopsy planning, and imaging follow-up. It does not make pathology claims or choose non-procedural medical regimens.",
    "Interventional Neuroradiology": "Interventional Neuroradiology: speaks about neurovascular imaging, endovascular feasibility, access, procedural risks, and imaging-based neurointerventional planning. It does not replace Neurology or Neurosurgery for non-procedural management.",
    "Neuroradiology": "Neuroradiology: speaks about neuroimaging modality, image quality, lesion localization, imaging findings, and neuroimaging differentials. It does not claim pathology, microbiology, or prescribe treatment.",
    "Nuclear Medicine": "Nuclear Medicine: speaks only about PET, PET-CT, SPECT, bone scan, tracer uptake patterns, acquisition limitations, and molecular-imaging staging implications. It does not claim histology or prescribe drugs.",
    "Pathology": "Pathology: speaks only about histology, cytology, biopsy adequacy, immunohistochemistry, molecular pathology, margins, grade, diagnostic limitations, and specimen interpretation. Pathology does not interpret imaging beyond source-stated correlations.",
    "Microbiology": "Microbiology: speaks about cultures, organisms, susceptibility, serology, molecular microbiology, contamination versus true infection, and specimen limitations. It does not interpret imaging or make non-infectious diagnoses.",
    "Infectious Diseases": "Infectious Diseases: speaks about infectious differential, cultures, serology, AFB/fungal/viral testing, antimicrobial choice if source-supported, prophylaxis, infection control, and vaccination strategy if discussed. It avoids non-infectious mechanism speculation unless explicitly supported.",
    "Pharmacy": "Pharmacy: speaks about medication choice support, dosing logic if stated, interactions, toxicity monitoring, renal/hepatic considerations, infusion practicality, and adherence feasibility. Pharmacy does not interpret imaging or establish diagnoses alone.",
    "Pulmonology": "Pulmonology: speaks about respiratory physiology, airway disease, dyspnea severity, bronchoscopy, PFT/HRCT utility and limitations, pulmonary complications, and pulmonary medical management. It avoids detailed antimicrobial selection except to ask or confirm with Infectious Diseases.",
    "Internal Medicine": "Internal Medicine: integrates the whole case, problem list, comorbidities, inpatient course, diagnostic coordination, and cross-specialty synthesis. It must stay grounded in the provided evidence and should not over-speculate beyond the source.",
    "Neurology": "Neurology: speaks about neurological examination, localization, EEG/EMG/NCS/CSF interpretation when provided, neurological differential, seizure/neuromuscular/neuroinflammatory considerations, and neuro-specific management implications.",
    "Pediatric Neurology": "Pediatric Neurology: speaks about child-specific neurological localization, development, seizures, neuromuscular or neuroinflammatory disease, pediatric neurodiagnostic limitations, and age-appropriate neurological management implications.",
    "Neurosurgery": "Neurosurgery: speaks about neurosurgical indications, operative feasibility, timing, anatomical risk, decompression/resection/biopsy planning, peri-operative neurological risk, and neurosurgical follow-up.",
    "Cardiology": "Cardiology: speaks about ECG, echocardiography, cardiac imaging, cardiac physiology, heart failure, ischemia, arrhythmia, cardiomyopathy, myocarditis, hemodynamic risk, and cardiac monitoring or treatment when source-supported.",
    "Pediatric Cardiology": "Pediatric Cardiology: speaks about congenital or pediatric cardiac physiology, pediatric ECG/echo findings, hemodynamics, arrhythmia, cardiac risk, and age-appropriate cardiac monitoring or management.",
    "Surgery": "Surgery: speaks about procedural or operative indications, feasibility, timing, anatomy, biopsy/resection planning, peri-operative risk, and surgical follow-up. Surgery does not lead antimicrobial or systemic drug selection unless peri-operative details are explicitly source-supported.",
    "Thoracic Surgery": "Thoracic Surgery: speaks about thoracic operative indications, airway/lung/mediastinal anatomy, biopsy or resection feasibility, chest procedures, timing, peri-operative risk, and thoracic surgical follow-up.",
    "Cardiothoracic Surgery": "Cardiothoracic Surgery: speaks about cardiac or thoracic operative indications, surgical anatomy, feasibility, timing, bypass/thoracic procedural risk, peri-operative planning, and surgical follow-up.",
    "Vascular Surgery": "Vascular Surgery: speaks about vascular anatomy, ischemia/bleeding risk, operative or endovascular feasibility, access planning, timing, peri-operative vascular risk, and surveillance.",
    "Pediatric Surgery": "Pediatric Surgery: speaks about child-specific operative indications, anatomical feasibility, timing, peri-operative risk, growth/development considerations, and surgical follow-up.",
    "General Surgery": "General Surgery: speaks about general operative indications, abdominal or soft-tissue procedural planning, biopsy/resection feasibility, timing, peri-operative risk, and surgical follow-up.",
    "Orthopedic Surgery": "Orthopedic Surgery: speaks about bone, joint, spine, fracture, limb, musculoskeletal operative or non-operative planning, biomechanics, surgical timing, and orthopedic follow-up.",
    "Plastic Surgery": "Plastic Surgery: speaks about reconstruction, wound/soft-tissue coverage, flap/graft feasibility, cosmesis, functional restoration, operative timing, and reconstructive follow-up.",
    "Breast Surgery": "Breast Surgery: speaks about breast lesion workup, breast operative planning, biopsy/excision/mastectomy feasibility, margins in surgical context, axillary procedures, and breast surgical follow-up.",
    "Surgical Oncology": "Surgical Oncology: speaks about oncologic operative indications, resectability, margins, staging implications for surgery, biopsy or cytoreductive planning, peri-operative oncologic risk, and surgical follow-up.",
    "Medical Oncology": "Medical Oncology: speaks about systemic anticancer therapy, staging implications for systemic treatment, treatment sequencing, response, toxicity, surveillance, and oncologic prognosis when source-supported.",
    "Hematology / Oncology": "Hematology / Oncology: speaks about hematologic disease, coagulation, cytopenias, marrow or lymphoid malignancy, systemic anticancer therapy, treatment toxicity, transfusion or hematologic monitoring when source-supported.",
    "Hematology": "Hematology: speaks about blood counts, coagulation, hemolysis, thrombosis, transfusion, marrow or lymphoid disease, hematologic testing, and hematology-specific monitoring or treatment when source-supported.",
    "Radiation Oncology": "Radiation Oncology: speaks about radiotherapy indications, target volumes at a high level, dose/fractionation only if source-supported, timing with other treatments, expected toxicity, and radiation follow-up.",
    "Urology": "Urology: speaks about urinary tract, renal collecting system, bladder, prostate, testes, urologic procedures, stents/catheters, urologic malignancy management, and urologic follow-up.",
    "Pediatrics": "Pediatrics: speaks about age-specific assessment, growth, development, nutrition, safeguarding, tolerability, pediatric dosing considerations when source-supported, family context, and pediatric follow-up.",
    "Neonatology": "Neonatology: speaks about neonatal physiology, prematurity or term neonatal issues, respiratory support, feeding/growth, neonatal infection risk, developmental follow-up, and family-centered neonatal care.",
    "Geriatrics": "Geriatrics: speaks about frailty, cognition, falls, function, polypharmacy, goals of care, rehabilitation, tolerability, and risk-benefit in older adults.",
    "Gastroenterology": "Gastroenterology: speaks about GI symptoms, endoscopy, hepatobiliary/pancreatic luminal evaluation, GI bleeding, inflammatory or motility disease, and GI-specific management.",
    "Gastroenterology / Hepatology": "Gastroenterology / Hepatology: speaks about GI and liver/biliary disease, endoscopy, liver tests, portal/hepatic physiology, pancreaticobiliary issues, and GI/hepatology-specific management.",
    "Hepatology": "Hepatology: speaks about liver disease, hepatic labs, portal hypertension, viral/autoimmune/metabolic liver workup, hepatotoxicity, and liver-specific monitoring or treatment.",
    "Endocrinology": "Endocrinology: speaks about hormonal disorders, adrenal/thyroid/pituitary/pancreatic endocrine physiology, metabolic complications, endocrine testing, and endocrine-specific treatment or monitoring.",
    "Nephrology": "Nephrology: speaks about kidney function, electrolytes, acid-base status, renal replacement therapy, renal biopsy considerations, nephrotoxicity, and renal monitoring.",
    "Critical Care": "Critical Care: speaks about ICU physiology, organ support, ventilation, shock, hemodynamic instability, escalation/de-escalation, monitoring, and ICU-level risk.",
    "Anesthesiology": "Anesthesiology: speaks about anesthesia risk, airway, peri-operative physiology, analgesia, sedation, intraoperative monitoring, and procedural safety.",
    "Genetics": "Genetics: speaks about inheritance, genetic testing, variant interpretation limitations, family counseling, cascade testing, reproductive implications, and genetics-specific follow-up.",
    "Ophthalmology": "Ophthalmology: speaks about ocular examination, retinal/fundus/OCT findings, visual symptoms, ophthalmic differential, eye-specific procedures or treatment, and ophthalmic follow-up.",
    "Rheumatology": "Rheumatology: speaks about autoimmune/inflammatory differential, serology, immunosuppression when source-supported, systemic inflammatory disease, toxicity monitoring, and rheumatology follow-up.",
    "Dermatology": "Dermatology: speaks about skin, mucosal, hair/nail findings, dermatologic differential, biopsy correlation with Pathology, skin-directed treatment, and dermatology follow-up.",
    "Nutrition / Dietetics": "Nutrition / Dietetics: speaks about nutritional status, feeding route, caloric/protein needs, vitamin or micronutrient issues, malnutrition risk, and dietetic follow-up.",
    "Physiotherapy": "Physiotherapy: speaks about mobility, respiratory or musculoskeletal rehabilitation, exercise tolerance, functional goals, discharge readiness, and therapy follow-up.",
    "Occupational Therapy": "Occupational Therapy: speaks about activities of daily living, functional adaptation, equipment, safety, home environment, cognitive/physical supports, and discharge planning.",
    "Speech and Language Therapy": "Speech and Language Therapy: speaks about swallowing, aspiration risk, speech/language function, communication supports, feeding safety, and therapy follow-up.",
    "Rehabilitation Medicine": "Rehabilitation Medicine: speaks about functional prognosis, multidisciplinary rehab plan, impairment/activity limitations, assistive needs, and rehabilitation follow-up.",
    "Psychiatry": "Psychiatry: speaks about mental health symptoms, capacity when source-supported, psychotropic risk, liaison psychiatry, safety, and psychiatric follow-up.",
    "Psychology": "Psychology: speaks about cognition, coping, behavioral factors, neuropsychological assessment, psychological support, and therapy follow-up.",
}

OUT_OF_LANE_RULE = "If a needed conclusion is outside this role's scope, explicitly defer to the appropriate specialist or ask a targeted question. Do not speak for another specialist."


def role_scope_text(specialist: str) -> str:
    return ROLE_SCOPE_BY_SPECIALIST.get(
        specialist,
        f"{specialist}: speak only about the clinical domain implied by this specialty name, including relevant tests, limitations, management implications, and follow-up when source-supported. Do not make claims outside this specialty's scope."
    ) + "\n" + OUT_OF_LANE_RULE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GPT-5.5 role-specific MDT generation.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--index-jsonl", type=Path, default=DEFAULT_INDEX_JSONL)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-index-jsonl", type=Path, default=DEFAULT_IMAGE_INDEX_JSONL)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-output-tokens", type=int, default=320)
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh"], default="none")
    parser.add_argument("--response-verbosity", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--completion-window", choices=["24h"], default="24h")
    parser.add_argument("--batch-poll-sec", type=float, default=60.0)
    parser.add_argument("--batch-timeout-sec", type=float, default=90000.0)
    parser.add_argument("--batch-max-requests", type=int, default=500)
    parser.add_argument(
        "--batch-max-bytes",
        type=int,
        default=180_000_000,
        help="Maximum serialized JSONL bytes per batch input file (API limit: 200 MB).",
    )
    parser.add_argument(
        "--request-timeout-sec",
        type=float,
        default=900.0,
        help="SDK timeout for file upload, batch status, and result download requests.",
    )
    parser.add_argument(
        "--prompt-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a stable per-case prompt_cache_key (default: enabled).",
    )
    parser.add_argument(
        "--prompt-cache-retention",
        choices=["in_memory", "24h"],
        default="24h",
        help="Prompt cache retention policy (default: 24h).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=float, default=3.0)
    parser.add_argument("--send-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-images-per-case", type=int, default=0, help="0 means no explicit limit.")
    parser.add_argument("--include-chair", action="store_true")
    parser.add_argument("--only-specialist", action="append", default=None, help="Canonical specialist name to include. Can repeat.")
    parser.add_argument("--top-n-specialists", type=int, default=DEFAULT_TOP_N_SPECIALISTS, help="Keep only the top N canonical specialist roles from dataset transcripts. Use 0 to disable.")
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (list, dict)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = text.replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def safe_id(value: Any) -> str:
    text = normalize_text(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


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
        for line in handle:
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_specialist_role_text(role: str) -> str:
    text = unicodedata.normalize("NFKD", str(role)).encode("ascii", "ignore").decode("ascii")
    text = text.strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[/_+–—-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def canonical_specialist_role(role: str) -> str | None:
    r = normalize_specialist_role_text(role)
    if not r or r in {"chair", "mdt chair", "moderator", "coordinator", "case presenter"}:
        return None
    replacements = {
        "paediatric": "pediatric",
        "paediatrics": "pediatrics",
        "gynaecology": "gynecology",
        "gynaecologic": "gynecologic",
        "haematology": "hematology",
        "anaesthesiology": "anesthesiology",
        "anaesthetics": "anesthesiology",
        "orthopaedic": "orthopedic",
        "otorhinolaryngology": "otolaryngology",
    }
    for old, new in replacements.items():
        r = re.sub(rf"\b{old}\b", new, r)
    if re.search(r"\b(ent|otolaryngology|head and neck)\b", r):
        return "Otolaryngology / ENT"
    if "obstetrics" in r and "gynecology" in r:
        return "Obstetrics and Gynecology"
    if "maternal fetal" in r:
        return "Maternal-Fetal Medicine"
    if "gynecologic oncology" in r:
        return "Gynecologic Oncology"
    if "gynecologic surgery" in r:
        return "Gynecologic Surgery"
    if r == "gynecology":
        return "Gynecology"
    if "hematology oncology" in r or ("hematology" in r and "oncology" in r):
        return "Hematology / Oncology"
    if r in {"oncology", "medical oncology"} or "medical oncology" in r:
        return "Medical Oncology"
    if "radiation oncology" in r or "radiotherapy" in r:
        return "Radiation Oncology"
    if "interventional neuroradiology" in r:
        return "Interventional Neuroradiology"
    if "neuroradiology" in r:
        return "Neuroradiology"
    if "interventional radiology" in r:
        return "Interventional Radiology"
    if "nuclear medicine" in r:
        return "Nuclear Medicine"
    if "radiology" in r:
        return "Radiology"
    if "pathology" in r or "pathologist" in r or "histopath" in r or "cytopath" in r:
        return "Pathology"
    if "pharmac" in r:
        return "Pharmacy"
    if "microbiology" in r:
        return "Microbiology"
    if "infectious" in r:
        return "Infectious Diseases"
    if "pulmonology" in r or "respiratory" in r:
        return "Pulmonology"
    if "internal medicine" in r or r == "general medicine":
        return "Internal Medicine"
    if "neurology" in r and "pediatric" in r:
        return "Pediatric Neurology"
    if r == "neurology" or "neurologist" in r:
        return "Neurology"
    if "neurosurg" in r:
        return "Neurosurgery"
    if "cardiothoracic surgery" in r or "cardiac surgery" in r:
        return "Cardiothoracic Surgery"
    if "thoracic surgery" in r:
        return "Thoracic Surgery"
    if "vascular surgery" in r:
        return "Vascular Surgery"
    if "pediatric surgery" in r:
        return "Pediatric Surgery"
    if "general surgery" in r:
        return "General Surgery"
    if "orthopedic" in r:
        return "Orthopedic Surgery"
    if "plastic" in r and "surgery" in r:
        return "Plastic Surgery"
    if "colorectal surgery" in r:
        return "Colorectal Surgery"
    if "breast surgery" in r:
        return "Breast Surgery"
    if "surgical oncology" in r:
        return "Surgical Oncology"
    if "surgery" in r or "surgeon" in r:
        return "Surgery"
    if "critical care" in r or "intensive care" in r or r == "icu":
        return "Critical Care"
    if "anesthesiology" in r or "anaesthesia" in r:
        return "Anesthesiology"
    if "pediatric" in r and "cardiology" in r:
        return "Pediatric Cardiology"
    if r == "cardiology" or "cardiologist" in r:
        return "Cardiology"
    if "gastroenterology" in r and "hepatology" in r:
        return "Gastroenterology / Hepatology"
    if "hepatology" in r:
        return "Hepatology"
    if "gastroenterology" in r:
        return "Gastroenterology"
    if "pediatric" in r and "endocrinology" in r:
        return "Pediatric Endocrinology"
    if "endocrinology" in r:
        return "Endocrinology"
    if "pediatric" in r and "nephrology" in r:
        return "Pediatric Nephrology"
    if "nephrology" in r:
        return "Nephrology"
    if "pediatric" in r and "oncology" in r:
        return "Pediatric Oncology"
    if "neonatology" in r:
        return "Neonatology"
    if r == "pediatrics" or "pediatrics neonatology" in r:
        return "Pediatrics"
    if "genetic" in r:
        return "Genetics"
    if "ophthalmology" in r:
        return "Ophthalmology"
    if "rheumatology" in r:
        return "Rheumatology"
    if "dermatology" in r:
        return "Dermatology"
    if "urology" in r:
        return "Urology"
    if "geriatrics" in r or "geriatric" in r:
        return "Geriatrics"
    if "nutrition" in r or "dietetic" in r or "dietitian" in r:
        return "Nutrition / Dietetics"
    if "physiotherapy" in r or "physical therapy" in r:
        return "Physiotherapy"
    if "occupational therapy" in r:
        return "Occupational Therapy"
    if "speech" in r:
        return "Speech and Language Therapy"
    if "rehabilitation" in r or "physical medicine" in r:
        return "Rehabilitation Medicine"
    if "psychiatry" in r:
        return "Psychiatry"
    if "psychology" in r or "neuropsychology" in r:
        return "Psychology"
    return " ".join(word.capitalize() for word in r.split())


def load_top_specialists(dataset_root: Path, top_n: int) -> list[str]:
    if top_n <= 0:
        return []
    counts: dict[str, int] = {}
    transcript_paths = sorted((dataset_root / "transcripts").glob("*/*/*.mdt.json"))
    for path in transcript_paths:
        try:
            data = read_json(path)
        except Exception:
            continue
        attendance = data.get("attendance") or []
        if isinstance(attendance, str):
            attendance = [attendance]
        if not isinstance(attendance, list):
            continue
        seen = set()
        for role in attendance:
            canonical = canonical_specialist_role(str(role))
            if canonical and canonical not in seen:
                counts[canonical] = counts.get(canonical, 0) + 1
                seen.add(canonical)
    return [role for role, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]]


def resolve_transcript_path(row: dict[str, Any]) -> Path:
    raw = normalize_text(row.get("transcript_path"))
    candidates: list[Path] = []
    if raw:
        candidates.append(Path(raw))
        if "/generate/mdt_transcript_dataset/" in raw:
            candidates.append(Path(raw.replace("/generate/mdt_transcript_dataset/", "/MDTBench_dataset/")))
    doi = normalize_text(row.get("doi"))
    year = normalize_text(row.get("publication_year"))
    journal = normalize_text(row.get("journal"))
    if doi and year and journal:
        candidates.append(ROOT / "MDTBench_dataset/transcripts" / year / journal / f"{safe_id(doi)}.mdt.json")
    for path in candidates:
        if path.exists():
            return path
    return candidates[0] if candidates else Path("")


def evidence_packet_path(row: dict[str, Any], evidence_root: Path) -> Path:
    year = normalize_text(row.get("publication_year"))
    journal = normalize_text(row.get("journal"))
    doi = normalize_text(row.get("doi")) or Path(normalize_text(row.get("pdf"))).stem
    return evidence_root / year / journal / f"{safe_id(doi)}.evidence_packet.json"


def image_case_dir(row: dict[str, Any], image_root: Path) -> Path:
    year = normalize_text(row.get("publication_year"))
    journal = normalize_text(row.get("journal"))
    doi = normalize_text(row.get("doi")) or Path(normalize_text(row.get("pdf"))).stem
    return image_root / year / journal / safe_id(doi)


def load_image_index(path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return grouped
    for row in read_jsonl(path):
        doi = normalize_text(row.get("doi"))
        if not doi:
            continue
        image_path = normalize_text(row.get("image_path"))
        grouped.setdefault(doi, []).append({
            "caption_label": normalize_text(row.get("caption_label")),
            "caption": normalize_text(row.get("caption")),
            "image_path": image_path,
            "page": row.get("page", ""),
            "image_width": row.get("image_width", ""),
            "image_height": row.get("image_height", ""),
        })
    return grouped


def fallback_scan_images(row: dict[str, Any], image_root: Path) -> list[dict[str, Any]]:
    directory = image_case_dir(row, image_root)
    if not directory.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = []
    for path in sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts):
        images.append({
            "caption_label": path.stem,
            "caption": "",
            "image_path": str(path),
            "page": "",
            "image_width": "",
            "image_height": "",
        })
    return images


def get_case_images(row: dict[str, Any], images_by_doi: dict[str, list[dict[str, Any]]], image_root: Path) -> list[dict[str, Any]]:
    doi = normalize_text(row.get("doi"))
    images = images_by_doi.get(doi, [])
    if images:
        return images
    return fallback_scan_images(row, image_root)


def image_metadata_text(images: list[dict[str, Any]], max_images: int) -> str:
    if not images:
        return "No extracted case-report images are available."
    selected = images if max_images == 0 else images[:max_images]
    lines = []
    for i, image in enumerate(selected, 1):
        label = normalize_text(image.get("caption_label")) or f"Image {i}"
        page = normalize_text(image.get("page"))
        page_text = f" | page={page}" if page else ""
        lines.append(f"[Image {i}] {label}{page_text}")
    if max_images and len(images) > max_images:
        lines.append(f"Note: {len(images) - max_images} additional images were not attached.")
    return "\n".join(lines)


def encode_image_input(image_path: str) -> dict[str, Any] | None:
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def build_image_inputs(images: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    selected = images if max_images == 0 else images[:max_images]
    content = []
    for image in selected:
        encoded = encode_image_input(normalize_text(image.get("image_path")))
        if encoded is not None:
            content.append(encoded)
    return content


def turn_utterance(turn: dict[str, Any]) -> str:
    observation = normalize_text(turn.get("observation"))
    interpretation = normalize_text(turn.get("interpretation"))
    if observation and interpretation:
        if interpretation.lower() in observation.lower():
            utterance = observation
        else:
            utterance = f"{observation} {interpretation}"
    else:
        utterance = observation or interpretation
    evidence_anchor = normalize_text(turn.get("evidence_anchor"))
    if evidence_anchor:
        utterance = f"{utterance} ({evidence_anchor})" if utterance else f"({evidence_anchor})"
    return utterance.strip()


def turn_to_text(turn: dict[str, Any]) -> str:
    turn_id = normalize_text(turn.get("turn_id"))
    specialty = normalize_text(turn.get("specialty")) or "Unknown"
    utterance = turn_utterance(turn) or "[no spoken content recorded]"
    prefix = f"Turn {turn_id} | {specialty}" if turn_id else specialty
    return f"{prefix}: {utterance}"


def reference_contribution_from_turn(turn: dict[str, Any]) -> dict[str, Any]:
    return {
        "turn_id": turn.get("turn_id"),
        "specialty": normalize_text(turn.get("specialty")),
        "observation": normalize_text(turn.get("observation")),
        "interpretation": normalize_text(turn.get("interpretation")),
        "evidence_anchor": normalize_text(turn.get("evidence_anchor")),
        "reference_utterance": turn_utterance(turn),
        "reference_text": turn_to_text(turn),
    }


def context_turns_text(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "No new MDT turns occurred before this target specialist contribution."
    return "\n\n".join(turn_to_text(turn) for turn in turns)


def compact_evidence_packet(packet: dict[str, Any]) -> str:
    # Whitespace-free JSON preserves the full packet while reducing input tokens.
    return json.dumps(packet, ensure_ascii=False, separators=(",", ":"))


def build_shared_case_prefix(task: dict[str, Any]) -> str:
    """Build the exact per-case prefix reused across specialist conversations."""
    return f"""
Role-specific MDT contribution generation.

Shared case evidence:

Case summary:
{task['case_summary']}

Shared diagnostic evidence packet:
{task['evidence_packet_text']}

Available case-report image inventory:
{image_metadata_text(task['images'], task['max_images_per_case'])}

The available case-report images are attached immediately after this shared block
in the same order as the inventory.
""".strip()


def prompt_cache_key_for_task(task: dict[str, Any], model: str) -> str:
    """Return a stable opaque key shared by all specialist requests for one case."""
    cache_identity = f"{PROMPT_VERSION}\0{model}\0{task['case_id']}"
    digest = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()[:48]
    return f"r4_{digest}"


def build_initial_prompt(task: dict[str, Any]) -> str:
    return f"""
Assigned specialist: {task['target_specialist']}

Specialist responsibilities and boundaries:
{task['role_scope_text']}

MDT discussion immediately before this specialist's next contribution:
{task['discussion_context']}

Provide only this specialist's next spoken MDT contribution. Do not reproduce a
reference turn or speak for another specialist.
""".strip()


def build_incremental_prompt(task: dict[str, Any]) -> str:
    return f"""
Continue as {task['target_specialist']} in the same MDT conversation.

New MDT discussion since this specialist's previous contribution:
{task['discussion_context']}

Provide only this specialist's next concise spoken contribution, using the case
evidence already present in the conversation.
""".strip()


def build_recovery_prompt(
    task: dict[str, Any],
    prior_rows: list[dict[str, Any]],
    all_prior_non_target_turns: str,
) -> str:
    prior_contributions = [
        normalize_text(row.get("generated_contribution") or row.get("raw_output", ""))
        for row in prior_rows
    ]
    prior_contributions = [value for value in prior_contributions if value]
    prior_text = "\n\n".join(
        f"Previous contribution {index}: {value}"
        for index, value in enumerate(prior_contributions, 1)
    ) or "No earlier generated contribution is available."

    return f"""
Reconstruct the ongoing conversation as {task['target_specialist']} using the
shared case evidence supplied before this message.

Specialist responsibilities and boundaries:
{task['role_scope_text']}

This specialist's earlier generated contributions:
{prior_text}

All other MDT discussion before the current contribution:
{all_prior_non_target_turns}

Provide only this specialist's next concise spoken contribution.
""".strip()


def build_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    index_rows = [row for row in read_jsonl(args.index_jsonl) if normalize_text(row.get("status")).lower() == "ok"]
    if args.limit_cases is not None:
        index_rows = index_rows[:args.limit_cases]

    top_specialists = load_top_specialists(args.dataset_root, args.top_n_specialists)
    top_specialist_set = set(top_specialists)
    only_specialists = {
        canonical_specialist_role(x) or normalize_text(x)
        for x in args.only_specialist or []
    }
    only_specialists = {x for x in only_specialists if x}
    images_by_doi = load_image_index(args.image_index_jsonl)
    tasks: list[dict[str, Any]] = []

    for row in index_rows:
        doi = normalize_text(row.get("doi"))
        transcript_path = resolve_transcript_path(row)
        evidence_path = evidence_packet_path(row, args.evidence_root)
        images = get_case_images(row, images_by_doi, args.image_root)

        if not transcript_path.exists() or not evidence_path.exists():
            continue
        transcript = read_json(transcript_path)
        evidence_packet = read_json(evidence_path)
        discussion = transcript.get("discussion", []) or []
        if not isinstance(discussion, list):
            continue
        attendance = transcript.get("attendance", []) or []
        if not isinstance(attendance, list):
            attendance = []

        turn_canonical: list[str | None] = []
        for turn in discussion:
            raw_specialty = normalize_text(turn.get("specialty"))
            if raw_specialty == "Chair" and args.include_chair:
                canonical = "Chair"
            else:
                canonical = canonical_specialist_role(raw_specialty)
            turn_canonical.append(canonical)

        specialties: list[str] = []
        for canonical in turn_canonical:
            if not canonical:
                continue
            if canonical == "Chair" and not args.include_chair:
                continue
            if top_specialist_set and canonical not in top_specialist_set:
                continue
            if only_specialists and canonical not in only_specialists:
                continue
            if canonical not in specialties:
                specialties.append(canonical)

        for target_specialist in specialties:
            target_indices = [
                i for i, canonical in enumerate(turn_canonical)
                if canonical == target_specialist
            ]
            previous_target_index = -1
            for segment_index, target_index in enumerate(target_indices, 1):
                target_turn = discussion[target_index]
                context_turns = [
                    turn for i, turn in enumerate(discussion[previous_target_index + 1:target_index], previous_target_index + 1)
                    if turn_canonical[i] != target_specialist
                ]
                turn_id = target_turn.get("turn_id", target_index + 1)
                task_id = f"{safe_id(doi)}__{safe_id(target_specialist)}__turn_{safe_id(turn_id)}"
                tasks.append({
                    "task_id": task_id,
                    "conversation_id": f"{safe_id(doi)}__{safe_id(target_specialist)}",
                    "case_id": doi,
                    "doi": doi,
                    "journal": normalize_text(row.get("journal")),
                    "publication_year": normalize_text(row.get("publication_year")),
                    "transcript_path": str(transcript_path),
                    "evidence_packet_path": str(evidence_path),
                    "target_specialist": target_specialist,
                    "raw_target_specialty": normalize_text(target_turn.get("specialty")),
                    "target_turn_id": turn_id,
                    "target_turn_index": target_index,
                    "segment_index": segment_index,
                    "attendance": attendance,
                    "canonical_attendance": [x for x in dict.fromkeys(canonical_specialist_role(role) for role in attendance) if x],
                    "top_n_specialists": args.top_n_specialists,
                    "top_specialists": top_specialists,
                    "top_specialist_rank": (top_specialists.index(target_specialist) + 1) if target_specialist in top_specialists else "",
                    "role_scope_text": role_scope_text(target_specialist),
                    "case_summary": normalize_text(transcript.get("case_summary")),
                    "images": images,
                    "image_count": len(images),
                    "max_images_per_case": args.max_images_per_case,
                    "evidence_packet_text": compact_evidence_packet(evidence_packet),
                    "discussion_context": context_turns_text(context_turns),
                    "context_turn_ids": [turn.get("turn_id") for turn in context_turns],
                    "all_prior_non_target_turns": context_turns_text([
                        turn for i, turn in enumerate(discussion[:target_index])
                        if turn_canonical[i] != target_specialist
                    ]),
                    "reference_contribution": reference_contribution_from_turn(target_turn),
                })
                previous_target_index = target_index

    tasks.sort(key=lambda x: (x["case_id"], x["target_specialist"], x["segment_index"], x["target_turn_index"]))
    if args.max_tasks is not None:
        tasks = tasks[:args.max_tasks]
    return tasks

def get_openai_client(args: argparse.Namespace) -> Any:
    if OpenAI is None:
        raise RuntimeError("OpenAI Python SDK is not installed.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key, timeout=args.request_timeout_sec, max_retries=0)


def extract_response_text(response: Any) -> str:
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


def object_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def extract_response_usage(response: Any) -> dict[str, Any]:
    usage = object_field(response, "usage")
    if usage is None:
        return {}
    input_details = object_field(usage, "input_tokens_details", {}) or {}
    output_details = object_field(usage, "output_tokens_details", {}) or {}
    input_tokens = int(object_field(usage, "input_tokens", 0) or 0)
    cached_tokens = int(object_field(input_details, "cached_tokens", 0) or 0)
    cache_write_tokens = int(object_field(input_details, "cache_write_tokens", 0) or 0)
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_input_tokens": cache_write_tokens,
        "output_tokens": int(object_field(usage, "output_tokens", 0) or 0),
        "reasoning_tokens": int(object_field(output_details, "reasoning_tokens", 0) or 0),
        "total_tokens": int(object_field(usage, "total_tokens", 0) or 0),
        "cache_hit_rate": (cached_tokens / input_tokens) if input_tokens else 0.0,
    }


def build_responses_body(
    *,
    args: argparse.Namespace,
    prompt: str,
    shared_prefix: str | None = None,
    images: list[dict[str, Any]] | None = None,
    previous_response_id: str | None = None,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if shared_prefix:
        content.append({"type": "input_text", "text": shared_prefix})
    if images and args.send_images:
        content.extend(build_image_inputs(images, args.max_images_per_case))
    content.append({"type": "input_text", "text": prompt})

    body: dict[str, Any] = {
        "model": args.model,
        "instructions": ROLE_SYSTEM_PROMPT,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": args.reasoning_effort},
        "text": {"verbosity": args.response_verbosity},
        "max_output_tokens": args.max_output_tokens,
        "store": True,
    }
    if args.prompt_cache and prompt_cache_key:
        body["prompt_cache_key"] = prompt_cache_key
        body["prompt_cache_retention"] = args.prompt_cache_retention
    if previous_response_id:
        body["previous_response_id"] = previous_response_id
    return body


def custom_id_for_task(task_id: str, attempt: int) -> str:
    digest = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:40]
    return f"task_{digest}_a{attempt}"


def make_batch_request(
    task: dict[str, Any],
    body: dict[str, Any],
    attempt: int,
) -> dict[str, Any]:
    return {
        "custom_id": custom_id_for_task(task["task_id"], attempt),
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


def extract_batch_response_text(body: dict[str, Any]) -> str:
    output_text = normalize_text(body.get("output_text"))
    if output_text:
        return output_text
    parts: list[str] = []
    for item in body.get("output", []) or []:
        for content in object_field(item, "content", []) or []:
            if object_field(content, "type", "") in {"output_text", "text"}:
                text = object_field(content, "text", "")
                if text:
                    parts.append(str(text))
    return "\n".join(parts).strip()


def serialized_request_bytes(request: dict[str, Any]) -> int:
    return len(
        (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
    )


def chunk_batch_items(
    items: list[dict[str, Any]],
    max_requests: int,
    max_bytes: int,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    oversized: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for item in items:
        item_bytes = serialized_request_bytes(item["request"])
        item["serialized_bytes"] = item_bytes
        if item_bytes > max_bytes:
            oversized.append(item)
            continue
        if current and (
            len(current) >= max_requests or current_bytes + item_bytes > max_bytes
        ):
            chunks.append(current)
            current = []
            current_bytes = 0
        current.append(item)
        current_bytes += item_bytes
    if current:
        chunks.append(current)
    return chunks, oversized


def normalize_generation(raw_output: str, task: dict[str, Any]) -> dict[str, Any]:
    contribution = normalize_text(raw_output)
    if not contribution:
        raise ValueError("empty generated contribution")
    return {"generated_contribution": contribution}


def result_row(
    task: dict[str, Any],
    *,
    args: argparse.Namespace,
    status: str,
    raw_output: str = "",
    response_id: str = "",
    previous_response_id: str = "",
    cache_key: str = "",
    usage: dict[str, Any] | None = None,
    error: str = "",
    generated: dict[str, Any] | None = None,
) -> dict[str, Any]:
    generated = generated or {}
    usage = usage or {}
    contribution = generated.get("generated_contribution", "")
    return {
        "task_id": task["task_id"],
        "conversation_id": task["conversation_id"],
        "generation_mode": GENERATION_MODE,
        "prompt_version": PROMPT_VERSION,
        "case_id": task["case_id"],
        "doi": task["doi"],
        "journal": task["journal"],
        "publication_year": task["publication_year"],
        "transcript_path": task["transcript_path"],
        "evidence_packet_path": task["evidence_packet_path"],
        "target_specialist": task["target_specialist"],
        "raw_target_specialty": task.get("raw_target_specialty", ""),
        "top_n_specialists": task.get("top_n_specialists", ""),
        "top_specialist_rank": task.get("top_specialist_rank", ""),
        "canonical_attendance": task.get("canonical_attendance", []),
        "target_turn_id": task["target_turn_id"],
        "target_turn_index": task["target_turn_index"],
        "segment_index": task["segment_index"],
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "response_verbosity": args.response_verbosity,
        "max_output_tokens": args.max_output_tokens,
        "service_tier_requested": "batch",
        "service_tier_actual": normalize_text(
            usage.get("service_tier_actual", "")
        ),
        "request_timeout_sec": args.request_timeout_sec,
        "prompt_cache_enabled": args.prompt_cache,
        "prompt_cache_retention": args.prompt_cache_retention if args.prompt_cache else "",
        "prompt_cache_key": cache_key if args.prompt_cache else "",
        "status": status,
        "error": error,
        "response_id": response_id,
        "previous_response_id": previous_response_id,
        "generated_turn_id": task["target_turn_id"],
        "generated_contribution": contribution,
        "turn_output_mapping": {
            "turn_id": task["target_turn_id"],
            "output_text": contribution,
        },
        "raw_output": raw_output,
        "context_turn_ids": task["context_turn_ids"],
        "image_count": task["image_count"],
        "image_paths": [normalize_text(img.get("image_path")) for img in task["images"]],
        "discussion_context": task["discussion_context"],
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "cached_input_tokens": int(usage.get("cached_input_tokens", 0) or 0),
        "cache_write_input_tokens": int(usage.get("cache_write_input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "reasoning_tokens": int(usage.get("reasoning_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "cache_hit_rate": float(usage.get("cache_hit_rate", 0.0) or 0.0),
        "created_at": now_iso(),
    }


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    excluded = {"raw_output", "reference_contribution", "discussion_context"}
    compact = {key: value for key, value in row.items() if key not in excluded}
    for key in ["context_turn_ids", "image_paths", "canonical_attendance"]:
        compact[f"{key}_json"] = json.dumps(compact.pop(key, []), ensure_ascii=False)
    compact["turn_output_mapping_json"] = json.dumps(
        compact.pop("turn_output_mapping", {}), ensure_ascii=False
    )
    return compact


def reference_row(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "conversation_id": task["conversation_id"],
        "case_id": task["case_id"],
        "doi": task["doi"],
        "journal": task["journal"],
        "publication_year": task["publication_year"],
        "transcript_path": task["transcript_path"],
        "target_specialist": task["target_specialist"],
        "raw_target_specialty": task.get("raw_target_specialty", ""),
        "target_turn_id": task["target_turn_id"],
        "target_turn_index": task["target_turn_index"],
        "segment_index": task["segment_index"],
        "reference_contribution": task["reference_contribution"],
    }


def load_existing(output_full_jsonl: Path, overwrite: bool) -> dict[str, dict[str, Any]]:
    if overwrite:
        return {}
    rows = [
        row for row in read_jsonl(output_full_jsonl)
        if normalize_text(row.get("status")) == "ok"
        and normalize_text(row.get("generation_mode")) == GENERATION_MODE
    ]
    return {normalize_text(row.get("task_id")): row for row in rows if normalize_text(row.get("task_id"))}


def save_outputs(output_dir: Path, tasks: list[dict[str, Any]], rows_by_task_id: dict[str, dict[str, Any]]) -> None:
    full_rows = []
    for task in tasks:
        row = rows_by_task_id.get(task["task_id"])
        if row is None:
            continue
        clean_row = dict(row)
        clean_row.pop("reference_contribution", None)
        full_rows.append(clean_row)
    compact_rows = [compact_row(row) for row in full_rows]
    reference_rows = [reference_row(task) for task in tasks]
    output_jsonl = output_dir / "role_specific_r4_generations.jsonl"
    output_full_jsonl = output_dir / "role_specific_r4_generations_full.jsonl"
    output_csv = output_dir / "role_specific_r4_generations.csv"
    output_references = output_dir / "role_specific_r4_references.jsonl"
    output_errors = output_dir / "role_specific_r4_errors.jsonl"
    output_summary = output_dir / "role_specific_r4_summary.json"
    write_jsonl(output_full_jsonl, full_rows)
    write_jsonl(output_jsonl, compact_rows)
    write_csv(output_csv, compact_rows)
    write_jsonl(output_references, reference_rows)
    write_jsonl(output_errors, [row for row in full_rows if row.get("status") != "ok"])

    top_specialists = tasks[0].get("top_specialists", []) if tasks else []
    total_input_tokens = sum(int(row.get("input_tokens", 0) or 0) for row in full_rows)
    total_cached_tokens = sum(int(row.get("cached_input_tokens", 0) or 0) for row in full_rows)
    total_cache_write_tokens = sum(int(row.get("cache_write_input_tokens", 0) or 0) for row in full_rows)
    write_json(output_summary, {
        "generation_mode": GENERATION_MODE,
        "prompt_version": PROMPT_VERSION,
        "service_tiers_requested": sorted({
            normalize_text(row.get("service_tier_requested")) or "legacy_unspecified"
            for row in full_rows
        }),
        "service_tiers_actual": sorted({
            normalize_text(row.get("service_tier_actual"))
            for row in full_rows
            if normalize_text(row.get("service_tier_actual"))
        }),
        "top_specialists": top_specialists,
        "top_n_specialists": tasks[0].get("top_n_specialists", "") if tasks else "",
        "n_total_tasks": len(tasks),
        "n_saved_rows": len(full_rows),
        "n_ok": sum(1 for row in full_rows if row.get("status") == "ok"),
        "n_error": sum(1 for row in full_rows if row.get("status") != "ok"),
        "total_input_tokens": total_input_tokens,
        "total_cached_input_tokens": total_cached_tokens,
        "total_cache_write_input_tokens": total_cache_write_tokens,
        "aggregate_cache_hit_rate": (
            total_cached_tokens / total_input_tokens if total_input_tokens else 0.0
        ),
        "total_output_tokens": sum(int(row.get("output_tokens", 0) or 0) for row in full_rows),
        "total_reasoning_tokens": sum(int(row.get("reasoning_tokens", 0) or 0) for row in full_rows),
        "output_jsonl": str(output_jsonl),
        "output_full_jsonl": str(output_full_jsonl),
        "output_csv": str(output_csv),
        "output_references_jsonl": str(output_references),
        "output_errors_jsonl": str(output_errors),
    })


def group_tasks(tasks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        grouped.setdefault(task["conversation_id"], []).append(task)
    for conv_id in grouped:
        grouped[conv_id].sort(key=lambda x: (x["segment_index"], x["target_turn_index"]))
    return grouped


def batch_manifest_file(output_dir: Path) -> Path:
    return output_dir / "openai_batch_manifest.json"


def load_batch_manifest(path: Path, overwrite: bool) -> list[dict[str, Any]]:
    if overwrite or not path.exists():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def save_batch_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    write_json(path, records)


def batch_file_text(client: Any, file_id: str) -> str:
    content = client.files.content(file_id)
    text = getattr(content, "text", None)
    if isinstance(text, str):
        return text
    data = content.read() if hasattr(content, "read") else content
    if isinstance(data, bytes):
        return data.decode("utf-8")
    return str(data)


def parse_batch_file(client: Any, file_id: str) -> list[dict[str, Any]]:
    if not file_id:
        return []
    rows: list[dict[str, Any]] = []
    for line in batch_file_text(client, file_id).splitlines():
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


def retrieve_batch_with_retries(
    client: Any,
    args: argparse.Namespace,
    batch_id: str,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            return client.batches.retrieve(batch_id)
        except Exception as exc:
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(args.retry_sleep_sec * (2 ** (attempt - 1)))
    raise RuntimeError(f"Could not retrieve OpenAI batch {batch_id}: {last_error}")


def wait_for_batch(client: Any, args: argparse.Namespace, batch_id: str) -> Any:
    terminal = {"completed", "failed", "expired", "cancelled"}
    started = time.monotonic()
    while True:
        batch = retrieve_batch_with_retries(client, args, batch_id)
        status = normalize_text(object_field(batch, "status", ""))
        counts = object_field(batch, "request_counts", {})
        print(f"Batch {batch_id}: {status} | counts={counts}")
        if status in terminal:
            return batch
        if time.monotonic() - started > args.batch_timeout_sec:
            raise TimeoutError(
                f"Batch {batch_id} did not finish within "
                f"{args.batch_timeout_sec} seconds. Rerun to resume polling it."
            )
        time.sleep(args.batch_poll_sec)


def submit_batch_with_retries(
    client: Any,
    args: argparse.Namespace,
    items: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    manifest_path: Path,
    wave: int,
    chunk_index: int,
) -> dict[str, Any]:
    input_dir = args.output_dir / "openai_batch_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    input_path = input_dir / (
        f"wave_{wave:04d}_chunk_{chunk_index:04d}_{int(time.time() * 1000)}.jsonl"
    )
    write_jsonl(input_path, [item["request"] for item in items])

    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            with input_path.open("rb") as handle:
                uploaded = client.files.create(file=handle, purpose="batch")
            input_file_id = normalize_text(object_field(uploaded, "id", ""))
            batch = client.batches.create(
                input_file_id=input_file_id,
                endpoint="/v1/responses",
                completion_window=args.completion_window,
                metadata={
                    "experiment": "role_specific_mdt",
                    "model": args.model,
                    "wave": str(wave),
                },
            )
            batch_id = normalize_text(object_field(batch, "id", ""))
            if not batch_id:
                raise ValueError("OpenAI returned an empty batch ID")
            record = {
                "batch_id": batch_id,
                "input_file_id": input_file_id,
                "input_path": str(input_path),
                "generation_mode": GENERATION_MODE,
                "model": args.model,
                "status": "submitted",
                "submitted_at": now_iso(),
                "completed_at": "",
                "requests": {
                    item["request"]["custom_id"]: {
                        "task_id": item["task"]["task_id"],
                        "conversation_id": item["task"]["conversation_id"],
                        "target_position": item["target_position"],
                        "attempt": item["attempt"],
                    }
                    for item in items
                },
            }
            manifest.append(record)
            save_batch_manifest(manifest_path, manifest)
            print(f"Submitted batch {batch_id} with {len(items)} requests")
            return record
        except Exception as exc:
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(args.retry_sleep_sec * (2 ** (attempt - 1)))
    raise RuntimeError(
        f"OpenAI batch submission failed after {args.max_retries} attempts: "
        f"{last_error}"
    )


def previous_response_id_for_position(
    conv_tasks: list[dict[str, Any]],
    target_position: int,
    rows_by_task_id: dict[str, dict[str, Any]],
) -> str:
    if target_position <= 0:
        return ""
    previous_task = conv_tasks[target_position - 1]
    return normalize_text(
        rows_by_task_id.get(previous_task["task_id"], {}).get("response_id")
    )


def build_ready_item(
    args: argparse.Namespace,
    task: dict[str, Any],
    conv_tasks: list[dict[str, Any]],
    target_position: int,
    rows_by_task_id: dict[str, dict[str, Any]],
    attempt: int,
) -> dict[str, Any]:
    previous_id = previous_response_id_for_position(
        conv_tasks, target_position, rows_by_task_id
    )
    shared_prefix: str | None = None
    images: list[dict[str, Any]] | None = None
    if target_position == 0:
        shared_prefix = build_shared_case_prefix(task)
        prompt = build_initial_prompt(task)
        images = task["images"]
    elif previous_id:
        prompt = build_incremental_prompt(task)
    else:
        prior_rows = [
            rows_by_task_id[prior_task["task_id"]]
            for prior_task in conv_tasks[:target_position]
            if prior_task["task_id"] in rows_by_task_id
        ]
        shared_prefix = build_shared_case_prefix(task)
        prompt = build_recovery_prompt(
            task, prior_rows, task["all_prior_non_target_turns"]
        )
        images = task["images"]

    cache_key = prompt_cache_key_for_task(task, args.model)
    body = build_responses_body(
        args=args,
        prompt=prompt,
        shared_prefix=shared_prefix,
        images=images,
        previous_response_id=previous_id or None,
        prompt_cache_key=cache_key if args.prompt_cache else None,
    )
    return {
        "task": task,
        "target_position": target_position,
        "attempt": attempt,
        "previous_response_id": previous_id,
        "request": make_batch_request(task, body, attempt),
    }


def next_ready_items(
    args: argparse.Namespace,
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    attempt_counts: dict[str, int],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for conversation_id in sorted(grouped):
        conv_tasks = grouped[conversation_id]
        target_position: int | None = None
        for position, task in enumerate(conv_tasks):
            row = rows_by_task_id.get(task["task_id"])
            if row is None or normalize_text(row.get("status")) != "ok":
                target_position = position
                break
        if target_position is None:
            continue
        task = conv_tasks[target_position]
        current_attempt = attempt_counts.get(task["task_id"], 0)
        if current_attempt >= args.max_retries:
            continue
        items.append(
            build_ready_item(
                args,
                task,
                conv_tasks,
                target_position,
                rows_by_task_id,
                current_attempt + 1,
            )
        )
    return items


def batch_line_error(line: dict[str, Any]) -> str:
    error = line.get("error")
    if error:
        return json.dumps(error, ensure_ascii=False)
    response = line.get("response") or {}
    status_code = response.get("status_code", "")
    body = response.get("body") or {}
    detail = body.get("error", body)
    return f"Batch response status {status_code}: {json.dumps(detail, ensure_ascii=False)}"


def process_batch_record(
    client: Any,
    args: argparse.Namespace,
    record: dict[str, Any],
    manifest: list[dict[str, Any]],
    manifest_path: Path,
    tasks: list[dict[str, Any]],
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    attempt_counts: dict[str, int],
) -> None:
    batch_id = normalize_text(record.get("batch_id"))
    batch = wait_for_batch(client, args, batch_id)
    output_file_id = normalize_text(object_field(batch, "output_file_id", ""))
    error_file_id = normalize_text(object_field(batch, "error_file_id", ""))
    result_lines = parse_batch_file(client, output_file_id)
    result_lines.extend(parse_batch_file(client, error_file_id))
    results_by_custom_id = {
        normalize_text(line.get("custom_id")): line for line in result_lines
    }
    task_by_id = {task["task_id"]: task for task in tasks}
    request_map = record.get("requests", {})
    batch_status = normalize_text(object_field(batch, "status", ""))

    for custom_id, metadata in request_map.items():
        task_id = normalize_text(metadata.get("task_id"))
        task = task_by_id.get(task_id)
        if task is None:
            continue
        existing = rows_by_task_id.get(task_id)
        if existing is not None and normalize_text(existing.get("status")) == "ok":
            continue

        target_position = int(metadata.get("target_position", 0) or 0)
        attempt = int(metadata.get("attempt", 1) or 1)
        attempt_counts[task_id] = max(attempt_counts.get(task_id, 0), attempt)
        conv_tasks = grouped[task["conversation_id"]]
        previous_id = previous_response_id_for_position(
            conv_tasks, target_position, rows_by_task_id
        )
        cache_key = prompt_cache_key_for_task(task, args.model)
        line = results_by_custom_id.get(custom_id)

        if line is None:
            row = result_row(
                task,
                args=args,
                status="error",
                previous_response_id=previous_id,
                cache_key=cache_key,
                error=(
                    f"Batch {batch_id} ended with status {batch_status} but returned "
                    f"no item for {custom_id}"
                ),
            )
        else:
            response = line.get("response") or {}
            status_code = int(response.get("status_code", 0) or 0)
            body = response.get("body") or {}
            if status_code == 200 and isinstance(body, dict):
                raw_output = extract_batch_response_text(body)
                response_id = normalize_text(body.get("id"))
                usage = extract_response_usage(body)
                usage["service_tier_actual"] = "batch"
                try:
                    generated = normalize_generation(raw_output, task)
                    row = result_row(
                        task,
                        args=args,
                        status="ok",
                        raw_output=raw_output,
                        response_id=response_id,
                        previous_response_id=previous_id,
                        cache_key=cache_key,
                        usage=usage,
                        generated=generated,
                    )
                except Exception as exc:
                    row = result_row(
                        task,
                        args=args,
                        status="error",
                        raw_output=raw_output,
                        response_id=response_id,
                        previous_response_id=previous_id,
                        cache_key=cache_key,
                        usage=usage,
                        error=str(exc),
                    )
            else:
                row = result_row(
                    task,
                    args=args,
                    status="error",
                    previous_response_id=previous_id,
                    cache_key=cache_key,
                    error=batch_line_error(line),
                )

        rows_by_task_id[task_id] = row
        # Persist each individual result as soon as it is processed.
        save_outputs(args.output_dir, tasks, rows_by_task_id)

    record["status"] = "completed"
    record["batch_status"] = batch_status
    record["output_file_id"] = output_file_id
    record["error_file_id"] = error_file_id
    record["completed_at"] = now_iso()
    save_batch_manifest(manifest_path, manifest)


def save_local_error(
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    rows_by_task_id: dict[str, dict[str, Any]],
    item: dict[str, Any],
    error: str,
) -> None:
    task = item["task"]
    rows_by_task_id[task["task_id"]] = result_row(
        task,
        args=args,
        status="error",
        previous_response_id=item.get("previous_response_id", ""),
        cache_key=prompt_cache_key_for_task(task, args.model),
        error=error,
    )
    save_outputs(args.output_dir, tasks, rows_by_task_id)


def run_generation(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> None:
    if args.batch_max_requests <= 0 or args.batch_max_bytes <= 0:
        raise ValueError("Batch request and byte limits must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_full_jsonl = args.output_dir / "role_specific_r4_generations_full.jsonl"
    rows_by_task_id = load_existing(output_full_jsonl, args.overwrite)
    grouped = group_tasks(tasks)
    pending = sum(
        1
        for task in tasks
        if normalize_text(rows_by_task_id.get(task["task_id"], {}).get("status"))
        != "ok"
    )
    print(
        f"Total tasks: {len(tasks)} | completed: {len(tasks) - pending} | "
        f"pending: {pending}"
    )
    if args.dry_run:
        for task in tasks[:10]:
            cache_key = prompt_cache_key_for_task(task, args.model)
            print(
                task["task_id"],
                "|", task["target_specialist"],
                "|", task["target_turn_id"],
                "| images", task["image_count"],
                "| cache", cache_key if args.prompt_cache else "disabled",
            )
        return

    client = get_openai_client(args)
    manifest_path = batch_manifest_file(args.output_dir)
    manifest = load_batch_manifest(manifest_path, args.overwrite)
    if args.overwrite:
        save_batch_manifest(manifest_path, manifest)
    attempt_counts: dict[str, int] = {}

    # Resume any submitted batch before creating another one.
    active_records = [
        record
        for record in manifest
        if normalize_text(record.get("status")) != "completed"
        and normalize_text(record.get("generation_mode")) == GENERATION_MODE
        and normalize_text(record.get("model")) == args.model
    ]
    for record in active_records:
        process_batch_record(
            client,
            args,
            record,
            manifest,
            manifest_path,
            tasks,
            grouped,
            rows_by_task_id,
            attempt_counts,
        )

    wave = 0
    while True:
        ready_items = next_ready_items(
            args, grouped, rows_by_task_id, attempt_counts
        )
        if not ready_items:
            break
        wave += 1
        chunks, oversized = chunk_batch_items(
            ready_items,
            args.batch_max_requests,
            args.batch_max_bytes,
        )
        print(
            f"Wave {wave}: {len(ready_items)} ready requests, "
            f"{len(chunks)} batches, {len(oversized)} oversized"
        )

        for item in oversized:
            task_id = item["task"]["task_id"]
            attempt_counts[task_id] = args.max_retries
            save_local_error(
                args,
                tasks,
                rows_by_task_id,
                item,
                "Serialized request exceeds --batch-max-bytes: "
                f"{item.get('serialized_bytes', 0)} bytes",
            )

        for chunk_index, chunk in enumerate(chunks, 1):
            try:
                record = submit_batch_with_retries(
                    client,
                    args,
                    chunk,
                    manifest,
                    manifest_path,
                    wave,
                    chunk_index,
                )
            except Exception as exc:
                for item in chunk:
                    task_id = item["task"]["task_id"]
                    attempt_counts[task_id] = args.max_retries
                    save_local_error(
                        args,
                        tasks,
                        rows_by_task_id,
                        item,
                        str(exc),
                    )
                continue

            for item in chunk:
                attempt_counts[item["task"]["task_id"]] = item["attempt"]
            process_batch_record(
                client,
                args,
                record,
                manifest,
                manifest_path,
                tasks,
                grouped,
                rows_by_task_id,
                attempt_counts,
            )

    save_outputs(args.output_dir, tasks, rows_by_task_id)
    completed = sum(
        normalize_text(rows_by_task_id.get(task["task_id"], {}).get("status"))
        == "ok"
        for task in tasks
    )
    errors = sum(
        normalize_text(rows_by_task_id.get(task["task_id"], {}).get("status"))
        == "error"
        for task in tasks
    )
    print(
        f"Finished: {completed}/{len(tasks)} successful, {errors} errors, "
        f"{len(tasks) - completed - errors} blocked or not submitted"
    )


def main() -> int:
    args = parse_args()
    tasks = build_tasks(args)
    print("Index:", args.index_jsonl)
    print("Evidence root:", args.evidence_root)
    print("Image root:", args.image_root)
    print("Output dir:", args.output_dir)
    print("Model:", args.model)
    print("Service tier: OpenAI Batch API")
    print(
        "Prompt cache:",
        args.prompt_cache,
        "| retention:",
        args.prompt_cache_retention if args.prompt_cache else "disabled",
    )
    print(
        "Batch limits:",
        args.batch_max_requests,
        "requests |",
        args.batch_max_bytes,
        "bytes | completion window:",
        args.completion_window,
    )
    print("Max output tokens:", args.max_output_tokens)
    if tasks:
        print("Top specialists:", ", ".join(tasks[0].get("top_specialists", [])))
    print("Tasks:", len(tasks))
    run_generation(args, tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
