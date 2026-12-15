#!/usr/bin/env python3
"""Run MDTBench role-specific contribution generation with Gemini Batch API.

Experiment design:
- Only the top-ranked canonical specialist roles are evaluated (top 10 by default).
- Requests use the asynchronous Gemini Batch API at batch pricing.
- Each `(case_id, specialist)` remains a true multi-turn conversation: dependent
  specialist turns are submitted in successive batch waves, with prior generated
  model turns reconstructed in the next GenerateContent request.
- The first request places the case summary, full evidence packet, and images in
  an exact per-case prefix shared across specialists, followed by the assigned
  role, its responsibilities, and transcript turns before the target turn.
- Gemini implicit context caching can reuse sufficiently large common prefixes.
- A durable manifest resumes already-submitted jobs without duplicate submission.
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
    from google import genai
except ImportError:  # pragma: no cover
    genai = None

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
DEFAULT_OUTPUT_DIR = ROOT / "downstream/Role-specific/outputs/gemini35_flash_r4_top10"
DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_TOP_N_SPECIALISTS = 10

PROMPT_VERSION = "r4_top10_gemini_implicit_cached_v1"
GENERATION_MODE = "r4_gemini_batch_multiturn_top10_cached_natural_v1"
BATCH_MANIFEST_FILENAME = "gemini_batch_manifest.json"
BATCH_INPUT_DIRNAME = "gemini_batch_inputs"
BATCH_RESULT_DIRNAME = "gemini_batch_results"
BATCH_TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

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
    parser = argparse.ArgumentParser(
        description="Run Gemini 3.5 Flash role-specific MDT generation."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--index-jsonl", type=Path, default=DEFAULT_INDEX_JSONL)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-index-jsonl", type=Path, default=DEFAULT_IMAGE_INDEX_JSONL)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-output-tokens", type=int, default=320)
    parser.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default="minimal",
        help="Gemini thinking level. Minimal most closely matches reasoning disabled.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--service-tier",
        choices=["batch"],
        default="batch",
        help="Compatibility metadata field; requests are submitted by Batch API.",
    )
    parser.add_argument(
        "--request-timeout-sec",
        type=float,
        default=900.0,
        help="Timeout used by individual SDK upload, create, get, and download calls.",
    )
    parser.add_argument(
        "--batch-poll-sec",
        type=float,
        default=60.0,
        help="Seconds between Batch API status checks.",
    )
    parser.add_argument(
        "--batch-timeout-sec",
        type=float,
        default=176400.0,
        help="Maximum time to wait for one batch job (default: 49 hours).",
    )
    parser.add_argument(
        "--file-poll-sec",
        type=float,
        default=5.0,
        help="Seconds between uploaded Batch input file readiness checks.",
    )
    parser.add_argument(
        "--file-ready-timeout-sec",
        type=float,
        default=3600.0,
        help="Maximum time to wait for an uploaded Batch input file to become ACTIVE.",
    )
    parser.add_argument(
        "--batch-max-requests",
        type=int,
        default=500,
        help="Maximum requests per uploaded JSONL batch file.",
    )
    parser.add_argument(
        "--batch-max-input-mb",
        type=float,
        default=1800.0,
        help="Maximum local JSONL input size per batch; Gemini hard limit is 2 GB.",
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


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
    return {"inline_data": {"mime_type": mime, "data": data}}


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

def get_gemini_client(args: argparse.Namespace) -> Any:
    if genai is None:
        raise RuntimeError(
            "Google GenAI SDK is not installed. Install google-genai>=2.6.0."
        )
    api_key = API_KEY
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": int(args.request_timeout_sec * 1000)},
    )
    if not hasattr(client, "batches") or not hasattr(client, "files"):
        raise RuntimeError(
            "Installed google-genai does not expose the Batch and File APIs; "
            "upgrade google-genai and rerun."
        )
    return client


def object_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def object_field_any(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        found = object_field(value, name, None)
        if found is not None:
            return found
    return default


def enum_name(value: Any) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None)
    return normalize_text(name or value)


def extract_response_text(response: Any) -> str:
    try:
        text = object_field(response, "text", "")
    except Exception:
        text = ""
    if text:
        return str(text).strip()

    parts: list[str] = []
    candidates = object_field(response, "candidates", []) or []
    for candidate in candidates[:1]:
        content = object_field(candidate, "content", {}) or {}
        for part in object_field(content, "parts", []) or []:
            if object_field(part, "thought", False):
                continue
            text = object_field(part, "text", "")
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


def extract_response_usage(response: Any) -> dict[str, Any]:
    usage = object_field_any(response, "usage_metadata", "usageMetadata")
    if usage is None:
        return {}
    input_tokens = int(object_field_any(
        usage, "prompt_token_count", "promptTokenCount", default=0
    ) or 0)
    cached_tokens = int(object_field_any(
        usage, "cached_content_token_count", "cachedContentTokenCount", default=0
    ) or 0)
    output_tokens = int(object_field_any(
        usage, "candidates_token_count", "candidatesTokenCount", default=0
    ) or 0)
    reasoning_tokens = int(object_field_any(
        usage, "thoughts_token_count", "thoughtsTokenCount", default=0
    ) or 0)
    total_tokens = int(object_field_any(
        usage, "total_token_count", "totalTokenCount", default=0
    ) or 0)
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_input_tokens": 0,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "cache_hit_rate": (cached_tokens / input_tokens) if input_tokens else 0.0,
        "service_tier_actual": "batch",
    }


def previous_successful_row(
    task: dict[str, Any],
    conversation_tasks: list[dict[str, Any]],
    rows_by_task_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    previous: dict[str, Any] | None = None
    for candidate in conversation_tasks:
        if candidate["task_id"] == task["task_id"]:
            return previous
        row = rows_by_task_id.get(candidate["task_id"])
        if row is not None and normalize_text(row.get("status")) == "ok":
            previous = row
    return previous


def generated_row_text(row: dict[str, Any]) -> str:
    return normalize_text(row.get("raw_output") or row.get("generated_contribution"))


def build_first_user_parts(
    task: dict[str, Any], args: argparse.Namespace
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"text": build_shared_case_prefix(task)}]
    if args.send_images:
        parts.extend(build_image_inputs(task["images"], args.max_images_per_case))
    parts.append({"text": build_initial_prompt(task)})
    return parts


def build_batch_contents(
    task: dict[str, Any],
    conversation_tasks: list[dict[str, Any]],
    rows_by_task_id: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    first_task = conversation_tasks[0]
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": build_first_user_parts(first_task, args)}
    ]
    if task["task_id"] == first_task["task_id"]:
        return contents

    for index, prior_task in enumerate(conversation_tasks):
        if prior_task["task_id"] == task["task_id"]:
            break
        prior_row = rows_by_task_id.get(prior_task["task_id"])
        if prior_row is None or normalize_text(prior_row.get("status")) != "ok":
            raise ValueError(
                f"missing successful prior turn {prior_task['task_id']}"
            )
        prior_output = generated_row_text(prior_row)
        if not prior_output:
            raise ValueError(
                f"empty successful prior turn {prior_task['task_id']}"
            )
        contents.append({"role": "model", "parts": [{"text": prior_output}]})
        next_task = conversation_tasks[index + 1]
        contents.append({
            "role": "user",
            "parts": [{"text": build_incremental_prompt(next_task)}],
        })
        if next_task["task_id"] == task["task_id"]:
            break
    return contents


def build_batch_request(
    task: dict[str, Any],
    conversation_tasks: list[dict[str, Any]],
    rows_by_task_id: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "contents": build_batch_contents(
            task, conversation_tasks, rows_by_task_id, args
        ),
        "system_instruction": {"parts": [{"text": ROLE_SYSTEM_PROMPT}]},
        "generation_config": {
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "thinking_config": {
                "thinking_level": args.thinking_level.upper(),
            },
            "response_modalities": ["TEXT"],
        },
    }


def load_batch_manifest(path: Path, overwrite: bool = False) -> dict[str, Any]:
    if overwrite and path.exists():
        previous = read_json(path)
        if previous.get("active_batches"):
            raise RuntimeError(
                "Cannot use --overwrite while the manifest contains active batch "
                "jobs. Rerun without --overwrite to retrieve them first."
            )
    if overwrite or not path.exists():
        return {
            "manifest_version": 1,
            "generation_mode": GENERATION_MODE,
            "active_batches": [],
            "completed_batches": [],
        }
    try:
        manifest = read_json(path)
    except Exception as exc:
        raise RuntimeError(f"Cannot read batch manifest {path}: {exc}") from exc
    if normalize_text(manifest.get("generation_mode")) != GENERATION_MODE:
        raise RuntimeError(
            f"Batch manifest generation_mode mismatch in {path}; use a new "
            "output directory or --overwrite."
        )
    manifest.setdefault("active_batches", [])
    manifest.setdefault("completed_batches", [])
    return manifest


def save_batch_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = now_iso()
    write_json(path, manifest)


class NonRetryableBatchError(RuntimeError):
    pass


def api_call_with_retries(
    func: Any,
    *,
    args: argparse.Namespace,
    description: str,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            return func()
        except NonRetryableBatchError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt < args.max_retries:
                delay = args.retry_sleep_sec * (2 ** (attempt - 1))
                print(f"{description} failed ({exc}); retrying in {delay:.1f}s")
                time.sleep(delay)
    raise RuntimeError(
        f"{description} failed after {args.max_retries} attempts: {last_error}"
    )


def create_batch_job(
    client: Any,
    *,
    model: str,
    uploaded_name: str,
    display_name: str,
) -> Any:
    try:
        return client.batches.create(
            model=model,
            src=uploaded_name,
            config={"display_name": display_name},
        )
    except Exception as exc:
        message = str(exc)
        if "FAILED_PRECONDITION" in message or "Precondition check failed" in message:
            raise NonRetryableBatchError(
                "Gemini rejected Batch creation after the uploaded input file "
                "became ACTIVE. Gemini Batch has no free tier: verify that paid "
                "billing and Batch API access are enabled for this API key project. "
                "If billing is already enabled, verify the project Batch quota and "
                f"input-file eligibility. Original error: {message}"
            ) from exc
        raise


def find_batch_by_display_name(client: Any, display_name: str) -> Any | None:
    try:
        for job in client.batches.list(config={"page_size": 100}):
            if normalize_text(object_field(job, "display_name", "")) == display_name:
                return job
    except Exception:
        return None
    return None


def wait_for_uploaded_file_active(
    client: Any,
    file_name: str,
    entry: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
) -> Any:
    deadline = time.monotonic() + args.file_ready_timeout_sec
    last_state = ""
    while True:
        uploaded = api_call_with_retries(
            lambda: client.files.get(name=file_name),
            args=args,
            description=f"get uploaded file {file_name}",
        )
        state = enum_name(object_field(uploaded, "state"))
        entry["uploaded_file_state"] = state
        entry["uploaded_file_last_checked_at"] = now_iso()
        save_batch_manifest(manifest_path, manifest)
        if state != last_state:
            print(f"{file_name}: {state or 'UNKNOWN_FILE_STATE'}")
            last_state = state
        if state == "ACTIVE":
            entry["state"] = "FILE_ACTIVE"
            save_batch_manifest(manifest_path, manifest)
            return uploaded
        if state == "FAILED":
            error = batch_error_text(object_field(uploaded, "error"))
            raise RuntimeError(
                f"Uploaded Gemini batch file {file_name} failed processing: {error}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for uploaded Gemini batch file {file_name} "
                "to become ACTIVE; rerun to resume the readiness check."
            )
        time.sleep(args.file_poll_sec)


def ensure_batch_submitted(
    client: Any,
    entry: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
) -> Any:
    batch_name = normalize_text(entry.get("batch_name"))
    if batch_name:
        return api_call_with_retries(
            lambda: client.batches.get(name=batch_name),
            args=args,
            description=f"get batch {batch_name}",
        )

    input_path = Path(entry["input_path"])
    uploaded_name = normalize_text(entry.get("uploaded_file_name"))
    if not uploaded_name:
        uploaded = api_call_with_retries(
            lambda: client.files.upload(
                file=str(input_path),
                config={
                    "display_name": input_path.stem,
                    "mime_type": "jsonl",
                },
            ),
            args=args,
            description=f"upload {input_path.name}",
        )
        uploaded_name = normalize_text(object_field(uploaded, "name", ""))
        if not uploaded_name:
            raise RuntimeError(f"File API returned no name for {input_path}")
        entry["uploaded_file_name"] = uploaded_name
        entry["state"] = "FILE_UPLOADED"
        save_batch_manifest(manifest_path, manifest)

    wait_for_uploaded_file_active(
        client, uploaded_name, entry, manifest, manifest_path, args
    )

    display_name = normalize_text(entry["display_name"])
    existing_job = find_batch_by_display_name(client, display_name)
    if existing_job is None:
        existing_job = api_call_with_retries(
            lambda: create_batch_job(
                client,
                model=args.model,
                uploaded_name=uploaded_name,
                display_name=display_name,
            ),
            args=args,
            description=f"create batch {display_name}",
        )
    batch_name = normalize_text(object_field(existing_job, "name", ""))
    if not batch_name:
        raise RuntimeError(f"Batch API returned no name for {display_name}")
    entry["batch_name"] = batch_name
    entry["state"] = enum_name(object_field(existing_job, "state")) or "SUBMITTED"
    entry["submitted_at"] = entry.get("submitted_at") or now_iso()
    save_batch_manifest(manifest_path, manifest)
    print(f"Submitted {batch_name}: {len(entry['task_ids'])} requests")
    return existing_job


def poll_batch_job(
    client: Any,
    entry: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
) -> Any:
    deadline = time.monotonic() + args.batch_timeout_sec
    batch_name = normalize_text(entry["batch_name"])
    last_state = ""
    while True:
        job = api_call_with_retries(
            lambda: client.batches.get(name=batch_name),
            args=args,
            description=f"poll batch {batch_name}",
        )
        state = enum_name(object_field(job, "state"))
        entry["state"] = state
        entry["last_polled_at"] = now_iso()
        save_batch_manifest(manifest_path, manifest)
        if state != last_state:
            print(f"{batch_name}: {state}")
            last_state = state
        if state in BATCH_TERMINAL_STATES:
            return job
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {batch_name}; rerun to resume polling it."
            )
        time.sleep(args.batch_poll_sec)


def batch_error_text(error: Any) -> str:
    if error is None:
        return "unknown Gemini batch error"
    code = object_field(error, "code", "")
    message = normalize_text(object_field(error, "message", ""))
    details = object_field(error, "details", None)
    pieces = [str(code) if code not in (None, "") else "", message]
    if details:
        pieces.append(normalize_text(details))
    return ": ".join(piece for piece in pieces if piece) or normalize_text(error)


def download_batch_result(
    client: Any,
    job: Any,
    entry: dict[str, Any],
    args: argparse.Namespace,
) -> bytes:
    destination = object_field(job, "dest")
    file_name = normalize_text(object_field(destination, "file_name", ""))
    if not file_name:
        raise RuntimeError(
            f"Succeeded batch {entry.get('batch_name')} has no result file"
        )
    content = api_call_with_retries(
        lambda: client.files.download(file=file_name),
        args=args,
        description=f"download result {file_name}",
    )
    if not isinstance(content, (bytes, bytearray)):
        raise RuntimeError(f"Unexpected result type for {file_name}: {type(content)}")
    result_path = Path(entry["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = result_path.with_suffix(result_path.suffix + ".tmp")
    tmp.write_bytes(bytes(content))
    tmp.replace(result_path)
    entry["result_file_name"] = file_name
    entry["result_path"] = str(result_path)
    return bytes(content)


def parse_batch_result_lines(content: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            rows.append({
                "error": {
                    "message": f"Malformed batch result line {line_number}: {exc}"
                }
            })
            continue
        rows.append(value if isinstance(value, dict) else {
            "error": {"message": f"Non-object batch result line {line_number}"}
        })
    return rows


def response_payload_from_result(value: dict[str, Any]) -> Any | None:
    response = object_field(value, "response", None)
    if response is not None:
        return response
    if object_field(value, "candidates", None) is not None:
        return value
    return None


def result_key(value: dict[str, Any]) -> str:
    key = normalize_text(object_field(value, "key", ""))
    if key:
        return key
    metadata = object_field(value, "metadata", {}) or {}
    return normalize_text(object_field(metadata, "key", ""))


def response_id_from_payload(response: Any, entry: dict[str, Any], task_id: str) -> str:
    response_id = normalize_text(object_field_any(
        response, "response_id", "responseId", default=""
    ))
    if response_id:
        return response_id
    return f"{normalize_text(entry.get('batch_name'))}:{task_id}"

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
        "provider": "google_gemini",
        "reasoning_effort": args.thinking_level,
        "response_verbosity": "prompt_controlled",
        "thinking_level": args.thinking_level,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
        "service_tier_requested": args.service_tier,
        "service_tier_actual": normalize_text(
            usage.get("service_tier_actual", "")
        ),
        "request_timeout_sec": args.request_timeout_sec,
        "prompt_cache_enabled": True,
        "prompt_cache_retention": "implicit_provider_managed",
        "prompt_cache_key": cache_key,
        "cache_mode": "implicit",
        "status": status,
        "error": error,
        "response_id": response_id,
        "previous_response_id": previous_response_id,
        "interaction_id": "",
        "previous_interaction_id": "",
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


def task_previous_response_id(
    task: dict[str, Any],
    conversation_tasks: list[dict[str, Any]],
    rows_by_task_id: dict[str, dict[str, Any]],
) -> str:
    row = previous_successful_row(task, conversation_tasks, rows_by_task_id)
    if row is None:
        return ""
    return normalize_text(row.get("response_id"))


def mark_entry_completed(
    entry: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    entry["completed_at"] = now_iso()
    entry_id = normalize_text(entry.get("entry_id"))
    manifest["active_batches"] = [
        item for item in manifest.get("active_batches", [])
        if normalize_text(item.get("entry_id")) != entry_id
    ]
    completed = manifest.setdefault("completed_batches", [])
    completed.append(dict(entry))
    save_batch_manifest(manifest_path, manifest)


def save_error_for_task(
    task: dict[str, Any],
    *,
    error: str,
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    response_id: str = "",
    usage: dict[str, Any] | None = None,
    persist: bool = True,
) -> None:
    previous_id = task_previous_response_id(
        task, grouped[task["conversation_id"]], rows_by_task_id
    )
    row = result_row(
        task,
        args=args,
        status="error",
        response_id=response_id,
        previous_response_id=previous_id,
        cache_key=prompt_cache_key_for_task(task, args.model),
        usage=usage or {"service_tier_actual": "batch"},
        error=error,
    )
    rows_by_task_id[task["task_id"]] = row
    if persist:
        save_outputs(args.output_dir, tasks, rows_by_task_id)


def process_batch_entry(
    client: Any,
    job: Any,
    entry: dict[str, Any],
    *,
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    task_lookup = {task["task_id"]: task for task in tasks}
    state = enum_name(object_field(job, "state"))
    entry["state"] = state

    if state != "JOB_STATE_SUCCEEDED":
        error = batch_error_text(object_field(job, "error"))
        for task_id in entry["task_ids"]:
            task = task_lookup[task_id]
            save_error_for_task(
                task,
                error=f"Gemini batch {state}: {error}",
                args=args,
                tasks=tasks,
                grouped=grouped,
                rows_by_task_id=rows_by_task_id,
                persist=False,
            )
        save_outputs(args.output_dir, tasks, rows_by_task_id)
        mark_entry_completed(entry, manifest, manifest_path)
        return

    content = download_batch_result(client, job, entry, args)
    result_rows = parse_batch_result_lines(content)
    task_ids = list(entry["task_ids"])
    task_id_set = set(task_ids)
    seen: set[str] = set()

    for index, value in enumerate(result_rows):
        key = result_key(value)
        task_id = key if key in task_id_set else ""
        if not task_id and index < len(task_ids):
            task_id = task_ids[index]
        if not task_id or task_id in seen:
            continue
        seen.add(task_id)
        task = task_lookup[task_id]

        existing = rows_by_task_id.get(task_id)
        if existing is not None and normalize_text(existing.get("status")) == "ok":
            continue

        response = response_payload_from_result(value)
        if response is None:
            error = batch_error_text(object_field(value, "error"))
            save_error_for_task(
                task,
                error=f"Gemini batch item failed: {error}",
                args=args,
                tasks=tasks,
                grouped=grouped,
                rows_by_task_id=rows_by_task_id,
            )
            continue

        raw_output = extract_response_text(response)
        usage = extract_response_usage(response)
        response_id = response_id_from_payload(response, entry, task_id)
        previous_id = task_previous_response_id(
            task, grouped[task["conversation_id"]], rows_by_task_id
        )
        try:
            generated = normalize_generation(raw_output, task)
            row = result_row(
                task,
                args=args,
                status="ok",
                raw_output=raw_output,
                response_id=response_id,
                previous_response_id=previous_id,
                cache_key=prompt_cache_key_for_task(task, args.model),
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
                cache_key=prompt_cache_key_for_task(task, args.model),
                usage=usage,
                error=str(exc),
            )
        rows_by_task_id[task_id] = row
        save_outputs(args.output_dir, tasks, rows_by_task_id)

    for task_id in task_ids:
        if task_id in seen:
            continue
        task = task_lookup[task_id]
        save_error_for_task(
            task,
            error="Gemini batch result file contained no result for this request",
            args=args,
            tasks=tasks,
            grouped=grouped,
            rows_by_task_id=rows_by_task_id,
        )

    mark_entry_completed(entry, manifest, manifest_path)


def next_ready_tasks(
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    attempts_by_task_id: dict[str, int],
    max_retries: int,
    active_task_ids: set[str],
) -> list[dict[str, Any]]:
    ready: list[dict[str, Any]] = []
    for conversation_tasks in grouped.values():
        for task in conversation_tasks:
            row = rows_by_task_id.get(task["task_id"])
            if row is not None and normalize_text(row.get("status")) == "ok":
                continue
            if task["task_id"] in active_task_ids:
                break
            if attempts_by_task_id.get(task["task_id"], 0) >= max_retries:
                break
            ready.append(task)
            break
    return ready


def new_batch_entry(
    *,
    input_path: Path,
    result_path: Path,
    task_ids: list[str],
    input_bytes: int,
    wave: int,
    part: int,
    attempts_by_task_id: dict[str, int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    identity = "\0".join([
        GENERATION_MODE,
        args.model,
        str(wave),
        str(part),
        now_iso(),
        *task_ids,
    ])
    entry_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return {
        "entry_id": entry_id,
        "display_name": f"mdt-role-{entry_id}",
        "generation_mode": GENERATION_MODE,
        "model": args.model,
        "wave": wave,
        "part": part,
        "task_ids": task_ids,
        "attempt_by_task_id": {
            task_id: attempts_by_task_id.get(task_id, 0)
            for task_id in task_ids
        },
        "request_count": len(task_ids),
        "input_bytes": input_bytes,
        "input_path": str(input_path),
        "result_path": str(result_path),
        "uploaded_file_name": "",
        "batch_name": "",
        "state": "PREPARED",
        "created_at": now_iso(),
    }


def prepare_batch_files(
    ready_tasks: list[dict[str, Any]],
    *,
    wave: int,
    args: argparse.Namespace,
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    attempts_by_task_id: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if args.batch_max_requests <= 0:
        raise ValueError("--batch-max-requests must be positive")
    max_bytes = int(args.batch_max_input_mb * 1024 * 1024)
    if max_bytes <= 0 or max_bytes >= 2 * 1024 * 1024 * 1024:
        raise ValueError("--batch-max-input-mb must be > 0 and below 2048")

    input_dir = args.output_dir / BATCH_INPUT_DIRNAME
    result_dir = args.output_dir / BATCH_RESULT_DIRNAME
    input_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    entries: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    handle: Any = None
    current_path: Path | None = None
    current_result_path: Path | None = None
    current_task_ids: list[str] = []
    current_bytes = 0
    part = 0

    def close_current() -> None:
        nonlocal handle, current_path, current_result_path
        nonlocal current_task_ids, current_bytes, part
        if handle is None or current_path is None or current_result_path is None:
            return
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        entries.append(new_batch_entry(
            input_path=current_path,
            result_path=current_result_path,
            task_ids=list(current_task_ids),
            input_bytes=current_bytes,
            wave=wave,
            part=part,
            attempts_by_task_id=attempts_by_task_id,
            args=args,
        ))
        handle = None
        current_path = None
        current_result_path = None
        current_task_ids = []
        current_bytes = 0

    for task in ready_tasks:
        task_id = task["task_id"]
        try:
            request = build_batch_request(
                task,
                grouped[task["conversation_id"]],
                rows_by_task_id,
                args,
            )
            line = (
                json.dumps(
                    {"key": task_id, "request": request},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
        except Exception as exc:
            errors[task_id] = f"Cannot build Gemini batch request: {exc}"
            continue

        if len(line) > max_bytes:
            errors[task_id] = (
                f"Single request is {len(line) / (1024 * 1024):.1f} MB, above "
                f"--batch-max-input-mb={args.batch_max_input_mb}."
            )
            continue

        needs_new_file = (
            handle is None
            or len(current_task_ids) >= args.batch_max_requests
            or current_bytes + len(line) > max_bytes
        )
        if needs_new_file:
            close_current()
            part += 1
            current_path = input_dir / (
                f"gemini_{run_stamp}_wave_{wave:03d}_part_{part:04d}.jsonl"
            )
            current_result_path = result_dir / (
                f"gemini_{run_stamp}_wave_{wave:03d}_part_{part:04d}.jsonl"
            )
            handle = current_path.open("wb")
        handle.write(line)
        current_task_ids.append(task_id)
        current_bytes += len(line)

    close_current()
    return entries, errors


def execute_batch_entries(
    client: Any,
    entries: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    grouped: dict[str, list[dict[str, Any]]],
    rows_by_task_id: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    jobs: dict[str, Any] = {}
    for entry in entries:
        try:
            jobs[entry["entry_id"]] = ensure_batch_submitted(
                client, entry, manifest, manifest_path, args
            )
        except NonRetryableBatchError as exc:
            entry["state"] = "PRECONDITION_FAILED"
            entry["error"] = str(exc)
            save_batch_manifest(manifest_path, manifest)
            raise
        except Exception as exc:
            task_lookup = {task["task_id"]: task for task in tasks}
            for task_id in entry["task_ids"]:
                save_error_for_task(
                    task_lookup[task_id],
                    error=str(exc),
                    args=args,
                    tasks=tasks,
                    grouped=grouped,
                    rows_by_task_id=rows_by_task_id,
                    persist=False,
                )
            save_outputs(args.output_dir, tasks, rows_by_task_id)
            entry["state"] = "SUBMISSION_FAILED"
            entry["error"] = str(exc)
            mark_entry_completed(entry, manifest, manifest_path)

    for entry in entries:
        if entry["entry_id"] not in jobs:
            continue
        job = poll_batch_job(
            client, entry, manifest, manifest_path, args
        )
        process_batch_entry(
            client,
            job,
            entry,
            args=args,
            tasks=tasks,
            grouped=grouped,
            rows_by_task_id=rows_by_task_id,
            manifest=manifest,
            manifest_path=manifest_path,
        )


def run_generation(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_full_jsonl = args.output_dir / "role_specific_r4_generations_full.jsonl"
    rows_by_task_id = load_existing(output_full_jsonl, args.overwrite)
    grouped = group_tasks(tasks)
    task_lookup = {task["task_id"]: task for task in tasks}
    manifest_path = args.output_dir / BATCH_MANIFEST_FILENAME
    manifest = load_batch_manifest(manifest_path, args.overwrite)
    manifest_model = normalize_text(manifest.get("model"))
    if manifest.get("active_batches") and manifest_model and manifest_model != args.model:
        raise RuntimeError(
            f"Active batches use model {manifest_model}, not {args.model}. "
            "Resume with the original --model value."
        )
    manifest["model"] = args.model
    save_batch_manifest(manifest_path, manifest)

    pending = sum(1 for task in tasks if task["task_id"] not in rows_by_task_id)
    print(
        f"Total tasks: {len(tasks)} | completed: {len(tasks) - pending} "
        f"| pending: {pending}"
    )
    if args.dry_run:
        for task in tasks[:10]:
            cache_key = prompt_cache_key_for_task(task, args.model)
            print(
                task["task_id"],
                "|", task["target_specialist"],
                "|", task["target_turn_id"],
                "| images", task["image_count"],
                "| cache", cache_key,
            )
        return

    client = get_gemini_client(args)
    attempts_by_task_id: dict[str, int] = {}

    active_entries = list(manifest.get("active_batches", []))
    if active_entries:
        active_ids = {
            task_id for entry in active_entries for task_id in entry.get("task_ids", [])
        }
        unknown = active_ids - set(task_lookup)
        if unknown:
            raise RuntimeError(
                "Active batch manifest contains tasks outside the current run: "
                + ", ".join(sorted(unknown)[:5])
            )
        for entry in active_entries:
            for task_id, attempt in entry.get("attempt_by_task_id", {}).items():
                attempts_by_task_id[task_id] = max(
                    attempts_by_task_id.get(task_id, 0), int(attempt or 0)
                )
        print(f"Resuming {len(active_entries)} previously submitted/prepared batches")
        execute_batch_entries(
            client,
            active_entries,
            args=args,
            tasks=tasks,
            grouped=grouped,
            rows_by_task_id=rows_by_task_id,
            manifest=manifest,
            manifest_path=manifest_path,
        )

    wave = 0
    while True:
        active_task_ids = {
            task_id
            for entry in manifest.get("active_batches", [])
            for task_id in entry.get("task_ids", [])
        }
        ready = next_ready_tasks(
            grouped,
            rows_by_task_id,
            attempts_by_task_id,
            args.max_retries,
            active_task_ids,
        )
        if not ready:
            break
        wave += 1
        for task in ready:
            task_id = task["task_id"]
            attempts_by_task_id[task_id] = attempts_by_task_id.get(task_id, 0) + 1
        print(f"Preparing batch wave {wave}: {len(ready)} dependent conversation turns")
        entries, preparation_errors = prepare_batch_files(
            ready,
            wave=wave,
            args=args,
            grouped=grouped,
            rows_by_task_id=rows_by_task_id,
            attempts_by_task_id=attempts_by_task_id,
        )
        for task_id, error in preparation_errors.items():
            save_error_for_task(
                task_lookup[task_id],
                error=error,
                args=args,
                tasks=tasks,
                grouped=grouped,
                rows_by_task_id=rows_by_task_id,
                persist=False,
            )
        if preparation_errors:
            save_outputs(args.output_dir, tasks, rows_by_task_id)
        if entries:
            manifest["active_batches"].extend(entries)
            save_batch_manifest(manifest_path, manifest)
            execute_batch_entries(
                client,
                entries,
                args=args,
                tasks=tasks,
                grouped=grouped,
                rows_by_task_id=rows_by_task_id,
                manifest=manifest,
                manifest_path=manifest_path,
            )

    for conversation_tasks in grouped.values():
        blocking_task_id = ""
        for task in conversation_tasks:
            row = rows_by_task_id.get(task["task_id"])
            if row is not None and normalize_text(row.get("status")) == "ok":
                continue
            if row is None:
                reason = (
                    f"Blocked by failed prior specialist turn {blocking_task_id}"
                    if blocking_task_id
                    else "No successful Gemini batch result after retries"
                )
                save_error_for_task(
                    task,
                    error=reason,
                    args=args,
                    tasks=tasks,
                    grouped=grouped,
                    rows_by_task_id=rows_by_task_id,
                    persist=False,
                )
            if not blocking_task_id:
                blocking_task_id = task["task_id"]

    save_outputs(args.output_dir, tasks, rows_by_task_id)


def main() -> int:
    args = parse_args()
    tasks = build_tasks(args)
    print("Index:", args.index_jsonl)
    print("Evidence root:", args.evidence_root)
    print("Image root:", args.image_root)
    print("Output dir:", args.output_dir)
    print("Model:", args.model)
    print(
        "Inference: Gemini Batch API",
        "| SDK request timeout:",
        args.request_timeout_sec,
        "seconds",
    )
    print(
        "Batch polling:", args.batch_poll_sec, "seconds",
        "| batch timeout:", args.batch_timeout_sec, "seconds",
    )
    print("Context cache: Gemini implicit caching (provider managed)")
    print("Thinking level:", args.thinking_level, "| temperature:", args.temperature)
    print("Max output tokens:", args.max_output_tokens)
    if tasks:
        print("Top specialists:", ", ".join(tasks[0].get("top_specialists", [])))
    print("Tasks:", len(tasks))
    run_generation(args, tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
