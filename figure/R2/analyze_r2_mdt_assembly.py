from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import re
import textwrap
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import hamming_loss as sklearn_hamming_loss


PROJECT_ROOT = Path("/srv2/pwan0442/mdt-genai")
ASSEMBLY_DIR = PROJECT_ROOT / "downstream" / "assembly"
OUTPUTS_DIR = ASSEMBLY_DIR / "outputs"
INDEX_PATH = PROJECT_ROOT / "MDTBench_dataset" / "runs" / "2025" / "mdt_index.jsonl"
R2_DIR = PROJECT_ROOT / "plot" / "R2"
TABLES_DIR = R2_DIR / "tables"
FIGURES_DIR = R2_DIR / "figures"
LOGS_DIR = R2_DIR / "logs"

BOOTSTRAP_ITERATIONS = 1000
RANDOM_SEED = 42
TOP_ROLE_COUNT = 12
SPARSE_BIN_THRESHOLD = 30
EXCLUDED_REFERENCE_ROLES = {"chair"}
PREFERRED_MODEL_ORDER: list[str] = []

FAMILY_COLORS = {
    "Closed-source general": "#0072B2",
    "Open-source general": "#E69F00",
    "Medical LVLM": "#CC79A7",
    "Medical LLM": "#009E73",
    "Other": "#6B6B6B",
}
TEAM_BIN_ORDER = ["4", "5", "6", "7", "8", ">=9"]
ALL_TEAM_BIN_ORDER = ["<4", *TEAM_BIN_ORDER]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# Ordered from specific to broad. Rules are applied after exact aliases.
CANONICAL_ROLE_ALIASES: dict[str, list[str]] = {
    "Interventional Radiology": [
        "interventional radiology", "interventional radiologist", "ir",
        "image guided intervention", "vascular interventional radiology",
        "interventional neuroradiology", "neurointerventional radiology",
        "neuro interventional radiology", "pediatric interventional radiology",
    ],
    "Radiation Oncology": [
        "radiation oncology", "radiation oncologist", "radiotherapy",
        "radiation therapy", "radiation medicine", "radiation oncology specialist",
    ],
    "Breast Surgery": [
        "breast surgery", "breast surgeon", "breast surgical oncologist",
        "breast oncology surgeon", "breast surgical oncology",
    ],
    "Thoracic Surgery": [
        "thoracic surgery", "thoracic surgeon", "cardiothoracic surgeon",
        "cardiothoracic surgery", "chest surgeon", "pediatric thoracic surgery",
        "thoracic transplant surgery", "lung transplant", "lung transplantation",
    ],
    "Neurosurgery": [
        "neurosurgery", "neurosurgeon", "neuro oncology surgery", "brain surgeon",
        "pediatric neurosurgery", "paediatric neurosurgery", "spinal surgery",
        "spine surgery", "orthopaedic spine surgery", "orthopedic spine surgery",
    ],
    "Hepatobiliary Surgery": [
        "hepatobiliary surgery", "hpb surgery", "hepatopancreatobiliary surgery",
        "hepato pancreato biliary surgery",
    ],
    "Colorectal Surgery": ["colorectal surgery", "colorectal surgeon"],
    "Surgical Oncology": [
        "surgical oncology", "surgical oncologist", "oncology surgery", "cancer surgeon",
        "orthopedic oncology surgery", "orthopaedic oncology", "orthopedic oncology",
    ],
    "Gynecologic Oncology": [
        "gynecologic oncology", "gynaecologic oncology", "gynecological oncology",
        "gynaecological oncology", "gynecologic oncology surgery",
        "gynaecologic oncology surgery", "gynaecological surgery",
    ],
    "Medical Genetics": [
        "medical genetics", "clinical genetics", "clinical geneticist", "geneticist",
        "molecular genetics", "genetic counseling", "genetic counselling",
        "genetics counseling", "metabolic genetics", "metabolism genetics",
        "mitochondrial disease specialist", "mitochondrial medicine",
    ],
    "Nuclear Medicine": [
        "nuclear medicine", "nuclear medicine physician", "pet specialist",
        "pet ct specialist", "molecular imaging",
    ],
    "Medical Oncology": [
        "medical oncology", "medical oncologist", "oncology", "oncologist",
        "clinical oncology", "systemic therapy", "chemotherapy specialist",
        "immunotherapy specialist", "pediatric oncology", "paediatric oncology",
        "pediatric neuro oncology", "hematology oncology", "haematology oncology",
        "breast oncology",
    ],
    "Pathology": [
        "pathology", "pathologist", "histopathology", "histopathologist",
        "pathology specialist", "anatomical pathology", "molecular pathology",
        "molecular pathology genomics", "cytopathology", "neuropathology",
        "dermatopathology", "clinical pathology", "hematopathology",
    ],
    "Radiology": [
        "radiology", "radiologist", "diagnostic radiology", "imaging specialist",
        "medical imaging", "neuroradiology", "diagnostic neuroradiology",
        "thoracic radiology", "cardiothoracic radiology", "breast radiology",
        "genitourinary radiology", "paediatric radiology", "pediatric radiology",
        "skeletal radiology", "neuroimaging", "ocular imaging radiology",
        "ophthalmic imaging",
    ],
    "General Surgery": [
        "general surgery", "general surgeon", "surgery", "surgeon", "gi surgery",
        "gastrointestinal surgery", "surgical gastroenterology", "upper gi surgery",
        "bariatric surgery", "laparoscopic surgery", "minimally invasive surgery",
        "endocrine surgery", "thyroid surgery", "trauma surgery",
    ],
    "Neurology": [
        "neurology", "neurologist", "neuro oncology", "neuro oncologist",
        "stroke neurology", "vascular neurology", "stroke medicine", "stroke physician",
        "movement disorders neurology", "neuromuscular neurology", "neuromuscular medicine",
        "pediatric neurology", "paediatric neurology", "epileptology",
        "neuroimmunology", "sleep medicine", "neurology sleep medicine",
    ],
    "Urology": [
        "urology", "urologist", "urologic oncology", "uro oncology",
        "genitourinary oncology", "reconstructive urology", "urology andrology",
        "pediatric urology", "urogynecology", "pelvic floor disorders",
    ],
    "Pulmonology": [
        "pulmonology", "pulmonologist", "pulmonary medicine", "chest physician",
        "interventional pulmonology", "pediatric pulmonology", "sleep pulmonology",
    ],
    "Respiratory Medicine": [
        "respiratory medicine", "respiratory physician", "respiratory specialist",
        "respiratory therapy", "pulmonary rehabilitation",
    ],
    "Gastroenterology": [
        "gastroenterology", "gastroenterologist", "medical gastroenterology",
        "gastroenterology endoscopy", "endoscopy", "inflammatory bowel disease specialist",
        "pediatric gastroenterology", "paediatric gastroenterology",
        "pediatric gastroenterology hepatology",
    ],
    "Hepatology": [
        "hepatology", "hepatologist", "transplant hepatology", "pediatric hepatology",
        "gastroenterology hepatology",
    ],
    "Endocrinology": [
        "endocrinology", "endocrinologist", "adult endocrinology", "diabetology",
        "diabetes and endocrinology", "metabolic medicine", "metabolism",
        "metabolic bone", "bone and mineral medicine", "bone health",
        "osteoporosis clinic", "pediatric endocrinology", "reproductive endocrinology",
        "reproductive endocrinology and infertility", "gynaecology endocrinology",
        "gynecology endocrinology",
    ],
    "Reproductive Medicine": [
        "reproductive medicine", "fertility medicine", "fertility counseling",
        "fertility counselling", "reproductive health",
    ],
    "Gynecology": [
        "gynecology", "gynaecology", "gynecologist", "gynaecologist",
        "gynecology surgery", "gynaecology surgery", "gynecologic surgery",
        "obstetrics and gynecology", "obstetrics and gynaecology",
        "obstetrics gynecology", "obstetrics gynaecology", "urogynecology",
        "pediatric gynecology", "pediatric and adolescent gynecology",
    ],
    "Obstetrics": [
        "obstetrics", "obstetric medicine", "obstetric anaesthesia",
        "obstetric anesthesia", "fetal medicine", "maternal fetal medicine",
        "maternal fetal medicine specialist", "obstetrics maternal medicine",
        "obstetrics maternal fetal medicine", "fetal cardiology",
    ],
    "Palliative Care": [
        "palliative care", "palliative medicine", "palliative care physician",
        "supportive care", "pain and palliative care", "neuropalliative care",
    ],
    "Oncology Nursing": [
        "oncology nursing", "oncology nurse", "cancer nurse", "specialist nursing",
        "specialist nurse", "clinical nurse specialist", "wound care nursing",
    ],
    "Allied Health": [
        "allied health", "physiotherapy", "physical therapy", "physical therapist",
        "dietitian", "dietician", "dietetics", "nutrition", "nutritionist",
        "clinical nutrition", "clinical nutritionist", "nutrition support",
        "nutrition services", "nutrition and dietetics", "social work", "social worker",
        "psychology", "psychologist", "clinical psychology", "neuropsychology",
        "occupational therapy", "speech therapy", "speech therapist", "speech pathology",
        "speech language pathology", "speech and language therapy", "orthoptics",
        "low vision rehabilitation", "vestibular rehabilitation",
        "pelvic floor physiotherapy", "pelvic floor physical therapy",
        "cardiovascular physiotherapy", "trauma psychology", "family therapy",
        "lactation consultant", "podiatry", "cultural safety", "cultural safety advisor",
        "cultural safety lead", "maori health",
    ],
    "Internal Medicine": [
        "internal medicine", "general medicine", "general practice", "family medicine",
        "primary care", "hospital medicine", "general physician",
    ],
    "Infectious Diseases": [
        "infectious diseases", "infectious disease", "infection control", "hiv medicine",
        "hiv aids specialty", "tuberculosis", "tuberculosis control",
        "pediatric infectious disease", "pediatric infectious diseases",
        "paediatric infectious diseases", "sexual health gum medicine",
    ],
    "Pharmacy": [
        "pharmacy", "pharmacist", "clinical pharmacy", "clinical pharmacology",
        "pharmacology", "pharmacy clinical pharmacology", "anticoagulation pharmacy",
        "clinical pharmacology toxicology",
    ],
    "Pediatrics": [
        "pediatrics", "paediatrics", "pediatric medicine", "paediatrician",
        "general pediatrics", "developmental pediatrics", "developmental paediatrics",
        "developmental medicine", "neurodevelopmental pediatrics",
        "neurodevelopmental medicine", "adolescent medicine", "child protection",
        "child protection services", "pediatrics neonatology",
    ],
    "Neonatology": [
        "neonatology", "neonatal intensive care", "neonatal nursing",
        "pediatrics neonatology",
    ],
    "Geriatrics": ["geriatrics", "geriatric medicine", "geriatrician"],
    "Cardiology": [
        "cardiology", "cardiologist", "interventional cardiology", "electrophysiology",
        "cardiac electrophysiology", "cardiology electrophysiology", "cardiac imaging",
        "echocardiography", "heart failure specialist", "heart failure cardiology",
        "advanced heart failure transplant cardiology", "heart failure transplant",
        "heart failure and transplant cardiology", "adult congenital cardiology",
        "congenital heart disease adult", "congenital heart disease specialist",
        "pediatric cardiology", "paediatric cardiology", "fetal cardiology",
        "lipidology", "hypertension specialist", "hypertension",
    ],
    "Cardiac Surgery": [
        "cardiac surgery", "cardiac surgeon", "congenital cardiac surgery",
        "pediatric cardiac surgery", "cardiac transplant surgery", "cardiac transplantation",
        "cardiac transplant medicine", "heart failure mechanical circulatory support",
        "ecmo", "ecmo specialist", "perfusion",
    ],
    "Hematology": [
        "hematology", "haematology", "hematologist", "hematology oncology",
        "haematology oncology", "hematology thrombosis", "thrombosis",
        "coagulation hematology", "transfusion medicine", "hematology transfusion medicine",
        "bone marrow transplant", "bone marrow transplantation", "stem cell transplant",
        "hematopoietic stem cell transplantation", "hematology stem cell transplant",
        "pediatric hematology", "pediatric hematology oncology",
    ],
    "Rheumatology": [
        "rheumatology", "rheumatologist", "rheumatology immunology",
        "immunology rheumatology", "vasculitis", "inflammatory disorders",
        "pediatric rheumatology", "paediatric rheumatology",
    ],
    "Immunology": [
        "immunology", "clinical immunology", "allergy immunology",
        "allergy and immunology", "allergology", "allergiology", "allergy",
        "pediatric immunology", "transplant immunology", "infection and immunology",
        "clinical immunology laboratory medicine", "laboratory medicine immunology",
    ],
    "Nephrology": [
        "nephrology", "nephrologist", "renal medicine", "transplant nephrology",
        "nephrology transplant medicine", "hypertension nephrology",
        "pediatric nephrology", "paediatric nephrology",
    ],
    "Ophthalmology": [
        "ophthalmology", "ophthalmologist", "neuro ophthalmology", "ocular oncology",
        "vitreoretinal surgery", "retina surgery", "medical retina", "oculoplastic surgery",
        "oculoplastics", "cornea external disease", "corneal surgery", "optometry",
        "visual electrophysiology", "ophthalmology orthoptics", "oculopathy",
        "pediatric ophthalmology",
    ],
    "Anesthesiology": [
        "anesthesiology", "anaesthesiology", "anesthesia", "anaesthesia", "anaesthetics",
        "anesthetics", "anaesthetist", "cardiac anesthesia", "cardiac anaesthesiology",
        "cardiothoracic anesthesia", "neuroanesthesia", "neuroanaesthesia",
        "pediatric anesthesia", "pediatric anesthesiology", "paediatric anaesthesia",
        "obstetric anesthesia", "obstetric anaesthesia", "anesthesiology pain medicine",
        "anesthesiology critical care", "anaesthesia intensive care",
    ],
    "Intensive Care": [
        "intensive care", "intensive care medicine", "critical care",
        "critical care medicine", "icu", "intensive care unit icu", "intensivist",
        "neurocritical care", "neurointensivist", "cardiac intensive care",
        "surgical critical care", "pediatric intensive care", "paediatric intensive care",
        "pediatric critical care", "pediatric intensivist", "anesthesiology icu",
    ],
    "Vascular Surgery": ["vascular surgery", "vascular surgeon"],
    "Vascular Medicine": ["vascular medicine"],
    "Orthopedic Surgery": [
        "orthopedic surgery", "orthopaedic surgery", "orthopedics", "orthopaedics",
        "pediatric orthopedics", "pediatric orthopedic surgery",
        "pediatric orthopaedic surgery", "orthopedic trauma", "trauma and orthopedics",
        "orthopaedic arthroplasty", "hand surgery", "sports medicine",
    ],
    "Otolaryngology": [
        "otolaryngology", "otorhinolaryngology", "ent", "ent surgery",
        "ear nose and throat", "ear nose throat", "head and neck surgery",
        "pediatric otolaryngology", "eent",
    ],
    "Pediatric Surgery": ["pediatric surgery", "paediatric surgery"],
    "Plastic Surgery": [
        "plastic surgery", "plastics", "reconstructive surgery",
        "plastic and reconstructive surgery", "craniofacial surgery",
        "wound care plastic surgery", "wound care specialist",
    ],
    "Dermatology": [
        "dermatology", "dermatologist", "dermatologic surgery", "pediatric dermatology",
        "wound care dermatology", "wound care",
    ],
    "Psychiatry": [
        "psychiatry", "psychiatrist", "child psychiatry", "child and adolescent psychiatry",
        "neuropsychiatry", "neuro psychiatry", "psychiatry addiction medicine",
        "addiction medicine",
    ],
    "Emergency Medicine": ["emergency medicine", "pediatric emergency medicine"],
    "Microbiology": [
        "microbiology", "clinical microbiology", "medical microbiology", "virology",
        "microbiology virology",
    ],
    "Laboratory Medicine": [
        "laboratory medicine", "clinical biochemistry", "biochemistry",
        "clinical chemistry", "tissue banking",
    ],
    "Toxicology": [
        "toxicology", "toxicologist", "clinical toxicology", "medical toxicology",
    ],
    "Rehabilitation Medicine": [
        "rehabilitation medicine", "physical medicine rehabilitation",
        "physical medicine and rehabilitation", "rehabilitation", "neuro rehabilitation",
        "pediatric rehabilitation medicine", "physiotherapy and rehabilitation",
    ],
    "Transplant Surgery": [
        "transplant surgery", "transplantation", "transplantation medicine",
        "transplant medicine", "thoracic transplant surgery",
    ],
    "Dentistry": [
        "dentistry", "dentist", "dental medicine", "oral medicine", "oral surgery",
        "oral and maxillofacial surgery", "maxillofacial surgery", "prosthodontics",
        "orthodontics", "pediatric dentistry", "dentistry oral medicine",
    ],
    "Audiology": [
        "audiology", "audiologic", "hearing specialist", "hearing assessment",
        "audiology vestibular physiology",
    ],
    "Pain Medicine": ["pain medicine", "pain management"],
    "Hyperbaric Medicine": ["hyperbaric medicine", "hyperbaric physician"],
    "Nursing": [
        "nursing", "nurse", "neonatal nursing", "diabetes nursing",
        "nursing caregiver education", "tissue viability",
    ],
    "Public Health": ["public health", "occupational health", "occupational medicine", "environmental medicine"],
    "Medical Ethics": ["medical ethics", "ethics"],
    "Biomedical Engineering": [
        "biomedical engineering", "clinical engineering", "medical device safety clinical engineering",
        "airway equipment engineering", "digital health", "medical informatics",
    ],
    "MDT Coordinator": ["mdt coordinator", "multidisciplinary team coordinator"],
    "Other": ["other"],
}

CANONICAL_ROLES = list(CANONICAL_ROLE_ALIASES)


@dataclass(frozen=True)
class CanonicalizedRole:
    raw_role: str
    canonical_role: Optional[str]
    normalized_role: str
    unmapped: bool
    excluded: bool


def ensure_directories() -> None:
    for path in (R2_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Skipping invalid JSONL line %s:%d: %s", path, line_number, exc)
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def normalize_role_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = text.encode("ascii", "ignore").decode("ascii").strip().lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[/_-]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\b(?:dr|prof|consultant|specialist|physician|department|service|team)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_exact_alias_map() -> dict[str, str]:
    exact: dict[str, str] = {}
    for canonical, aliases in CANONICAL_ROLE_ALIASES.items():
        exact[normalize_role_text(canonical)] = canonical
        for alias in aliases:
            exact[normalize_role_text(alias)] = canonical
    return exact


EXACT_ALIAS_MAP = build_exact_alias_map()


def canonicalize_role(raw_role: Any) -> CanonicalizedRole:
    raw = str(raw_role or "").strip()
    normalized = normalize_role_text(raw)
    if not normalized:
        return CanonicalizedRole(raw, None, normalized, True, False)
    if normalized in EXCLUDED_REFERENCE_ROLES:
        return CanonicalizedRole(raw, None, normalized, False, True)
    exact = EXACT_ALIAS_MAP.get(normalized)
    if exact:
        return CanonicalizedRole(raw, exact, normalized, False, False)

    # Specific substring rules before broad specialty words.
    ordered_patterns: list[tuple[str, str]] = [
        (r"interventional.*radiolog|neuro.*interventional", "Interventional Radiology"),
        (r"radiation|radiotherapy", "Radiation Oncology"),
        (r"breast.*surg", "Breast Surgery"),
        (r"thoracic.*surg|cardiothoracic", "Thoracic Surgery"),
        (r"neurosurg|brain surg|spine surg|spinal surg", "Neurosurgery"),
        (r"hepato.*biliary|\bhpb\b", "Hepatobiliary Surgery"),
        (r"colorectal", "Colorectal Surgery"),
        (r"gynec.*oncol|gynaec.*oncol", "Gynecologic Oncology"),
        (r"surgical.*oncol|oncolog.*surg", "Surgical Oncology"),
        (r"nuclear|\bpet\b|molecular imaging", "Nuclear Medicine"),
        (r"patholog|histolog|cytolog", "Pathology"),
        (r"radiolog|imaging|neuroradiolog", "Radiology"),
        (r"medical.*oncol|\boncolog", "Medical Oncology"),
        (r"neuro", "Neurology"),
        (r"urolog|androlog", "Urology"),
        (r"pulmon|chest physician", "Pulmonology"),
        (r"respirat", "Respiratory Medicine"),
        (r"gastro|endoscop|bowel", "Gastroenterology"),
        (r"hepat", "Hepatology"),
        (r"endocr|diabet|metabol|thyroid|bone mineral|osteopor", "Endocrinology"),
        (r"fertility|reproductive medicine", "Reproductive Medicine"),
        (r"gynae|gynec", "Gynecology"),
        (r"obstetric|maternal|fetal", "Obstetrics"),
        (r"genetic|genomic|mitochondrial disease", "Medical Genetics"),
        (r"palliat|supportive care", "Palliative Care"),
        (r"infect|\bhiv\b|tuberculosis", "Infectious Diseases"),
        (r"pharmac", "Pharmacy"),
        (r"pediatr|paediatr|child protection|adolescent", "Pediatrics"),
        (r"neonat", "Neonatology"),
        (r"geriat", "Geriatrics"),
        (r"cardiac surg|heart surg|ecmo|perfusion", "Cardiac Surgery"),
        (r"cardio|heart failure|electrophysiol|hypertension", "Cardiology"),
        (r"hemat|haemat|thrombo|transfusion|bone marrow|stem cell", "Hematology"),
        (r"rheumat|vasculitis", "Rheumatology"),
        (r"immun|allerg", "Immunology"),
        (r"nephro|renal", "Nephrology"),
        (r"ophthal|ocular|retina|cornea|optometr|oculoplast", "Ophthalmology"),
        (r"anesth|anaesth|anaesthet", "Anesthesiology"),
        (r"critical care|intensive care|\bicu\b|intensiv", "Intensive Care"),
        (r"vascular surg", "Vascular Surgery"),
        (r"vascular medicine", "Vascular Medicine"),
        (r"orthop|arthroplasty|sports medicine|hand surgery", "Orthopedic Surgery"),
        (r"otolaryng|otorhinolaryng|\bent\b|ear nose|head and neck", "Otolaryngology"),
        (r"pediatric surg|paediatric surg", "Pediatric Surgery"),
        (r"plastic|reconstruct|craniofacial", "Plastic Surgery"),
        (r"dermat|wound care", "Dermatology"),
        (r"psychiatr|addiction", "Psychiatry"),
        (r"emergency", "Emergency Medicine"),
        (r"microbiolog|virolog", "Microbiology"),
        (r"laboratory|biochem|clinical chemistry", "Laboratory Medicine"),
        (r"toxicolog", "Toxicology"),
        (r"rehabilitation|physical medicine", "Rehabilitation Medicine"),
        (r"transplant", "Transplant Surgery"),
        (r"dental|dentist|dentistry|maxillofacial|oral medicine|oral surgery|orthodont|prosthodont", "Dentistry"),
        (r"audiolog|hearing", "Audiology"),
        (r"pain", "Pain Medicine"),
        (r"hyperbaric", "Hyperbaric Medicine"),
        (r"nurs|tissue viability", "Nursing"),
        (r"physio|physical therap|diet|nutrition|social work|psycholog|occupational therap|speech|orthoptic|cultural safety", "Allied Health"),
        (r"public health|occupational health|environmental", "Public Health"),
        (r"ethic", "Medical Ethics"),
        (r"engineering|informatics|digital health", "Biomedical Engineering"),
        (r"internal medicine|general medicine|family medicine|general practice|primary care", "Internal Medicine"),
        (r"general surg|\bsurg", "General Surgery"),
    ]
    for pattern, canonical in ordered_patterns:
        if re.search(pattern, normalized):
            return CanonicalizedRole(raw, canonical, normalized, False, False)
    return CanonicalizedRole(raw, "Other", normalized, True, False)


def parse_role_list(raw: Any) -> tuple[list[str], bool, str, str]:
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v).strip()], True, "", "native_list"
    if isinstance(raw, dict):
        for key in ("predicted_specialists", "specialists", "roles", "predicted_roles", "attendance"):
            if isinstance(raw.get(key), list):
                return [str(v).strip() for v in raw[key] if str(v).strip()], True, "", "native_dict"
        return [], False, "No recognized role-list field", "native_dict"

    text = str(raw or "").strip()
    if not text:
        return [], False, "Empty value", "empty"
    candidates = [text]
    fenced = re.search(r"```(?:json|python)?\s*([\s\S]*?)```", text, re.I)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        for parser_name, parser in (("json", json.loads), ("python_literal", ast.literal_eval)):
            try:
                parsed = parser(candidate)
            except Exception:
                continue
            roles, success, error, _ = parse_role_list(parsed)
            if success:
                return roles, True, "", parser_name

    list_match = re.search(r"\[[\s\S]*?\]", text)
    if list_match:
        for parser_name, parser in (("embedded_json", json.loads), ("embedded_literal", ast.literal_eval)):
            try:
                parsed = parser(list_match.group(0))
            except Exception:
                continue
            if isinstance(parsed, list):
                roles = [str(v).strip() for v in parsed if str(v).strip()]
                return roles, True, "", parser_name

    cleaned_lines: list[str] = []
    for chunk in re.split(r"[\n;,]+", text):
        role = re.sub(r"^\s*(?:[-*\u2022]+|\d+[.)])\s*", "", chunk).strip(" \t\"'")
        role = re.sub(r"^(?:predicted specialists?|specialists?|roles?)\s*:\s*", "", role, flags=re.I)
        if role and not role.startswith("{") and not role.endswith("}"):
            cleaned_lines.append(role)
    if cleaned_lines:
        return cleaned_lines, True, "Used delimited-text fallback", "delimited_text"
    return [], False, "Could not extract a role list", "failed"


def canonicalize_role_set(raw_roles: Iterable[Any]) -> tuple[list[str], list[str], list[str], int]:
    canonical: list[str] = []
    unmapped: list[str] = []
    excluded: list[str] = []
    seen: set[str] = set()
    mapped_mentions = 0
    for raw_role in raw_roles:
        result = canonicalize_role(raw_role)
        if result.excluded:
            excluded.append(result.raw_role)
            continue
        if result.canonical_role is None:
            unmapped.append(result.raw_role)
            continue
        mapped_mentions += 1
        if result.unmapped:
            unmapped.append(result.raw_role)
        if result.canonical_role not in seen:
            canonical.append(result.canonical_role)
            seen.add(result.canonical_role)
    duplicate_count = max(0, mapped_mentions - len(canonical))
    return canonical, unmapped, excluded, duplicate_count


def serialize_list(values: Iterable[Any]) -> str:
    return json.dumps(list(values), ensure_ascii=False)


def resolve_transcript_path(index_row: dict[str, Any]) -> Path:
    original = Path(str(index_row.get("transcript_path", "")))
    candidates = [
        original,
        Path(str(original).replace("/generate/mdt_transcript_dataset/", "/MDTBench_dataset/")),
        PROJECT_ROOT / "MDTBench_dataset" / "transcripts" / "2025" / str(index_row.get("journal", "")).lower() / original.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Reference transcript not found for {index_row.get('doi')}: {original}")


def load_ground_truth(index_path: Path = INDEX_PATH) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    references: dict[str, dict[str, Any]] = {}
    inventory_rows: list[dict[str, Any]] = []
    for row in read_jsonl(index_path):
        case_id = str(row.get("doi", "")).strip()
        if not case_id:
            continue
        transcript_path = resolve_transcript_path(row)
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        attendance = transcript.get("attendance")
        if not isinstance(attendance, list):
            raise ValueError(f"Reference attendance is missing or not a list: {transcript_path}")
        raw_roles = [str(role).strip() for role in attendance if str(role).strip()]
        canonical, unmapped, excluded, duplicate_count = canonicalize_role_set(raw_roles)
        references[case_id] = {
            "case_id": case_id,
            "raw_reference": raw_roles,
            "reference_roles_canonical": canonical,
            "unmapped_reference_roles": unmapped,
            "excluded_reference_roles": excluded,
            "reference_duplicate_count": duplicate_count,
            "transcript_path": str(transcript_path),
        }
        inventory_rows.append({
            "case_id": case_id,
            "journal": row.get("journal", ""),
            "transcript_path": str(transcript_path),
            "raw_reference": serialize_list(raw_roles),
            "reference_roles_canonical": serialize_list(canonical),
            "reference_team_size": len(canonical),
            "unmapped_reference_roles": serialize_list(unmapped),
        })
    if not references:
        raise RuntimeError(f"No ground-truth attendance found via {index_path}")
    return references, pd.DataFrame(inventory_rows)


def infer_model_family(model_name: str) -> str:
    name = model_name.lower()
    if any(token in name for token in ("huatuo", "hulu-med", "lingshu", "med-v", "medical-mllm")):
        return "Medical LVLM"
    if any(token in name for token in ("gpt", "claude", "gemini")):
        return "Closed-source general"
    if any(token in name for token in ("meditron", "medalpaca", "clinicalcamel", "medical-llm")):
        return "Medical LLM"
    if any(token in name for token in ("qwen", "llama", "internvl")):
        return "Open-source general"
    return "Other"


def inspect_outputs(outputs_dir: Path = OUTPUTS_DIR) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(outputs_dir.glob("*/mdt_assembly_raw_outputs.jsonl")):
        records = read_jsonl(path)
        case_ids = [str(row.get("case_id", "")).strip() for row in records]
        rows.append({
            "output_directory": path.parent.name,
            "output_file": str(path),
            "n_rows": len(records),
            "n_unique_cases": len(set(case_ids)),
            "n_duplicate_case_ids": len(case_ids) - len(set(case_ids)),
            "n_empty_outputs": sum(not str(row.get("raw_output", "")).strip() for row in records),
            "model_names": serialize_list(sorted({str(row.get("model", "")).strip() for row in records})),
        })
    return pd.DataFrame(rows)


def load_predictions_and_references(
    references: dict[str, dict[str, Any]],
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    parsed_rows: list[dict[str, Any]] = []
    unmapped_counter: Counter[tuple[str, str]] = Counter()
    used_files: list[str] = []

    for output_path in sorted(outputs_dir.glob("*/mdt_assembly_raw_outputs.jsonl")):
        records = read_jsonl(output_path)
        if not records:
            continue
        used_files.append(str(output_path))
        for record in records:
            case_id = str(record.get("case_id", "")).strip()
            if case_id not in references:
                logging.warning("Skipping output outside 2025 ground-truth index: %s (%s)", case_id, output_path.parent.name)
                continue
            model_name = str(record.get("model") or output_path.parent.name).strip()
            raw_output = str(record.get("raw_output", ""))
            predicted_raw, parse_success, parse_error, parse_method = parse_role_list(raw_output)
            predicted_canonical, unmapped_pred, excluded_pred, pred_duplicate_count = canonicalize_role_set(predicted_raw)
            reference = references[case_id]
            reference_raw = reference["raw_reference"]
            reference_canonical = reference["reference_roles_canonical"]
            unmapped_ref = reference["unmapped_reference_roles"]
            for role in unmapped_pred:
                unmapped_counter[("prediction", role)] += 1
            for role in unmapped_ref:
                unmapped_counter[("reference", role)] += 1
            parsed_rows.append({
                "model_name": model_name,
                "model_family": infer_model_family(model_name),
                "case_id": case_id,
                "source_file": str(output_path),
                "raw_prediction": raw_output,
                "raw_reference": serialize_list(reference_raw),
                "predicted_roles_raw": serialize_list(predicted_raw),
                "reference_roles_raw": serialize_list(reference_raw),
                "predicted_roles_canonical": serialize_list(predicted_canonical),
                "reference_roles_canonical": serialize_list(reference_canonical),
                "predicted_team_size": len(predicted_canonical),
                "reference_team_size": len(reference_canonical),
                "unmapped_predicted_roles": serialize_list(unmapped_pred),
                "unmapped_reference_roles": serialize_list(unmapped_ref),
                "excluded_predicted_roles": serialize_list(excluded_pred),
                "parse_success": bool(parse_success),
                "parse_error_message": parse_error,
                "parse_method": parse_method,
                "raw_predicted_role_count": len(predicted_raw),
                "raw_reference_role_count": len(reference_raw),
                "prediction_duplicate_after_mapping_count": pred_duplicate_count,
            })

    parsed = pd.DataFrame(parsed_rows)
    if parsed.empty:
        raise RuntimeError(f"No usable predictions found under {outputs_dir}")
    duplicate_mask = parsed.duplicated(["model_name", "case_id"], keep="last")
    if duplicate_mask.any():
        logging.warning("Dropping %d duplicate model-case rows, keeping the last", int(duplicate_mask.sum()))
        parsed = parsed.loc[~duplicate_mask].reset_index(drop=True)

    unmapped_rows = [
        {"source": source, "raw_role": role, "count": count, "mapped_to": "Other"}
        for (source, role), count in unmapped_counter.most_common()
    ]
    unmapped_df = pd.DataFrame(unmapped_rows, columns=["source", "raw_role", "count", "mapped_to"])
    return parsed, unmapped_df, used_files


def save_canonical_mapping(path: Path) -> None:
    payload = {
        "notes": [
            "Matching is case-insensitive after punctuation and parenthetical removal.",
            "Specific specialty rules are evaluated before broad rules.",
            "Chair is excluded because R2 predicts specialist attendance, not meeting moderation.",
            "Unreliable mappings are assigned to Other and listed for review.",
            "Unqualified oncology/oncologist maps to Medical Oncology.",
        ],
        "excluded_roles": sorted(EXCLUDED_REFERENCE_ROLES),
        "canonical_roles": CANONICAL_ROLE_ALIASES,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")



def deserialize_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = json.loads(str(value))
    except Exception:
        return []
    return [str(v) for v in parsed] if isinstance(parsed, list) else []


def safe_divide(numerator: float, denominator: float, both_empty_value: float = 0.0) -> float:
    if denominator == 0:
        return both_empty_value
    return float(numerator / denominator)


def compute_case_metric_values(predicted: set[str], reference: set[str]) -> dict[str, Any]:
    tp_roles = predicted & reference
    fp_roles = predicted - reference
    fn_roles = reference - predicted
    tp, fp, fn = len(tp_roles), len(fp_roles), len(fn_roles)
    if not predicted and not reference:
        precision = recall = f1 = jaccard = 1.0
    else:
        precision = safe_divide(tp, len(predicted), 0.0)
        recall = safe_divide(tp, len(reference), 0.0)
        f1 = safe_divide(2 * tp, len(predicted) + len(reference), 0.0)
        jaccard = safe_divide(tp, len(predicted | reference), 0.0)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
        "predicted_team_size": len(predicted),
        "reference_team_size": len(reference),
        "team_size_error": len(predicted) - len(reference),
        "extra_specialist_count": fp,
        "missing_specialist_count": fn,
        "false_positive_roles": sorted(fp_roles),
        "false_negative_roles": sorted(fn_roles),
    }


def compute_case_metrics(parsed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in parsed.itertuples(index=False):
        predicted = set(deserialize_list(row.predicted_roles_canonical))
        reference = set(deserialize_list(row.reference_roles_canonical))
        metrics = compute_case_metric_values(predicted, reference)
        rows.append({
            "model_name": row.model_name,
            "model_family": row.model_family,
            "case_id": row.case_id,
            **{key: value for key, value in metrics.items() if key not in ("false_positive_roles", "false_negative_roles")},
            "predicted_roles_canonical": serialize_list(sorted(predicted)),
            "reference_roles_canonical": serialize_list(sorted(reference)),
            "false_positive_roles": serialize_list(metrics["false_positive_roles"]),
            "false_negative_roles": serialize_list(metrics["false_negative_roles"]),
        })
    return pd.DataFrame(rows)


def stable_seed(label: str, base_seed: int = RANDOM_SEED) -> int:
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:8]
    return (base_seed + int(digest, 16)) % (2**32 - 1)


def bootstrap_ci(
    values: Iterable[float],
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed_label: str = "default",
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1:
        value = float(array[0])
        return value, value
    rng = np.random.default_rng(stable_seed(seed_label))
    indices = rng.integers(0, array.size, size=(n_bootstrap, array.size))
    boot_means = array[indices].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return float(low), float(high)


def compute_role_metrics(parsed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    role_universe = list(CANONICAL_ROLES)
    for model_name, group in parsed.groupby("model_name", sort=False):
        prediction_sets = [set(deserialize_list(v)) for v in group["predicted_roles_canonical"]]
        reference_sets = [set(deserialize_list(v)) for v in group["reference_roles_canonical"]]
        for role in role_universe:
            tp = sum(role in pred and role in ref for pred, ref in zip(prediction_sets, reference_sets))
            fp = sum(role in pred and role not in ref for pred, ref in zip(prediction_sets, reference_sets))
            fn = sum(role not in pred and role in ref for pred, ref in zip(prediction_sets, reference_sets))
            support = tp + fn
            precision = safe_divide(tp, tp + fp, 0.0)
            recall = safe_divide(tp, tp + fn, 0.0)
            f1 = safe_divide(2 * tp, 2 * tp + fp + fn, 0.0)
            rows.append({
                "model_name": model_name,
                "canonical_role": role,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })
    return pd.DataFrame(rows)


def compute_model_metrics(
    parsed: pd.DataFrame,
    per_case: pd.DataFrame,
    role_level: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    role_universe = list(CANONICAL_ROLES)
    for model_name, case_group in per_case.groupby("model_name", sort=False):
        parsed_group = parsed[parsed["model_name"] == model_name]
        model_roles = role_level[role_level["model_name"] == model_name]
        tp = int(case_group["tp"].sum())
        fp = int(case_group["fp"].sum())
        fn = int(case_group["fn"].sum())
        sample_metrics: dict[str, float] = {}
        ci_values: dict[str, float] = {}
        for metric in ("precision", "recall", "f1", "jaccard"):
            sample_metrics[metric] = float(case_group[metric].mean())
            low, high = bootstrap_ci(case_group[metric], seed_label=f"{model_name}:{metric}")
            ci_values[f"{metric}_ci_low"] = low
            ci_values[f"{metric}_ci_high"] = high

        active_roles = model_roles[(model_roles["support"] > 0) | ((model_roles["tp"] + model_roles["fp"]) > 0)]
        pred_binary = np.zeros((len(parsed_group), len(role_universe)), dtype=int)
        ref_binary = np.zeros_like(pred_binary)
        for i, row in enumerate(parsed_group.itertuples(index=False)):
            pred = set(deserialize_list(row.predicted_roles_canonical))
            ref = set(deserialize_list(row.reference_roles_canonical))
            pred_binary[i] = [role in pred for role in role_universe]
            ref_binary[i] = [role in ref for role in role_universe]

        unmapped_mentions = sum(len(deserialize_list(v)) for v in parsed_group["unmapped_predicted_roles"])
        unmapped_mentions += sum(len(deserialize_list(v)) for v in parsed_group["unmapped_reference_roles"])
        raw_mentions = int(parsed_group["raw_predicted_role_count"].sum() + parsed_group["raw_reference_role_count"].sum())
        rows.append({
            "model_name": model_name,
            "model_family": parsed_group["model_family"].iloc[0],
            "n_cases": len(case_group),
            "sample_precision": sample_metrics["precision"],
            "sample_precision_ci_low": ci_values["precision_ci_low"],
            "sample_precision_ci_high": ci_values["precision_ci_high"],
            "sample_recall": sample_metrics["recall"],
            "sample_recall_ci_low": ci_values["recall_ci_low"],
            "sample_recall_ci_high": ci_values["recall_ci_high"],
            "sample_f1": sample_metrics["f1"],
            "sample_f1_ci_low": ci_values["f1_ci_low"],
            "sample_f1_ci_high": ci_values["f1_ci_high"],
            "sample_jaccard": sample_metrics["jaccard"],
            "sample_jaccard_ci_low": ci_values["jaccard_ci_low"],
            "sample_jaccard_ci_high": ci_values["jaccard_ci_high"],
            "micro_precision": safe_divide(tp, tp + fp, 0.0),
            "micro_recall": safe_divide(tp, tp + fn, 0.0),
            "micro_f1": safe_divide(2 * tp, 2 * tp + fp + fn, 0.0),
            "macro_precision": float(active_roles["precision"].mean()) if not active_roles.empty else 0.0,
            "macro_recall": float(active_roles["recall"].mean()) if not active_roles.empty else 0.0,
            "macro_f1": float(active_roles["f1"].mean()) if not active_roles.empty else 0.0,
            "exact_set_match": float(((case_group["fp"] == 0) & (case_group["fn"] == 0)).mean()),
            "hamming_loss": float(sklearn_hamming_loss(ref_binary, pred_binary)),
            "mean_predicted_team_size": float(case_group["predicted_team_size"].mean()),
            "mean_reference_team_size": float(case_group["reference_team_size"].mean()),
            "mean_team_size_error": float(case_group["team_size_error"].mean()),
            "over_referral_rate": float((case_group["team_size_error"] > 0).mean()),
            "under_referral_rate": float((case_group["team_size_error"] < 0).mean()),
            "exact_team_size_match_rate": float((case_group["team_size_error"] == 0).mean()),
            "mean_extra_specialist_count": float(case_group["extra_specialist_count"].mean()),
            "mean_missing_specialist_count": float(case_group["missing_specialist_count"].mean()),
            "parse_success_rate": float(parsed_group["parse_success"].mean()),
            "unmapped_role_rate": safe_divide(unmapped_mentions, raw_mentions, 0.0),
        })
    return pd.DataFrame(rows).sort_values("sample_f1", ascending=False).reset_index(drop=True)


def reference_team_size_bin(size: int) -> str:
    if size < 4:
        return "<4"
    if size >= 9:
        return ">=9"
    return str(size)


def collapsed_team_size_bin(size: int, collapse_eight: bool) -> str:
    if size < 4:
        return "<4"
    if size <= 5:
        return "4-5"
    if size <= 7:
        return "6-7"
    if collapse_eight:
        return ">=8"
    return "8" if size == 8 else ">=9"


def aggregate_team_bin(group: pd.DataFrame, model_name: str, bin_name: str) -> dict[str, Any]:
    low, high = bootstrap_ci(group["f1"], seed_label=f"team-bin:{model_name}:{bin_name}")
    return {
        "model_name": model_name,
        "reference_team_size_bin": bin_name,
        "n_cases": len(group),
        "sample_f1": float(group["f1"].mean()),
        "sample_f1_ci_low": low,
        "sample_f1_ci_high": high,
        "sample_precision": float(group["precision"].mean()),
        "sample_recall": float(group["recall"].mean()),
        "mean_missing_specialist_count": float(group["missing_specialist_count"].mean()),
        "mean_extra_specialist_count": float(group["extra_specialist_count"].mean()),
        "over_referral_rate": float((group["team_size_error"] > 0).mean()),
        "under_referral_rate": float((group["team_size_error"] < 0).mean()),
    }


def compute_team_size_bin_metrics(per_case: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], bool]:
    main_rows: list[dict[str, Any]] = []
    temp = per_case.copy()
    temp["reference_team_size_bin"] = temp["reference_team_size"].map(reference_team_size_bin)
    for (model_name, bin_name), group in temp.groupby(["model_name", "reference_team_size_bin"], sort=False):
        main_rows.append(aggregate_team_bin(group, model_name, bin_name))
    main = pd.DataFrame(main_rows)

    unique_case_sizes = per_case.drop_duplicates("case_id")["reference_team_size"]
    size_counts = unique_case_sizes.value_counts()
    collapse_eight = int(size_counts.get(8, 0)) < SPARSE_BIN_THRESHOLD
    collapsed_order = ["4-5", "6-7", ">=8"] if collapse_eight else ["4-5", "6-7", "8", ">=9"]
    temp["reference_team_size_bin"] = temp["reference_team_size"].map(
        lambda value: collapsed_team_size_bin(int(value), collapse_eight)
    )
    collapsed_rows: list[dict[str, Any]] = []
    for (model_name, bin_name), group in temp.groupby(["model_name", "reference_team_size_bin"], sort=False):
        collapsed_rows.append(aggregate_team_bin(group, model_name, bin_name))
    collapsed = pd.DataFrame(collapsed_rows)
    return main, collapsed, collapsed_order, collapse_eight


def compute_error_taxonomy(parsed: pd.DataFrame, per_case: pd.DataFrame) -> pd.DataFrame:
    merged = parsed.merge(
        per_case[[
            "model_name", "case_id", "team_size_error", "false_positive_roles",
            "false_negative_roles", "predicted_team_size", "reference_team_size",
        ]],
        on=["model_name", "case_id"],
        how="inner",
    )
    substitution_pairs = [
        ("Neurology", "Neurosurgery"),
        ("Medical Oncology", "Radiation Oncology"),
        ("General Surgery", "Thoracic Surgery"),
        ("Urology", "Nephrology"),
        ("Radiology", "Interventional Radiology"),
        ("General Surgery", "Surgical Oncology"),
    ]
    generic_core = {"Radiology", "Pathology", "Medical Oncology", "General Surgery"}
    rows: list[dict[str, Any]] = []
    for model_name, group in merged.groupby("model_name", sort=False):
        counts = Counter()
        for row in group.itertuples(index=False):
            fp = set(deserialize_list(row.false_positive_roles))
            fn = set(deserialize_list(row.false_negative_roles))
            predicted = set(deserialize_list(row.predicted_roles_canonical))
            unmapped = deserialize_list(row.unmapped_predicted_roles)
            if fn:
                counts["missing_key_specialist_cases"] += 1
            case_specific_missing = bool(fn - generic_core)
            if row.team_size_error >= 2 and (len(fp) >= 3 or (len(predicted & generic_core) >= 2 and case_specific_missing)):
                counts["generic_overassembly_cases"] += 1
            if any((left in fp and right in fn) or (right in fp and left in fn) for left, right in substitution_pairs):
                counts["cross_specialty_substitution_cases"] += 1
            if row.prediction_duplicate_after_mapping_count > 0:
                counts["over_specific_fragmentation_cases"] += 1
            if unmapped:
                counts["hallucinated_or_unmapped_role_cases"] += 1
            if row.team_size_error < 0:
                counts["underassembly_cases"] += 1
            if row.team_size_error > 0:
                counts["overassembly_cases"] += 1
        rows.append({"model_name": model_name, "n_cases": len(group), **counts})
    result = pd.DataFrame(rows).fillna(0)
    count_columns = [column for column in result.columns if column not in ("model_name", "n_cases")]
    result[count_columns] = result[count_columns].astype(int)
    return result


def choose_model_order(model_metrics: pd.DataFrame) -> list[str]:
    available = model_metrics.sort_values("sample_f1", ascending=False)["model_name"].tolist()
    preferred = [model for model in PREFERRED_MODEL_ORDER if model in available]
    return preferred + [model for model in available if model not in preferred]


def build_model_metadata(model_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    order = choose_model_order(model_metrics)
    order_df = pd.DataFrame({"plot_order": range(1, len(order) + 1), "model_name": order})
    family_df = model_metrics[["model_name", "model_family"]].drop_duplicates().copy()
    family_df["family_color"] = family_df["model_family"].map(FAMILY_COLORS).fillna(FAMILY_COLORS["Other"])
    return order_df, family_df, order



def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "svg.fonttype": "none",
        "svg.hashsalt": "mdtbench-r2",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def clean_axes(ax: plt.Axes, light_y_grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if light_y_grid:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
    else:
        ax.grid(False)


def save_svg(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def short_model_name(model_name: str) -> str:
    replacements = {
        "gpt-5.5": "GPT-5.5",
        "claude-opus-4-8": "Claude Opus 4.8",
        "claude-sonnet-4-6": "Claude Sonnet 4.6",
        "gemini-3.5-flash": "Gemini 3.5 Flash",
        "FreedomIntelligence/HuatuoGPT-Vision-34B": "HuatuoGPT-34B",
        "ZJU-AI4H/Hulu-Med-30A3": "Hulu-Med-30A3",
        "lingshu-medical-mllm/Lingshu-32B": "Lingshu-32B",
        "meta-llama/llama-4-maverick": "Llama 4 Maverick",
        "qwen/qwen3.7-plus": "Qwen 3.7 Plus",
        "qwen/qwen3-vl-235b-a22b-instruct": "Qwen3-VL-235B",
        "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL-30B",
    }
    if model_name in replacements:
        return replacements[model_name]
    return model_name.split("/")[-1].replace("_", " ")


def ordered_metrics(model_metrics: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    result = model_metrics.set_index("model_name").reindex(model_order).reset_index()
    return result.dropna(subset=["sample_f1"])


def family_legend_handles(families: Iterable[str]) -> list[Line2D]:
    unique = [family for family in FAMILY_COLORS if family in set(families)]
    return [
        Line2D([0], [0], marker="o", linestyle="none", markersize=5,
               markerfacecolor=FAMILY_COLORS[family], markeredgecolor="white",
               markeredgewidth=0.6, label=family)
        for family in unique
    ]


def plot_fig2a_overall_f1(
    model_metrics: pd.DataFrame,
    model_order: list[str],
    output_path: Path,
) -> None:
    data = ordered_metrics(model_metrics, model_order)
    x = np.arange(len(data))
    colors = [FAMILY_COLORS.get(value, FAMILY_COLORS["Other"]) for value in data["model_family"]]
    lower = data["sample_f1"] - data["sample_f1_ci_low"]
    upper = data["sample_f1_ci_high"] - data["sample_f1"]
    fig, ax = plt.subplots(figsize=(max(8.3, len(data) * 0.76), 3.6))
    ax.errorbar(x, data["sample_f1"], yerr=np.vstack([lower, upper]), fmt="none",
                ecolor="#4D4D4D", elinewidth=1.0, capsize=2.2, capthick=0.8, zorder=2)
    ax.scatter(x, data["sample_f1"], s=38, c=colors, edgecolors="white",
               linewidths=0.7, zorder=3)
    model_labels = [textwrap.fill(short_model_name(value), width=12) for value in data["model_name"]]
    ax.set_xticks(x, model_labels, rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=6.2)
    ax.set_ylabel("Sample-wise specialist F1")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, len(data) - 0.4)
    clean_axes(ax, light_y_grid=True)
    ax.legend(handles=family_legend_handles(data["model_family"]), title="Model family",
              frameon=False, loc="upper right", title_fontsize=7)
    fig.subplots_adjust(bottom=0.23)
    save_svg(fig, output_path)


def plot_fig2b_precision_recall(
    model_metrics: pd.DataFrame,
    model_order: list[str],
    output_path: Path,
) -> None:
    data = ordered_metrics(model_metrics, model_order)
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    p = np.linspace(0.01, 1.0, 500)
    for target_f1 in (0.4, 0.5, 0.6, 0.7, 0.8):
        denominator = 2 * p - target_f1
        recall = np.where(denominator > 0, target_f1 * p / denominator, np.nan)
        valid = (recall >= 0) & (recall <= 1)
        ax.plot(p[valid], recall[valid], color="#D0D0D0", linewidth=0.65, zorder=0)
        label_y = 0.94
        label_x = target_f1 * label_y / (2 * label_y - target_f1)
        ax.text(label_x, label_y, f"F1={target_f1:.1f}", color="#929292", fontsize=6,
                ha="center", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})

    team_sizes = data["mean_predicted_team_size"].to_numpy(float)
    if np.ptp(team_sizes) == 0:
        marker_sizes = np.full_like(team_sizes, 70.0)
    else:
        marker_sizes = 45 + 100 * (team_sizes - team_sizes.min()) / np.ptp(team_sizes)
    colors = [FAMILY_COLORS.get(value, FAMILY_COLORS["Other"]) for value in data["model_family"]]
    ax.scatter(data["sample_precision"], data["sample_recall"], s=marker_sizes,
               c=colors, edgecolors="white", linewidths=0.7, zorder=3)

    label_offsets = {
        "Claude Opus 4.8": (-8, 11),
        "GPT-5.5": (8, -12),
        "Claude Sonnet 4.6": (-8, 10),
        "Gemini 3.5 Flash": (8, 9),
        "Qwen3-VL-30B": (-8, -13),
        "Hulu-Med-30A3": (-8, 10),
        "Qwen 3.7 Plus": (8, 10),
        "Qwen3-VL-235B": (-8, -13),
        "Lingshu-32B": (-8, -12),
        "Llama 4 Maverick": (8, 9),
        "HuatuoGPT-34B": (-8, -12),
    }
    for row in data.itertuples(index=False):
        label = short_model_name(row.model_name)
        dx, dy = label_offsets.get(label, (6, 6))
        ax.annotate(label, (row.sample_precision, row.sample_recall), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.1,
                    ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                    arrowprops={"arrowstyle": "-", "color": "#A8A8A8", "linewidth": 0.45,
                                "shrinkA": 1, "shrinkB": 3})

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Sample-wise precision")
    ax.set_ylabel("Sample-wise recall")
    clean_axes(ax, light_y_grid=False)
    family_handles = family_legend_handles(data["model_family"])
    family_legend = ax.legend(handles=family_handles, title="Model family", frameon=False,
                              loc="lower left", title_fontsize=7)
    ax.add_artist(family_legend)
    example_sizes = np.linspace(team_sizes.min(), team_sizes.max(), min(3, len(team_sizes)))
    if np.ptp(team_sizes) == 0:
        example_markers = [70.0] * len(example_sizes)
    else:
        example_markers = 45 + 100 * (example_sizes - team_sizes.min()) / np.ptp(team_sizes)
    size_handles = [
        plt.scatter([], [], s=size, facecolor="#B5B5B5", edgecolor="white", linewidth=0.6,
                    label=f"{value:.1f}")
        for value, size in zip(example_sizes, example_markers)
    ]
    ax.legend(handles=size_handles, title="Mean predicted\nteam size", frameon=False,
              loc="upper right", title_fontsize=7, labelspacing=1.1)
    save_svg(fig, output_path)


def reference_role_support(reference_inventory: pd.DataFrame) -> Counter[str]:
    support: Counter[str] = Counter()
    for value in reference_inventory["reference_roles_canonical"]:
        support.update(set(deserialize_list(value)))
    return support


def plot_role_heatmap(
    role_level: pd.DataFrame,
    reference_inventory: pd.DataFrame,
    model_order: list[str],
    metric: str,
    colorbar_label: str,
    output_path: Path,
) -> None:
    support = reference_role_support(reference_inventory)
    roles = [role for role, _ in support.most_common(TOP_ROLE_COUNT)]
    matrix = np.full((len(model_order), len(roles)), np.nan)
    lookup = role_level.set_index(["model_name", "canonical_role"])[metric].to_dict()
    for i, model in enumerate(model_order):
        for j, role in enumerate(roles):
            matrix[i, j] = lookup.get((model, role), np.nan)
    cmap = LinearSegmentedColormap.from_list("nature_blue", ["#F2F2F2", "#BFD7EA", "#4C78A8", "#174A75"])
    fig, ax = plt.subplots(figsize=(max(10.8, len(roles) * 0.9), max(3.8, len(model_order) * 0.43)))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    role_labels = [f"{textwrap.fill(role, width=13)}\n(n={support[role]})" for role in roles]
    ax.set_xticks(np.arange(len(roles)), role_labels, rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=6.0)
    ax.set_yticks(np.arange(len(model_order)), [short_model_name(model) for model in model_order])
    ax.set_xlabel("Canonical specialist role")
    ax.set_ylabel("Model")
    if len(roles) <= 15 and len(model_order) <= 12:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    color = "white" if matrix[i, j] >= 0.58 else "#303030"
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label(colorbar_label)
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.19, bottom=0.25, right=0.92)
    save_svg(fig, output_path)


def plot_fig2d_team_size_bins(
    team_metrics: pd.DataFrame,
    model_metrics: pd.DataFrame,
    model_order: list[str],
    bin_order: list[str],
    output_path: Path,
) -> None:
    data = team_metrics[team_metrics["reference_team_size_bin"].isin(bin_order)].copy()
    family_map = model_metrics.set_index("model_name")["model_family"].to_dict()
    x = np.arange(len(bin_order))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    line_styles = ["-", "--", ":", "-."]
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*"]
    for index, model in enumerate(model_order):
        model_data = data[data["model_name"] == model].set_index("reference_team_size_bin").reindex(bin_order)
        y = model_data["sample_f1"].to_numpy(float)
        low = model_data["sample_f1_ci_low"].to_numpy(float)
        high = model_data["sample_f1_ci_high"].to_numpy(float)
        color = FAMILY_COLORS.get(family_map.get(model, "Other"), FAMILY_COLORS["Other"])
        ax.plot(
            x,
            y,
            color=color,
            linewidth=1.15,
            alpha=0.92,
            linestyle=line_styles[index % len(line_styles)],
            marker=markers[index % len(markers)],
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.8,
            label=short_model_name(model),
            zorder=3,
        )
        valid = np.isfinite(y) & np.isfinite(low) & np.isfinite(high)
        ax.errorbar(x[valid], y[valid], yerr=np.vstack([y[valid] - low[valid], high[valid] - y[valid]]),
                    fmt="none", ecolor=color, elinewidth=0.55, alpha=0.34, capsize=1.5, zorder=2)

    finite_bounds = np.concatenate([
        data["sample_f1_ci_low"].to_numpy(float),
        data["sample_f1_ci_high"].to_numpy(float),
    ])
    finite_bounds = finite_bounds[np.isfinite(finite_bounds)]
    if finite_bounds.size:
        span = float(finite_bounds.max() - finite_bounds.min())
        padding = max(0.02, span * 0.06)
        y_min = max(0.0, math.floor((finite_bounds.min() - padding) * 20) / 20)
        y_max = min(1.0, math.ceil((finite_bounds.max() + padding) * 20) / 20)
        ax.set_ylim(y_min, y_max)
    ax.set_xticks(x, bin_order)
    ax.set_xlabel("Reference MDT team size")
    ax.set_ylabel("Sample-wise specialist F1")
    ax.set_xlim(-0.3, len(bin_order) - 0.7)
    clean_axes(ax, light_y_grid=True)
    ax.legend(
        frameon=False,
        title="Model",
        title_fontsize=7,
        fontsize=6.2,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        columnspacing=1.15,
        handlelength=2.5,
    )
    fig.subplots_adjust(top=0.73)
    save_svg(fig, output_path)


def plot_team_size_error(
    model_metrics: pd.DataFrame,
    model_order: list[str],
    output_path: Path,
) -> None:
    data = ordered_metrics(model_metrics, model_order)
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(6.1, max(3.8, len(data) * 0.38)))
    for i, row in enumerate(data.itertuples(index=False)):
        color = FAMILY_COLORS.get(row.model_family, FAMILY_COLORS["Other"])
        ax.plot([row.mean_reference_team_size, row.mean_predicted_team_size], [i, i],
                color="#B8B8B8", linewidth=1.1, zorder=1)
        ax.scatter(row.mean_reference_team_size, i, s=28, facecolor="white",
                   edgecolor=color, linewidth=1.0, zorder=2)
        ax.scatter(row.mean_predicted_team_size, i, s=30, facecolor=color,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(data["mean_reference_team_size"].mean(), color="#D0D0D0", linewidth=0.7, linestyle="--")
    ax.set_yticks(y, [short_model_name(model) for model in data["model_name"]])
    ax.invert_yaxis()
    ax.set_xlabel("Mean MDT team size")
    ax.set_ylabel("Model")
    clean_axes(ax, light_y_grid=False)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#555555", label="Reference"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="white", label="Predicted"),
    ], frameon=False, loc="lower right")
    save_svg(fig, output_path)


def plot_error_taxonomy(
    error_taxonomy: pd.DataFrame,
    model_order: list[str],
    output_path: Path,
) -> None:
    columns = [
        "missing_key_specialist_cases", "generic_overassembly_cases",
        "cross_specialty_substitution_cases", "over_specific_fragmentation_cases",
        "hallucinated_or_unmapped_role_cases", "underassembly_cases", "overassembly_cases",
    ]
    labels = [
        "Missing key specialist", "Generic overassembly", "Cross-specialty substitution",
        "Over-specific fragmentation", "Unmapped role", "Underassembly", "Overassembly",
    ]
    data = error_taxonomy.set_index("model_name").reindex(model_order)
    matrix = data[columns].div(data["n_cases"], axis=0).to_numpy(float)
    cmap = LinearSegmentedColormap.from_list("error_blue", ["#F5F5F5", "#C7DCEB", "#5B8DB8", "#183B5B"])
    fig, ax = plt.subplots(figsize=(8.6, max(3.8, len(model_order) * 0.42)))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(0.5, np.nanmax(matrix)), aspect="auto")
    taxonomy_labels = [textwrap.fill(label, width=15) for label in labels]
    ax.set_xticks(np.arange(len(labels)), taxonomy_labels, rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=5.8)
    ax.set_yticks(np.arange(len(model_order)), [short_model_name(model) for model in model_order])
    ax.set_xlabel("Rule-based error category")
    ax.set_ylabel("Model")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if matrix[i, j] > np.nanmax(matrix) * 0.55 else "#303030")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("Proportion of cases")
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.21, bottom=0.23, right=0.92)
    save_svg(fig, output_path)


def plot_lt4_exploratory(
    team_metrics: pd.DataFrame,
    model_order: list[str],
    output_path: Path,
) -> None:
    data = team_metrics[team_metrics["reference_team_size_bin"] == "<4"].set_index("model_name").reindex(model_order)
    if data["n_cases"].fillna(0).sum() == 0:
        return
    values = data["sample_f1"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(8.3, len(model_order) * 0.76), 3.3))
    ax.scatter(np.arange(len(model_order)), values, s=32, color="#4C78A8", edgecolor="white", linewidth=0.6)
    labels = [textwrap.fill(short_model_name(model), width=12) for model in model_order]
    ax.set_xticks(np.arange(len(model_order)), labels, rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=6.2)
    ax.set_ylabel("Sample-wise specialist F1")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
    clean_axes(ax, light_y_grid=True)
    fig.subplots_adjust(bottom=0.23)
    save_svg(fig, output_path)


def create_all_figures(
    model_metrics: pd.DataFrame,
    role_level: pd.DataFrame,
    team_metrics: pd.DataFrame,
    collapsed_metrics: pd.DataFrame,
    collapsed_order: list[str],
    error_taxonomy: pd.DataFrame,
    reference_inventory: pd.DataFrame,
    model_order: list[str],
) -> list[Path]:
    configure_matplotlib()
    outputs = [
        FIGURES_DIR / "fig2a_overall_specialist_f1.svg",
        FIGURES_DIR / "fig2b_precision_recall_team_size.svg",
        FIGURES_DIR / "fig2c_role_level_recall_heatmap.svg",
        FIGURES_DIR / "fig2d_team_size_bin_f1.svg",
        FIGURES_DIR / "fig2d_team_size_bin_f1_collapsed.svg",
        FIGURES_DIR / "supp_r2_team_size_error.svg",
        FIGURES_DIR / "supp_r2_error_taxonomy.svg",
        FIGURES_DIR / "supp_r2_role_precision_heatmap.svg",
    ]
    plot_fig2a_overall_f1(model_metrics, model_order, outputs[0])
    plot_fig2b_precision_recall(model_metrics, model_order, outputs[1])
    plot_role_heatmap(role_level, reference_inventory, model_order, "recall", "Role-level recall", outputs[2])
    plot_fig2d_team_size_bins(team_metrics, model_metrics, model_order, TEAM_BIN_ORDER, outputs[3])
    plot_fig2d_team_size_bins(collapsed_metrics, model_metrics, model_order, collapsed_order, outputs[4])
    plot_team_size_error(model_metrics, model_order, outputs[5])
    plot_error_taxonomy(error_taxonomy, model_order, outputs[6])
    plot_role_heatmap(role_level, reference_inventory, model_order, "precision", "Role-level precision", outputs[7])
    if "<4" in set(team_metrics["reference_team_size_bin"]):
        exploratory = FIGURES_DIR / "exploratory_r2_team_size_lt4.svg"
        plot_lt4_exploratory(team_metrics, model_order, exploratory)
        outputs.append(exploratory)
    return [path for path in outputs if path.exists()]



def role_distribution(series: pd.Series) -> Counter[str]:
    counter: Counter[str] = Counter()
    for value in series:
        counter.update(deserialize_list(value))
    return counter


def markdown_table(rows: list[tuple[Any, ...]], headers: tuple[str, ...]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_qc_report(
    parsed: pd.DataFrame,
    model_metrics: pd.DataFrame,
    per_case: pd.DataFrame,
    role_level: pd.DataFrame,
    team_metrics: pd.DataFrame,
    reference_inventory: pd.DataFrame,
    unmapped_roles: pd.DataFrame,
    output_inventory: pd.DataFrame,
    used_files: list[str],
    collapsed_order: list[str],
    collapse_eight: bool,
    output_path: Path,
) -> None:
    model_case_sets = {
        model: set(group["case_id"])
        for model, group in parsed.groupby("model_name", sort=False)
    }
    unique_case_sets = {frozenset(values) for values in model_case_sets.values()}
    reference_cases = set(reference_inventory["case_id"])
    parse_failures = int((~parsed["parse_success"]).sum())
    invalid_format = int((~parsed["parse_method"].isin(["json", "native_dict", "native_list"])).sum())
    empty_predictions = int((parsed["raw_predicted_role_count"] == 0).sum())
    empty_references = int((parsed["reference_team_size"] == 0).sum())
    reference_support = reference_role_support(reference_inventory)
    predicted_distribution = role_distribution(parsed["predicted_roles_canonical"])
    reference_distribution = role_distribution(reference_inventory["reference_roles_canonical"])
    low_frequency_roles = sorted((role, count) for role, count in reference_support.items() if count < 20)

    model_rows = []
    for row in model_metrics.itertuples(index=False):
        missing = len(reference_cases - model_case_sets.get(row.model_name, set()))
        model_rows.append((short_model_name(row.model_name), row.n_cases, missing, f"{row.parse_success_rate:.3f}"))

    reference_size_counts = reference_inventory["reference_team_size"].value_counts().sort_index()
    bin_counts = (
        reference_inventory.assign(
            reference_team_size_bin=reference_inventory["reference_team_size"].map(reference_team_size_bin)
        )["reference_team_size_bin"].value_counts()
    )
    sparse_bins = [(bin_name, int(bin_counts.get(bin_name, 0))) for bin_name in ALL_TEAM_BIN_ORDER if int(bin_counts.get(bin_name, 0)) < SPARSE_BIN_THRESHOLD]

    best = model_metrics.loc[model_metrics["sample_f1"].idxmax()]
    highest_recall = model_metrics.loc[model_metrics["sample_recall"].idxmax()]
    highest_precision = model_metrics.loc[model_metrics["sample_precision"].idxmax()]
    most_over = model_metrics.loc[model_metrics["mean_team_size_error"].idxmax()]
    most_under = model_metrics.loc[model_metrics["mean_team_size_error"].idxmin()]

    support_by_role = reference_inventory["reference_roles_canonical"].map(deserialize_list).explode().value_counts()
    average_recall = role_level.groupby("canonical_role")["recall"].mean()
    eligible_low_recall = [
        (role, int(support_by_role[role]), float(average_recall.get(role, np.nan)))
        for role in support_by_role.index
        if int(support_by_role[role]) >= 20 and np.isfinite(average_recall.get(role, np.nan))
    ]
    eligible_low_recall.sort(key=lambda item: item[2])

    trend_rows = []
    for model, group in per_case.groupby("model_name"):
        if group["reference_team_size"].nunique() > 1:
            correlation = float(np.corrcoef(group["reference_team_size"], group["f1"])[0, 1])
            trend_rows.append((model, correlation))
    negative_trends = sum(correlation < 0 for _, correlation in trend_rows if np.isfinite(correlation))
    total_trends = sum(np.isfinite(correlation) for _, correlation in trend_rows)

    unknown_families = sorted(model_metrics.loc[model_metrics["model_family"] == "Other", "model_name"].tolist())
    generic_oncology_count = sum(
        normalize_role_text(role) in {"oncology", "oncologist"}
        for value in parsed["predicted_roles_raw"]
        for role in deserialize_list(value)
    )
    top_unmapped_rows: list[tuple[Any, ...]] = []
    if not unmapped_roles.empty:
        top_unmapped_rows = [tuple(row) for row in unmapped_roles.head(50)[["source", "raw_role", "count"]].itertuples(index=False, name=None)]

    lines = [
        "# MDTBench R2 Specialist Routing QC Report",
        "",
        "## Evaluation conventions",
        "",
        "- The 2025 case universe comes from `MDTBench_dataset/runs/2025/mdt_index.jsonl`.",
        "- Ground-truth roles come only from each referenced transcript's top-level `attendance` field.",
        "- Each model is evaluated only on cases for which that model has an output inside the 2025 index.",
        "- `Chair` is excluded because R2 predicts specialist routing rather than meeting moderation.",
        "- Unqualified `oncology` or `oncologist` maps to Medical Oncology.",
        "- Canonicalization occurs before set comparison; duplicate synonyms count once per case.",
        "",
        "## 1. Input files",
        "",
        f"- Ground-truth index cases: **{len(reference_inventory)}**",
        f"- Model output files read: **{len(used_files)}**",
        f"- Models identified: **{parsed['model_name'].nunique()}**",
        f"- All models have identical case sets: **{'yes' if len(unique_case_sets) == 1 else 'no'}**",
        "",
        markdown_table(model_rows, ("Model", "Cases evaluated", "Missing vs 2025 index", "Parse success")),
        "",
        "Files read:",
        "",
        *[f"- `{path}`" for path in used_files],
        "",
        "## 2. Parsing",
        "",
        f"- Parse failures: **{parse_failures}**",
        f"- Non-standard or fallback formats: **{invalid_format}**",
        f"- Empty predictions after parsing: **{empty_predictions}**",
        f"- Empty canonical references: **{empty_references}**",
        f"- Generic oncology predictions defaulted to Medical Oncology: **{generic_oncology_count}**",
        "",
        "Top unmapped raw roles:",
        "",
        markdown_table(top_unmapped_rows, ("Source", "Raw role", "Count")) if top_unmapped_rows else "No unmapped roles.",
        "",
        "## 3. Canonical mapping summary",
        "",
        f"- Canonical role universe: **{len(CANONICAL_ROLES)}** roles",
        f"- Canonical roles observed in references: **{len(reference_distribution)}**",
        f"- Canonical roles observed in predictions: **{len(predicted_distribution)}**",
        f"- Models assigned to `Other` family: **{', '.join(unknown_families) if unknown_families else 'none'}**",
        "",
        "Reference role support:",
        "",
        markdown_table([(role, count) for role, count in reference_support.most_common()], ("Canonical role", "Support")),
        "",
        "Predicted role mentions:",
        "",
        markdown_table(predicted_distribution.most_common(), ("Canonical role", "Mentions")),
        "",
        f"Low-frequency reference roles (support <20): **{len(low_frequency_roles)}**",
        "",
        ", ".join(f"{role} (n={count})" for role, count in low_frequency_roles) or "None",
        "",
        "## 4. Team size summary",
        "",
        "Reference team-size distribution after excluding Chair:",
        "",
        markdown_table([(int(size), int(count)) for size, count in reference_size_counts.items()], ("Reference team size", "Cases")),
        "",
        "Mean predicted and reference team size by model:",
        "",
        markdown_table([
            (short_model_name(row.model_name), f"{row.mean_predicted_team_size:.2f}", f"{row.mean_reference_team_size:.2f}", f"{row.mean_team_size_error:+.2f}")
            for row in model_metrics.itertuples(index=False)
        ], ("Model", "Mean predicted", "Mean reference", "Mean error")),
        "",
        "Main-bin sample counts in the full reference index:",
        "",
        markdown_table([(bin_name, int(bin_counts.get(bin_name, 0))) for bin_name in ALL_TEAM_BIN_ORDER], ("Bin", "Cases")),
        "",
        f"Sparse bins (n < {SPARSE_BIN_THRESHOLD}): **{', '.join(f'{name} (n={count})' for name, count in sparse_bins) or 'none'}**",
        f"Collapsed-bin order: **{', '.join(collapsed_order)}**",
        f"The 8-case bin was merged with >=9: **{'yes' if collapse_eight else 'no'}**",
        "",
        "## 5. Main findings quick summary",
        "",
        f"- Best sample-F1: **{short_model_name(best.model_name)}** ({best.sample_f1:.3f})",
        f"- Highest sample recall: **{short_model_name(highest_recall.model_name)}** ({highest_recall.sample_recall:.3f})",
        f"- Highest sample precision: **{short_model_name(highest_precision.model_name)}** ({highest_precision.sample_precision:.3f})",
        f"- Most over-referring by mean team-size error: **{short_model_name(most_over.model_name)}** ({most_over.mean_team_size_error:+.2f})",
        f"- Most under-referring by mean team-size error: **{short_model_name(most_under.model_name)}** ({most_under.mean_team_size_error:+.2f})",
        f"- Models with negative case-level F1/team-size correlation: **{negative_trends}/{total_trends}**",
        "- Lowest average role recall among support >=20: " + ", ".join(
            f"{role} (support={support}, recall={recall:.2f})" for role, support, recall in eligible_low_recall[:10]
        ),
        "",
        "## Warnings",
        "",
    ]
    warnings: list[str] = []
    if parse_failures:
        warnings.append(f"{parse_failures} model-case outputs failed parsing.")
    if empty_references:
        warnings.append(f"{empty_references} model-case rows had empty canonical references.")
    if not unmapped_roles.empty:
        warnings.append(f"{int(unmapped_roles['count'].sum())} unmapped raw-role mentions were assigned to Other.")
    if len(unique_case_sets) != 1:
        warnings.append("Model case coverage differs; metrics use each model's actual predicted cases only.")
    if sparse_bins:
        warnings.append("Main team-size bins contain sparse groups; use the collapsed-bin figure for sensitivity analysis.")
    if unknown_families:
        warnings.append("Some models could not be assigned to a known family and were labeled Other.")
    lines.extend([f"- {warning}" for warning in warnings] or ["- None."])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_tables(
    parsed: pd.DataFrame,
    model_metrics: pd.DataFrame,
    per_case: pd.DataFrame,
    role_level: pd.DataFrame,
    team_metrics: pd.DataFrame,
    collapsed_metrics: pd.DataFrame,
    error_taxonomy: pd.DataFrame,
    model_order_df: pd.DataFrame,
    family_df: pd.DataFrame,
    unmapped_roles: pd.DataFrame,
    output_inventory: pd.DataFrame,
    reference_inventory: pd.DataFrame,
) -> list[Path]:
    tables = {
        "parsed_predictions.csv": parsed,
        "model_metrics.csv": model_metrics,
        "per_case_metrics.csv": per_case,
        "role_level_metrics.csv": role_level,
        "team_size_bin_metrics.csv": team_metrics,
        "team_size_bin_metrics_collapsed.csv": collapsed_metrics,
        "error_taxonomy.csv": error_taxonomy,
        "model_order_used.csv": model_order_df,
        "model_family_mapping.csv": family_df,
        "unmapped_roles_for_review.csv": unmapped_roles,
        "input_output_inventory.csv": output_inventory,
        "reference_inventory.csv": reference_inventory,
    }
    paths: list[Path] = []
    for filename, frame in tables.items():
        path = TABLES_DIR / filename
        frame.to_csv(path, index=False)
        paths.append(path)
    mapping_path = TABLES_DIR / "canonical_role_mapping.json"
    save_canonical_mapping(mapping_path)
    paths.append(mapping_path)
    return paths


def create_notebook(notebook_path: Path) -> None:
    import nbformat as nbf

    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            "# MDTBench R2 Specialist Routing / MDT Assembly\n\n"
            "This notebook executes the same canonicalization, multilabel evaluation, "
            "team-size analysis, role-level analysis, SVG plotting, and QC logic as "
            "`analyze_r2_mdt_assembly.py`. Ground truth is read from the 2025 index and "
            "the referenced transcript `attendance` fields."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n"
            "R2_DIR = Path('/srv2/pwan0442/mdt-genai/plot/R2')\n"
            "sys.path.insert(0, str(R2_DIR))\n"
            "from analyze_r2_mdt_assembly import *\n"
            "ensure_directories()\n"
            "save_canonical_mapping(TABLES_DIR / 'canonical_role_mapping.json')"
        ),
        nbf.v4.new_markdown_cell("## 1. Inspect inputs and load ground-truth attendance"),
        nbf.v4.new_code_cell(
            "output_inventory = inspect_outputs()\n"
            "references, reference_inventory = load_ground_truth()\n"
            "display(output_inventory)\n"
            "display(reference_inventory.head())"
        ),
        nbf.v4.new_markdown_cell("## 2. Parse model predictions and canonicalize role sets"),
        nbf.v4.new_code_cell(
            "parsed, unmapped_roles, used_files = load_predictions_and_references(references)\n"
            "display(parsed.head())\n"
            "display(unmapped_roles.head(20))"
        ),
        nbf.v4.new_markdown_cell("## 3. Compute case-level, role-level, and model-level multilabel metrics"),
        nbf.v4.new_code_cell(
            "per_case = compute_case_metrics(parsed)\n"
            "role_level = compute_role_metrics(parsed)\n"
            "model_metrics = compute_model_metrics(parsed, per_case, role_level)\n"
            "display(model_metrics)"
        ),
        nbf.v4.new_markdown_cell("## 4. Team-size bins and rule-based error taxonomy"),
        nbf.v4.new_code_cell(
            "team_metrics, collapsed_metrics, collapsed_order, collapse_eight = compute_team_size_bin_metrics(per_case)\n"
            "error_taxonomy = compute_error_taxonomy(parsed, per_case)\n"
            "model_order_df, family_df, model_order = build_model_metadata(model_metrics)\n"
            "display(team_metrics.head())\n"
            "display(error_taxonomy)"
        ),
        nbf.v4.new_markdown_cell("## 5. Save CSV/JSON tables"),
        nbf.v4.new_code_cell(
            "created_tables = save_tables(parsed, model_metrics, per_case, role_level, team_metrics, "
            "collapsed_metrics, error_taxonomy, model_order_df, family_df, unmapped_roles, "
            "output_inventory, reference_inventory)\n"
            "created_tables"
        ),
        nbf.v4.new_markdown_cell("## 6. Generate standalone SVG figures"),
        nbf.v4.new_code_cell(
            "created_figures = create_all_figures(model_metrics, role_level, team_metrics, "
            "collapsed_metrics, collapsed_order, error_taxonomy, reference_inventory, model_order)\n"
            "created_figures"
        ),
        nbf.v4.new_markdown_cell("## 7. Write QC report"),
        nbf.v4.new_code_cell(
            "write_qc_report(parsed, model_metrics, per_case, role_level, team_metrics, "
            "reference_inventory, unmapped_roles, output_inventory, used_files, collapsed_order, "
            "collapse_eight, LOGS_DIR / 'qc_report.md')\n"
            "LOGS_DIR / 'qc_report.md'"
        ),
    ]
    notebook_path.write_text(nbf.writes(notebook), encoding="utf-8")


def run_analysis() -> dict[str, Any]:
    ensure_directories()
    output_inventory = inspect_outputs()
    references, reference_inventory = load_ground_truth()
    parsed, unmapped_roles, used_files = load_predictions_and_references(references)
    per_case = compute_case_metrics(parsed)
    role_level = compute_role_metrics(parsed)
    model_metrics = compute_model_metrics(parsed, per_case, role_level)
    team_metrics, collapsed_metrics, collapsed_order, collapse_eight = compute_team_size_bin_metrics(per_case)
    error_taxonomy = compute_error_taxonomy(parsed, per_case)
    model_order_df, family_df, model_order = build_model_metadata(model_metrics)

    created_tables = save_tables(
        parsed, model_metrics, per_case, role_level, team_metrics, collapsed_metrics,
        error_taxonomy, model_order_df, family_df, unmapped_roles, output_inventory,
        reference_inventory,
    )
    created_figures = create_all_figures(
        model_metrics, role_level, team_metrics, collapsed_metrics, collapsed_order,
        error_taxonomy, reference_inventory, model_order,
    )
    qc_path = LOGS_DIR / "qc_report.md"
    write_qc_report(
        parsed, model_metrics, per_case, role_level, team_metrics, reference_inventory,
        unmapped_roles, output_inventory, used_files, collapsed_order, collapse_eight, qc_path,
    )
    notebook_path = R2_DIR / "analyze_r2_mdt_assembly.ipynb"
    create_notebook(notebook_path)

    sparse_counts = (
        reference_inventory.assign(
            bin=reference_inventory["reference_team_size"].map(reference_team_size_bin)
        )["bin"].value_counts()
    )
    warnings: list[str] = []
    if not unmapped_roles.empty:
        warnings.append(f"unmapped raw-role mentions: {int(unmapped_roles['count'].sum())}")
    if parsed["model_name"].nunique() and parsed.groupby("model_name")["case_id"].nunique().nunique() > 1:
        warnings.append("model case coverage differs")
    sparse = [f"{name} (n={int(sparse_counts.get(name, 0))})" for name in ALL_TEAM_BIN_ORDER if int(sparse_counts.get(name, 0)) < SPARSE_BIN_THRESHOLD]
    if sparse:
        warnings.append("sparse bins: " + ", ".join(sparse))
    parse_failures = int((~parsed["parse_success"]).sum())
    if parse_failures:
        warnings.append(f"failed parsing rows: {parse_failures}")

    print("Created CSV/JSON tables:")
    for path in created_tables:
        print(f"  {path}")
    print("Created SVG figures:")
    for path in created_figures:
        print(f"  {path}")
    print(f"Created QC report:\n  {qc_path}")
    print(f"Created notebook:\n  {notebook_path}")
    print("Warnings:")
    for warning in warnings or ["none"]:
        print(f"  {warning}")
    return {
        "tables": [str(path) for path in created_tables],
        "figures": [str(path) for path in created_figures],
        "qc_report": str(qc_path),
        "notebook": str(notebook_path),
        "warnings": warnings,
    }


if __name__ == "__main__":
    run_analysis()
