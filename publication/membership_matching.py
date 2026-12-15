"""Original MDT membership role matching, extracted without changing rules."""
from __future__ import annotations
import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Optional
EXCLUDED_REFERENCE_ROLES = {"chair"}
CANONICAL_ROLE_ALIASES: dict[str, list[str]] = {'Interventional Radiology': ['interventional radiology', 'interventional radiologist', 'ir', 'image guided intervention', 'vascular interventional radiology', 'interventional neuroradiology', 'neurointerventional radiology', 'neuro interventional radiology', 'pediatric interventional radiology'], 'Radiation Oncology': ['radiation oncology', 'radiation oncologist', 'radiotherapy', 'radiation therapy', 'radiation medicine', 'radiation oncology specialist'], 'Breast Surgery': ['breast surgery', 'breast surgeon', 'breast surgical oncologist', 'breast oncology surgeon', 'breast surgical oncology'], 'Thoracic Surgery': ['thoracic surgery', 'thoracic surgeon', 'cardiothoracic surgeon', 'cardiothoracic surgery', 'chest surgeon', 'pediatric thoracic surgery', 'thoracic transplant surgery', 'lung transplant', 'lung transplantation'], 'Neurosurgery': ['neurosurgery', 'neurosurgeon', 'neuro oncology surgery', 'brain surgeon', 'pediatric neurosurgery', 'paediatric neurosurgery', 'spinal surgery', 'spine surgery', 'orthopaedic spine surgery', 'orthopedic spine surgery'], 'Hepatobiliary Surgery': ['hepatobiliary surgery', 'hpb surgery', 'hepatopancreatobiliary surgery', 'hepato pancreato biliary surgery'], 'Colorectal Surgery': ['colorectal surgery', 'colorectal surgeon'], 'Surgical Oncology': ['surgical oncology', 'surgical oncologist', 'oncology surgery', 'cancer surgeon', 'orthopedic oncology surgery', 'orthopaedic oncology', 'orthopedic oncology'], 'Gynecologic Oncology': ['gynecologic oncology', 'gynaecologic oncology', 'gynecological oncology', 'gynaecological oncology', 'gynecologic oncology surgery', 'gynaecologic oncology surgery', 'gynaecological surgery'], 'Medical Genetics': ['medical genetics', 'clinical genetics', 'clinical geneticist', 'geneticist', 'molecular genetics', 'genetic counseling', 'genetic counselling', 'genetics counseling', 'metabolic genetics', 'metabolism genetics', 'mitochondrial disease specialist', 'mitochondrial medicine'], 'Nuclear Medicine': ['nuclear medicine', 'nuclear medicine physician', 'pet specialist', 'pet ct specialist', 'molecular imaging'], 'Medical Oncology': ['medical oncology', 'medical oncologist', 'oncology', 'oncologist', 'clinical oncology', 'systemic therapy', 'chemotherapy specialist', 'immunotherapy specialist', 'pediatric oncology', 'paediatric oncology', 'pediatric neuro oncology', 'hematology oncology', 'haematology oncology', 'breast oncology'], 'Pathology': ['pathology', 'pathologist', 'histopathology', 'histopathologist', 'pathology specialist', 'anatomical pathology', 'molecular pathology', 'molecular pathology genomics', 'cytopathology', 'neuropathology', 'dermatopathology', 'clinical pathology', 'hematopathology'], 'Radiology': ['radiology', 'radiologist', 'diagnostic radiology', 'imaging specialist', 'medical imaging', 'neuroradiology', 'diagnostic neuroradiology', 'thoracic radiology', 'cardiothoracic radiology', 'breast radiology', 'genitourinary radiology', 'paediatric radiology', 'pediatric radiology', 'skeletal radiology', 'neuroimaging', 'ocular imaging radiology', 'ophthalmic imaging'], 'General Surgery': ['general surgery', 'general surgeon', 'surgery', 'surgeon', 'gi surgery', 'gastrointestinal surgery', 'surgical gastroenterology', 'upper gi surgery', 'bariatric surgery', 'laparoscopic surgery', 'minimally invasive surgery', 'endocrine surgery', 'thyroid surgery', 'trauma surgery'], 'Neurology': ['neurology', 'neurologist', 'neuro oncology', 'neuro oncologist', 'stroke neurology', 'vascular neurology', 'stroke medicine', 'stroke physician', 'movement disorders neurology', 'neuromuscular neurology', 'neuromuscular medicine', 'pediatric neurology', 'paediatric neurology', 'epileptology', 'neuroimmunology', 'sleep medicine', 'neurology sleep medicine'], 'Urology': ['urology', 'urologist', 'urologic oncology', 'uro oncology', 'genitourinary oncology', 'reconstructive urology', 'urology andrology', 'pediatric urology', 'urogynecology', 'pelvic floor disorders'], 'Pulmonology': ['pulmonology', 'pulmonologist', 'pulmonary medicine', 'chest physician', 'interventional pulmonology', 'pediatric pulmonology', 'sleep pulmonology'], 'Respiratory Medicine': ['respiratory medicine', 'respiratory physician', 'respiratory specialist', 'respiratory therapy', 'pulmonary rehabilitation'], 'Gastroenterology': ['gastroenterology', 'gastroenterologist', 'medical gastroenterology', 'gastroenterology endoscopy', 'endoscopy', 'inflammatory bowel disease specialist', 'pediatric gastroenterology', 'paediatric gastroenterology', 'pediatric gastroenterology hepatology'], 'Hepatology': ['hepatology', 'hepatologist', 'transplant hepatology', 'pediatric hepatology', 'gastroenterology hepatology'], 'Endocrinology': ['endocrinology', 'endocrinologist', 'adult endocrinology', 'diabetology', 'diabetes and endocrinology', 'metabolic medicine', 'metabolism', 'metabolic bone', 'bone and mineral medicine', 'bone health', 'osteoporosis clinic', 'pediatric endocrinology', 'reproductive endocrinology', 'reproductive endocrinology and infertility', 'gynaecology endocrinology', 'gynecology endocrinology'], 'Reproductive Medicine': ['reproductive medicine', 'fertility medicine', 'fertility counseling', 'fertility counselling', 'reproductive health'], 'Gynecology': ['gynecology', 'gynaecology', 'gynecologist', 'gynaecologist', 'gynecology surgery', 'gynaecology surgery', 'gynecologic surgery', 'obstetrics and gynecology', 'obstetrics and gynaecology', 'obstetrics gynecology', 'obstetrics gynaecology', 'urogynecology', 'pediatric gynecology', 'pediatric and adolescent gynecology'], 'Obstetrics': ['obstetrics', 'obstetric medicine', 'obstetric anaesthesia', 'obstetric anesthesia', 'fetal medicine', 'maternal fetal medicine', 'maternal fetal medicine specialist', 'obstetrics maternal medicine', 'obstetrics maternal fetal medicine', 'fetal cardiology'], 'Palliative Care': ['palliative care', 'palliative medicine', 'palliative care physician', 'supportive care', 'pain and palliative care', 'neuropalliative care'], 'Oncology Nursing': ['oncology nursing', 'oncology nurse', 'cancer nurse', 'specialist nursing', 'specialist nurse', 'clinical nurse specialist', 'wound care nursing'], 'Allied Health': ['allied health', 'physiotherapy', 'physical therapy', 'physical therapist', 'dietitian', 'dietician', 'dietetics', 'nutrition', 'nutritionist', 'clinical nutrition', 'clinical nutritionist', 'nutrition support', 'nutrition services', 'nutrition and dietetics', 'social work', 'social worker', 'psychology', 'psychologist', 'clinical psychology', 'neuropsychology', 'occupational therapy', 'speech therapy', 'speech therapist', 'speech pathology', 'speech language pathology', 'speech and language therapy', 'orthoptics', 'low vision rehabilitation', 'vestibular rehabilitation', 'pelvic floor physiotherapy', 'pelvic floor physical therapy', 'cardiovascular physiotherapy', 'trauma psychology', 'family therapy', 'lactation consultant', 'podiatry', 'cultural safety', 'cultural safety advisor', 'cultural safety lead', 'maori health'], 'Internal Medicine': ['internal medicine', 'general medicine', 'general practice', 'family medicine', 'primary care', 'hospital medicine', 'general physician'], 'Infectious Diseases': ['infectious diseases', 'infectious disease', 'infection control', 'hiv medicine', 'hiv aids specialty', 'tuberculosis', 'tuberculosis control', 'pediatric infectious disease', 'pediatric infectious diseases', 'paediatric infectious diseases', 'sexual health gum medicine'], 'Pharmacy': ['pharmacy', 'pharmacist', 'clinical pharmacy', 'clinical pharmacology', 'pharmacology', 'pharmacy clinical pharmacology', 'anticoagulation pharmacy', 'clinical pharmacology toxicology'], 'Pediatrics': ['pediatrics', 'paediatrics', 'pediatric medicine', 'paediatrician', 'general pediatrics', 'developmental pediatrics', 'developmental paediatrics', 'developmental medicine', 'neurodevelopmental pediatrics', 'neurodevelopmental medicine', 'adolescent medicine', 'child protection', 'child protection services', 'pediatrics neonatology'], 'Neonatology': ['neonatology', 'neonatal intensive care', 'neonatal nursing', 'pediatrics neonatology'], 'Geriatrics': ['geriatrics', 'geriatric medicine', 'geriatrician'], 'Cardiology': ['cardiology', 'cardiologist', 'interventional cardiology', 'electrophysiology', 'cardiac electrophysiology', 'cardiology electrophysiology', 'cardiac imaging', 'echocardiography', 'heart failure specialist', 'heart failure cardiology', 'advanced heart failure transplant cardiology', 'heart failure transplant', 'heart failure and transplant cardiology', 'adult congenital cardiology', 'congenital heart disease adult', 'congenital heart disease specialist', 'pediatric cardiology', 'paediatric cardiology', 'fetal cardiology', 'lipidology', 'hypertension specialist', 'hypertension'], 'Cardiac Surgery': ['cardiac surgery', 'cardiac surgeon', 'congenital cardiac surgery', 'pediatric cardiac surgery', 'cardiac transplant surgery', 'cardiac transplantation', 'cardiac transplant medicine', 'heart failure mechanical circulatory support', 'ecmo', 'ecmo specialist', 'perfusion'], 'Hematology': ['hematology', 'haematology', 'hematologist', 'hematology oncology', 'haematology oncology', 'hematology thrombosis', 'thrombosis', 'coagulation hematology', 'transfusion medicine', 'hematology transfusion medicine', 'bone marrow transplant', 'bone marrow transplantation', 'stem cell transplant', 'hematopoietic stem cell transplantation', 'hematology stem cell transplant', 'pediatric hematology', 'pediatric hematology oncology'], 'Rheumatology': ['rheumatology', 'rheumatologist', 'rheumatology immunology', 'immunology rheumatology', 'vasculitis', 'inflammatory disorders', 'pediatric rheumatology', 'paediatric rheumatology'], 'Immunology': ['immunology', 'clinical immunology', 'allergy immunology', 'allergy and immunology', 'allergology', 'allergiology', 'allergy', 'pediatric immunology', 'transplant immunology', 'infection and immunology', 'clinical immunology laboratory medicine', 'laboratory medicine immunology'], 'Nephrology': ['nephrology', 'nephrologist', 'renal medicine', 'transplant nephrology', 'nephrology transplant medicine', 'hypertension nephrology', 'pediatric nephrology', 'paediatric nephrology'], 'Ophthalmology': ['ophthalmology', 'ophthalmologist', 'neuro ophthalmology', 'ocular oncology', 'vitreoretinal surgery', 'retina surgery', 'medical retina', 'oculoplastic surgery', 'oculoplastics', 'cornea external disease', 'corneal surgery', 'optometry', 'visual electrophysiology', 'ophthalmology orthoptics', 'oculopathy', 'pediatric ophthalmology'], 'Anesthesiology': ['anesthesiology', 'anaesthesiology', 'anesthesia', 'anaesthesia', 'anaesthetics', 'anesthetics', 'anaesthetist', 'cardiac anesthesia', 'cardiac anaesthesiology', 'cardiothoracic anesthesia', 'neuroanesthesia', 'neuroanaesthesia', 'pediatric anesthesia', 'pediatric anesthesiology', 'paediatric anaesthesia', 'obstetric anesthesia', 'obstetric anaesthesia', 'anesthesiology pain medicine', 'anesthesiology critical care', 'anaesthesia intensive care'], 'Intensive Care': ['intensive care', 'intensive care medicine', 'critical care', 'critical care medicine', 'icu', 'intensive care unit icu', 'intensivist', 'neurocritical care', 'neurointensivist', 'cardiac intensive care', 'surgical critical care', 'pediatric intensive care', 'paediatric intensive care', 'pediatric critical care', 'pediatric intensivist', 'anesthesiology icu'], 'Vascular Surgery': ['vascular surgery', 'vascular surgeon'], 'Vascular Medicine': ['vascular medicine'], 'Orthopedic Surgery': ['orthopedic surgery', 'orthopaedic surgery', 'orthopedics', 'orthopaedics', 'pediatric orthopedics', 'pediatric orthopedic surgery', 'pediatric orthopaedic surgery', 'orthopedic trauma', 'trauma and orthopedics', 'orthopaedic arthroplasty', 'hand surgery', 'sports medicine'], 'Otolaryngology': ['otolaryngology', 'otorhinolaryngology', 'ent', 'ent surgery', 'ear nose and throat', 'ear nose throat', 'head and neck surgery', 'pediatric otolaryngology', 'eent'], 'Pediatric Surgery': ['pediatric surgery', 'paediatric surgery'], 'Plastic Surgery': ['plastic surgery', 'plastics', 'reconstructive surgery', 'plastic and reconstructive surgery', 'craniofacial surgery', 'wound care plastic surgery', 'wound care specialist'], 'Dermatology': ['dermatology', 'dermatologist', 'dermatologic surgery', 'pediatric dermatology', 'wound care dermatology', 'wound care'], 'Psychiatry': ['psychiatry', 'psychiatrist', 'child psychiatry', 'child and adolescent psychiatry', 'neuropsychiatry', 'neuro psychiatry', 'psychiatry addiction medicine', 'addiction medicine'], 'Emergency Medicine': ['emergency medicine', 'pediatric emergency medicine'], 'Microbiology': ['microbiology', 'clinical microbiology', 'medical microbiology', 'virology', 'microbiology virology'], 'Laboratory Medicine': ['laboratory medicine', 'clinical biochemistry', 'biochemistry', 'clinical chemistry', 'tissue banking'], 'Toxicology': ['toxicology', 'toxicologist', 'clinical toxicology', 'medical toxicology'], 'Rehabilitation Medicine': ['rehabilitation medicine', 'physical medicine rehabilitation', 'physical medicine and rehabilitation', 'rehabilitation', 'neuro rehabilitation', 'pediatric rehabilitation medicine', 'physiotherapy and rehabilitation'], 'Transplant Surgery': ['transplant surgery', 'transplantation', 'transplantation medicine', 'transplant medicine', 'thoracic transplant surgery'], 'Dentistry': ['dentistry', 'dentist', 'dental medicine', 'oral medicine', 'oral surgery', 'oral and maxillofacial surgery', 'maxillofacial surgery', 'prosthodontics', 'orthodontics', 'pediatric dentistry', 'dentistry oral medicine'], 'Audiology': ['audiology', 'audiologic', 'hearing specialist', 'hearing assessment', 'audiology vestibular physiology'], 'Pain Medicine': ['pain medicine', 'pain management'], 'Hyperbaric Medicine': ['hyperbaric medicine', 'hyperbaric physician'], 'Nursing': ['nursing', 'nurse', 'neonatal nursing', 'diabetes nursing', 'nursing caregiver education', 'tissue viability'], 'Public Health': ['public health', 'occupational health', 'occupational medicine', 'environmental medicine'], 'Medical Ethics': ['medical ethics', 'ethics'], 'Biomedical Engineering': ['biomedical engineering', 'clinical engineering', 'medical device safety clinical engineering', 'airway equipment engineering', 'digital health', 'medical informatics'], 'MDT Coordinator': ['mdt coordinator', 'multidisciplinary team coordinator'], 'Other': ['other']}

CANONICAL_ROLES = list(CANONICAL_ROLE_ALIASES)

@dataclass(frozen=True)
class CanonicalizedRole:
    raw_role: str
    canonical_role: Optional[str]
    normalized_role: str
    unmapped: bool
    excluded: bool

def normalize_role_text(value: Any) -> str:
    text = unicodedata.normalize('NFKD', str(value or ''))
    text = text.encode('ascii', 'ignore').decode('ascii').strip().lower()
    text = re.sub('\\([^)]*\\)', ' ', text)
    text = text.replace('&', ' and ')
    text = re.sub('[/_-]+', ' ', text)
    text = re.sub('[^a-z0-9\\s]+', ' ', text)
    text = re.sub('\\b(?:dr|prof|consultant|specialist|physician|department|service|team)\\b', ' ', text)
    return re.sub('\\s+', ' ', text).strip()

def build_exact_alias_map() -> dict[str, str]:
    exact: dict[str, str] = {}
    for canonical, aliases in CANONICAL_ROLE_ALIASES.items():
        exact[normalize_role_text(canonical)] = canonical
        for alias in aliases:
            exact[normalize_role_text(alias)] = canonical
    return exact

EXACT_ALIAS_MAP = build_exact_alias_map()

def canonicalize_role(raw_role: Any) -> CanonicalizedRole:
    raw = str(raw_role or '').strip()
    normalized = normalize_role_text(raw)
    if not normalized:
        return CanonicalizedRole(raw, None, normalized, True, False)
    if normalized in EXCLUDED_REFERENCE_ROLES:
        return CanonicalizedRole(raw, None, normalized, False, True)
    exact = EXACT_ALIAS_MAP.get(normalized)
    if exact:
        return CanonicalizedRole(raw, exact, normalized, False, False)
    ordered_patterns: list[tuple[str, str]] = [('interventional.*radiolog|neuro.*interventional', 'Interventional Radiology'), ('radiation|radiotherapy', 'Radiation Oncology'), ('breast.*surg', 'Breast Surgery'), ('thoracic.*surg|cardiothoracic', 'Thoracic Surgery'), ('neurosurg|brain surg|spine surg|spinal surg', 'Neurosurgery'), ('hepato.*biliary|\\bhpb\\b', 'Hepatobiliary Surgery'), ('colorectal', 'Colorectal Surgery'), ('gynec.*oncol|gynaec.*oncol', 'Gynecologic Oncology'), ('surgical.*oncol|oncolog.*surg', 'Surgical Oncology'), ('nuclear|\\bpet\\b|molecular imaging', 'Nuclear Medicine'), ('patholog|histolog|cytolog', 'Pathology'), ('radiolog|imaging|neuroradiolog', 'Radiology'), ('medical.*oncol|\\boncolog', 'Medical Oncology'), ('neuro', 'Neurology'), ('urolog|androlog', 'Urology'), ('pulmon|chest physician', 'Pulmonology'), ('respirat', 'Respiratory Medicine'), ('gastro|endoscop|bowel', 'Gastroenterology'), ('hepat', 'Hepatology'), ('endocr|diabet|metabol|thyroid|bone mineral|osteopor', 'Endocrinology'), ('fertility|reproductive medicine', 'Reproductive Medicine'), ('gynae|gynec', 'Gynecology'), ('obstetric|maternal|fetal', 'Obstetrics'), ('genetic|genomic|mitochondrial disease', 'Medical Genetics'), ('palliat|supportive care', 'Palliative Care'), ('infect|\\bhiv\\b|tuberculosis', 'Infectious Diseases'), ('pharmac', 'Pharmacy'), ('pediatr|paediatr|child protection|adolescent', 'Pediatrics'), ('neonat', 'Neonatology'), ('geriat', 'Geriatrics'), ('cardiac surg|heart surg|ecmo|perfusion', 'Cardiac Surgery'), ('cardio|heart failure|electrophysiol|hypertension', 'Cardiology'), ('hemat|haemat|thrombo|transfusion|bone marrow|stem cell', 'Hematology'), ('rheumat|vasculitis', 'Rheumatology'), ('immun|allerg', 'Immunology'), ('nephro|renal', 'Nephrology'), ('ophthal|ocular|retina|cornea|optometr|oculoplast', 'Ophthalmology'), ('anesth|anaesth|anaesthet', 'Anesthesiology'), ('critical care|intensive care|\\bicu\\b|intensiv', 'Intensive Care'), ('vascular surg', 'Vascular Surgery'), ('vascular medicine', 'Vascular Medicine'), ('orthop|arthroplasty|sports medicine|hand surgery', 'Orthopedic Surgery'), ('otolaryng|otorhinolaryng|\\bent\\b|ear nose|head and neck', 'Otolaryngology'), ('pediatric surg|paediatric surg', 'Pediatric Surgery'), ('plastic|reconstruct|craniofacial', 'Plastic Surgery'), ('dermat|wound care', 'Dermatology'), ('psychiatr|addiction', 'Psychiatry'), ('emergency', 'Emergency Medicine'), ('microbiolog|virolog', 'Microbiology'), ('laboratory|biochem|clinical chemistry', 'Laboratory Medicine'), ('toxicolog', 'Toxicology'), ('rehabilitation|physical medicine', 'Rehabilitation Medicine'), ('transplant', 'Transplant Surgery'), ('dental|dentist|dentistry|maxillofacial|oral medicine|oral surgery|orthodont|prosthodont', 'Dentistry'), ('audiolog|hearing', 'Audiology'), ('pain', 'Pain Medicine'), ('hyperbaric', 'Hyperbaric Medicine'), ('nurs|tissue viability', 'Nursing'), ('physio|physical therap|diet|nutrition|social work|psycholog|occupational therap|speech|orthoptic|cultural safety', 'Allied Health'), ('public health|occupational health|environmental', 'Public Health'), ('ethic', 'Medical Ethics'), ('engineering|informatics|digital health', 'Biomedical Engineering'), ('internal medicine|general medicine|family medicine|general practice|primary care', 'Internal Medicine'), ('general surg|\\bsurg', 'General Surgery')]
    for pattern, canonical in ordered_patterns:
        if re.search(pattern, normalized):
            return CanonicalizedRole(raw, canonical, normalized, False, False)
    return CanonicalizedRole(raw, 'Other', normalized, True, False)

def parse_role_list(raw: Any) -> tuple[list[str], bool, str, str]:
    if isinstance(raw, list):
        return ([str(v).strip() for v in raw if str(v).strip()], True, '', 'native_list')
    if isinstance(raw, dict):
        for key in ('predicted_specialists', 'specialists', 'roles', 'predicted_roles', 'attendance'):
            if isinstance(raw.get(key), list):
                return ([str(v).strip() for v in raw[key] if str(v).strip()], True, '', 'native_dict')
        return ([], False, 'No recognized role-list field', 'native_dict')
    text = str(raw or '').strip()
    if not text:
        return ([], False, 'Empty value', 'empty')
    candidates = [text]
    fenced = re.search('```(?:json|python)?\\s*([\\s\\S]*?)```', text, re.I)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        for parser_name, parser in (('json', json.loads), ('python_literal', ast.literal_eval)):
            try:
                parsed = parser(candidate)
            except Exception:
                continue
            roles, success, error, _ = parse_role_list(parsed)
            if success:
                return (roles, True, '', parser_name)
    list_match = re.search('\\[[\\s\\S]*?\\]', text)
    if list_match:
        for parser_name, parser in (('embedded_json', json.loads), ('embedded_literal', ast.literal_eval)):
            try:
                parsed = parser(list_match.group(0))
            except Exception:
                continue
            if isinstance(parsed, list):
                roles = [str(v).strip() for v in parsed if str(v).strip()]
                return (roles, True, '', parser_name)
    cleaned_lines: list[str] = []
    for chunk in re.split('[\\n;,]+', text):
        role = re.sub('^\\s*(?:[-*\\u2022]+|\\d+[.)])\\s*', '', chunk).strip(' \t"\'')
        role = re.sub('^(?:predicted specialists?|specialists?|roles?)\\s*:\\s*', '', role, flags=re.I)
        if role and (not role.startswith('{')) and (not role.endswith('}')):
            cleaned_lines.append(role)
    if cleaned_lines:
        return (cleaned_lines, True, 'Used delimited-text fallback', 'delimited_text')
    return ([], False, 'Could not extract a role list', 'failed')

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
    return (canonical, unmapped, excluded, duplicate_count)

def safe_divide(numerator: float, denominator: float, both_empty_value: float=0.0) -> float:
    if denominator == 0:
        return both_empty_value
    return float(numerator / denominator)

def compute_case_metric_values(predicted: set[str], reference: set[str]) -> dict[str, Any]:
    tp_roles = predicted & reference
    fp_roles = predicted - reference
    fn_roles = reference - predicted
    tp, fp, fn = (len(tp_roles), len(fp_roles), len(fn_roles))
    if not predicted and (not reference):
        precision = recall = f1 = jaccard = 1.0
    else:
        precision = safe_divide(tp, len(predicted), 0.0)
        recall = safe_divide(tp, len(reference), 0.0)
        f1 = safe_divide(2 * tp, len(predicted) + len(reference), 0.0)
        jaccard = safe_divide(tp, len(predicted | reference), 0.0)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1, 'jaccard': jaccard, 'predicted_team_size': len(predicted), 'reference_team_size': len(reference), 'team_size_error': len(predicted) - len(reference), 'extra_specialist_count': fp, 'missing_specialist_count': fn, 'false_positive_roles': sorted(fp_roles), 'false_negative_roles': sorted(fn_roles)}
