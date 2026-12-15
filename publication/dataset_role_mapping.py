"""Dataset descriptive role mapping, extracted unchanged from the final notebook."""
import re
import unicodedata
from typing import Optional

def normalize_specialist_role_text(role: str) -> str:
    text = unicodedata.normalize('NFKD', str(role)).encode('ascii', 'ignore').decode('ascii')
    text = text.strip().lower()
    text = text.replace('&', ' and ')
    text = re.sub('[/_+–—-]+', ' ', text)
    text = re.sub('\\s+', ' ', text)
    return text.strip()

def canonical_specialist_role(role: str) -> Optional[str]:
    r = normalize_specialist_role_text(role)
    if not r or r in {'chair', 'mdt chair', 'moderator', 'coordinator', 'case presenter'}:
        return None
    replacements = {'paediatric': 'pediatric', 'paediatrics': 'pediatrics', 'gynaecology': 'gynecology', 'gynaecologic': 'gynecologic', 'haematology': 'hematology', 'anaesthesiology': 'anesthesiology', 'anaesthetics': 'anesthesiology', 'orthopaedic': 'orthopedic', 'otorhinolaryngology': 'otolaryngology'}
    for old, new in replacements.items():
        r = re.sub(f'\\b{old}\\b', new, r)
    if re.search('\\b(ent|otolaryngology|head and neck)\\b', r):
        return 'Otolaryngology / ENT'
    if 'obstetrics' in r and 'gynecology' in r:
        return 'Obstetrics and Gynecology'
    if 'maternal fetal' in r:
        return 'Maternal-Fetal Medicine'
    if 'gynecologic oncology' in r:
        return 'Gynecologic Oncology'
    if 'gynecologic surgery' in r:
        return 'Gynecologic Surgery'
    if r == 'gynecology':
        return 'Gynecology'
    if 'hematology oncology' in r or ('hematology' in r and 'oncology' in r):
        return 'Hematology / Oncology'
    if r in {'oncology', 'medical oncology'} or 'medical oncology' in r:
        return 'Medical Oncology'
    if 'radiation oncology' in r or 'radiotherapy' in r:
        return 'Radiation Oncology'
    if 'interventional neuroradiology' in r:
        return 'Interventional Neuroradiology'
    if 'neuroradiology' in r:
        return 'Neuroradiology'
    if 'interventional radiology' in r:
        return 'Interventional Radiology'
    if 'nuclear medicine' in r:
        return 'Nuclear Medicine'
    if 'radiology' in r:
        return 'Radiology'
    if 'pathology' in r or 'pathologist' in r or 'histopath' in r or ('cytopath' in r):
        return 'Pathology'
    if 'pharmac' in r:
        return 'Pharmacy'
    if 'microbiology' in r:
        return 'Microbiology'
    if 'infectious' in r:
        return 'Infectious Diseases'
    if 'pulmonology' in r or 'respiratory' in r:
        return 'Pulmonology'
    if 'internal medicine' in r or r == 'general medicine':
        return 'Internal Medicine'
    if 'neurology' in r and 'pediatric' in r:
        return 'Pediatric Neurology'
    if r == 'neurology' or 'neurologist' in r:
        return 'Neurology'
    if 'neurosurg' in r:
        return 'Neurosurgery'
    if 'cardiothoracic surgery' in r or 'cardiac surgery' in r:
        return 'Cardiothoracic Surgery'
    if 'thoracic surgery' in r:
        return 'Thoracic Surgery'
    if 'vascular surgery' in r:
        return 'Vascular Surgery'
    if 'pediatric surgery' in r:
        return 'Pediatric Surgery'
    if 'general surgery' in r:
        return 'General Surgery'
    if 'orthopedic' in r:
        return 'Orthopedic Surgery'
    if 'plastic' in r and 'surgery' in r:
        return 'Plastic Surgery'
    if 'colorectal surgery' in r:
        return 'Colorectal Surgery'
    if 'breast surgery' in r:
        return 'Breast Surgery'
    if 'surgical oncology' in r:
        return 'Surgical Oncology'
    if 'surgery' in r or 'surgeon' in r:
        return 'Surgery'
    if 'critical care' in r or 'intensive care' in r or r == 'icu':
        return 'Critical Care'
    if 'anesthesiology' in r or 'anaesthesia' in r:
        return 'Anesthesiology'
    if 'pediatric' in r and 'cardiology' in r:
        return 'Pediatric Cardiology'
    if r == 'cardiology' or 'cardiologist' in r:
        return 'Cardiology'
    if 'gastroenterology' in r and 'hepatology' in r:
        return 'Gastroenterology / Hepatology'
    if 'hepatology' in r:
        return 'Hepatology'
    if 'gastroenterology' in r:
        return 'Gastroenterology'
    if 'pediatric' in r and 'endocrinology' in r:
        return 'Pediatric Endocrinology'
    if 'endocrinology' in r:
        return 'Endocrinology'
    if 'pediatric' in r and 'nephrology' in r:
        return 'Pediatric Nephrology'
    if 'nephrology' in r:
        return 'Nephrology'
    if 'pediatric' in r and 'oncology' in r:
        return 'Pediatric Oncology'
    if 'neonatology' in r:
        return 'Neonatology'
    if r == 'pediatrics' or 'pediatrics neonatology' in r:
        return 'Pediatrics'
    if 'genetic' in r:
        return 'Genetics'
    if 'ophthalmology' in r:
        return 'Ophthalmology'
    if 'rheumatology' in r:
        return 'Rheumatology'
    if 'dermatology' in r:
        return 'Dermatology'
    if 'urology' in r:
        return 'Urology'
    if 'geriatrics' in r or 'geriatric' in r:
        return 'Geriatrics'
    if 'nutrition' in r or 'dietetic' in r or 'dietitian' in r:
        return 'Nutrition / Dietetics'
    if 'physiotherapy' in r or 'physical therapy' in r:
        return 'Physiotherapy'
    if 'occupational therapy' in r:
        return 'Occupational Therapy'
    if 'speech' in r:
        return 'Speech and Language Therapy'
    if 'rehabilitation' in r or 'physical medicine' in r:
        return 'Rehabilitation Medicine'
    if 'psychiatry' in r:
        return 'Psychiatry'
    if 'psychology' in r or 'neuropsychology' in r:
        return 'Psychology'
    return ' '.join((word.capitalize() for word in r.split()))
