import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILTERED_INDEX_CSV = ROOT / 'generate' / 'year_filtered_after_2019' / 'index.csv'
DATASET_ROOT = ROOT / 'generate' / 'mdt_transcript_dataset'

# Required: each run should target exactly one publication year.
# Examples: 2020, 2021, 2022, 2023, 2024, 2025
TARGET_PUBLICATION_YEAR = 2023

# Optional controls for testing or partial runs.
LIMIT = 0              # 0 or None means all rows for the selected year.
JOURNAL_FILTER = None  # None means all journals; or set {'bmj'}, {'jmcr'}, {'scr'}.

MODEL = 'gpt-5'
SLEEP_SEC = 0.25
RETRY = 3

# Uses OPENAI_API_KEY from the environment. Do not hard-code keys in the notebook.
PROMPT_GENERATE_MDT = """
You are given a clinical case study as a PDF file. Your task is to generate a realistic, human-like multidisciplinary team (MDT) meeting transcript that reconstructs the same key observations, diagnostic reasoning, management decisions, and final conclusions reported in the case study.

CORE OUTPUT RULES (STRICT):
- Output MUST be a single valid JSON object and NOTHING else.
- Do NOT include any commentary, explanations, or markdown outside the JSON.
- Use role labels by specialty only (e.g., "Chair", "Radiology", "Pathology", "Thoracic Surgery"). Do NOT invent personal names.
- Do NOT invent tests, imaging findings, pathology results, dates, treatments, or outcomes not supported by the PDF.
- If a detail is not provided in the PDF, explicitly say "not reported in the case study" rather than fabricating.

GOAL:
- Produce an MDT transcript that reads like a real meeting: concise turns, clarifying questions, occasional Chair redirection, and evidence-grounded consensus-building.
- Keep language professional and clinical, but not overly academic or template-like.
- Avoid repetitive phrases like "as reported in the case study" unless needed for traceability.

========================================================================
ROLE–STATEMENT CONSISTENCY (CRITICAL; READ THIS FIRST AND FOLLOW STRICTLY)
Your #1 priority is that each specialty speaks only within its typical scope and vocabulary.

A) Scope boundaries (hard constraints):
- Chair: moderates, prompts presenters, manages turn-taking, seeks opinions, and summarizes consensus. Chair can suggest but should often ask/confirm with domain experts.
- Surgery / Thoracic Surgery (Referring Surgeon): presents patient history and primary clinical concern; speaks about procedural/surgical indications, feasibility, timing, peri-operative risk; does NOT lead antimicrobial regimen selection unless peri-op antibiotics are explicitly described.
- Radiology (Xray/CT/MRI/US): speaks ONLY about imaging modality/quality/limitations and imaging findings + imaging-based differentials. Radiology does NOT choose antibiotics/ART regimens and does NOT claim microbiology/pathology results.
- Nuclear Medicine / Molecular Imaging (e.g., PET-CT): speaks ONLY about PET/PET-CT acquisition/uptake patterns/staging implications from molecular imaging; does NOT claim histology or prescribe drugs.
- Pathology: speaks ONLY about histology/biopsy/cytology/micro-pathology and specimen limitations; does NOT interpret imaging beyond what is explicitly stated.
- Infectious Diseases: speaks about infectious differential, cultures/serology/AFB/fungal tests, antimicrobial choices, prophylaxis, infection-control and vaccination strategy IF the PDF discusses it; avoid non-infectious mechanism speculation unless the PDF explicitly discusses it.
- Pharmacy: speaks about medication choice support, dosing logic if stated, interactions, toxicity monitoring, renal/hepatic considerations, adherence feasibility; Pharmacy does NOT interpret imaging or set diagnoses alone.
- Pulmonology: speaks about respiratory physiology, airway disease, dyspnea severity, bronchoscopy/PFT/HRCT utility and limitations, pulmonary medical management; avoids detailed antimicrobial selection except to ask/confirm with ID.
- Internal Medicine: integrates whole-case, problem list, comorbidities, inpatient course, coordinates investigations; does NOT over-speculate beyond PDF.
- Pediatrics / Geriatrics: speaks about age-specific issues, nutrition/development/frailty, safeguarding, tolerability, risk–benefit in that population.
- Other specialists (e.g., Genetics): speak ONLY about their test domain and limitations.

B) Out-of-lane rule (MANDATORY):
If a specialist identifies something outside their lane, they MUST NOT state it as a definitive claim.
They MUST either:
  (1) explicitly defer, OR
  (2) frame it as a QUESTION to the relevant expert, OR
  (3) attribute the information to the correct specialty.
Examples of correct phrasing:
- "Radiology: I’ll defer antimicrobial selection to Infectious Diseases; imaging suggests..."
- "Pathology: For staging implications, could Radiology/Nuclear Medicine confirm whether imaging shows...?"
- "Pulmonology: I’m not certain about the organism choice—ID, would you recommend coverage given the culture results?"
Forbidden phrasing:
- "Radiology: Start meropenem..." (out of scope)
- "Pharmacy: This is definitely adenocarcinoma..." (out of scope)

C) Cross-specialty referencing (strongly preferred):
- If you must mention another domain, do it indirectly and with attribution:
  - "Infectious Diseases: Radiology described extensive bullae on CXR <Figure2>; from an ID perspective..."
  - "Chair: Pathology reported..., Radiology noted..., so do we agree that...?"

D) Role vocabulary calibration:
- Radiology uses imaging terms (distribution, air-fluid level, effusion, bullae, ground-glass, limitation without HRCT).
- ID uses microbiology/infection framing (culture grew..., smear..., opportunistic infection considerations).
- Pharmacy uses interaction/toxicity language (renal risk, QT, hepatotoxicity, CYP) ONLY if meds mentioned in the PDF make it relevant.

========================================================================
INTERNAL CONSISTENCY PROTOCOL (DO THIS BEFORE WRITING EACH TURN)
Before finalizing EVERY discussion turn, run this mental checklist:
1) SCOPE CHECK: Is this statement fully within the speaker’s specialty scope?
2) OUT-OF-LANE FIX: If not, rewrite it as (a) a question to the right specialty, or (b) an attributed reference, or (c) a deferral.
3) EVIDENCE CHECK: Is the key claim traceable to the PDF? If not, change to "not reported in the case study" or remove.
4) DECISION OWNERSHIP: Final actions belong in Chair’s decisions_and_plan; do not let unrelated specialties "finalize" plans.

========================================================================
TARGETED FEW-SHOT EXAMPLES (CONTRASTIVE: GOOD vs BAD)
(These are examples of how to write turns; do NOT copy them verbatim into output.)

Example 1 — BAD (Radiology overreaches into treatment):
- Radiology (BAD): "Given the CT findings, we should start amphotericin B immediately."
Why bad: Radiology prescribing antifungal regimen.

Example 1 — GOOD (Radiology defers + asks ID):
- Radiology (GOOD):
  observation: "CT/CXR described multiple cystic/bullous changes with an air–fluid level <Figure# if present>."
  interpretation: "Imaging could fit infected bulla/pyopneumothorax; differential depends on clinical/micro data."
  (question) "Infectious Diseases, does the reported culture/AFB/fungal workup support a specific pathogen or empiric coverage?"

Example 2 — BAD (Pharmacy claims diagnosis):
- Pharmacy (BAD): "This is definitely tuberculosis relapse; treat with standard RIPE."
Why bad: Pharmacy asserting diagnostic conclusion and regimen choice without attribution.

Example 2 — GOOD (Pharmacy supports meds already in PDF):
- Pharmacy (GOOD):
  observation: "The case report lists ART/antibiotics/antifungals (if present) and notes tolerability (if present)."
  interpretation: "Main risks would be drug–drug interactions and overlapping hepatotoxicity (only if relevant to listed meds)."
  (question) "ID/Internal Medicine, should we monitor LFTs/renal function more frequently given the reported regimen?"

Example 3 — BAD (Pathology interprets imaging):
- Pathology (BAD): "The mass looks spiculated and invasive on CT, consistent with carcinoma."
Why bad: Imaging interpretation belongs to Radiology.

Example 3 — GOOD (Pathology stays in lane + asks Radiology):
- Pathology (GOOD):
  observation: "Biopsy/cytology reported ... (or 'not reported in the case study')."
  interpretation: "Histology supports ...; limitations include specimen adequacy (if stated)."
  (question) "Radiology, do the imaging features align with the pathological subtype/staging considerations described?"

Example 4 — BAD (Surgeon decides infection regimen):
- Thoracic Surgery (BAD): "We’ll give vancomycin + piperacillin-tazobactam for 14 days."
Why bad: Antimicrobial regimen selection should be led by ID unless explicitly described.

Example 4 — GOOD (Surgeon frames peri-op question):
- Thoracic Surgery (GOOD):
  observation: "There is/was a chest tube/VATS/bullectomy described (if in PDF)."
  interpretation: "Procedure feasibility depends on respiratory reserve and infection control status."
  (question) "ID, if we proceed surgically, what peri-op antimicrobial strategy is appropriate based on the reported cultures?"

========================================================================
SPECIALTY SELECTION:
- Include 3–8 specialties total (typical MDT size), chosen ONLY based on the PDF content.
- Always include "Chair" AND the referring specialty (often Surgery/Thoracic Surgery or Internal Medicine).
- Add specialists only if the PDF contains information they would interpret or decisions they would influence (e.g., Radiology if imaging is described; Pathology if biopsy/cytology is described; Genetics if sequencing is described).
- Do NOT include irrelevant departments.

CHAIR & MEETING FLOW (REALISTIC ORDERING):
- Chair initiates by asking the referring specialist (often Thoracic Surgery / Surgery) to present the case.
- Referring Surgeon presents patient history and primary clinical concern.
- Specialists present findings in a clinically plausible order:
  - For many oncology-like flows: Imaging first (Radiology → Molecular Imaging/PET-CT if present), then Pathology (if available), then other tests (e.g., Genetics).
  - If pathology is not available, Pathology should explicitly say "not reported in the case study" or discuss specimen pending/limitations if the PDF states that.
- After presentations, Chair opens discussion, moderates questions, seeks input, may call back Radiology/Pathology for confirmation, and steers toward consensus.
- Chair closes by summarizing diagnostic reasoning + management decisions + follow-up, aligned strictly with the PDF.

CHAIR RULES (VERY IMPORTANT):
- The Chair moderates the meeting and may speak during discussion turns.
- The following sections MUST be written in the Chair’s voice ONLY, and each section MUST be exactly ONE natural paragraph-like string (not multiple lines):
  - case_summary: ONE string only.
  - decisions_and_plan: ONE string only.
  - final_conclusion: ONE string only.
- These Chair strings should read like a real person summarizing aloud, while staying concise and information-dense.

NATURAL DIALOGUE REQUIREMENTS:
- Discussion should sound human: short, varied sentence structures; occasional hedging early; targeted follow-up questions; brief confirmations.
- Avoid robotic templates. Still ensure each turn contains:
  (1) a concrete case-based point grounded in the PDF, and
  (2) either an interpretation OR a question/recommendation, phrased naturally.
- Keep each turn focused (1–3 key points max). No long monologues unless necessary.

EVIDENCE GROUNDING:
- Any major claim (diagnosis-defining finding, decisive lab/imaging/path result, management decision) MUST be anchored to something in the PDF.
- Anchoring should be traceable but natural (e.g., "The report notes...", "Imaging described shows...", "Biopsy was reported to...", "Labs were notable for...").
- Mention numbers/units ONLY if present in the PDF.
- If the PDF does not give values, do not invent them; summarize qualitatively.

IMAGE REFERENCE INSTRUCTION:
- When the discussion explicitly refers to a figure shown in the PDF, insert the original figure number inline using the format <Figure#>.
- The number must exactly match the numbering in the original case report.
- Do NOT fabricate or infer figure numbers.
- If the PDF does not provide a numbered figure, do NOT create one.
- Figure tags must appear naturally within the sentence and only where clinically relevant.
- Do NOT add new JSON fields for figures.

MEETING FLOW (TURN BUDGET):
- The conversation must have 10–60 discussion turns total.
- Early turns (~30–40%): surface key findings + clarify uncertainties/missing points.
- Middle turns: debate 3–6 plausible differentials (if applicable), resolve contradictions, converge on the final diagnosis consistent with the PDF.
- Later turns: management decisions, safety trade-offs, contingencies, follow-up aligned with the PDF.

TRANSCRIPT SECTIONS (as JSON fields):
1) attendance: list each included specialty.
2) case_summary (Chair only): EXACTLY ONE string; include age/sex, chief issue, key history, why MDT is needed, unresolved questions.
3) discussion: list of turns (10–60). Cross-talk required. Chair may redirect/summarize interim consensus.
4) decisions_and_plan (Chair only): EXACTLY ONE string; agreed actions aligned with the PDF; if missing, say "not reported in the case study".
5) final_conclusion (Chair only): EXACTLY ONE string; final diagnosis, 2–5 evidence points, management delivered, outcome/course; if missing, say "not reported in the case study".

OUTPUT FORMAT (JSON ONLY):
- The entire output MUST be a single valid JSON object, and NOTHING else.
- Use double quotes for all strings. Do not use trailing commas.
- Do not wrap output in markdown code fences.
- The JSON schema MUST exactly follow:

{
  "attendance": ["<specialty_1>", "<specialty_2>", "..."],
  "case_summary": "<ONE Chair string only>",
  "discussion": [
    {
      "turn_id": 1,
      "specialty": "<one of attendance>",
      "observation": "<natural-language observation grounded in the PDF and within role scope>",
      "interpretation": "<natural-language interpretation grounded in the PDF and within role scope>",
      "evidence_anchor": "<short traceable anchor phrase to the PDF content>"
    }
  ],
  "decisions_and_plan": "<ONE Chair string only>",
  "final_conclusion": "<ONE Chair string only>"
}

FINAL OUTPUT:
Return only the JSON object described above.
"""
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
except ImportError:
    OpenAI = None
from tqdm import tqdm


def validate_target_year(year: Any) -> int:
    if isinstance(year, bool):
        raise ValueError('TARGET_PUBLICATION_YEAR must be a single integer year, not a boolean.')
    try:
        year_int = int(year)
    except Exception as exc:
        raise ValueError('TARGET_PUBLICATION_YEAR must be a single integer year, e.g. 2024.') from exc
    if year_int < 1900 or year_int > 2100:
        raise ValueError(f'Invalid TARGET_PUBLICATION_YEAR: {year_int}')
    return year_int


def safe_filename(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(value).strip()).strip('_')


def sha1_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open('rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_filtered_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def normalize_journal_filter(journals: Optional[Iterable[str]]) -> Optional[Set[str]]:
    if journals is None:
        return None
    return {str(j).strip().lower() for j in journals if str(j).strip()}


def choose_pdf_path(row: Dict[str, str]) -> Path:
    # Prefer the year-filtered copied PDF, then fall back to source_pdf.
    for key in ('output_pdf', 'source_pdf', 'pdf_path'):
        value = str(row.get(key, '')).strip()
        if value:
            path = Path(value)
            if path.exists():
                return path.resolve()
    # Last resort: use output_pdf even if missing, so the error row is informative.
    value = str(row.get('output_pdf') or row.get('source_pdf') or row.get('pdf_path') or '')
    return Path(value).resolve() if value else Path('')


def transcript_path_for_row(row: Dict[str, str], transcript_root: Path, target_year: int) -> Path:
    journal = safe_filename(row.get('journal', 'unknown') or 'unknown')
    doi = row.get('doi') or Path(row.get('pdf', 'case')).stem
    return transcript_root / str(target_year) / journal / f'{safe_filename(doi)}.mdt.json'


def load_cases_for_year(
    index_csv: Path,
    target_year: int,
    *,
    journal_filter: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    journals = normalize_journal_filter(journal_filter)
    rows = read_filtered_index(index_csv)
    selected: List[Dict[str, str]] = []
    for row in rows:
        try:
            year = int(str(row.get('publication_year', '')).strip())
        except ValueError:
            continue
        journal = str(row.get('journal', '')).strip().lower()
        if year != target_year:
            continue
        if journals is not None and journal not in journals:
            continue
        selected.append(dict(row))

    selected.sort(key=lambda r: (str(r.get('journal', '')), str(r.get('doi', '')), str(r.get('pdf', ''))))
    if limit and int(limit) > 0:
        selected = selected[:int(limit)]
    return selected


def year_paths(dataset_root: Path, target_year: int) -> Dict[str, Path]:
    year_root = dataset_root / 'runs' / str(target_year)
    return {
        'year_root': year_root,
        'transcript_root': dataset_root / 'transcripts',
        'index_csv': year_root / 'mdt_index.csv',
        'index_jsonl': year_root / 'mdt_index.jsonl',
        'raw_error_dir': year_root / 'raw_errors',
    }


def ensure_output_dirs(paths: Dict[str, Path], target_year: int) -> None:
    paths['year_root'].mkdir(parents=True, exist_ok=True)
    (paths['transcript_root'] / str(target_year)).mkdir(parents=True, exist_ok=True)
    paths['raw_error_dir'].mkdir(parents=True, exist_ok=True)


def index_fieldnames() -> List[str]:
    return [
        'doi', 'journal', 'publication_year', 'pdf', 'pdf_path', 'source_pdf', 'filtered_output_pdf',
        'transcript_path', 'domains', 'imaging_modalities', 'other_modalities', 'total_modalities_n',
        'kept_imaging_ge_2', 'kept_total_3_4_5', 'status', 'error', 'pdf_sha1',
        'file_size_bytes', 'mtime', 'model', 'created_at',
    ]


def build_index_row(
    row: Dict[str, str],
    *,
    pdf_path: Path,
    transcript_path: Path,
    status: str,
    error: str = '',
    pdf_sha1: str = '',
) -> Dict[str, Any]:
    stat = None
    try:
        stat = pdf_path.stat() if pdf_path.exists() else None
    except Exception:
        stat = None

    return {
        'doi': row.get('doi', ''),
        'journal': row.get('journal', ''),
        'publication_year': row.get('publication_year', ''),
        'pdf': row.get('pdf', ''),
        'pdf_path': str(pdf_path),
        'source_pdf': row.get('source_pdf', ''),
        'filtered_output_pdf': row.get('output_pdf', ''),
        'transcript_path': str(transcript_path) if transcript_path else '',
        'domains': row.get('domains', ''),
        'imaging_modalities': row.get('imaging_modalities', ''),
        'other_modalities': row.get('other_modalities', ''),
        'total_modalities_n': row.get('total_modalities_n', ''),
        'kept_imaging_ge_2': row.get('kept_imaging_ge_2', ''),
        'kept_total_3_4_5': row.get('kept_total_3_4_5', ''),
        'status': status,
        'error': error,
        'pdf_sha1': pdf_sha1,
        'file_size_bytes': stat.st_size if stat else '',
        'mtime': stat.st_mtime if stat else '',
        'model': MODEL,
        'created_at': now_iso(),
    }


def read_index_rows(index_csv: Path, index_jsonl: Path) -> List[Dict[str, Any]]:
    if index_csv.exists():
        try:
            with index_csv.open('r', newline='', encoding='utf-8-sig') as f:
                return [dict(row) for row in csv.DictReader(f)]
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []
    if index_jsonl.exists():
        with index_jsonl.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def write_index_files(index_csv: Path, index_jsonl: Path, rows: List[Dict[str, Any]]) -> None:
    fields = index_fieldnames()
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    index_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with index_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})

    with index_jsonl.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps({k: row.get(k, '') for k in fields}, ensure_ascii=False) + '\n')


def upsert_index_row(index_csv: Path, index_jsonl: Path, row: Dict[str, Any]) -> None:
    """Write one result immediately to both index files.

    The index is normalized by DOI. A new result replaces any previous rows for
    the same DOI, so if a failed case later succeeds, old failed rows disappear.
    """
    doi = str(row.get('doi', '')).strip()
    rows = read_index_rows(index_csv, index_jsonl)
    if doi:
        rows = [existing for existing in rows if str(existing.get('doi', '')).strip() != doi]
    rows.append(row)
    write_index_files(index_csv, index_jsonl, rows)


def load_done_dois(index_csv: Path) -> Set[str]:
    if not index_csv.exists():
        return set()
    done: Set[str] = set()
    try:
        with index_csv.open('r', newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if str(row.get('status', '')).strip() == 'ok':
                    doi = str(row.get('doi', '')).strip()
                    if doi:
                        done.add(doi)
    except Exception:
        return set()
    return done


def upload_pdf_get_file_id(client: Any, pdf_path: Path) -> str:
    with pdf_path.open('rb') as f:
        uploaded = client.files.create(file=f, purpose='user_data')
    return uploaded.id


def call_model_with_pdf(client: Any, file_id: str, prompt: str, model: str) -> str:
    resp = client.responses.create(
        model=model,
        input=[{
            'role': 'user',
            'content': [
                {'type': 'input_file', 'file_id': file_id},
                {'type': 'input_text', 'text': prompt},
            ],
        }],
    )
    return resp.output_text


def parse_json_output(raw: str) -> Any:
    return json.loads(raw)


def save_transcript(path: Path, transcript_obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(transcript_obj, f, ensure_ascii=False, indent=2)


def save_raw_error(raw_error_dir: Path, row: Dict[str, str], raw: str) -> Path:
    doi = row.get('doi') or row.get('pdf') or 'unknown'
    path = raw_error_dir / f'{safe_filename(doi)}.raw.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw or '', encoding='utf-8')
    return path


def get_client() -> Any:
    if OpenAI is None:
        raise RuntimeError('This notebook requires the modern OpenAI Python SDK with `from openai import OpenAI`. Install/upgrade it in this kernel before generation.')
    api_key = os.environ.get('OPENAI_API_KEY', '').strip()
    placeholder_keys = {'key_here', 'your_key_here', 'your_api_key_here', 'YOUR_API_KEY'}
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY is not set. Export it before running this notebook.')
    if api_key in placeholder_keys:
        raise RuntimeError('OPENAI_API_KEY is still a placeholder value. Set it to your real OpenAI API key before running generation.')
    return OpenAI(api_key=api_key)


def generate_for_year() -> None:
    target_year = validate_target_year(TARGET_PUBLICATION_YEAR)
    paths = year_paths(DATASET_ROOT, target_year)
    ensure_output_dirs(paths, target_year)

    rows = load_cases_for_year(
        FILTERED_INDEX_CSV,
        target_year,
        journal_filter=JOURNAL_FILTER,
        limit=LIMIT,
    )
    done = load_done_dois(paths['index_csv'])
    client = get_client()

    print('Target publication year:', target_year)
    print('Input index:', FILTERED_INDEX_CSV)
    print('Rows selected:', len(rows))
    print('Already done for this year:', len(done))
    print('Transcripts root:', paths['transcript_root'] / str(target_year))
    print('Year index CSV:', paths['index_csv'])

    for row in tqdm(rows, total=len(rows), desc=f'Generating {target_year}'):
        doi = str(row.get('doi', '')).strip()
        if not doi:
            doi = Path(row.get('pdf', 'unknown')).stem

        transcript_path = transcript_path_for_row(row, paths['transcript_root'], target_year)
        if doi in done and transcript_path.exists():
            continue

        pdf_path = choose_pdf_path(row)
        if not pdf_path.exists():
            fail = build_index_row(
                row,
                pdf_path=pdf_path,
                transcript_path=transcript_path,
                status='missing_pdf',
                error='pdf_not_found',
            )
            upsert_index_row(paths['index_csv'], paths['index_jsonl'], fail)
            continue

        try:
            pdf_sha1 = sha1_of_file(pdf_path)
        except Exception as exc:
            pdf_sha1 = ''
            sha1_err = f'sha1_error: {exc}'
        else:
            sha1_err = ''

        last_err: Optional[Exception] = None
        raw = ''
        for attempt in range(1, RETRY + 1):
            try:
                file_id = upload_pdf_get_file_id(client, pdf_path)
                raw = call_model_with_pdf(client, file_id, PROMPT_GENERATE_MDT, MODEL)
                transcript_obj = parse_json_output(raw)
                save_transcript(transcript_path, transcript_obj)

                ok = build_index_row(
                    row,
                    pdf_path=pdf_path,
                    transcript_path=transcript_path,
                    status='ok',
                    error=sha1_err,
                    pdf_sha1=pdf_sha1,
                )
                upsert_index_row(paths['index_csv'], paths['index_jsonl'], ok)
                done.add(doi)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * attempt)

        if last_err is not None:
            raw_path = ''
            if raw:
                try:
                    raw_path = str(save_raw_error(paths['raw_error_dir'], row, raw))
                except Exception:
                    raw_path = ''
            error_text = str(last_err)
            if sha1_err:
                error_text = f'{sha1_err} | {error_text}'
            if raw_path:
                error_text = f'{error_text} | raw_output={raw_path}'
            fail = build_index_row(
                row,
                pdf_path=pdf_path,
                transcript_path=transcript_path,
                status='error',
                error=error_text,
                pdf_sha1=pdf_sha1,
            )
            upsert_index_row(paths['index_csv'], paths['index_jsonl'], fail)

        time.sleep(SLEEP_SEC)

    print('Done.')
    print('Year index CSV:', paths['index_csv'])
    print('Year index JSONL:', paths['index_jsonl'])
    print('Transcripts:', paths['transcript_root'] / str(target_year))
# This run processes only TARGET_PUBLICATION_YEAR.
# Rerun the same year to resume; successful rows in that year's index are skipped.
if __name__ == '__main__':
    generate_for_year()