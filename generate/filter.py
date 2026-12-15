from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / 'generate' / 'year_filtered_after_2019'
MIN_PUBLICATION_YEAR_EXCLUSIVE = 2019
KEEP_UNKNOWN_YEAR = False

# Optional: set an email to make Crossref requests more polite/traceable.
CROSSREF_MAILTO = ''
CROSSREF_TIMEOUT_SECONDS = 20
CROSSREF_SLEEP_SECONDS = 0.05
RETRY_FAILED_DOI_LOOKUPS = True

# If a DOI fails online lookup, put a manual correction here:
# YEAR_OVERRIDES = {'10.1186/1752-1947-1-101': 2007}
YEAR_OVERRIDES = {}

JOURNALS = {
    'bmj': ROOT / 'test' / 'bmj_filtered_realimg_domains_2img_plus_345total',
    'jmcr': ROOT / 'test' / 'jmcr_filtered_realimg_domains_2img_plus_345total',
    'scr': ROOT / 'test' / 'scr_filtered_realimg_domains_2img_plus_345total',
}

import csv
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def normalize_doi(doi: str) -> str:
    doi = (doi or '').strip()
    doi = doi.replace('https://doi.org/', '').replace('http://dx.doi.org/', '')
    return doi.strip().lower()


def doi_from_pdf_name(pdf_name: str) -> str:
    stem = Path(pdf_name).stem
    if stem.startswith('10.') and '_' in stem:
        prefix, suffix = stem.split('_', 1)
        return f'{prefix}/{suffix}'
    return stem.replace('_', '/')


def bmj_year_from_doi(doi: str) -> Optional[int]:
    """Parse BMJ Case Reports year from DOI forms such as:
    - 10.1136/bcr-2024-263971
    - 10.1136/bcr-01-2012-5475
    - 10.1136/bcr.05.2011.4278
    """
    doi = normalize_doi(doi)
    patterns = [
        r'\bbcr[-_.](20\d{2})[-_.]',          # bcr-2024-263971
        r'\bbcr[-_.]\d{1,2}[-_.](20\d{2})[-_.]',  # bcr-01-2012-5475 / bcr.05.2011.4278
        r'\b(20\d{2})\b',                    # last-resort BMJ DOI year token
    ]
    for pattern in patterns:
        match = re.search(pattern, doi)
        if match:
            return int(match.group(1))
    return None




def load_year_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding='utf-8'))
    except Exception:
        return {}


def save_year_cache(cache_path: Path, cache: Dict[str, Dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def year_from_date_parts(value: Any) -> Optional[int]:
    if not isinstance(value, dict):
        return None
    parts = value.get('date-parts')
    if not parts or not isinstance(parts, list) or not parts[0]:
        return None
    try:
        year = int(parts[0][0])
    except Exception:
        return None
    if 1900 <= year <= 2100:
        return year
    return None


def year_from_crossref_message(message: Dict[str, Any]) -> Tuple[Optional[int], str]:
    # Prefer real publication fields. `created` is only a registration-date fallback.
    for key in ('published-print', 'published-online', 'published', 'issued'):
        year = year_from_date_parts(message.get(key))
        if year is not None:
            return year, f'crossref:{key}'
    year = year_from_date_parts(message.get('created'))
    if year is not None:
        return year, 'crossref:created_fallback'
    return None, 'crossref:no_date'


def query_publication_year_by_doi(
    doi: str,
    cache: Dict[str, Dict[str, Any]],
    *,
    timeout_seconds: int = 20,
    sleep_seconds: float = 0.05,
    mailto: str = '',
) -> Tuple[Optional[int], str]:
    """Query Crossref for publication year by DOI, with local cache.

    Returns `(year, source)`. Failed lookups are cached too, so reruns are stable and faster.
    """
    doi_norm = normalize_doi(doi)
    overrides = {normalize_doi(k): v for k, v in YEAR_OVERRIDES.items()}
    if doi_norm in overrides:
        return int(overrides[doi_norm]), 'manual_override'

    cached = cache.get(doi_norm)
    if cached is not None and (cached.get('year') is not None or not RETRY_FAILED_DOI_LOOKUPS):
        return cached.get('year'), cached.get('source', 'cache')

    url = f'https://api.crossref.org/works/{quote(doi_norm, safe="")}'
    user_agent = 'mdt-genai-year-filter/1.0'
    if mailto:
        user_agent += f' (mailto:{mailto})'
    req = Request(url, headers={'User-Agent': user_agent, 'Accept': 'application/json'})

    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
        message = payload.get('message', {})
        year, source = year_from_crossref_message(message)
        title = message.get('title') or []
        cache[doi_norm] = {
            'year': year,
            'source': source,
            'title': title[0] if isinstance(title, list) and title else '',
        }
        save_year_cache(OUTPUT_ROOT / 'doi_year_cache.json', cache)
        time.sleep(sleep_seconds)
        return year, source
    except Exception as exc:
        cache[doi_norm] = {'year': None, 'source': f'crossref_error:{type(exc).__name__}'}
        save_year_cache(OUTPUT_ROOT / 'doi_year_cache.json', cache)
        return None, cache[doi_norm]['source']


def publication_year_for_row(journal: str, doi: str, cache: Dict[str, Dict[str, Any]]) -> Tuple[Optional[int], str]:
    if journal == 'bmj':
        year = bmj_year_from_doi(doi)
        return year, 'bmj_doi_parse' if year is not None else 'bmj_doi_parse_failed'

    return query_publication_year_by_doi(
        doi,
        cache,
        timeout_seconds=CROSSREF_TIMEOUT_SECONDS,
        sleep_seconds=CROSSREF_SLEEP_SECONDS,
        mailto=CROSSREF_MAILTO,
    )


def read_summary(summary_path: Path) -> List[Dict[str, str]]:
    with summary_path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def find_source_pdf(base_dir: Path, pdf_name: str) -> Optional[Path]:
    preferred = base_dir / 'imaging_ge_2' / pdf_name
    if preferred.exists():
        return preferred
    matches = sorted(base_dir.rglob(pdf_name))
    return matches[0] if matches else None


def copy_pdf(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def should_keep_year(year: Optional[int]) -> bool:
    if year is None:
        return KEEP_UNKNOWN_YEAR
    return year > MIN_PUBLICATION_YEAR_EXCLUSIVE


def csv_flag_is_one(value: Any) -> bool:
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def filter_one_journal(journal: str, base_dir: Path, output_root: Path, cache: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    summary_path = base_dir / 'summary.csv'
    if not summary_path.exists():
        raise FileNotFoundError(f'Missing summary.csv: {summary_path}')

    output_journal_dir = output_root / journal
    output_journal_dir.mkdir(parents=True, exist_ok=True)
    rows = read_summary(summary_path)
    print(f'{journal}: start {len(rows)} rows from {summary_path}', flush=True)
    kept_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        if idx == 1 or idx % 100 == 0:
            print(f'{journal}: processing {idx}/{len(rows)}', flush=True)

        pdf_name = row.get('pdf', '').strip()
        if not pdf_name:
            continue

        doi = doi_from_pdf_name(pdf_name)
        year, year_source = publication_year_for_row(journal, doi, cache)
        src_pdf = find_source_pdf(base_dir, pdf_name)

        enriched = {
            'journal': journal,
            'doi': doi,
            'publication_year': year if year is not None else '',
            'year_source': year_source,
            'pdf': pdf_name,
            'source_pdf': str(src_pdf) if src_pdf else '',
            **row,
        }

        if not csv_flag_is_one(row.get('kept_imaging_ge_2', '')):
            enriched['skip_reason'] = 'kept_imaging_ge_2_not_1'
            skipped_rows.append(enriched)
            continue

        if src_pdf is None:
            enriched['skip_reason'] = 'missing_pdf'
            skipped_rows.append(enriched)
            continue

        if not should_keep_year(year):
            enriched['skip_reason'] = 'year_not_after_threshold_or_unknown'
            skipped_rows.append(enriched)
            continue

        out_pdf = output_journal_dir / 'imaging_ge_2' / pdf_name
        copy_pdf(src_pdf, out_pdf)
        enriched['output_pdf'] = str(out_pdf)

        selected_total_pdf = ''
        if csv_flag_is_one(row.get('kept_total_3_4_5', '')):
            total_n = str(row.get('total_modalities_n', '')).strip() or 'unknown'
            selected_dst = output_journal_dir / 'total_modalities_3_4_5' / f'{total_n}_modalities' / pdf_name
            copy_pdf(src_pdf, selected_dst)
            selected_total_pdf = str(selected_dst)
        enriched['selected_total_pdf'] = selected_total_pdf
        kept_rows.append(enriched)

    journal_index_path = output_journal_dir / 'summary_year_filtered.csv'
    if kept_rows:
        write_csv(journal_index_path, kept_rows)
    skipped_path = output_journal_dir / 'skipped_year_filter.csv'
    if skipped_rows:
        write_csv(skipped_path, skipped_rows)

    print(f'{journal}: kept {len(kept_rows)}/{len(rows)} -> {output_journal_dir}')
    print(f'{journal}: skipped {len(skipped_rows)} -> {skipped_path}')
    return kept_rows, skipped_rows


def collect_fieldnames(rows: Iterable[Dict[str, Any]]) -> List[str]:
    priority = [
        'journal', 'doi', 'publication_year', 'year_source', 'pdf',
        'source_pdf', 'output_pdf', 'selected_total_pdf',
        'domains', 'imaging_modalities', 'other_modalities', 'total_modalities_n',
        'kept_imaging_ge_2', 'kept_total_3_4_5', 'skip_reason',
    ]
    seen = set()
    fieldnames = []
    for key in priority:
        for row in rows:
            if key in row and key not in seen:
                fieldnames.append(key)
                seen.add(key)
                break
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    return fieldnames


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = collect_fieldnames(rows)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def run_year_filter() -> List[Dict[str, Any]]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = OUTPUT_ROOT / 'doi_year_cache.json'
    cache = load_year_cache(cache_path)

    all_kept: List[Dict[str, Any]] = []
    all_skipped: List[Dict[str, Any]] = []
    for journal, base_dir in JOURNALS.items():
        print(f'Starting {journal}: {base_dir}', flush=True)
        kept, skipped = filter_one_journal(journal, base_dir, OUTPUT_ROOT, cache)
        all_kept.extend(kept)
        all_skipped.extend(skipped)
        save_year_cache(cache_path, cache)

    write_csv(OUTPUT_ROOT / 'index.csv', all_kept)
    write_jsonl(OUTPUT_ROOT / 'index.jsonl', all_kept)
    if all_skipped:
        write_csv(OUTPUT_ROOT / 'skipped_year_filter.csv', all_skipped)
        write_jsonl(OUTPUT_ROOT / 'skipped_year_filter.jsonl', all_skipped)
    save_year_cache(cache_path, cache)

    print(f'Total kept: {len(all_kept)}')
    print(f'Unified index CSV: {OUTPUT_ROOT / "index.csv"}')
    print(f'Unified index JSONL: {OUTPUT_ROOT / "index.jsonl"}')
    print(f'DOI year cache: {cache_path}')
    return all_kept

# Run the year-only filtering stage.
# JMCR/SCR require network access to query Crossref unless their DOI years already exist in the cache.
if __name__ == '__main__':
    all_filtered_rows = run_year_filter()