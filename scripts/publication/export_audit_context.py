#!/usr/bin/env python3
"""Extract only rubric context and missing raw-text provenance needed by the release."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write(path, records):
    data = ''.join(json.dumps(r, ensure_ascii=True, separators=(',', ':')) + '\n' for r in records)
    path.write_text(data)


def main():
    r4 = ROOT / 'publication/data/r4'
    turns = pd.read_csv(r4 / 'turn_level_scores.csv', dtype={'target_turn_id': str})
    selected = set(zip(turns.case_id, turns.target_turn_id))
    original = pd.read_csv(ROOT / 'figure/R4/result/turn_level_scores.csv', usecols=['case_id', 'package_hash'])
    expected = original.groupby('case_id').package_hash.first().to_dict()
    packages, seen = [], set()
    source = ROOT / 'downstream/Role-specific/output/metrics/R4_Evaluator/raw/package_responses.jsonl'
    merged = {}
    for r in rows(source):
        if r['case_id'] in set(turns.case_id):
            parsed = r['parsed_response']
            package = merged.setdefault(r['case_id'], {**parsed, 'turn_addenda': []})
            package['turn_addenda'].extend(parsed['turn_addenda'])
    for case, parsed in sorted(merged.items()):
        parsed['turn_addenda'].sort(key=lambda a: int(a['target_turn_index']))
        digest = hashlib.sha256(json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if digest != expected[case]:
            raise ValueError(f'Package hash mismatch: {case}')
        addenda = []
        for a in parsed['turn_addenda']:
            key = (case, str(a['target_turn_id']))
            if key in selected:
                if key in seen:
                    raise ValueError('Duplicate addendum')
                seen.add(key)
                addenda.append(a)
        packages.append({'case_id': case, 'source_package_hash': digest,
                         'package_version': parsed['package_version'], 'turn_addenda': addenda})
    if seen != selected or len(packages) != 214:
        raise ValueError('Incomplete common-turn rubric context')
    write(r4 / 'case_rubrics.jsonl', packages)

    r3 = ROOT / 'publication/data/r3'
    def key(r):
        return r['case_id'], r.get('model', r.get('model_name')), r.get('section', r.get('field'))
    raw = {key(r) for r in rows(r3 / 'r3_raw_outputs.jsonl')}
    evaluated = {key(r) for r in rows(r3 / 'r3_evaluations.jsonl')}
    missing = evaluated - raw
    recovered = {}
    source = ROOT / 'downstream/summarization/output/metrics/results/R3_mdt_documentation_evaluator/tables/r3_evaluator_inputs.jsonl'
    for r in rows(source):
        for section in ('decisions_and_plan', 'final_conclusion'):
            k = (r['case_id'], r['model_name'], section)
            if k in missing:
                recovered[k] = {'case_id': k[0], 'model': k[1], 'section': section,
                                'candidate_text': r['candidate_' + section],
                                'provenance': 'saved evaluator input; original raw response unavailable in release sources'}
    if set(recovered) != missing:
        raise ValueError('Missing evaluated candidate texts')
    write(r3 / 'r3_evaluated_text_without_raw_response.jsonl', [recovered[k] for k in sorted(recovered)])
    print(f'R4: {len(packages)} packages, {len(seen)} selected turn addenda; exact source hashes verified.')
    print(f'R3: {len(recovered)} saved evaluated sections, explicitly NOT labelled raw API output.')


if __name__ == '__main__':
    main()
