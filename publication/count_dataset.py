#!/usr/bin/env python3
"""Count the released image-matched MDTBench dataset (no clinician ratings)."""
import argparse
from collections import Counter
import json
from pathlib import Path

from dataset_role_mapping import canonical_specialist_role


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = sorted((args.dataset_root / 'transcripts').rglob('*.mdt.json'))
    if not paths:
        raise ValueError('No transcripts found')
    roles, turns = Counter(), 0
    for path in paths:
        row = json.loads(path.read_text())
        turns += len(row['discussion'])
        normalized = {canonical_specialist_role(role) for role in row['attendance']}
        roles.update(role for role in normalized if role)
    images = [p for p in (args.dataset_root / 'extracted_images').rglob('*')
              if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff'}]
    result = {'source_case_reports': len(paths), 'discussion_turns': turns,
              'mapped_specialist_roles': len(roles), 'extracted_images': len(images),
              'top10_specialists_case_support': dict(roles.most_common(10)),
              'role_counting': 'Distinct normalized attendance roles per case; Chair excluded.'}
    text = json.dumps(result, indent=2) + '\n'
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)


if __name__ == '__main__':
    main()
