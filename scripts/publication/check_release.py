#!/usr/bin/env python3
"""Scan an explicit release file list without printing credential values."""
import argparse
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = [
    r'\bsk-(?:proj-|or-v1-|ant-api\d+-)?[A-Za-z0-9_-]{20,}',
    r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}',
    r'\bgithub_pat_[A-Za-z0-9_]{20,}', r'\bAIza[A-Za-z0-9_-]{30,}',
    r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
    r'\bAKIA[0-9A-Z]{16}\b',
]


def scan_code(source, name):
    findings = []
    tree = ast.parse(source, filename=name)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id.lower() for t in targets if isinstance(t, ast.Name)]
            if any(('api_key' in s and not s.endswith('_env')) or s in {'access_token', 'auth_token', 'password'} for s in names):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and len(node.value.value) > 12:
                    findings.append(f'{name}:{node.lineno}: literal credential assignment')
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in {'api_key', 'access_token', 'password'} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and len(kw.value.value) > 12:
                    findings.append(f'{name}:{node.lineno}: literal credential argument')
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'publication/release_manifest.json')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    findings = []
    for name in manifest['files']:
        path = ROOT / name
        if not path.is_file():
            findings.append(f'{name}: missing file')
            continue
        if re.search(r'(?:clinical_validation|(?:^|/)test[12]\.|\.env(?:$|\.))', name):
            findings.append(f'{name}: excluded file type')
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.pdf'}:
            continue
        text = path.read_text()
        for pattern in PATTERNS:
            for match in re.finditer(pattern, text):
                line = text.count('\n', 0, match.start()) + 1
                findings.append(f'{name}:{line}: credential-pattern match')
        if path.suffix == '.py':
            findings.extend(scan_code(text, name))
        elif path.suffix == '.ipynb':
            for i, cell in enumerate(json.loads(text)['cells']):
                if cell['cell_type'] == 'code':
                    if cell.get('outputs'):
                        findings.append(f'{name}: cell {i} contains saved outputs')
                    code = ''.join(cell['source'])
                    if not re.search(r'^\s*[!%]', code, re.M):
                        findings.extend(scan_code(code, f'{name}:cell{i}'))
    if findings:
        print('\n'.join(findings))
        raise SystemExit(1)
    print(f"PASS: {len(manifest['files'])} release files; no detected credentials, stored notebook output or clinical-validation files.")


if __name__ == '__main__':
    main()
