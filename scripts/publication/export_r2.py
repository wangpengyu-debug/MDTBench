#!/usr/bin/env python3
"""Export the manuscript membership observations without changing local originals.

This maintainer utility requires the local analysis archive. Public users should
run publication/reproduce.py, which only uses the exported data and makes no API
calls. The 728-reference support inventory is reduced to the twelve displayed
aggregate counts; it is not misrepresented as the 702-case evaluation cohort.
"""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "figure/R2/tables"
DEST = ROOT / "publication/data/r2"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    pc = pd.read_csv(SOURCE / "per_case_metrics.csv")
    mm = pd.read_csv(SOURCE / "model_metrics.csv")
    assert pc.case_id.nunique() == 702 and mm.model_name.nunique() == 11
    assert not pc.duplicated(["model_name", "case_id"]).any()
    for frame in (pc, mm):
        frame.loc[frame.model_name.eq("qwen/qwen3.7-plus"), "model_family"] = "Closed-source general"
    mm_cols = ["model_name", "model_family", "n_cases", "sample_precision", "sample_recall",
               "sample_f1", "sample_f1_ci_low", "sample_f1_ci_high", "exact_set_match",
               "mean_predicted_team_size", "mean_reference_team_size"]
    mm[mm_cols].to_csv(DEST / "model_metrics.csv", index=False)
    pc_cols = ["model_name", "model_family", "case_id", "tp", "fp", "fn", "precision",
               "recall", "f1", "predicted_team_size", "reference_team_size",
               "predicted_roles_canonical", "reference_roles_canonical"]
    pc[pc_cols].to_csv(DEST / "per_case_metrics.csv", index=False)
    order = pd.read_csv(SOURCE / "model_order_used.csv")
    order.to_csv(DEST / "model_order_used.csv", index=False)
    inventory = pd.read_csv(SOURCE / "reference_inventory.csv")
    support = Counter(r for value in inventory.reference_roles_canonical
                      for r in set(json.loads(value)))
    top_roles = [role for role, _ in support.most_common(12)]
    pd.DataFrame([{"canonical_role": role, "support": support[role],
                   "reference_inventory_cases": len(inventory)} for role in top_roles]).to_csv(
        DEST / "specialty_support.csv", index=False)
    inventory.loc[inventory.case_id.isin(pc.case_id),
                  ["case_id", "raw_reference", "reference_roles_canonical"]].to_csv(
        DEST / "reference_membership.csv", index=False)
    rl = pd.read_csv(SOURCE / "role_level_metrics.csv")
    rl.loc[rl.canonical_role.isin(top_roles),
           ["model_name", "canonical_role", "support", "tp", "fn", "recall"]].to_csv(
        DEST / "role_level_metrics.csv", index=False)
    selected = set(zip(pc.model_name, pc.case_id))
    rows = {}
    for path in sorted((ROOT / "downstream/assembly/outputs").glob("*/mdt_assembly_raw_outputs.jsonl")):
        for line in path.open():
            row = json.loads(line)
            key = (row.get("model"), row.get("case_id"))
            if key in selected:
                rows[key] = {k: row[k] for k in ["case_id", "model", "raw_output"]}
    assert set(rows) == selected, (len(rows), len(selected))
    with (DEST / "raw_outputs.jsonl").open("w") as out:
        for key in sorted(rows):
            out.write(json.dumps(rows[key], ensure_ascii=False) + "\n")

    # Extract only the original matching/scoring definitions, not old plot code.
    source = (ROOT / "figure/R2/analyze_r2_mdt_assembly.py").read_text()
    names = {"CANONICAL_ROLE_ALIASES", "CANONICAL_ROLES", "EXACT_ALIAS_MAP",
             "CanonicalizedRole", "normalize_role_text", "build_exact_alias_map",
             "canonicalize_role", "parse_role_list", "canonicalize_role_set",
             "safe_divide", "compute_case_metric_values"}
    nodes = []
    for node in ast.parse(source).body:
        declared = {node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else set()
        if isinstance(node, ast.Assign):
            declared = {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            declared = {node.target.id}
        if declared & names:
            nodes.append(ast.unparse(node))
    header = '''"""Original MDT membership role matching, extracted without changing rules."""
from __future__ import annotations
import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Optional
EXCLUDED_REFERENCE_ROLES = {"chair"}
'''
    (ROOT / "publication/membership_matching.py").write_text(header + "\n\n".join(nodes) + "\n")
    report = {"evaluated_model_cases": len(pc), "evaluation_cases": pc.case_id.nunique(),
              "models": len(mm), "reference_support_inventory_cases": len(inventory),
              "reference_support_note": "Published Fig. 2d/Table 9 supports use 728 references, not the 702 evaluated cases. Only the 12 published aggregate counts are released.",
              "model_case_counts": pc.groupby("model_name").size().to_dict()}
    (DEST / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
