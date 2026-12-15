#!/usr/bin/env python3
"""Reconcile the manuscript-only release offline; optionally render its figures."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from publication.membership_matching import (
    canonicalize_role_set, compute_case_metric_values, parse_role_list,
)

KEY = ["candidate_model", "case_id", "conversation_id", "target_turn_id"]
FIGURES = [
    "figure/R2/fig2_assemble_r2rev3.py",
    "figure/R3/fig3_assemble_r3rev3.py",
    "figure/R4/fig4_assemble_r4rev9.py",
    "figure/supplementary/case_example_268857/make_case_example_268857.py",
    "figure/supplementary/r4_turn_scoring_robustness/make_supp_fig2_r4_scoring_robustness.py",
    "figure/supplementary/r4_specialist_performance_matrix/make_supp_fig3_r4_specialist_matrix.py",
    "figure/supplementary/r3_metric_concordance/make_supp_fig1_r3_metric_concordance.py",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(np.allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=True), message)


def jsonl(path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def verify_r2():
    root = ROOT / "publication/data/r2"
    saved = pd.read_csv(root / "per_case_metrics.csv").set_index(["model_name", "case_id"])
    require(saved.index.is_unique, "Duplicate R2 case/model")
    refs = pd.read_csv(root / "reference_membership.csv").set_index("case_id")
    computed, seen = [], set()
    for row in jsonl(root / "raw_outputs.jsonl"):
        key = (row["model"], row["case_id"])
        require(key not in seen, "Duplicate R2 raw case/model")
        seen.add(key)
        roles, ok, _, _ = parse_role_list(row["raw_output"])
        require(ok, f"Unparseable R2 output: {key}")
        pred = canonicalize_role_set(roles)[0]
        ref = json.loads(refs.loc[key[1], "reference_roles_canonical"])
        scores = compute_case_metric_values(set(pred), set(ref))
        for col in ("tp", "fp", "fn", "precision", "recall", "f1", "predicted_team_size", "reference_team_size"):
            close(scores[col], saved.loc[key, col], f"R2 {key} {col}")
        computed.append({"model_name": key[0], "case_id": key[1], **scores})
    require(seen == set(saved.index), "R2 raw/score coverage mismatch")
    frame = pd.DataFrame(computed)
    summary = pd.read_csv(root / "model_metrics.csv").set_index("model_name").sort_index()
    for a, b in (("precision", "sample_precision"), ("recall", "sample_recall"), ("f1", "sample_f1")):
        close(frame.groupby("model_name")[a].mean(), summary[b], f"R2 model {a}")
    return {"cases": frame.case_id.nunique(), "model_cases": len(frame), "models": len(summary)}


def verify_r4():
    root = ROOT / "publication/data/r4"
    turns = pd.read_csv(root / "turn_level_scores.csv", dtype={"target_turn_id": str})
    require(not turns.duplicated(KEY).any(), "R4 duplicate model/turn")
    expected = turns.set_index(KEY).sort_index()
    require(turns.candidate_model.nunique() == 11, "R4 model count")
    require(not turns.candidate_model.str.contains("3.7-flash", regex=False).any(), "Historical Flash rows")
    sets = [set(g[KEY[1:]].itertuples(index=False, name=None)) for _, g in turns.groupby("candidate_model")]
    require(all(s == sets[0] for s in sets), "Models do not share exactly the same target turns")
    require(len(sets[0]) == 1722 and turns.case_id.nunique() == 214, "R4 frozen cohort changed")
    c = pd.read_csv(root / "turn_criterion_results.csv", dtype=str, keep_default_na=False)
    require(not c.duplicated(KEY + ["criterion_group", "criterion_id"]).any(), "Duplicate criterion verdict")
    require(set(c[KEY].itertuples(index=False, name=None)) == set(expected.index), "Missing R4 verdicts")
    for col in ("eligible", "satisfied", "violated"):
        require(set(c[col]) <= {"True", "False", ""}, f"Bad boolean: {col}")
        c[col] = c[col].eq("True")
    c["weight"] = pd.to_numeric(c.weight)
    c["total"] = c.weight.where(c.eligible, 0)
    c["earned"] = c.weight.where(c.eligible & c.satisfied, 0)
    c["penalty"] = c.weight.where(c.eligible & c.violated, 0)

    def total(group, col):
        return c[c.criterion_group.eq(group)].groupby(KEY)[col].sum().reindex(expected.index, fill_value=0)

    denom = total("global_positive", "total")
    require(denom.eq(13).all(), "R1-R6 denominator is not uniformly 13")
    earned = total("global_positive", "earned")
    core_d = denom + total("contextual", "total")
    core_e = earned + total("contextual", "earned")
    full_d = core_d + total("progression", "total")
    full_e = core_e + total("progression", "earned")
    penalty = total("negative", "penalty")
    core_penalty = c[c.criterion_group.eq("negative") & ~c.criterion_id.isin(["N8", "N9"])].groupby(KEY).penalty.sum().reindex(expected.index, fill_value=0)
    recomputed = {
        "role_quality_score": earned / denom,
        "reference_content_score": total("reference", "earned") / total("reference", "total").replace(0, np.nan),
        "progression_score": total("progression", "earned") / total("progression", "total").replace(0, np.nan),
        "turn_role_conditioned_score": ((full_e + penalty) / full_d).clip(0, 1),
        "turn_core_role_conditioned_score": ((core_e + core_penalty) / core_d).clip(0, 1),
    }
    for col, values in recomputed.items():
        close(values, expected[col], f"R4 recomputed {col}")
    summary = pd.read_csv(root / "R4_model_primary_summary.csv").set_index("model").sort_index()
    close(turns.groupby("candidate_model").turn_role_conditioned_score.mean(), summary.mean_role_score, "R4 model means")
    cells = pd.read_csv(root / "R4_specialty_summary.csv").set_index(["model", "specialist"]).sort_index()
    close(turns.groupby(["candidate_model", "target_specialist"]).turn_role_conditioned_score.mean(), cells.mean_role_score, "R4 specialist means")
    rates = pd.read_csv(root / "R4_failure_mode_eligible_rates.csv").set_index(["model", "failure_id"])
    for (model, cid), group in c[c.criterion_group.eq("negative")].groupby(["candidate_model", "criterion_id"]):
        eligible = group[group.eligible]
        row = rates.loc[(model, cid)]
        close([len(eligible), eligible.violated.sum(), 100 * eligible.violated.mean()],
              [row.n_eligible_turns, row.n_violations, row.violations_per_100_eligible_turns], "R4 failure denominators")
    raw_keys = [(r["model"], r["case_id"], r["conversation_id"], str(r["target_turn_id"])) for r in jsonl(root / "raw_outputs.jsonl")]
    require(len(raw_keys) == len(set(raw_keys)) == len(expected) and set(raw_keys) == set(expected.index), "R4 raw coverage")
    paired = {}
    for comparison, selector in (("second", turns.segment_index.eq(2)), ("thirdplus", turns.segment_index.ge(3))):
        conv = ["candidate_model", "case_id", "conversation_id"]
        first = turns[turns.segment_index.eq(1)].set_index(conv).role_quality_score
        later = turns[selector].groupby(conv).role_quality_score.mean()
        delta = later.subtract(first).dropna()
        paired[comparison] = {"pairs": len(delta), "mean_delta": float(delta.mean())}
    require(paired["second"]["pairs"] == 656 * 11 and paired["thirdplus"]["pairs"] == 255 * 11, "R4 longitudinal pair count")
    return {"models": 11, "cases": 214, "turns_per_model": 1722, "paired": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Also regenerate PNG/PDF/SVG figures (several minutes)")
    args = parser.parse_args()
    for task in ("r3", "r4"):
        folder = ROOT / "publication/data" / task
        provenance = json.loads((folder / "provenance.json").read_text())
        for name, meta in provenance.get("files", provenance.get("outputs", {})).items():
            if "sha256" in meta:
                actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
                require(actual == meta["sha256"], f"Artifact changed: {task}/{name}")
    result = {"R2": verify_r2(), "R4": verify_r4()}
    subprocess.run([sys.executable, str(ROOT / "scripts/publication/export_r3.py"), "--verify-only"], check=True, cwd=ROOT)
    print(json.dumps(result, indent=2))
    print("PASS: saved verdicts and released raw outputs reconcile; no API calls or imputation.")
    if args.figures:
        for script in FIGURES:
            print(f"Rendering {script}", flush=True)
            subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
