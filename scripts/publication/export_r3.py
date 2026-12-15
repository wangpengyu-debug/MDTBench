#!/usr/bin/env python3
"""Export the final R3 manuscript results, offline, without changing inputs.

Run from any directory: python scripts/publication/export_r3.py
Verify an existing bundle: python scripts/publication/export_r3.py --verify-only
Only the standard library is needed. No inference, clinical validation or APIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "publication/data/r3"
SOURCE = ROOT / "downstream/summarization/output"
TABLES = ROOT / "figure/R3/tables"
RESULTS = SOURCE / "metrics/results"
EVALUATOR = RESULTS / "R3_mdt_documentation_evaluator"
SECTIONS = ("decisions_and_plan", "final_conclusion")
DIMS = ("decision_completeness", "source_fidelity", "clinical_actionability",
        "uncertainty_and_contingency_preservation", "conciseness_and_structure")
METRICS = ("overall_rubric", "decision_completeness", "source_fidelity",
           "overall_rouge1", "overall_bertscore", "overall_unieval",
           "overall_concept_precision", "overall_concept_recall",
           "overall_concept_f1", "overall_factscore")
MAIN_METRICS = ("overall_rubric", "decisions_rubric", "final_rubric",
                "section_difference", "omission_share")
INPUTS = {}
OUTPUTS = {}
csv.field_size_limit(10_000_000)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record_input(path, rows):
    INPUTS[str(path.relative_to(ROOT))] = {
        "rows": rows, "bytes": path.stat().st_size, "sha256": digest(path)}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not path.is_relative_to(OUT):
        record_input(path, len(rows))
    return rows


def read_jsonl(path):
    n = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                n += 1
                yield json.loads(line)
    if not path.is_relative_to(OUT):
        record_input(path, n)


def write_jsonl(name, rows):
    n = 0
    with (OUT / name).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":"),
                                    allow_nan=False) + "\n")
            n += 1
    OUTPUTS[name] = {"rows": n}


def write_csv(name, rows, fields):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        n = 0
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
            n += 1
    OUTPUTS[name] = {"rows": n, "columns": list(fields)}


def key(row, section=False):
    result = (row["case_id"], row.get("model", row.get("model_name")))
    return result + (row.get("section", row.get("field")),) if section else result


def number(value):
    return float(value) if value not in (None, "") else math.nan


def same(actual, expected, label):
    a, b = number(actual), number(expected)
    if math.isnan(a) and math.isnan(b):
        return
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Mismatch {label}: {a} != {b}")


def ratio(a, b):
    return a / b if b else ""


def export_tables():
    specs = {
        "r3_model_summary.csv": ["model", "metric", "mean", "ci_low", "ci_high"],
        "model_order_used.csv": ["plot_order", "model", "display_name", "model_family"],
        "r3_sample_metrics.csv": ["case_id", "model", "section", *DIMS],
        "r3_category_summary.csv": ["model", "category", "applicable_criteria",
                                    "positive_weight_total", "weighted_satisfaction"],
        "r3_error_profile.csv": ["model", "error_type", "weighted_error_burden_per_100"],
        "r3_case_model_scores.csv": ["case_id", "model", *METRICS],
        "r3_metric_correlations.csv": ["metric_x", "metric_y", "spearman_rho", "ci_low",
                                       "ci_high", "n", "n_cases", "bootstrap_method"],
    }
    for name, fields in specs.items():
        rows = read_csv(TABLES / name)
        if name == "r3_model_summary.csv":
            rows = [r for r in rows if r["metric"] in MAIN_METRICS]
        elif name == "r3_metric_correlations.csv":
            rows = [r for r in rows if r["metric_x"] in METRICS and r["metric_y"] in METRICS]
        write_csv(name, rows, fields)
    base = read_csv(OUT / "r3_case_model_scores.csv")
    pairs = {key(r) for r in base}
    assert len(base) == len(pairs) == 702 * 11
    assert len({r["model"] for r in base}) == 11
    return pairs


def crop_rubric(rubric):
    fields = ("criterion_id", "target_section", "category", "importance", "weight",
              "criterion_text")
    return {polarity: [{k: c[k] for k in fields if k in c} for c in rubric[polarity]]
            for polarity in ("positive_criteria", "negative_criteria")}


def export_evaluations(pairs, cohort):
    rubrics = {}
    for row in read_jsonl(EVALUATOR / "rubrics/case_rubrics.jsonl"):
        if row["case_id"] in cohort:
            assert row["case_id"] not in rubrics, "Duplicate rubric"
            rubrics[row["case_id"]] = crop_rubric(row["rubric"])
    assert len(rubrics) == 702
    # Carry the exact analysis category once per criterion, not per judgement.
    mappings = {}
    for r in read_csv(TABLES / "r3_criterion_level.csv"):
        if key(r) not in pairs:
            continue
        cid = (r["case_id"], r["polarity"], r["criterion_id"])
        mapping = mappings.setdefault(cid, {})
        if r["analysis_category"]:
            assert mapping.get("analysis_category", r["analysis_category"]) == r["analysis_category"]
            mapping["analysis_category"] = r["analysis_category"]
        if r["error_type"]:
            assert mapping.get("error_type", r["error_type"]) == r["error_type"]
            mapping["error_type"] = r["error_type"]
    evaluated = set()

    def evaluations():
        for row in read_jsonl(EVALUATOR / "evaluations/r3_rubric_evaluations.jsonl"):
            if key(row) not in pairs:
                continue
            case_id, model = key(row)
            assert crop_rubric(row.get("rubric") or rubrics[case_id]) == rubrics[case_id]
            for section in SECTIONS:
                evaluation = row.get("evaluation_" + section)
                if not evaluation:
                    continue
                k = (case_id, model, section)
                assert k not in evaluated, "Duplicate evaluation"
                evaluated.add(k)
                judgement = evaluation["criterion_evaluation"]
                cropped = {}
                for polarity, flag in (("positive", "satisfied"), ("negative", "violated")):
                    actual = judgement[polarity + "_results"]
                    expected = {c["criterion_id"] for c in rubrics[case_id][polarity + "_criteria"]
                                if c.get("target_section", "both").strip().lower() in ("both", section)}
                    assert len(actual) == len(expected)
                    assert {c["criterion_id"] for c in actual} == expected
                    assert all(type(c[flag]) is bool for c in actual)
                    cropped[polarity + "_results"] = [
                        {"criterion_id": c["criterion_id"], flag: c[flag]} for c in actual]
                dims = evaluation["dimension_scores"]
                assert set(dims) == set(DIMS)
                assert all(type(v) in (int, float) and 0 <= v <= 1 for v in dims.values())
                yield {"case_id": case_id, "model": model, "section": section,
                       "criterion_evaluation": cropped, "dimension_scores": dims}
    write_jsonl("r3_evaluations.jsonl", evaluations())
    for case_id, rubric in rubrics.items():
        for polarity in ("positive", "negative"):
            for c in rubric[polarity + "_criteria"]:
                c.update(mappings.get((case_id, polarity, c["criterion_id"]), {}))
    write_jsonl("r3_rubrics.jsonl", ({"case_id": c, "rubric": rubrics[c]} for c in sorted(rubrics)))
    return evaluated


def export_raw(pairs, evaluated):
    seen = set()
    def records():
        for path in sorted((SOURCE / "outputs").glob("*/mdt_summarization_raw_outputs*.jsonl")):
            for row in read_jsonl(path):
                if key(row) not in pairs:
                    continue
                for section in SECTIONS:
                    field = "raw_" + section
                    if field not in row:
                        continue
                    k = key(row) + (section,)
                    assert k not in seen, "Duplicate raw output"
                    assert row[field] is None or isinstance(row[field], str)
                    seen.add(k)
                    yield {"case_id": row["case_id"], "model": row["model"],
                           "field": section, "raw_text": row[field]}
    write_jsonl("r3_raw_outputs.jsonl", records())
    return {"raw_sections": len(seen), "evaluated_sections_without_raw_field": len(evaluated - seen),
            "evaluated_sections_without_raw_field_by_model": dict(sorted(Counter(k[1] for k in evaluated - seen).items()))}


def entity_counts(candidate, reference):
    return len(candidate), len(reference), len(candidate & reference)


def entity_scores(nc, nr, nt):
    p = nt / nc if nc else (0 if nr else "")
    r = nt / nr if nr else ""
    f = 2 * nt / (nc + nr) if nr else ""
    return p, r, f


def export_complementary(pairs):
    sections, documents, unions = {}, {}, {}
    def target(row):
        k = key(row, True)
        if k[:2] not in pairs or k[2] not in SECTIONS:
            return None
        return sections.setdefault(k, dict(zip(("case_id", "model", "section"), k)))
    for row in read_csv(RESULTS / "nlg/nlg_eval_all_models_per_sample.csv"):
        if key(row) not in pairs or row["status"] != "ok":
            continue
        if row["field"] == "combined":
            k = key(row)
            assert k not in documents
            documents[k] = {"case_id": k[0], "model": k[1],
                            "overall_rouge1": row["rouge1_f"],
                            "overall_bertscore": row["bertscore_f1"]}
        else:
            out = target(row)
            if out is not None:
                out.update(rouge1_f1=row["rouge1_f"], bertscore_f1=row["bertscore_f1"])
    for row in read_csv(RESULTS / "unieval/unieval_all_models_per_sample.csv"):
        if row["status"] == "ok":
            out = target(row)
            if out is not None:
                out["unieval_overall"] = row["overall"]
    for row in read_csv(RESULTS / "hierarchical_factscore/hierarchical_factscore_field_results.csv"):
        out = target(row)
        if out is not None:
            assert row["status"] == "ok", "Review non-ok FActScore semantics before export"
            supported = sum(int(row[c]) for c in ("supported_by_case_report",
                            "supported_by_reference_summary_only", "supported_by_discussion_only"))
            out.update(n_atomic_facts=int(row["num_atomic_claims"]), n_supported_facts=supported,
                       factscore_strict=row["hierarchical_factscore"])
    for row in read_csv(RESULTS / "scispacy_entity_f1/scispacy_entity_f1_all_models_per_sample.csv"):
        out = target(row)
        if out is None:
            continue
        candidate = {json.dumps(v, ensure_ascii=False, sort_keys=True)
                     for v in json.loads(row["hyp_entities_json"])}
        reference = {json.dumps(v, ensure_ascii=False, sort_keys=True)
                     for v in json.loads(row["ref_entities_json"])}
        nc, nr, nt = entity_counts(candidate, reference)
        for actual, expected in ((nc, row["hyp_entity_count"]), (nr, row["ref_entity_count"]), (nt, row["tp"])):
            same(actual, expected, "section entity counts")
        out.update(n_candidate_concepts=nc, n_reference_concepts=nr, n_matched_concepts=nt,
                   concept_precision=row["precision"], concept_recall=row["recall"], concept_f1=row["f1"])
        uc, ur = unions.setdefault(key(row), (set(), set()))
        uc.update(candidate)
        ur.update(reference)
    grouped = defaultdict(list)
    for k, row in sections.items():
        grouped[k[:2]].append(row)
    for k, rows in grouped.items():
        doc = documents.setdefault(k, {"case_id": k[0], "model": k[1]})
        uni = [number(r["unieval_overall"]) for r in rows if r.get("unieval_overall", "") != ""]
        facts = [r for r in rows if "n_atomic_facts" in r]
        doc.update(unieval_sections_available=len(uni), factscore_sections_available=len(facts),
                   entity_sections_available=sum("n_candidate_concepts" in r for r in rows))
        doc["overall_unieval"] = sum(uni) / 2 if len(uni) == 2 else ""
        total = sum(r["n_atomic_facts"] for r in facts)
        supported = sum(r["n_supported_facts"] for r in facts)
        doc.update(n_atomic_facts_combined=total if facts else "",
                   n_supported_facts_combined=supported if facts else "",
                   overall_factscore=ratio(supported, total) if len(facts) == 2 else "")
        if k in unions:
            nc, nr, nt = entity_counts(*unions[k])
            doc.update(n_candidate_concepts=nc, n_reference_concepts=nr, n_matched_concepts=nt)
            doc.update(zip(("overall_concept_precision", "overall_concept_recall", "overall_concept_f1"),
                           entity_scores(nc, nr, nt)))
    section_fields = ["case_id", "model", "section", "rouge1_f1", "bertscore_f1", "unieval_overall",
                      "concept_precision", "concept_recall", "concept_f1", "n_candidate_concepts",
                      "n_reference_concepts", "n_matched_concepts", "factscore_strict", "n_supported_facts",
                      "n_atomic_facts"]
    document_fields = ["case_id", "model", *METRICS[3:], "n_candidate_concepts", "n_reference_concepts",
                       "n_matched_concepts", "n_supported_facts_combined", "n_atomic_facts_combined",
                       "unieval_sections_available", "factscore_sections_available", "entity_sections_available"]
    write_csv("r3_complementary_section_metrics.csv", (sections[k] for k in sorted(sections)), section_fields)
    write_csv("r3_complementary_document_metrics.csv", (documents[k] for k in sorted(documents)), document_fields)
    original = {key(r, True): r for r in read_csv(TABLES / "r3_sample_metrics.csv")}
    for k, r in sections.items():
        for col in section_fields[3:]:
            same(r.get(col), original[k].get(col), f"section {k} {col}")


def verify():
    rubrics = {r["case_id"]: r["rubric"] for r in read_jsonl(OUT / "r3_rubrics.jsonl")}
    totals, dimensions, section_scores = {}, {}, {}
    categories = defaultdict(lambda: [0, 0, 0])
    errors = defaultdict(Counter)
    count = 0
    for r in read_jsonl(OUT / "r3_evaluations.jsonl"):
        k = key(r)
        sk = key(r, True)
        assert sk not in section_scores
        pos, earned, penalty = 0, 0, 0
        rubric = rubrics[r["case_id"]]
        for polarity, flag in (("positive", "satisfied"), ("negative", "violated")):
            definitions = {c["criterion_id"]: c for c in rubric[polarity + "_criteria"]}
            for result in r["criterion_evaluation"][polarity + "_results"]:
                c = definitions[result["criterion_id"]]
                w = abs(c["weight"])
                if polarity == "positive":
                    pos += w
                    earned += w * result[flag]
                    cat = categories[(r["model"], c["analysis_category"])]
                    cat[0] += 1
                    cat[1] += w
                    cat[2] += w * result[flag]
                    if not result[flag]:
                        errors[k][c["importance"] + "_omission"] += w
                elif result[flag]:
                    penalty += w
                    errors[k][c["error_type"]] += w
        assert pos > 0
        section_scores[sk] = max(0, min(1, (earned - penalty) / pos))
        total = totals.setdefault(k, [0, 0, 0])
        for i, v in enumerate((pos, earned, penalty)):
            total[i] += v
        dimensions[sk] = r["dimension_scores"]
        count += 1
    docs = {key(r): r for r in read_csv(OUT / "r3_complementary_document_metrics.csv")}
    auxiliary = read_csv(OUT / "r3_complementary_section_metrics.csv")
    by_pair = defaultdict(list)
    for r in auxiliary:
        by_pair[key(r)].append(r)
    for k, doc in docs.items():
        nc, nr, nt = (number(doc[c]) for c in ("n_candidate_concepts", "n_reference_concepts", "n_matched_concepts"))
        if not math.isnan(nc):
            for c, v in zip(("overall_concept_precision", "overall_concept_recall", "overall_concept_f1"), entity_scores(nc, nr, nt)):
                same(v, doc[c], "document entity " + c)
        rows = by_pair[k]
        uni = [number(r["unieval_overall"]) for r in rows if r["unieval_overall"] != ""]
        same(sum(uni) / 2 if len(uni) == 2 else "", doc["overall_unieval"], "document UniEval")
        facts = [r for r in rows if r["n_atomic_facts"] != ""]
        total = sum(number(r["n_atomic_facts"]) for r in facts)
        supported = sum(number(r["n_supported_facts"]) for r in facts)
        same(ratio(supported, total) if len(facts) == 2 else "", doc["overall_factscore"], "document FActScore")
    values = defaultdict(list)
    coverage = Counter()
    for r in read_csv(OUT / "r3_case_model_scores.csv"):
        k = key(r)
        if k in totals:
            pos, earned, penalty = totals[k]
            overall = max(0, min(1, (earned - penalty) / pos))
            same(overall, r["overall_rubric"], "overall rubric")
            values[(k[1], "overall_rubric")].append(overall)
            for s, metric in zip(SECTIONS, ("decisions_rubric", "final_rubric")):
                values[(k[1], metric)].append(section_scores[k + (s,)])
            values[(k[1], "section_difference")].append(section_scores[k + (SECTIONS[1],)] - section_scores[k + (SECTIONS[0],)])
            if pos - earned + penalty:
                values[(k[1], "omission_share")].append((pos - earned) / (pos - earned + penalty))
            for d in DIMS[:2]:
                scores = [dimensions[k + (s,)][d] for s in SECTIONS if k + (s,) in dimensions]
                same(sum(scores) / len(scores), r[d], d)
        else:
            assert all(r[c] == "" for c in METRICS[:3]), "Imputed primary score"
        for c in METRICS[3:]:
            same(docs.get(k, {}).get(c), r[c], c)
        for c in METRICS:
            if r[c] != "":
                coverage[(r["model"], "document", c)] += 1
    for r in read_csv(OUT / "r3_sample_metrics.csv"):
        for d in DIMS:
            same(dimensions.get(key(r, True), {}).get(d), r[d], "section dimension")
    for r in read_csv(OUT / "r3_model_summary.csv"):
        v = values[(r["model"], r["metric"])]
        same(sum(v) / len(v), r["mean"], "model summary")
    for r in read_csv(OUT / "r3_category_summary.csv"):
        n, total, earned = categories[(r["model"], r["category"])]
        same(n, r["applicable_criteria"], "category count")
        same(total, r["positive_weight_total"], "category denominator")
        same(earned / total, r["weighted_satisfaction"], "category score")
    model_counts = Counter(k[1] for k in totals)
    for r in read_csv(OUT / "r3_error_profile.csv"):
        burden = sum(100 * errors[k][r["error_type"]] / total[0]
                     for k, total in totals.items() if k[1] == r["model"])
        same(burden / model_counts[r["model"]], r["weighted_error_burden_per_100"], "error burden")
    for r in auxiliary:
        for metric in ("rouge1_f1", "bertscore_f1", "unieval_overall", "concept_precision",
                       "concept_recall", "concept_f1", "factscore_strict"):
            if r[metric] != "":
                coverage[(r["model"], r["section"], metric)] += 1
    return {"rubrics": len(rubrics), "evaluated_case_models": len(totals),
            "evaluated_sections": count, "evaluated_case_models_by_model": dict(sorted(model_counts.items())),
            "verified": "All primary scores, dimensions, model means, categories, error burdens and complementary document scores match; saved CIs copied, not re-estimated."}, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = json.loads((OUT / "provenance.json").read_text())
        for name, metadata in manifest["outputs"].items():
            assert digest(OUT / name) == metadata["sha256"], name
        checks, _ = verify()
        print(json.dumps(checks, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cohort_path = SOURCE / "cohort_702.json"
    cohort = set(json.loads(cohort_path.read_text())["case_ids"])
    assert len(cohort) == 702
    record_input(cohort_path, len(cohort))
    pairs = export_tables()
    assert {k[0] for k in pairs} == cohort
    evaluated = export_evaluations(pairs, cohort)
    raw_checks = export_raw(pairs, evaluated)
    export_complementary(pairs)
    checks, coverage = verify()
    checks.update(raw_checks)
    write_csv("r3_metric_counts.csv", ({"model": m, "section": s, "metric": c, "n": n}
              for (m, s, c), n in sorted(coverage.items())), ["model", "section", "metric", "n"])
    for name in OUTPUTS:
        path = OUT / name
        OUTPUTS[name].update(bytes=path.stat().st_size, sha256=digest(path))
    for relative, metadata in INPUTS.items():
        assert digest(ROOT / relative) == metadata["sha256"], "Input changed during export"
    manifest = {
        "scope": "R3 final 702-case, 11-model manuscript results only; no clinical validation",
        "checks": checks, "inputs": INPUTS, "outputs": OUTPUTS,
        "exporter_sha256": digest(Path(__file__)),
        "definitions": {
            "missing": "Empty CSV cell means missing; no missing evaluation was invented. Native cohort tables retain unevaluated rows.",
            "rubric": "clip((sum positive weights satisfied - sum absolute negative weights violated) / sum positive weights, 0, 1); pool sections before clipping",
            "dimensions": "Saved per-section evaluator dimensions; document dimensions average available sections.",
            "entity": "Exact JSON entity identity used by final analysis; document counts materialize both-section unions. Precision=matched/candidate; recall=matched/reference; F1=2*matched/(candidate+reference). No entity re-extraction or normalized-set payload is needed to recompute these scores.",
            "factscore": "Supported counts sum case-report, reference-summary-only and discussion-only support; document score pools counts and requires both sections and a positive total.",
            "unieval": "Document arithmetic mean requires two successful sections.",
            "nlg": "ROUGE-1 F1 and BERTScore F1 document scores come from saved combined-record evaluation, not section averages.",
            "counts": "Per-model nonmissing counts by section and document metric; missing observations excluded, never imputed.",
            "confidence_intervals": "Native saved intervals preserved verbatim; verifier does not re-estimate bootstrap intervals.",
        },
        "publication_omissions": [
            "Evaluator inputs, raw evaluator responses and duplicate embedded rubrics; prompts, source passages, paths, hashes and cache metadata inside records.",
            "Full per-model NLG, UniEval and entity payloads; merged duplicate CSV/JSONL metric copies; FActScore atomic claim evidence.",
            "Criterion-level and divergence-case tables, obsolete metrics, ROUGE-2/L, NLG precision/recall, UniEval subdimensions and unrelated supplementary tables.",
        ],
        "omission_limit": "These originals may be excluded from the manuscript upload, not deleted from the research archive. This bundle recomputes saved scores, not model inference, extraction, LLM judgements, or new bootstrap intervals.",
        "consumer_note": "Native table filenames retained. Point Figure 3 TABLES and supplementary R3_TABLES to this directory; original scripts are not modified. Supplementary script currently has an old plot/R3 path.",
    }
    (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"Exported {len(OUTPUTS) + 1} files, {sum(x['bytes'] for x in OUTPUTS.values()):,} bytes plus provenance")


if __name__ == "__main__":
    main()
