# Manuscript release audit

Scope: the supplied `MDTBench_all.pdf` and frozen local results. No model or
LLM evaluator was rerun. Clinical-validation source data and code are excluded;
the manuscript Fig. 1 overview is included as a README display image only.

## Verified scope and aggregation

| Analysis | Retained observations | Missingness handling |
| --- | --- | --- |
| Membership | 702 unique cases; 7,660 model-case rows | Available predictions; no imputation |
| Documentation primary | 702 unique cases; 7,614 model-case scores / 15,228 sections | Available valid evaluations; no imputation |
| Documentation complementary metrics | At most 7,722 model-case rows | Pairwise complete observations for correlations |
| Role-specific contribution | 214 common cases; 1,722 turns/model; 18,942 rows | Identical common target-turn keys for all 11 models |

R4 paired longitudinal comparisons have 656 second-first and 255 third+-first
case-specialist conversations per model. Third+ is averaged within each
model-case-specialist conversation before subtraction. R1-R6 have fixed total
weight 13 at every turn. The participation score includes contextual and
applicable progression criteria and negative penalties; it is not the same
endpoint as role quality. N8/N9 are only eligible on later contributions.

The released R4 criterion judgments were joined to the final scores using
model, case, conversation and target-turn IDs; original package and judgment
hashes matched. The older figure-side judgment parquet was stale and excluded.
Case-specific package chunks were combined and their hashes verified before
cropping to the 1,722 retained turn addenda.

## Discrepancies requiring manuscript attention

These are reported, not silently corrected in source scores:

1. Corrected Membership Fig. 2d derives reference-frequency counts from the
   **702-case** evaluation cohort; the obsolete 728-case support table is excluded.
   Update Supplementary Table 9 accordingly. Fig. 2c now includes the two
   three-member teams: stratum counts are 2, 34, 104, 220, 312 and 30 for
   sizes 3, 4, 5, 6, 7 and >=8. The maximum within-family F1 range is **0.13**
   across all strata and **0.04** among sizes >=4. The three-member estimate
   has only two cases. Model rankings and all 132 role recalls are unchanged.
2. Frozen R4 GPT-5.5 participation score is **0.853111842**, with saved 95% CI
   **0.838036897-0.866945804**, rather than the PDF's 0.852 [0.836-0.867].
3. Frozen pooled R4 role-quality changes are **0.013954034** (second-first) and
   **0.023515700** (third+-first). These round to +0.014 and +0.024, not equal
   +0.024 changes or a common +0.02 to three decimal places.
4. R2 team-size family confidence bands are generated using **2,000 case-cluster
   bootstrap replicates**, seed 17; they are not simply the range across models.
   A blanket statement that every analysis uses 1,000 replicates is incorrect.
5. R3 final mean CIs were retained from the final analysis (10,000 mean-bootstrap
   replicates). The correlation implementation uses case-cluster resampling of
   fixed full-sample ranks. It is not a BCa procedure or a procedure that reranks
   each bootstrap sample. Small saved-table versus exported-CSV Spearman
   differences (up to about 0.000112) are explicitly reported during plotting;
   saved final correlations take precedence for the matching published pairs.
6. Dataset counting confirms **5,275 transcripts**, **92,489 discussion turns**
   and **245 mapped specialist roles**. The local released `extracted_images`
   tree contains **19,004 image files**, all under those 5,275 case folders,
   whereas Fig. 1 explicitly labels 13,572 as canonicalized imaging-modality
   instances, not raw images. These are different units and must not be compared
   as file counts. This release check counts files; it does not independently
   recompute the modality-instance total.

The final R3 saved correlations used in the metric figure are FActScore versus
decision completeness -0.003309736 (95% CI -0.026991 to 0.019513) and clinical
entity recall versus completeness 0.764621680 (95% CI 0.750382 to 0.778516).

## Release exclusions

Excluded: clinical ratings/validation/ICC scripts and standalone figures, candidate error
logs, provider response envelopes and private reasoning, historical Flash
results, non-common R4 turns, old figure versions, redundant per-model metric
directories, unused metrics/analyses, checkpoints and complete third-party
vendor trees. Local archival files remain on disk; removing their Git tracking
does not delete them locally.

The README's `publication/figures/main_fig1/fig1_manuscript.png` is an unchanged
300-dpi rendering of the Figure 1 image area on page 21 of `MDTBench_all.pdf`.
It includes the manuscript's clinical-validation panels for display only,
and retains the manuscript image count discussed above.

## Security scope

Hardcoded OpenRouter credentials were removed from three assembly inference
scripts and replaced with environment lookup. Those credentials must be revoked
by the owner: a normal new commit does **not** remove secrets from old Git
history. This release does not rewrite or force-push history. The publication
file list is scanned for credential patterns before staging/push; a passing
scan is not a guarantee about previous commits, forks or external caches.
