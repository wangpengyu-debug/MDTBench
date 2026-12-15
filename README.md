# MDTBench

Code and a manuscript-scoped reproducibility bundle for MDT membership,
MDT Documentation and Role-specific MDT Contribution.

## Reproduce the released analyses without API calls

```bash
git lfs install
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r publication/requirements.txt
python publication/reproduce.py
python publication/reproduce.py --figures
```

The first command validates saved raw outputs, rubric judgments, scores and
cohorts. The second also renders PNG, PDF and SVG figures. It does **not** run
candidate models or LLM evaluators. Only final assembled SVGs are stored in Git;
the other formats and intermediate panels are reproducible outputs.

### Figure map

Internal task names predate the final manuscript numbering:

| Manuscript figure | Task | Entry point | Generated directory |
| --- | --- | --- | --- |
| Fig. 2 | Membership / R2 | `figure/R2/fig2_assemble_r2rev3.py` | `publication/figures/main_fig2` |
| Fig. 3 | Role-specific contribution / R4 | `figure/R4/fig4_assemble_r4rev9.py` | `publication/figures/main_fig3` |
| Fig. 4 | Documentation / R3 | `figure/R3/fig3_assemble_r3rev3.py` | `publication/figures/main_fig4` |
| Supplementary Fig. 1 | Case example | `figure/supplementary/case_example_268857/make_case_example_268857.py` | `publication/figures/supp_fig1` |
| Supplementary Fig. 3 | Turn-scoring sensitivity | `figure/supplementary/r4_turn_scoring_robustness/make_supp_fig2_r4_scoring_robustness.py` | `publication/figures/supp_fig3` |
| Supplementary Fig. 4 | Specialist matrix | `figure/supplementary/r4_specialist_performance_matrix/make_supp_fig3_r4_specialist_matrix.py` | `publication/figures/supp_fig4` |
| Supplementary Fig. 5 | Documentation metric concordance | `figure/supplementary/r3_metric_concordance/make_supp_fig1_r3_metric_concordance.py` | `publication/figures/supp_fig5` |

Historical filenames inside these directories retain their internal figure
numbers. The table above determines their manuscript placement.

Clinical-validation data, code and figures are intentionally **not included**.
The full Fig. 1 combines a study diagram, dataset summaries and clinical
validation and is therefore not distributed as a combined figure.

## What is included

- `publication/data/r2`: the 702-case evaluation cohort, available raw predictions,
  exact role mapping inputs, case scores and figure-specific aggregate supports.
  There are 7,660 available model-case observations, not 702 for every model.
- `publication/data/r3`: 702 case rubrics, available section judgments, raw
  generated sections, complementary section/document metrics and final tables.
  Primary scores have 7,614 available model-case observations. Sections are
  judged separately; the document primary score pools earned positive weights,
  signed negative weights and denominators before clipping, rather than taking
  an unweighted mean of the two section scores.
- `publication/data/r4`: **only** the final common-turn analysis: 11 models,
  214 cases, 1,722 target turns per model. Qwen3.7-Plus replaces Flash.
  It contains contributions, references, individual criterion judgments,
  cropped case-specific rubric addenda, scores and required summary tables.
  The source selection file of 285 case IDs is retained under evaluator
  `metrics/cohorts`; it is not the final common-turn sample size.
- `publication/data/case_example`: only the single illustrated case, its
  diagnostic evidence and three images.

Missing observations are not filled. The 40 R3 evaluated sections for which
the release sources lack an original raw response are stored separately in
`r3_evaluated_text_without_raw_response.jsonl`, recovered from the saved
evaluator inputs and explicitly labelled as such. They are not reconstructed
or presented as raw model responses.

The R4 raw-output file contains the verbatim saved `generated_contribution`
text, not the complete provider response envelope. API request metadata,
private reasoning, retry logs and non-manuscript analyses are excluded.

The `provenance.json` files record source hashes and export scope. The scripts
under `scripts/publication/export_*.py` document how the local archival results
were reduced. They are maintainer tools requiring the original archive;
**they are not required for the offline reproduction commands above**.

## Dataset and optional inference

The dataset is available separately at
[wpy666/MDTBench](https://huggingface.co/datasets/wpy666/MDTBench).
Place its folders under `MDTBench_dataset/` for optional inference, or pass
the relevant script's dataset/index options. Count the released transcripts:

```bash
python publication/count_dataset.py --dataset-root MDTBench_dataset
```

`generate/` contains construction code. The three `downstream/` task directories
retain the inference implementations and evaluators used by the experiments.
The broader `requirements.txt` concerns inference and metric computation;
local model dependencies may need separate environments. Read each script's
`--help` and model configuration before running. Inference can incur API costs.
Credentials must come from environment variables (`OPENAI_API_KEY`,
`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, or the provider-specific variable
documented by the script), never source code.

External repositories and the small required Huatuo compatibility patch are
documented in `publication/DEPENDENCIES.md`; model weights are not distributed.

## Interpretation and audit

See [publication/AUDIT.md](publication/AUDIT.md) for known manuscript-versus-
artifact differences, cohort limitations and bootstrap conventions. Saved
scores and published final confidence intervals have not been edited to force
agreement with manuscript prose. Plot reruns can produce platform-dependent
font rendering. Offline reproduction requires no credentials.
