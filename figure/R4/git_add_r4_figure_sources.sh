#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

SCRIPT_PATH="figure/R4/git_add_r4_figure_sources.sh"
RESULT_ROOT="figure/R4/result"

FILES=(
  "$RESULT_ROOT/R4_role_reference_model_summary.csv"
  "$RESULT_ROOT/R4_failure_mode_eligible_rates.csv"
  "$RESULT_ROOT/R4_specialty_summary.csv"
  "$RESULT_ROOT/R4_specialty_imbalance_by_model.csv"
  "$RESULT_ROOT/R4_paired_progression_detail.csv"
)

for path in "${FILES[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
done

git add "$SCRIPT_PATH" "${FILES[@]}"

echo "Staged R4 figure source data from the frozen Qwen3.7-Plus analysis:"
git status --short -- "$SCRIPT_PATH" "${FILES[@]}"
