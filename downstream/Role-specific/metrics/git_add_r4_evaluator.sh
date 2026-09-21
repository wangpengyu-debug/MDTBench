#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

SCRIPT_PATH="downstream/Role-specific/metrics/git_add_r4_evaluator.sh"

FILES=(
  "downstream/Role-specific/metrics/run_role_conditioned_mdt_participation_evaluator.py"
  "downstream/Role-specific/metrics/cohorts/all_11_models_fully_scored_intersection_legacy_285.json"
  "downstream/Role-specific/metrics/configs/r4_evaluator.yaml"
  "downstream/Role-specific/metrics/schemas/r4_bundled_judge_output.schema.json"
  "downstream/Role-specific/metrics/schemas/r4_case_evaluation_package.schema.json"
)

for path in "${FILES[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
done

git add "$SCRIPT_PATH" "${FILES[@]}"

echo "Staged R4 evaluator, schemas, and frozen 285-case cohort:"
git status --short -- "$SCRIPT_PATH" "${FILES[@]}"
