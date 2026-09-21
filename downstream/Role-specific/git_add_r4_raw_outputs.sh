#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

OUTPUT_ROOT="downstream/Role-specific/output/outputs"

MODELS=(
  "HuatuoGPT-Vision-34B"
  "Hulu-Med-30A3"
  "Lingshu-32B"
  "claude-opus-4-8"
  "claude-sonnet-4-6"
  "gemini-3.5-flash"
  "gpt-5.5"
  "llama-4-maverick"
  "qwen3-vl-235b-a22b-instruct"
  "qwen3-vl-30b-a3b-instruct"
  "qwen3.7-plus"
)

FILES=()
for model in "${MODELS[@]}"; do
  model_dir="$OUTPUT_ROOT/$model"
  for filename in \
    role_specific_r4_generations_full.jsonl \
    role_specific_r4_references.jsonl \
    role_specific_r4_summary.json
  do
    path="$model_dir/$filename"
    if [[ ! -f "$path" ]]; then
      echo "Missing required file: $path" >&2
      exit 1
    fi
    FILES+=("$path")
  done
done

# These are the two files consumed directly by the R4 evaluator. Store their
# repeated large JSONL payloads with Git LFS rather than regular Git objects.
git lfs install
git lfs track "$OUTPUT_ROOT/*/role_specific_r4_generations_full.jsonl"
git lfs track "$OUTPUT_ROOT/*/role_specific_r4_references.jsonl"

git add .gitattributes "${FILES[@]}"

echo "Staged R4 raw outputs for ${#MODELS[@]} models:"
git status --short -- .gitattributes "$OUTPUT_ROOT"
