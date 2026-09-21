#!/usr/bin/env bash
set -euo pipefail

# Stage only the final R3 source-data tables and assembled Figure 3 artifacts.

usage() {
  cat <<'EOF'
Usage:
  bash figure/R3/git_add_r3_figure_sources.sh [--dry-run]

Options:
  --dry-run  Validate and print the files without staging them.
EOF
}

DRY_RUN=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY_RUN=1 ;;
  -h|--help) usage; exit 0 ;;
  *)
    echo "Unknown option: $1" >&2
    usage >&2
    exit 2
    ;;
esac

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

SUPPORT_FILES=(
  "figure/R3/git_add_r3_figure_sources.sh"
)

SOURCE_DATA_FILES=(
  "figure/R3/tables/r3_sample_metrics.csv"
  "figure/R3/tables/r3_category_summary.csv"
  "figure/R3/tables/r3_error_profile.csv"
  "figure/R3/tables/r3_metric_correlations.csv"
)

FIGURE_FILES=(
  "figure/R3/figures_r3rev/fig3_assembled.svg"
  "figure/R3/figures_r3rev/fig3_assembled.pdf"
  "figure/R3/figures_r3rev/fig3_assembled.png"
)

FILES=("${SUPPORT_FILES[@]}" "${SOURCE_DATA_FILES[@]}" "${FIGURE_FILES[@]}")
missing=0
for path in "${FILES[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    missing=1
  fi
done

if (( missing )); then
  echo "Nothing was staged because one or more required files are missing." >&2
  exit 1
fi

printf 'Validated %d source-data tables and %d final figure files.\n' \
  "${#SOURCE_DATA_FILES[@]}" "${#FIGURE_FILES[@]}"
for path in "${SOURCE_DATA_FILES[@]}" "${FIGURE_FILES[@]}"; do
  bytes="$(stat -c '%s' "$path")"
  printf '  %10d bytes  %s\n' "$bytes" "$path"
done

if (( DRY_RUN )); then
  echo "Dry run complete; no files were staged."
  exit 0
fi

# Force-add only this explicit whitelist. This is required for the PDF because
# the repository-wide .gitignore excludes *.pdf.
git add -f -- "${FILES[@]}"

echo
echo "Staged final R3 source data and figure files:"
git status --short -- "${FILES[@]}"
