#!/usr/bin/env bash
# 12_thesis_tdbn_ablation.sh — the per-cell tests of the tdBN ablation (profiles/pftdbn).
#
# Pre-registered 2026-12-17, before any run (the rule is in 12_thesis_tdbn_ablation_report.py):
# in each of the 22 cells, the tdbn arm against the none arm on the test EER, Nadeau-Bengio
# corrected t on the 15 (repetition, fold) pairs -- the pairing of the thesis's other per-fold
# tests (10_thesis_perfold_significance.sh). Each cell is its own two-condition family here; the
# report applies Holm over the 22 cells.
#
# Usage (from software/nn):
#   scripts/pipeline/thesis/12_thesis_tdbn_ablation.sh \
#       src/experiments/thesis/profiles/pftdbn results/thesis/pftdbn
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <pftdbn profiles dir> <pftdbn results dir>" >&2
  exit 2
fi
PROFILES="$1"
RESULTS="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HOME/.venv/bin/python"  # the shared environment: the system Python may have no scipy

rm -f "$RESULTS"/significance_tdbn_*.csv

run() { # prefix source text
  "$PY" "$HERE/thesis_cross_profile_significance.py" \
    --profiles-dir "$PROFILES" --results-dir "$RESULTS" --metric eer \
    --reference "e05_$1_none_$2_$3" --select "^e05_$1_(none|tdbn)_$2_$3\$" --pairing corrected \
    --out "$RESULTS/significance_tdbn_$1_$2_$3.csv" > /dev/null
  echo "[tdbn-ablation] $1 $2 $3"
}

for text in dep indep; do
  for src in voice eegpron eegimag earlypron earlyimag latepron lateimag; do
    run pftd "$src" "$text"
  done
  for src in voice eegpron earlypron latepron; do
    run pfbxtd "$src" "$text"
  done
done
