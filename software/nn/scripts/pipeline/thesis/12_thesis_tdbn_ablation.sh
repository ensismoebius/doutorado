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
#       src/experiments/thesis/profiles/pftdbn results/thesis/pftdbn [results/thesis/pfneuron]
#
# When <pfneuron results dir> is supplied (or sibling pfneuron/ exists) and pftd_none_*
# summaries are absent, the none arm is read from pfn_base_*/pfbxn_base_* in pfneuron.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 <pftdbn profiles dir> <pftdbn results dir> [pfneuron results dir]" >&2
  exit 2
fi
PROFILES="$1"
RESULTS="$2"
PFNEURON="${3:-$(dirname "$RESULTS")/pfneuron}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HOME/.venv/bin/python"  # the shared environment: the system Python may have no scipy

rm -f "$RESULTS"/significance_tdbn_*.csv

run() { # prefix base_prefix source text
  local pref="$1" bpref="$2" src="$3" text="$4"
  if ls "$RESULTS/e05_e05_${pref}_none_${src}_${text}_rep"[0-9]"_summary.json" >/dev/null 2>&1; then
    "$PY" "$HERE/thesis_cross_profile_significance.py" \
      --profiles-dir "$PROFILES" --results-dir "$RESULTS" --metric eer \
      --reference "e05_${pref}_none_${src}_${text}" --select "^e05_${pref}_(none|tdbn)_${src}_${text}\$" --pairing corrected \
      --out "$RESULTS/significance_tdbn_${pref}_${src}_${text}.csv" > /dev/null
  else
    "$PY" "$HERE/thesis_cross_profile_significance.py" \
      --profiles-dir "$PROFILES" --profiles-dir "$(dirname "$PROFILES")/pfneuron" \
      --results-dir "$RESULTS" --results-dir "$PFNEURON" --metric eer \
      --reference "e05_${bpref}_${src}_${text}" --select "^(e05_${bpref}_${src}_${text}|e05_${pref}_tdbn_${src}_${text})\$" --pairing corrected \
      --out "$RESULTS/significance_tdbn_${pref}_${src}_${text}.csv" > /dev/null
  fi
  echo "[tdbn-ablation] $pref $src $text"
}

for text in dep indep; do
  for src in voice eegpron eegimag earlypron earlyimag latepron lateimag; do
    run pftd pfn_base "$src" "$text"
  done
  for src in voice eegpron earlypron latepron; do
    run pfbxtd pfbxn_base "$src" "$text"
  done
done
