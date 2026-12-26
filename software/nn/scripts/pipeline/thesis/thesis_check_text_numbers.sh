#!/usr/bin/env bash
# thesis_check_text_numbers.sh -- rebuilds the numbers the thesis prints (\tn{key}) from the committed
# results and checks every prose statement that depends on them. Trains nothing; takes seconds.
#
# It rewrites tables/thesis_numbers.tex: `git diff` on that file shows whether a printed number moved.
# The full rebuild (tables, significance, figures) is thesis_rebuild_from_results.sh.
#
# Usage, from anywhere: thesis_check_text_numbers.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
PY="$HOME/.venv/bin/python"
PROF=src/experiments/thesis/profiles
RES=results/thesis
TABLES=../../documentation/00-thesis/monography/tables
T=scripts/pipeline/thesis
"$PY" $T/thesis_build_text_numbers.py \
  --phase00-profiles $PROF/phase00 --phase00-results $RES/phase00 \
  --phase01-profiles $PROF/phase01 --phase01-results $RES/phase01 \
  --biomex-profiles $PROF/biomex --biomex-results $RES/biomex \
  --perfold-profiles $PROF/perfold --perfold-results $RES/perfold \
  --pfbiomex-profiles $PROF/pfbiomex --pfbiomex-results $RES/pfbiomex \
  --ae-input-reference $RES/ae_input_reference.csv --base-facts $RES/base_facts.csv \
  --dysphonia-calibration $RES/dysphonia_calibration/calibration.json \
  --identity-pilot $RES/pilot/pilot_verdict.json \
  --identity-margin $RES/identity_margin/identity_margin_verdict.json \
  --world-analysis $RES/world_analysis \
  --profiles-manifest $PROF/profiles.manifest \
  --eeg-band-power $RES/eeg_band_power.csv \
  --level-profiles $PROF --level-results $RES \
  --eeg-level-effect $RES/eeg_level_effect.csv \
  --snn-lr-ablation $RES/ablation_snn_lr_scale/results.csv --tdbn-report $RES/pftdbn_report \
  --surrogates src/experiments/thesis/lib/include/ThesisSurrogate.hpp \
  --response-time $RES/response_time/response_time.json \
  --prelim-summary results/meeting01_prevalidation/prevalidation_summary.csv \
  --prelim-profile src/experiments/meeting01/profiles/meeting01-prevalidation.json \
  --prelim-significance ../../documentation/07-articlesProduced/meeting01/data/meeting01_loso_significance.json \
  --prelim-overview ../../documentation/07-articlesProduced/meeting01/data/paper_loso_overview.csv \
  --prelim-config ../../documentation/07-articlesProduced/meeting01/data/paper_config.tex \
  --out $TABLES/thesis_numbers.tex
