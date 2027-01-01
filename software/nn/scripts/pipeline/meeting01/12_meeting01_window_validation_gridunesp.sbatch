#!/usr/bin/env bash
# 12_meeting01_window_validation_gridunesp.sbatch -- measures the validation error of each finished
# fold's selected SNN-AE and its ann-ae control, for the window-length choice (12_meeting01_window_choice.py).
#
# What it measures: for each finished (length, dataset, fold), retrains the fold's SNN-AE winner and
# its ann-ae control on the training people only and scores them on the validation people
# (--validate-selected). NO test error is read or written.
#
#   tasks  0- 7  M=64      tasks  8-15  M=128     tasks 16-23  M=256
#   tasks 24-31  M=512     tasks 32-39  M=1024
#          within a length: fsdd folds 2-5, then eegmmidb folds 2-5
#   tasks 40-87  M=64, 128, 256, 512 x (audiomnist, siena) x folds 0-5 (appended, no renumbering)
#   tasks 88-95  M=64, 128, 256, 512 x (fsdd, eegmmidb) x fold 0 (appended, no renumbering)
#   tasks 96-103 M=64, 128, 256, 512 x (fsdd, eegmmidb) x fold 1 (appended, no renumbering)
#
# Profile: meeting01-window<M>.json (results/meeting01_window), except M=256 which uses
# meeting01-loso.json (results/meeting01). Runs from $SLURM_SUBMIT_DIR so it reads the finished
# fold's manifests in place; writes to a temp directory in CLUSTER_SCRATCH and moves the single
# JSON into results/meeting01_window/validation/ only at the end.
#SBATCH --job-name=meeting01-loso-windowval
#SBATCH --partition=short
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=windowval_logs/%A_%a.out
set -euo pipefail
t="$SLURM_ARRAY_TASK_ID"
LENGTHS=(64 128 256 512 1024); DATASETS=(fsdd eegmmidb); FOLDS=(2 3 4 5)
TOTAL=$(( ${#LENGTHS[@]} * ${#DATASETS[@]} * ${#FOLDS[@]} ))
if (( t >= 0 && t < TOTAL )); then
  per_len=$(( ${#DATASETS[@]} * ${#FOLDS[@]} ))
  per_ds=${#FOLDS[@]}
  M="${LENGTHS[t / per_len]}"; DS="${DATASETS[t % per_len / per_ds]}"; F="${FOLDS[t % per_ds]}"
elif (( t >= 40 && t < 88 )); then
  k=$(( t - 40 ))
  APPEND_LENGTHS=(64 128 256 512); APPEND_DATASETS=(audiomnist siena)
  M="${APPEND_LENGTHS[k / 12]}"; DS="${APPEND_DATASETS[(k % 12) / 6]}"; F=$(( k % 6 ))
elif (( t >= 88 && t < 96 )); then
  k=$(( t - 88 ))
  APPEND_LENGTHS=(64 128 256 512)
  M="${APPEND_LENGTHS[k / 2]}"; DS="${DATASETS[k % 2]}"; F=0
elif (( t >= 96 && t < 104 )); then
  k=$(( t - 96 ))
  APPEND_LENGTHS=(64 128 256 512)
  M="${APPEND_LENGTHS[k / 2]}"; DS="${DATASETS[k % 2]}"; F=1
else
  echo "REFUSED: task $t is outside 0..103; submit with --array=0-103" >&2
  exit 1
fi

ROOT="$SLURM_SUBMIT_DIR"
BIN="$ROOT/out/build/max-performance/src/experiments/meeting01/meeting01"
if (( M == 256 )); then
  TAG="meeting01_loso"
  PROFILE="$ROOT/src/experiments/meeting01/profiles/meeting01-loso.json"
  RUN_DIR="$ROOT/results/meeting01"
else
  TAG="meeting01_window${M}"
  PROFILE="$ROOT/src/experiments/meeting01/profiles/meeting01-window${M}.json"
  RUN_DIR="$ROOT/results/meeting01_window"
fi
PREFIX="${TAG}_${DS}_fold${F}"
OUT="$ROOT/results/meeting01_window/validation"
SCORE="$OUT/${PREFIX}_validation_scores.json"

if [[ ! -x "$BIN" || ! -f "$PROFILE" ]]; then
  echo "REFUSED: $BIN or $PROFILE is missing; deploy/build the meeting01 binary and generate the profiles first" >&2
  exit 1
fi
FINISHED="$RUN_DIR/${PREFIX}_comparative_metrics.csv"
# Repetitions that ran as separate jobs: the last of them joined the fold, or it is done here.
if [[ ! -f "$FINISHED" && -d "$ROOT/results/meeting01_window_parts/$PREFIX" ]]; then
  ( cd "$ROOT" && python3 scripts/pipeline/meeting01/11_meeting01_window_join.py "$PREFIX" ) || exit 1
fi
if [[ ! -f "$FINISHED" ]]; then
  echo "REFUSED: fold $PREFIX did not finish ($FINISHED is missing); run it to the end first" >&2
  exit 1
fi
if [[ -e "$SCORE" ]]; then
  echo "REFUSED: $SCORE already exists; move it aside before measuring $PREFIX again" >&2
  exit 1
fi

# Which cluster this is, its toolchain, and who copies the files (cluster_nanny): scripts/pipeline/cluster/.
source scripts/pipeline/cluster/_cluster.sh
cluster_load CLUSTER.env
cluster_job_environment
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# shellcheck source=./_provenance.sh
source "$ROOT/scripts/pipeline/meeting01/_provenance.sh"
provenance_check_binary_is_current "$ROOT" max-performance
MEETING01_GIT_COMMIT="$(provenance_label "$ROOT/out/build/max-performance/SOURCE_REVISION.built")"
export MEETING01_GIT_COMMIT

WORK="$(mktemp -d "${CLUSTER_SCRATCH%/}/windowval-${SLURM_JOB_ID}-XXXXXX")"
trap 'rm -rf -- "${WORK:?}"' EXIT
mkdir -p "$OUT"
echo "$(date '+%F %T') $(hostname) $PREFIX $MEETING01_GIT_COMMIT"
cd "$ROOT"
"$BIN" --comparative-config "$PROFILE" --dataset "$DS" --cv-fold "$F" --no-tui --validate-selected "$WORK"
shopt -s nullglob
jsons=("$WORK"/*.json)
shopt -u nullglob
if (( ${#jsons[@]} != 1 )); then
  echo "REFUSED: expected exactly 1 JSON in $WORK for $PREFIX, found ${#jsons[@]}; nothing moved to $OUT" >&2
  exit 1
fi
# The two folders are on different disks: copy first, then rename, so a cut copy never looks like a score.
cp -- "${jsons[0]}" "$SCORE.partial"
mv -- "$SCORE.partial" "$SCORE"
date '+%F %T done'
