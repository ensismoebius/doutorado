#!/usr/bin/env bash
# 11_meeting01_window_gridunesp.sbatch -- the window-length test on GridUnesp with the deployed C++
# binary: the study's full protocol, one array task per (length, dataset, result fold).
# What it asks and what the profiles change: 11_meeting01_window_profiles.py.
#
#   tasks  0- 7  M=128     tasks 8-15  M=512     tasks 16-23  M=1024
#   tasks 25-32  M=64
#          within a length: fsdd folds 2-5, then eegmmidb folds 2-5 (the study's result folds)
#   task  24     M=256 fsdd fold 2, which must reproduce the grid of record
#
# Submit from ~/software/nn. The binary's libraries load from this tree: no redeploy while it runs.
# A task works in the node's /tmp; results are copied home every 30 min and at the end.
#SBATCH --job-name=meeting01-loso-window
#SBATCH --partition=short
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=window_logs/%A_%a.out
set -euo pipefail
t="$SLURM_ARRAY_TASK_ID"
LENGTHS=(128 512 1024); EXTRA_LENGTHS=(64); DATASETS=(fsdd eegmmidb)
if (( t == 24 )); then M=256; DS=fsdd; F=2
elif (( t >= 0 && t < 24 )); then
  M="${LENGTHS[t / 8]}"; DS="${DATASETS[t % 8 / 4]}"; F=$(( t % 4 + 2 ))
elif (( t >= 25 && t < 33 )); then
  k=$(( t - 25 ))
  M="${EXTRA_LENGTHS[k / 8]}"; DS="${DATASETS[k % 8 / 4]}"; F=$(( k % 4 + 2 ))
else echo "REFUSED: task $t is outside 0..32" >&2; exit 1; fi
ROOT="$SLURM_SUBMIT_DIR"
BIN="$ROOT/out/build/max-performance/src/experiments/meeting01/meeting01"
PROFILE="$ROOT/src/experiments/meeting01/profiles/meeting01-window${M}.json"
OUT="$ROOT/results/meeting01_window"
PREFIX="meeting01_window${M}_${DS}_fold${F}"
[[ -x "$BIN" && -f "$PROFILE" ]] || { echo "REFUSED: $BIN or $PROFILE is missing" >&2; exit 1; }
if compgen -G "$OUT/${PREFIX}_*" >/dev/null; then
  echo "REFUSED: $OUT already holds files of $PREFIX; move them aside first" >&2; exit 1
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
WORK="$(mktemp -d "${CLUSTER_SCRATCH%/}/window-${SLURM_JOB_ID}-XXXXXX")"
mkdir -p "$WORK/results/meeting01_window" "$OUT"
copy_back() { rsync -a "$WORK/results/meeting01_window/" "$OUT/"; }
( while sleep 1800; do copy_back; done ) & COPIER=$!
trap 'kill "$COPIER" 2>/dev/null || true; copy_back; rm -rf -- "${WORK:?}"' EXIT
echo "$(date '+%F %T') $(hostname) $PREFIX $MEETING01_GIT_COMMIT"
cd "$WORK"
"$BIN" --comparative-config "$PROFILE" --dataset "$DS" --cv-fold "$F" --no-tui
date '+%F %T done'
