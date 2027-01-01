#!/usr/bin/env bash
# 11_meeting01_window_gridunesp.sbatch -- the window-length test on GridUnesp with the deployed C++
# binary: the study's full protocol, one array task per (length, dataset, result fold).
# What it asks and what the profiles change: 11_meeting01_window_profiles.py.
#
#   tasks  0- 7  M=128     tasks 8-15  M=512     tasks 25-32  M=64
#          within a length: fsdd folds 2-5, then eegmmidb folds 2-5 (the study's result folds)
#   task  24     M=256 fsdd fold 2, which must reproduce the grid of record
#   tasks 33-72  M=1024, one repetition each: the 5 of fsdd fold 2, then the 5 of fold 3, ...
#   tasks 16-23  refused: they were M=1024 with the 5 repetitions in one job, more than a day
#   tasks 73-108 M=64, 128, 512 x (audiomnist, siena) x folds 0-5 (appended, no renumbering)
#   tasks 109-114 M=64, 128, 512 x (fsdd, eegmmidb) x fold 0 (appended, no renumbering)
#   tasks 115-120 M=64, 128, 512 x (fsdd, eegmmidb) x fold 1 (appended, no renumbering)
#
# A repetition takes nothing from the one before (each starts its own generators from its own seed),
# so it gives the same numbers alone. It leaves its files in results/meeting01_window_parts/<fold>/run<k>/,
# whole or not at all; the job that completes the fold joins the 5 (11_meeting01_window_join.py).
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
LENGTHS=(128 512 1024); EXTRA_LENGTHS=(64); DATASETS=(fsdd eegmmidb); SPLIT_LENGTH=1024; REPEATS=5
REPEAT=0  # 0 = all the repetitions in this job
if (( t == 24 )); then M=256; DS=fsdd; F=2
elif (( t >= 16 && t < 24 )); then
  echo "REFUSED: task $t was M=$SPLIT_LENGTH with every repetition in one job; use tasks 33-72, one repetition each" >&2; exit 1
elif (( t >= 0 && t < 24 )); then
  M="${LENGTHS[t / 8]}"; DS="${DATASETS[t % 8 / 4]}"; F=$(( t % 4 + 2 ))
elif (( t >= 25 && t < 33 )); then
  k=$(( t - 25 ))
  M="${EXTRA_LENGTHS[k / 8]}"; DS="${DATASETS[k % 8 / 4]}"; F=$(( k % 4 + 2 ))
elif (( t >= 33 && t < 33 + 8 * REPEATS )); then
  k=$(( (t - 33) / REPEATS )); REPEAT=$(( (t - 33) % REPEATS + 1 ))
  M="$SPLIT_LENGTH"; DS="${DATASETS[k / 4]}"; F=$(( k % 4 + 2 ))
elif (( t >= 73 && t < 109 )); then
  k=$(( t - 73 ))
  APPEND_LENGTHS=(64 128 512); APPEND_DATASETS=(audiomnist siena)
  M="${APPEND_LENGTHS[k / 12]}"; DS="${APPEND_DATASETS[(k % 12) / 6]}"; F=$(( k % 6 ))
elif (( t >= 109 && t < 115 )); then
  k=$(( t - 109 ))
  APPEND_LENGTHS=(64 128 512)
  M="${APPEND_LENGTHS[k / 2]}"; DS="${DATASETS[k % 2]}"; F=0
elif (( t >= 115 && t < 121 )); then
  k=$(( t - 115 ))
  APPEND_LENGTHS=(64 128 512)
  M="${APPEND_LENGTHS[k / 2]}"; DS="${DATASETS[k % 2]}"; F=1
else echo "REFUSED: task $t is outside 0..120" >&2; exit 1; fi
ROOT="$SLURM_SUBMIT_DIR"
BIN="$ROOT/out/build/max-performance/src/experiments/meeting01/meeting01"
PROFILE="$ROOT/src/experiments/meeting01/profiles/meeting01-window${M}.json"
OUT="$ROOT/results/meeting01_window"
PREFIX="meeting01_window${M}_${DS}_fold${F}"
PART="$ROOT/results/meeting01_window_parts/$PREFIX/run$REPEAT"
[[ -x "$BIN" && -f "$PROFILE" ]] || { echo "REFUSED: $BIN or $PROFILE is missing" >&2; exit 1; }
# (A repetition that already left its part goes on: it only has to see that the fold gets joined.)
if [[ ! -d "$PART" ]] && compgen -G "$OUT/${PREFIX}_*" >/dev/null; then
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
if (( REPEAT > 0 )); then
  trap 'rm -rf -- "${WORK:?}"' EXIT
  echo "$(date '+%F %T') $(hostname) $PREFIX repetition $REPEAT $MEETING01_GIT_COMMIT"
  if [[ ! -d "$PART" ]]; then
    ( cd "$WORK" && "$BIN" --comparative-config "$PROFILE" --dataset "$DS" --cv-fold "$F" --repeat "$REPEAT" --no-tui )
    # Copy under another name, then rename: a job cut in the middle leaves no part, so it can be sent again.
    mkdir -p "${PART%/*}"
    COPY="$(mktemp -d "${PART%/*}/.copying-run$REPEAT-XXXXXX")"
    cp -p -- "$WORK/results/meeting01_window/"* "$COPY/"
    chmod 755 "$COPY"
    mv -T -- "$COPY" "$PART"
  elif grep -qF "\"git_commit\":\"$MEETING01_GIT_COMMIT\"" "$PART/${PREFIX}_events.jsonl"; then
    echo "repetition $REPEAT is there already, from this same program: only joining"
  else
    echo "REFUSED: $PART came from another version of the program; move it aside first" >&2; exit 1
  fi
  joining() { ( cd "$ROOT" && python3 scripts/pipeline/meeting01/11_meeting01_window_join.py "$PREFIX" --if-complete ); }
  # 3 = a repetition is missing. Look once more: two jobs that end together may not see each other's
  # folder at once, because the shared disk shows a new folder to the other machines only after a while.
  code=0; joining || code=$?
  if (( code == 3 )); then code=0; sleep 90; joining || code=$?; fi
  (( code == 0 || code == 3 )) || exit "$code"
  date '+%F %T done'
  exit 0
fi
copy_back() { rsync -a "$WORK/results/meeting01_window/" "$OUT/"; }
( while sleep 1800; do copy_back; done ) & COPIER=$!
trap 'kill "$COPIER" 2>/dev/null || true; copy_back; rm -rf -- "${WORK:?}"' EXIT
echo "$(date '+%F %T') $(hostname) $PREFIX $MEETING01_GIT_COMMIT"
cd "$WORK"
"$BIN" --comparative-config "$PROFILE" --dataset "$DS" --cv-fold "$F" --no-tui
date '+%F %T done'
