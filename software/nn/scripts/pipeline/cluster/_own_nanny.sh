#!/usr/bin/env bash
# _own_nanny.sh COMMAND... -- runs a job's command on the compute node's own disk and brings its results back,
# for the clusters that have no job-nanny. It keeps job-nanny's contract (goo-job-nanny-v2, described in the
# job script of the meeting01 grid), so the job scripts are the same everywhere:
#
#   INPUT             one folder of the submit directory; copied to WORK/<its name>
#   OUTPUT            path relative to WORK; copied into the submit directory every WAIT_CHECKPOINT seconds
#                     and once at the end (rsync -a -u: nothing is deleted there)
#   CLUSTER_SCRATCH   WORK is made in it
#
#   submit dir ──INPUT──► WORK (node disk): COMMAND runs here ──OUTPUT──► submit dir
#
# It ends with the command's own exit code. A stop signal (TERM, USR1) does not end it: the job script stops the
# command, and this makes the last copy. If the last copy fails, WORK is kept and named, and it ends with 74.
#
#   bash scripts/pipeline/cluster/_own_nanny.sh --self-test
set -euo pipefail

self_test() {
  local tmp me pid rc=0
  me="$(readlink -f "${BASH_SOURCE[0]}")"
  tmp="$(mktemp -d)"
  mkdir -p "$tmp/submit/.in/results" "$tmp/scratch"
  cat > "$tmp/submit/.in/run.sh" <<'RUN'
cd "$(dirname "$0")"
echo one > results/a
sleep 4
[[ -f "$SEEN" ]] && echo early > results/b
echo two > results/a
exit 7
RUN
  cd "$tmp/submit"
  export INPUT=.in OUTPUT=.in/results WAIT_CHECKPOINT=1 CLUSTER_SCRATCH="$tmp/scratch" SLURM_JOB_ID=1 SEEN="$tmp/submit/results/a"
  bash "$me" bash .in/run.sh 2>/dev/null &
  pid=$!
  sleep 2
  kill -TERM "$pid"   # a stop signal must not lose the last copy
  wait "$pid" || rc=$?
  [[ "$rc" == 7 ]] || { echo "[self-test] FAIL: exit $rc, expected the command's 7" >&2; exit 1; }
  [[ "$(<results/a)" == two ]] || { echo "[self-test] FAIL: the last copy" >&2; exit 1; }
  [[ -f results/b && "$(<results/b)" == early ]] || { echo "[self-test] FAIL: the periodic copy" >&2; exit 1; }
  [[ -z "$(ls -A "$tmp/scratch")" ]] || { echo "[self-test] FAIL: WORK left behind" >&2; exit 1; }
  rm -rf -- "${tmp:?}"
  echo "[self-test] own_nanny: copies, exit code, stop signal and cleaning are right"
}
if [[ "${1:-}" == --self-test ]]; then self_test; exit; fi

for name in INPUT OUTPUT WAIT_CHECKPOINT CLUSTER_SCRATCH SLURM_JOB_ID; do
  [[ -n "${!name:-}" ]] || { echo "own_nanny: $name is not set" >&2; exit 3; }
done
[[ $# -gt 0 ]] || { echo "own_nanny: no command" >&2; exit 3; }
command -v rsync >/dev/null || { echo "own_nanny: rsync is not on this node ($(hostname))" >&2; exit 3; }

SUBMIT="$PWD"
WORK="$(mktemp -d "${CLUSTER_SCRATCH%/}/job-${SLURM_JOB_ID}-XXXXXX")"
trap ':' TERM USR1   # a handler, not '': an ignored signal would be ignored by the command too
copy_back() { [[ ! -e "$WORK/$OUTPUT" ]] || rsync -a -u "$WORK/$OUTPUT" "$SUBMIT/"; }

rsync -a "$INPUT" "$WORK/"
echo "[own_nanny] $(hostname):$WORK" >&2
cd "$WORK"
"$@" &
COMMAND=$!
next=$(( SECONDS + WAIT_CHECKPOINT ))
while kill -0 "$COMMAND" 2>/dev/null; do
  sleep 1 || true   # a signal ends the sleep early
  if (( SECONDS >= next )); then
    copy_back || echo "[own_nanny] $(date '+%F %T') a copy failed; the next one tries again" >&2
    next=$(( SECONDS + WAIT_CHECKPOINT ))
  fi
done
RC=0
wait "$COMMAND" || RC=$?

cd "$SUBMIT"
if ! copy_back; then
  echo "[own_nanny] THE LAST COPY FAILED. The results are in $(hostname):$WORK/$OUTPUT; the command ended with $RC" >&2
  exit 74
fi
rm -rf -- "${WORK:?}"
exit "$RC"
