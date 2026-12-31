#!/bin/bash
# thesis_gridunesp.sbatch -- one phase of the thesis experiment (Experiment05) on GridUnesp, as a
# job array under job-nanny. The binary must already be BUILT and stamped on the cluster:
# scripts/pipeline/meeting01/gridunesp_deploy.sh does both (its default targets include thesis)
# and sends database.sqlite (and biomex.sqlite, when it exists) into ~/Documentos/academico/UNESP/doutorado/databases
# on the cluster, the profiles' dataset.root.
#
# Usage (from ~/software/nn on GridUnesp, after the deploy):
#   THESIS_PHASE=phase00 sbatch --array=0-63 scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=p00lvl  sbatch --array=0-199 scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=p00lvle sbatch --array=0-59  scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=p00frm  sbatch --array=0-99  scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=phase01 sbatch --array=0-141 scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=biomex  sbatch --array=0-47  scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=world   sbatch --array=0-149 scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   THESIS_PHASE=bxworld sbatch --array=0-89  scripts/pipeline/thesis/thesis_gridunesp.sbatch
#   (WORLD phases: one whole profile per task; see below)
# The per-fold protocol (.wiki/Experiments/Thesis-Per-Fold-Protocol.md), same rules:
#   THESIS_PHASE=perfold   (100 profiles x 3 repetitions)   THESIS_PHASE=pfbiomex (48 x 3)
#   THESIS_PHASE=pfworld   (150 whole profiles)             THESIS_PHASE=pfbxworld (90 x 3)
#   THESIS_PHASE=pftdbn    (44 profiles x 3: the tdBN ablation, 00_thesis_generate_profiles.py)
#   THESIS_PHASE=pfneuron  (220 profiles x 3 = 660 units: the neuron and embedding ablations,
#   Thesis-Per-Fold-Protocol.md section 8). The longest are the BIOMEX-DB units with T = 32
#   (pfbxn_t32_*): 17.6 to 21.2 h (24 units, 2026-12-27), within the one-day limit below.
#   THESIS_PHASE=p00neuron (126 profiles: the SNN-AE half of those ablations) --array=0-13
#   THESIS_PHASE=p00depth (108 profiles: the autoencoders with 3 to 6 encoder layers, whole base) --array=0-5
#   THESIS_PHASE=pfae   (10 profiles x 3: in each fold, the 81 autoencoders and the other extractors ranked) --array=0-29
#   When the system is near Slurm's MaxJobCount a large array is refused whole: submit small groups
#   with THESIS_UNITS instead (below); the markers are the same.
#   arrays: perfold --array=0-99, pfbiomex 0-47, pftdbn 0-131, pfworld 0-149, pfbxworld 0-269 (one unit per
#   task: a pfbxworld unit redoes its profile's WORLD resynthesis, mean 11.3 h / max 13.9 h on
#   job 5345820 (2026-11-26), so three in a row would pass the one-day limit)
# (pfbxworld is split by repetition: a whole BIOMEX-DB WORLD profile takes ~43 h, measured
# 2026-11-18 on jobs 5330058 and 5330064, beyond the day of the partition.)
# Their units READ the handcrafted candidates from the feature cache and refuse a miss: run
# scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch first, with the same deploy
# (FeatureDiskCache.hpp; the cache is keyed by this deploy's revision).
# Only some units (a timed debug run, before the whole phase): THESIS_UNITS lists them by
# name, comma-separated, and the array then spans exactly those (the mapping is the same rule
# over the filtered list). Each is a real unit -- same marker -- so a later run of the whole
# phase skips it instead of running it again:
#   THESIS_PHASE=perfold THESIS_UNITS=pf01_dsnn_voice_dep.rep0,pf01_ann_voice_dep.rep0 \
#     sbatch --array=0-1 scripts/pipeline/thesis/thesis_gridunesp.sbatch
# (one 1-CPU process at a time per task: see --cpus-per-task below for why not threads)
#   scancel --batch --signal=USR1 <jobid>_<task>   # stop a task early; its results come home
#
# ── The unit of work: a profile in Phase 00, a (profile, repetition) in Phase 01 ───────────────
# The program is fastest on ONE thread, so more CPUs help only as more processes, and the work
# has to be cut into independent pieces. The repetitions of a profile are such pieces: each is a
# whole training with its own seed. `thesis --config P --repeat k` runs repetition k exactly as
# the full run would (seed, e05_<tag>_rep<k>_* names; ThesisCli.hpp), so:
#
#   phase01  142 profiles x 3 repetitions = 426 units -> --array=0-141, 3 units per task
#            (00_thesis_generate_profiles.py: grid 56, controls 28, dysphonia 40, extractor
#            comparison 18)
#   biomex    48 profiles x 3 repetitions = 144 units -> --array=0-47, 3 units per task
#            (the BIOMEX-DB replication: 24 grid + controls, 24 dysphonia; <databases>/biomex.sqlite,
#            read directly, no decoded cache)
#   world    150 units, one per WHOLE profile          -> --array=0-149, 1 unit per task
#            (the WORLD grid on Coretto: 5 voice-reading sources x 2 scopes x (control + 14
#            calibrated levels); proposal section 4.5)
#   bxworld   90 units, one per WHOLE profile          -> --array=0-89, 1 unit per task
#            (the same grid on BIOMEX-DB: voice, earlypron, latepron)
#            Not split by repetition: thesis.cpp extracts the clean features, resynthesizes
#            every voice with WORLD and extracts again ONCE, before the repetition loop, and that
#            is most of the time (measured 2026-11-16: 8501 s at one thread for the Coretto
#            voice, 1974 utterances, without any training). Split, each repetition would redo it.
#            BIOMEX-DB has ~3x the utterances, so one profile per task stays under the day.
#   phase00  275 units, one per profile               -> --array=0-63, ~4-5 units per task
#   p00lvl   920 units, one per profile               -> --array=0-199, ~4-5 units per task
#            (the DTWPT level sweep: every handcrafted Phase 00 configuration at levels 3-6)
#   p00lvle  276 units, one per profile               -> --array=0-59, ~4-5 units per task
#            (the EEG alone at levels 1, 2 and 3; level 3 bridges the two deploys)
#   p00frm   414 units, one per profile               -> --array=0-99, ~4 units per task
#            (the frame test: the 138 handcrafted voice configurations as the whole window,
#            as frames, and as frames + deltas; the whole-window arm reproduces Phase 00)
#
# Phase 00 keeps whole profiles: a handcrafted profile extracts its features ONCE for all
# repetitions (they do not depend on the seed), and split it would extract them three times; its
# slowest profile took 230 s at one thread (array 5323006). Finer than a repetition -- one process
# per outer fold -- would need a step that merges fold results into a summary, which the program
# does in memory today; not worth it for units that already take minutes.
#
# Units are interleaved over the tasks: task t of N runs units t, t+N, t+2N, ... of the sorted
# list, in a row. Every unit first loads the decoded dataset of its EEG condition
# (<databases>/database.sqlite.pronounced.e05dscache or ...imagined-<seed>.e05dscache,
# 1.6 GB each) from /home; units that run in a row on one node read it from the page cache.
#
#   sorted phase00 units  p00_ae_ann_base_eegimag  p00_ae_ann_base_eegpron  ...  p00_pca_k8_voice
#   position              0                        1                        ...  274
#   task (N = 64)         0                        1                        ...  274 % 64 = 18
#
# The array must be 0..N-1 with nothing left out (checked): the mapping is a function of N, so a
# partial resubmission (--array=3,7) would hand task 3 another task's units. Resubmit the whole
# array instead -- a task whose units are all done exits in seconds.
#
# ── Done markers, and why a marker carries the code revision ─────────────────────────────────
# A unit is done when the binary exited 0 AND every file its repetition(s) must write exists;
# then results/thesis/<phase>/.done/<unit>.done is written (<unit> = <profile> in Phase 00,
# <profile>.rep<k> in Phase 01), holding the deploy's revision label (commit/tree hash, see
# scripts/pipeline/meeting01/_provenance.sh) and the thread count. A resubmitted task skips its
# units that are done. A marker of ANOTHER label anywhere in that directory refuses the task: the
# phase would otherwise mix results of two binaries -- what happened to the July run, whose
# Phase 01 numbers came from code later found defective -- and nothing downstream could tell
# them apart. Move the old directory aside to run a new revision.
#
# ── Failures are not skipped ─────────────────────────────────────────────────────────────────
# A unit that fails (non-zero exit, or an expected file missing afterwards) stops its task at once:
# the task exits non-zero, results/thesis/<phase>/.failed/<unit>.failed holds the exit code and
# the log path, and the remaining units of that task do not run. Nothing is retried, nothing
# is passed over. Fix the cause, redeploy if the code changed (then move the phase aside: see
# above), and resubmit the array.
#
# ── Going on after a stop ────────────────────────────────────────────────────────────────────
# In the phases that choose inside each fold (perfold, pf*), a finished outer fold is saved in
# results/thesis/<phase>/.folds/<run_tag>/ as soon as it ends (FoldCheckpoint.hpp) and comes home
# with the other results. A unit stopped by the time limit goes on from the next fold when it is
# submitted again: nothing to ask for, and the numbers are those of a run that was never stopped.
# At most one fold is lost. Folds of another revision or of a changed profile are refused by the
# program, which names the folder to delete. A finished unit's folder is removed.
#
# After all tasks are done, bring the phase home and post-process it locally (the .wiki page
# Experiments/Thesis.md, "Running on GridUnesp").
#
#SBATCH --job-name=thesis-run
#SBATCH --partition=short
#SBATCH --time=1-00:00:00
# USR1 to this shell 15 min before the limit, for the same reason as the meeting01 sbatch: Slurm
# signals only this shell, and its children only get the SIGKILL (see that file's comment).
#SBATCH --signal=B:USR1@900
# ONE CPU, and the parallelism comes from the array instead. Measured on node019, 2026-11-12
# (job 5322998: one Phase 01 profile at 1/2/4 threads, 1 and 3 epochs, the slope being the cost of
# an epoch without loading and extraction):
#
#   p01_dsnn_voice_dep_flat_raw    per epoch  1 thread 2 s    2 threads 2.5 s   4 threads 53 s
#   p01_dsnn_eeg_dep_nested_raw    per epoch  1 thread 10.5 s                   4 threads 14.5 s
#
# The threads split each small multiply (xtensor's OpenMP, OpenBLAS) and pay more in coordination
# than they save -- meeting01's finding (.wiki/Guides/GridUnesp-Deployment.md, "Threads"). Phase 00
# at 4 threads showed it too: the 64-wide "base" autoencoders took minutes per repeat where the
# 32-wide ones took seconds. And the thread count CHANGES THE RESULT: the same profile gave EER
# 0.4176 / 0.4083 / 0.4201 at 1 / 2 / 4 threads after 3 epochs (summation order). So it is part of
# the run's identity: the .done marker records it, and one phase never mixes two thread counts.
#SBATCH --cpus-per-task=1
# The decoded dataset alone is 1.6 GB in memory; the voice SNN-AE profiles peaked at ~4.4 GB RSS
# locally. Out of memory is a loud failure (the task is killed and has no marker).
# 16G since 2026-11-23: pfbiomex's degraded-voice fusions (pfbx01_dysph_earlypron_*, BIOMEX-DB has
# ~3x the utterances of Coretto) were killed at 8G (job 5335100, exit 137, 24 tasks) and peaked
# at 9.3 GB when rerun with 16G (job 5338456, sacct MaxRSS). The BIOMEX-DB WORLD phase
# (pfbxworld) has the same shape. The phases run before this (perfold, pfbiomex's other units)
# fit in 8G; the limit is not a measure of what each needs.
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=thesis_run_%A_%a.out
#SBATCH --error=thesis_run_%A_%a.err

set -euo pipefail

# ── Stop handler (same mechanism as 01_meeting01_run_loso_gridunesp.sbatch) ─────────────────────
STOPPED=0
NANNY_PID=""
stop_run() {
  STOPPED=1
  [[ -n "$NANNY_PID" ]] || return 0
  echo "[thesis-grid] $(date '+%F %T') stop signal: ending the run; job-nanny copies the results back" >&2
  local pgid="" _
  for _ in {1..30}; do
    if [[ -s "$RUN_PGID_FILE" ]]; then pgid="$(<"$RUN_PGID_FILE")"; break; fi
    sleep 1
  done
  if [[ -z "$pgid" ]]; then
    echo "[thesis-grid] no run process group recorded in $RUN_PGID_FILE -- cannot stop the run" >&2
    return 0
  fi
  kill -TERM -- "-$pgid" 2>/dev/null || true
}
trap stop_run USR1 TERM

refuse() { echo "REFUSED: $*" >&2; exit 1; }

# Which cluster this is, its toolchain, and who copies the files (cluster_nanny): scripts/pipeline/cluster/.
source scripts/pipeline/cluster/_cluster.sh
cluster_load CLUSTER.env
cluster_job_environment

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ── What this task runs ───────────────────────────────────────────────────────────────────────
PHASE="${THESIS_PHASE:-}"
ALL_PHASES="phase00|p00lvl|p00lvle|p00frm|p00neuron|p00depth|phase01|biomex|world|bxworld|perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfworld|pfbxworld|pfext"
case "$PHASE" in
  phase00|p00lvl|p00lvle|p00frm|p00neuron|p00depth|phase01|biomex|world|bxworld|perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfworld|pfbxworld|pfext) ;;
  *) refuse "THESIS_PHASE must be one of: ${ALL_PHASES//|/, } (got '${PHASE}'): THESIS_PHASE=phase00 sbatch --array=0-63 $0" ;;
esac
[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] ||
  refuse "submit as an array (sbatch --array=0-<N-1> ...); see the header of this file"
(( SLURM_ARRAY_TASK_MIN == 0 && SLURM_ARRAY_TASK_COUNT == SLURM_ARRAY_TASK_MAX + 1 )) ||
  refuse "the array must be 0..N-1 with no gaps (got min ${SLURM_ARRAY_TASK_MIN}, max" \
         "${SLURM_ARRAY_TASK_MAX}, count ${SLURM_ARRAY_TASK_COUNT}): the profile-to-task mapping" \
         "depends on N. Resubmit the whole array; finished tasks exit in seconds."
NTASKS="$SLURM_ARRAY_TASK_COUNT"
TASK="$SLURM_ARRAY_TASK_ID"

BUILD_DIR="out/build/max-performance"
BIN="${BUILD_DIR}/src/experiments/thesis/thesis"
for f in SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" "$BIN"; do
  [[ -e "$f" ]] || refuse "$PWD/$f is missing -- this tree is not deployed and built for thesis." \
                          "Run scripts/pipeline/meeting01/gridunesp_deploy.sh on your machine first."
done
cmp -s SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" ||
  refuse "the thesis binary was not built from the sources now on disk (SOURCE_REVISION differs" \
         "from ${BUILD_DIR}/SOURCE_REVISION.thesis.built): a deploy synced and then did not build" \
         "it. Rerun gridunesp_deploy.sh."
source scripts/pipeline/meeting01/_provenance.sh
# The label a .done marker carries: the code AND the thread count, which changes the numbers
# (see the --cpus-per-task comment above).
REVISION="$(provenance_label SOURCE_REVISION) threads=${OMP_NUM_THREADS}"

# The per-fold phases read the handcrafted candidates from the feature cache the warm step
# wrote under this deploy's revision, and refuse a miss (FeatureDiskCache.hpp). The thread
# count is not part of that key: a handcrafted vector is computed from its own sample alone.
case "$PHASE" in
  perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfworld|pfbxworld|pfext)
    export THESIS_FEATURE_CACHE="$PWD/results/thesis/feature_cache"
    export THESIS_FEATURE_CACHE_REVISION="$(provenance_label SOURCE_REVISION)"
    export THESIS_FEATURE_CACHE_MODE=read
    [[ -d "$THESIS_FEATURE_CACHE" ]] ||
      refuse "$THESIS_FEATURE_CACHE does not exist: run" \
             "scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch first (see its header)" ;;
esac

# The phases whose finished folds are saved (the header, "Going on after a stop"). The path is
# relative: the program reads it from the job's own working copy, like its results.
case "$PHASE" in
  perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfworld|pfbxworld|pfext)
    export THESIS_FOLD_CHECKPOINT="results/thesis/${PHASE}/.folds"
    export THESIS_FOLD_CHECKPOINT_REVISION="$REVISION" ;;
esac

# Degraded-voice waveform cache (Part 14f/14i): filled once by thesis_warm_degraded_cache.sbatch
# (phase "warmdegraded"). Scoring phases only read; a missing or corrupt file stops the task.
# Exported for fixed (phase01|biomex|world|bxworld) and per-fold (perfold|pfbiomex|pfworld|pfbxworld)
# because all 8 phases share the exact same 38 degraded-voice sets; non-degrading units ignore it.
case "$PHASE" in
  phase01|biomex|world|bxworld|perfold|pfbiomex|pfworld|pfbxworld|pfext)
    export THESIS_DEGRADED_CACHE="$PWD/results/thesis/degraded_cache"
    export THESIS_DEGRADED_CACHE_REVISION="$(provenance_label SOURCE_REVISION)"
    export THESIS_DEGRADED_CACHE_MODE=read
    [[ -d "$THESIS_DEGRADED_CACHE" ]] ||
      refuse "$THESIS_DEGRADED_CACHE does not exist: run" \
             "scripts/pipeline/thesis/thesis_warm_degraded_cache.sbatch first (phase warmdegraded)" ;;
esac

PROFILE_DIR="src/experiments/thesis/profiles/${PHASE}"
mapfile -t ALL_PROFILES < <(find "$PROFILE_DIR" -maxdepth 1 -name '*.json' | sort)
(( ${#ALL_PROFILES[@]} > 0 )) || refuse "no profiles in $PWD/$PROFILE_DIR"

# The units (see the header): one line each, "<profile path><TAB><repetition, or - for all>".
case "$PHASE" in
  phase00|p00lvl|p00lvle|p00frm|p00neuron|p00depth|world|bxworld|pfworld) SPLIT_REPEATS=0 ;;
  phase01|biomex|perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfbxworld|pfext) SPLIT_REPEATS=1 ;;
esac
if [[ "$PHASE" == "pfext" ]]; then
  POOL_CHOICES="${THESIS_POOL_CHOICES:-results/thesis/pfext/fold_choices.json}"
else
  POOL_CHOICES="${THESIS_POOL_CHOICES:-results/thesis/pool_choice/fold_choices.json}"
fi
UNITS_FILE="$(mktemp)"
# Through a file, not `mapfile < <(python3 ...)`: a process substitution's exit status is lost,
# and a profile the listing refuses would silently drop its units.
python3 scripts/pipeline/thesis/thesis_pool_units.py list "$PHASE" "$PROFILE_DIR" "$SPLIT_REPEATS" > "$UNITS_FILE" ||
  { rm -f "$UNITS_FILE"; refuse "could not list the units of $PWD/$PROFILE_DIR (above)"; }
mapfile -t RAW_UNITS < "$UNITS_FILE"
rm -f "$UNITS_FILE"
ALL_UNITS=()
declare -A UNIT_KIND=()
for ru in "${RAW_UNITS[@]}"; do
  IFS=$'\t' read -r up ur uid uk <<< "$ru"
  UNIT_KIND["$uid"]="$uk"
  ALL_UNITS+=("${up}"$'\t'"${ur}")
done
# A unit's name in markers and logs: <profile stem>, or <profile stem>.rep<k>.
unit_id() {
  local stem
  stem="$(basename "$1" .json)"
  if [[ "$2" == "-" ]]; then echo "$stem"; else echo "${stem}.rep$2"; fi
}
# The run tags of a unit, one line each: the names its saved folds and its models have.
unit_tags() {
  python3 - "$1" "$2" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))["experiment"]
reps = range(e["repeats"]) if sys.argv[2] == "-" else [int(sys.argv[2])]
print("\n".join([e["run_tag"]] if e["repeats"] == 1 else [f"{e['run_tag']}_rep{k}" for k in reps]))
PY
}
# THESIS_UNITS (see the header): keep exactly the units it names; a name that is not a unit of
# this phase is refused, not passed over.
if [[ -n "${THESIS_UNITS:-}" ]]; then
  IFS=',' read -r -a WANTED <<< "$THESIS_UNITS"
  KEPT=()
  for w in "${WANTED[@]}"; do
    found=""
    for u in "${ALL_UNITS[@]}"; do
      IFS=$'\t' read -r unit_profile unit_rep <<< "$u"
      [[ "$(unit_id "$unit_profile" "$unit_rep")" == "$w" ]] && { found="$u"; break; }
    done
    [[ -n "$found" ]] || refuse "THESIS_UNITS names '$w', which is not a unit of $PHASE"
    KEPT+=("$found")
  done
  ALL_UNITS=("${KEPT[@]}")
fi
(( NTASKS <= ${#ALL_UNITS[@]} )) ||
  refuse "$NTASKS tasks for ${#ALL_UNITS[@]} units: some tasks would have nothing to run"

RES="results/thesis/${PHASE}"
DONE_DIR="${RES}/.done"
FAILED_DIR="${RES}/.failed"

# A marker of another revision anywhere in the phase: refuse (see the header).
if [[ -d "$DONE_DIR" ]]; then
  while IFS= read -r -d '' marker; do
    if [[ "$(<"$marker")" != "$REVISION" ]]; then
      refuse "$PWD/$marker was made by '$(<"$marker")'; this task is '$REVISION'. One" \
             "phase directory must not mix two binaries' or two thread counts' results: move $PWD/$RES aside" \
             "(mv $RES ${RES}_$(date +%Y%m%d)) and resubmit the whole array."
    fi
  done < <(find "$DONE_DIR" -type f -name '*.done' -print0)   # -type f: ".done" itself matches
fi

MINE=()
for (( i = TASK; i < ${#ALL_UNITS[@]}; i += NTASKS )); do
  IFS=$'\t' read -r unit_profile unit_rep <<< "${ALL_UNITS[$i]}"
  [[ -f "${DONE_DIR}/$(unit_id "$unit_profile" "$unit_rep").done" ]] && continue
  MINE+=("${ALL_UNITS[$i]}")
done
echo "[thesis-grid] ${PHASE} task ${TASK}/${NTASKS}, revision ${REVISION}:" \
     "${#MINE[@]} unit(s) to run"
(( ${#MINE[@]} > 0 )) || { echo "[thesis-grid] every unit of this task is done"; exit 0; }
# A failure marker of one of MY units is from an earlier attempt of this task: this attempt
# reruns that unit, so it no longer describes the state.
for u in "${MINE[@]}"; do
  IFS=$'\t' read -r unit_profile unit_rep <<< "$u"
  rm -f "${FAILED_DIR}/$(unit_id "$unit_profile" "$unit_rep").failed"
done

# ── Stage (INPUT for job-nanny): exactly what run.sh reads, in the same layout ────────────────
# The dataset is NOT staged: the profiles read <databases>/database.sqlite (+ its cache) from /home, once
# per profile, from the node's page cache after the first (see the header). The binary loads this
# project's shared libraries from the build tree on /home (RPATH), which is why the deploy refuses
# while a thesis-run job is RUNNING.
STAGE=".job-input-${SLURM_JOB_ID}"
RUN_PGID_FILE="/tmp/thesis-run-${SLURM_JOB_ID}.pgid"
trap 'rm -rf -- "$STAGE" "$RUN_PGID_FILE"' EXIT
mkdir -p "$STAGE/${PROFILE_DIR}" "$STAGE/${BUILD_DIR}/src/experiments/thesis" \
         "$STAGE/${DONE_DIR}" "$STAGE/${FAILED_DIR}" "$STAGE/${RES}/logs"
cp -a SOURCE_REVISION "$STAGE/"
cp -a "$BIN" "$STAGE/${BIN}"
for u in "${MINE[@]}"; do cp -a "${u%%$'\t'*}" "$STAGE/${PROFILE_DIR}/"; done
for u in "${MINE[@]}"; do
  IFS=$'\t' read -r unit_profile unit_rep <<< "$u"
  uid="$(unit_id "$unit_profile" "$unit_rep")"
  uk="${UNIT_KIND[$uid]:-}"
  [[ "$uk" == "train" || "$uk" == "score" ]] || refuse "unit $uid has kind '$uk': neither train nor score"
  printf '%s\t%s\t%s\n' "$unit_profile" "$unit_rep" "$uk" >> "$STAGE/units.txt"
  if [[ "$uk" == "score" ]]; then
    # The networks of this unit, chosen and trained before: checked here, before the job starts. Through a file, not
    # `mapfile < <(...)`, whose exit status is lost: a refusal must stop the task, never let it train.
    MODELS_FILE="$(mktemp)"
    python3 scripts/pipeline/thesis/thesis_pool_units.py slice "$unit_profile" "$unit_rep" "$POOL_CHOICES" \
      "$STAGE/choices/${uid}.json" > "$MODELS_FILE" || { rm -f "$MODELS_FILE"; refuse "score unit $uid: see the reason above"; }
    while IFS= read -r mp; do
      mkdir -p "$STAGE/$(dirname "$mp")"
      cp -a "$mp" "$STAGE/$mp"
    done < "$MODELS_FILE"
    rm -f "$MODELS_FILE"
  fi
done
# The folds that an earlier attempt of these units finished, with the models they belong to.
if [[ -n "${THESIS_FOLD_CHECKPOINT:-}" ]]; then
  mkdir -p "$STAGE/${THESIS_FOLD_CHECKPOINT}" "$STAGE/${RES}/models"
  for u in "${MINE[@]}"; do
    IFS=$'\t' read -r unit_profile unit_rep <<< "$u"
    tags="$(unit_tags "$unit_profile" "$unit_rep")"
    while IFS= read -r tag; do
      [[ -d "${THESIS_FOLD_CHECKPOINT}/${tag}" ]] || continue
      echo "[thesis-grid] $(unit_id "$unit_profile" "$unit_rep"): goes on from" \
           "$(find "${THESIS_FOLD_CHECKPOINT}/${tag}" -name 'fold_*.json' | wc -l) fold(s) of ${tag}"
      cp -a "${THESIS_FOLD_CHECKPOINT}/${tag}" "$STAGE/${THESIS_FOLD_CHECKPOINT}/"
      # The cosine control has no network, so no models folder.
      [[ ! -d "${RES}/models/${tag}" ]] || cp -a "${RES}/models/${tag}" "$STAGE/${RES}/models/"
    done <<< "$tags"
  done
fi
printf '%s\n' "$REVISION" > "$STAGE/revision.txt"

# run.sh: runs this task's units in order, from WORK_DIR, stopping at the first failure.
cat > "$STAGE/run.sh" <<'RUN'
#!/bin/bash
# run.sh -- written by thesis_gridunesp.sbatch for job-nanny; not meant to be run by hand.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
BIN="out/build/max-performance/src/experiments/thesis/thesis"
REVISION="$(<revision.txt)"
TOTAL_FOLDS="$(python3 - <<'PY'
import json
total = 0
with open("units.txt", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        profile, rep, _kind = line.split("\t")
        p = json.load(open(profile, encoding="utf-8"))
        k = int(p.get("training", {}).get("k_folds", 0) or 0)
        reps = int(p["experiment"]["repeats"]) if rep == "-" else 1
        total += k * reps
print(total)
PY
)"
DONE_FOLDS=0
while IFS=$'\t' read -r profile rep kind; do
  stem="$(basename "$profile" .json)"
  if [[ "$rep" == "-" ]]; then unit="$stem"; args=(); else unit="${stem}.rep${rep}"; args=(--repeat "$rep"); fi
  if [[ "$kind" == "score" ]]; then
    args+=(--score-only-choices "choices/${unit}.json")
  fi
  res="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset"]["results_dir"])' "$profile")"
  log="${res}/logs/${unit}.log"
  mkdir -p "${res}/logs" "${res}/.done" "${res}/.failed"
  : > "$log"
  echo "[thesis-grid] $(date '+%F %T') start ${unit}"
  start=$SECONDS
  # Progress watcher: prints flushed "[progress] YYYY-MM-DD HH:MM:SS done/total [restored]" lines
  # without touching the binary, its exit code, stop signals, log file, or results.
  WATCH_STOP="$(mktemp)"
  WATCH_COUNT="$(mktemp)"
  rm -f "$WATCH_STOP"
  printf '%s\n' "$DONE_FOLDS" > "$WATCH_COUNT"
  WATCH_PID=""
  if (( TOTAL_FOLDS > 0 )); then
    python3 - "$log" "$WATCH_STOP" "$WATCH_COUNT" "$DONE_FOLDS" "$TOTAL_FOLDS" <<'PY' &
import datetime, os, re, sys, time
log_path, stop_path, count_path, done, total = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
pat_restored = re.compile(r"^\[Thesis\] per-fold \d+: finished before the run was stopped, read from ")
pat_done = re.compile(r"^\[Thesis\] per-fold \d+: (?:extractor |score-only )")
pos = 0
buf = ""
def drain():
    global pos, buf, done
    if not os.path.isfile(log_path):
        return
    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        fh.seek(pos)
        chunk = fh.read()
        pos = fh.tell()
    if not chunk:
        return
    buf += chunk
    lines = buf.split("\n")
    buf = lines.pop()
    for line in lines:
        restored = bool(pat_restored.match(line))
        if restored or pat_done.match(line):
            done += 1
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            suffix = " restored" if restored else ""
            print(f"[progress] {ts} {done}/{total}{suffix}", flush=True)
while not os.path.exists(stop_path):
    drain()
    time.sleep(0.5)
drain()
with open(count_path, "w", encoding="utf-8") as fh:
    fh.write(f"{done}\n")
PY
    WATCH_PID=$!
  fi
  rc=0
  "$BIN" --config "$profile" "${args[@]}" > "$log" 2>&1 || rc=$?
  : > "$WATCH_STOP"
  if [[ -n "$WATCH_PID" ]]; then
    wait "$WATCH_PID" || true
    DONE_FOLDS="$(<"$WATCH_COUNT")"
  fi
  rm -f "$WATCH_STOP" "$WATCH_COUNT"
  # Every file the unit's repetitions always write (thesis.cpp: summary and paraconsistent CSV,
  # whatever the phase): e05_<run_tag>_<kind> when the profile has one repetition,
  # e05_<run_tag>_rep<k>_<kind> otherwise -- the writers add "e05_" to a run_tag that already
  # starts with it, the rule 01_thesis_phase00_rank.py's expected_csvs() builds its names from.
  missing="$(python3 - "$profile" "$res" "$rep" <<'PY'
import json, os, sys
p = json.load(open(sys.argv[1]))
tag, reps = p["experiment"]["run_tag"], p["experiment"]["repeats"]
ks = range(reps) if sys.argv[3] == "-" else [int(sys.argv[3])]
tags = [tag] if reps == 1 else [f"{tag}_rep{k}" for k in ks]
kinds = ["summary.json", "paraconsistent.csv"]
if p["paraconsistent"]["enabled"] and p["paraconsistent"]["speaker_subsets"]:
    kinds.append("paraconsistent_subsets.csv")  # Phase 00: the ranking-stability input
if p.get("selection", {}).get("enabled"):  # the per-fold protocol's choices
    kinds += ["selection_extractors.csv", "selection_grid.csv"]
names = [f"e05_{t}_{kind}" for t in tags for kind in kinds]
print(" ".join(n for n in names if not os.path.isfile(os.path.join(sys.argv[2], n))))
PY
)"
  if [[ "$rc" != 0 || -n "$missing" ]]; then
    printf 'exit=%s\nmissing=%s\nlog=%s\nrevision=%s\n' "$rc" "$missing" "$log" "$REVISION" \
      > "${res}/.failed/${unit}.failed"
    echo "[thesis-grid] FAILED ${unit}: exit ${rc}${missing:+, missing ${missing}}; last lines of ${log}:" >&2
    tail -c 4000 "$log" | tr '\r' '\n' | tail -n 30 >&2
    exit 1
  fi
  printf '%s\n' "$REVISION" > "${res}/.done/${unit}.done"
  echo "[thesis-grid] $(date '+%F %T') done ${unit} ($(( SECONDS - start )) s)"
done < units.txt
RUN

# start.sh: deletes the stage in the submit directory (WORK_DIR has its copy now) and runs run.sh
# as the leader of its own process group, whose id stop_run needs (as in the meeting01 sbatch).
cat > "$STAGE/start.sh" <<'START'
#!/bin/bash
set -euo pipefail
[[ "$1" == */.job-input-"$SLURM_JOB_ID" ]] || { echo "start.sh: refusing to delete '$1'" >&2; exit 1; }
rm -rf -- "$1"
setsid -w bash -c 'echo "$$" > "$1"; exec bash "$2"' start "$2" "$3"
START

export SHARED_FS=true
export WAIT_CHECKPOINT="${WAIT_CHECKPOINT:-900}"   # results reach ~/software/nn every 15 min
export VERBOSE=1
export INPUT="$STAGE"
export OUTPUT="$STAGE/results"

if [[ "$STOPPED" == "1" ]]; then
  echo "[thesis-grid] $(date '+%F %T') stop signal during setup -- not starting the run" >&2
  exit 143
fi
cluster_nanny bash "$STAGE/start.sh" "$PWD/$STAGE" "$RUN_PGID_FILE" "$STAGE/run.sh" &
NANNY_PID=$!
RC=0
while :; do
  wait "$NANNY_PID" && RC=0 || RC=$?
  kill -0 "$NANNY_PID" 2>/dev/null || break
done

# A finished unit's results hold what its saved folds held. (The copy back deletes nothing here.)
if [[ -n "${THESIS_FOLD_CHECKPOINT:-}" ]]; then
  for u in "${MINE[@]}"; do
    IFS=$'\t' read -r unit_profile unit_rep <<< "$u"
    [[ -f "${DONE_DIR}/$(unit_id "$unit_profile" "$unit_rep").done" ]] || continue
    tags="$(unit_tags "$unit_profile" "$unit_rep")"
    while IFS= read -r tag; do rm -rf -- "${THESIS_FOLD_CHECKPOINT:?}/${tag:?}"; done <<< "$tags"
  done
fi

if [[ "$STOPPED" == "1" ]]; then
  echo "[thesis-grid] STOPPED before the task finished (time limit or scancel; exit $RC). Units" \
       "without a .done marker run again on resubmission, from their first unfinished fold when" \
       "their phase saves its folds." >&2
fi
exit "$RC"
