#!/bin/bash
# thesis_warm_feature_cache.sbatch -- fill the feature cache the per-fold phases read
# (src/experiments/thesis/lib/include/FeatureDiskCache.hpp), once per deploy, BEFORE any
# THESIS_PHASE=perfold|pfbiomex|pftdbn|pfneuron|pfskip|pfae|pflvl4|pfworld|pfbxworld|pfext array of thesis_gridunesp.sbatch.
#
# Why. Every per-fold unit ranks all Phase 00 candidates of its signal; the 138 handcrafted
# voice candidates alone take ~3.4 h of one CPU per unit (GridUnesp jobs 5330057/5330058,
# 2026-11-18), and they are the same matrices in every unit that loads the same samples.
# This array computes each of them once; the phases then only read them, and a unit that
# finds one missing stops instead of recomputing it in silence.
#
# The units: one per distinct data view of the per-fold profiles -- the profile's "dataset"
# block without results_dir (it decides which samples load: base, condition, fusion), plus
# the ranked signal. Coretto has 7 (voice, eegpron, eegimag and the four fusions, whose view
# also holds the EEG: a different fingerprint), BIOMEX-DB 4. The first profile of each group
# (sorted) does the work; the cache key is the view's content, so two groups that happen to
# load identical samples write the same files (harmlessly: atomic rename).
# That first profile covers only its own handcrafted candidates, and two phases may rank different ones on
# the same view: pflvl4 ranks the EEG at DTWPT level 4, the others at the chosen level. Each profile
# with candidates no earlier group of its view covers is a group of its own (3 of them, all pflvl4),
# listed after the views. Until 2026-12-30 the view alone was the key, those files were never written,
# and all 54 pflvl4 units stopped at once.
#
# Usage (from ~/software/nn on GridUnesp, after gridunesp_deploy.sh):
#   sbatch --array=0-13 scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch
#   (the array must be 0..N-1 for the N groups it lists; it refuses another N and prints N)
#   When Slurm is near MaxJobCount a 14-task array needs 14 free places at once; one group at a
#   time needs one (submit every i in 0..13):
#     THESIS_WARM_GROUPS=14 sbatch --array=<i>-<i> scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch
# Then, when every task COMPLETED, submit the phases. The cache lives in
# results/thesis/feature_cache/ (not synced by the deploy), keyed by the deploy's revision:
# a redeploy needs a new warm run.
#
#SBATCH --job-name=thesis-warm
#SBATCH --partition=short
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=thesis_warm_%A_%a.out
#SBATCH --error=thesis_warm_%A_%a.err

set -euo pipefail
refuse() { echo "REFUSED: $*" >&2; exit 1; }

# Which cluster this is, its toolchain, and who copies the files (cluster_nanny): scripts/pipeline/cluster/.
source scripts/pipeline/cluster/_cluster.sh
cluster_load CLUSTER.env
cluster_job_environment
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || refuse "submit as an array (see the header)"
BUILD_DIR="out/build/max-performance"
BIN="${BUILD_DIR}/src/experiments/thesis/thesis"
for f in SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" "$BIN"; do
  [[ -e "$f" ]] || refuse "$PWD/$f is missing: run scripts/pipeline/meeting01/gridunesp_deploy.sh"
done
cmp -s SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" ||
  refuse "the thesis binary was not built from the sources on disk; rerun gridunesp_deploy.sh"
source scripts/pipeline/meeting01/_provenance.sh

# The groups, one profile path per line (see the header).
GROUPS_FILE="$(mktemp)"
python3 - src/experiments/thesis/profiles > "$GROUPS_FILE" <<'PY' ||
import glob, json, os, sys
root = sys.argv[1]
def handcrafted(profile):
    """The candidates whose matrices the cache holds."""
    wanted = [c["feature_extraction"] for c in profile["selection"].get("extractor_candidates", ())]
    return {json.dumps(w, sort_keys=True) for w in wanted if w["strategy"] == "handcrafted"}
groups, covered, more = {}, {}, []
for phase in ("perfold", "pfbiomex", "pftdbn", "pfneuron", "pfskip", "pfae", "pflvl4", "pfworld", "pfbxworld", "pfext"):
    for path in sorted(glob.glob(os.path.join(root, phase, "*.json"))):
        p = json.load(open(path))
        if not p.get("selection", {}).get("enabled"):
            sys.exit(f"{path}: a per-fold phase holds a profile without selection.enabled")
        ds = {k: v for k, v in p["dataset"].items() if k != "results_dir"}
        key = json.dumps([ds, p["selection"]["rank_modality"]], sort_keys=True)
        # The first group of a view keeps its number whatever is added; what it does not cover goes after all views.
        if key not in groups:
            groups[key], covered[key] = path, handcrafted(p)
        elif not handcrafted(p) <= covered[key]:
            more.append(path)
            covered[key] |= handcrafted(p)
if not groups:
    sys.exit("no per-fold profile found")
for key in sorted(groups):
    print(groups[key])
for path in more:
    print(path)
PY
  { rm -f "$GROUPS_FILE"; refuse "could not list the groups (above)"; }
mapfile -t PROFILES < "$GROUPS_FILE"
rm -f "$GROUPS_FILE"
if [[ -n "${THESIS_WARM_GROUPS:-}" ]]; then
  # One group at a time (see the header): the submitter states N, and it must be the real one.
  (( THESIS_WARM_GROUPS == ${#PROFILES[@]} && SLURM_ARRAY_TASK_ID < ${#PROFILES[@]} )) ||
    refuse "THESIS_WARM_GROUPS=${THESIS_WARM_GROUPS}, task ${SLURM_ARRAY_TASK_ID}: there are" \
           "${#PROFILES[@]} groups"
else
  (( SLURM_ARRAY_TASK_MIN == 0 && SLURM_ARRAY_TASK_COUNT == ${#PROFILES[@]} &&
     SLURM_ARRAY_TASK_MAX + 1 == ${#PROFILES[@]} )) ||
    refuse "the array must be 0..$(( ${#PROFILES[@]} - 1 )) (${#PROFILES[@]} groups), got" \
           "${SLURM_ARRAY_TASK_MIN}..${SLURM_ARRAY_TASK_MAX}: sbatch --array=0-$(( ${#PROFILES[@]} - 1 )) $0"
fi

PROFILE="${PROFILES[$SLURM_ARRAY_TASK_ID]}"
export THESIS_FEATURE_CACHE="$PWD/results/thesis/feature_cache"
export THESIS_FEATURE_CACHE_REVISION="$(provenance_label SOURCE_REVISION)"
export THESIS_FEATURE_CACHE_MODE=write
mkdir -p "$THESIS_FEATURE_CACHE"
echo "[thesis-warm] $(date '+%F %T') task ${SLURM_ARRAY_TASK_ID}/${#PROFILES[@]}: ${PROFILE}" \
     "revision ${THESIS_FEATURE_CACHE_REVISION}"
start=$SECONDS
"$BIN" --config "$PROFILE" --warm-feature-cache
echo "[progress] $(date '+%F %T') 1/1"
echo "[thesis-warm] $(date '+%F %T') done ${PROFILE} ($(( SECONDS - start )) s)"
