#!/bin/bash
# thesis_warm_degraded_cache.sbatch -- fill results/thesis/degraded_cache/ (phase: warmdegraded)
# ONCE per (base, degradation profile, level): 4+4 whisper_mix + 15+15 WORLD = 38 tasks (0-37).
# Scoring jobs run with THESIS_DEGRADED_CACHE_MODE=read and refuse any missing or corrupt file.
#
#SBATCH --job-name=thesis-warm-degraded
#SBATCH --partition=short
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=thesis_warm_degraded_%A_%a.out
#SBATCH --error=thesis_warm_degraded_%A_%a.err

set -euo pipefail
refuse() { echo "REFUSED: $*" >&2; exit 1; }

source scripts/pipeline/cluster/_cluster.sh
cluster_load CLUSTER.env
cluster_job_environment
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

BUILD_DIR="out/build/max-performance"
BIN="${BUILD_DIR}/src/experiments/thesis/thesis"
for f in SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" "$BIN"; do
  [[ -e "$f" ]] || refuse "$PWD/$f is missing; deploy and build thesis first"
done
cmp -s SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" ||
  refuse "thesis binary does not match SOURCE_REVISION; rerun deploy"
source scripts/pipeline/meeting01/_provenance.sh

# Deduplicate by (base, profile, level/f0 params, seed) across perfold/pfbiomex/pfworld/pfbxworld.
# Use one representative profile per distinct degraded-voice set.
LIST_FILE="$(mktemp)"
python3 - <<'PY' > "$LIST_FILE" || { rm -f "$LIST_FILE"; refuse "could not list degraded groups"; }
import glob, json, os
groups = {}
for phase in ("perfold", "pfbiomex", "pfworld", "pfbxworld"):
    for path in sorted(glob.glob(f"src/experiments/thesis/profiles/{phase}/*.json")):
        p = json.load(open(path, encoding="utf-8"))
        dg = p.get("degradation", {})
        if not dg.get("enabled"):
            continue
        key_obj = {k: v for k, v in dg.items() if k not in ("enabled", "scope")}
        key = (p["dataset"]["source"], json.dumps(key_obj, sort_keys=True))
        mod = p["dataset"].get("modality")
        # Prefer voice modality over fused so we do not load EEG just to warm voice audio.
        if key not in groups or (mod == "voice" and groups[key][1] != "voice"):
            groups[key] = (path, mod)
for k in sorted(groups):
    print(groups[k][0])
PY
mapfile -t PROFILES < "$LIST_FILE"
rm -f "$LIST_FILE"
(( ${#PROFILES[@]} > 0 )) || refuse "no degraded profiles found"
[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] ||
  refuse "submit as an array: sbatch --array=0-$(( ${#PROFILES[@]} - 1 )) $0"
(( SLURM_ARRAY_TASK_ID >= 0 && SLURM_ARRAY_TASK_ID < ${#PROFILES[@]} )) ||
  refuse "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} out of range 0..$(( ${#PROFILES[@]} - 1 ))"

PROFILE="${PROFILES[$SLURM_ARRAY_TASK_ID]}"
export THESIS_DEGRADED_CACHE="$PWD/results/thesis/degraded_cache"
export THESIS_DEGRADED_CACHE_REVISION="$(provenance_label SOURCE_REVISION)"
export THESIS_DEGRADED_CACHE_MODE=write
mkdir -p "$THESIS_DEGRADED_CACHE"
echo "[thesis-warm-degraded] $(date '+%F %T') task ${SLURM_ARRAY_TASK_ID}/${#PROFILES[@]}: ${PROFILE}"
start=$SECONDS
"$BIN" --config "$PROFILE" --warm-degraded-cache
echo "[progress] $(date '+%F %T') 1/1"
echo "[thesis-warm-degraded] $(date '+%F %T') done ${PROFILE} ($(( SECONDS - start )) s)"
