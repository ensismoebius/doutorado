#!/bin/bash
# DTWPT high-level probe: one profile per task (units.txt line = task id). Each task runs the
# deployed thesis binary on haar/lfcc/c1 at one level and records exit code, wall time and peak
# RSS. A non-zero exit is the measurement (the level the decomposition or a descriptor refuses),
# written to probe_results/<unit>.status like every other outcome.
#SBATCH --job-name=thesis-probe
#SBATCH --partition=short
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --output=probe_levels/logs/probe_%A_%a.out
#SBATCH --error=probe_levels/logs/probe_%A_%a.err
set -uo pipefail
module load gridunesp
module load miniconda/24.4.0-libmamba
eval "$(conda shell.bash hook)"
conda activate meeting01-build
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

BUILD_DIR="out/build/max-performance"
BIN="${BUILD_DIR}/src/experiments/thesis/thesis"
cmp -s SOURCE_REVISION "${BUILD_DIR}/SOURCE_REVISION.thesis.built" ||
  { echo "REFUSED: binary not built from SOURCE_REVISION" >&2; exit 1; }
UNIT="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" probe_levels/units.txt)"
[[ -n "$UNIT" ]] || { echo "REFUSED: no unit for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }
mkdir -p probe_levels/probe_results results/thesis/p00probe
/usr/bin/time -f "%e %M" -o "probe_levels/probe_results/${UNIT}.time" \
  "$BIN" --config "probe_levels/profiles/${UNIT}.json" > "probe_levels/probe_results/${UNIT}.log" 2>&1
RC=$?
echo "unit=${UNIT} rc=${RC} node=$(hostname) revision=$(head -3 SOURCE_REVISION | tail -2 | tr '\n' ' ')" \
  > "probe_levels/probe_results/${UNIT}.status"
exit 0
