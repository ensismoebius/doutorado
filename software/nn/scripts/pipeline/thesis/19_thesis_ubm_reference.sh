#!/usr/bin/env bash
# Usage: bash scripts/pipeline/thesis/19_thesis_ubm_reference.sh
# Runs the classic GMM-UBM external voice reference (Reynolds et al., 2000) for both bases
# (Coretto and BIOMEX-DB), dumps outer folds to results/thesis/ubm_reference/, runs one Python
# process per base, and compares against the mixed-v2 perfold/pfbiomex baseline summaries.
# Before that it proves, with a quick cosine run of the thesis program, that both programs use the
# same recordings, folds and error routine; it stops if a single fold differs.
# command-center: label="Referência GMM-UBM (voz limpa)" after="perfold" makes="software/nn/results/thesis/ubm_reference/ubm_reference_tests.csv" cost="~1.5 h, ~1.1 GB RAM, local"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NN_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$NN_DIR"

PY="${PYTHON:-$HOME/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

BIN_DIR="out/build/max-performance/src/experiments/thesis"
DUMP_BIN="$BIN_DIR/thesis_dump_folds"
OUT_DIR="results/thesis/ubm_reference"
PERFOLD_DIR="results/thesis/perfold"
PFBIOMEX_DIR="results/thesis/pfbiomex"
DB_DIR="${THESIS_DB_DIR:-$HOME/Documentos/academico/UNESP/doutorado/databases}"

missing=0
require_file() {
  local path="$1" hint="$2"
  if [[ ! -e "$path" ]]; then
    echo "[19_ubm.sh] MISSING: $path — $hint" >&2
    missing=1
  fi
}

require_file "$DUMP_BIN" "compile with: cmake --build --preset=max-performance --target thesis_dump_folds"
require_file "$BIN_DIR/thesis_features" "compile with: cmake --build --preset=max-performance --target thesis_features"
require_file "$BIN_DIR/thesis" "compile with: cmake --build --preset=max-performance --target thesis"
require_file "$DB_DIR/database.sqlite" "run the Coretto import step (guide: coretto)"
require_file "$DB_DIR/biomex.sqlite" "run the BIOMEX-DB download/convert step (guide: biomex)"
require_file "$PERFOLD_DIR/e05_e05_pf01_cosine_voice_dep_rep0_summary.json" "run perfold (guide: exp:perfold) with mixed-v2"
require_file "$PFBIOMEX_DIR/e05_e05_pfbx01_cosine_voice_dep_rep0_summary.json" "run pfbiomex (guide: exp:pfbiomex) with mixed-v2"

if [[ "$missing" -eq 0 ]]; then
  "$PY" - "$PERFOLD_DIR/e05_e05_pf01_cosine_voice_dep_rep0_summary.json" "$PFBIOMEX_DIR/e05_e05_pfbx01_cosine_voice_dep_rep0_summary.json" <<'EOF' || missing=1
import json, sys
for p in sys.argv[1:]:
    sr = json.load(open(p, encoding="utf-8")).get("config", {}).get("experiment", {}).get("seed_rule")
    if sr != "mixed-v2":
        print(f"[19_ubm.sh] OLD SEED RULE: {p} has seed_rule={sr!r} (expected 'mixed-v2') — re-run perfold/pfbiomex first.", file=sys.stderr)
        sys.exit(1)
EOF
fi

if [[ "$missing" -ne 0 ]]; then
  echo "[19_ubm.sh] ABORTED: create the missing inputs above and run again." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "[19_ubm.sh] 1/4 dumping outer folds (dep + indep) -> $OUT_DIR"
"$DUMP_BIN" --config src/experiments/thesis/profiles/perfold/pf01_cosine_voice_dep.json --out "$OUT_DIR/folds_coretto_dep.json"
"$DUMP_BIN" --config src/experiments/thesis/profiles/perfold/pf01_cosine_voice_indep.json --out "$OUT_DIR/folds_coretto_indep.json"
"$DUMP_BIN" --config src/experiments/thesis/profiles/pfbiomex/pfbx01_cosine_voice_dep.json --out "$OUT_DIR/folds_biomex_dep.json"
"$DUMP_BIN" --config src/experiments/thesis/profiles/pfbiomex/pfbx01_cosine_voice_indep.json --out "$OUT_DIR/folds_biomex_indep.json"

# Combine dep + indep folds per base for a single waveform load per base.
"$PY" - "$OUT_DIR" <<'EOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
for base in ("coretto", "biomex"):
    dep = json.loads((out / f"folds_{base}_dep.json").read_text(encoding="utf-8"))
    indep = json.loads((out / f"folds_{base}_indep.json").read_text(encoding="utf-8"))
    merged = {**dep, "text": "dep+indep", "folds": dep["folds"] + indep["folds"]}
    (out / f"folds_{base}_all.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
EOF

echo "[19_ubm.sh] proof: same recordings, folds and error routine as the thesis program"
PROOF="$OUT_DIR/proof"
rm -rf -- "${PROOF:?}"
"$PY" "$SCRIPT_DIR/19_thesis_ubm_reference.py" --proof-profiles "$PROOF"
for base in coretto biomex; do
  "$BIN_DIR/thesis_features" --config "$PROOF/proof_${base}_features.json" --out-dir "$PROOF"
  for text in dep indep; do
    "$BIN_DIR/thesis" --config "$PROOF/proof_${base}_${text}.json"
  done
  "$PY" "$SCRIPT_DIR/19_thesis_ubm_reference.py" --prove --base "$base" --folds-json "$OUT_DIR/folds_${base}_all.json" \
    --features-csv "$PROOF/proof_${base}_features_clean.csv" --proof-results "$PROOF"
done
# The vectors come from the volunteers' voices and are large: only the errors stay.
rm -f -- "$PROOF"/*_features_clean.csv

echo "[19_ubm.sh] 2/4 running UBM reference for Coretto"
"$PY" "$SCRIPT_DIR/19_thesis_ubm_reference.py" --run \
  --base coretto \
  --db-dir "$DB_DIR" \
  --folds-json "$OUT_DIR/folds_coretto_all.json" \
  --out-csv "$OUT_DIR/ubm_reference_coretto.csv"

echo "[19_ubm.sh] 3/4 running UBM reference for BIOMEX-DB"
"$PY" "$SCRIPT_DIR/19_thesis_ubm_reference.py" --run \
  --base biomex \
  --db-dir "$DB_DIR" \
  --folds-json "$OUT_DIR/folds_biomex_all.json" \
  --out-csv "$OUT_DIR/ubm_reference_biomex.csv"

echo "[19_ubm.sh] 4/4 comparing against mixed-v2 perfold/pfbiomex summaries"
"$PY" "$SCRIPT_DIR/19_thesis_ubm_reference.py" --compare \
  --coretto-csv "$OUT_DIR/ubm_reference_coretto.csv" \
  --biomex-csv "$OUT_DIR/ubm_reference_biomex.csv" \
  --perfold-results "$PERFOLD_DIR" \
  --pfbiomex-results "$PFBIOMEX_DIR" \
  --out-csv "$OUT_DIR/ubm_reference_tests.csv" \
  --out-json "$OUT_DIR/ubm_reference_report.json"

echo "[19_ubm.sh] DONE -> $OUT_DIR/ubm_reference_tests.csv"
