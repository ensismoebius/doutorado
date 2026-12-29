#!/usr/bin/env bash
# 21_thesis_send_choices.sh -- sends the network chosen in each fold to the cluster.
#
# The networks were trained there, and 20_thesis_pool_choice.py chooses among their results here. The units of
# perfold, pfbiomex, pfworld and pfbxworld that only score a network read results/thesis/pool_choice/fold_choices.json
# on the cluster, and a deploy does not send results/. Each of those jobs checks the hash of every file the choice was
# made from (thesis_pool_units.py), so a choice made from other results is refused there.
#
# GRIDUNESP_REMOTE_DIR is the folder of the installed copy that will score the networks. There is no default: a choice
# sent to another copy is found by no job, and until 2026-12-29 it would have gone to the one of the preliminary study.
#
# Usage, from software/nn (one connection; the login is the one of gridunesp_deploy.sh):
#   GRIDUNESP_REMOTE_DIR=software/nn_v6 ./scripts/pipeline/thesis/21_thesis_send_choices.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
CHOICES="results/thesis/pool_choice/fold_choices.json"
[[ -f "$CHOICES" ]] || { echo "REFUSED: $CHOICES is missing: run 20_thesis_pool_choice.py --write-decisions first" >&2; exit 1; }

[[ -n "${GRIDUNESP_REMOTE_DIR:-}" ]] || { echo "REFUSED: say the folder of the installed copy in GRIDUNESP_REMOTE_DIR" >&2; exit 1; }

# shellcheck source=../meeting01/_gridunesp_env.sh
source scripts/pipeline/meeting01/_gridunesp_env.sh
REMOTE_DIR="$GRIDUNESP_REMOTE_DIR"
SHA="$(sha256sum "$CHOICES" | cut -d' ' -f1)"
# Written under another name and renamed after the check: a job never reads half a file.
"${GRID_SSH[@]}" "${GRIDUNESP_USER}@${HOST}" "set -e; cd '$REMOTE_DIR'; test -f SOURCE_REVISION || { echo 'REFUSED: no program is installed in $REMOTE_DIR' >&2; exit 1; }; mkdir -p '$(dirname "$CHOICES")'
  cat > '$CHOICES.partial'; echo '$SHA  $CHOICES.partial' | sha256sum -c --quiet; mv '$CHOICES.partial' '$CHOICES'" < "$CHOICES"
echo "[send-choices] $CHOICES is on $CLUSTER_NAME ($REMOTE_DIR), sha256 $SHA"
