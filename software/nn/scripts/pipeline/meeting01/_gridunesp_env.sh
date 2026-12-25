#!/usr/bin/env bash
# _gridunesp_env.sh — which cluster, and the SSH credentials for it. NOT meant to be run
# directly: sourced by gridunesp_deploy.sh, remote_monitor.sh, and pull_progress.sh.
#
# First run: prompts for username (visible) and password (hidden, like a normal
# password prompt), then saves both to .env next to this script. Every later run:
# loads .env instead of prompting again -- ".env" is listed in ../../../.gitignore,
# so it is never committed. GRIDUNESP_ENV_FILE names another file (gridunesp_config.py reads it
# too; the command centre's settings set it).
#
# Trade-off, stated plainly: this keeps your GridUnesp password in a plaintext file
# on disk. It is written chmod 600 (owner read/write only), which stops other local
# accounts on this machine from reading it, but that is the only protection —
# treat this checkout's .env the way you would any other place holding a live
# password (do not copy it elsewhere, do not attach it to a bug report or tarball
# of this repo, etc.).
#
# Needs `sshpass` on the LOCAL machine (not the remote) to hand that password to
# ssh/rsync non-interactively: `sudo apt install sshpass` (Debian/Ubuntu) or
# `conda install -c conda-forge sshpass`.
#
# With an SSH key instead: GRIDUNESP_AUTH=key in the login file, no password, no sshpass, and
# optionally GRIDUNESP_KEY=/path/to/key (else ssh's own choice: the agent or ~/.ssh/config). ssh runs
# in batch mode then, so a key with a passphrase has to be in the agent.
#
# WHICH CLUSTER. CLUSTER_FILE names a description in ../cluster/ (default: gridunesp.env; the command
# centre's settings set it). The names here still say GRIDUNESP_ because that was the only one. A login
# belongs to one cluster: GRIDUNESP_HOST in the login file says which, and it is refused for another, so
# that one cluster's password is never offered to another's machine. Without that line the login is
# GridUnesp's.
#
# Exports on success: CLUSTER_* (the description), HOST (its login node), GRIDUNESP_USER,
# GRIDUNESP_PASSWORD and SSHPASS (what `sshpass -e` reads; not with a key). Callers connect with the
# array GRID_SSH: "${GRID_SSH[@]}" "${GRIDUNESP_USER}@${HOST}" ... / rsync -e "${GRID_SSH[*]}" ...

_gridunesp_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_gridunesp_env_file="${GRIDUNESP_ENV_FILE:-${_gridunesp_env_dir}/.env}"
CLUSTER_FILE="$(readlink -f "${CLUSTER_FILE:-${_gridunesp_env_dir}/../cluster/gridunesp.env}")"

# shellcheck source=../cluster/_cluster.sh
source "${_gridunesp_env_dir}/../cluster/_cluster.sh"
cluster_load "$CLUSTER_FILE" || exit 1

if [[ -f "$_gridunesp_env_file" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$_gridunesp_env_file"
  set +a
fi

if [[ "${GRIDUNESP_HOST:-access.grid.unesp.br}" != "$CLUSTER_HOST" ]]; then
  echo "$(basename "$0"): REFUSED: the login in $_gridunesp_env_file is for ${GRIDUNESP_HOST:-access.grid.unesp.br}," \
       "and $CLUSTER_FILE describes $CLUSTER_HOST. Point GRIDUNESP_ENV_FILE at that cluster's login, whose" \
       "file has to say GRIDUNESP_HOST=$CLUSTER_HOST." >&2
  exit 1
fi
HOST="$CLUSTER_HOST"

case "${GRIDUNESP_AUTH:-password}" in
  password) ;;
  key)
    [[ -n "${GRIDUNESP_USER:-}" ]] || { echo "$(basename "$0"): $_gridunesp_env_file has no GRIDUNESP_USER" >&2; exit 1; }
    [[ -z "${GRIDUNESP_PASSWORD:-}" ]] || { echo "$(basename "$0"): $_gridunesp_env_file says GRIDUNESP_AUTH=key and has a password; keep one" >&2; exit 1; }
    GRID_SSH=(ssh -o BatchMode=yes -p "$CLUSTER_PORT")
    [[ -z "${GRIDUNESP_KEY:-}" ]] || GRID_SSH+=(-i "$GRIDUNESP_KEY" -o IdentitiesOnly=yes)
    export GRIDUNESP_USER
    return 0 ;;
  *) echo "$(basename "$0"): GRIDUNESP_AUTH='$GRIDUNESP_AUTH' in $_gridunesp_env_file (password or key)" >&2; exit 1 ;;
esac

if [[ -z "${GRIDUNESP_USER:-}" || -z "${GRIDUNESP_PASSWORD:-}" ]]; then
  if [[ ! -t 0 ]]; then
    echo "$(basename "$0"): ${CLUSTER_NAME} credentials missing (no $_gridunesp_env_file," \
         "and stdin is not a terminal to prompt for them)" >&2
    exit 1
  fi
  [[ -n "${GRIDUNESP_USER:-}" ]] || read -rp "${CLUSTER_NAME} username: " GRIDUNESP_USER
  [[ -n "${GRIDUNESP_USER:-}" ]] || { echo "$(basename "$0"): username cannot be empty" >&2; exit 1; }
  if [[ -z "${GRIDUNESP_PASSWORD:-}" ]]; then
    read -rsp "${CLUSTER_NAME} password: " GRIDUNESP_PASSWORD
    echo
  fi
  [[ -n "$GRIDUNESP_PASSWORD" ]] || { echo "$(basename "$0"): password cannot be empty" >&2; exit 1; }

  # In single quotes: this file is sourced, and a $, a space or a # would change the password.
  ( umask 077
    printf "GRIDUNESP_HOST=%s\nGRIDUNESP_USER=%s\nGRIDUNESP_PASSWORD='%s'\n" "$CLUSTER_HOST" "$GRIDUNESP_USER" \
      "${GRIDUNESP_PASSWORD//\'/\'\\\'\'}" > "$_gridunesp_env_file" )
  echo "[gridunesp] saved credentials to ${_gridunesp_env_file} (chmod 600, git-ignored) -- later runs will not ask again"
fi

command -v sshpass >/dev/null 2>&1 || {
  echo "$(basename "$0"): 'sshpass' not found on PATH -- needed to use the saved" \
       "password non-interactively. Install it: 'sudo apt install sshpass'" \
       "(Debian/Ubuntu) or 'conda install -c conda-forge sshpass'." >&2
  exit 1
}

export GRIDUNESP_USER GRIDUNESP_PASSWORD
export SSHPASS="$GRIDUNESP_PASSWORD"
GRID_SSH=(sshpass -e ssh -p "$CLUSTER_PORT")
