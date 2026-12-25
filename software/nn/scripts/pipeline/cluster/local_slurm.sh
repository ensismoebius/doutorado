#!/usr/bin/env bash
# local_slurm.sh -- a one-machine Slurm cluster in a docker container, to try the whole path of the experiments
# (install, send, follow, fetch) without an account on any cluster. Its description is local.env.
#
# Usage: local_slurm.sh start
#        local_slurm.sh stop
#        local_slurm.sh remove
#
#   start    builds the image (once; needs the internet), starts the container and writes its login file,
#            ~/.config/thesis-grid/local.env, with an ssh key made for it. The container's identity, read from
#            inside it, goes to ~/.ssh/known_hosts (on a real cluster a person checks it, once, in a terminal)
#   stop     stops it; what was installed in it stays
#   remove   deletes the container with everything in it, its image, its login and its line of known_hosts
#
# It shares this machine's network (docker's own needs kernel modules that are gone after a kernel update, until the
# next boot) and listens on 127.0.0.1 only: ports 2222, 6817, 6818 and 6819 have to be free.
# The data bases of this machine are mounted in it, read only. CLUSTER_CPUS says how many processors its jobs may
# take together (default: half of this machine's).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME=thesis-local-slurm
LOGIN="${XDG_CONFIG_HOME:-$HOME/.config}/thesis-grid"
REL=Documentos/academico/UNESP/doutorado/databases
command -v docker >/dev/null || { echo "local_slurm.sh: docker is not installed" >&2; exit 1; }

case "${1:-}" in
  start)
    if docker container inspect "$NAME" >/dev/null 2>&1; then
      docker start "$NAME" >/dev/null
    else
      [[ -d "$HOME/$REL" ]] || { echo "local_slurm.sh: $HOME/$REL is missing (.wiki/Guides/Data-Bases.md)" >&2; exit 1; }
      mkdir -p "$LOGIN"; chmod 700 "$LOGIN"
      [[ -f "$LOGIN/local_key" ]] || ssh-keygen -q -t ed25519 -N '' -C thesis-local-slurm -f "$LOGIN/local_key"
      docker build --network host -t "$NAME" "$HERE/local"
      docker run -d --name "$NAME" --network host --hostname slurm-local --add-host slurm-local:127.0.0.1 --init \
        -e CLUSTER_USER="$(id -un)" -e CLUSTER_UID="$(id -u)" -e CLUSTER_CPUS="${CLUSTER_CPUS:-$(( ($(nproc) + 1) / 2 ))}" \
        -v "$LOGIN/local_key.pub:/authorized_key:ro" \
        -v "$(readlink -f "$HOME/$REL"):/home/$(id -un)/$REL:ro" "$NAME" >/dev/null
      ( umask 077
        printf 'GRIDUNESP_HOST=localhost\nGRIDUNESP_USER=%s\nGRIDUNESP_AUTH=key\nGRIDUNESP_KEY=%s\n' "$(id -un)" "$LOGIN/local_key" > "$LOGIN/local.env" )
    fi
    for _ in {1..90}; do
      if [[ "$(docker exec "$NAME" sinfo -h -t idle,mix,alloc -o %P 2>/dev/null)" == *day* ]]; then
        ssh-keygen -R '[localhost]:2222' >/dev/null 2>&1 || true   # an earlier container's; there may be no such file
        docker exec "$NAME" cat /etc/ssh/ssh_host_ed25519_key.pub | sed 's/^/[localhost]:2222 /' >> "$HOME/.ssh/known_hosts"
        echo "ready: ssh -p 2222 -i $LOGIN/local_key $(id -un)@localhost (in the command centre: grid \"local\")"
        exit 0
      fi
      sleep 1
    done
    echo "local_slurm.sh: Slurm did not start; its last lines:" >&2
    docker logs --tail 30 "$NAME" >&2
    exit 1 ;;
  stop) docker stop "$NAME" >/dev/null ;;
  remove) docker rm -f -v "$NAME" >/dev/null; docker rmi "$NAME" >/dev/null
    rm -f "$LOGIN/local_key" "$LOGIN/local_key.pub" "$LOGIN/local.env"
    ssh-keygen -R '[localhost]:2222' >/dev/null 2>&1 || true ;;
  *) sed -n '2,21p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
