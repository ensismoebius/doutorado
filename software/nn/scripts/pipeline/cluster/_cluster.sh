#!/usr/bin/env bash
# _cluster.sh -- what the job scripts and the install need to know about the cluster they are on. NOT run
# directly: sourced from the root of an installed copy (or of the checkout). The description itself is a
# <name>.env in this folder (cluster_file.py says what each line means); gridunesp_deploy.sh ships the
# chosen one as CLUSTER.env in the root of the installed copy.
#
#   source scripts/pipeline/cluster/_cluster.sh
#   cluster_load CLUSTER.env       # read it; refuses a missing file or key
#   cluster_job_environment        # in a job: the cluster's own setup, then the toolchain
#   cluster_toolchain              # on the login node: only the compiler and the libraries
#   cluster_nanny COMMAND... &     # run COMMAND on the node's own disk (INPUT, OUTPUT, WAIT_CHECKPOINT)

cluster_load() {
  local file="$1" key
  if [[ ! -f "$file" ]]; then
    echo "REFUSED: $file is missing (in $PWD): it says which cluster this is. gridunesp_deploy.sh writes it;" \
         "install the program again." >&2
    return 1
  fi
  # Nothing of another description may survive: a key this file lacks has to be noticed below.
  for key in "${!CLUSTER_@}"; do [[ "$key" == CLUSTER_FILE ]] || unset "$key"; done
  # shellcheck source=/dev/null
  source "$file"
  for key in NAME HOST PORT JOB_SETUP CONDA_SETUP CONDA_ENV SBATCH_DAY SBATCH_DAYS STAGER SCRATCH; do
    key="CLUSTER_$key"
    if [[ -z "${!key+set}" ]]; then
      echo "REFUSED: $file has no $key (scripts/pipeline/cluster/cluster_file.py says what it means)" >&2
      return 1
    fi
  done
  export CLUSTER_SCRATCH   # _own_nanny.sh reads it
}

# The compiler and the libraries: a conda environment, or the system's own when the description names none.
# `module load` (or whatever CLUSTER_CONDA_SETUP is) only puts conda on PATH; `conda activate` also needs the
# shell hook that `conda init` installs for interactive shells, which neither a job nor `ssh ... bash -s` is.
cluster_toolchain() {
  [[ -z "$CLUSTER_CONDA_SETUP" ]] || eval "$CLUSTER_CONDA_SETUP"
  [[ -n "$CLUSTER_CONDA_ENV" ]] || return 0
  eval "$(conda shell.bash hook)"
  conda activate "$CLUSTER_CONDA_ENV"
}

cluster_job_environment() {
  [[ -z "$CLUSTER_JOB_SETUP" ]] || eval "$CLUSTER_JOB_SETUP"
  cluster_toolchain
}

# Call it with `&`: it replaces its (background) shell, so that $! is the copier itself.
cluster_nanny() {
  case "$CLUSTER_STAGER" in
    job-nanny) exec job-nanny "$@" ;;
    own) exec bash scripts/pipeline/cluster/_own_nanny.sh "$@" ;;
    *) echo "REFUSED: CLUSTER_STAGER='$CLUSTER_STAGER' (job-nanny or own)" >&2; exit 1 ;;
  esac
}
