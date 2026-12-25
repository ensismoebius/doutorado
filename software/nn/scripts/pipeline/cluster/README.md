# Running the experiments on any Slurm cluster

The runs of the thesis were made on GridUnesp, and the job scripts used to say so: its queue names, its modules, its
file copier. Someone who wants to repeat them has another cluster. So what differs from one cluster to the next is now
in one small file per cluster, and everything else (install, jobs, command centre) reads it.

```
your machine                                       the cluster
cluster/<name>.env ──── gridunesp_deploy.sh ────►  <installed copy>/CLUSTER.env
      │                                                  │
      └─ the command centre: address, queues             └─ every job: setup, toolchain, copier
~/.config/thesis-grid/<name>.env : user and password or key (never in git, never sent)
```

## The description

`gridunesp.env` is the real one, `local.env` the smallest. `cluster_file.py <file>` checks a description. Every line has
to be there; an empty value means "none".

| Line | GridUnesp | A cluster without modules or conda | What it is |
|---|---|---|---|
| `CLUSTER_NAME` | `GridUnesp` | `Slurm local` | name on the screens |
| `CLUSTER_HOST`, `CLUSTER_PORT` | `access.grid.unesp.br`, `22` | `localhost`, `2222` | the login node |
| `CLUSTER_SBATCH_DAY` | `--partition=short` | `--partition=day` | sbatch arguments of the jobs of up to one day; add `--account=…` or `--qos=…` where required. If the queue allows less than a day, add `--time=…` with what it allows |
| `CLUSTER_SBATCH_DAYS` | `--partition=medium` | `--partition=week` | the same for the few jobs of several days |
| `CLUSTER_CONDA_SETUP` | `module load miniconda/24.4.0-libmamba` | (empty) | what puts `conda` on PATH |
| `CLUSTER_CONDA_ENV` | `meeting01-build` | (empty) | the environment the install creates, with the compiler and the libraries; empty: use the system's |
| `CLUSTER_JOB_SETUP` | `module load gridunesp` | (empty) | what every job runs first |
| `CLUSTER_STAGER` | `job-nanny` | `own` | who copies a job's files to the node's disk and the results back |
| `CLUSTER_SCRATCH` | `/tmp` | `/tmp` | the node's own disk |

`own` is `_own_nanny.sh`: it keeps the rules of GridUnesp's `job-nanny` (periodic copies, a last copy also after a stop
signal, the command's exit code), so the job scripts are the same everywhere.

## What the cluster must have

| Needed | Why | If it is missing |
|---|---|---|
| Slurm with accounting (`sacct` answers) | the state of finished jobs is read from it | nothing here replaces it |
| `python3` 3.6 or newer on the login node | the sender and the status run there | ask for a module and put it in the login shell's profile |
| `rsync` on the login and compute nodes | every copy | |
| one home folder seen by all nodes | jobs start in the installed copy and load its libraries | |
| internet on the login node | the configure step downloads libraries | |
| conda, or a C++20 compiler (GCC 13) with cmake, ninja, ccache, autotools, OpenBLAS, FFTW3, HDF5, Eigen3, SQLite3 and zlib | the build | `local/Dockerfile` lists the Ubuntu packages |

A cluster that asks for a second factor at each login does not work with the command centre, which connects by itself.

## A new cluster, step by step

1. In the command centre: **Configurações… → Grid → Outro grid…**, a short name, then its name and address.
2. **Acesso ao grid**: the user, and a password or an ssh key. Enter once in a terminal first (`ssh user@address`) and
   check the machine's fingerprint; the centre refuses a machine nobody has accepted.
3. Back in **Grid**: **Salvar e examinar** lists the queues with their limits and says what does not match. Fill in the queues.
4. The grid's tab then shows the usual path: install, prepare, short trial, send, follow, fetch.

Without the window: copy `local.env` to `<name>.env` and edit it, write the login file (below), then

```bash
software/command_center/run.sh config --set cluster=<name>
software/command_center/run.sh config --examine
software/command_center/run.sh grid:deploy_networks --confirm
software/command_center/run.sh jobs guide
```

Without the centre at all: `CLUSTER_FILE=<description> GRIDUNESP_ENV_FILE=<login> gridunesp_deploy.sh`, then `sbatch` on
the cluster with the arguments of `CLUSTER_SBATCH_DAY`. The `#SBATCH --partition` lines in the job scripts name
GridUnesp's queues; the command line wins over them.

The login file (`chmod 600`). `GRIDUNESP_HOST` says whose it is, and it is refused for any other machine, so one
cluster's password is never offered to another:

```bash
GRIDUNESP_HOST=login.example.org
GRIDUNESP_USER=maria
GRIDUNESP_AUTH=key                     # or, instead of this line and the next: GRIDUNESP_PASSWORD='…'
GRIDUNESP_KEY=/home/maria/.ssh/id_ed25519
```

(The names begin with `GRIDUNESP_` because that was the only cluster when they were chosen.)

## Trying it without any cluster

```bash
scripts/pipeline/cluster/local_slurm.sh start     # a one-machine Slurm in a docker container
```

It has no modules, no conda and no job-nanny. The centre shows it as the grid "Slurm local". It is for checking the path, not
for the experiments: its results are real ones, computed on your processor.

## Numbers on another processor

The program is built with `-march=native`, so another processor gives slightly different numbers (measured cases:
[Reproducing the Thesis § 6.8](../../../.wiki/Tutorials/Reproducing-the-Thesis.md)). Never mix the results of two clusters
in one folder; fetching refuses to mix new
results with the committed ones.
