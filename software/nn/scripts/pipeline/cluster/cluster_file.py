#!/usr/bin/env python3
"""cluster_file.py -- reads, checks and writes the description of a Slurm cluster (<name>.env in this folder).

    python3 scripts/pipeline/cluster/cluster_file.py scripts/pipeline/cluster/gridunesp.env

A description says how one cluster differs from another, so that the install and the job scripts can run on any of
them. It holds no user and no password, so it belongs in git: the runs of the thesis stay reproducible elsewhere.
The shell half is _cluster.sh, which sources the same file; one KEY='value' per line, quoted as shlex.quote does.
Every key is required (an empty value has to be written down): a missing one is an error, never a default.

What every cluster must have: Slurm with accounting (sacct), python3 3.6 or newer on the login node, rsync on the
login and compute nodes, a home folder that both see, internet on the login node (the build fetches libraries),
and either conda or a compiler with C++20 and the libraries listed in README.md of this folder.
"""
import re
import shlex
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
PARTITION = r"(?:.*\s)?--partition=[\w.,-]+(?:\s.*)?"
KEYS = {  # key: (what it says, pattern of the whole value)
    "CLUSTER_NAME": ("name shown to people", r"[^'\n]+"),
    "CLUSTER_HOST": ("address of the login node", r"[\w.-]+"),
    "CLUSTER_PORT": ("ssh port", r"\d{1,5}"),
    "CLUSTER_JOB_SETUP": ("shell command every job runs first; empty: none", r"[^\n]*"),
    "CLUSTER_CONDA_SETUP": ("shell command that puts conda on PATH; empty: it already is, or there is no conda", r"[^\n]*"),
    "CLUSTER_CONDA_ENV": ("conda environment with the compiler and the libraries, made by the install; empty: use the system's", r"[\w.-]*"),
    "CLUSTER_SBATCH_DAY": ("sbatch arguments of jobs of up to one day: partition, and account or qos where required", PARTITION),
    "CLUSTER_SBATCH_DAYS": ("the same, for jobs of several days", PARTITION),
    "CLUSTER_STAGER": ("who copies a job's files to the node and back: job-nanny (GridUnesp's) or own (_own_nanny.sh)", r"job-nanny|own"),
    "CLUSTER_SCRATCH": ("folder on the compute node for a job's working files", r"/[\w./-]*"),
}


class ClusterError(ValueError):
    """A description that cannot be used; the message says which line and why."""


def check(values, where="description"):
    """Refuse a description with a key missing, unknown or malformed; return it."""
    missing, unknown = sorted(set(KEYS) - set(values)), sorted(set(values) - set(KEYS))
    problems = [f"missing {', '.join(missing)} (write an empty value when there is none)"] if missing else []
    problems += [f"unknown {', '.join(unknown)}"] if unknown else []
    if problems:
        raise ClusterError(f"{where}: {'; '.join(problems)}")
    for key, value in values.items():
        meaning, pattern = KEYS[key]
        if not re.fullmatch(pattern, value):
            raise ClusterError(f"{where}: {key}={value!r} is not valid ({meaning})")
    return values


def read(path):
    """{key: value} of a description file, checked."""
    values = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, equals, value = line.partition("=")
        words = shlex.split(value) if equals else []
        if not equals or len(words) != 1:  # several words: the shell would run the second as a command
            raise ClusterError(f"{path}:{number}: expected KEY='value', got {line!r}")
        values[key] = words[0]
    return check(values, str(path))


def write(path, values):
    """Write a description, each line under its meaning."""
    check(values, str(path))
    Path(path).write_text("".join(f"# {meaning}\n{key}={shlex.quote(values[key])}\n" for key, (meaning, _) in KEYS.items()), encoding="utf-8")


def names():
    """The clusters described in this folder."""
    return sorted(p.stem for p in FOLDER.glob("*.env"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        for name, text in read(sys.argv[1]).items():
            print(f"{name:20} {text or '(empty)'}")
    except (ClusterError, OSError) as error:
        sys.exit(f"cluster_file.py: {error}")
