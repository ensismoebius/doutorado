"""The sets of jobs the command centre can send to GridUnesp.

A campaign is one experiment cut into tasks, each a one-CPU Slurm job. The tasks are listed from the
same files the jobs read (the profiles on disk, the phase list and the repetition rule of the job
scripts), so nothing here has to be kept in step by hand. A new phase, a new profile or a new *.sbatch
file shows up by itself.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass

from catalogue import NN

THESIS = "scripts/pipeline/thesis/thesis_gridunesp.sbatch"
WARM = "scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch"
LOSO = "scripts/pipeline/meeting01/01_meeting01_run_loso_gridunesp.sbatch"
WINDOW = "scripts/pipeline/meeting01/11_meeting01_window_gridunesp.sbatch"
PROFILES = NN / "src/experiments/thesis/profiles"
THESIS_FOLDER, PAPER_FOLDER = "software/nn_neuron", "software/nn"
SHORT = ("--partition=short", "--time=1-00:00:00")
LONG = ("--partition=medium", "--time=3-00:00:00")

PHASE_LABELS = {
    "pfneuron": "Escolha da configuração das redes: autenticação",
    "p00neuron": "Escolha da configuração das redes: SNN-AE",
    "perfold": "Autenticação, base de Coretto (escolha em cada dobra)",
    "pfbiomex": "Autenticação, BIOMEX-DB (escolha em cada dobra)",
    "pftdbn": "Teste da normalização tdBN",
    "pfworld": "Disfonia simulada (WORLD), base de Coretto",
    "pfbxworld": "Disfonia simulada (WORLD), BIOMEX-DB",
    "phase00": "Seleção de características",
    "phase01": "Autenticação com configuração fixa, base de Coretto",
    "biomex": "Autenticação com configuração fixa, BIOMEX-DB",
    "world": "WORLD com configuração fixa, base de Coretto",
    "bxworld": "WORLD com configuração fixa, BIOMEX-DB",
    "p00lvl": "Nível da DTWPT: voz", "p00lvle": "Nível da DTWPT: EEG", "p00frm": "Teste dos quadros",
}


@dataclass(frozen=True)
class Task:
    """One Slurm job: its name in the campaign, sbatch arguments, and environment."""

    name: str
    args: tuple
    env: dict


@dataclass(frozen=True)
class Campaign:
    """An experiment on the cluster.

    folder     the installed copy it runs from, under the home folder on the cluster
    job_name   the prefix the deploy script and thesis_grid_watch.sh recognise
    results    the folder it writes, relative to software/nn
    smoke      the tasks of a short trial, to send before the rest
    retry_env  extra environment when a failed task is sent again
    """

    key: str
    label: str
    folder: str
    script: str
    job_name: str
    results: str
    tasks: tuple
    smoke: tuple = ()
    retry_env: dict = None
    note: str = ""


def _script(path):
    return (NN / path).read_text(encoding="utf-8")


def thesis_phases():
    """{phase: whether each repetition is its own unit}, read from the job script."""
    found = {}
    for names, split in re.findall(r"^\s*([\w|]+)\)\s*SPLIT_REPEATS=([01])", _script(THESIS), re.M):
        found.update(dict.fromkeys(names.split("|"), split == "1"))
    if not found:
        sys.exit(f"{THESIS} no longer has its SPLIT_REPEATS lines; campaigns.py reads them")
    return found


def thesis_units(phase, split):
    """The units of a phase, named as the job script names them."""
    units = []
    for path in sorted((PROFILES / phase).glob("*.json")):
        repeats = json.loads(path.read_text(encoding="utf-8"))["experiment"]["repeats"]
        units += [f"{path.stem}.rep{k}" for k in range(repeats)] if split else [path.stem]
    return units


def _thesis_campaign(phase, split):
    # BIOMEX-DB with 32 time steps can pass the one-day limit (the header of the job script).
    tasks = tuple(Task(unit, (*(LONG if unit.startswith("pfbxn_t32_") else SHORT), "--array=0-0"),
                       {"THESIS_PHASE": phase, "THESIS_UNITS": unit}) for unit in thesis_units(phase, split))
    smoke = tuple(t.name for t in tasks if re.fullmatch(r"pfn_\w+_eegpron_dep\.rep0", t.name))
    note = ""
    if phase == "p00neuron":  # its candidates are ranked against each other: one kind of machine for all
        tasks = (Task("todos", (*SHORT, "--array=0-0"), {"THESIS_PHASE": phase, "THESIS_UNITS": None}),)
        note = "Vai num trabalho só, para todas as redes rodarem no mesmo tipo de máquina."
    elif phase == "perfold" or phase.startswith("pf"):
        note = "Só funciona depois da memória das características, feita com o mesmo programa instalado."
    return Campaign(phase, PHASE_LABELS.get(phase, phase), THESIS_FOLDER, THESIS, "thesis-run",
                    f"results/thesis/{phase}", tasks, smoke, None, note)


def warm_groups():
    """The groups of the feature cache job, listed by the job script's own Python."""
    code = re.search(r"<<'PY' \|\|\n(.*?)\nPY\n", _script(WARM), re.S)
    if not code:
        sys.exit(f"{WARM} no longer has the Python block that lists its groups; campaigns.py runs it")
    result = subprocess.run([sys.executable, "-", str(PROFILES)], input=code.group(1), capture_output=True, text=True, check=False)
    if result.returncode:
        sys.exit(f"{WARM}: could not list the groups: {result.stderr.strip()}")
    return result.stdout.split()


def _warm_campaign():
    count = len(warm_groups())
    tasks = tuple(Task(f"grupo{i}", ("--partition=short", "--time=0-08:00:00", f"--array={i}-{i}"),
                       {"THESIS_WARM_GROUPS": str(count)}) for i in range(count))
    return Campaign("warm", "Memória das características (antes das fases da tese)", THESIS_FOLDER, WARM, "thesis-warm",
                    "results/thesis/feature_cache", tasks,
                    note="Uma vez depois de cada instalação do programa da tese. Leva cerca de 3 h.")


def _paper_campaigns():
    folds = [(d, f) for d in ("fsdd", "audiomnist", "eegmmidb", "siena") for f in range(6)]
    loso = tuple(Task(f"{d}_dobra{f}", (*SHORT, "--cpus-per-task=1", f"--array={t}-{t}"), {"RESUME": None})
                 for t, (d, f) in enumerate(folds))
    cells = [(m, d, f) for m in (128, 512, 1024) for d in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5)] + [(256, "fsdd", 2)]
    window = tuple(Task(f"M{m}_{d}_dobra{f}", (*(LONG if m == 1024 else SHORT), f"--array={t}-{t}"), {})
                   for t, (m, d, f) in enumerate(cells))
    return (Campaign("loso", "Estudo preliminar: comparação principal", PAPER_FOLDER, LOSO, "meeting01-loso",
                     "results/meeting01", loso, retry_env={"RESUME": "1"}, note="24 tarefas de 3 a 6 h."),
            Campaign("window", "Estudo preliminar: tamanho da janela", PAPER_FOLDER, WINDOW, "meeting01-loso",
                     "results/meeting01_window", window, note="25 tarefas; as de 1024 amostras são as mais longas."))


def _new_campaigns():
    """One campaign for each job script (*.sbatch) this file does not describe, sent as its header says."""
    import discovery  # here, because only this function needs it
    found = []
    for path in discovery.listed("*.sbatch"):
        script = str(path.relative_to(NN)) if NN in path.parents else ""
        if not script or script in (THESIS, WARM, LOSO, WINDOW) or set(path.relative_to(NN).parts[:-1]) & discovery.SKIP_FOLDERS:
            continue
        text = path.read_text(encoding="utf-8")
        usage = re.search(rf"^#\s+((?:[A-Z_]+=\S+\s+)*)sbatch\s+(.*?)\S*{re.escape(path.name)}", text, re.M)
        environment = dict(e.split("=", 1) for e in usage.group(1).split()) if usage else {}
        arguments = tuple(shlex.split(usage.group(2))) if usage else ()
        name = re.search(r"^#SBATCH --job-name=(\S+)", text, re.M)
        found.append(Campaign(re.sub(r"\W", "_", path.stem), f"Script {path.name}", PAPER_FOLDER, script,
                              name.group(1) if name else path.stem, "", (Task("todos", arguments, environment),),
                              note="Encontrado no repositório. Será enviado assim: "
                                   + " ".join([*(f"{k}={v}" for k, v in environment.items()), "sbatch", *arguments, path.name])))
    return found


def load():
    """{key: Campaign}, the current ones first."""
    phases = thesis_phases()
    order = [p for p in PHASE_LABELS if p in phases] + sorted(set(phases) - set(PHASE_LABELS))
    found = [_warm_campaign(), *(_thesis_campaign(p, phases[p]) for p in order if (PROFILES / p).is_dir()), *_paper_campaigns(), *_new_campaigns()]
    first = ("warm", "pfneuron", "p00neuron", "loso", "window")
    found.sort(key=lambda c: first.index(c.key) if c.key in first else len(first))
    return {c.key: c for c in found}
