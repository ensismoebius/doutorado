"""The sets of jobs the command centre can send to the grid.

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

import settings
from catalogue import NN

THESIS = "scripts/pipeline/thesis/thesis_gridunesp.sbatch"
WARM = "scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch"
LOSO = "scripts/pipeline/meeting01/01_meeting01_run_loso_gridunesp.sbatch"
WINDOW = "scripts/pipeline/meeting01/11_meeting01_window_gridunesp.sbatch"
PROFILES = NN / "src/experiments/thesis/profiles"
# Each program: the setting with its folder, the stamp gridunesp_deploy.sh leaves when it is installed, the command that installs it.
PROGRAMS = {"thesis": ("thesis_folder", "SOURCE_REVISION.thesis.built", "grid:deploy_networks"),
            "meeting01": ("paper_folder", "SOURCE_REVISION.built", "grid:deploy_paper")}


def day(limit="1-00:00:00"):
    """sbatch arguments of a job of up to one day on the chosen grid. What its description says about time wins."""
    return (f"--time={limit}", *shlex.split(settings.cluster()["CLUSTER_SBATCH_DAY"]))


def days(limit="3-00:00:00"):
    """The same, for a job of several days."""
    return (f"--time={limit}", *shlex.split(settings.cluster()["CLUSTER_SBATCH_DAYS"]))


PHASE_LABELS = {
    "pfneuron": "Escolha da configuração das redes: autenticação",
    "p00neuron": "Escolha da configuração das redes: SNN-AE",
    "perfold": "Autenticação, base de Coretto",
    "pfbiomex": "Autenticação, BIOMEX-DB",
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

# The maps of the grid tab.
TRACKS = {"dobra": "Tese: escolha em cada dobra", "fixa": "Tese: configuração fixa", "preliminar": "Estudo preliminar", "outros": "Outros scripts"}
# The order of the phases (.wiki/Tutorials/Reproducing-the-Thesis.md section 6.3). The per-fold phases read the
# feature cache ("warm") and refuse to run without it.
NEEDS = {"phase01": ("phase00",), "biomex": ("phase00",), "world": ("phase00",), "bxworld": ("phase00",)}
DECIDED_BY = {"phase00": ("p00lvl", "p00lvle", "p00frm"), **dict.fromkeys(("perfold", "pfbiomex", "pfworld", "pfbxworld"), ("pfneuron",))}
TEXT = ("thesis:numbers", "thesis:pdf")
AFTER = {  # after phase00 the profiles of the other fixed phases are written again too, which only rebuild does
    "phase00": ("thesis:rebuild",), "phase01": ("tables:fixed", "tables:significance", *TEXT),
    "biomex": ("tables:fixed", "tables:significance", *TEXT), "perfold": ("tables:perfold", "tables:significance", *TEXT),
    "pfbiomex": ("tables:perfold", "tables:significance", *TEXT), "pftdbn": ("tables:tdbn", *TEXT),
    **dict.fromkeys(("world", "bxworld", "pfworld", "pfbxworld"), ("tables:world", *TEXT)),
}
# Job scripts that need no code of their own here, only a better name than their file's.
DESCRIBED = {
    "00_meeting01_prevalidate_gridunesp.sbatch": {
        "label": "Pré-validação das redes de sequência", "results": "results/meeting01_prevalidation",
        "note": "Um trabalho só, com 16 processadores: compara o tempo de treino das redes na mesma máquina."},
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

    program    whose installed copy it runs from (PROGRAMS)
    job_name   the prefix the deploy script and thesis_grid_watch.sh recognise
    results    the folder it writes, relative to software/nn
    smoke      the tasks of a short trial, to send before the rest
    retry_env  extra environment when a failed task is sent again
    track      the map it is drawn in (TRACKS)
    needs      campaigns that must have ended first: without them the tasks refuse to run
    decided_by campaigns whose result says whether this one has to run again
    tied       what it leaves on the cluster serves only the copy of the program that made it
    after      the commands (group:target) that turn its results into tables, in order
    """

    key: str
    label: str
    program: str
    script: str
    job_name: str
    results: str
    tasks: tuple
    smoke: tuple = ()
    retry_env: dict = None
    note: str = ""
    track: str = "outros"
    needs: tuple = ()
    decided_by: tuple = ()
    tied: bool = False
    after: tuple = ()

    @property
    def folder(self):
        """The installed copy it runs from, under the home folder on the cluster."""
        return settings.load()[PROGRAMS[self.program][0]]

    @property
    def stamp(self):
        """The file a finished install of its program leaves in the folder."""
        return f"out/build/max-performance/{PROGRAMS[self.program][1]}"

    @property
    def install(self):
        """The command that installs its program."""
        return PROGRAMS[self.program][2]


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


def _per_fold(phase):
    """Whether a phase chooses inside each fold, and so reads the feature cache."""
    return phase == "perfold" or phase.startswith("pf")


def _thesis_campaign(phase, split):
    # BIOMEX-DB with 32 time steps can pass the one-day limit (the header of the job script).
    short, long = day(), days()
    tasks = tuple(Task(unit, (*(long if unit.startswith("pfbxn_t32_") else short), "--array=0-0"),
                       {"THESIS_PHASE": phase, "THESIS_UNITS": unit}) for unit in thesis_units(phase, split))
    smoke = tuple(t.name for t in tasks if re.fullmatch(r"pfn_\w+_eegpron_dep\.rep0", t.name))
    note = ""
    if phase == "p00neuron":  # its candidates are ranked against each other: one kind of machine for all
        tasks = (Task("todos", (*short, "--array=0-0"), {"THESIS_PHASE": phase, "THESIS_UNITS": None}),)
        note = "Vai num trabalho só, para todas as redes rodarem no mesmo tipo de máquina."
    elif _per_fold(phase):
        note = "Só funciona depois da memória das características, feita com o mesmo programa instalado."
    return Campaign(phase, PHASE_LABELS.get(phase, phase), "thesis", THESIS, "thesis-run",
                    f"results/thesis/{phase}", tasks, smoke, None, note, "dobra" if _per_fold(phase) or phase == "p00neuron" else "fixa",
                    ("warm",) if _per_fold(phase) else NEEDS.get(phase, ()), DECIDED_BY.get(phase, ()),
                    after=AFTER.get(phase, ()))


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
    tasks = tuple(Task(f"grupo{i}", (*day("0-08:00:00"), f"--array={i}-{i}"),
                       {"THESIS_WARM_GROUPS": str(count)}) for i in range(count))
    return Campaign("warm", "Memória das características", "thesis", WARM, "thesis-warm", "", tasks, track="dobra", tied=True,
                    note="Calcula uma vez as características que todas as fases deste mapa leem. Fica no grid. "
                         "Precisa ser refeita depois de cada instalação do programa da tese. Leva cerca de 3 h.")


def _paper_campaigns():
    folds = [(d, f) for d in ("fsdd", "audiomnist", "eegmmidb", "siena") for f in range(6)]
    loso = tuple(Task(f"{d}_dobra{f}", (*day(), "--cpus-per-task=1", f"--array={t}-{t}"), {"RESUME": None})
                 for t, (d, f) in enumerate(folds))
    cells = [(m, d, f) for m in (128, 512, 1024) for d in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5)] + [(256, "fsdd", 2)]
    window = tuple(Task(f"M{m}_{d}_dobra{f}", (*(days() if m == 1024 else day()), f"--array={t}-{t}"), {})
                   for t, (m, d, f) in enumerate(cells))
    return (Campaign("loso", "Estudo preliminar: comparação principal", "meeting01", LOSO, "meeting01-loso",
                     "results/meeting01", loso, retry_env={"RESUME": "1"}, note="24 tarefas de 3 a 6 h.", track="preliminar",
                     decided_by=("00_meeting01_prevalidate_gridunesp",), after=("documents:paper_data", "documents:paper", *TEXT)),
            Campaign("window", "Estudo preliminar: tamanho da janela", "meeting01", WINDOW, "meeting01-loso",
                     "results/meeting01_window", window, note="25 tarefas; as de 1024 amostras são as mais longas.",
                     track="preliminar"))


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
        limit = re.search(r"^#SBATCH --time=(\S+)", text, re.M)
        if limit:  # its header names a queue of GridUnesp: say the chosen grid's instead
            queue = days if "-" in limit[1] and limit[1] != "1-00:00:00" and int(limit[1].split("-")[0]) else day
            arguments = (*queue(limit[1]), *arguments)
        about = DESCRIBED.get(path.name, {
            "label": f"Script {path.name}", "results": "",
            "note": "Encontrado no repositório. Será enviado assim: "
                    + " ".join([*(f"{k}={v}" for k, v in environment.items()), "sbatch", *arguments, path.name])})
        found.append(Campaign(re.sub(r"\W", "_", path.stem), about["label"], "meeting01", script, name.group(1) if name else path.stem,
                              about["results"], (Task("todos", arguments, environment),), note=about["note"],
                              track="preliminar" if "meeting01" in script else "outros"))
    return found


def load():
    """{key: Campaign}, the current ones first."""
    phases = thesis_phases()
    order = [p for p in PHASE_LABELS if p in phases] + sorted(set(phases) - set(PHASE_LABELS))
    found = [_warm_campaign(), *(_thesis_campaign(p, phases[p]) for p in order if (PROFILES / p).is_dir()), *_paper_campaigns(), *_new_campaigns()]
    first = ("warm", "pfneuron", "p00neuron", "loso", "window")
    found.sort(key=lambda c: first.index(c.key) if c.key in first else len(first))
    return {c.key: c for c in found}
