"""The sets of jobs the command centre can send to the grid.

A campaign is one experiment cut into tasks, each a one-CPU Slurm job. The tasks are listed from the
same files the jobs read (the profiles on disk, the phase list and the repetition rule of the job
scripts), so nothing here has to be kept in step by hand. A new phase, a new profile or a new *.sbatch
file shows up by itself: its place in the map comes from what its profiles declare (place_of), its
explanation too (explain.py), and its tables from the script that says after="<phase>" (discovery.py).
What only a person can add is a better name (PHASE_LABELS) and the question it answers (explain.py).
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, replace

import settings
from catalogue import NN

sys.path.insert(1, str(NN / "scripts/pipeline"))
import parameter_decisions  # noqa: E402

THESIS = "scripts/pipeline/thesis/thesis_gridunesp.sbatch"
WARM = "scripts/pipeline/thesis/thesis_warm_feature_cache.sbatch"
DEGRADED = "scripts/pipeline/thesis/thesis_warm_degraded_cache.sbatch"
LOSO = "scripts/pipeline/meeting01/01_meeting01_run_loso_gridunesp.sbatch"
WINDOW = "scripts/pipeline/meeting01/11_meeting01_window_gridunesp.sbatch"
WINDOWVAL = "scripts/pipeline/meeting01/12_meeting01_window_validation_gridunesp.sbatch"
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
    "pfneuron": "Escolha das redes de autenticação",
    "pfskip": "Teste das conexões residuais (sem tdBN)",
    "p00neuron": "Configurações do SNN-AE, base inteira",
    "p00depth": "Autoencoders com mais camadas, base inteira",
    "pfae": "Escolha dos autoencoders",
    "perfold": "Autenticação, base de Coretto",
    "pfbiomex": "Autenticação, BIOMEX-DB",
    "pftdbn": "Teste da normalização tdBN",
    "pflvl4": "EEG com a wavelet no nível 4",
    "pfext": "Fragilidade por família de extrator ao sussurro",
    "pfworld": "Disfonia simulada, base de Coretto",
    "pfbxworld": "Disfonia simulada, BIOMEX-DB",
    "phase00": "Seleção de características",
    "phase01": "Autenticação com configuração fixa, base de Coretto",
    "biomex": "Autenticação com configuração fixa, BIOMEX-DB",
    "world": "WORLD com configuração fixa, base de Coretto",
    "bxworld": "WORLD com configuração fixa, BIOMEX-DB",
    "p00lvl": "Nível da DTWPT: voz", "p00lvle": "Nível da DTWPT: EEG", "p00frm": "Teste dos quadros",
}

# The maps of the grid tab.
TRACKS = {"dobra": "Tese: escolha em cada dobra", "fixa": "Tese: configuração fixa", "preliminar": "Estudo preliminar", "outros": "Outros scripts"}
LOCAL = {"pilot", "smoke"}  # phases that were run on this machine and are not sent to the grid


def _decided_by():
    """{experiment: the ones whose result says whether it runs again}. The tests that choose a parameter: parameter_decisions.py."""
    found = {"phase00": ["p00lvl", "p00lvle", "p00frm"]}
    for decision in parameter_decisions.DECISIONS:
        for dependent in decision.dependents:
            # With `test`, the tables take the chosen value from the runs of the test: the experiment itself never
            # runs again, and the test comes after it (the window test starts from the main comparison).
            if not dependent.test:
                found.setdefault(dependent.key, []).append(decision.measured_by or decision.key)
    return {key: tuple(names) for key, names in found.items()}


DECIDED_BY = _decided_by()
TEXT = ("thesis:numbers", "thesis:pdf")
AFTER = {  # after phase00 the profiles of the other fixed phases are written again too, which only rebuild does
    "phase00": ("thesis:rebuild",), "p00depth": ("thesis:rebuild",), "p00neuron": ("thesis:rebuild",), "phase01": ("tables:fixed", "tables:significance", *TEXT),
    "biomex": ("tables:fixed", "tables:significance", *TEXT), "perfold": ("tables:perfold", "tables:significance", *TEXT),
    "pfbiomex": ("tables:perfold", "tables:significance", *TEXT), "pftdbn": ("tables:tdbn", *TEXT),
    "pflvl4": ("other_analysis:thesis_eeg_level_effect", *TEXT),
    "pfext": ("other_pipeline_thesis:24_thesis_extractor_fragility_report", *TEXT),
    **dict.fromkeys(("world", "bxworld", "pfworld", "pfbxworld"), ("tables:world", *TEXT)),
}
# Job scripts that need no code of their own here, only a better name than their file's.
DESCRIBED = {
    "00_meeting01_prevalidate_gridunesp.sbatch": {
        "label": "Pré-validação de outras redes", "results": "results/meeting01_prevalidation",
        "note": "Este experimento é uma tarefa só, com 16 processadores. Assim, todas as redes treinam na mesma máquina e os tempos podem ser comparados."},
}


@dataclass(frozen=True)
class Task:
    """One Slurm job: its name in the campaign, sbatch arguments, and environment."""

    name: str
    args: tuple
    env: dict
    proofs: tuple = ()  # the files it leaves when it ends well, relative to the program's folder: the watch on the cluster looks for them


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
    counted    how to count the finished parts of a running task whose job writes no "[progress]" line (grid_remote.progress)
    changed    when the files that define it last changed on this machine: an older installed copy does not have them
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
    changed: float = 0.0
    counted: dict = None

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


def read_profiles(phase):
    """{name: its content} of a phase's profiles, in order."""
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted((PROFILES / phase).glob("*.json"))}


def thesis_units(profiles, split):
    """The units of a phase, named as the job script names them."""
    return [unit for name, p in profiles.items()
            for unit in ([f"{name}.rep{k}" for k in range(p["experiment"]["repeats"])] if split else [name])]


def turned_on(profiles, block):
    """Whether some profile has this block enabled."""
    return any(p.get(block, {}).get("enabled") for p in profiles.values())


def reads_cache(profiles):
    """Whether some fold chooses among handcrafted features, which are the ones kept in the feature cache."""
    return any(c["feature_extraction"]["strategy"] == "handcrafted" for p in profiles.values()
               for c in p.get("selection", {}).get("extractor_candidates", ()))


def place_of(profiles):
    """(track, needs): where a phase goes in the maps, from what its profiles declare.

    The order is that of .wiki/Tutorials/Reproducing-the-Thesis.md section 6.3: a phase that chooses inside each fold
    reads the feature cache ("warm"); one that authenticates without choosing uses the winner of phase00.
    """
    if turned_on(profiles, "selection"):
        return "dobra", ("warm",) if reads_cache(profiles) else ()
    return "fixa", ("phase00",) if turned_on(profiles, "classifier") else ()


def _short_trial(tasks):
    """For a phase nobody described: the first task of each kind (the word after the prefix), at most 10, when it has many."""
    first = {}
    for task in tasks:
        first.setdefault("".join(task.name.split("_")[1:2]), task.name)
    chosen = tuple(first.values())[:10]
    return chosen if len(tasks) > 2 * len(chosen) else ()


def forgotten(known):
    """What was added and is not complete, in words: a phase the job scripts do not know, a script that follows no experiment."""
    listed = re.search(r"^for phase in \((.*?)\):", _script(WARM), re.M | re.S)
    if not listed:
        sys.exit(f"{WARM} no longer has its \"for phase in (...)\" line; campaigns.py reads it")
    found, sent, cached = [], thesis_phases(), set(re.findall(r"\w+", listed[1]))
    for folder in sorted(p for p in PROFILES.iterdir() if p.is_dir() and p.name not in LOCAL):
        sample = next(folder.glob("*.json"), None)
        if sample is None:
            continue
        if folder.name not in sent:
            found.append(f"A fase {folder.name} tem configurações, mas o grid ainda não sabe rodar essa fase. Acrescente o nome dela nas linhas SPLIT_REPEATS de {THESIS}.")
        elif reads_cache({"": json.loads(sample.read_text(encoding="utf-8"))}) and folder.name not in cached:
            found.append(f"A fase {folder.name} usa a memória das características, mas {WARM} não prepara os dados dela. Acrescente o nome da fase na lista que está nesse arquivo.")
    found += [f"{', '.join(names)} diz after=\"{key}\", mas não há experimento com esse nome (para ver os nomes, use run.sh jobs list)."
              for key, names in _followers().items() if key not in known]
    return found


def _done(phase, unit):
    """The mark the thesis job script writes after it finds every file of the unit."""
    return f"results/thesis/{phase}/.done/{unit}.done"


# Phases of many units of a few minutes: this many tasks, each running its units one after the other. A task is one
# place in the cluster's queue, and when the cluster is full a place costs more time than such a unit. The markers are
# the units' own, so a task sent again skips what is done, whichever task did it.
TOGETHER = {"phase00": 8, "p00depth": 6, "phase01": 12, "biomex": 8, "world": 10, "bxworld": 10}


def _together(phase, units, args):
    """The units of a phase shared out over TOGETHER[phase] tasks, neighbours apart, so that no task gets all the slow ones."""
    count = min(TOGETHER[phase], len(units))
    return tuple(Task(f"parte{i + 1}", args, {"THESIS_PHASE": phase, "THESIS_UNITS": ",".join(units[i::count])},
                      tuple(_done(phase, unit) for unit in units[i::count])) for i in range(count))


def _thesis_campaign(phase, split):
    profiles = read_profiles(phase)
    track, needs = place_of(profiles)
    if phase in reads_voices():
        needs = (*needs, "warmdegraded")
    # Every unit fits one day. The longest, BIOMEX-DB with 32 time steps, took 17.6 to 21.2 h (24 units, 2026-12-27); one
    # that passes the limit is sent again for several days by the watch (grid_remote.py) and goes on from its last fold.
    short = day()
    tasks = tuple(Task(unit, (*short, "--array=0-0"),
                       {"THESIS_PHASE": phase, "THESIS_UNITS": unit}, (_done(phase, unit),)) for unit in thesis_units(profiles, split))
    smoke = tuple(t.name for t in tasks if re.fullmatch(r"pfn_\w+_eegpron_dep\.rep0", t.name)) if phase in PHASE_LABELS else _short_trial(tasks)
    note = ""
    if phase == "p00neuron":  # its candidates are ranked against each other: one kind of machine for all
        tasks = (Task("todos", (*short, "--array=0-0"), {"THESIS_PHASE": phase, "THESIS_UNITS": None},
                      tuple(_done(phase, unit) for unit in thesis_units(profiles, split))),)
        note = "Todas as redes ficam numa tarefa só, para rodarem no mesmo tipo de máquina."
        track = "dobra"  # beside pfneuron, whose question it shares
    elif phase in TOGETHER:
        units = thesis_units(profiles, split)
        tasks, smoke = _together(phase, units, (*short, "--array=0-0")), ()
        note = f"São {len(units)} configurações divididas em {len(tasks)} tarefas. Cada tarefa roda as configurações dela uma depois da outra."
    elif "warm" in needs:
        note = "Antes dele, a memória das características precisa estar pronta e ter sido feita com o programa que está instalado agora."
    return Campaign(phase, PHASE_LABELS.get(phase, f"Fase nova: {phase}"), "thesis", THESIS, "thesis-run",
                    f"results/thesis/{phase}", tasks, smoke, None, note, track, needs, DECIDED_BY.get(phase, ()),
                    after=AFTER.get(phase, ()), changed=max((p.stat().st_mtime for p in (PROFILES / phase).glob("*.json")), default=0.0))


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
                    note="Calcula as características das gravações uma única vez e guarda no grid. Todos os experimentos deste mapa usam esses dados. "
                         "Depois de cada instalação do programa da tese, é preciso calcular tudo de novo. Leva cerca de 3 horas.")


def reads_voices():
    """The phases that read the altered voices made by DEGRADED, from the job script."""
    listed = re.search(r'case "\$PHASE" in\n\s*([\w|]+)\)\s*\n\s*export THESIS_DEGRADED_CACHE=', _script(THESIS))
    if not listed:
        sys.exit(f"{THESIS} no longer has its THESIS_DEGRADED_CACHE lines; campaigns.py reads the phases there")
    return listed[1].split("|")


def _degraded_campaign():
    code = re.search(r"<<'PY' >.*?\n(.*?)\nPY\n", _script(DEGRADED), re.S)
    if not code:
        sys.exit(f"{DEGRADED} no longer has the Python block that lists its voices; campaigns.py runs it")
    result = subprocess.run([sys.executable, "-"], input=code.group(1), capture_output=True, text=True, check=False, cwd=NN)
    if result.returncode or not result.stdout.strip():
        sys.exit(f"{DEGRADED}: could not list the voices: {result.stderr.strip()}")
    names = [path.rsplit("/", 1)[1].removesuffix(".json") for path in result.stdout.split()]
    return Campaign("warmdegraded", "Vozes com disfonia simulada", "thesis", DEGRADED, "thesis-warm-degraded", "",
                    tuple(Task(name, (*day(), f"--array={i}-{i}"), {}) for i, name in enumerate(names)), track="dobra", tied=True,
                    note="Altera cada voz em todos os graus de disfonia, uma única vez, e guarda no grid. Os experimentos da disfonia usam essas vozes prontas. Depois de "
                         "cada instalação do programa da tese, é preciso alterar tudo de novo.")


def _shell_list(script, name):
    """The words of a list a job script declares, as NAME=(a b c)."""
    match = re.search(rf"\b{name}=\(([^)]*)\)", _script(script))
    if not match:
        sys.exit(f"{script} no longer has its {name}=(...) line; campaigns.py reads it")
    return match[1].split()


def _appended_cells(script):
    """{array task: (length, dataset, fold)} of the blocks a window script appends after its first tasks (their APPEND_LENGTHS lines)."""
    text, cells = _script(script), {}
    for start, end, block in re.findall(r"\belif \(\( t >= (\d+) && t < (\d+) \)\); then\n(.*?)(?=\nel)", text, re.S):
        lengths = re.search(r"\bAPPEND_LENGTHS=\(([^)]*)\)", block)
        if not lengths:
            continue
        own = re.search(r"\bAPPEND_DATASETS=\(([^)]*)\)", block)
        datasets = own[1].split() if own else _shell_list(script, "DATASETS")
        several = re.search(r"\bF=\$\(\( k % (\d+) \)\)", block)
        single = re.search(r"\bF=(\d+)", block)
        if not (several or single):
            raise ValueError(f"{script}: tasks {start}-{end} no longer say their fold (F=...); campaigns.py reads it")
        folds = range(int(several[1])) if several else (int(single[1]),)
        block_cells = [(int(m), d, f) for m in lengths[1].split() for d in datasets for f in folds]
        if len(block_cells) != int(end) - int(start):
            raise ValueError(f"{script}: tasks {start}-{end} are {int(end) - int(start)}, but their lists give {len(block_cells)}")
        cells.update(enumerate(block_cells, int(start)))
    if not cells:
        raise ValueError(f"{script} no longer has its APPEND_LENGTHS blocks; campaigns.py reads them")
    return cells


def _window_cells():
    """{array task: (length, dataset, fold, repetition)} of WINDOW, read from the sbatch; repetition 0 = all of them in one job."""
    text = _script(WINDOW)
    lengths = [int(x) for x in _shell_list(WINDOW, "LENGTHS")]
    extra = [int(x) for x in _shell_list(WINDOW, "EXTRA_LENGTHS")]
    datasets = _shell_list(WINDOW, "DATASETS")
    ref = re.search(r"\bif \(\( t == 24 \)\); then M=(\d+); DS=(\w+); F=(\d+)", text)
    if not ref:
        raise ValueError(f"{WINDOW} no longer has its task 24 line (M=...; DS=...; F=...); restore it so campaigns.py can derive the window cells")
    bound = re.search(r"\belif \(\( t >= 25 && t < (\d+) \)\);", text)
    split = re.search(r"\bSPLIT_LENGTH=(\d+); REPEATS=(\d+)", text)
    if not split:
        raise ValueError(f"{WINDOW} no longer has its SPLIT_LENGTH=...; REPEATS=... line; restore it so campaigns.py can derive the window cells")
    if not bound:
        raise ValueError(f"{WINDOW} no longer has its extra-task bound (t >= 25 && t < N); restore it so campaigns.py can derive the window cells")
    expected = int(bound[1])
    folds = (2, 3, 4, 5)
    cells = [(m, d, f) for m in lengths for d in datasets for f in folds]
    cells.append((int(ref[1]), ref[2], int(ref[3])))
    cells.extend((m, d, f) for m in extra for d in datasets for f in folds)
    if len(cells) != expected:
        raise ValueError(f"{WINDOW} parsed {len(cells)} window tasks, expected {expected} (0..{expected - 1}); check LENGTHS, EXTRA_LENGTHS, DATASETS, task 24 and the upper bound")
    together = {t: (*cell, 0) for t, cell in enumerate(cells) if cell[0] != int(split[1])}
    apart = [(int(split[1]), d, f, k) for d in datasets for f in folds for k in range(1, int(split[2]) + 1)]
    appended = {t: (*cell, 0) for t, cell in _appended_cells(WINDOW).items()}
    return {**together, **dict(enumerate(apart, expected)), **appended}


def _windowval_cells():
    """{array task: (length, dataset, fold)} of WINDOWVAL, read from the sbatch."""
    lengths = [int(x) for x in _shell_list(WINDOWVAL, "LENGTHS")]
    datasets = _shell_list(WINDOWVAL, "DATASETS")
    folds = [int(x) for x in _shell_list(WINDOWVAL, "FOLDS")]
    if not (lengths and datasets and folds):
        raise ValueError(f"{WINDOWVAL} has an empty LENGTHS, DATASETS or FOLDS list; restore it so campaigns.py can derive windowval cells")
    first = [(m, d, f) for m in lengths for d in datasets for f in folds]
    return {**dict(enumerate(first)), **_appended_cells(WINDOWVAL)}


def _memory(dataset):
    """More memory than the job scripts ask (4 GB) for the two large bases: cut in 64-sample windows, AudioMNIST passed it while loading."""
    return ("--mem=16G",) if dataset in ("audiomnist", "siena") else ()


def _window_task(number, length, dataset, fold, repetition):
    """One task of the window test; a repetition sent alone leaves its files in a folder of its own."""
    tag, name = f"meeting01_window{length}_{dataset}_fold{fold}", f"M{length}_{dataset}_dobra{fold}"
    folder = f"results/meeting01_window_parts/{tag}/run{repetition}" if repetition else "results/meeting01_window"
    return Task(f"{name}_rep{repetition}" if repetition else name, (*day(), *_memory(dataset), f"--array={number}-{number}"), {},
                (f"{folder}/{tag}_comparative_metrics.csv",))


def _paper_campaigns():
    count = re.search(r"^ARRAY_FOLDS=(\d+)", _script(LOSO), re.M)
    if not count:
        sys.exit(f"{LOSO} no longer has its ARRAY_FOLDS line; campaigns.py reads it")
    folds = [(d, f) for d in _shell_list(LOSO, "ARRAY_DATASETS") for f in range(int(count[1]))]
    loso = tuple(Task(f"{d}_dobra{f}", (*day(), "--cpus-per-task=1", f"--array={t}-{t}"), {"RESUME": None})
                 for t, (d, f) in enumerate(folds))
    cells = _window_cells()
    window = tuple(_window_task(t, *cell) for t, cell in cells.items())
    val_cells = _windowval_cells()
    profiles = list((NN / "src/experiments/meeting01/profiles").glob("meeting01-window*.json"))
    changed = {script: max(p.stat().st_mtime for p in (NN / script, *profiles)) for script in (WINDOW, WINDOWVAL)}
    windowval = tuple(Task(f"M{m}_{d}_dobra{f}", (*day(), *_memory(d), f"--array={t}-{t}"), {})
                      for t, (m, d, f) in val_cells.items())
    return (Campaign("loso", "Estudo preliminar: comparação principal", "meeting01", LOSO, "meeting01-loso",
                     "results/meeting01", loso, retry_env={"RESUME": "1"}, note=f"São {len(loso)} tarefas, e cada uma leva de 3 a 6 horas.", track="preliminar",
                     after=("documents:paper_data", "documents:paper", *TEXT)),
            Campaign("window", "Estudo preliminar: tamanho da janela", "meeting01", WINDOW, "meeting01-loso",
                     "results/meeting01_window", window, note=f"São {len(window)} tarefas. Nas janelas de 1024 amostras, cada repetição é uma tarefa separada, e o grid junta as 5 repetições no fim.",
                     track="preliminar", changed=changed[WINDOW]),
            Campaign("windowval", "Estudo preliminar: medida da janela", "meeting01", WINDOWVAL, "meeting01-loso-windowval",
                     "results/meeting01_window/validation", windowval, smoke=("M128_fsdd_dobra2",),
                     note=f"São {len(windowval)} tarefas. Cada uma faz cerca de 15 treinos para cada uma das duas redes e não olha o erro de teste.",
                     track="preliminar", needs=("loso", "window"), changed=changed[WINDOWVAL],
                     # the program writes one "DONE" line per training: 5 choices x 3 seeds x 2 networks
                     counted={"pattern": r"\sDONE\s", "total": 30, "word": "treinos"}))


def _only_folder(text):
    """The results folder a job script names, when it names only one."""
    folders = set(re.findall(r"\bresults/\w+(?:/\w+)*", text))
    return folders.pop() if len(folders) == 1 else ""


def _followers():
    """{experiment: the commands of the scripts that say they come after it}."""
    import discovery  # as below
    later = {}
    for group, content in discovery.groups().items():
        for name, target in content.targets.items():
            for key in target.follows:
                later.setdefault(key, []).append(f"{group}:{name}")
    return later


def _with_their_tables(found):
    """Add to each experiment the commands of its followers."""
    later = _followers()
    return [replace(c, after=(*(a for a in c.after if a not in TEXT), *later[c.key], *(TEXT if c.program == "thesis" or c.after else ())))
            if c.key in later else c for c in found]


def _new_campaigns():
    """One campaign for each job script (*.sbatch) this file does not describe, sent as its header says."""
    import discovery  # here, because only this function needs it
    found = []
    for path in discovery.listed("*.sbatch"):
        script = str(path.relative_to(NN)) if NN in path.parents else ""
        if not script or script in (THESIS, WARM, DEGRADED, LOSO, WINDOW, WINDOWVAL) or set(path.relative_to(NN).parts[:-1]) & discovery.SKIP_FOLDERS:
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
        own = discovery.described(path)
        about = DESCRIBED.get(path.name, {
            "label": own.get("label", f"Script {path.name}"), "results": own.get("results", _only_folder(text)),
            "note": "A central encontrou este programa no repositório. Ele será enviado com este comando: "
                    + " ".join([*(f"{k}={v}" for k, v in environment.items()), "sbatch", *arguments, path.name])})
        key = re.sub(r"\W", "_", path.stem)
        found.append(Campaign(key, about["label"], "thesis" if "/thesis/" in script else "meeting01", script, name.group(1) if name else path.stem,
                              about["results"], (Task("todos", arguments, environment),), note=about["note"],
                              track="preliminar" if "meeting01" in script else "outros", decided_by=DECIDED_BY.get(key, ()), changed=path.stat().st_mtime))
    return found


def load():
    """{key: Campaign}, the current ones first."""
    phases = thesis_phases()
    order = [p for p in PHASE_LABELS if p in phases] + sorted(set(phases) - set(PHASE_LABELS))
    found = [_warm_campaign(), _degraded_campaign(), *(_thesis_campaign(p, phases[p]) for p in order if (PROFILES / p).is_dir()), *_paper_campaigns(), *_new_campaigns()]
    found = _with_their_tables(found)
    first = ("warm", "pfneuron", "pfskip", "p00neuron", "loso", "window", "windowval")
    found.sort(key=lambda c: first.index(c.key) if c.key in first else len(first))
    return {c.key: c for c in found}
