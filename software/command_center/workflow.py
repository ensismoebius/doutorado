"""The order of the work on the grid: the steps of each experiment, which are done, and what comes next.

    install ─► prepare ─► short trial ─► send ─► run ─► bring home ─► tables
    (each experiment has only the steps that apply to it)

Nothing here talks to the cluster or draws: it turns facts (a Snapshot) into Steps. The window
(flow_view.py, grid_panel.py) and `run.sh jobs guide` both show these same Steps, so what a person is
told to do next is decided, and tested, in one place.

State of a step, and of a whole experiment:

    done     it ended
    before   it was done before the command centre existed: the results are committed
    running  the grid is working on it
    waiting  it goes on by itself as soon as there is room
    ready    it is the author's turn
    failed   something went wrong and needs a decision
    locked   an earlier step has to end first
    absent   nothing to run for it yet
"""
from __future__ import annotations

import collections
import hashlib
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import campaigns
import discovery
import engine
import explain
import grid
import guide_state
import names_on_screen
import parameter_decisions
import stopping_rule
from campaigns import TRACKS
from catalogue import NN, REPO

sys.path.insert(1, str(NN / "scripts/pipeline/thesis"))
import unit_results  # noqa: E402

WORDS = {"done": "pronta", "before": "feita antes", "running": "em andamento", "waiting": "esperando", "ready": "sua vez",
         "failed": "precisa de atenção", "locked": "ainda não", "absent": "ainda não existe"}

# The steps that this machine does; the others happen on the cluster, whether this machine is on or not.
ON_THIS_MACHINE = ("install", "fetch", "tables")
HERE, THERE = "neste computador", "no grid (este computador pode ficar desligado)"
SENDER = "programa de envio"  # grid_remote.py's loop: it runs on the cluster's login node, not in the window


@dataclass(frozen=True)
class Step:
    """One step of an experiment.

    fact    where it is, in a few words (on the card)
    help    what it does and what to do about it (shown when the card is chosen)
    action  what its button does (a method of the grid tab), or "" when there is nothing to press
    button  the button's text
    share   how much of it is done, 0 to 1, or None when that means nothing
    """

    key: str
    title: str
    state: str
    fact: str
    help: str
    action: str = ""
    button: str = ""
    share: float = None


@dataclass(frozen=True)
class Snapshot:
    """Everything the steps depend on, at one moment.

    answer     what the cluster said (grid.status)
    known      {key: Campaign}
    committed  the keys of the experiments whose results are in git (none for who chose, in the guide, to run them again)
    fetched    grid.fetched()
    history    engine.read_history()
    rebuilt    {key: when its tables were made again after its results arrived, whoever ran the commands}
    chosen     how each result stands towards the parameter tests (parameter_decisions.State)
    unread     why that could not be read, or ""
    outdated   {key: why}: the experiments whose results here were not made with the profiles of today, or whose trainings stopped
               by another threshold (stopping_rule.py)
    """

    answer: dict
    known: dict
    committed: frozenset
    fetched: dict
    history: dict
    rebuilt: dict = field(default_factory=dict)
    chosen: tuple = ()
    unread: str = ""
    outdated: dict = field(default_factory=dict)
    here: dict = field(default_factory=dict)


_CHECKED = {}  # {phase: (what its files looked like, why its results are not of today's profiles, or "")}
_HERE = {}  # {key: (what its markers, summaries and profiles looked like, 0 | 1 | 2)}


def revisions_here(campaign):
    """How many valid code revisions (1 or 2) complete results on this computer hold, or 0 when anything is missing or invalid."""
    if not campaign.results or campaign.tied:
        return 0
    folder = NN / campaign.results
    if folder.parent != NN / "results/thesis" or not folder.is_dir():
        return 0
    markers = [NN / p for t in campaign.tasks for p in t.proofs if p.endswith(".done")]
    if not markers:
        return 0
    profiles = NN / parameter_decisions.PROFILES / folder.name
    if not profiles.is_dir():
        return 0
    existing = [p for p in (*markers, *sorted(folder.glob("*_summary.json")), *sorted(profiles.glob("*.json"))) if p.is_file()]
    look = (tuple(p.name for p in markers), tuple((p.name, p.stat().st_mtime_ns) for p in existing))
    if _HERE.get(campaign.key, (None,))[0] != look:
        found = 0
        try:
            if not unit_results.missing(markers, profiles):
                newer, older = unit_results.revisions(folder, profiles)
                found = 2 if older else 1
        except (OSError, ValueError, unit_results.UnitError):
            found = 0
        _HERE[campaign.key] = look, found
    return _HERE[campaign.key][1]


def not_of_today(campaign):
    """Why the results here were not made with the profiles of today, or "". The programs that write the tables ask the same question
    (parameter_decisions.require_current_profiles) and refuse; the map has to say it before a person takes the experiment for done."""
    folder = NN / campaign.results
    if folder.parent != NN / "results/thesis" or not folder.is_dir():
        return ""
    files = sorted(folder.glob("*_summary.json"))
    profiles = NN / parameter_decisions.PROFILES / folder.name
    look = tuple((p.name, p.stat().st_mtime_ns) for p in (*files, *sorted(profiles.glob("*.json"))))
    if _CHECKED.get(campaign.key, (None,))[0] != look:
        why = ""
        try:
            parameter_decisions.require_current_profiles(files)  # it stops at the first that differs
        except parameter_decisions.DecisionError as e:
            why = str(e).replace(f"{NN}/", "")
        _CHECKED[campaign.key] = look, why
    return _CHECKED[campaign.key][1]


def committed_results(known):
    """The experiments whose results folder has files in git."""
    folders = {c.results: c.key for c in known.values() if c.results}
    result = subprocess.run(["git", "ls-files", *folders], cwd=NN, capture_output=True, text=True, check=True)
    return frozenset(key for folder, key in folders.items() if f"\n{folder}/" in f"\n{result.stdout}")


def up_to_date(pdf):
    """Whether a PDF was made from its files as they are now. latexmk keeps their digests, and leaves the PDF alone when none changed."""
    record = pdf.with_suffix(".fdb_latexmk")
    if not pdf.is_file() or not record.is_file():
        return False
    used = re.findall(r'^\s*"([^"/][^"]*)" [\d.e+]+ \d+ ([0-9a-f]{32}) ', record.read_text(encoding="utf-8", errors="replace"), re.M)
    # What LaTeX itself writes (.aux, .toc…) changes with each pass; the sources are what is asked about.
    sources = [(pdf.parent / name, digest) for name, digest in used if Path(name).stem != pdf.stem or name.endswith(".tex")]
    return bool(sources) and all(p.is_file() and hashlib.md5(p.read_bytes()).hexdigest() == digest for p, digest in sources)  # noqa: S324


def rebuilt(campaign, history):
    """When the tables of an experiment were made again after its results arrived, or None when the files do not show it.

    The commands may have been run outside the command centre, so this looks at the files: those that each command wrote in its
    last recorded run (or the ones it names exactly) must all be newer than the arrival of every result here. The time of
    arrival is the ctime: the copy keeps the mtime of the cluster. A PDF only has to be made from the files of now (up_to_date).
    """
    made, pdfs = [], []
    for name in campaign.after:
        group, _, target = name.partition(":")
        makes = discovery.groups()[group].targets[target].makes
        last = history.get(name, {})
        named = [REPO / m for m in makes if not set(m) & set("*?[")]
        # The record lists every file the command declares; what it did not write is older than that run.
        # A record of before the centre kept the files (no "files") shows nothing of what was written, like a command that never ran.
        wrote = [p for p in (REPO / f for f in last.get("files", [])) if p.is_file() and p.stat().st_mtime >= last["at"] - last["seconds"] - 2]
        if not named and not wrote:
            return None
        for path in {*named, *wrote}:
            (pdfs if path.suffix == ".pdf" else made).append(path)
    results = [p for p in (NN / campaign.results).rglob("*") if p.is_file() and p not in set(made)]
    if not made or not results or not all(p.is_file() for p in made):
        return None
    first = min(p.stat().st_mtime for p in made)
    return first if first >= max(p.stat().st_ctime for p in results) and all(map(up_to_date, pdfs)) else None


def snapshot(known, answer):
    """The facts of now."""
    history, fetched = engine.read_history(), grid.fetched()
    outside = {k: rebuilt(c, history) for k, c in known.items() if c.after and k in fetched}
    chosen, unread, criterion = (), "", {}
    try:
        chosen = tuple(parameter_decisions.states())
        criterion = {k: why for k, c in known.items() if (why := stopping_rule.old_threshold(c, known))}
    except parameter_decisions.DecisionError as e:
        unread = str(e)
    outdated = {k: why for k, c in known.items() if c.results and (why := not_of_today(c))} | criterion
    here = {k: n for k, c in known.items() if (n := revisions_here(c))}
    return Snapshot(answer, known, guide_state.trusted(committed_results(known)), fetched, history, {k: at for k, at in outside.items() if at}, chosen, unread,
                    outdated, here)


# ── The facts of one experiment ───────────────────────────────────────────────────────────────


def many(number, one, several):
    """A count with its noun: "1 tarefa", "3 tarefas"."""
    return f"{number} {one if number == 1 else several}"


def tasks_of(campaign, snap):
    """{task: what the cluster knows of it}; empty when it was never sent from here."""
    return snap.answer["campaigns"].get(campaign.key, {}).get("tasks", {})


def count(tasks, *states):
    """How many tasks are in these states."""
    return sum(t["state"] in states for t in tasks.values())


def ended_well(campaign, snap):
    """Whether every task ended well, with the installed program when that matters (tied)."""
    tasks = tasks_of(campaign, snap)
    whole = len(tasks) >= len(campaign.tasks) and count(tasks, "COMPLETED") == len(tasks)
    return whole and not (campaign.tied and snap.answer["campaigns"][campaign.key]["stale"])


def complete_here(campaign, snap):
    """Whether every result of this experiment is on this machine, although the grid folder of its last tasks does not have them all.

    Without tasks the results in git decide (committed), which who chose to run it again takes away; and a task that failed or still
    runs is a new run, which the older results here must not hide."""
    tasks = tasks_of(campaign, snap)
    return bool(tasks) and campaign.key in snap.here and count(tasks, "COMPLETED") == len(tasks) and all_home(campaign, snap)


def finished(campaign, snap):
    """Whether what the experiment produces is there: it ended on the grid, is complete here, or its results are in git."""
    return ended_well(campaign, snap) or complete_here(campaign, snap) or (campaign.key in snap.committed and not tasks_of(campaign, snap))


def order(snap):
    """[(key, label, how many tasks wait)]: the experiments in the order the cluster is offered their tasks."""
    return [(key, snap.known[key].label if key in snap.known else key, count(c["tasks"], "WAITING"))
            for key, c in snap.answer["campaigns"].items() if not c["paused"] and count(c["tasks"], "WAITING")]


def ahead(campaign, snap):
    """The experiments whose tasks are offered before this one's, as order() gives them; empty when it is first or waits for nothing."""
    line = order(snap)
    place = next((i for i, (key, *_) in enumerate(line) if key == campaign.key), 0)
    return line[:place]


def busy_here(campaign, snap):
    """How many jobs still in the grid run from the same installed copy: installing again would change the program under them."""
    over = ("COMPLETED", *grid.FAILED)
    return sum(len(c["tasks"]) - count(c["tasks"], *over) for c in snap.answer["campaigns"].values() if c["folder"] == campaign.folder)


def elsewhere(campaign, snap):
    """The installed copy its tasks were sent from, when it is not the one of the settings any more; else ""."""
    sent = snap.answer["campaigns"].get(campaign.key)
    return sent["folder"] if sent and sent["tasks"] and sent["folder"] != campaign.folder else ""


def moved(campaign, snap):
    """Why no task of this experiment can be sent or sent again now, or "": the others are in another copy of the program.

    The cluster keeps one copy per experiment. A task sent now would move those still waiting to the new copy, and one sent again
    would run the old copy's program and profiles: either way one experiment would hold results of two versions.
    """
    old = elsewhere(campaign, snap)
    if not old:
        return ""
    said = (f"As tarefas que você já enviou usam o programa da pasta ~/{old}. As próximas usariam o da pasta ~/{campaign.folder}, que é outra versão. "
            "Um experimento não pode misturar resultados de duas versões do programa.")
    if not all_over(tasks_of(campaign, snap)):
        return f"Espere as tarefas já enviadas terminarem. {said}"
    if not all_home(campaign, snap):
        return f"Traga para este computador os resultados das tarefas que já terminaram. {said}"
    return f"Clique em \"Começar de novo\" e envie só as tarefas que faltam. {said} Os resultados das tarefas que terminaram já estão neste computador."


def all_over(tasks):
    """Whether no task is waiting, in the queue or running."""
    return count(tasks, "COMPLETED", *grid.FAILED) == len(tasks)


def all_home(campaign, snap):
    """Whether the results of every task that ended well were brought to this machine."""
    ended = {t["job"] for t in tasks_of(campaign, snap).values() if t["state"] == "COMPLETED"}
    return not campaign.results or ended <= set(snap.fetched.get(campaign.key, {"jobs": []})["jobs"])


def leave_the_copy(campaign, snap):
    """(action, button) that takes an experiment out of the copy it was sent from: first its results come home, since after "Começar de
    novo" nothing says in which folder they are; ("", "") while tasks of it are still there."""
    if not all_over(tasks_of(campaign, snap)):
        return "", ""
    return ("reset", "Começar de novo…") if all_home(campaign, snap) else ("fetch", "Trazer os resultados prontos")


def unknown_there(campaign, snap):
    """The tasks not sent yet that the installed copy does not have: this machine's files are newer than it. [] when there are none."""
    copy = snap.answer["installs"][campaign.folder]
    if copy["state"] != "ready" or campaign.changed <= copy["at"] or campaign.key in snap.committed:
        return []
    return [t.name for t in campaign.tasks if t.name not in tasks_of(campaign, snap)]


def cannot_send(campaign, snap, names=None):
    """Why these tasks (all the unsent when None) would not run if sent now, or "". For who sends without the steps in sight."""
    path = {s.key: s for s in steps(campaign, snap)}
    for key in ("install", "prepare"):
        if key in path and path[key].state != "done":
            blocked = set(names or [t.name for t in campaign.tasks]) - set(tasks_of(campaign, snap))
            if blocked:
                return f"{path[key].title} ({path[key].fact}): {path[key].help}"
    return moved(campaign, snap)


def day(seconds):
    """A moment, as day/month hour:minute."""
    return time.strftime("%d/%m %H:%M", time.localtime(seconds))


# ── The steps ─────────────────────────────────────────────────────────────────────────────────


def _install(campaign, snap):
    copy = snap.answer["installs"][campaign.folder]
    busy = busy_here(campaign, snap)
    text = ("A instalação copia o código deste computador para o grid, compila o programa e faz um teste rápido. Ela leva de 10 a 30 minutos. "
            f"O programa fica na pasta ~/{campaign.folder} do grid.")
    in_use = f"{many(busy, 'tarefa ainda usa', 'tarefas ainda usam')} o programa instalado, e uma nova instalação mudaria o programa no meio da execução."
    new = unknown_there(campaign, snap)
    if new:
        some, one = bool(tasks_of(campaign, snap)), len(new) == 1
        fact = ("falta 1 tarefa nova" if one else f"faltam {len(new)} tarefas novas") if some else "falta este experimento"
        what = ("este experimento ganhou 1 tarefa, que o grid ainda não conhece" if one else
                f"este experimento ganhou {len(new)} tarefas, que o grid ainda não conhece") if some else \
            "este experimento foi criado ou alterado, e o grid ainda não conhece essa versão"
        old = f"O programa foi instalado em {day(copy['at'])}. Depois disso, {what}."
        if busy:
            return Step("install", "Instalar", "waiting", fact, f"Você não precisa fazer nada agora. {old} Será preciso instalar o programa de novo, mas ainda "
                        f"não: {in_use}")
        return Step("install", "Instalar", "ready", fact, f"Instale o programa de novo. {old} {text}", "install", "Instalar de novo…")
    if copy["state"] == "ready":
        if elsewhere(campaign, snap):
            return Step("install", "Instalar", "done", f"tarefas em ~/{elsewhere(campaign, snap)}",
                        f"As tarefas deste experimento usam o programa da pasta ~/{elsewhere(campaign, snap)}, e os resultados delas também estão lá. As próximas tarefas "
                        f"que você enviar usarão o programa da pasta ~/{campaign.folder}, instalado em {day(copy['at'])}.")
        help_ = f"O programa já está instalado. Você só precisa instalar de novo se mudar o código C++ ou as configurações dos experimentos. {text}"
        if busy:
            return Step("install", "Instalar", "done", f"desde {day(copy['at'])}", f"{help_} Não instale de novo agora: {in_use}")
        return Step("install", "Instalar", "done", f"desde {day(copy['at'])}", help_, "install", "Instalar de novo…")
    if copy["state"] == "incomplete":
        return Step("install", "Instalar", "failed", "ficou pela metade",
                    "Instale o programa de novo. O código chegou ao grid, mas a compilação ou o teste rápido não terminou. Nenhuma tarefa consegue começar enquanto a instalação estiver incompleta. "
                    f"A nova instalação aproveita o que já foi feito. {text}", "install", "Instalar de novo…")
    return Step("install", "Instalar", "ready", "não instalado", f"Instale o programa no grid. {text}", "install", "Instalar…")


def _prepare(campaign, snap):
    """The experiments this one refuses to run without."""
    needs = [snap.known[key] for key in campaign.needs]
    left = [c for c in needs if not finished(c, snap)]
    names = ", ".join(c.label for c in needs)
    if not left:
        return Step("prepare", "Preparar", "done", names, f"A preparação está pronta. Este experimento usa os dados que \"{names}\" calculou.")
    first = left[0]
    tasks = tasks_of(first, snap)
    going = f"{count(tasks, 'COMPLETED')} de {len(first.tasks)} prontas"
    why = f"Este experimento usa os dados que \"{first.label}\" calcula e não consegue começar sem eles."
    if not tasks:
        state, fact, text = "ready", "falta fazer", f"Envie primeiro \"{first.label}\". {why}"
    elif first.tied and snap.answer["campaigns"][first.key]["stale"]:
        state, fact, text = "ready", "usou o programa antigo", (f"Rode \"{first.label}\" de novo. {why} Os dados que existem foram calculados antes da última "
                                                              "instalação, e o programa novo não consegue usá-los.")
    elif count(tasks, *grid.FAILED):
        state, fact, text = "failed", going, f"Veja o que aconteceu com \"{first.label}\", porque algumas tarefas não terminaram bem. {why}"
    else:
        state, fact, text = "waiting", going, f"Você não precisa fazer nada agora. Espere \"{first.label}\" terminar. {why}"
    return Step("prepare", "Preparar", state, fact, text, f"go:{first.key}", f"Ir para \"{first.label}\"")


def _trial(campaign, snap):
    tasks = {n: t for n, t in tasks_of(campaign, snap).items() if n in campaign.smoke}
    total = len(campaign.smoke)
    text = f"O teste curto roda só {total} das {len(campaign.tasks)} tarefas, uma de cada tipo. Se houver um erro, você descobre antes de enviar todas."
    good = count(tasks, "COMPLETED")
    if good == total:
        return Step("trial", "Teste curto", "done", f"{good} de {total} {'pronta' if total == 1 else 'prontas'}", f"O teste curto terminou bem. {text}", share=1.0)
    bad = count(tasks, *grid.FAILED)
    if bad:
        return Step("trial", "Teste curto", "failed", "1 falhou" if bad == 1 else f"{bad} falharam",
                    f"Descubra por que {many(bad, 'tarefa do teste curto falhou', 'tarefas do teste curto falharam')}. Dê dois cliques na tarefa para ler "
                    f"o que ela escreveu, corrija o problema e só depois envie de novo. {text}", "retry", "Reenviar as tarefas que falharam…")
    if tasks:
        return Step("trial", "Teste curto", "running", f"{good} de {total} {'pronta' if total == 1 else 'prontas'}", f"Você não precisa fazer nada agora. O teste curto está em andamento. {text}", share=good / total)
    return Step("trial", "Teste curto", "ready", many(total, "tarefa", "tarefas"), f"Envie o teste curto. {text}", "send_trial", "Enviar o teste curto…")


def _send(campaign, snap):
    tasks, sent = tasks_of(campaign, snap), snap.answer["campaigns"].get(campaign.key, {})
    total, waiting = len(campaign.tasks), count(tasks, "WAITING")
    inside = len(tasks) - waiting
    nothing = "Você não precisa fazer nada agora."
    left = f"{many(waiting, 'tarefa ainda espera', 'tarefas ainda esperam')} para entrar no grid."
    text = (f"Quem envia as tarefas é um programa que roda no servidor do grid. Quando o grid está cheio, o {SENDER} espera e tenta de novo, mesmo com este "
            "computador desligado.")
    if sent.get("error"):
        return Step("send", "Enviar", "failed", "o grid recusou",
                    f"Corrija o problema e continue o envio. O grid recusou uma tarefa, e o envio parou. A mensagem do grid foi: {sent['error']}.", "resume", "Continuar o envio")
    if moved(campaign, snap) and not waiting and inside < total:
        return Step("send", "Enviar", "failed" if all_over(tasks) else "waiting", f"{inside} de {total}, em outra pasta", moved(campaign, snap),
                    *leave_the_copy(campaign, snap), share=inside / total)
    if waiting and sent["paused"]:
        return Step("send", "Enviar", "ready", f"pausado, faltam {waiting}", f"Continue o envio quando quiser. Você pausou o envio deste experimento, e {left} {text}",
                    "resume", "Continuar o envio", share=inside / total)
    if waiting and not snap.answer["loop"]:
        return Step("send", "Enviar", "failed", f"parou, faltam {waiting}",
                    f"Retome o envio. O {SENDER} parou, provavelmente porque o servidor do grid foi reiniciado, e {left} As tarefas que já entraram no grid "
                    "continuam normalmente.", "resume", "Retomar o envio", share=inside / total)
    if waiting:
        before = ahead(campaign, snap)
        if before:
            others = explain.joined([f"\"{label}\" ({many(n, 'tarefa', 'tarefas')})" for _, label, n in before])
            return Step("send", "Enviar", "waiting", f"{len(before) + 1}º na ordem de envio",
                        f"{nothing} O {SENDER} cuida de um experimento por vez. Antes deste, ele vai enviar {others}. Depois, enviará "
                        f"{many(waiting, 'tarefa', 'tarefas')} deste experimento. Se você quiser que este experimento passe na frente, clique em \"Enviar este "
                        "primeiro…\". Nenhuma tarefa será cancelada.", "first", "Enviar este primeiro…", share=inside / total)
        return Step("send", "Enviar", "waiting", f"{inside} de {total} no grid", f"{nothing} O envio está em andamento, e {left} {text}", share=inside / total)
    if inside >= total:
        return Step("send", "Enviar", "done", f"{total} de {total} no grid", "Todas as tarefas deste experimento já entraram no grid.", share=1.0)
    rest = many(total - inside, "tarefa que falta", "tarefas que faltam") if inside else many(total, "tarefa", "tarefas")
    return Step("send", "Enviar", "ready", f"{inside} de {total} no grid" if inside else many(total, "tarefa", "tarefas"),
                f"Envie {rest} para o grid. {text} {campaign.note}".strip(), "send_all", f"Enviar {rest}…", share=inside / total)


def lasting(seconds):
    """A duration in the unit a person would use."""
    for size, one, many in ((86400, "dia", "dias"), (3600, "h", "h"), (60, "min", "min")):
        if seconds >= (2 if size > 60 else 1) * size:
            return f"{round(seconds / size)} {one if round(seconds / size) == 1 else many}"
    return "menos de 1 min"


def begins(task):
    """When the cluster expects a waiting task to begin, as "day/month às hour:minute"; "" while it has not said."""
    found = re.fullmatch(r"\d{4}-(\d\d)-(\d\d)T(\d\d:\d\d):\d\d", task.get("begins", "")) if task["state"] == "PENDING" else None
    return f"{found[2]}/{found[1]} às {found[3]}" if found else ""


def how_long(tasks):
    """What can be said of the time left: how long the finished tasks took, and when the cluster expects to begin the next one."""
    took = sorted(grid.seconds(t["elapsed"]) for t in tasks.values() if t["state"] == "COMPLETED" and t.get("elapsed"))
    said = []
    if took:
        least, middle, most = (lasting(s) for s in (took[0], took[len(took) // 2], took[-1]))
        said.append(f"Cada tarefa que já terminou levou cerca de {least}." if least == most else
                    f"As tarefas que já terminaram levaram de {least} a {most}, e metade delas levou até {middle}.")
    if any(t["state"] == "PENDING" for t in tasks.values()):
        first = min(((t["begins"], begins(t)) for t in tasks.values() if begins(t)), default=None)
        said.append(f"O grid prevê que a próxima tarefa comece em {first[1]}." if first else
                    "O grid ainda não informou quando a próxima tarefa vai começar, porque isso depende dos trabalhos de outras pessoas.")
    return " ".join(said)


def _run(campaign, snap):
    tasks, total = tasks_of(campaign, snap), len(campaign.tasks)
    good, bad, stopped = count(tasks, "COMPLETED"), count(tasks, *grid.BROKEN), count(tasks, "CANCELLED")
    active, queued = count(tasks, "RUNNING", "COMPLETING"), count(tasks, "PENDING", "UNKNOWN")
    nothing = "Você não precisa fazer nada agora."
    broke = f"{many(bad, 'tarefa falhou', 'tarefas falharam')}."
    failed = "1 falhou" if bad == 1 else f"{bad} falharam"
    ready = f"{good} de {total} {'pronta' if total == 1 else 'prontas'}"
    look = "Para ver o que aconteceu, dê dois cliques em uma tarefa que falhou."
    if campaign.tied and tasks and snap.answer["campaigns"][campaign.key]["stale"]:
        return Step("run", "Rodar", "ready", "usou o programa antigo",
                    "Clique em \"Começar de novo\" e envie o experimento outra vez. O programa foi instalado de novo depois que estas tarefas rodaram, e a versão nova "
                    "não consegue usar o que elas calcularam.", "reset", "Começar de novo…")
    if bad and snap.answer["installs"][campaign.folder]["state"] != "ready":
        return Step("run", "Rodar", "failed", f"{failed}, {ready}",
                    f"Instale o programa de novo antes de reenviar as tarefas. {broke} A instalação do grid está incompleta, e elas falhariam outra vez.", share=good / total)
    replaced = [n for n, t in tasks.items() if t["state"] in grid.FAILED and n not in {t.name for t in campaign.tasks}]
    if replaced and len(replaced) == bad + stopped:
        return Step("run", "Rodar", "failed", many(len(replaced), "trocada por outra", "trocadas por outras"),
                    f"Selecione na lista {many(len(replaced), 'tarefa antiga', 'tarefas antigas')} e clique em \"Esquecer…\". O experimento foi dividido de outra forma, e as "
                    "tarefas que foram canceladas ou falharam não fazem mais parte dele. Enquanto elas estiverem na lista, o experimento não aparece como terminado.",
                    share=good / total)
    if bad and moved(campaign, snap):
        return Step("run", "Rodar", "failed", f"{failed}, {ready}", f"{moved(campaign, snap)} {broke} {look}",
                    *leave_the_copy(campaign, snap), share=good / total)
    if bad:
        late = ("Quando uma tarefa para por falta de tempo, o próprio grid a envia mais uma vez, para uma fila que aceita vários dias." if
                snap.answer["campaigns"][campaign.key].get("watched") else "Se a tarefa parou por falta de tempo, envie de novo com um tempo limite maior.")
        return Step("run", "Rodar", "failed", f"{failed}, {ready}",
                    f"Descubra por que {many(bad, 'tarefa falhou', 'tarefas falharam')} e depois envie de novo. {look} {late}", "retry", "Reenviar as tarefas que falharam…",
                    share=good / total)
    if good >= total:
        return Step("run", "Rodar", "done", ready, "Todas as tarefas terminaram bem.", share=1.0)
    if stopped and all_over(tasks):
        again = moved(campaign, snap)
        return Step("run", "Rodar", "failed", f"{many(stopped, 'cancelada', 'canceladas')}, {ready}",
                    f"{again or 'Envie de novo as tarefas canceladas. Se outras tarefas já ocuparam o lugar delas, selecione as canceladas na lista e clique em \"Esquecer…\".'} "
                    f"{many(stopped, 'tarefa foi cancelada', 'tarefas foram canceladas')} a seu pedido, e o experimento só termina quando todas rodarem.",
                    *(leave_the_copy(campaign, snap) if again else ("retry", "Reenviar as tarefas canceladas…")), share=good / total)
    aside = f" {many(stopped, 'tarefa foi cancelada', 'tarefas foram canceladas')} a seu pedido; isso não conta como falha." if stopped else ""
    if active:
        return Step("run", "Rodar", "running", f"{good} de {total} {'pronta' if total == 1 else 'prontas'}, {active} agora",
                    f"{nothing} {many(active, 'tarefa está rodando', 'tarefas estão rodando')} no grid.{aside} {how_long(tasks)}".strip(), share=good / total)
    if queued:
        return Step("run", "Rodar", "waiting", f"{good} de {total} {'pronta' if total == 1 else 'prontas'}, {queued} na fila",
                    f"{nothing} {many(queued, 'tarefa está na fila do grid e vai começar', 'tarefas estão na fila do grid e vão começar')} quando houver um processador "
                    f"livre.{aside} {how_long(tasks)}".strip(), share=good / total)
    return Step("run", "Rodar", "locked", ready if good else "depois do envio", "As tarefas começam a rodar depois do envio. Cada uma espera a sua vez na fila do grid.",
                share=good / total)


def _fetch(campaign, snap):
    tasks = tasks_of(campaign, snap)
    ended = {t["job"] for t in tasks.values() if t["state"] == "COMPLETED"}
    record = snap.fetched.get(campaign.key, {"jobs": [], "at": 0})
    home = ended & set(record["jobs"])
    text = f"Os resultados são copiados do grid para a pasta software/nn/{campaign.results} deste computador. Nada é apagado no grid."
    if ended and home == ended and len(ended) >= len(campaign.tasks):
        return Step("fetch", "Trazer", "done", f"em {day(record['at'])}", f"Os resultados já estão neste computador, na pasta software/nn/{campaign.results}. Os originais continuam no grid.", "fetch", "Trazer outra vez")
    if ended and len(ended) >= len(campaign.tasks):
        return Step("fetch", "Trazer", "ready", f"{len(ended)} prontas no grid", f"Traga os resultados para este computador. {text}", "fetch", "Trazer os resultados")
    if ended:
        return Step("fetch", "Trazer", "locked", f"{len(home)} de {len(ended)} já aqui" if home else "quando terminar",
                    f"Espere todas as tarefas terminarem para trazer os resultados. Se quiser ver uma parte antes, você já pode trazer os resultados de "
                    f"{many(len(ended), 'tarefa', 'tarefas')}. As tabelas só podem ser feitas quando todas as tarefas terminarem. {text}",
                    "fetch", "Trazer os resultados prontos")
    return Step("fetch", "Trazer", "locked", "quando terminar", f"Traga os resultados quando o experimento terminar. {text}")


def _tables_wait_for(campaign, snap):
    """The experiments that must run again (or be tested) before these commands work: parameter_decisions.require_applied stops the program
    of the text's numbers for any of them, and the one of the paper's tables for the window."""
    text = {"thesis:numbers", "thesis:rebuild"} & set(campaign.after)
    first = sorted(snap.chosen, key=lambda s: s.dependent not in MAIN)  # those of the thesis before those of the preliminary study
    window = "documents:paper_data" in campaign.after
    found = [s.decision if s.state == "gap" else s.dependent for s in first  # a gap is work of the test, and not of who uses its choice
             if s.state in parameter_decisions.BLOCKING and (text or window and s.decision == "window")]
    return list(dict.fromkeys(names_on_screen.experiment(k, snap.known) for k in found if k != campaign.key))


def _tables(campaign, snap):
    record = snap.fetched.get(campaign.key)
    if not campaign.after:
        return Step("tables", "Tabelas", "absent", "falta o script",
                    "Você não precisa fazer nada agora. Ainda não existe um programa que faça as tabelas deste experimento. Os resultados estão guardados, e o botão vai "
                    "aparecer aqui quando o programa for escrito.")
    text = ("Os comandos desta etapa conferem os resultados, refazem as tabelas e os números do texto e geram o PDF. Se um deles encontrar um erro, "
            "ele para e mostra qual foi.")
    last = [snap.history.get(name) for name in campaign.after]
    if record and all(h and h["ok"] and h["at"] >= record["at"] for h in last):
        return Step("tables", "Tabelas", "done", f"em {day(min(h['at'] for h in last))}", f"As tabelas já usam os resultados novos. {text}", "tables", "Refazer as tabelas")
    if record and campaign.key in snap.rebuilt:
        return Step("tables", "Tabelas", "done", f"em {day(snap.rebuilt[campaign.key])}",
                    f"As tabelas já usam os resultados novos. Desta vez, os comandos rodaram fora da central: os arquivos das tabelas são mais novos do que os resultados. {text}",
                    "tables", "Refazer as tabelas")
    waits = _tables_wait_for(campaign, snap)
    if waits:
        names = [f"\"{w}\"" for w in waits]
        names = names if len(names) < 5 else [*names[:3], f"outros {len(names) - 3} experimentos"]
        return Step("tables", "Tabelas", "waiting", "espera outros resultados",
                    "Você não precisa fazer nada agora. As tabelas e os números do texto juntam os resultados de vários experimentos, e alguns ainda não estão prontos: "
                    f"{explain.joined(names)}. Quando todos estiverem prontos, refaça as tabelas de uma vez.")
    if record and any(h and not h["ok"] and h["at"] >= record["at"] for h in last):
        return Step("tables", "Tabelas", "failed", "um comando falhou", f"Veja o erro na aba Execução, corrija o problema e refaça as tabelas. {text}",
                    "tables", "Refazer as tabelas")
    return Step("tables", "Tabelas", "ready", many(len(campaign.after), "comando", "comandos"), f"Refaça as tabelas com os resultados novos. {text}", "tables", "Refazer as tabelas")


def about(campaign, snap):
    """What an experiment is (explain.py). Its answer is marked as the one of an earlier run while a new run is due or under way."""
    old = campaign.key in snap.outdated or bool(not_as_chosen(campaign.key, snap)) or bool(tasks_of(campaign, snap)) and not finished(campaign, snap)
    return tuple(("Resposta da execução anterior, que a nova execução ainda precisa confirmar" if old and heading == "Resposta" else heading, text)
                 for heading, text in explain.experiment(campaign, snap.known))


# How a sentence speaks of each parameter test: (the test, what it chooses, what the results used until then, and how the results are counted).
TESTS = {"window": ("O teste do tamanho da janela", "outro tamanho", "o tamanho antigo", "das", "dobras"),
         "pfae": ("O teste dos autoencoders", "outro extrator de características", "o extrator antigo", "dos", "resultados"),
         "pfneuron": ("O teste das redes", "outra configuração de rede", "a configuração antiga", "dos", "resultados"),
         "pfskip": ("O teste das conexões residuais", "outra configuração de rede", "a configuração antiga", "dos", "resultados")}


def named(decision, snap):
    """How a sentence speaks of a parameter test; a new one, without an entry in TESTS, by the title of its experiment."""
    title = snap.known[decision].label if decision in snap.known else decision
    return TESTS.get(decision, (f"O teste \"{title}\"", "outro valor", "o valor antigo", "dos", "resultados"))


def _value(text):
    """A value of parameter_decisions in words: "autoencoder model=ann-ae 64-32 #d4f2" becomes "um ANN-AE com camadas de 64-32 neurônios"."""
    kind, _, rest = re.sub(r" #\w+", "", text).partition(" ")
    if kind == "autoencoder" and (found := re.match(r"model=(\S+) ([\d-]+)(.*)", rest)):
        return f"um {found[1].upper()} com camadas de {found[2]} neurônios{found[3]}"
    if kind == "handcrafted" and (found := re.fullmatch(r"wavelet=(\S+)(?: scale=(\S+))? cepstral=(True|False)", rest)):
        scale = f", escala {found[2]}" if found[2] else ""
        return f"o extrator manual (wavelet {found[1]}{scale}, {'com' if found[3] == 'True' else 'sem'} cepstro)"
    return re.sub(r"\w+=", "", f"{kind} {rest}".strip())


def example(difference):
    """One result that differs from the choice (parameter_decisions.compare), in a sentence."""
    cell, _, rest = difference.partition(": ")
    found = re.match(r"\w+ (.+?), chosen ([^;]+)", rest)
    if not found:
        return f"Um exemplo: {difference}."
    used, chosen = map(_value, found.groups())
    unit = " amostras" if "window_size" in rest else ""
    where = names_on_screen.fold(cell)
    return f"Por exemplo, na {where}, o experimento usou {used}{unit}, e o teste escolheu {chosen}{unit}."


def undecided(key, snap):
    """The tests that still have to choose something for this experiment, as TESTS calls them."""
    return [named(s.decision, snap)[0] for s in snap.chosen if s.dependent == key and s.state == "open"]


def _blocking(key, snap):
    """What stands between an experiment's results and the tables; what has to run again comes before what only lacks a test."""
    return sorted((s for s in snap.chosen if s.dependent == key and s.state in parameter_decisions.BLOCKING), key=lambda s: s.state != "rerun")


def not_as_chosen(key, snap):
    """Why the results here do not follow what a parameter test chose, in words, or ""."""
    for s in _blocking(key, snap):
        test, what, before, of, several = named(s.decision, snap)
        apart = " Os números do texto da tese também dependem disso, porque o apêndice usa esses resultados." if s.decision == "window" else ""
        if s.state == "rerun":
            old = (f"todos os {several}" if of == "dos" else f"todas as {several}") if len(s.differ) == s.cells else f"{len(s.differ)} {of} {s.cells} {several}"
            return (f"{test} escolheu {what}, e {old} deste experimento ainda usam {before}. "
                    f"{example(s.differ[0])} As tabelas só podem ser refeitas depois que o experimento rodar com o valor escolhido.{apart}")
        cells = names_on_screen.folds(s.missing, last="nem", prefix="na ")
        return (f"{test} ainda não foi feito {cells}. "
                f"As tabelas só podem ser refeitas depois desse teste.{apart}")
    return ""


# What a test lets run before everything else (parameter_decisions.Decision.first): (its name, its short name, what it chooses).
FIRST = {"06_meeting01_stopping_calibration": ("a calibração do critério de parada", "a calibração", "o critério de parada")}


def _first(key):
    """How a sentence speaks of what has to run before the other experiments of a decision, or None when nothing has to."""
    first = next((d.first for d in parameter_decisions.DECISIONS if d.key == key), "")
    if first and first not in FIRST:
        raise KeyError(f"{first} runs before the other experiments of \"{key}\", and workflow.FIRST does not say how to name it; add it there")
    return FIRST[first] if first else None


def _first_is_due(key, snap):
    """Whether what has to run before the other experiments of this decision still has to."""
    first = next((d.first for d in parameter_decisions.DECISIONS if d.key == key), "")
    return bool(first) and any(s.decision == key and s.dependent == first and s.state in parameter_decisions.BLOCKING for s in snap.chosen)


def waits_for_first(key, snap):
    """Whether an experiment has to run again, but only after the one that decides a setting of all of them."""
    found = _blocking(key, snap)
    return bool(found) and found[0].state == "rerun" and _first_is_due(found[0].decision, snap) and \
        all(key != d.first for d in parameter_decisions.DECISIONS if d.key == found[0].decision)


AGAIN = {"rodar de novo", "espera outro teste", "fica para depois", "falta registrar a escolha"}


def _is_again(fact):
    """Whether the step "Rodar" says that the results here do not follow a choice, or that a test does not cover every fold."""
    return fact in AGAIN or bool(re.match(r"espera |faltam? \d+ de \d+ dobras$", fact))


MAIN = ("perfold", "pfbiomex", "pfworld", "pfbxworld")  # the author's order (2026-12-28): the preliminary study goes on after these


def _main_experiments_left(snap):
    """Whether a main experiment of the thesis still has to run, or waits for a test."""
    return any(k in snap.known and (undecided(k, snap) or not_as_chosen(k, snap) or k in snap.outdated or not finished(snap.known[k], snap)) for k in MAIN)


LATER = "Você não precisa fazer nada agora. O estudo preliminar só continua depois dos experimentos principais da tese. Quando eles terminarem, "


def _lower(text):
    return text[0].lower() + text[1:]


def _lists(campaign, cells):
    """Whether an experiment has a task for each of these folds ("fsdd/fold1": M64_fsdd_dobra1)."""
    def tested(cell):
        dataset, _, fold = cell.partition("/fold")
        return any(re.search(rf"(?:^|_){re.escape(dataset)}_dobra{fold}(?:_|$)", t.name) for t in campaign.tasks)
    return all(map(tested, cells))


def _covers(campaign, cells, snap):
    """Whether the tasks of an experiment ended, those of these folds among them."""
    return finished(campaign, snap) and _lists(campaign, cells)


def _done(key, cells, snap, several=False):
    """The verb for what a test lacks: its tasks for these folds may not exist yet, or be on their way."""
    listed = key in snap.known and _lists(snap.known[key], cells)
    return ("terminaram" if several else "terminou") if listed else ("foram feitos" if several else "foi feito")


def _again_for_test(campaign, snap, path):
    """The path of a parameter test that lacks folds of the experiments that use its choice, or None.

    Its tasks may all have ended: they are the ones somebody listed, and the folds are those of the results that need the choice. So "107 of
    107" said "done" while the box beside it asked for the same test (2027-01-01). The test has two experiments when one trains and
    the other measures (measured_by); each says what is its own to do. While its tasks run, the normal path says more."""
    decision = next((d for d in parameter_decisions.DECISIONS if campaign.key in (d.key, d.measured_by)), None)
    gaps = [s for s in snap.chosen if decision and s.decision == decision.key and s.state == "gap"]
    if not gaps or not finished(campaign, snap) or campaign.key in snap.outdated:
        return None
    missing, total, tasks = tuple(dict.fromkeys(c for s in gaps for c in s.missing)), max(s.cells for s in gaps), len(campaign.tasks)
    trains, measures = campaign.key == decision.key, campaign.key == (decision.measured_by or decision.key)
    other = snap.known.get(decision.measured_by if trains else decision.key, campaign)
    here, there = _covers(campaign, missing, snap), _covers(other, missing, snap)
    test, folds, first = _lower(named(decision.key, snap)[0]), names_on_screen.folds(missing, prefix="na "), _first(decision.key)
    fact = f"falta{'m' if len(missing) > 1 else ''} {len(missing)} de {total} dobras"
    nothing = "Você não precisa fazer nada nesta caixa."
    if here and there:
        state, fact = "failed" if measures else "waiting", "falta registrar a escolha"
        do = ("Rode, na lista de comandos, o programa que registra a escolha deste teste. Todas as tarefas já terminaram, mas a escolha ainda não foi gravada "
              f"{folds}." if measures else f"{nothing} As tarefas terminaram bem. Falta registrar a escolha, na caixa \"{other.label}\".")
    elif here:
        state = "waiting"
        do = f"{nothing} As {tasks} tarefas terminaram bem. O teste só termina depois da etapa \"{other.label}\" {folds}."
    elif not trains and not there:
        state = "waiting"
        do = (f"{nothing} As {tasks} tarefas terminaram bem. Este experimento usa os treinos de \"{other.label}\", que ainda não {_done(decision.key, missing, snap, several=True)} "
              f"{names_on_screen.folds(missing, last='nem', prefix='na ')}. Depois deles, será preciso medir essas dobras aqui.")
    else:
        state = "failed"
        do = f"aça {test} {folds}." if trains else f"aça esta medida {folds}."
        if _first_is_due(decision.key, snap):
            do = (f"Refaça primeiro {first[0]}. Depois, f{do} Se {first[1]} mantiver {first[2]}, as {tasks} tarefas prontas continuam valendo. "
                  f"Se {first[2].replace(' de parada', '')} mudar, elas também precisam rodar de novo.")
        else:
            do = f"F{do} As {tasks} tarefas prontas continuam valendo."
    if campaign.track == "preliminar" and _main_experiments_left(snap):
        state, fact, do = "waiting", "fica para depois", f"{LATER}siga esta orientação: {_lower(do)}"
    incomplete = "As tabelas só ficam completas depois que o teste for feito em todas as dobras."
    return [Step(s.key, s.title, state, fact, do) if s.key == "run" else Step(s.key, s.title, "waiting", fact, incomplete)
            if s.key == "tables" and s.state != "absent" else s for s in path]


def _with_window(first, state):
    """What to do with an experiment that used another window than the chosen one, with the values of each base; "" for another parameter."""
    chosen, used = {}, set()
    for difference in state.differ:
        found = re.fullmatch(r"(\w+)/fold\d+: window_size (\d+), chosen (\d+)", difference)
        if not found:
            return ""
        used.add(int(found[2]))
        chosen.setdefault(found[1], set()).add(int(found[3]))
    if any(len(v) > 1 for v in chosen.values()):  # one base with a window per fold does not fit in a sentence
        return ""
    parts = [f"{min(v)}{'' if n else ' amostras'} no {names_on_screen.BASES[base]}" for n, (base, v) in enumerate(chosen.items())]
    return (f"Espere {first}. Depois dela, este experimento precisa rodar de novo com a janela escolhida: {explain.joined(parts)}. "
            f"Os resultados atuais usaram {explain.joined([str(v) for v in sorted(used)])}.")


def _again(campaign, snap, path):
    """The path of an experiment whose results do not follow a choice: "Rodar" asks for attention, unless the new run is under way or
    something else comes first: a test that decides another setting of it, or the folds its own test lacks."""
    of_test = _again_for_test(campaign, snap, path)
    if of_test:
        return of_test
    found, old = _blocking(campaign.key, snap), campaign.key in snap.outdated
    fetch = next((s for s in path if s.key == "fetch"), None)
    if not (found or old) or tasks_of(campaign, snap) and fetch is not None and fetch.state != "done":
        return path
    why, rerun, open_ = not_as_chosen(campaign.key, snap), bool(found) and found[0].state == "rerun", undecided(campaign.key, snap)
    gap = not rerun and not old
    state, fact, do = "failed", "rodar de novo", f"Escreva as configurações com o valor escolhido e rode o experimento de novo. {why}"
    if old and not rerun:
        # Which file differs is for who repairs the profiles: parameter_decisions says it, in the error of the programs that write the tables.
        why = (snap.outdated[campaign.key] if snap.outdated[campaign.key].startswith(stopping_rule.CHANGED) else
               "Os resultados que estão neste computador foram feitos com uma configuração antiga, e as tabelas não podem usá-los.")
        do = f"Rode o experimento de novo. {why}"
    if campaign.track == "preliminar" and _main_experiments_left(snap):
        state, fact = "waiting", "fica para depois"
        do = f"{LATER}{'será preciso completar o teste de que ele depende' if gap else 'este experimento vai precisar rodar de novo'}. {why}"
    elif open_:
        state, fact = "waiting", "espera outro teste"
        do = (f"Você não precisa fazer nada agora. Este experimento vai rodar de novo, mas só depois que {explain.joined([_lower(t) for t in open_])} "
              f"{'terminar' if len(open_) == 1 else 'terminarem'}. {why}")
    elif gap and not finished(campaign, snap):
        return path  # its own tasks come first
    elif gap:
        test = _lower(named(found[0].decision, snap)[0])
        state, fact = "waiting", f"espera {test.replace('do tamanho da ', 'da ')}"  # the box has one short line
        do = (f"Você não precisa fazer nada nesta caixa. As {len(campaign.tasks)} tarefas deste experimento terminaram bem. As tabelas esperam {test}, que ainda "
              f"não {_done(found[0].decision, found[0].missing, snap)} {names_on_screen.folds(found[0].missing, last='nem', prefix='na ')}.")
    elif waits_for_first(campaign.key, snap):
        full, short, _ = _first(found[0].decision)
        state, fact = "waiting", f"espera {short}"
        do = _with_window(full, found[0]) or f"Espere {full}. Depois dela, este experimento precisa rodar de novo. {why}"
    return [Step(s.key, s.title, state, fact, do) if s.key == "run" else _around(s, state == "waiting", not gap) for s in path]


def _around(step, waits, rerun):
    """The steps around a "Rodar" that waits or has to be made again: they must not say that nothing is left, nor offer to send what waits."""
    if step.key == "tables" and step.state in ("done", "before"):
        return Step(step.key, step.title, "waiting", "usam resultados antigos" if rerun else "falta um teste",
                    "As tabelas atuais foram feitas com os resultados antigos. Refaça as tabelas depois que o experimento rodar de novo." if rerun else
                    "As tabelas atuais foram feitas antes de o teste terminar. Refaça as tabelas depois dele.")
    if step.key in ("trial", "send") and waits and step.state in ("ready", "before"):
        return Step(step.key, step.title, "locked" if step.state == "ready" else "before", "agora não" if step.state == "ready" else step.fact,
                    "Não envie este experimento agora. A etapa \"Rodar\" mostra o que ele espera.")
    if step.state != "before" or not rerun:
        return step
    if step.key in ("trial", "send"):
        return Step(step.key, step.title, step.state, step.fact, "Os resultados antigos já estão no repositório. Antes de enviar o experimento de novo, siga o que a "
                    "etapa \"Rodar\" pede.", step.action, step.button)
    return Step(step.key, step.title, step.state, step.fact, "Os resultados antigos já estão no repositório. Traga os novos depois que o experimento rodar de novo.") \
        if step.key == "fetch" else step


MAKERS = {"install": _install, "prepare": _prepare, "trial": _trial, "send": _send, "run": _run, "fetch": _fetch, "tables": _tables}


def steps(campaign, snap):
    """The steps of an experiment, in order. A step whose turn has not come is locked."""
    return _again(campaign, snap, _steps(campaign, snap))


def _steps(campaign, snap):
    keys = [k for k in MAKERS if not (k == "prepare" and not campaign.needs or k == "trial" and not campaign.smoke
                                      or k in ("fetch", "tables") and not campaign.results
                                      # what another experiment reads needs no tables of its own
                                      or k == "tables" and not campaign.after and any(campaign.key in c.needs for c in snap.known.values()))]
    found = [MAKERS[key](campaign, snap) for key in keys]
    if complete_here(campaign, snap):
        total = len(campaign.tasks)
        two = snap.here[campaign.key] == 2
        extra = (" Uma parte das tarefas rodou com uma versão do programa, e o resto, com outra. Isso foi de propósito, e a central conferiu qual "
                 "versão fez cada tarefa.") if two else ""
        text = (f"Todos os resultados deste experimento já estão neste computador, na pasta software/nn/{campaign.results}.{extra} "
                "Só é preciso rodar de novo se o código ou algum parâmetro mudar.")
        done_here = {
            "trial": ("done", "pronto", text, "", ""),
            "send": ("done", f"{total} de {total} aqui", text, "", ""),
            "run": ("done", f"{total} de {total} {'pronta' if total == 1 else 'prontas'}", text, "", ""),
            "fetch": ("done", "neste computador", text, "", ""),
        }
        return [Step(s.key, s.title, "locked", s.fact, f"Você só precisa desta etapa se quiser enviar o experimento de novo. {s.help}", s.action, s.button)
                if s.key in ("install", "prepare") and s.state in ("ready", "failed", "waiting")
                else Step(s.key, s.title, *done_here[s.key], share=1.0) if s.key in done_here
                else s for s in found]
    if campaign.key in snap.committed and not tasks_of(campaign, snap):
        text = (f"Você não precisa fazer nada. Os resultados deste experimento já estão no repositório, na pasta software/nn/{campaign.results}. "
                "Só envie de novo se o programa ou a configuração mudar.")
        old = {"trial": ("send_trial", "Enviar o teste curto…"), "send": ("send_all", "Enviar de novo…"),
               "tables": ("tables", "Refazer as tabelas") if campaign.after else ("", "")}
        possible = all(s.state == "done" for s in found if s.key in ("install", "prepare"))
        # Nothing is left to do here: an install that is missing only matters to who wants to send it again.
        found = [Step(s.key, s.title, "locked", s.fact, f"Você só precisa desta etapa se quiser enviar o experimento de novo. {s.help}", s.action, s.button)
                 if s.key in ("install", "prepare") and s.state in ("ready", "failed", "waiting") else s for s in found]
        return [s if s.key in ("install", "prepare") or s.state == "absent" else
                Step(s.key, s.title, "before", "resultados no git", text if possible or s.key == "tables" else
                     f"{text} Nesse caso, comece pelas etapas anteriores.",
                     *(old.get(s.key, ("", "")) if possible or s.key == "tables" else ("", ""))) for s in found]
    result, open_ = [], True
    for step in found:
        if not open_ and step.state == "ready":
            step = Step(step.key, step.title, "locked", step.fact, f"Termine primeiro a etapa anterior. {step.help}", share=step.share)
        # The tasks of a trial already run while the rest is not sent; those after "send" follow their own counts.
        open_ = open_ and step.state in ("done", "before") or step.key == "send" and bool(tasks_of(campaign, snap))
        result.append(step)
    return result


def next_step(path):
    """The step to look at: what failed, else the author's turn, else what the grid is doing, else the last one."""
    for state in ("failed", "ready", "running", "waiting"):
        for step in path:
            if step.state == state:
                return step
    return path[-1]


def overall(campaign, snap):
    """(state, words, share) of a whole experiment, for its box in the map."""
    path = steps(campaign, snap)
    tasks = tasks_of(campaign, snap)
    now = next_step(path)
    good, total = count(tasks, "COMPLETED"), len(campaign.tasks)
    again = next((s for s in path if s.key == "run" and _is_again(s.fact)), None)
    if again:
        return again.state, again.fact, None
    if any(s.state == "before" for s in path):
        return "before", "já feita", None
    wrong = next((s for s in path if s.state == "failed" and s.key != "install"), None)  # a broken install must not hide failed tasks
    if wrong:
        bad = count(tasks, *grid.BROKEN)
        return "failed", f"{bad} de {total} falharam" if bad else wrong.fact, good / total  # the box has one short line for it
    if complete_here(campaign, snap):
        left = [s for s in path if s.state in ("ready", "failed") and s.key == "tables"]
        return ("ready", f"falta: {left[0].title.lower()}", 1.0) if left else ("done", f"{total} de {total} {'pronta' if total == 1 else 'prontas'}", 1.0)
    if ended_well(campaign, snap):
        left = [s for s in path if s.state in ("ready", "failed") and s.key in ("fetch", "tables")]
        return ("ready", f"falta: {left[0].title.lower()}", 1.0) if left else ("done", f"{good} de {total} {'pronta' if total == 1 else 'prontas'}", 1.0)
    if not tasks:
        return ("ready", "falta enviar", None) if now.key in ("trial", "send") else ("locked", f"falta: {now.title.lower()}", None)
    if now.state == "ready":
        return "ready", now.fact, good / total
    return ("running" if count(tasks, "RUNNING", "COMPLETING") else "waiting"), f"{good} de {total} {'pronta' if total == 1 else 'prontas'}", good / total


def advice(campaign, snap):
    """A warning that no step carries: another experiment is about to decide whether this one runs again. Or ""."""
    if snap.unread and campaign.decided_by:
        return f"Não foi possível conferir se este experimento usou os valores que os testes escolheram. O erro foi: {snap.unread}"
    open_ = [snap.known[k].label for k in campaign.decided_by if k in snap.known and tasks_of(snap.known[k], snap)
             and not (ended_well(snap.known[k], snap) or complete_here(snap.known[k], snap))]
    if not open_ or next((s.fact for s in steps(campaign, snap) if s.key == "run"), "") in ("espera outro teste", "fica para depois") or waits_for_first(campaign.key, snap):  # the step says it already
        return ""
    return f"Não rode este experimento ainda. O resultado de \"{open_[0]}\" vai mostrar se este experimento precisa rodar de novo."


AGAIN_IN_TEXT = {"rodar de novo": "o experimento precisa rodar de novo com o valor que o teste escolheu",
                 "fica para depois": "o estudo preliminar continua depois dos experimentos principais da tese",
                 "espera outro teste": "o experimento vai rodar de novo quando terminarem os testes das redes e das conexões residuais"}


STUDY_LEFT = "os resultados estão prontos, e os números finais do texto só saem quando o estudo preliminar terminar"


def _only_the_study_is_left(snap):
    """Whether the text waits for the preliminary study alone: every experiment of the thesis is ready, in both of its maps."""
    first = {s.decision for s in snap.chosen if s.state in parameter_decisions.BLOCKING}
    return first == {"window"} and all(finished(c, snap) and k not in snap.outdated for k, c in snap.known.items() if c.track in ("dobra", "fixa"))


def text_waits(missing):
    """The short line of the box of the text, from missing_in_text()."""
    if missing and all(why == STUDY_LEFT for _, why in missing):
        return "espera o estudo preliminar"
    return f"falta{'m' if len(missing) > 1 else ''} {len(missing)}" if missing else "em dia"


def missing_in_text(track, snap):
    """[(experiment, why)]: the experiments of a map whose results are not in the text of the thesis yet."""
    missing = []
    for campaign in snap.known.values():
        if campaign.track != track or not campaign.results:
            continue
        path = {s.key: s for s in steps(campaign, snap)}
        if _is_again(path["run"].fact):
            missing.append((campaign.label, AGAIN_IN_TEXT.get(path["run"].fact, path["run"].fact)))
            continue
        ended = ended_well(campaign, snap) or complete_here(campaign, snap)
        tables = path["tables"].state if "tables" in path else "done" if ended else "locked"
        if tables in ("done", "before") or path["run"].state == "before":
            continue
        missing.append((campaign.label, ("ainda não existe um programa que faça as tabelas" if tables == "absent" else
                                         STUDY_LEFT if tables == "waiting" and _only_the_study_is_left(snap) else
                                         "os resultados estão prontos, e as tabelas esperam os outros experimentos" if tables == "waiting" else "falta refazer as tabelas")
                        if ended else overall(campaign, snap)[1]))
    # The studies run on this machine are in no map, and depend on the choices too.
    for s in snap.chosen:
        if s.dependent in snap.known or s.state not in parameter_decisions.BLOCKING or s.decision not in snap.known or snap.known[s.decision].track != track:
            continue
        later = track == "preliminar" and _main_experiments_left(snap)
        missing.append((names_on_screen.experiment(s.dependent, snap.known),
                        AGAIN_IN_TEXT["fica para depois"] if later else f"espera {_first(s.decision)[1]}" if waits_for_first(s.dependent, snap) else
                        AGAIN_IN_TEXT["rodar de novo"]))
    if snap.unread:
        missing.append(("Conferência dos valores escolhidos", snap.unread))
    return missing


# ── The map ───────────────────────────────────────────────────────────────────────────────────


TEXT_BOX = "#text"


@dataclass(frozen=True)
class Map:
    """One map: columns of keys (an install is "@folder", the text of the thesis is TEXT_BOX), and arrows (from, to, whether it is only a decision)."""

    columns: tuple
    arrows: tuple


def draw_map(track, known):
    """Place a track's experiments: each one column after the last thing it depends on, and at the end the text, where the last ones lead."""
    mine = {k: c for k, c in known.items() if c.track == track}
    links = {k: [(n, False) for n in c.needs if n in mine] + [(d, True) for d in c.decided_by if d in mine] for k, c in mine.items()}
    depth = {}

    def place(key):
        if key not in depth:
            depth[key] = 1 + max((place(k) for k, _ in links[key]), default=0)
        return depth[key]
    columns = collections.defaultdict(list)
    for key in mine:
        columns[place(key)].append(key)
    installs = list(dict.fromkeys("@" + c.folder for c in mine.values()))

    def behind(key):
        return {k for k, _ in links[key]} | {b for k, _ in links[key] for b in behind(k)}
    arrows = []
    for key, campaign in mine.items():
        near = [link for link in links[key] if not any(link[0] in behind(k) for k, _ in links[key])]  # skip what another arrow implies
        arrows += [(k, key, decision) for k, decision in near] or [("@" + campaign.folder, key, False)]
    arrows += [(key, TEXT_BOX, False) for key in mine if not any(key == start for start, _, _ in arrows)]
    return Map((tuple(installs), *(tuple(columns[d]) for d in sorted(columns)), (TEXT_BOX,)), tuple(arrows))


def tracks(known):
    """{track: label} of the maps that have something in them."""
    present = {c.track for c in known.values()}
    return {t: label for t, label in TRACKS.items() if t in present}


# ── In a terminal ─────────────────────────────────────────────────────────────────────────────

SIGNS = {"done": "✓", "before": "✓", "running": "▶", "waiting": "…", "ready": "➜", "failed": "!", "locked": "·", "absent": "-"}


def show_map(known, snap):
    """Print every experiment by map, with where it is."""
    for track, label in tracks(known).items():
        print(f"\n{label}")
        for depth, column in enumerate(draw_map(track, known).columns[1:]):
            for key in (k for k in column if k != TEXT_BOX):
                state, words, _ = overall(known[key], snap)
                print(f"  {SIGNS[state]} {'    ' * depth}{known[key].label}  [{key}]: {words}")
    for problem in campaigns.forgotten(known):
        print(f"\nATENÇÃO: {problem}")
    print("\nOs passos de um experimento: run.sh jobs guide <nome entre colchetes>")


def show_path(campaign, snap):
    """Print what an experiment is, its steps, and the next one."""
    path = steps(campaign, snap)
    print(f"{campaign.label}\n{explain.as_text(about(campaign, snap))}\n")
    for number, step in enumerate(path, 1):
        print(f"  {SIGNS[step.state]} {number}. {step.title:12} {WORDS[step.state]:20} {step.fact}")
    now = next_step(path)
    print(f"\n{now.title}: {now.help}" + (f"\n{advice(campaign, snap)}" if advice(campaign, snap) else ""))
