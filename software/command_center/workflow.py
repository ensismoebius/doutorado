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
import time
from dataclasses import dataclass, field
from pathlib import Path

import campaigns
import discovery
import engine
import explain
import grid
import guide_state
import parameter_decisions
from campaigns import TRACKS
from catalogue import NN, REPO

WORDS = {"done": "pronta", "before": "feita antes", "running": "em andamento", "waiting": "esperando", "ready": "sua vez",
         "failed": "precisa de atenção", "locked": "ainda não", "absent": "ainda não existe"}

# The steps that this machine does; the others happen on the cluster, whether this machine is on or not.
ON_THIS_MACHINE = ("install", "fetch", "tables")
HERE, THERE = "nesta máquina", "no grid (esta máquina pode ficar desligada)"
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
    outdated   {key: why}: the experiments whose results here were not made with the profiles of today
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


_CHECKED = {}  # {phase: (what its files looked like, why its results are not of today's profiles, or "")}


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
    chosen, unread = (), ""
    try:
        chosen = tuple(parameter_decisions.states())
    except parameter_decisions.DecisionError as e:
        unread = str(e)
    outdated = {k: why for k, c in known.items() if c.results and (why := not_of_today(c))}
    return Snapshot(answer, known, guide_state.trusted(committed_results(known)), fetched, history, {k: at for k, at in outside.items() if at}, chosen, unread,
                    outdated)


# ── The facts of one experiment ───────────────────────────────────────────────────────────────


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


def finished(campaign, snap):
    """Whether what the experiment produces is there: it ended on the grid, or its results are in git."""
    return ended_well(campaign, snap) or (campaign.key in snap.committed and not tasks_of(campaign, snap))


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
    said = (f"As tarefas deste experimento foram enviadas da cópia ~/{old}, e a cópia escolhida agora é ~/{campaign.folder}. Enviar mais tarefas "
            "misturaria resultados de duas versões do programa.")
    if not all_over(tasks_of(campaign, snap)):
        return f"{said} Espere as que já foram enviadas terminarem."
    if not all_home(campaign, snap):
        return f"{said} As que foram enviadas já terminaram: traga os resultados delas."
    return f"{said} Os resultados das que terminaram já estão aqui: use \"Começar de novo\" e envie só o que falta."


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
    return ("reset", "Começar de novo…") if all_home(campaign, snap) else ("fetch", "Trazer as que terminaram")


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
    text = ("Envia o código desta máquina para o grid, compila e faz um teste rápido. Leva de 10 a 30 min. "
            f"O programa fica em ~/{campaign.folder}.")
    new = unknown_there(campaign, snap)
    if new:
        some = bool(tasks_of(campaign, snap))
        one = len(new) == 1
        fact = ("falta 1 tarefa nova" if one else f"faltam {len(new)} tarefas novas") if some else "falta este experimento"
        what = ("de 1 tarefa deste experimento ser criada" if one else f"de {len(new)} tarefas deste experimento serem criadas") if some else \
            "de este experimento ser criado ou mudado"
        old = f"O programa que está no grid é de {day(copy['at'])}, antes {what}."
        if busy:
            return Step("install", "Instalar", "waiting", fact, f"{old} Instale de novo quando os {busy} trabalho(s) desta cópia terminarem: agora eles "
                        "trocariam de programa no meio. Até lá, não dá para enviar o que falta.")
        return Step("install", "Instalar", "ready", fact, f"{old} {text}", "install", "Instalar de novo…")
    if copy["state"] == "ready":
        help_ = f"{text} Instale de novo só quando mudar o código C++ ou os perfis."
        if elsewhere(campaign, snap):
            return Step("install", "Instalar", "done", f"tarefas em ~/{elsewhere(campaign, snap)}",
                        f"As tarefas deste experimento usam a cópia ~/{elsewhere(campaign, snap)}, e os resultados são trazidos de lá. A cópia escolhida agora, para "
                        f"os próximos envios, é ~/{campaign.folder}, de {day(copy['at'])}.")
        if busy:
            return Step("install", "Instalar", "done", f"desde {day(copy['at'])}",
                        f"{help_} Agora não dá: {busy} trabalho(s) desta cópia ainda estão no grid e trocariam de programa no meio.")
        return Step("install", "Instalar", "done", f"desde {day(copy['at'])}", help_, "install", "Instalar de novo…")
    if copy["state"] == "incomplete":
        return Step("install", "Instalar", "failed", "ficou pela metade",
                    f"{text} O código chegou ao grid, mas a compilação ou o teste rápido não terminou. Os trabalhos recusam "
                    "começar assim. Instale de novo: o que já foi feito é aproveitado.", "install", "Instalar de novo…")
    return Step("install", "Instalar", "ready", "não instalado", text, "install", "Instalar…")


def _prepare(campaign, snap):
    """The experiments this one refuses to run without."""
    needs = [snap.known[key] for key in campaign.needs]
    left = [c for c in needs if not finished(c, snap)]
    names = ", ".join(c.label for c in needs)
    if not left:
        return Step("prepare", "Preparar", "done", names, f"Este experimento lê o que \"{names}\" produziu, e isso está pronto.")
    first = left[0]
    tasks = tasks_of(first, snap)
    going = f"{count(tasks, 'COMPLETED')} de {len(first.tasks)} prontas"
    if not tasks:
        state, fact, text = "ready", "falta fazer", "Ela ainda não foi enviada."
    elif first.tied and snap.answer["campaigns"][first.key]["stale"]:
        state, fact, text = "ready", "feita com o programa antigo", "Ela foi feita antes da última instalação, e o programa novo não a aceita: refaça."
    elif count(tasks, *grid.FAILED):
        state, fact, text = "failed", going, "Ela tem tarefas que falharam."
    else:
        state, fact, text = "waiting", going, "Espere ela terminar."
    return Step("prepare", "Preparar", state, fact,
                f"Este experimento lê o que \"{first.label}\" produz, e os trabalhos recusam começar sem isso. {text}",
                f"go:{first.key}", f"Ir para \"{first.label}\"")


def _trial(campaign, snap):
    tasks = {n: t for n, t in tasks_of(campaign, snap).items() if n in campaign.smoke}
    total = len(campaign.smoke)
    text = f"Envia só {total} tarefas, uma de cada tipo, para achar um problema antes de gastar o grid com as {len(campaign.tasks)}."
    good = count(tasks, "COMPLETED")
    if good == total:
        return Step("trial", "Teste curto", "done", f"{good} de {total} prontas", text, share=1.0)
    if count(tasks, *grid.FAILED):
        return Step("trial", "Teste curto", "failed", f"{count(tasks, *grid.FAILED)} falharam",
                    f"{text} Veja a saída das que falharam (dois cliques na tarefa) antes de reenviar.", "retry", "Reenviar as que falharam…")
    if tasks:
        return Step("trial", "Teste curto", "running", f"{good} de {total} prontas", text, share=good / total)
    return Step("trial", "Teste curto", "ready", f"{total} tarefas", text, "send_trial", "Enviar o teste curto…")


def _send(campaign, snap):
    tasks, sent = tasks_of(campaign, snap), snap.answer["campaigns"].get(campaign.key, {})
    total, waiting = len(campaign.tasks), count(tasks, "WAITING")
    inside = len(tasks) - waiting
    text = (f"Esta janela só entrega a lista de tarefas. Quem pede ao grid para aceitar cada uma é o {SENDER}, que roda no servidor do grid. "
            "O grid aceita um número limitado de trabalhos; quando está cheio, esse programa tenta de novo até haver vaga.")
    if sent.get("error"):
        return Step("send", "Enviar", "failed", "o grid recusou",
                    f"O envio parou porque o grid recusou uma tarefa: {sent['error']}. Corrija a causa e continue.", "resume", "Continuar o envio")
    if moved(campaign, snap) and not waiting and inside < total:
        return Step("send", "Enviar", "failed" if all_over(tasks) else "waiting", f"{inside} de {total}, em outra cópia", moved(campaign, snap),
                    *leave_the_copy(campaign, snap), share=inside / total)
    if waiting and sent["paused"]:
        return Step("send", "Enviar", "ready", f"pausado, faltam {waiting}", f"{text} Agora ele está em pausa para este experimento.", "resume", "Continuar o envio",
                    share=inside / total)
    if waiting and not snap.answer["loop"]:
        return Step("send", "Enviar", "failed", f"parou, faltam {waiting}",
                    f"Há {waiting} tarefa(s) esperando, mas o {SENDER} não está rodando: o servidor do grid onde ele fica deve ter reiniciado. "
                    "As tarefas já aceitas não foram afetadas.", "resume", "Retomar o envio", share=inside / total)
    if waiting:
        before = ahead(campaign, snap)
        if before:
            others = " e ".join(f"\"{label}\" (faltam {n})" for _, label, n in before)
            return Step("send", "Enviar", "waiting", f"{len(before) + 1}º na ordem de envio",
                        f"O {SENDER}, que roda no servidor do grid, oferece um experimento de cada vez. Antes deste vem {others}: as {waiting} "
                        "tarefa(s) daqui só serão oferecidas depois. Não precisa fazer nada, a não ser que queira este antes: o botão troca a ordem, sem "
                        "cancelar nada.", "first", "Enviar este primeiro…", share=inside / total)
        return Step("send", "Enviar", "waiting", f"{inside} de {total} aceitas", f"{text} Não precisa fazer nada: faltam {waiting}.",
                    share=inside / total)
    if inside >= total:
        return Step("send", "Enviar", "done", f"{total} de {total} aceitas", text, share=1.0)
    rest = f"as {total - inside} que faltam" if inside else f"as {total} tarefas"
    return Step("send", "Enviar", "ready", f"{inside} de {total} aceitas" if inside else f"{total} tarefas", f"{text} {campaign.note}".strip(),
                "send_all", f"Enviar {rest}…", share=inside / total)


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
        said.append(f"Quanto tempo: as que já terminaram levaram {least} cada." if least == most else
                    f"Quanto tempo: as que já terminaram levaram de {least} a {most}, em geral {middle}.")
    if any(t["state"] == "PENDING" for t in tasks.values()):
        first = min(((t["begins"], begins(t)) for t in tasks.values() if begins(t)), default=None)
        said.append(f"O grid prevê começar a próxima em {first[1]}." if first else
                    "O grid ainda não prevê quando começa a próxima: depende dos trabalhos das outras pessoas.")
    return " ".join(said)


def _run(campaign, snap):
    tasks, total = tasks_of(campaign, snap), len(campaign.tasks)
    good, bad, stopped = count(tasks, "COMPLETED"), count(tasks, *grid.BROKEN), count(tasks, "CANCELLED")
    active, queued = count(tasks, "RUNNING", "COMPLETING"), count(tasks, "PENDING", "UNKNOWN")
    text = "O grid executa as tarefas aceitas, cada uma quando chega a vez dela na fila."
    if campaign.tied and tasks and snap.answer["campaigns"][campaign.key]["stale"]:
        return Step("run", "Rodar", "ready", "feita com o programa antigo",
                    "O programa foi instalado de novo depois destas tarefas, e o que elas deixaram no grid não serve para ele. "
                    "Comece de novo e envie outra vez.", "reset", "Começar de novo…")
    if bad and snap.answer["installs"][campaign.folder]["state"] != "ready":
        return Step("run", "Rodar", "failed", f"{bad} falharam, {good} de {total} prontas",
                    f"{text} {bad} não terminaram bem. Antes de reenviar, instale o programa: a cópia que está no grid não está inteira.", share=good / total)
    replaced = [n for n, t in tasks.items() if t["state"] in grid.FAILED and n not in {t.name for t in campaign.tasks}]
    if replaced and len(replaced) == bad + stopped:
        return Step("run", "Rodar", "failed", f"{len(replaced)} trocadas por outras",
                    f"{text} {len(replaced)} tarefa(s) canceladas ou com falha não existem mais neste experimento: ele foi dividido de outro jeito. Selecione-as na lista e "
                    "use \"Esquecer…\", para o experimento poder terminar.", share=good / total)
    if bad and moved(campaign, snap):
        return Step("run", "Rodar", "failed", f"{bad} falharam, {good} de {total} prontas",
                    f"{text} {bad} não terminaram bem. Dois cliques em uma tarefa que falhou mostram a saída dela. {moved(campaign, snap)}",
                    *leave_the_copy(campaign, snap), share=good / total)
    if bad:
        late = ("As que pararam por falta de tempo já foram reenviadas sozinhas, uma vez, para a fila de vários dias." if
                snap.answer["campaigns"][campaign.key].get("watched") else "Se passou do tempo, reenvie com um tempo limite maior.")
        return Step("run", "Rodar", "failed", f"{bad} falharam, {good} de {total} prontas",
                    f"{text} {bad} não terminaram bem. Dois cliques em uma tarefa que falhou mostram a saída dela. {late}", "retry", "Reenviar as que falharam…", share=good / total)
    if good >= total:
        return Step("run", "Rodar", "done", f"{good} de {total} prontas", text, share=1.0)
    if stopped and all_over(tasks):
        again = moved(campaign, snap)
        return Step("run", "Rodar", "failed", f"{stopped} canceladas, {good} de {total} prontas",
                    f"{text} {stopped} foram canceladas a pedido, e nenhuma está mais na fila. {again or 'O experimento só termina quando elas rodarem: reenvie, ou use \"Esquecer…\" se outras tomaram o lugar delas.'}",
                    *(leave_the_copy(campaign, snap) if again else ("retry", "Reenviar as canceladas…")), share=good / total)
    if stopped:
        text += f" {stopped} foram canceladas a pedido e não contam como falha."
    if active:
        return Step("run", "Rodar", "running", f"{good} de {total} prontas, {active} agora", f"{text} Não precisa fazer nada. {how_long(tasks)}".strip(), share=good / total)
    if queued:
        return Step("run", "Rodar", "waiting", f"{good} de {total} prontas, {queued} na fila",
                    f"{text} As {queued} estão na fila do grid, atrás de trabalhos de outras pessoas. Não precisa fazer nada. {how_long(tasks)}".strip(), share=good / total)
    return Step("run", "Rodar", "locked", f"{good} de {total} prontas" if good else "depois do envio", text, share=good / total)


def _fetch(campaign, snap):
    tasks = tasks_of(campaign, snap)
    ended = {t["job"] for t in tasks.values() if t["state"] == "COMPLETED"}
    record = snap.fetched.get(campaign.key, {"jobs": [], "at": 0})
    home = ended & set(record["jobs"])
    text = f"Copia os resultados do grid para software/nn/{campaign.results}, nesta máquina. Nada é apagado no grid."
    if ended and home == ended and len(ended) >= len(campaign.tasks):
        return Step("fetch", "Trazer", "done", f"em {day(record['at'])}", text, "fetch", "Trazer outra vez")
    if ended and len(ended) >= len(campaign.tasks):
        return Step("fetch", "Trazer", "ready", f"{len(ended)} prontas no grid", text, "fetch", "Trazer os resultados")
    if ended:
        return Step("fetch", "Trazer", "locked", f"{len(home)} de {len(ended)} já aqui" if home else "quando terminar",
                    f"{text} Ainda faltam tarefas. Dá para trazer as {len(ended)} que já terminaram, para olhar; as tabelas precisam de todas.",
                    "fetch", "Trazer as que já terminaram")
    return Step("fetch", "Trazer", "locked", "quando terminar", text)


def _tables(campaign, snap):
    record = snap.fetched.get(campaign.key)
    if not campaign.after:
        return Step("tables", "Tabelas", "absent", "falta o script",
                    "O script que faz as tabelas deste experimento ainda não foi escrito. Isso não atrapalha nada: os resultados estão guardados. "
                    "Quando ele existir, o botão aparece aqui.")
    text = ("Refaz as tabelas e os números que o texto lê e compila o PDF, nesta máquina. Cada comando confere os resultados e para se "
            "algo não fechar.")
    last = [snap.history.get(name) for name in campaign.after]
    if record and all(h and h["ok"] and h["at"] >= record["at"] for h in last):
        return Step("tables", "Tabelas", "done", f"em {day(min(h['at'] for h in last))}", text, "tables", "Refazer as tabelas")
    if record and campaign.key in snap.rebuilt:
        return Step("tables", "Tabelas", "done", f"em {day(snap.rebuilt[campaign.key])}",
                    f"{text} Desta vez eles foram rodados fora da central: ela viu que as tabelas são mais novas do que os resultados.",
                    "tables", "Refazer as tabelas")
    if record and any(h and not h["ok"] and h["at"] >= record["at"] for h in last):
        return Step("tables", "Tabelas", "failed", "um comando falhou", f"{text} Veja o erro na aba Execução e rode de novo.",
                    "tables", "Refazer as tabelas")
    return Step("tables", "Tabelas", "ready", f"{len(campaign.after)} comandos", text, "tables", "Refazer as tabelas")


def about(campaign, snap):
    """What an experiment is (explain.py). Its answer is marked as the one of an earlier run while a new run is due or under way."""
    old = campaign.key in snap.outdated or bool(not_as_chosen(campaign.key, snap)) or bool(tasks_of(campaign, snap)) and not finished(campaign, snap)
    return tuple(("Resposta da execução anterior (falta conferir com a nova)" if old and heading == "Resposta" else heading, text)
                 for heading, text in explain.experiment(campaign, snap.known))


def not_as_chosen(key, snap):
    """Why the results here do not follow what a parameter test chose, in words, or ""."""
    for s in snap.chosen:
        if s.dependent == key and s.state in parameter_decisions.BLOCKING:
            test = snap.known[s.decision].label if s.decision in snap.known else s.decision
            if s.state == "rerun":
                return (f"\"{test}\" escolheu outro valor, e {len(s.differ)} de {s.cells} partes daqui rodaram com o antigo. A primeira: {s.differ[0]}. "
                        "Escreva as configurações com o valor escolhido e rode de novo. Até lá, os programas que escrevem as tabelas e os números "
                        "do texto recusam continuar.")
            return (f"\"{test}\" não escolheu nada para {len(s.missing)} de {s.cells} partes daqui. A primeira: {s.missing[0]}. Amplie o teste até elas. "
                    "Até lá, os programas que escrevem as tabelas e os números do texto recusam continuar.")
    return ""


def _again(campaign, snap, path):
    """The path of an experiment whose results do not follow a choice: "Rodar" asks for attention, unless the new run is under way."""
    why = not_as_chosen(campaign.key, snap)
    if not why and campaign.key in snap.outdated:
        why = ("Os resultados que estão aqui foram feitos com outra configuração, e o experimento precisa rodar de novo. Até lá, os programas que escrevem "
               f"as tabelas recusam estes resultados. O que a conferência disse: {snap.outdated[campaign.key]}")
    fetch = next((s for s in path if s.key == "fetch"), None)
    if not why or tasks_of(campaign, snap) and fetch is not None and fetch.state != "done":
        return path
    return [Step(s.key, s.title, "failed", "rodar de novo", why) if s.key == "run" else s for s in path]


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
    if campaign.key in snap.committed and not tasks_of(campaign, snap):
        text = (f"Os resultados desta fase já estão no repositório (software/nn/{campaign.results}). Envie de novo só se o programa ou a "
                "configuração mudarem.")
        old = {"trial": ("send_trial", "Enviar o teste curto…"), "send": ("send_all", "Enviar de novo…"),
               "tables": ("tables", "Refazer as tabelas") if campaign.after else ("", "")}
        possible = all(s.state == "done" for s in found if s.key in ("install", "prepare"))
        # Nothing is left to do here: an install that is missing only matters to who wants to send it again.
        found = [Step(s.key, s.title, "locked", s.fact, f"Só é preciso para enviar de novo. {s.help}", s.action, s.button)
                 if s.key in ("install", "prepare") and s.state in ("ready", "failed", "waiting") else s for s in found]
        return [s if s.key in ("install", "prepare") or s.state == "absent" else
                Step(s.key, s.title, "before", "resultados no git", text if possible or s.key == "tables" else
                     f"{text} Para isso, faça antes as etapas anteriores.",
                     *(old.get(s.key, ("", "")) if possible or s.key == "tables" else ("", ""))) for s in found]
    result, open_ = [], True
    for step in found:
        if not open_ and step.state == "ready":
            step = Step(step.key, step.title, "locked", step.fact, f"{step.help} Antes, termine a etapa anterior.", share=step.share)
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
    if any(s.key == "run" and s.fact == "rodar de novo" for s in path):
        return "failed", f"rodar de novo: {'valor antigo' if not_as_chosen(campaign.key, snap) else 'perfil antigo'}", None
    if any(s.state == "before" for s in path):
        return "before", "já feita", None
    wrong = next((s for s in path if s.state == "failed" and s.key != "install"), None)  # a broken install must not hide failed tasks
    if wrong:
        bad = count(tasks, *grid.BROKEN)
        return "failed", f"{bad} de {total} falharam" if bad else wrong.fact, good / total  # the box has one short line for it
    if ended_well(campaign, snap):
        left = [s for s in path if s.state in ("ready", "failed") and s.key in ("fetch", "tables")]
        return ("ready", f"falta: {left[0].title.lower()}", 1.0) if left else ("done", f"{good} de {total} prontas", 1.0)
    if not tasks:
        return ("ready", "pode ser enviada", None) if now.key in ("trial", "send") else ("locked", f"falta: {now.title.lower()}", None)
    if now.state == "ready":
        return "ready", now.fact, good / total
    return ("running" if count(tasks, "RUNNING", "COMPLETING") else "waiting"), f"{good} de {total} prontas", good / total


def advice(campaign, snap):
    """A warning that no step carries: another experiment is about to decide whether this one runs again. Or ""."""
    if snap.unread and campaign.decided_by:
        return f"Não consegui conferir se este experimento usou os valores escolhidos: {snap.unread}"
    open_ = [snap.known[k].label for k in campaign.decided_by if k in snap.known and tasks_of(snap.known[k], snap)
             and not ended_well(snap.known[k], snap)]
    return f"Espere \"{open_[0]}\" terminar: o resultado de lá diz se este experimento precisa ser refeito." if open_ else ""


def missing_in_text(track, snap):
    """[(experiment, why)]: the experiments of a map whose results are not in the text of the thesis yet."""
    missing = []
    for campaign in snap.known.values():
        if campaign.track != track or not campaign.results:
            continue
        path = {s.key: s for s in steps(campaign, snap)}
        if path["run"].fact == "rodar de novo":
            missing.append((campaign.label, "rodou com um valor que o teste não escolheu; precisa rodar de novo"))
            continue
        ended = ended_well(campaign, snap)
        tables = path["tables"].state if "tables" in path else "done" if ended else "locked"
        if tables in ("done", "before") or path["run"].state == "before":
            continue
        missing.append((campaign.label, ("falta o script que faz as tabelas" if tables == "absent" else "falta refazer as tabelas")
                        if ended else overall(campaign, snap)[1]))
    # The studies run on this machine are in no map, and depend on the choices too.
    missing += [(s.dependent, "rodou com um valor que o teste não escolheu; precisa rodar de novo") for s in snap.chosen
                if s.dependent not in snap.known and s.state in parameter_decisions.BLOCKING
                and s.decision in snap.known and snap.known[s.decision].track == track]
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
