"""The guide: from a repository just downloaded to the final results of the thesis, one step at a time.

    run.sh guide                     where you are: every step, and the one to do now
    run.sh guide <step>              one step: what it does, its commands, how to read its results
    run.sh guide --way stored        choose: rebuild from the stored results (or: scratch, run everything again)
    run.sh guide --do                run the commands of the step to do now, here in the terminal
    run.sh guide --set coretto_folder=/path      answer a question of a step
    run.sh guide --skip <step>       leave out a step that may be left out, or use the author's stored result
    run.sh guide --done <step>       say that a step only you can judge is done
    run.sh guide --redo <step>       undo --skip and --done

guide.toml has the steps and every text (its header says what each word means), guide_state.py what is remembered, and
guide_panel.py the window's tab, which shows the same steps.

Whether a step is done is looked up each time, never assumed: a file is there, a command ended well (out/history.json)
after the steps it reads from, an experiment ended in the grid and its results are here. So the guide goes on from
where it stopped, also when part of the work was done outside it. The experiments of the grid come from campaigns.py,
and a new one enters by itself, in the place of its map.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import subprocess
import sys
import time
import tomllib
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import campaigns
import engine
import explain
import guide_state
import settings
import workflow
from catalogue import HERE, NN, REPO

FILE = HERE / "guide.toml"
OPEN = ("ready", "failed")  # the states in which there is something for the person to do
OVER = ("done", "before", "skipped")
WORDS = {**workflow.WORDS, "skipped": "deixada de fora", "before": "resultado guardado"}


@dataclass(frozen=True)
class Reading:
    """A result and how to read it (a [[step.read]] of guide.toml). path: None while the file does not exist."""

    file: str
    title: str
    what: str
    columns: tuple = ()
    example: str = ""
    care: str = ""
    path: Path = None


@dataclass(frozen=True)
class Step:
    """A step of the guide, as guide.toml describes it. campaign: the experiment of the grid it stands for, or None."""

    key: str
    chapter: str
    title: str
    ways: tuple
    what: str = ""
    why: str = ""
    gives: str = ""
    time: str = ""
    care: str = ""
    optional: bool = False
    needs: tuple = ()
    redo: tuple = ()
    check: str = ""
    proof: tuple = ()
    commands: tuple = ()  # ((name, the text of its box or None), ...)
    stored: str = ""
    settings: str = ""
    confirm: str = ""
    ask: tuple = ()
    links: tuple = ()
    read: tuple = field(default=(), hash=False)
    reads_of: tuple = ()
    campaign: object = field(default=None, repr=False)


@dataclass(frozen=True)
class Look:
    """How a step stands.

    state  as in workflow.py, or "skipped"
    fact   where it is, in a few words
    note   what to do about it, when the texts of the step do not say
    at     when it was done, to know what is older than it
    left   the commands that still have to run, for a step that has commands
    """

    step: Step
    state: str
    fact: str = ""
    note: str = ""
    at: float = 0.0
    left: tuple = ()


# ── The steps ─────────────────────────────────────────────────────────────────────────────────


def place(text):
    """Fill in the folders a path of guide.toml names."""
    return text.replace("{bases}", str(settings.DATABASES)).replace("{nn}", str(NN)).replace("{repo}", str(REPO))


def read_file():
    """guide.toml as it is."""
    return tomllib.loads(FILE.read_text(encoding="utf-8"))


def _step(entry, way):
    """A step that is written whole in guide.toml."""
    fixed = {"paths", "optional", "key", "chapter", "title", "needs", "redo", "proof", "commands", "ask", "links", "read", "reads_of"}
    return Step(entry["key"], entry["chapter"], entry["title"], tuple(entry["paths"]), optional=way in entry.get("optional", ()),
                needs=tuple(entry.get("needs", ())), redo=tuple(entry.get("redo", ())), proof=tuple(map(place, entry.get("proof", ()))),
                commands=tuple((c, None) if isinstance(c, str) else tuple(c) for c in entry.get("commands", ())), ask=tuple(entry.get("ask", ())),
                links=tuple(map(tuple, entry.get("links", ()))), read=tuple(entry.get("read", ())), reads_of=tuple(entry.get("reads_of", ())),
                **{k: v for k, v in entry.items() if k not in fixed})


def _experiment(entry, campaign):
    """A step that stands for an experiment of the grid: what it is comes from explain.py."""
    count = len(campaign.tasks)
    care = campaign.note if campaign.key in campaigns.PHASE_LABELS or not campaign.note else ""
    return Step(f"exp:{campaign.key}", entry["chapter"], campaign.label, ("scratch",), needs=(*entry.get("needs", ()), *(f"exp:{k}" for k in campaign.needs)),
                time=entry.get("time") or f"{count} tarefa{'s' if count > 1 else ''} no grid. O tempo depende da fila e do número de processadores livres.",
                care=care, check=entry.get("check", ""), campaign=campaign)


def steps(way, known):
    """Every step of a way, in order; known: campaigns.load()."""
    entries = read_file()["step"]
    named, found = {e["experiment"] for e in entries if "experiment" in e}, []
    for entry in entries:
        if "experiment" in entry:
            chosen = [entry["experiment"]] if entry["experiment"] in known else []
        elif "rest" in entry:
            order = [k for column in workflow.draw_map(entry["rest"], known).columns for k in column]
            chosen = [k for k in order if k in known and k not in named]
        else:
            if way in entry["paths"]:
                found.append(_step(entry, way))
            continue
        if way == "scratch":
            found += [_experiment(entry, known[k]) for k in chosen]
    there = {s.key for s in found}  # an experiment that no longer exists holds nothing back
    return [replace(s, needs=tuple(dict.fromkeys(n for n in map(lambda n: _one_of(n, there), s.needs) if n)),
                    redo=tuple(n for n in s.redo if n in there)) for s in found]


def _one_of(names, there):
    """"a|b" is the one that this way has."""
    return next((n for n in names.split("|") if n in there), None)


# ── How each step stands ──────────────────────────────────────────────────────────────────────


def programs():
    """The dependencies, as dependencies.py sees them: {"ok", "items"}."""
    result = subprocess.run([sys.executable, str(HERE / "dependencies.py"), "--json"], capture_output=True, text=True, check=False)
    try:
        return json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(f"Não consegui conferir os programas instalados: {(result.stderr or result.stdout).strip()[-400:]}") from None


def _check_programs(_state, facts):
    missing = [i["label"] for i in facts["programs"]["items"] if i["essential"] and not i["ok"]]
    return (not missing, f"falta: {', '.join(missing)}" if missing else "tudo instalado",
            "Feche a central e rode de novo o run.sh em um terminal: ele instala o que falta e mostra a porcentagem." if missing else "")


def _check_cluster(state, _facts):
    now = settings.cluster()["CLUSTER_NAME"]
    said = state["answers"].get("cluster") == settings.load()["cluster"]
    waits = settings.UNDECIDED in settings.cluster().values()
    if waits:
        return False, f"faltam as filas de {now}", "Abra as configurações do grid, preencha as filas e use \"Salvar e examinar\"."
    return said, now if said else f"escolhido agora: {now}", ""


def _check_login(_state, _facts):
    problem = settings.login_problem()
    return not problem, problem or "acesso preenchido", ""


def _check_raspberry(_state, _facts):
    problem = settings.raspberry_pi.problem()
    return not problem, problem or "acesso preenchido", ""


CHECKS = {"programs": _check_programs, "cluster": _check_cluster, "login": _check_login, "raspberry": _check_raspberry}


def study_paths():
    """Why the preliminary study cannot run from this account, or "": its profiles name the folder of the bases in full."""
    profile = json.loads((NN / "src/experiments/meeting01/profiles/meeting01-loso.json").read_text(encoding="utf-8"))
    root = Path(profile["dataset"]["dataset_root"]).expanduser().parent
    return "" if root == settings.DATABASES else (
        f"As configurações deste estudo procuram as bases em {root}, e nesta conta elas ficam em {settings.DATABASES}. Enquanto isso não for corrigido nos "
        "perfis (software/nn/src/experiments/meeting01/profiles), use os resultados guardados.")


def _of_commands(step, state, history, since, shared=frozenset()):
    """How far the commands of a step are. A command counts when it ended well after the steps it reads from.

    shared: the commands that other steps run too. They do not date this step: run again by another one, they would
    make everything that reads this step look old.
    """
    good = [n for n, _ in step.commands if history.get(n, {}).get("ok") and history[n]["at"] >= since]
    left, bad = [], None
    for name, box in step.commands:  # one that has to run again takes the following ones along: they read what it writes
        if name not in good or left:
            left.append((name, box))
    if left:
        last = history.get(left[0][0])
        bad = last and not last["ok"] and last["at"] >= since
    running = state["running"]
    if left and running and running["step"] == step.key and history.get(running["command"], {"at": 0})["at"] < running["at"]:
        return "failed", "foi interrompido", ("O último comando não chegou ao fim: a central foi fechada ou o computador desligou. "
                                              "Aperte o botão de novo; o que os comandos anteriores fizeram é aproveitado."), 0, tuple(left)
    if bad:
        return "failed", "o último comando falhou", "Veja o motivo na aba Execução, nas últimas linhas, e rode de novo.", 0, tuple(left)
    if left:
        fact = f"{len(step.commands) - len(left)} de {len(step.commands)} comandos prontos" if len(left) < len(step.commands) else ""
        old = since and any(history.get(n, {}).get("ok") for n, _ in left)
        return "ready", fact or ("há resultados mais novos do que ele" if old else ""), "", 0, tuple(left)
    names = [n for n, _ in step.commands]
    at = max(history[n]["at"] for n in ([n for n in names if n not in shared] or names))
    return "done", f"em {workflow.day(at)}", "", at, ()


def _of_grid(step, state, facts):
    """How an experiment of the grid stands: from the cluster when it answered, else from what it said last."""
    snap = facts["snap"]
    if snap is None:
        last = state["last"].get(step.key)
        if last and last["state"] == "done":
            return "done", last["fact"], "", last["at"]
        note = f"O guia ainda não perguntou ao grid hoje. Na última vez: {last['fact']}." if last else "O guia ainda não perguntou ao grid."
        return "ready" if not last else last["state"], last["fact"] if last else "", note, 0
    path = workflow.steps(step.campaign, snap)
    if step.key.removeprefix("exp:") in snap.committed and not workflow.tasks_of(step.campaign, snap):
        if any(s.key == "run" and s.fact == "rodar de novo" for s in path):
            return "failed", "rodar de novo", next(s.help for s in path if s.key == "run"), 0
        return "before", "resultado do autor", "", 1
    now = workflow.next_step([s for s in path if s.key != "tables"])
    ended = all(s.state == "done" for s in path if s.key in ("run", "fetch"))
    if ended:
        record = snap.fetched.get(step.campaign.key, {"at": 0})
        return "done", next(s.fact for s in reversed(path) if s.key in ("run", "fetch")), "", record["at"]
    return now.state if now.state != "done" else "waiting", f"{now.title.lower()}: {now.fact}", now.help, 0


def facts(way, snap=None, known=None):
    """Everything the states depend on, at one moment. snap: workflow.Snapshot, when the cluster was asked."""
    if known is None:
        known = snap.known if snap else campaigns.load()
    return {"way": way, "known": known, "snap": snap, "history": engine.read_history(), "programs": programs()}


def look(state, facts):  # noqa: PLR0912 -- one rule after the other, in the order in which they win
    """[Look], one for each step of the chosen way."""
    found, by_key = [], {}
    every = steps(state["way"], facts["known"])
    times = Counter(name for step in every for name in {n for n, _ in step.commands})
    shared = frozenset(name for name, count in times.items() if count > 1)
    for step in every:
        since = max((by_key[k].at for k in step.redo if by_key[k].state != "skipped"), default=0)
        waits = [by_key[k] for k in step.needs if k in by_key and by_key[k].state not in OVER]
        note, at, left = "", 0.0, ()
        if step.key in state["kept"]:
            status, fact, at = "before", "resultado do autor", 1
        elif step.key in state["skipped"]:
            status, fact = "skipped", "por sua escolha"
        elif step.campaign:
            status, fact, note, at = _of_grid(step, state, facts)
            blocked = study_paths() if step.check == "study_paths" else ""
            if blocked and status not in OVER:
                status, fact, note = "failed", "não roda nesta conta", blocked
        elif step.check in CHECKS:
            good, fact, note = CHECKS[step.check](state, facts)
            status = "done" if good else "ready"
        elif step.proof:
            there = [Path(p) for p in step.proof]
            missing = [p.name for p in there if not p.exists()]
            at = 0 if missing else max(p.stat().st_mtime for p in there)
            status, fact = ("ready", "") if missing else ("done", "já está aqui")
            if missing and step.commands:  # some commands may have ended already
                state_of, fact, note, _, left = _of_commands(step, state, facts["history"], since, shared)
                left = left or step.commands  # they ended well, and the file is gone
                status = "failed" if state_of == "failed" else "ready"
        elif step.commands:
            status, fact, note, at, left = _of_commands(step, state, facts["history"], since, shared)
            blocked = study_paths() if step.check == "study_paths" else ""
            if blocked and status not in OVER:
                status, fact, note = "failed", "não roda nesta conta", blocked
        else:
            at = state["said"].get(step.key, 0)
            status, fact = ("done", f"em {workflow.day(at)}") if at else ("ready", "")
        old = status == "done" and step.commands and not step.proof  # made from results that are being made again
        if waits and (status not in OVER or old) and not (step.campaign and status in ("running", "waiting", "failed")):
            status, fact, left = "locked", f"depois de \"{waits[0].step.title}\"", left or step.commands
        by_key[step.key] = Look(step, status, fact, note, at, left)
        found.append(by_key[step.key])
    return found


def current(looks):
    """The step to show: what failed or waits for the person, first the ones that cannot be left out; else what the grid is doing; else the last."""
    for wanted in (lambda k: k.state in OPEN and not k.step.optional, lambda k: k.state in ("running", "waiting"), lambda k: k.state in OPEN):
        for one in looks:
            if wanted(one):
                return one
    return looks[-1]


def share(looks):
    """(done, all) of the steps that cannot be left out."""
    wanted = [k for k in looks if not k.step.optional]
    return sum(k.state in OVER for k in wanted), len(wanted)


def remember(looks):
    """Keep what the grid said of the experiments, for when it cannot be asked."""
    said = {k.step.key: {"state": k.state, "fact": k.fact, "at": k.at} for k in looks
            if k.step.campaign and k.state in ("done", "running", "waiting", "failed", "ready")}
    if said:
        guide_state.change(last=said)


def may_keep(step, committed):
    """Whether the author's stored result may be used instead of running the step."""
    if step.campaign:
        return step.campaign.key in committed
    return bool(step.stored) and Path(place(step.stored)).exists()


def box_of(text, answers):
    """The text of a command's box with the answers in it, each as one word of the command."""
    if text is None:
        return None
    return re.sub(r"\{(\w+)\}", lambda m: shlex.quote(str(settings.DATABASES)) if m[1] == "bases" else shlex.quote(answers[m[1]]), text)


def wrong_answer(ask, value):
    """What is wrong with an answer, or ""."""
    if not value:
        return f"Falta dizer: {ask['label'].lower()}."
    folder = Path(value).expanduser()
    if not folder.is_dir():
        return f"A pasta {folder} não existe."
    if not list(folder.glob(ask["files"])):
        return f"A pasta {folder} não tem {ask['files']}. {ask['help']}"
    return ""


# ── Reading the results ───────────────────────────────────────────────────────────────────────

SCORE = (
    {"file": "{nn}/{results}/*_paraconsistent.csv", "title": "Pontuação de cada extrator", "what": "Um arquivo por configuração e por repetição.",
     "columns": [["alpha", "quanto as gravações de uma mesma pessoa se parecem, de 0 a 1. Maior é melhor"],
                 ["beta", "quanto as gravações de pessoas diferentes se misturam, de 0 a 1. Menor é melhor"],
                 ["d_penalized", "a distância penalizada, que resume as duas, de 0 a 2. Quanto menor, melhor"]],
     "example": "{label} tem alfa {alpha:n3}, beta {beta:n3} e distância penalizada {d_penalized:n3}."},)
ERROR = (
    {"file": "{nn}/{results}/*_metrics.csv", "title": "Erro em cada dobra", "what": "Um arquivo por configuração e por repetição, com uma linha por dobra. Cada "
     "dobra testa pessoas que a rede não viu no treino.",
     "columns": [["eer", "a taxa de erro igual: o ponto em que o sistema aceita impostores e recusa a pessoa certa na mesma proporção. 0 é perfeito; 0,5 é o mesmo "
                         "que sortear"], ["auc", "a área sob a curva ROC. 1 é perfeito; 0,5 é o mesmo que sortear"],
                 ["train_ms, infer_ms", "o tempo de treino e o de uma resposta, em milésimos de segundo"]],
     "example": "na dobra {fold}, o erro foi {eer:pct}.",
     "care": "Uma dobra sozinha diz pouco. A tese usa a média de todas as dobras e repetições, que o passo das tabelas calcula."},
    {"file": "{nn}/{results}/*_summary.json", "title": "Tudo o que uma repetição registrou", "what": "A configuração usada (config), a média das dobras (results) e a "
     "energia estimada. É o arquivo que os programas das tabelas leem.",
     "example": "{run_tag}: erro médio de {results.0.mean_eer:pct}, com {dataset.n_subjects} pessoas e {dataset.n_samples} gravações."})
STUDY = (
    {"file": "{nn}/{results}/*_comparative_metrics.csv", "title": "Erro de cada rede ao reconstruir o sinal", "what": "Um arquivo por base e por dobra, com uma linha "
     "por rede e por repetição.",
     "columns": [["model", "a rede: snn-ae usa pulsos, ann-ae é a mesma rede sem pulsos"],
                 ["mse", "o erro de reconstrução. 0 é perfeito; perto de 1 é o erro de quem responde sempre a média do trecho"],
                 ["energy_nj", "a energia estimada de uma reconstrução, em nanojoules"]],
     "example": "na base {dataset}, a rede {model} errou {mse:n3} na repetição {run}."},)


def _reads_of(campaign):
    """How to read what an experiment leaves: the same three kinds of file for every one of them, also a new one."""
    if not campaign.results:
        return ()
    if campaign.script == campaigns.THESIS:
        kinds = ERROR if campaigns.turned_on(campaigns.read_profiles(campaign.key), "classifier") else SCORE
    else:
        kinds = STUDY if campaign.program == "meeting01" else ()
    return tuple({**r, "file": r["file"].replace("{results}", campaign.results)} for r in kinds)


def _format(value, how):
    """A value for the text: with a decimal comma, and rounded as asked."""
    if how is None:
        text = f"{value:g}" if isinstance(value, float) else str(value)
        return text.replace(".", ",") if re.fullmatch(r"-?\d+\.\d+", text) else text
    number = float(value)
    if how == "pct":
        return f"{100 * number:.1f} %".replace(".", ",")
    if how == "of100":
        return f"{100 * number:.0f}"
    return f"{number:.{int(how.removeprefix('n'))}f}".replace(".", ",")


def _value(data, path):
    """The value at voice.by_family.hc.label; a number is a place in a list."""
    for part in path.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def example_of(entry, path):
    """The example with the numbers of the file as it is now. A column that is gone is an error, not an empty text."""
    text = entry.get("example", "")
    if not text:
        return ""
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(encoding="utf-8", newline="") as file:
            wanted = entry.get("row", {})
            data = next((r for r in csv.DictReader(file) if all(r[k] == v for k, v in wanted.items())), None)
        if data is None:
            raise ValueError(f"{path}: não há linha com {entry.get('row') or 'dados'}")
        return re.sub(r"\{([\w.]+)(?::(\w+))?\}", lambda m: _format(data[m[1]], m[2]), text)
    return re.sub(r"\{([\w./]+)(?::(\w+))?\}", lambda m: _format(_value(data, m[1]), m[2]), text)


def readings(step, every):
    """[Reading] of a step, and of the steps it gathers; every: the steps of this way, by key."""
    entries = [*(_reads_of(step.campaign) if step.campaign else step.read), *(r for k in step.reads_of if k in every for r in every[k].read)]
    found = []
    for entry in entries:
        path = Path(place(entry["file"]))
        there = next(iter(sorted(path.parent.glob(path.name))), None) if "*" in path.name else path if path.exists() else None
        try:
            example = example_of(entry, there) if there else ""
        except (KeyError, IndexError, TypeError, ValueError) as problem:
            example = f"não consegui montar o exemplo ({type(problem).__name__}: {problem}); o formato do arquivo mudou."
        found.append(Reading(str(path.relative_to(REPO)) if REPO in path.parents else str(path), entry["title"], entry["what"],
                             tuple(map(tuple, entry.get("columns", ()))), example, entry.get("care", ""), there))
    return found


# ── What a step says ──────────────────────────────────────────────────────────────────────────


def about(step, known):
    """[(heading, text)] that explain a step; an experiment's come from explain.py."""
    if step.campaign:
        rows = [*explain.experiment(step.campaign, known),
                ("Como é feito", "Este computador só envia o trabalho e busca o resultado. As contas são feitas no grid, e durante elas este computador pode ficar desligado."),
                ("O que você recebe", f"Os resultados na pasta software/nn/{step.campaign.results}." if step.campaign.results else
                 "Nada neste computador: o resultado fica no grid, onde os outros experimentos o leem.")]
    else:
        rows = [("O que vai ser feito", step.what), ("Por que", step.why), ("O que você recebe", step.gives)]
    rows.append(("Quanto demora", step.time))
    return [(h, t) for h, t in (*rows, ("Bom saber" if step.campaign else "Atenção", step.care)) if t]


# ── In a terminal ─────────────────────────────────────────────────────────────────────────────

SIGNS = {**workflow.SIGNS, "skipped": "-", "before": "="}


def show_ways():
    """Print the two ways, to choose one."""
    text = read_file()
    print(f"{text['welcome']}\n")
    for key, way in text["ways"].items():
        print(f"{way['title']}  (run.sh guide --way {key})\n  {way['about']}\n  Responde: {way['answers']}\n  Tempo: {way['time']}\n")


def show_list(looks):
    """Print every step by chapter, and the one to do now."""
    chapter = None
    for one in looks:
        if one.step.chapter != chapter:
            chapter = one.step.chapter
            print(f"\n{chapter}")
        print(f"  {SIGNS[one.state]} {one.step.title}  [{one.step.key}]: {WORDS[one.state]}{f', {one.fact}' if one.fact else ''}{' (opcional)' if one.step.optional else ''}")
    done, total = share(looks)
    now = current(looks)
    print(f"\n{done} de {total} passos prontos. Agora: {now.step.title}\n  run.sh guide {now.step.key}")


def show_step(one, looks, known, committed):
    """Print a step: what it is, what to do, and how to read what it leaves."""
    step = one.step
    print(f"{step.title}  [{step.key}]\n{WORDS[one.state]}{f', {one.fact}' if one.fact else ''}\n{explain.as_text(about(step, known))}")
    print(f"\n{one.note}" if one.note else "", end="\n" if one.note else "")
    for text, address in step.links:
        print(f"  {text}: {address}")
    for ask in step.ask:
        print(f"  {ask['label']}: {ask['help']}\n    run.sh guide --set {ask['name']}=…")
    if one.state not in OVER and one.state != "locked":
        if step.campaign:
            print(f"\nPara fazer: run.sh jobs guide {step.campaign.key}")
        elif one.left:
            print("\nPara fazer: run.sh guide --do\n" + "\n".join(f"  {engine.find(name).label}  [{name}]" for name, _ in one.left))
        elif step.settings:
            print("\nPara fazer: run.sh config --help")
        if step.confirm:
            print(f"\n{step.confirm}: run.sh guide --done {step.key}")
        if step.optional or may_keep(step, committed):
            print(f"\nPara {'usar o resultado do autor' if may_keep(step, committed) else 'pular'}: run.sh guide --skip {step.key}")
    if one.state in OVER and one.state != "skipped" or step.key == "read":
        for r in readings(step, {k.step.key: k.step for k in looks}):
            print(f"\n{r.title}\n  arquivo: {r.path.relative_to(REPO) if r.path and REPO in r.path.parents else r.path or f'{r.file} (ainda não existe)'}\n  {r.what}")
            for name, meaning in r.columns:
                print(f"    {name}: {meaning}.")
            print("".join(f"  {label}: {text}\n" for label, text in (("Exemplo", r.example), ("Cuidado", r.care)) if text), end="")


def do(one, state):
    """Run what is left of a step, one command after the other; stop at the first that fails."""
    for ask in one.step.ask:
        problem = wrong_answer(ask, state["answers"].get(ask["name"], ""))
        if problem:
            sys.exit(f"{problem}\n  run.sh guide --set {ask['name']}=…")
    if not one.left:
        sys.exit(f"\"{one.step.title}\" não tem comando para rodar aqui: veja run.sh guide {one.step.key}")
    for name, box in one.left:
        guide_state.change(running={"step": one.step.key, "command": name, "at": guide_state.now()})
        given = {} if box is None else {"args": box_of(box, state["answers"])}
        good = engine.run_target(name, given, confirmed=False)
        guide_state.change(running=None)
        if not good:
            sys.exit(1)


def leave_out(key, looks, committed):
    """Skip a step, or use the author's result in its place."""
    step = next(k.step for k in looks if k.step.key == key)
    if may_keep(step, committed):
        guide_state.change(kept={key: guide_state.now()})
    elif step.optional:
        guide_state.change(skipped={key: guide_state.now()})
    else:
        raise guide_state.StateError(f"\"{step.title}\" não pode ser pulado: os passos seguintes precisam dele.")


def say_done(key, looks):
    """The person says that a step is done."""
    step = next(k.step for k in looks if k.step.key == key)
    if not step.confirm:
        raise guide_state.StateError(f"\"{step.title}\" é conferido pelo próprio guia; não é preciso dizer que está pronto.")
    guide_state.change(**({"answers": {"cluster": settings.load()["cluster"]}} if step.check == "cluster" else {"said": {key: guide_state.now()}}))


def undo(key):
    """Forget that a step was left out, kept, or said to be done."""
    guide_state.change(skipped={key: None}, kept={key: None}, said={key: None})


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, prog="run.sh guide")
    parser.add_argument("step", nargs="?")
    parser.add_argument("--way", choices=["stored", "scratch"])
    parser.add_argument("--do", action="store_true", help="roda os comandos do passo de agora")
    parser.add_argument("--set", action="append", default=[], metavar="nome=valor")
    parser.add_argument("--skip", metavar="passo")
    parser.add_argument("--done", metavar="passo")
    parser.add_argument("--redo", metavar="passo")
    parser.add_argument("--grid", action="store_true", help="pergunta ao grid como estão os experimentos")
    a = parser.parse_args()
    settings.apply()
    if a.way:
        guide_state.change(way=a.way)
    if a.set:
        guide_state.change(answers=dict(item.partition("=")[::2] for item in a.set))
    state = guide_state.load()
    if not state["way"]:
        show_ways()
        return
    known, snap = campaigns.load(), None
    if a.grid:
        import grid
        snap = workflow.snapshot(known, grid.status(known))
    committed, now = workflow.committed_results(known), facts(state["way"], snap, known)
    looks = look(state, now)
    remember(looks) if snap else None
    names = {k.step.key for k in looks}
    for key in filter(None, (a.step, a.skip, a.done, a.redo)):
        if key not in names:
            sys.exit(f"não há o passo {key!r} (os nomes estão entre colchetes em run.sh guide)")
    if a.skip or a.done or a.redo:
        if a.skip:
            leave_out(a.skip, looks, committed)
        if a.done:
            say_done(a.done, looks)
        if a.redo:
            undo(a.redo)
        looks = look(guide_state.load(), now)
    if a.do:
        do(next(k for k in looks if k.step.key == a.step) if a.step else current(looks), state)
    elif a.step:
        show_step(next(k for k in looks if k.step.key == a.step), looks, known, committed)
    else:
        show_list(looks)


if __name__ == "__main__":
    try:
        main()
    except (settings.SettingsError, RuntimeError) as error:
        sys.exit(f"FALHOU: {error}")
