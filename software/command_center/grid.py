"""Sends jobs to a Slurm cluster (the one chosen in the settings) and follows them, from this machine.

    run.sh jobs guide [campaign]              the steps of an experiment, which are done, and the next one
    run.sh jobs status [campaign]             where every task is
    run.sh jobs list                          the campaigns that can be sent
    run.sh jobs submit pfneuron --smoke       a campaign's short trial
    run.sh jobs submit pfneuron               all of it (tasks already sent are not sent again)
    run.sh jobs submit loso --tasks fsdd_dobra2,siena_dobra0
    run.sh jobs pause|resume pfneuron         stop or continue offering what is not in yet
    run.sh jobs first p00neuron               offer its waiting tasks before the other campaigns'
    run.sh jobs cancel pfneuron [--tasks a,b]
    run.sh jobs retry pfneuron                send the failed tasks again
    run.sh jobs log pfneuron <task>
    run.sh jobs fetch pfneuron                bring the results to software/nn/results
    run.sh jobs reset pfneuron                forget it, to run it again after a new install
    run.sh jobs watch pfneuron                have the cluster itself check the tasks (those sent from now on are watched anyway)
    run.sh jobs adopt pfneuron task=jobid ... follow jobs that were sent some other way

The work on the cluster is done by grid_remote.py (read its docstring: a small loop there keeps
offering the tasks while the cluster is full, also after this machine disconnects). The login comes
from the file named in the settings (run.sh config) and is never printed. One ssh connection is opened and reused
for ten minutes: a grid may lock an address that logs in too often (GridUnesp does).
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

import campaigns
import forecast
import workflow
import settings
from catalogue import HERE, NN, OUT, REPO

sys.path.insert(0, str(NN / "scripts/pipeline/meeting01"))
import gridunesp_config  # noqa: E402  (the path insert must run first)

MARK = "GRID-ANSWER "
FETCHED = OUT / "fetched.json"  # of GridUnesp; another grid has its own (_fetched_file). {campaign: {"at": when, "jobs": [the finished jobs whose results came home]}}
FAILED = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED")
BROKEN = tuple(s for s in FAILED if s != "CANCELLED")  # it went wrong by itself; a cancelled task was stopped by a person
STATES = {  # what the window writes for each Slurm state
    "WAITING": "esperando vaga", "PENDING": "na fila", "RUNNING": "rodando", "COMPLETING": "terminando", "COMPLETED": "pronta",
    "FAILED": "falhou", "TIMEOUT": "passou do tempo", "CANCELLED": "cancelada", "OUT_OF_MEMORY": "faltou memória",
    "NODE_FAIL": "a máquina falhou", "UNKNOWN": "recém-enviada",
}


class GridError(RuntimeError):
    """The cluster could not be reached, or refused a request; the message says which."""


class LoginError(GridError):
    """The login is missing, or the cluster refused it."""


class MixedResults(GridError):
    """The folder here holds committed results that a copy would mix with the new ones."""

    def __init__(self, folder, clash):
        """folder: the one to set aside; clash: the files in the way."""
        self.folder = folder
        super().__init__(f"{folder.relative_to(REPO)} já tem {len(clash)} arquivos de resultados que estão no git, como {clash[0]}. Os resultados novos "
                         "se misturariam com eles. Mude antes o nome dessa pasta. A janela pode fazer isso por você; no terminal, use mv.")


def connection():
    """(ssh options, target, environment) that share one connection; the password goes in SSHPASS only."""
    problem = settings.login_problem()
    if problem:
        raise LoginError(f"não foi possível entrar no grid: {problem}. Abra as Configurações para corrigir, ou use run.sh config --login no terminal")
    settings.apply()
    try:
        config = gridunesp_config.load_config()
    except SystemExit as error:
        raise LoginError(str(error)) from error
    sockets = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir(), "thesis-grid")
    os.makedirs(sockets, mode=0o700, exist_ok=True)
    options = ["-o", "ConnectTimeout=25", "-p", str(config.port), "-o", "ControlMaster=auto",
               "-o", f"ControlPath={sockets}/%C", "-o", "ControlPersist=10m"]
    return config.ssh_prefix() + options, config.ssh_target, config.ssh_env()


def _complaint(errors):
    """What ssh said, without the notices it always prints."""
    errors.seek(0)
    return "\n".join(line for line in errors.read().splitlines() if line.strip() and not line.startswith("**"))


def _login_error(code, complaint):
    """The LoginError for what ssh said, or None when the login was not the problem."""
    config = gridunesp_config.load_config()
    if code == 6 or "Host key verification failed" in complaint:  # sshpass ends with 6 when ssh asks about an unknown machine
        return LoginError(f"este computador ainda não conhece {config.host}, ou a identidade do servidor mudou. Abra um terminal, entre uma vez com "
                          f"ssh -p {config.port} {f'-i {config.key} ' if config.key else ''}{config.ssh_target}, e confira a impressão digital que aparece antes de responder yes")
    if code == 5 or "Permission denied" in complaint:  # sshpass ends with 5 for a wrong password
        what = "o usuário ou a senha" if config.uses_password else "o usuário ou a chave"
        return LoginError(f"o grid não aceitou {what}. Confira os dados nas Configurações antes de tentar de novo. Depois de alguns erros, grids "
                          "como o GridUnesp bloqueiam este computador por um tempo")
    return None


def try_login():
    """Enter the cluster once with the login as it is now; raises when it does not work."""
    ssh, target, env = connection()
    with _locked(), tempfile.TemporaryFile("w+") as errors:
        # Leave the shared connection first: it was opened with the login of then, and would hide a wrong new one.
        subprocess.run([*ssh, "-O", "exit", target], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        result = subprocess.run([*ssh, target, "echo entrou"], env=env, text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=errors, timeout=90, check=False)
        complaint = _complaint(errors)
    if "entrou" not in result.stdout:
        raise _login_error(result.returncode, complaint) or LoginError(
                         f"não foi possível conectar ao grid (o ssh terminou com o código {result.returncode}): {complaint[-300:]}")


def _locked():
    """One command at a time reaches the cluster, whoever starts it (the window or a terminal)."""
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "grid.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def call(do, **request):
    """Run one request of grid_remote.py on the login node and return its answer."""
    ssh, target, env = connection()
    source = (HERE / "grid_remote.py").read_text(encoding="utf-8")
    # The script goes to a file there (the loop it may start outlives this connection); the request follows it.
    receive = ('import sys,os,json; d=json.load(sys.stdin); r=os.path.expanduser("~/.thesis_grid"); '
               'os.makedirs(r,exist_ok=True); p=r+"/grid_remote.py"; t=p+".%d"%os.getpid(); open(t,"w").write(d["source"]); '
               'os.replace(t,p); import subprocess; '
               'sys.exit(subprocess.run([sys.executable,p],input=json.dumps(d["request"]).encode()).returncode)')
    # stderr to a file: the shared connection's background process keeps a pipe open for ten minutes.
    with _locked(), tempfile.TemporaryFile("w+") as errors:
        result = subprocess.run([*ssh, target, f"bash -lc 'python3 -c '\"'\"'{receive}'\"'\"''"], env=env, text=True,
                                input=json.dumps({"source": source, "request": {"do": do, **request}}),
                                stdout=subprocess.PIPE, stderr=errors, timeout=300, check=False)
        complaint = _complaint(errors)
    lines = [line for line in result.stdout.splitlines() if line.startswith(MARK)]
    if not lines and _login_error(result.returncode, complaint):
        raise _login_error(result.returncode, complaint)
    if not lines:
        raise GridError(f"o grid não respondeu (o ssh terminou com o código {result.returncode}): {complaint[-600:]}")
    answer = json.loads(lines[-1][len(MARK):])
    if not answer["ok"]:
        raise GridError(answer["error"])
    return answer["answer"]


def status(known):
    """Where everything is: the answer of grid_remote.status, with the programs installed for these campaigns."""
    return as_seen(call("status", installs={c.folder: c.stamp for c in known.values()}, counted={k: c.counted for k, c in known.items() if c.counted}))


ASKS = "; precisa de uma decisão"  # how the watch on the cluster ends the message of a task that failed (grid_remote.look_at)


def as_seen(answer):
    """The cluster's answer with two things said as a person sees them.

    A running task that a person cancels is asked to stop and leaves with an error code, so Slurm calls it FAILED: here it is
    CANCELLED. And the message of a failure asks for a decision for ever: once the task was sent again, or ended well, it says so.
    """
    for campaign in answer["campaigns"].values():
        tasks = campaign["tasks"]
        for task in tasks.values():
            if task["state"] in BROKEN and task.get("asked_to_stop"):
                task["state"] = "CANCELLED"
        for i, event in enumerate(campaign["events"]):
            found = re.search(r" (\S+): o trabalho (\d+) ", event)
            if event.endswith(ASKS) and found:
                task = tasks.get(found[1])
                if task is None or task.get("job") != found[2] or task["state"] == "COMPLETED":
                    campaign["events"][i] = event.removesuffix(ASKS) + "; já resolvido"
    return answer


def seconds(limit):
    """A Slurm time ("7-00:00:00", "30:00", "infinite") in seconds."""
    if limit in ("infinite", "UNLIMITED"):
        return float("inf")
    days, dash, rest = limit.rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    if dash:  # days-hours[:minutes[:seconds]]
        parts += [0] * (3 - len(parts))
    parts = [0] * (3 - len(parts)) + parts  # minutes:seconds
    return ((int(days or 0) * 24 + parts[0]) * 60 + parts[1]) * 60 + parts[2]


def examine(cluster=None):
    """Ask the grid what it has and compare it with its description: [(whether it is right, what was found, or what to do)]."""
    cluster = cluster or settings.cluster()
    found = call("examine", conda_setup=cluster["CLUSTER_CONDA_SETUP"], job_setup=cluster["CLUSTER_JOB_SETUP"])
    has = found["programs"]
    rows = [(bool(found["slurm"]), f"Slurm: {found['slurm'] or 'não encontrei o sinfo; esta máquina usa o Slurm?'}"),
            (not found["accounting"], f"Registro dos trabalhos (sacct): {found['accounting'] or 'está funcionando'}"),
            (True, f"Python {found['python']}"),
            (bool(has["rsync"]), f"rsync: {has['rsync'] or 'falta; é ele que traz e leva os arquivos'}"),
            (found["internet"], "Internet na máquina de entrada: " + ("sim" if found["internet"] else "não; a compilação baixa bibliotecas")),
            (True, f"Espaço livre na sua pasta: {found['free_gb']:.0f} GB (as bases da tese ocupam cerca de 7 GB, fora o programa e os resultados)")]
    if cluster["CLUSTER_CONDA_ENV"]:
        rows.append((bool(has["conda"]), f"conda: {has['conda'] or 'não encontrei; preencha o comando que o liga, ou deixe o ambiente vazio para usar o compilador do grid'}"))
    else:
        missing = [n for n in ("c++", "cmake", "ninja", "pkg-config", "git") if not has[n]]
        rows.append((not missing, f"Compilador do grid: {'falta ' + ', '.join(missing) if missing else 'completo'}"))
    if cluster["CLUSTER_STAGER"] == "job-nanny":
        rows.append((bool(has["job-nanny"]), f"job-nanny: {has['job-nanny'] or 'não encontrei; escolha a cópia própria'}"))
    limits = {p["name"]: p["limit"] for p in found["partitions"]}
    for key, title, least in (("CLUSTER_SBATCH_DAY", "Fila dos trabalhos de até 1 dia", 86400), ("CLUSTER_SBATCH_DAYS", "Fila dos trabalhos de vários dias", 3 * 86400)):
        name = re.search(r"--partition=([\w.-]+)", cluster[key])[1]
        if name not in limits:
            rows.append((False, f"{title}: não existe {name}; há {', '.join(limits) or 'nenhuma'}"))
        else:
            rows.append((seconds(limits[name]) >= least or "--time=" in cluster[key], f"{title}: {name}, limite {limits[name]}" + (
                "" if seconds(limits[name]) >= least else "; é menos tempo do que o pedido, então acrescente --time com um tempo que essa fila aceite")))
    rows += [(True, f"Fila {p['name']}{' (padrão)' if p['default'] else ''}: até {p['limit']}, {p['nodes']} máquinas com {p['cpus']} processadores "
                    f"e {int(p['memory'].rstrip('+')) / 1024:.0f} GB") for p in found["partitions"]]
    return rows


def _tasks(campaign, names):
    """The campaign's tasks with these names (all of them when names is None), ready to send."""
    known = {t.name: t for t in campaign.tasks}
    unknown = sorted(set(names or ()) - set(known))
    if unknown:
        raise GridError(f"{campaign.key} não tem as tarefas {', '.join(unknown[:5])}")
    return [{"name": t.name, "args": list(t.args), "env": t.env} for t in campaign.tasks if names is None or t.name in names]


def _guard(campaign):
    """How the cluster watches the campaign: where a task out of time goes, and what a finished one leaves (grid_remote.check)."""
    later = list(campaigns.days())
    limits = [a.partition("=")[2] for a in later if a.startswith("--time=")]
    return {"later": later, "later_seconds": seconds(limits[-1]), "retry_env": campaign.retry_env,
            "proofs": {t.name: list(t.proofs) for t in campaign.tasks if t.proofs}}


def watch(campaign):
    """Have the program on the login node check the tasks of a campaign that was sent before, and resend those out of time."""
    return call("guard", campaign=campaign.key, guard=_guard(campaign))


def submit(campaign, names=None, extra=()):
    """Queue tasks to be sent (all when names is None); those already sent are left alone.

    extra holds sbatch arguments that win over the campaign's own (sbatch uses the last of each).
    """
    tasks = [dict(t, args=[*t["args"], *extra]) for t in _tasks(campaign, names)]
    return call("submit", campaign=campaign.key, folder=campaign.folder, script=campaign.script, job_name=campaign.job_name, tasks=tasks,
                guard=_guard(campaign))


def adopt(campaign, jobs):
    """Follow jobs sent some other way: jobs is {task: job id}."""
    return call("adopt", campaign=campaign.key, folder=campaign.folder, script=campaign.script, job_name=campaign.job_name,
                tasks=_tasks(campaign, list(jobs)), jobs=jobs)


def retry(campaign, names, extra=()):
    """Send failed tasks again, with extra sbatch arguments (more time, say)."""
    return call("retry", campaign=campaign.key, names=list(names), retry_env=campaign.retry_env, extra=list(extra))


def _changes(ssh, target, env, remote, local):
    """What a copy would do: (files it would overwrite, files that exist only here, files it would add).

    With -c the contents are compared: without it, a file of the same size and another date passes for equal."""
    result = subprocess.run(["rsync", "-rltc", "-n", "-i", "--delete", "-e", " ".join(ssh[2:] if ssh[0] == "sshpass" else ssh),
                             f"{target}:{remote}/", f"{local}/"], env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise GridError(f"rsync não conseguiu ler {remote}: {result.stderr.strip()[-400:]}")
    overwritten, only_here, new = [], [], []
    for line in result.stdout.splitlines():
        kind, _, name = line.partition(" ")
        if kind.startswith("*deleting"):
            only_here.append(name.strip())
        elif kind.startswith(">f") and "+" not in kind and kind[2:4] != "..":  # content or size differs
            overwritten.append(name)
        elif kind.startswith(">f+"):
            new.append(name)
    return overwritten, only_here, new


def _same_but_the_home(ssh, target, env, remote, local, names):
    """Whether these text files say the same there and here, once the home folder of the account there is written "~", as in the files in git."""
    result = subprocess.run([*ssh, target, f"cd {shlex.quote(remote)} && for f in {' '.join(map(shlex.quote, names))}; do cat -- \"$f\" || exit 1; printf '\\0'; done"], env=env, capture_output=True, check=False)
    if result.returncode:
        raise GridError(f"não foi possível ler os registros de {remote}: {result.stderr.decode(errors='replace').strip()[-400:]}")
    there, here = (re.sub(rb"/home/[^/\s]+", b"~", text) for text in (result.stdout, b"".join((local / n).read_bytes() + b"\0" for n in names)))
    return there == here


def fetch(campaign, show=print):
    """Bring a campaign's results home.

    Refuses when the folder here holds committed results that the copy would overwrite or would
    leave mixed with the new ones: two runs in one folder look like one run to every later script.
    """
    if not campaign.results:
        raise GridError(f"{campaign.label} não tem uma pasta de resultados para trazer (se {campaign.script} escreve alguma, "
                        "descreva-a em campaigns.py)")
    ssh, target, env = connection()
    # The status also opens the shared connection, which rsync then reuses.
    sent = call("status")["campaigns"].get(campaign.key)
    ended = sorted(t["job"] for t in sent["tasks"].values() if t["state"] == "COMPLETED") if sent else []
    # The tasks wrote in the copy of the program they were sent from, which may not be the one of the settings any more.
    source = sent["folder"] if sent else campaign.folder
    show(f"trazendo de ~/{source} no grid")
    folder, remote = NN / campaign.results, f"{source}/{campaign.results}"
    tracked = set(subprocess.run(["git", "ls-files", "."], cwd=folder, capture_output=True, text=True, check=True).stdout.splitlines()
                  ) if folder.is_dir() else set()
    via = " ".join(ssh[2:]) if ssh[0] == "sshpass" else " ".join(ssh)
    if tracked:
        overwritten, only_here, new = _changes(ssh, target, env, remote, folder)
        clash = sorted(tracked & {*overwritten, *only_here})
        if overwritten and not new and all(n.startswith("logs/") for n in overwritten) and _same_but_the_home(ssh, target, env, remote, folder, overwritten):
            _remember(campaign, ended)  # a copy would bring the home folder of the account back into files that are public
            show(f"tudo já estava em {folder.relative_to(REPO)}; só os registros (logs) diferem, e apenas no caminho da conta do grid")
            return
        if clash and not overwritten and not new:  # all of it is here already; the rest was made from it
            _remember(campaign, ended)
            show(f"tudo já estava em {folder.relative_to(REPO)}")
            return
        if clash:
            raise MixedResults(folder, clash)
    folder.mkdir(parents=True, exist_ok=True)
    with _locked(), subprocess.Popen(["rsync", "-rlt", "--info=stats1", "-e", via, f"{target}:{remote}/", f"{folder}/"], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            if line.strip():
                show(line.rstrip())
    if process.returncode:
        raise GridError(f"rsync terminou com código {process.returncode}")
    _remember(campaign, ended)
    show(f"resultados em {folder.relative_to(REPO)}")


def _remember(campaign, jobs):
    """Write down that the results of these jobs are here."""
    record = fetched()
    record[campaign.key] = {"at": time.time(), "jobs": jobs}
    _fetched_file().write_text(json.dumps(record, indent=1), encoding="utf-8")


def _fetched_file():
    """The record of what came home from the chosen grid."""
    name = settings.load()["cluster"]
    return FETCHED if name == "gridunesp" else FETCHED.with_name(f"fetched_{name}.json")


def fetched():
    """What was brought home from the chosen grid, and when."""
    return json.loads(_fetched_file().read_text(encoding="utf-8")) if _fetched_file().exists() else {}


def set_aside(folder):
    """Rename a results folder with today's date, so that new results get a folder of their own; return the new path."""
    new = folder.with_name(f"{folder.name}_antes_de_{time.strftime('%Y%m%d_%H%M%S')}")
    folder.rename(new)
    return new


def tally(tasks):
    """How many tasks are in each state, most advanced first: 'pronta 6, rodando 3'."""
    counts = collections.Counter(STATES.get(t.get("state"), t.get("state")) for t in tasks.values())
    order = [*dict.fromkeys(STATES.values())]
    return ", ".join(f"{word} {counts[word]}" for word in sorted(counts, key=lambda w: order.index(w) if w in order else 99))


def show_status(answer, only=None):
    """Print the state of the campaigns."""
    print(f"grid: {answer['in_system']} de {answer['limit']} trabalhos no sistema; "
          f"o programa que envia e acompanha as tarefas no grid está {'ligado' if answer['loop'] else 'desligado'}")
    for key, found in answer["campaigns"].items():
        if only and key != only:
            continue
        print(f"\n{key}: {tally(found['tasks'])}{' (envio pausado)' if found['paused'] else ''}")
        if found["error"]:
            print(f"  o envio parou: {found['error']}")
        if found["watched"]:
            print("  se uma tarefa parar por falta de tempo, o grid a envia de novo para uma fila que aceita vários dias")
        for event in found["events"]:
            print(f"  {event}")
        for name, task in sorted(found["tasks"].items()):
            if only or task["state"] == "RUNNING" or task["state"] in FAILED:
                ends = forecast.of(name, found["tasks"])
                print(f"  {name:44} {STATES.get(task['state'], task['state']):16} {task.get('job', ''):9} {task.get('elapsed', ''):12} "
                      f"{forecast.in_words(ends, answer['now']) if ends else task.get('reason', '') if task['state'] == 'PENDING' else ''}")
        if said := forecast.whole(found["tasks"], answer["now"]):
            print(f"  {said}")
    if answer["others"]:
        print(f"\noutros trabalhos seus: {len(answer['others'])}")
        for job in answer["others"]:
            print(f"  {job['job']:16} {job['name']:28} {job['state']:10} {job['elapsed']}")


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, prog="run.sh jobs")
    parser.add_argument("do", choices=["guide", "status", "list", "submit", "pause", "resume", "first", "cancel", "retry", "log", "fetch", "forget", "reset", "watch", "adopt"])
    parser.add_argument("campaign", nargs="?")
    parser.add_argument("rest", nargs="*", help="log: the task; adopt: task=jobid ...")
    parser.add_argument("--tasks", help="only these, separated by commas")
    parser.add_argument("--partition", help="submit, retry: instead of the campaign's own")
    parser.add_argument("--time", help="submit, retry: time limit, as D-HH:MM:SS")
    parser.add_argument("--smoke", action="store_true", help="submit: only the short trial")
    a = parser.parse_args()
    known = campaigns.load()
    if a.do == "list":
        for c in known.values():
            print(f"{c.key:10} {len(c.tasks):4} tarefas  {c.label}  (~/{c.folder})" + (f"\n{'':25}{c.note}" if c.note else ""))
        return
    if a.do == "status":
        show_status(status(known), a.campaign)
        return
    if a.do == "guide" and not a.campaign:
        workflow.show_map(known, workflow.snapshot(known, status(known)))
        return
    if a.campaign not in known:
        parser.error(f"não existe um experimento chamado {a.campaign!r}. Para ver os nomes, use run.sh jobs list")
    campaign, names = known[a.campaign], a.tasks.split(",") if a.tasks else None
    extra = ([f"--partition={a.partition}"] if a.partition else []) + ([f"--time={a.time}"] if a.time else [])
    if a.do == "guide":
        workflow.show_path(campaign, workflow.snapshot(known, status(known)))
    elif a.do == "submit":
        if a.smoke and not campaign.smoke:
            parser.error(f"{campaign.key} não tem teste curto")
        why = workflow.cannot_send(campaign, workflow.snapshot(known, status(known)), campaign.smoke if a.smoke else names)
        if why:
            sys.exit(f"Nada foi enviado. {why}")
        print(submit(campaign, list(campaign.smoke) if a.smoke else names, extra))
    elif a.do == "watch":
        print(watch(campaign))
    elif a.do in ("pause", "resume", "first", "reset"):
        print(call(a.do, campaign=campaign.key))
    elif a.do == "forget":
        if not names:
            parser.error("forget precisa de --tasks, com as tarefas que falharam ou foram canceladas e que você não vai refazer")
        print(call("forget", campaign=campaign.key, names=names))
    elif a.do in ("cancel", "retry"):
        why = workflow.moved(campaign, workflow.snapshot(known, status(known))) if a.do == "retry" else ""
        if why:
            sys.exit(f"Nada foi reenviado. {why}")
        chosen = names or list(call("status")["campaigns"][campaign.key]["tasks"])
        print(call("cancel", campaign=campaign.key, names=chosen) if a.do == "cancel" else retry(campaign, chosen, extra))
    elif a.do == "log":
        if len(a.rest) != 1:
            parser.error("log precisa de uma tarefa")
        print(call("log", campaign=campaign.key, task=a.rest[0])["text"])
    elif a.do == "fetch":
        fetch(campaign)
    elif a.do == "adopt":
        why = workflow.moved(campaign, workflow.snapshot(known, status(known)))
        if why:
            sys.exit(f"Nada foi anotado. {why}")
        print(adopt(campaign, dict(item.split("=", 1) for item in a.rest)))


if __name__ == "__main__":
    try:
        main()
    except (GridError, subprocess.TimeoutExpired) as error:
        sys.exit(f"FALHOU: {error}")
