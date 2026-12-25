"""Sends jobs to GridUnesp and follows them, from this machine.

    run.sh jobs status [campaign]             where every task is
    run.sh jobs list                          the campaigns that can be sent
    run.sh jobs submit pfneuron --smoke       a campaign's short trial
    run.sh jobs submit pfneuron               all of it (tasks already sent are not sent again)
    run.sh jobs submit loso --tasks fsdd_dobra2,siena_dobra0
    run.sh jobs pause|resume pfneuron         stop or continue offering what is not in yet
    run.sh jobs cancel pfneuron [--tasks a,b]
    run.sh jobs retry pfneuron                send the failed tasks again
    run.sh jobs log pfneuron <task>
    run.sh jobs fetch pfneuron                bring the results to software/nn/results
    run.sh jobs reset pfneuron                forget it, to run it again after a new install
    run.sh jobs adopt pfneuron task=jobid ... follow jobs that were sent some other way

The work on the cluster is done by grid_remote.py (read its docstring: a small loop there keeps
offering the tasks while the cluster is full, also after this machine disconnects). The login comes
from scripts/pipeline/meeting01/.env and is never printed. One ssh connection is opened and reused
for ten minutes: GridUnesp locks an address that logs in too often.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time

import campaigns
from catalogue import GRID_ENV, HERE, NN, OUT, REPO

sys.path.insert(0, str(NN / "scripts/pipeline/meeting01"))
import gridunesp_config  # noqa: E402  (the path insert must run first)

MARK = "GRID-ANSWER "
FAILED = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED")
STATES = {  # what the window writes for each Slurm state
    "WAITING": "esperando vaga", "PENDING": "na fila", "RUNNING": "rodando", "COMPLETING": "terminando", "COMPLETED": "pronta",
    "FAILED": "falhou", "TIMEOUT": "passou do tempo", "CANCELLED": "cancelada", "OUT_OF_MEMORY": "faltou memória",
    "NODE_FAIL": "a máquina falhou", "UNKNOWN": "recém-enviada",
}


class GridError(RuntimeError):
    """The cluster could not be reached, or refused a request; the message says which."""


def connection():
    """(ssh options, target, environment) that share one connection; the password goes in SSHPASS only."""
    if not GRID_ENV.exists():
        raise GridError(f"falta {GRID_ENV.relative_to(REPO)}: rode uma vez, num terminal, "
                        "software/nn/scripts/pipeline/thesis/thesis_grid_watch.sh --once")
    config = gridunesp_config.load_config()
    sockets = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir(), "thesis-grid")
    os.makedirs(sockets, mode=0o700, exist_ok=True)
    options = ["-o", "ConnectTimeout=25", "-p", str(config.port), "-o", "ControlMaster=auto",
               "-o", f"ControlPath={sockets}/%C", "-o", "ControlPersist=10m"]
    prefix = ["sshpass", "-e", "ssh"] if config.uses_password else ["ssh", "-o", "BatchMode=yes"]
    return prefix + options, config.ssh_target, config.ssh_env()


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
        errors.seek(0)
        complaint = "\n".join(line for line in errors.read().splitlines() if line.strip() and not line.startswith("**"))
    lines = [line for line in result.stdout.splitlines() if line.startswith(MARK)]
    if not lines:
        raise GridError(f"o grid não respondeu (ssh terminou com código {result.returncode}): {complaint[-600:]}")
    answer = json.loads(lines[-1][len(MARK):])
    if not answer["ok"]:
        raise GridError(answer["error"])
    return answer["answer"]


def _tasks(campaign, names):
    """The campaign's tasks with these names (all of them when names is None), ready to send."""
    known = {t.name: t for t in campaign.tasks}
    unknown = sorted(set(names or ()) - set(known))
    if unknown:
        raise GridError(f"{campaign.key} não tem as tarefas {', '.join(unknown[:5])}")
    return [{"name": t.name, "args": list(t.args), "env": t.env} for t in campaign.tasks if names is None or t.name in names]


def submit(campaign, names=None, extra=()):
    """Queue tasks to be sent (all when names is None); those already sent are left alone.

    extra holds sbatch arguments that win over the campaign's own (sbatch uses the last of each).
    """
    tasks = [dict(t, args=[*t["args"], *extra]) for t in _tasks(campaign, names)]
    return call("submit", campaign=campaign.key, folder=campaign.folder, script=campaign.script, job_name=campaign.job_name, tasks=tasks)


def adopt(campaign, jobs):
    """Follow jobs sent some other way: jobs is {task: job id}."""
    return call("adopt", campaign=campaign.key, folder=campaign.folder, script=campaign.script, job_name=campaign.job_name,
                tasks=_tasks(campaign, list(jobs)), jobs=jobs)


def retry(campaign, names, extra=()):
    """Send failed tasks again, with extra sbatch arguments (more time, say)."""
    return call("retry", campaign=campaign.key, names=list(names), retry_env=campaign.retry_env, extra=list(extra))


def _changes(ssh, target, env, remote, local):
    """What a copy would do: (files it would overwrite, files that exist only here)."""
    result = subprocess.run(["rsync", "-rlt", "-n", "-i", "--delete", "-e", " ".join(ssh[2:] if ssh[0] == "sshpass" else ssh),
                             f"{target}:{remote}/", f"{local}/"], env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise GridError(f"rsync não conseguiu ler {remote}: {result.stderr.strip()[-400:]}")
    overwritten, only_here = [], []
    for line in result.stdout.splitlines():
        kind, _, name = line.partition(" ")
        if kind.startswith("*deleting"):
            only_here.append(name.strip())
        elif kind.startswith(">f") and "+" not in kind and kind[2:4] != "..":  # content or size differs
            overwritten.append(name)
    return overwritten, only_here


def fetch(campaign, show=print):
    """Bring a campaign's results home.

    Refuses when the folder here holds committed results that the copy would overwrite or would
    leave mixed with the new ones: two runs in one folder look like one run to every later script.
    """
    if not campaign.results:
        raise GridError(f"não sei em que pasta {campaign.script} escreve: descreva-o em campaigns.py")
    ssh, target, env = connection()
    call("status")  # opens the shared connection, which rsync then reuses
    folder, remote = NN / campaign.results, f"{campaign.folder}/{campaign.results}"
    tracked = set(subprocess.run(["git", "ls-files", "."], cwd=folder, capture_output=True, text=True, check=True).stdout.splitlines()
                  ) if folder.is_dir() else set()
    via = " ".join(ssh[2:]) if ssh[0] == "sshpass" else " ".join(ssh)
    if tracked:
        overwritten, only_here = _changes(ssh, target, env, remote, folder)
        clash = sorted(tracked & {*overwritten, *only_here})
        if clash:
            raise GridError(f"{folder.relative_to(REPO)} guarda resultados já registrados no git que se misturariam com os novos "
                            f"({len(clash)} arquivos, como {clash[0]}). Mova essa pasta antes: "
                            f"git mv {folder.relative_to(REPO)} {folder.relative_to(REPO)}_antigo")
    folder.mkdir(parents=True, exist_ok=True)
    with _locked(), subprocess.Popen(["rsync", "-rlt", "--info=stats1", "-e", via, f"{target}:{remote}/", f"{folder}/"], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            if line.strip():
                show(line.rstrip())
    if process.returncode:
        raise GridError(f"rsync terminou com código {process.returncode}")
    show(f"resultados em {folder.relative_to(REPO)}")


def tally(tasks):
    """How many tasks are in each state, most advanced first: 'pronta 6, rodando 3'."""
    counts = collections.Counter(STATES.get(t.get("state"), t.get("state")) for t in tasks.values())
    order = [*dict.fromkeys(STATES.values())]
    return ", ".join(f"{word} {counts[word]}" for word in sorted(counts, key=lambda w: order.index(w) if w in order else 99))


def show_status(answer, only=None):
    """Print the state of the campaigns."""
    print(f"grid: {answer['in_system']} de {answer['limit']} trabalhos no sistema; "
          f"envio automático {'rodando' if answer['loop'] else 'parado'}")
    for key, found in answer["campaigns"].items():
        if only and key != only:
            continue
        print(f"\n{key}: {tally(found['tasks'])}{' (envio pausado)' if found['paused'] else ''}")
        if found["error"]:
            print(f"  o envio parou: {found['error']}")
        for name, task in sorted(found["tasks"].items()):
            if only or task["state"] == "RUNNING" or task["state"] in FAILED:
                print(f"  {name:44} {STATES.get(task['state'], task['state']):16} {task.get('job', ''):9} "
                      f"{task.get('elapsed', ''):12} {task.get('reason', '') if task['state'] == 'PENDING' else ''}")
    if answer["others"]:
        print(f"\nfora da central: {len(answer['others'])} trabalhos")
        for job in answer["others"]:
            print(f"  {job['job']:16} {job['name']:28} {job['state']:10} {job['elapsed']}")


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, prog="run.sh jobs")
    parser.add_argument("do", choices=["status", "list", "submit", "pause", "resume", "cancel", "retry", "log", "fetch", "reset", "adopt"])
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
        show_status(call("status"), a.campaign)
        return
    if a.campaign not in known:
        parser.error(f"campanha desconhecida {a.campaign!r}; veja: run.sh jobs list")
    campaign, names = known[a.campaign], a.tasks.split(",") if a.tasks else None
    extra = ([f"--partition={a.partition}"] if a.partition else []) + ([f"--time={a.time}"] if a.time else [])
    if a.do == "submit":
        if a.smoke and not campaign.smoke:
            parser.error(f"{campaign.key} não tem teste curto")
        print(submit(campaign, list(campaign.smoke) if a.smoke else names, extra))
    elif a.do in ("pause", "resume", "reset"):
        print(call(a.do, campaign=campaign.key))
    elif a.do in ("cancel", "retry"):
        chosen = names or list(call("status")["campaigns"][campaign.key]["tasks"])
        print(call("cancel", campaign=campaign.key, names=chosen) if a.do == "cancel" else retry(campaign, chosen, extra))
    elif a.do == "log":
        if len(a.rest) != 1:
            parser.error("log precisa de uma tarefa")
        print(call("log", campaign=campaign.key, task=a.rest[0])["text"])
    elif a.do == "fetch":
        fetch(campaign)
    elif a.do == "adopt":
        print(adopt(campaign, dict(item.split("=", 1) for item in a.rest)))


if __name__ == "__main__":
    try:
        main()
    except (GridError, subprocess.TimeoutExpired) as error:
        sys.exit(f"FALHOU: {error}")
