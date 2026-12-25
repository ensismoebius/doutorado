"""The half of the command centre that runs on GridUnesp's login node (its python3 is 3.6: stdlib only).

grid.py sends this file and one request over ssh; the answer is one JSON object on stdout.

Why a loop lives here. The cluster holds at most 10 000 jobs and is often within 20 of that, so an
array of hundreds of tasks is refused whole, and even a single job may have to be offered many
times. `submit` only writes down what to send; a small process on the login node (start_loop) offers
the tasks one at a time until each is accepted. It keeps going after the window is closed, and
sleeps between offers.

Everything it knows is in ~/.thesis_grid, outside the installed copies (a deploy deletes files it
does not know):

    <campaign>/queue.json        folder, script, job name, and the tasks asked for, in order
    <campaign>/tasks/<t>.json    the job of a task: {"job", "state", "elapsed", ...}
    <campaign>/paused            present: the loop passes over this campaign
    <campaign>/error             why the loop paused it (sbatch refused the job for good)
    loop.lock                    held by the loop while it runs
"""
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.expanduser("~/.thesis_grid")
WAIT = 20  # seconds between offers while the cluster is full
FULL = re.compile(r"temporarily|timed out|Unable to contact|Connection refused|MaxSubmitJob|try again", re.I)
ENDED = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED")


def run(command, env=None, cwd=None, timeout=120):
    """(exit code, stdout, stderr) of a command; a timeout is exit code 124."""
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, env=env, cwd=cwd)
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        out, err = process.communicate()
        return 124, out, err + "\ntimed out"
    return process.returncode, out, err


def must(command):
    """stdout of a command that has to succeed."""
    code, out, err = run(command)
    if code:
        raise RuntimeError("{} failed ({}): {}".format(command[0], code, err.strip()))
    return out


def save(path, value):
    """Write JSON so that a reader never sees half of it."""
    temporary = "{}.{}".format(path, os.getpid())
    with open(temporary, "w") as file:
        json.dump(value, file)
    os.replace(temporary, path)


def read(path):
    """Read a JSON file."""
    with open(path) as file:
        return json.load(file)


def place(campaign, *parts):
    """A path inside a campaign's folder; the name must be a plain word."""
    if not re.match(r"^\w+$", campaign):
        raise RuntimeError("bad campaign name: {!r}".format(campaign))
    return os.path.join(ROOT, campaign, *parts)


def task_file(campaign, task):
    """Where a task's job is written down."""
    if not re.match(r"^[\w.+-]+$", task):
        raise RuntimeError("bad task name: {!r}".format(task))
    return place(campaign, "tasks", task + ".json")


def campaigns():
    """The campaigns with a queue, oldest request first."""
    files = glob.glob(os.path.join(ROOT, "*", "queue.json"))
    names = [os.path.basename(os.path.dirname(f)) for f in files]
    return sorted((n for n in names if re.match(r"^\w+$", n)), key=lambda n: read(place(n, "queue.json"))["asked"])


def waiting(campaign):
    """The tasks asked for and not yet accepted by Slurm."""
    return [t for t in read(place(campaign, "queue.json"))["tasks"] if not os.path.exists(task_file(campaign, t["name"]))]


# The loop


def loop_running():
    """Whether the submission loop is alive: it holds the lock while it runs."""
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, "loop.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        return False


def start_loop():
    """Start the loop, detached from this ssh session, unless it is running."""
    if loop_running():
        return
    with open(os.path.join(ROOT, "loop.log"), "a") as log:
        subprocess.Popen(["nice", sys.executable, os.path.abspath(__file__), "loop"], stdin=subprocess.DEVNULL, stdout=log,
                         stderr=log, preexec_fn=os.setsid, close_fds=True, cwd=os.path.expanduser("~"))


def accepted_before(mark):
    """The job that carries this comment, if Slurm accepted it while sbatch reported a timeout."""
    code, out, _ = run(["squeue", "-h", "-u", os.environ["USER"], "-o", "%F|%k"])
    for line in out.splitlines() if code == 0 else []:
        job, _, comment = line.partition("|")
        if comment == mark:
            return job
    return None


def offer(campaign, queue, task):
    """Offer one task to Slurm. Returns "in", "full" (try later) or the reason it was refused for good."""
    mark = "grid:{}/{}".format(campaign, task["name"])
    env = dict(os.environ)
    for key, value in task["env"].items():
        env.pop(key, None)
        if value is not None:
            env[key] = value
    folder = os.path.expanduser("~/" + queue["folder"])
    if not os.path.isfile(os.path.join(folder, queue["script"])):
        return "{}/{} does not exist: install the program first".format(folder, queue["script"])
    with open(os.path.join(folder, queue["script"])) as script:
        for output in re.findall(r"^#SBATCH --(?:output|error)=(\S+)/", script.read(), re.M):
            os.makedirs(os.path.join(folder, output), exist_ok=True)
    command = ["sbatch", "--parsable", "--job-name=" + queue["job_name"], "--comment=" + mark]
    code, out, err = run(command + task["args"] + [queue["script"]], env, folder, 300)
    job = out.strip().split(";")[0] if code == 0 else accepted_before(mark)
    if job:
        save(task_file(campaign, task["name"]), {"job": job, "sent": time.time()})
        return "in"
    return "full" if FULL.search(err) or code == 124 else err.strip() or "sbatch exit {}".format(code)


def loop():
    """Offer every waiting task until all are in. One loop at a time."""
    with open(os.path.join(ROOT, "loop.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        while True:
            active = [c for c in campaigns() if not os.path.exists(place(c, "paused")) and waiting(c)]
            if not active:
                return
            campaign = active[0]
            task = waiting(campaign)[0]
            result = offer(campaign, read(place(campaign, "queue.json")), task)
            print(time.strftime("%F %T"), campaign, task["name"], result, flush=True)
            if result == "full":
                time.sleep(WAIT)
            elif result != "in":
                with open(place(campaign, "error"), "w") as file:
                    file.write("{}: {}".format(task["name"], result))
                open(place(campaign, "paused"), "w").close()


# Requests


def submit(request):
    """Add tasks to a campaign's queue and make sure the loop runs."""
    campaign = request["campaign"]
    os.makedirs(place(campaign, "tasks"), exist_ok=True)
    path = place(campaign, "queue.json")
    old = read(path)["tasks"] if os.path.exists(path) else []
    known = {t["name"] for t in old}
    new = [t for t in request["tasks"] if t["name"] not in known]
    queue = {k: request[k] for k in ("folder", "script", "job_name")}
    queue.update(asked=time.time(), tasks=old + new)
    save(path, queue)
    resume(request)
    return {"added": len(new), "already": len(request["tasks"]) - len(new)}


def resume(request):
    """Let the loop work on a campaign (again)."""
    for name in ("paused", "error"):
        if os.path.exists(place(request["campaign"], name)):
            os.remove(place(request["campaign"], name))
    start_loop()
    return {}


def pause(request):
    """Stop offering the campaign's waiting tasks; accepted jobs go on."""
    open(place(request["campaign"], "paused"), "w").close()
    return {}


def adopt(request):
    """Write down jobs that were sent by other means: tasks is {name: job id}."""
    submit(dict(request, tasks=[]))
    path = place(request["campaign"], "queue.json")
    queue = read(path)
    known = {t["name"] for t in queue["tasks"]}
    queue["tasks"] += [t for t in request["tasks"] if t["name"] not in known]
    for name, job in request["jobs"].items():
        save(task_file(request["campaign"], name), {"job": str(job), "sent": time.time()})
    save(path, queue)
    return {"adopted": len(request["jobs"])}


def cancel(request):
    """Cancel tasks. A running job whose script handles USR1 is asked to stop, so its results come home."""
    campaign, chosen = request["campaign"], set(request["names"])
    refresh()
    path = place(campaign, "queue.json")
    queue = read(path)
    with open(os.path.join(os.path.expanduser("~/" + queue["folder"]), queue["script"])) as script:
        polite = "--signal=B:USR1" in script.read()
    left = {t["name"] for t in waiting(campaign)} & chosen
    queue["tasks"] = [t for t in queue["tasks"] if t["name"] not in left]
    save(path, queue)
    cancelled = []
    for name in sorted(chosen - left):
        entry = read(task_file(campaign, name))
        if entry.get("state") in ENDED:
            continue
        softly = ["--batch", "--signal=USR1"] if polite and entry.get("state") == "RUNNING" else []
        must(["scancel"] + softly + [entry["job"]])
        cancelled.append(name)
    return {"cancelled": len(cancelled), "removed": len(left)}


def retry(request):
    """Send failed tasks again; the record of the failed job is kept beside the new one."""
    campaign, chosen = request["campaign"], set(request["names"])
    refresh()
    path = place(campaign, "queue.json")
    queue = read(path)
    again = []
    for task in queue["tasks"]:
        file = task_file(campaign, task["name"])
        if task["name"] not in chosen or not os.path.exists(file):
            continue
        entry = read(file)
        if entry.get("state") not in ENDED or entry["state"] == "COMPLETED":
            continue
        os.replace(file, "{}.{}.old".format(file, entry["job"]))
        task["env"].update(request.get("retry_env") or {})
        task["args"] += request.get("extra") or []
        again.append(task["name"])
    queue["asked"] = time.time()
    save(path, queue)
    resume(request)
    return {"again": len(again)}


def reset(request):
    """Forget a campaign (after a new install, to run it again); its records are renamed, not deleted."""
    states = [e.get("state") for e in refresh()[request["campaign"]]["tasks"].values()]
    alive = [s for s in states if s not in ENDED and s != "WAITING"]
    if alive:
        raise RuntimeError("{} jobs of this campaign are still in the cluster; cancel them first".format(len(alive)))
    kept = place(request["campaign"]) + "." + time.strftime("%Y%m%d-%H%M%S")
    os.rename(place(request["campaign"]), kept)
    return {"kept": kept}


def refresh():
    """Update every task's state from Slurm; return {campaign: {...}}."""
    result, open_jobs = {}, {}
    for campaign in campaigns():
        queue, tasks = read(place(campaign, "queue.json")), {}
        for task in queue["tasks"]:
            file = task_file(campaign, task["name"])
            tasks[task["name"]] = read(file) if os.path.exists(file) else {"state": "WAITING"}
            if tasks[task["name"]].get("state") not in ENDED + ("WAITING",):
                open_jobs[tasks[task["name"]]["job"]] = (campaign, task["name"])
        error = place(campaign, "error")
        result[campaign] = {"tasks": tasks, "paused": os.path.exists(place(campaign, "paused")), "folder": queue["folder"],
                            "error": open(error).read() if os.path.exists(error) else ""}
    jobs = sorted(open_jobs)
    for start in range(0, len(jobs), 400):
        rows = must(["sacct", "-X", "-n", "-P", "-o", "JobID,State,Elapsed,Start,End,ExitCode,NodeList", "-j",
                     ",".join(jobs[start:start + 400])])
        for row in rows.splitlines():
            job, state, elapsed, began, ended, code, node = row.split("|")
            campaign, name = open_jobs.get(re.split(r"[_.]", job)[0], (None, None))
            if campaign:
                result[campaign]["tasks"][name].update(state=state.split()[0], elapsed=elapsed, start=began, end=ended,
                                                       code=code, node=node)
    for campaign, name in open_jobs.values():
        entry = result[campaign]["tasks"][name]
        entry.setdefault("state", "UNKNOWN")  # accepted a moment ago: not in the accounting yet
        save(task_file(campaign, name), entry)
    return result


def status(_request):
    """Everything the window shows, in one answer."""
    found = refresh()
    mine = {e["job"]: (c, n) for c, v in found.items() for n, e in v["tasks"].items() if "job" in e}
    others = []
    for row in must(["squeue", "-h", "-u", os.environ["USER"], "-o", "%F|%i|%j|%P|%T|%M|%r|%S"]).splitlines():
        base, job, name, partition, state, elapsed, reason, begins = row.split("|", 7)
        if base in mine:
            campaign, task = mine[base]
            found[campaign]["tasks"][task].update(state=state, elapsed=elapsed, reason=reason, partition=partition, begins=begins)
        else:
            others.append({"job": job, "name": name, "partition": partition, "state": state, "elapsed": elapsed, "reason": reason})
    limit = re.search(r"MaxJobCount\s*=\s*(\d+)", must(["scontrol", "show", "config"]))
    if not limit:
        raise RuntimeError("scontrol show config no longer prints MaxJobCount")
    return {"campaigns": found, "others": others, "loop": loop_running(), "now": time.time(),
            "in_system": len(must(["squeue", "-h", "-r", "-o", "%i"]).splitlines()), "limit": int(limit.group(1))}


def log(request):
    """The end of a task's output files."""
    entry = read(task_file(request["campaign"], request["task"]))
    folder = os.path.expanduser("~/" + read(place(request["campaign"], "queue.json"))["folder"])
    files = sorted(glob.glob("{}/*{}*.out".format(folder, entry["job"])) + glob.glob("{}/*{}*.err".format(folder, entry["job"])) +
                   glob.glob("{}/*_logs/{}*.out".format(folder, entry["job"])) +
                   glob.glob("{}/results/thesis/{}/logs/{}.log".format(folder, request["campaign"], request["task"])))
    parts = []
    for path in files:
        with open(path, "rb") as file:
            file.seek(max(0, os.path.getsize(path) - 20000))
            parts.append("==> {} <==\n{}".format(path, file.read().decode("utf-8", "replace")))
    return {"text": "\n\n".join(parts) or "o trabalho {} ainda não escreveu nada".format(entry["job"])}


REQUESTS = {f.__name__: f for f in (submit, resume, pause, adopt, cancel, retry, reset, status, log)}


def main():
    """The loop, or one request read from stdin."""
    if sys.argv[1:] == ["loop"]:
        loop()
        return
    request = json.load(sys.stdin)
    try:
        answer = {"ok": True, "answer": REQUESTS[request["do"]](request)}
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        answer = {"ok": False, "error": "{}: {}".format(type(error).__name__, error)}
    print("GRID-ANSWER " + json.dumps(answer))


if __name__ == "__main__":
    main()
