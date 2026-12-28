"""The half of the command centre that runs on the grid's login node (GridUnesp's python3 is 3.6: stdlib only).

grid.py sends this file and one request over ssh; the answer is one JSON object on stdout.

Why a loop lives here. GridUnesp holds at most 10 000 jobs and is often within 20 of that, so an
array of hundreds of tasks is refused whole, and even a single job may have to be offered many
times. `submit` only writes down what to send; a small process on the login node (start_loop) offers
the tasks one at a time until each is accepted. It keeps going after the window is closed, and
sleeps between offers.

The same process watches what was sent (check): every ten minutes it asks Slurm how the tasks ended,
confirms that each finished task left its results, and sends again, to the queue for jobs of several
days, a task stopped by its time limit. Everything else that fails waits for a person. The process
ends when nothing is left to send or to watch. While it has work, a line in the user's crontab starts
it again if the login node restarts; it takes the line out when it ends.

Everything it knows is in ~/.thesis_grid, outside the installed copies (a deploy deletes files it
does not know):

    <campaign>/queue.json        folder, script, job name, and the tasks asked for, in order
    <campaign>/tasks/<t>.json    the job of a task: {"job", "state", "elapsed", ...}
    <campaign>/paused            present: the loop passes over this campaign
    <campaign>/error             why the loop paused it (sbatch refused the job for good)
    <campaign>/guard.json        how to watch it: {"later": sbatch arguments of the longer queue, "later_seconds",
                                 "proofs": {task: files it leaves when it ends well}, "retry_env"}
    <campaign>/events.log        what the watch found and did, one line each
    loop.lock                    held by the loop while it runs
    state.lock                   held while one process reads and rewrites the files above
"""
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.expanduser("~/.thesis_grid")
WAIT = 20  # seconds between offers while the cluster is full
CHECK = 600  # seconds between two looks at the tasks already sent
IDLE = 60  # seconds between two looks for new tasks to offer, while it only watches
SLACK = 120  # seconds of difference accepted between Slurm's times and ours
CRON = "# thesis-grid watch"
FULL = re.compile(r"temporarily|timed out|Unable to contact|Connection refused|MaxSubmitJob|try again", re.I)
TROUBLE = (RuntimeError, OSError, ValueError, KeyError, IndexError)  # Slurm did not answer, or a file changed under us: try again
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


class only_one:
    """`with only_one():` keeps the loop and a request from rewriting the same files at the same time."""

    def __enter__(self):
        os.makedirs(ROOT, exist_ok=True)
        self.lock = open(os.path.join(ROOT, "state.lock"), "a")
        fcntl.flock(self.lock, fcntl.LOCK_EX)

    def __exit__(self, *_):
        self.lock.close()


def alive():
    """The watched campaigns with a task in the cluster, or one that ended and was not looked at yet (check)."""
    return [c for c in campaigns() if os.path.exists(place(c, "guard.json")) and any(
        os.path.exists(f) and not read(f).get("checked") for f in (task_file(c, t["name"]) for t in read(place(c, "queue.json"))["tasks"]))]


def to_offer():
    """The campaigns with tasks to offer now."""
    return [c for c in campaigns() if not os.path.exists(place(c, "paused")) and waiting(c)]


def keep_alive(wanted):
    """Have cron start the loop again after a restart of the login node, or stop doing so. Other lines are left as they are."""
    code, out, err = run(["crontab", "-l"])
    if code and "no crontab" not in err:
        raise RuntimeError("crontab -l failed ({}): {}".format(code, err.strip()))
    lines = out.splitlines() if code == 0 else []
    others = [line for line in lines if not line.endswith(CRON)]
    line = "*/30 * * * * bash -lc 'python3 {} loop >> {}/loop.log 2>&1' {}".format(os.path.abspath(__file__), ROOT, CRON)
    new = others + [line] if wanted else others
    if new == lines:
        return
    if new:
        path = os.path.join(ROOT, "crontab.new")
        with open(path, "w") as file:
            file.write("\n".join(new) + "\n")
        must(["crontab", path])
    else:
        must(["crontab", "-r"])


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
    """Offer one task to Slurm. Returns "in", "gone" (cancelled meanwhile), "full" (try later) or why it was refused for good."""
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
        with only_one():  # sbatch may take minutes: the task can have been cancelled, or its campaign forgotten, in between
            path = place(campaign, "queue.json")
            if os.path.exists(path) and task["name"] in {t["name"] for t in read(path)["tasks"]}:
                save(task_file(campaign, task["name"]), {"job": job, "sent": time.time()})
                return "in"
        must(["scancel", job])
        return "gone"
    return "full" if FULL.search(err) or code == 124 else err.strip() or "sbatch exit {}".format(code)


def loop():
    """Offer every waiting task until all are in, and watch the watched campaigns until they end. One loop at a time."""
    with open(os.path.abspath(__file__), encoding="utf-8") as file:
        source = file.read()
    with open(os.path.join(ROOT, "loop.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        checked, watching = 0, []
        while True:
            with open(os.path.abspath(__file__), encoding="utf-8") as file:
                if file.read() != source:  # a newer version arrived: go on with it (exec lets go of the lock)
                    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), "loop"])
            try:
                if time.time() - checked >= CHECK:
                    checked = time.time()
                    keep_alive(bool(alive() or to_offer()))
                    with only_one():
                        check()
                        watching = alive()
                with only_one():
                    active = to_offer()
                    if active:
                        campaign, queue = active[0], read(place(active[0], "queue.json"))
                        task = waiting(campaign)[0]
                    elif not watching and not alive():
                        keep_alive(False)
                        fcntl.flock(lock, fcntl.LOCK_UN)  # before state.lock: who sends a task next has to see that nobody is here
                        return
                if not active:
                    time.sleep(IDLE)
                    continue
                result = offer(campaign, queue, task)
                print(time.strftime("%F %T"), campaign, task["name"], result, flush=True)
                if result == "full":
                    time.sleep(WAIT)
                elif result not in ("in", "gone"):
                    with only_one():
                        with open(place(campaign, "error"), "w") as file:
                            file.write("{}: {}".format(task["name"], result))
                        open(place(campaign, "paused"), "w").close()
            except TROUBLE as error:
                print(time.strftime("%F %T"), "{}: {}".format(type(error).__name__, error), flush=True)
                time.sleep(IDLE)


# The watch


def seconds(elapsed):
    """Slurm's elapsed time ("1-02:03:04", "02:03:04", "03:04") in seconds."""
    days, _, rest = elapsed.rpartition("-")
    total = 0
    for part in rest.split(":"):
        total = total * 60 + int(part)
    return int(days or 0) * 86400 + total


def moment(text):
    """A time written by Slurm, in seconds since 1970; None for its words ("Unknown", "None")."""
    try:
        return time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def warning_time(campaign):
    """How many seconds before the limit the job is told to stop (#SBATCH --signal=...@<seconds>); 0 when it is not told."""
    queue = read(place(campaign, "queue.json"))
    with open(os.path.join(os.path.expanduser("~/" + queue["folder"]), queue["script"])) as script:
        found = re.search(r"^#SBATCH --signal=\S+@(\d+)", script.read(), re.M)
    return int(found.group(1)) if found else 0


def out_of_time(entry, warning):
    """Whether the time limit stopped the job: Slurm says so, or it ended badly after the warning that comes before the limit."""
    if entry["state"] == "TIMEOUT":
        return True
    if entry["state"] != "FAILED" or "why" in entry or entry.get("asked_to_stop"):  # it ended well without results, or a person stopped it
        return False
    return "limit" in entry and seconds(entry["elapsed"]) >= entry["limit"] - warning - SLACK


def left_results(folder, patterns, began):
    """Whether every file a task leaves when it ends well is there, and is not older than the job.

    A ".done" marker may be older: a task sent again skips the units it finds done, after checking that their markers
    hold its own revision, and it refuses to run beside a marker of another one.
    """
    for pattern in patterns:
        files = glob.glob(os.path.join(folder, pattern))
        if not any(pattern.endswith(".done") or os.path.getmtime(f) >= began - SLACK for f in files):
            return False
    return True


def note(campaign, text):
    """Write down what the watch found or did."""
    with open(place(campaign, "events.log"), "a", encoding="utf-8") as file:
        file.write("{} {}\n".format(time.strftime("%F %T"), text))


def check():
    """Look at the tasks that ended since the last look, in every watched campaign; trouble in one does not keep the others waiting."""
    found = refresh()
    for campaign in found:
        if os.path.exists(place(campaign, "guard.json")):
            try:
                look_at(campaign, found[campaign])
            except TROUBLE as error:
                print(time.strftime("%F %T"), campaign, "{}: {}".format(type(error).__name__, error), flush=True)


def look_at(campaign, found):
    """Confirm the results of the finished tasks of a campaign and send again those out of time. Each task is looked at once."""
    guard, folder = read(place(campaign, "guard.json")), os.path.expanduser("~/" + found["folder"])
    warning, late = warning_time(campaign), {}
    for name, entry in sorted(found["tasks"].items()):
        if entry.get("state") not in ENDED or entry.get("checked"):
            continue
        if entry["state"] == "COMPLETED":
            began, ended = moment(entry["start"]), moment(entry["end"])
            if began is None or ended is None:  # a record of before refresh() kept such a task open: ask Slurm again
                entry["state"] = "UNKNOWN"
                save(task_file(campaign, name), entry)
                continue
            if time.time() - ended < CHECK:
                continue  # its files may still be on their way
            if not left_results(folder, guard["proofs"].get(name, []), began):
                entry.update(state="FAILED", why="terminou sem deixar os resultados")
        if out_of_time(entry, warning) and entry.get("limit", guard["later_seconds"]) < guard["later_seconds"]:
            late[name] = entry["job"]
            continue
        entry["checked"] = True
        save(task_file(campaign, name), entry)
        if out_of_time(entry, warning):
            note(campaign, "{}: o trabalho {} passou do limite de tempo, que já era o maior; precisa de uma decisão".format(name, entry["job"]))
        elif entry["state"] not in ("COMPLETED", "CANCELLED") and not entry.get("asked_to_stop"):
            note(campaign, "{}: o trabalho {} falhou ({}{}); precisa de uma decisão".format(
                name, entry["job"], entry["state"], ", " + entry["why"] if "why" in entry else ""))
    if late:
        send_again(campaign, late, guard["later"], guard.get("retry_env"))
        held = "; o envio está em pausa, então ele espera você continuar" if os.path.exists(place(campaign, "paused")) else ""
        for name, job in sorted(late.items()):
            note(campaign, "{}: o trabalho {} passou do limite de tempo; reenviado com {}{}".format(name, job, " ".join(guard["later"]), held))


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
    if "guard" in request:
        save(place(campaign, "guard.json"), request["guard"])
    resume(request)
    return {"added": len(new), "already": len(request["tasks"]) - len(new)}


def guard(request):
    """Watch a campaign that was sent before: request["guard"] is what guard.json holds."""
    if request["campaign"] not in campaigns():
        raise RuntimeError("{} was not sent".format(request["campaign"]))
    save(place(request["campaign"], "guard.json"), request["guard"])
    start_loop()
    return {"watching": alive()}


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


def first(request):
    """Offer this campaign's waiting tasks before every other campaign's."""
    path = place(request["campaign"], "queue.json")
    queue = read(path)
    queue["asked"] = min(read(place(c, "queue.json"))["asked"] for c in campaigns()) - 1
    save(path, queue)
    resume(request)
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
        save(task_file(campaign, name), dict(entry, asked_to_stop=True))  # stopped softly it ends as FAILED: not a failure, and not late
        cancelled.append(name)
    return {"cancelled": len(cancelled), "removed": len(left)}


def retry(request):
    """Send failed tasks again."""
    refresh()
    again = send_again(request["campaign"], request["names"], request.get("extra"), request.get("retry_env"))
    resume(request)
    return {"again": again}


def send_again(campaign, names, extra=None, environment=None):
    """Put the failed ones among these tasks back in the queue; the record of the failed job is kept beside the new one."""
    chosen = set(names)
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
        task["env"].update(environment or {})
        task["args"] += extra or []
        again.append(task["name"])
    queue["asked"] = time.time()
    save(path, queue)
    return len(again)


def forget(request):
    """Take tasks that ended without results out of a campaign (they were replaced by others); their records are kept, renamed."""
    campaign, chosen = request["campaign"], set(request["names"])
    tasks = refresh()[campaign]["tasks"]
    unknown = sorted(chosen - set(tasks))
    if unknown:
        raise RuntimeError("this campaign has no task {}".format(", ".join(unknown)))
    kept = sorted(n for n in chosen if tasks[n]["state"] not in ENDED or tasks[n]["state"] == "COMPLETED")
    if kept:
        raise RuntimeError("{} not cancelled and not failed; only such tasks can be forgotten".format(", ".join(kept)))
    path = place(campaign, "queue.json")
    queue = read(path)
    queue["tasks"] = [t for t in queue["tasks"] if t["name"] not in chosen]
    save(path, queue)
    for name in chosen:
        os.replace(task_file(campaign, name), "{}.{}.old".format(task_file(campaign, name), tasks[name]["job"]))
    return {"forgotten": len(chosen)}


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
        rows = must(["sacct", "-X", "-n", "-P", "-o", "JobID,State,Elapsed,Start,End,ExitCode,NodeList,TimelimitRaw", "-j",
                     ",".join(jobs[start:start + 400])])
        for row in rows.splitlines():
            job, state, elapsed, began, ended, code, node, limit = row.split("|")
            campaign, name = open_jobs.get(re.split(r"[_.]", job)[0], (None, None))
            if campaign:
                result[campaign]["tasks"][name].update(state=state.split()[0], elapsed=elapsed, start=began, end=ended,
                                                       code=code, node=node)
                if state.split()[0] == "COMPLETED" and (moment(began) is None or moment(ended) is None):
                    result[campaign]["tasks"][name]["state"] = "UNKNOWN"  # Slurm has not written its dates yet: ask again
                if limit.isdigit():  # minutes; a word when there is no limit
                    result[campaign]["tasks"][name]["limit"] = int(limit) * 60
    for campaign, name in open_jobs.values():
        entry = result[campaign]["tasks"][name]
        entry.setdefault("state", "UNKNOWN")  # accepted a moment ago: not in the accounting yet
        save(task_file(campaign, name), entry)
    return result


def installed(folder, stamp):
    """What copy of the program a folder holds: "missing", "incomplete" (sent, but not built and tried) or "ready"."""
    base = os.path.expanduser("~/" + folder)
    revision, built = os.path.join(base, "SOURCE_REVISION"), os.path.join(base, stamp)
    if not os.path.exists(revision):
        return {"state": "missing"}
    with open(revision) as file:
        text = file.read()
    commit = re.search(r"^commit=(\S+)", text, re.M)
    answer = {"state": "incomplete", "commit": commit.group(1) if commit else "?"}
    if os.path.exists(built):
        with open(built) as file:
            if file.read() == text:
                answer.update(state="ready", at=os.path.getmtime(built))
    return answer


def older_than(date, tasks):
    """How many finished tasks began before a moment: another copy of the program ran them."""
    begins = (moment(t["start"]) for t in tasks.values() if t.get("state") == "COMPLETED")
    return sum(b is not None and b < date for b in begins)


def outputs(folder, campaign, task, job):
    """The files a task writes its messages in."""
    return sorted(glob.glob("{}/*{}*.out".format(folder, job)) + glob.glob("{}/*{}*.err".format(folder, job)) +
                  glob.glob("{}/*_logs/{}*.out".format(folder, job)) +
                  glob.glob("{}/results/thesis/{}/logs/{}.log".format(folder, campaign, task)))


def progress(paths, began, counted=None):
    """How many of its parts a running task finished: {"done", "total", "restored", "seconds", "word"}; None when it does not say.

    A job says it with a line "[progress] 2026-12-28 01:23:45 3/5" after each part (" restored" at its end: read back from an earlier
    run). For a program that has no such line, counted is {"pattern", "total", "word"}: a line that begins with the date and matches
    the pattern is one finished part. seconds: from the task's start to its last finished part.
    """
    stamp, marks, matches, restored = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", [], [], 0
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as file:
            for line in file:
                mark = re.match(r"\[progress\] " + stamp + r" (\d+)/(\d+)( restored)?\s*$", line)
                if mark:
                    marks.append(mark)
                    restored += bool(mark.group(4))
                elif counted and re.match(stamp, line) and re.search(counted["pattern"], line):
                    matches.append(line[:19])
    if marks:
        last, done, total, word = marks[-1].group(1), int(marks[-1].group(2)), int(marks[-1].group(3)), "partes"
    elif matches:
        last, done, total, word = matches[-1], len(matches), counted["total"], counted["word"]
    else:
        return None
    start, end = moment(began or ""), moment(last.replace(" ", "T"))
    if start is None or end is None:
        return None
    return {"done": done, "total": total, "restored": restored, "seconds": max(0, end - start), "word": word}


def status(request):
    """Everything the window shows, in one answer.

    request["installs"]: {folder: the stamp its build leaves}; request["counted"]: {campaign: how to count its parts (progress)}.
    """
    found = refresh()
    installs = {folder: installed(folder, stamp) for folder, stamp in request.get("installs", {}).items()}
    for campaign in found.values():
        copy = installs.get(campaign["folder"], {})
        campaign["stale"] = older_than(copy["at"], campaign["tasks"]) if "at" in copy else 0
    mine = {e["job"]: (c, n) for c, v in found.items() for n, e in v["tasks"].items() if "job" in e}
    others = []
    for row in must(["squeue", "-h", "-u", os.environ["USER"], "-o", "%F|%i|%j|%P|%T|%M|%r|%S"]).splitlines():
        base, job, name, partition, state, elapsed, reason, begins = row.split("|", 7)
        if base in mine:
            campaign, task = mine[base]
            found[campaign]["tasks"][task].update(state=state, elapsed=elapsed, reason=reason, partition=partition, begins=begins)
        else:
            others.append({"job": job, "name": name, "partition": partition, "state": state, "elapsed": elapsed, "reason": reason})
    for name, campaign in found.items():
        for task, entry in campaign["tasks"].items():
            entry.pop("parts", None)
            if entry["state"] == "RUNNING":
                parts = progress(outputs(os.path.expanduser("~/" + campaign["folder"]), name, task, entry["job"]), entry.get("start"),
                                 request.get("counted", {}).get(name))
                if parts:
                    entry["parts"] = parts
    limit = re.search(r"MaxJobCount\s*=\s*(\d+)", must(["scontrol", "show", "config"]))
    if not limit:
        raise RuntimeError("scontrol show config no longer prints MaxJobCount")
    partitions = dict(line.replace("*", "").split("|") for line in must(["sinfo", "-h", "-o", "%P|%l"]).splitlines())
    watched = alive()
    if watched:
        start_loop()  # it is there already, unless the login node restarted
    for name, campaign in found.items():
        events = place(name, "events.log")
        campaign["watched"] = name in watched
        campaign["events"] = open(events, encoding="utf-8").read().splitlines()[-20:] if os.path.exists(events) else []
    return {"campaigns": found, "others": others, "loop": loop_running(), "now": time.time(), "installs": installs, "partitions": partitions,
            "in_system": len(must(["squeue", "-h", "-r", "-o", "%i"]).splitlines()), "limit": int(limit.group(1))}


def examine(request):
    """What this cluster has, for its description: Slurm, queues, programs, internet, space. Nothing here may fail for lack of one."""
    def says(command):
        try:
            code, out, err = run(command)
        except OSError as error:
            return "", str(error)
        return (out.strip(), "") if code == 0 else ("", err.strip() or "exit {}".format(code))

    def where(name, setup=""):
        return says(["bash", "-lc", (setup + " >/dev/null 2>&1; " if setup else "") + "command -v " + name])[0].split("\n")[-1]

    programs = {name: where(name) for name in ("rsync", "c++", "cmake", "ninja", "pkg-config", "git")}
    programs["conda"] = where("conda", request["conda_setup"])
    programs["job-nanny"] = where("job-nanny", request["job_setup"])
    partitions = {}
    for line in says(["sinfo", "-h", "-o", "%P|%l|%D|%c|%m"])[0].splitlines():
        name, limit, nodes, cpus, memory = line.split("|")
        known = partitions.setdefault(name.rstrip("*"), {"name": name.rstrip("*"), "default": "*" in name, "limit": limit, "nodes": 0, "cpus": cpus,
                                                         "memory": memory})
        known["nodes"] += int(nodes)
    try:
        urllib.request.urlopen("https://github.com", timeout=15).close()
        internet = True
    except OSError:
        internet = False
    disk = os.statvfs(os.path.expanduser("~"))
    return {"slurm": says(["sinfo", "--version"])[0], "accounting": says(["sacct", "-X", "-n", "-P", "-o", "JobID"])[1], "partitions": list(partitions.values()),
            "python": sys.version.split()[0], "programs": programs, "internet": internet, "free_gb": disk.f_bavail * disk.f_frsize / 1e9}


def log(request):
    """The end of a task's output files."""
    entry = read(task_file(request["campaign"], request["task"]))
    folder = os.path.expanduser("~/" + read(place(request["campaign"], "queue.json"))["folder"])
    files = outputs(folder, request["campaign"], request["task"], entry["job"])
    parts = []
    for path in files:
        with open(path, "rb") as file:
            file.seek(max(0, os.path.getsize(path) - 20000))
            parts.append("==> {} <==\n{}".format(path, file.read().decode("utf-8", "replace")))
    return {"text": "\n\n".join(parts) or "o trabalho {} ainda não escreveu nada".format(entry["job"])}


REQUESTS = {f.__name__: f for f in (submit, guard, resume, pause, first, adopt, cancel, retry, forget, reset, status, examine, log)}


def main():
    """The loop, or one request read from stdin."""
    if sys.argv[1:] == ["loop"]:
        loop()
        return
    request = json.load(sys.stdin)
    try:
        with only_one():
            answer = {"ok": True, "answer": REQUESTS[request["do"]](request)}
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        answer = {"ok": False, "error": "{}: {}".format(type(error).__name__, error)}
    print("GRID-ANSWER " + json.dumps(answer))


if __name__ == "__main__":
    main()
