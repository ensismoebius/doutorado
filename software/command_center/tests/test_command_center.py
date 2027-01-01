"""The command centre against the repository it describes, and its parts that can be tested without a cluster."""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import catalogue
import discovery
import engine
import grid
import grid_remote
import latex_report
import parameters
from fake_slurm import FakeSlurm

REAL_ALIVE = grid_remote.alive  # the fixture `cluster` replaces it
GROUPS = discovery.groups()
TARGETS = {f"{g}:{t}": target for g, group in GROUPS.items() for t, target in group.targets.items()}


def suggested(target):
    """The usage line offered for a script found on disk."""
    return next((a.example for a in target.asks if a.name == "args"), "")


@pytest.mark.parametrize("name", TARGETS)
def test_every_command_points_at_files_that_exist(name):
    target = TARGETS[name]
    assert discovery.gone(target) == []
    assert all(isinstance(n, catalogue.Need) or n in catalogue.NEEDS for n in target.needs)
    assert all(step.cwd.is_dir() for step in target.steps)


@pytest.mark.parametrize("name", TARGETS)
def test_unchanged_parameters_give_the_same_command(name):
    for step in TARGETS[name].steps:
        found = parameters.read(step, suggested(TARGETS[name]))
        if "{args}" not in step.argv:
            assert sorted(parameters.apply(step, found, {}).argv) == sorted(step.argv)


def test_every_program_on_disk_is_offered():
    offered = {(step.cwd / a).resolve() for t in TARGETS.values() for step in t.steps for a in step.argv if a.endswith((".py", ".sh"))}
    assert [p for p in discovery.listed("*.py", "*.sh") if discovery.is_program(p) and p.resolve() not in offered] == []


def test_tables_run_what_the_rebuild_script_runs():
    """The group "tables" repeats commands of thesis_rebuild_from_results.sh; the two must not drift apart."""
    text = (catalogue.NN / catalogue.T / "thesis_rebuild_from_results.sh").read_text(encoding="utf-8")
    names = dict(re.findall(r"^(PROF|RES|TABLES|T|A)=(\S+)$", text, re.M)) | {"PY": catalogue.PY, "DB": str(catalogue.DATABASES)}
    text = re.sub(r"\$\{?([A-Z]+)\}?", lambda m: names.get(m.group(1), m.group(0)), text.replace("\\\n", " "))
    commands = {tuple(shlex.split(line)) for line in text.splitlines() if ".py" in line or "_significance.sh" in line or "ablation.sh" in line
                if line.count('"') % 2 == 0 and line.count("'") % 2 == 0}
    for name, target in catalogue.TABLES_GROUP.targets.items():
        for step in target.steps:
            assert step.argv in commands, f"tables:{name}"


def test_paper_data_runs_what_the_run_script_runs():
    """documents:paper_data repeats the end of the run script; without their arguments 03_, 02_ and 04_ stop or write elsewhere."""
    text = (catalogue.NN / catalogue.M / "01_meeting01_run_loso.sh").read_text(encoding="utf-8").replace("\\\n", " ")
    names = {"PY": catalogue.PY, "PAPER_DATA": str(catalogue.PAPER / "data"), "PROFILE": "src/experiments/meeting01/profiles/meeting01-loso.json"}
    text = re.sub(r"\$\{?([A-Z_]+)\}?", lambda m: names.get(m.group(1), m.group(0)), text)
    commands = [shlex.split(line) for line in text.splitlines() if line.startswith(f'"{catalogue.PY}" scripts/')]
    ours = [[a if a != catalogue.DATA else names["PAPER_DATA"] for a in s.argv] for s in catalogue.DOCUMENTS.targets["paper_data"].steps]
    assert len(commands) == 3 and ours[:3] == commands


def script(folder, name, text):
    """A script written for a test."""
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def scratch():
    """A folder inside the repository (discovery only looks there), removed afterwards."""
    import shutil
    folder = catalogue.OUT / "test_scratch"
    folder.mkdir(parents=True, exist_ok=True)
    yield folder
    shutil.rmtree(folder)


SAMPLE = '''"""Draws a line.

    ~/.venv/bin/python sample.py --out a.txt --level 3 [--fast]
"""
import argparse
SEED = 5  # the first that works
SIZES = (1, 2)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="where")
    for name in ("--level", "--depth"):
        ap.add_argument(name, type=int)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    open(a.out, "w").write(f"{SEED} {sum(SIZES)} {a.level} {a.fast}")
'''


def test_a_new_script_is_described_from_its_own_text(scratch):
    path = script(scratch, "sample.py", SAMPLE)
    target = discovery.script_target(path)
    assert target.asks[0].choices == ("--out a.txt --level 3",)
    found = {p.name: p for p in parameters.read(target.steps[0], suggested(target))}
    assert {n: p.value for n, p in found.items()} == {"--out": "a.txt", "--level": "3", "--depth": None, "--fast": "false",
                                                      "SEED": "5", "SIZES": "(1, 2)"}
    assert found["--out"].required and found["SEED"].help == "the first that works"


def test_changed_values_reach_the_script_and_the_file_is_not_edited(scratch):
    path = script(scratch, "sample.py", SAMPLE)
    step = discovery.script_target(path).steps[0]
    found = parameters.read(step, "--out a.txt --level 3")
    changed = parameters.apply(step, found, {("constant", "SEED"): "9", ("constant", "SIZES"): "(4, 5)", ("option", "--fast"): "true",
                                             ("option", "--level"): "7"})
    subprocess.run(changed.argv, cwd=scratch, check=True, capture_output=True)
    assert (scratch / "a.txt").read_text() == "9 9 7 True"
    assert path.read_text(encoding="utf-8") == SAMPLE


@pytest.mark.parametrize(("key", "text"), [(("option", "--level"), "x"), (("constant", "SEED"), "1.5"), (("option", "--out"), ""),
                                           (("option", "--nope"), "1")])
def test_a_bad_value_is_refused(scratch, key, text):
    step = discovery.script_target(script(scratch, "sample.py", SAMPLE)).steps[0]
    with pytest.raises(ValueError):
        parameters.apply(step, parameters.read(step, "--out a.txt"), {key: text})


def test_a_script_can_describe_itself(scratch):
    path = script(scratch, "own.py", '# command-center: label="Erro por dobra" args="--k 2" makes="documentation/x.pdf"\n')
    target = discovery.script_target(path)
    assert (target.label, target.asks, target.makes) == ("Erro por dobra", (), ("documentation/x.pdf",))
    assert target.steps[0].argv[-2:] == ("--k", "2")
    with pytest.raises(ValueError, match="colour"):
        discovery.script_target(script(scratch, "typo.py", '# command-center: colour="x"\n'))


def test_a_trial_gives_the_old_file_back(scratch, monkeypatch, capsys):
    script(scratch, "sample.py", SAMPLE)
    old = scratch / "a.txt"
    old.write_text("the thesis's own")
    import os
    os.utime(old, (1, 1))
    step = catalogue.Step((catalogue.PY, "sample.py", "--out", "a.txt"), scratch)
    target = catalogue.Target("x", (step,), makes=(catalogue.rel(old),))
    monkeypatch.setattr(engine, "find", lambda name: target)
    monkeypatch.setattr(engine, "record", lambda *a: None)
    assert engine.run_target("t:x", {}, True, None, {"0": [["constant", "SEED", "8"]]}, True)
    assert old.read_text() == "the thesis's own"
    kept = re.search(r"arquivos em (\S+);", capsys.readouterr().out).group(1)
    assert (catalogue.REPO / kept / "a.txt").read_text() == "8 3 None False"
    import shutil
    shutil.rmtree(catalogue.REPO / kept)


def test_latex_report_finds_what_the_reader_would_see():
    log = "LaTeX Warning: Reference `fig:x' on page 3 undefined on input line 9.\nOverfull \\hbox (9.5pt too wide) in paragraph at lines 1--2\n" \
          "Output written on a.pdf (12 pages, 100 bytes).\n"
    lines, undefined = latex_report.report(log)
    assert undefined == 1 and "páginas: 12" in lines[0] and "fig:x" in lines[1] and "9.5 pt" in lines[3]


# ── The grid ──────────────────────────────────────────────────────────────────────────────────


def test_campaigns_cover_every_phase_and_every_job_script():
    known = campaigns.load()
    on_disk = {p.name for p in campaigns.PROFILES.iterdir() if p.is_dir() and any(p.glob("*.json"))}
    assert on_disk & set(campaigns.thesis_phases()) <= set(known)
    assert all((catalogue.NN / c.script).is_file() and len({t.name for t in c.tasks}) == len(c.tasks) for c in known.values())
    assert len(known["pfneuron"].smoke) == 10
    # The queue of several days hardly moves, and the longest unit (BIOMEX-DB, 32 time steps) took 21.2 h.
    assert all({"--partition=short", "--time=1-00:00:00"} <= set(t.args) for t in known["pfneuron"].tasks)


def request(*names, **more):
    """A submit request."""
    return {"campaign": "c", "folder": "work", "script": "job.sbatch", "job_name": "thesis-run",
            "tasks": [{"name": n, "args": ["--array=0-0"], "env": {"UNIT": n, "RESUME": None}} for n in names], **more}


def test_every_task_goes_in_once_even_when_the_cluster_is_full(cluster, tmp_path):
    slurm = cluster(FakeSlurm(full=3))
    grid_remote.submit(request("a", "b"))
    assert grid_remote.submit(request("b", "d")) == {"added": 1, "already": 1}
    grid_remote.loop()
    assert [v["env"]["UNIT"] for v in slurm.jobs.values()] == ["a", "b", "d"]
    assert all("RESUME" not in v["env"] for v in slurm.jobs.values())
    assert (tmp_path / "work/logs").is_dir()
    grid_remote.loop()
    assert len(slurm.jobs) == 3


def test_a_job_refused_for_good_pauses_its_campaign_and_says_why(cluster):
    cluster(FakeSlurm(refuse="sbatch: error: invalid partition specified: nope"))
    grid_remote.submit(request("a", "b"))
    grid_remote.loop()
    found = grid_remote.refresh()["c"]
    assert found["paused"] and "invalid partition" in found["error"] and found["tasks"]["a"]["state"] == "WAITING"


def test_failed_tasks_are_sent_again_and_the_finished_ones_are_not(cluster):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("a", "b"))
    grid_remote.loop()
    slurm.jobs["100"]["state"], slurm.jobs["101"]["state"] = "TIMEOUT", "COMPLETED"
    answer = grid_remote.retry({"campaign": "c", "names": ["a", "b"], "retry_env": {"RESUME": "1"}, "extra": ["--time=2-00:00:00"]})
    grid_remote.loop()
    assert answer == {"again": 1} and len(slurm.jobs) == 3
    assert slurm.jobs["102"]["env"]["RESUME"] == "1" and "--time=2-00:00:00" in slurm.jobs["102"]["args"]


GUARD = {"later": ["--time=3-00:00:00", "--partition=medium"], "later_seconds": 3 * 86400, "retry_env": None,
         "proofs": {n: [f"results/{n}.csv" if n == "c" else f"results/{n}.done"] for n in "abcdef"}}
LONG_AGO = "2020-01-02T00:00:00"


def watched(cluster, tmp_path, monkeypatch, **jobs):
    """A campaign whose tasks ended as told ({task: what Slurm says}); only the first job of each is told."""
    slurm = cluster(FakeSlurm())
    monkeypatch.setattr(grid_remote, "alive", REAL_ALIVE)
    grid_remote.submit(request(*jobs, guard=GUARD))
    for name, job in zip(jobs, jobs.values()):
        grid_remote.offer("c", grid_remote.read(grid_remote.place("c", "queue.json")), {"name": name, "args": ["--array=0-0"], "env": {}})
        slurm.jobs[str(99 + len(slurm.jobs))].update({"end": LONG_AGO, **job})
    return slurm


def test_the_watch_sends_again_only_what_the_time_limit_stopped(cluster, tmp_path, monkeypatch):
    slurm = watched(cluster, tmp_path, monkeypatch, a=dict(state="TIMEOUT", elapsed="1-00:00:10"),
                    b=dict(state="FAILED", elapsed="23:46:00"), c=dict(state="FAILED", elapsed="00:10:00"),
                    d=dict(state="CANCELLED by 1", elapsed="23:46:00"), e=dict(state="TIMEOUT", elapsed="3-00:00:10", limit=3 * 1440))
    grid_remote.check()
    waiting = [t["name"] for t in grid_remote.waiting("c")]
    assert waiting == ["a", "b"] and all(t["args"][-2:] == GUARD["later"] for t in grid_remote.waiting("c"))
    events = grid_remote.status({})["campaigns"]["c"]["events"]
    assert len(events) == 4 and "falhou" in events[0] and "já era o maior" in events[1] and all("reenviado" in e for e in events[2:])
    grid_remote.check()
    assert len(grid_remote.status({})["campaigns"]["c"]["events"]) == 4  # said once
    monkeypatch.setattr(grid_remote, "alive", lambda: [])
    grid_remote.loop()
    assert ["--partition=medium" in v["args"] for v in slurm.jobs.values()] == [False] * 5 + [True] * 2


def test_the_watch_wants_the_results_of_a_finished_task(cluster, tmp_path, monkeypatch):
    began = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 7200))
    ended = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 3600))
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    done = dict(state="COMPLETED", start=began)
    watched(cluster, tmp_path, monkeypatch, a=done | dict(end=ended), b=done | dict(end=ended), c=done | dict(end=ended), d=done | dict(end=now))
    # The files: a has its own, b none, c one of an older run; d ended a moment ago, and its files may be on their way.
    (tmp_path / "work/results").mkdir()
    for name in ("a.done", "c.csv"):
        (tmp_path / "work/results" / name).write_text("x")
    os.utime(tmp_path / "work/results/c.csv", (time.time() - 90000,) * 2)
    grid_remote.check()
    tasks = grid_remote.refresh()["c"]["tasks"]
    assert [tasks[n]["state"] for n in "abcd"] == ["COMPLETED", "FAILED", "FAILED", "COMPLETED"]
    assert tasks["b"]["why"] and "checked" not in tasks["d"] and not grid_remote.waiting("c")


def test_the_loop_stays_until_the_tasks_end_and_leaves_the_crontab_as_it_was(cluster, tmp_path, monkeypatch):
    slurm = cluster(FakeSlurm())
    slurm.cron = "0 5 * * * mine\n"
    monkeypatch.setattr(grid_remote, "alive", REAL_ALIVE)
    grid_remote.submit(request("a", guard=GUARD))
    seen, clock = [], [time.time()]
    monkeypatch.setattr(grid_remote.time, "time", lambda: clock[0])

    def pass_time(length):
        seen.append(slurm.cron)
        clock[0] += grid_remote.CHECK
        if len(seen) == 3:  # it ends well a moment before a look: the watch must not leave before it sees the results
            slurm.jobs["100"].update(state="COMPLETED", end=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(clock[0] - 5)))
            (tmp_path / "work/results").mkdir()
            (tmp_path / "work/results/a.done").write_text("x")
    monkeypatch.setattr(grid_remote.time, "sleep", pass_time)
    grid_remote.loop()
    assert len(seen) >= 3 and "0 5 * * * mine" in seen[1] and grid_remote.CRON in seen[1]
    assert slurm.cron == "0 5 * * * mine\n" and grid_remote.refresh()["c"]["tasks"]["a"]["checked"]
    assert grid_remote.refresh()["c"]["tasks"]["a"]["state"] == "COMPLETED"


def test_the_watch_leaves_to_a_person_what_time_did_not_stop(cluster, tmp_path, monkeypatch):
    late = dict(elapsed="23:46:00")
    slurm = watched(cluster, tmp_path, monkeypatch, a=dict(state="COMPLETED", **late), b=dict(state="FAILED", **late),
                    c=dict(state="TIMEOUT", limit="UNLIMITED"), d=dict(state="COMPLETED", end="Unknown"), e=dict(state="TIMEOUT"))
    grid_remote.save(grid_remote.task_file("c", "b"), {"job": "101", "state": "RUNNING", "asked_to_stop": True})
    (tmp_path / "state/c/paused").touch()
    grid_remote.check()
    # a ended well near the limit but left no results; b was stopped by a person; c has no known limit; d waits for Slurm's dates.
    tasks = grid_remote.refresh()["c"]["tasks"]
    assert [t["name"] for t in grid_remote.waiting("c")] == ["e"]
    assert "why" in tasks["a"] and tasks["b"]["checked"] and tasks["c"]["checked"] and "checked" not in tasks["d"]
    assert (tmp_path / "state/c/paused").exists()  # what a person paused stays so
    assert "em pausa" in grid_remote.status({})["campaigns"]["c"]["events"][-1]
    grid_remote.save(grid_remote.task_file("c", "d"), dict(tasks["d"], state="COMPLETED"))  # as an older version wrote it
    grid_remote.check()
    slurm.jobs["103"].update(end=LONG_AGO)
    grid_remote.check()
    assert grid_remote.refresh()["c"]["tasks"]["d"]["checked"]


def test_a_task_cancelled_while_slurm_answers_does_not_stay_in_the_cluster(cluster, tmp_path):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("a", "b"))
    queue = grid_remote.read(grid_remote.place("c", "queue.json"))
    grid_remote.cancel({"campaign": "c", "names": ["a"]})  # between reading the queue and the answer of sbatch
    assert grid_remote.offer("c", queue, queue["tasks"][0]) == "gone" and slurm.jobs["100"]["state"].startswith("CANCELLED")
    (tmp_path / "state/c").rename(tmp_path / "state/c.20260101-000000")
    assert grid_remote.offer("c", queue, queue["tasks"][1]) == "gone"


def test_a_task_sent_while_the_loop_leaves_is_not_forgotten(cluster, monkeypatch):
    """Whoever submits after the loop decided to leave has to find its lock free."""
    cluster(FakeSlurm())
    seen = []
    monkeypatch.setattr(grid_remote, "keep_alive", lambda wanted: wanted or seen.append("leaving"))
    real = grid_remote.only_one.__exit__

    def leave(self, *error):
        if seen == ["leaving"] * 2:
            seen.append(grid_remote.loop_running())
        real(self, *error)
    monkeypatch.setattr(grid_remote.only_one, "__exit__", leave)
    grid_remote.loop()
    assert seen == ["leaving", "leaving", False]


def test_a_slurm_that_does_not_answer_does_not_end_the_watch(cluster, monkeypatch, capsys):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("a", guard=GUARD))
    monkeypatch.setattr(grid_remote, "check", lambda: (_ for _ in ()).throw(RuntimeError("sacct failed")))
    grid_remote.loop()
    assert len(slurm.jobs) == 1 and "sacct failed" in capsys.readouterr().out


def test_the_program_on_the_cluster_can_be_read_by_its_old_python():
    import ast
    ast.parse((catalogue.HERE / "grid_remote.py").read_text(encoding="utf-8"), feature_version=(3, 6))


def test_every_thesis_task_says_what_it_leaves():
    known = campaigns.load()
    assert all(t.proofs for key in ("pfneuron", "p00neuron", "pfae", "window") for t in known[key].tasks)
    found = grid._guard(known["pfneuron"])
    assert found["later_seconds"] == 3 * 86400 and "--partition=medium" in found["later"] and len(found["proofs"]) == 660


def test_cancel_stops_accepted_tasks_and_forgets_waiting_ones(cluster):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("a"))
    grid_remote.loop()
    grid_remote.submit(request("b"))
    assert grid_remote.cancel({"campaign": "c", "names": ["a", "b"]}) == {"cancelled": 1, "removed": 1}
    assert grid_remote.refresh()["c"]["tasks"] == {"a": grid_remote.read(grid_remote.task_file("c", "a"))}
    assert slurm.jobs["100"]["state"].startswith("CANCELLED")
    grid_remote.reset({"campaign": "c"})
    assert grid_remote.campaigns() == []


def test_tasks_replaced_by_others_can_be_forgotten_but_not_those_with_results(cluster):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("old", "good"))
    grid_remote.loop()
    with pytest.raises(RuntimeError, match="only such tasks"):
        grid_remote.forget({"campaign": "c", "names": ["old"]})  # still in the cluster
    grid_remote.cancel({"campaign": "c", "names": ["old"]})
    slurm.jobs["101"].update(state="COMPLETED")
    with pytest.raises(RuntimeError, match="good"):
        grid_remote.forget({"campaign": "c", "names": ["old", "good"]})
    with pytest.raises(RuntimeError, match="no task other"):
        grid_remote.forget({"campaign": "c", "names": ["other"]})
    assert grid_remote.forget({"campaign": "c", "names": ["old"]}) == {"forgotten": 1}
    assert set(grid_remote.refresh()["c"]["tasks"]) == {"good"}
    assert os.path.exists(grid_remote.task_file("c", "old") + ".100.old")


def test_a_campaign_can_pass_in_front_of_the_others(cluster):
    slurm = cluster(FakeSlurm())
    grid_remote.submit(request("a1", "a2"))
    grid_remote.submit({**request("b1"), "campaign": "d"})
    grid_remote.first({"campaign": "d"})
    grid_remote.loop()
    assert [v["env"]["UNIT"] for v in slurm.jobs.values()] == ["b1", "a1", "a2"]


def test_the_status_tells_which_program_is_installed_and_which_results_are_older(cluster, tmp_path):
    slurm = cluster(FakeSlurm())
    ask = {"installs": {"work": "built"}}
    assert grid_remote.status(ask)["installs"]["work"] == {"state": "missing"}
    (tmp_path / "work/SOURCE_REVISION").write_text("commit=abc\n")
    assert grid_remote.status(ask)["installs"]["work"] == {"state": "incomplete", "commit": "abc"}
    (tmp_path / "work/built").write_text("commit=older\n")
    assert grid_remote.status(ask)["installs"]["work"]["state"] == "incomplete"
    (tmp_path / "work/built").write_text("commit=abc\n")
    os.utime(tmp_path / "work/built", (time.time() - 60,) * 2)
    grid_remote.submit(request("a", "b"))
    grid_remote.loop()
    slurm.jobs["100"].update(state="COMPLETED", start="2020-01-01T00:00:00")
    slurm.jobs["101"].update(state="COMPLETED")
    answer = grid_remote.status(ask)
    assert answer["installs"]["work"]["state"] == "ready" and answer["campaigns"]["c"]["stale"] == 1
    assert answer["partitions"] == {"short": "1-00:00:00", "medium": "7-00:00:00"}


def test_the_request_and_the_answer_are_plain_json():
    campaign = campaigns.load()["loso"]
    assert json.loads(json.dumps([{"name": t.name, "args": t.args, "env": t.env} for t in campaign.tasks]))[0]["env"] == {"RESUME": None}


def test_window_tasks_match_the_sbatch_in_bash():
    text = (catalogue.NN / campaigns.WINDOW).read_text(encoding="utf-8")
    block = re.search(r'(t="\$SLURM_ARRAY_TASK_ID".*?else echo "REFUSED:.*?fi)', text, re.S)
    assert block, f"Could not find task-mapping block in {campaigns.WINDOW}"
    snippet = block.group(1) + '\necho "$M $DS $F $REPEAT"\n'
    tasks = {int(task.args[-1].rpartition("-")[2]): task for task in campaigns.load()["window"].tasks}
    assert sorted(tasks) == [*range(16), *range(24, 121)]
    for t, task in tasks.items():
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(t)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"task {t} failed: {proc.stderr}"
        m, ds, f, k = proc.stdout.strip().split()
        assert task.name == f"M{m}_{ds}_dobra{f}" + (f"_rep{k}" if k != "0" else ""), f"task {t}: {task.name} is M={m} {ds} fold {f} repetition {k}"
        assert f"--array={t}-{t}" in task.args and "--partition=short" in task.args
        tag = f"meeting01_window{m}_{ds}_fold{f}"
        assert task.proofs == (f"results/meeting01_window{f'_parts/{tag}/run{k}' if k != '0' else ''}/{tag}_comparative_metrics.csv",)
    # Check specific invariants: tasks 25-32 are M=64 (fsdd 2-5, eegmmidb 2-5) and task 24 is M=256 fsdd fold 2.
    assert tasks[24].name == "M256_fsdd_dobra2"
    assert [tasks[t].name for t in range(25, 33)] == [
        f"M64_{ds}_dobra{f}" for ds in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5)
    ]
    assert [tasks[t].name for t in range(33, 73)] == [
        f"M1024_{ds}_dobra{f}_rep{k}" for ds in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5) for k in range(1, 6)
    ]
    repeats = json.loads((catalogue.NN / "src/experiments/meeting01/profiles/meeting01-window1024.json").read_text(encoding="utf-8"))["experiment"]["repeats"]
    assert repeats == 5  # as many as the job script splits
    assert [tasks[t].name for t in (73, 78, 79, 108, 109, 114, 115, 120)] == [
        "M64_audiomnist_dobra0", "M64_audiomnist_dobra5", "M64_siena_dobra0", "M512_siena_dobra5", "M64_fsdd_dobra0", "M512_eegmmidb_dobra0",
        "M64_fsdd_dobra1", "M512_eegmmidb_dobra1"]
    for bad in (-1, 16, 23, 121):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(bad)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "REFUSED" in proc.stderr


def test_the_repetitions_of_a_fold_are_joined_only_when_they_belong_together():
    script = catalogue.NN / "scripts/pipeline/meeting01/11_meeting01_window_join.py"
    done = subprocess.run([sys.executable, str(script), "--self-test"], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "self-test OK" in done.stdout, done.stderr
    import ast
    ast.parse(script.read_text(encoding="utf-8"), feature_version=(3, 6))  # the cluster's own python3 runs it


def test_windowval_tasks_match_the_sbatch_in_bash():
    text = (catalogue.NN / campaigns.WINDOWVAL).read_text(encoding="utf-8")
    block = re.search(r'(t="\$SLURM_ARRAY_TASK_ID".*?\nfi)\n', text, re.S)
    assert block, f"Could not find task-mapping block in {campaigns.WINDOWVAL}"
    snippet = block.group(1) + '\necho "$M $DS $F"\n'
    camp = campaigns.load()["windowval"]
    assert len(camp.tasks) == 104
    assert camp.smoke == ("M128_fsdd_dobra2",)
    assert camp.needs == ("loso", "window")
    for t, task in enumerate(camp.tasks):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(t)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"task {t} failed: {proc.stderr}"
        m, ds, f = proc.stdout.strip().split()
        assert task.name == f"M{m}_{ds}_dobra{f}", f"task {t}: {task.name} != M{m}_{ds}_dobra{f}"
        assert f"--array={t}-{t}" in task.args
    for bad in (-1, 104):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(bad)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "REFUSED" in proc.stderr


def test_the_window_test_covers_every_fold_of_the_main_comparison():
    """Until 2027-01-01 no task tested fold 1 of FSDD and EEGMMIDB, and the map said that the test was done."""
    known = campaigns.load()
    folds = {t.name for t in known["loso"].tasks}
    assert len(folds) == 24
    for length in (64, 128, 256, 512):
        assert {t.name.partition("_")[2] for t in known["windowval"].tasks if t.name.startswith(f"M{length}_")} == folds
    for length in (64, 128, 512):  # 256 is the main comparison itself
        assert {t.name.partition("_")[2] for t in known["window"].tasks if t.name.startswith(f"M{length}_")} == folds


def test_the_validation_job_looks_for_the_names_the_program_writes(tmp_path):
    """The whole check part of the script, run on made-up finished folds with the real file names."""
    text = (catalogue.NN / campaigns.WINDOWVAL).read_text(encoding="utf-8")
    checks = text[text.index("set -euo pipefail"):text.index("# Which cluster this is")] + '\necho "$SCORE"\n'
    binary = tmp_path / "out/build/max-performance/src/experiments/meeting01/meeting01"
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    binary.chmod(0o755)
    profiles = tmp_path / "src/experiments/meeting01/profiles"
    profiles.mkdir(parents=True)

    def answer(task):
        return subprocess.run(["bash", "-c", checks], env={**os.environ, "SLURM_ARRAY_TASK_ID": str(task), "SLURM_SUBMIT_DIR": str(tmp_path)},
                              capture_output=True, text=True, check=False)
    for task, folder, tag in ((8, "meeting01_window", "meeting01_window128_fsdd_fold2"), (20, "meeting01", "meeting01_loso_eegmmidb_fold2")):
        assert "is missing" in answer(task).stderr  # no profile yet
        (profiles / ("meeting01-loso.json" if "loso" in tag else "meeting01-window128.json")).write_text("{}")
        assert "did not finish" in answer(task).stderr
        real = catalogue.NN / "results/meeting01/meeting01_loso_fsdd_fold2_comparative_metrics.csv"
        assert real.is_file()  # the name the program gives; the made-up one below follows it
        (tmp_path / "results" / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / "results" / folder / f"{tag}_comparative_metrics.csv").write_text("")
        done = answer(task)
        assert done.returncode == 0 and done.stdout.strip().endswith(f"results/meeting01_window/validation/{tag}_validation_scores.json"), done.stderr
        score = Path(done.stdout.strip())
        score.parent.mkdir(parents=True, exist_ok=True)
        score.write_text("{}")
        assert "already exists" in answer(task).stderr


def test_short_units_share_tasks_and_no_unit_is_lost_or_run_twice():
    known = campaigns.load()
    for phase, count in campaigns.TOGETHER.items():
        tasks = known[phase].tasks
        units = [unit for task in tasks for unit in task.env["THESIS_UNITS"].split(",")]
        profiles = campaigns.read_profiles(phase)
        assert len(tasks) == count and len(units) == len(set(units))
        assert {u.rsplit(".rep", 1)[0] for u in units} == {p.stem for p in (campaigns.PROFILES / phase).glob("*.json")}, profiles
        assert all(len(task.proofs) == len(task.env["THESIS_UNITS"].split(",")) for task in tasks)


def test_the_two_large_bases_ask_for_more_memory():
    known = campaigns.load()
    for key in ("window", "windowval"):
        for task in known[key].tasks:
            assert ("--mem=16G" in task.args) == ("audiomnist" in task.name or "siena" in task.name), task.name


def test_a_marker_of_an_earlier_task_counts_and_an_old_result_file_does_not(tmp_path):
    for name in ("unit.done", "metrics.csv"):
        (tmp_path / name).write_text("x")
        os.utime(tmp_path / name, (1000, 1000))
    began = 1000 + 10 * grid_remote.SLACK + 3600
    assert grid_remote.left_results(str(tmp_path), ["unit.done"], began)
    assert not grid_remote.left_results(str(tmp_path), ["metrics.csv"], began)
    assert not grid_remote.left_results(str(tmp_path), ["other.done"], began)


def test_every_cached_candidate_has_a_group_that_computes_it():
    """A per-fold unit stops when a candidate's file is missing (all 54 pflvl4 units did, 2026-12-30: same data, another DTWPT level)."""
    def entries(path):
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        chosen = profile.get("selection", {})
        if not chosen.get("enabled"):
            return set()
        data = {k: v for k, v in profile["dataset"].items() if k != "results_dir"}
        features = [c["feature_extraction"] for c in chosen.get("extractor_candidates", ())]
        return {json.dumps([data, chosen["rank_modality"], f], sort_keys=True) for f in features if f["strategy"] == "handcrafted"}

    groups = campaigns.warm_groups()
    assert len(set(groups)) == len(groups)
    computed = set().union(*map(entries, groups))
    without = {path.parent.name for path in campaigns.PROFILES.glob("*/*.json") if entries(path) - computed}
    assert computed and not without, without
