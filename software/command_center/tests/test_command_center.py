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
import grid_remote
import latex_report
import parameters
from fake_slurm import FakeSlurm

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
    assert all("--partition=medium" in t.args for t in known["pfneuron"].tasks if "_t32_" in t.name and t.name.startswith("pfbxn"))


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
    snippet = block.group(1) + '\necho "$M $DS $F"\n'
    tasks = campaigns.load()["window"].tasks
    assert len(tasks) == 33
    for t, task in enumerate(tasks):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(t)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"task {t} failed: {proc.stderr}"
        m, ds, f = proc.stdout.strip().split()
        assert task.name == f"M{m}_{ds}_dobra{f}", f"task {t}: {task.name} != M{m}_{ds}_dobra{f}"
        assert f"--array={t}-{t}" in task.args
    # Check specific invariants: tasks 25-32 are M=64 (fsdd 2-5, eegmmidb 2-5) and task 24 is M=256 fsdd fold 2.
    assert tasks[24].name == "M256_fsdd_dobra2"
    assert [t.name for t in tasks[25:33]] == [
        f"M64_{ds}_dobra{f}" for ds in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5)
    ]
    for bad in (-1, 33):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(bad)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "REFUSED" in proc.stderr


def test_windowval_tasks_match_the_sbatch_in_bash():
    text = (catalogue.NN / campaigns.WINDOWVAL).read_text(encoding="utf-8")
    block = re.search(r'(t="\$SLURM_ARRAY_TASK_ID".*?F="\$\{FOLDS\[t % per_ds\]\}")', text, re.S)
    assert block, f"Could not find task-mapping block in {campaigns.WINDOWVAL}"
    snippet = block.group(1) + '\necho "$M $DS $F"\n'
    camp = campaigns.load()["windowval"]
    assert len(camp.tasks) == 40
    assert camp.smoke == ("M128_fsdd_dobra2",)
    assert camp.needs == ("window",)
    for t, task in enumerate(camp.tasks):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(t)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"task {t} failed: {proc.stderr}"
        m, ds, f = proc.stdout.strip().split()
        assert task.name == f"M{m}_{ds}_dobra{f}", f"task {t}: {task.name} != M{m}_{ds}_dobra{f}"
        assert f"--array={t}-{t}" in task.args
    for bad in (-1, 40):
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", snippet],
                              env={**os.environ, "SLURM_ARRAY_TASK_ID": str(bad)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "REFUSED" in proc.stderr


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
