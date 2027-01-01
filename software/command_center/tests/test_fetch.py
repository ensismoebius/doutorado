"""Bringing results home, with a real rsync and an ssh that only runs the command on this machine."""
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grid

pytestmark = pytest.mark.skipif(not (shutil.which("rsync") and shutil.which("git")), reason="needs rsync and git")


@pytest.fixture
def place(tmp_path, monkeypatch):
    """(the campaign, its folder on the "cluster", its folder here, inside a git repository)."""
    far, near = tmp_path / "far/copy/results/x", tmp_path / "repo/nn/results/x"
    far.mkdir(parents=True)
    near.mkdir(parents=True)
    (far / "a.csv").write_text("1\n2\n")
    ssh = tmp_path / "ssh"
    ssh.write_text(f'''#!/bin/bash
while [[ "$1" != rsync && "$1" != "cd "* ]]; do shift; done  # -l user host
cd "{tmp_path}/far" && eval "$*"
''')
    ssh.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path / "repo", check=True)
    monkeypatch.setattr(grid, "connection", lambda: ([str(ssh)], "someone@cluster", None))
    monkeypatch.setattr(grid, "call", lambda _: {"campaigns": {"x": {"folder": "copy", "tasks": {"t": {"job": "7", "state": "COMPLETED"}, "u": {"job": "8", "state": "RUNNING"}}}}})
    monkeypatch.setattr(grid, "NN", tmp_path / "repo/nn")
    monkeypatch.setattr(grid, "REPO", tmp_path / "repo")
    monkeypatch.setattr(grid, "FETCHED", tmp_path / "fetched.json")
    monkeypatch.setattr(grid.settings, "load", lambda *_: {"cluster": "gridunesp"})
    return SimpleNamespace(key="x", label="X", folder="copy", results="results/x", script="s"), far, near


def commit(folder):
    """Commit everything in a folder."""
    subprocess.run(["git", "add", "-A", "."], cwd=folder, check=True)
    subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "x"], cwd=folder, check=True)


def test_new_results_come_home_and_are_written_down(place):
    campaign, _, near = place
    grid.fetch(campaign, lambda _: None)
    assert (near / "a.csv").read_text() == "1\n2\n" and grid.fetched()["x"]["jobs"] == ["7"]


def test_results_that_are_already_here_are_only_written_down(place):
    campaign, far, near = place
    shutil.copy2(far / "a.csv", near)
    (near / "table_made_from_it.csv").write_text("t")
    commit(near)
    said = []
    grid.fetch(campaign, said.append)
    assert "tudo já estava" in said[-1] and grid.fetched()["x"]["jobs"] == ["7"]


@pytest.mark.parametrize("change", ["other", "added"])
def test_new_results_are_not_mixed_with_committed_ones(place, change):
    campaign, far, near = place
    shutil.copy2(far / "a.csv", near)
    (near / "table_made_from_it.csv").write_text("t")
    commit(near)
    (far / ("a.csv" if change == "other" else "b.csv")).write_text("another run\n")
    with pytest.raises(grid.MixedResults):
        grid.fetch(campaign, lambda _: None)
    assert not grid.FETCHED.exists() and (near / "a.csv").read_text() == "1\n2\n" and not (near / "b.csv").exists()


def test_the_results_come_from_the_copy_the_tasks_ran_in(place, tmp_path):
    campaign, _, near = place
    campaign.folder = "newer"  # the settings point to another copy since the tasks were sent
    (tmp_path / "far/newer/results/x").mkdir(parents=True)
    (tmp_path / "far/newer/results/x/b.csv").write_text("other version\n")
    said = []
    grid.fetch(campaign, said.append)
    assert (near / "a.csv").exists() and not (near / "b.csv").exists() and "~/copy" in said[0]


def test_public_log_difference_is_recorded_without_copying(place):
    campaign, far, near = place
    (far / "logs").mkdir()
    (far / "logs/run.log").write_text("started in /home/griduser/nn\n")
    shutil.copy2(far / "a.csv", near)
    (near / "logs").mkdir()
    (near / "logs/run.log").write_text("started in ~/nn\n")
    commit(near)
    said = []
    grid.fetch(campaign, said.append)
    assert (near / "logs/run.log").read_text() == "started in ~/nn\n"
    assert grid.fetched()["x"]["jobs"] == ["7"] and "só os registros (logs) diferem" in said[-1]


def test_the_part_of_an_experiment_that_ran_in_this_folder_is_recorded(place):
    """perfold: 204 tasks ran from one folder and 96 from another, so the folder here has results that the grid folder does not."""
    campaign, far, near = place
    (far / "logs").mkdir()
    (far / "logs/run b.log").write_text("started in /home/griduser/nn\n")
    shutil.copy2(far / "a.csv", near)
    (near / "logs").mkdir()
    (near / "logs/run b.log").write_text("started in ~/nn\n")
    (near / "other_folder.csv").write_text("3\n")
    commit(near)
    grid.fetch(campaign, lambda _: None)
    assert grid.fetched()["x"]["jobs"] == ["7"] and (near / "logs/run b.log").read_text() == "started in ~/nn\n"


def test_text_that_moved_from_one_log_to_the_next_is_not_taken_for_equal(place):
    campaign, far, near = place
    shutil.copy2(far / "a.csv", near)
    for side, first, second in ((far, "one two", " three\n"), (near, "one", " two three\n")):
        (side / "logs").mkdir()
        (side / "logs/1.log").write_text(first)
        (side / "logs/2.log").write_text(second)
    commit(near)
    with pytest.raises(grid.MixedResults):
        grid.fetch(campaign, lambda _: None)


def test_a_result_of_the_same_size_and_another_content_is_not_taken_for_equal(place):
    campaign, far, near = place
    (near / "a.csv").write_text("1\n9\n")
    commit(near)
    with pytest.raises(grid.MixedResults):
        grid.fetch(campaign, lambda _: None)
    assert not grid.FETCHED.exists()


def test_log_difference_for_another_reason_is_not_accepted(place):
    campaign, far, near = place
    (far / "logs").mkdir()
    (far / "logs/run.log").write_text("run 2\n")
    shutil.copy2(far / "a.csv", near)
    (near / "logs").mkdir()
    (near / "logs/run.log").write_text("run 1\n")
    commit(near)
    with pytest.raises(grid.MixedResults):
        grid.fetch(campaign, lambda _: None)
    assert not grid.FETCHED.exists() and (near / "logs/run.log").read_text() == "run 1\n"


def test_what_a_person_stopped_is_cancelled_and_old_failures_stop_asking():
    tasks = {"a": {"job": "9", "state": "COMPLETED"}, "b": {"job": "2", "state": "FAILED"}, "c": {"job": "3", "state": "FAILED", "asked_to_stop": True},
             "d": {"job": "4", "state": "COMPLETED", "asked_to_stop": True}}
    events = [f"2026-12-28 16:05:08 {n}: o trabalho {j} falhou (FAILED){grid.ASKS}" for n, j in (("a", 1), ("b", 2), ("gone", 5))]
    seen = grid.as_seen({"campaigns": {"x": {"tasks": tasks, "events": events}}})["campaigns"]["x"]
    assert [seen["tasks"][n]["state"] for n in "abcd"] == ["COMPLETED", "FAILED", "CANCELLED", "COMPLETED"]
    assert [e.endswith(grid.ASKS) for e in seen["events"]] == [False, True, False]


def test_the_words_the_watch_ends_a_failure_with_are_the_ones_looked_for():
    assert (Path(grid.HERE) / "grid_remote.py").read_text(encoding="utf-8").count(grid.ASKS.removeprefix("; ")) == 2
