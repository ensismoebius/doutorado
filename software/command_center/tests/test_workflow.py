"""The steps of an experiment, for the situations a person can meet."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import discovery
import workflow

FOLDER = campaigns.settings.load()["thesis_folder"]
READY = {"state": "ready", "commit": "abc", "at": 1000.0}


def make(key, *names, **more):
    """An experiment with these tasks."""
    return campaigns.Campaign(key, key.title(), "thesis", "s.sbatch", "thesis-run", more.pop("results", f"results/{key}"),
                              tuple(campaigns.Task(n, (), {}) for n in names), **more)


def facts(known, sent=None, install=None, loop=True, committed=(), fetched=None, history=None, **flags):
    """A Snapshot; sent is {key: {task: state}}, flags {"paused_key": True, "stale_key": n, "error_key": text}."""
    found = {k: {"tasks": {n: {"state": s} | ({"job": f"{k}-{n}"} if s != "WAITING" else {}) for n, s in tasks.items()}, "folder": FOLDER,
                 "paused": flags.get(f"paused_{k}", False), "stale": flags.get(f"stale_{k}", 0), "error": flags.get(f"error_{k}", "")}
             for k, tasks in (sent or {}).items()}
    answer = {"campaigns": found, "others": [], "loop": loop, "installs": {FOLDER: install or READY}}
    return workflow.Snapshot(answer, {c.key: c for c in known}, frozenset(committed), fetched or {}, history or {})


PREPARE = make("prep", "p1", "p2", results="", tied=True)
MAIN = make("main", "a", "b", "c", smoke=("a",), needs=("prep",), after=("tables:x",))
LATER = make("later", "z", decided_by=("main",))
EVERY = (PREPARE, MAIN, LATER)
PREPARED = {"prep": {"p1": "COMPLETED", "p2": "COMPLETED"}}


def situation(campaign, snap):
    """{step: state} and the next step."""
    path = workflow.steps(campaign, snap)
    return {s.key: s.state for s in path}, workflow.next_step(path)


def test_from_nothing_to_the_tables_there_is_always_one_next_step():
    moments = [
        (dict(install={"state": "missing"}), "install", "install"),
        (dict(install={"state": "incomplete", "commit": "abc"}), "install", "install"),
        (dict(), "prepare", "go:prep"),
        (dict(sent={"prep": {"p1": "COMPLETED", "p2": "RUNNING"}}), "prepare", "go:prep"),
        (dict(sent=PREPARED), "trial", "send_trial"),
        (dict(sent=PREPARED | {"main": {"a": "RUNNING"}}), "trial", ""),
        (dict(sent=PREPARED | {"main": {"a": "FAILED"}}), "trial", "retry"),
        (dict(sent=PREPARED | {"main": {"a": "COMPLETED"}}), "send", "send_all"),
        (dict(sent=PREPARED | {"main": {"a": "COMPLETED", "b": "WAITING", "c": "WAITING"}}), "send", ""),
        (dict(sent=PREPARED | {"main": {"a": "COMPLETED", "b": "RUNNING", "c": "PENDING"}}), "run", ""),
        (dict(sent=PREPARED | {"main": {"a": "COMPLETED", "b": "TIMEOUT", "c": "COMPLETED"}}), "run", "retry"),
        (dict(sent=PREPARED | {"main": dict.fromkeys("abc", "COMPLETED")}), "fetch", "fetch"),
    ]
    for given, key, action in moments:
        _, now = situation(MAIN, facts(EVERY, **given))
        assert (now.key, now.action) == (key, action), given
        assert now.help and now.fact


def test_the_end_of_the_path_comes_from_what_was_done_on_this_machine():
    sent = PREPARED | {"main": dict.fromkeys("abc", "COMPLETED")}
    home = {"main": {"at": 50, "jobs": ["main-a", "main-b", "main-c"]}}
    states, now = situation(MAIN, facts(EVERY, sent, fetched=home, history={"tables:x": {"ok": True, "at": 40}}))
    assert states["fetch"] == "done" and (now.key, now.action) == ("tables", "tables")  # the tables are older than the results
    states, _ = situation(MAIN, facts(EVERY, sent, fetched=home, history={"tables:x": {"ok": False, "at": 60}}))
    assert states["tables"] == "failed"
    snap = facts(EVERY, sent, fetched=home, history={"tables:x": {"ok": True, "at": 60}})
    assert set(situation(MAIN, snap)[0].values()) == {"done"} and workflow.overall(MAIN, snap)[0] == "done"
    states, _ = situation(MAIN, facts(EVERY, sent, fetched={"main": {"at": 50, "jobs": ["old-1"]}}))
    assert states["fetch"] == "ready"  # what is here came from earlier jobs


def test_nothing_can_be_sent_before_what_it_needs():
    for given in (dict(install={"state": "missing"}), dict(), dict(sent=PREPARED, stale_prep=2)):
        for step in workflow.steps(MAIN, facts(EVERY, **given)):
            assert not step.action.startswith("send"), given


def test_a_new_install_asks_for_the_preparation_again():
    snap = facts(EVERY, PREPARED, stale_prep=2)
    assert workflow.next_step(workflow.steps(MAIN, snap)).fact == "feita com o programa antigo"
    assert situation(PREPARE, snap)[1].action == "reset"


def test_a_sender_that_died_is_a_failure_and_not_silence():
    sent = PREPARED | {"main": {"a": "COMPLETED", "b": "WAITING", "c": "RUNNING"}}
    now = situation(MAIN, facts(EVERY, sent, loop=False))[1]
    assert (now.key, now.state, now.action) == ("send", "failed", "resume")
    assert workflow.overall(MAIN, facts(EVERY, sent, loop=False))[0] == "failed"
    now = situation(MAIN, facts(EVERY, sent, loop=False, paused_main=True))[1]
    assert (now.state, now.action) == ("ready", "resume")
    now = situation(MAIN, facts(EVERY, sent, paused_main=True, error_main="b: invalid partition"))[1]
    assert now.state == "failed" and "invalid partition" in now.help


def test_the_program_is_not_changed_under_jobs_still_in_the_grid():
    assert workflow.steps(MAIN, facts(EVERY, PREPARED))[0].action == "install"
    for state in ("WAITING", "PENDING", "RUNNING"):
        step = workflow.steps(LATER, facts(EVERY, PREPARED | {"main": {"a": state}}))[0]
        assert step.action == "" and "1 trabalho" in step.help


def test_who_waits_behind_another_experiment_is_told_so_and_can_pass():
    sent = PREPARED | {"main": {"a": "WAITING"}, "later": {"z": "WAITING"}}
    snap = facts(EVERY, sent)
    now = situation(LATER, snap)[1]
    assert now.action == "first" and "Main" in now.help and now.fact == "2º na ordem de envio"
    assert workflow.order(snap) == [("main", "Main", 1), ("later", "Later", 1)]
    assert workflow.ahead(MAIN, snap) == [] and workflow.ahead(PREPARE, snap) == []


def test_results_in_git_need_nothing_but_can_be_run_again():
    snap = facts(EVERY, PREPARED | {"main": {"a": "RUNNING"}}, committed=("later",))
    states, _ = situation(LATER, snap)
    assert states["run"] == "before" and workflow.overall(LATER, snap)[0] == "before"
    assert {s.key: s.action for s in workflow.steps(LATER, snap)}["send"] == "send_all"
    assert "Main" in workflow.advice(LATER, snap)
    assert workflow.advice(LATER, facts(EVERY, committed=("later",))) == ""


@pytest.fixture(scope="module")
def known():
    """The real experiments."""
    return campaigns.load()


def test_the_real_facts_name_things_that_exist(known):
    commands = {f"{g}:{t}" for g, group in discovery.groups().items() for t in group.targets}
    for campaign in known.values():
        assert campaign.track in campaigns.TRACKS and campaign.install in commands
        assert set(campaign.after) <= commands and set(campaign.needs) | set(campaign.decided_by) <= set(known), campaign.key
        assert set(campaign.smoke) <= {t.name for t in campaign.tasks}


def test_what_needs_the_feature_cache_is_what_its_script_says(known):
    header = (campaigns.NN / campaigns.WARM).read_text().split("set -euo")[0]
    listed = header.split("THESIS_PHASE=", 1)[1].split()[0].split("|")
    assert {k for k, c in known.items() if "warm" in c.needs} == set(listed)


def test_every_map_places_each_experiment_once_and_points_forward(known):
    drawn = []
    for track in workflow.tracks(known):
        chart = workflow.draw_map(track, known)
        place = {k: i for i, column in enumerate(chart.columns) for k in column}
        assert len(place) == sum(len(c) for c in chart.columns)
        assert all(place[a] < place[b] for a, b, _ in chart.arrows)
        assert {b for _, b, _ in chart.arrows} == {k for k in place if not k.startswith("@")}  # nothing floats
        drawn += [k for k in place if not k.startswith("@")]
    assert sorted(drawn) == sorted(known)


def test_an_installed_copy_older_than_a_new_experiment_does_not_have_it():
    new = make("new", "a", changed=READY["at"] + 60)
    states, now = situation(new, facts((new,)))
    assert (now.key, now.state, now.action, states["send"]) == ("install", "ready", "install", "locked")
    states, now = situation(new, facts((new, MAIN), {"main": {"a": "RUNNING"}}))
    assert (now.key, now.state, now.action, states["send"]) == ("install", "waiting", "", "locked")  # not under the jobs of another
    for has_it in (facts((new,), {"new": {"a": "COMPLETED"}}), facts((new,), committed=("new",)),
                   facts((new,), install=READY | {"at": READY["at"] + 120})):
        assert workflow.steps(new, has_it)[0].state == "done"
