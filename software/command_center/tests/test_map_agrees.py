"""The boxes of the maps never contradict one another.

On 2027-01-01 the box of the window test said "107 de 107 prontas" and the one beside it asked for that same test. Each text was
right about what it counted, and every test passed: none compared two boxes. These tests read whole maps, with the experiments and
decisions of today, in the state of today and in invented ones."""
import re
from dataclasses import replace

import pytest

import campaigns
import workflow

State = workflow.parameter_decisions.State
RAW = re.compile(r"/fold|/rep\d|_meeting01_|_summary|\w\.(json|py|sbatch|toml)\b")
NOTHING = "Você não precisa fazer nada"
READY = ("done", "before")


@pytest.fixture(scope="module")
def known():
    return campaigns.load()


def snapshot(known, chosen=(), **more):
    """Everything ended on the cluster, and every result is here."""
    tasks = {k: {t.name: {"state": "COMPLETED", "job": f"{k}-{t.name}"} for t in c.tasks} for k, c in known.items()}
    answer = {"installs": {c.folder: {"state": "ready", "at": 1} for c in known.values()},
              "campaigns": {k: {"folder": c.folder, "tasks": tasks[k], "stale": False, "paused": False, "error": ""} for k, c in known.items()}, "others": [], "loop": True}
    fetched = {k: {"jobs": [t["job"] for t in tasks[k].values()], "at": 1} for k in known}
    history = {name: {"ok": True, "at": 2, "seconds": 1, "files": []} for c in known.values() for name in c.after}  # the tables are newer than the results
    return workflow.Snapshot(answer, known, frozenset(), fetched, history, chosen=tuple(chosen), **more)


def fresh_clone(snap, committed):
    """The same facts on a computer that sent nothing to the cluster."""
    return replace(snap, answer=snap.answer | {"campaigns": {}}, fetched={}, committed=frozenset(committed))


def contradictions(known, snap):
    """What a person who reads every box of the three maps would find wrong."""
    wrong, box = [], {k: workflow.overall(c, snap) for k, c in known.items()}
    paths = {k: {s.key: s for s in workflow.steps(c, snap)} for k, c in known.items()}

    def claim(bad, what):
        if bad:
            wrong.append(what)
    for decision in workflow.parameter_decisions.DECISIONS:
        if any(s.decision == decision.key and s.state == "gap" for s in snap.chosen):
            for key in {decision.key, decision.measured_by} & set(known):
                claim(box[key][0] in READY, f"{key} is ready, and it lacks folds")
                for name in ("run", "tables"):
                    claim(name in paths[key] and paths[key][name].state in READY, f"the step {name} of {key} is ready, and the test lacks folds")
    for key, campaign in known.items():
        run = paths[key]["run"]
        again = run.fact == "rodar de novo" or run.fact.startswith("espera a ")
        for name, step in paths[key].items():
            raw = RAW.search(f"{step.fact} {step.help}")
            claim(raw, f"{key}, {name}: the raw name {raw and raw[0]!r}")
            claim(step.state == "waiting" and f"\"{campaign.label}\"" in step.help, f"{key}, {name}: it waits for itself")
            claim(again and name in ("run", "send", "fetch") and NOTHING in step.help, f"{key}, {name}: nothing to do, and it has to run again")
            waits = run.fact == "fica para depois" or run.fact.startswith("espera ")
            claim(waits and name in ("trial", "send") and step.button, f"{key}, {name}: a button to send what has to wait")
        for s in snap.chosen:
            if s.dependent == key and s.state in ("gap", "rerun"):
                claim(box[key][0] in READY, f"{key} is ready, and its results do not follow {s.decision}")
                claim("tables" in paths[key] and paths[key]["tables"].state in READY, f"the tables of {key} are ready, and its results do not follow {s.decision}")
        if key in snap.outdated:
            claim("tables" in paths[key] and paths[key]["tables"].state in READY, f"the tables of {key} are ready, and its results are old")
    for track in workflow.tracks(known):
        for said in (x for pair in workflow.missing_in_text(track, snap) for x in pair):
            claim(RAW.search(said), f"the text of {track}: the raw name in {said!r}")
    return wrong


def invented():
    """Every pair of decision and dependent in each state, alone."""
    cells = {"window": ("siena/fold1", "fsdd/fold1"), "pfae": ("coretto2017/eegpron/ae/rep0/fold0",)}
    for decision in workflow.parameter_decisions.DECISIONS:
        found = cells.get(decision.key, ("biomex2021/latepron/dependent/dsnn/rep1/fold2",))
        for dependent in decision.dependents:
            yield State(decision.key, dependent.key, "gap", 24, (), found)
            yield State(decision.key, dependent.key, "rerun", 24, (f"{found[0]}: {decision.parameters[0]} 256, chosen 64",))


@pytest.mark.parametrize("state", list(invented()), ids=lambda s: f"{s.decision}-{s.dependent}-{s.state}")
def test_no_state_of_a_test_makes_two_boxes_disagree(known, state):
    snap = snapshot(known, (state,))
    assert contradictions(known, snap) == []
    assert contradictions(known, fresh_clone(snap, known)) == []
    assert contradictions(known, fresh_clone(snap, ())) == []


def test_the_maps_of_today_do_not_contradict_themselves(known):
    chosen = tuple(workflow.parameter_decisions.states())
    assert contradictions(known, snapshot(known, chosen)) == []
    assert contradictions(known, fresh_clone(snapshot(known, chosen), known)) == []


def test_old_results_are_never_ready(known):
    for key in known:
        snap = snapshot(known, (), outdated={key: "results/thesis/x/e05_x_summary.json was not made with the profile of today"})
        assert contradictions(known, snap) == [] and workflow.overall(known[key], snap)[1] == "rodar de novo"
        assert contradictions(known, fresh_clone(snap, known)) == []


def test_this_file_sees_the_error_it_was_written_for(known, monkeypatch):
    """Without the rule, the window test says "107 de 107 prontas" and the comparison waits for it."""
    monkeypatch.setattr(workflow, "_again_for_test", lambda *_: None)
    found = contradictions(known, snapshot(known, (State("window", "loso", "gap", 24, (), ("eegmmidb/fold1", "fsdd/fold1")),)))
    assert "window is ready, and it lacks folds" in found and "windowval is ready, and it lacks folds" in found

    monkeypatch.undo()
    monkeypatch.setattr(workflow, "_around", lambda step, *_: step)  # without it, the tables and the button to send stay as they were
    snap = snapshot(known, (State("window", "00_meeting01_prevalidate_gridunesp", "rerun", 2, ("fsdd/fold0: window_size 256, chosen 64",)),
                            State("window", "06_meeting01_stopping_calibration", "rerun", 2, ("fsdd/fold0: window_size 256, chosen 64",))))
    assert any("a button to send" in x for x in contradictions(known, fresh_clone(snap, known)))
    assert any("the tables of perfold" in x for x in contradictions(known, snapshot(known, (), outdated={"perfold": "x"})))


def test_what_runs_first_is_a_dependent_with_a_name():
    """A wrong name in Decision.first would make nobody wait, and nothing would fail."""
    decisions = [d for d in workflow.parameter_decisions.DECISIONS if d.first]
    assert decisions
    for decision in decisions:
        assert decision.first in {d.key for d in decision.dependents} and workflow._first(decision.key)
