"""The guide: its texts name what exists, and following it from an empty machine reaches the last step in both ways."""
import csv
import dataclasses
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import campaigns
import descriptions
import discovery
import grid
import guide
import guide_state
import settings
import workflow

COMMANDS = {f"{g}:{t}": target for g, group in discovery.groups().items() for t, target in group.targets.items()}
KNOWN = campaigns.load()
ENTRIES = guide.read_file()["step"]


@pytest.fixture(autouse=True)
def its_own_state(tmp_path, monkeypatch):
    """No test writes where the author's guide stopped."""
    monkeypatch.setattr(guide_state, "FILE", tmp_path / "guide.json")


# ── The texts ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("way", ["stored", "scratch"])
def test_every_step_names_what_exists(way):
    steps = guide.steps(way, KNOWN)
    keys = [s.key for s in steps]
    assert len(set(keys)) == len(keys)
    for step in steps:
        assert {n for n, _ in step.commands} <= set(COMMANDS), step.key
        assert all((box is not None) == bool(COMMANDS[n].asks) for n, box in step.commands), step.key
        assert set(step.needs) | set(step.redo) <= set(keys[:keys.index(step.key)]), f"{step.key} waits for a later step"
        assert not step.check or step.check in guide.CHECKS or step.check == "study_paths"
        assert step.campaign or step.commands or step.check or step.confirm, f"{step.key} has nothing to do"
        assert not step.settings or step.settings in ("grid", "login", "raspberry", "bases")
        assert all(h and t for h, t in guide.about(step, KNOWN)) and step.time


def test_every_experiment_is_in_the_guide_once():
    inside = [s.campaign.key for s in guide.steps("scratch", KNOWN) if s.campaign]
    assert sorted(inside) == sorted(k for k, c in KNOWN.items() if c.track in ("dobra", "fixa", "preliminar"))
    assert not [k for k, c in KNOWN.items() if c.track == "outros"], "a map without a place in guide.toml: add a rest = \"outros\""
    known = {**KNOWN, "novo": dataclasses.replace(KNOWN["perfold"], key="novo", label="Novo")}
    assert "exp:novo" in [s.key for s in guide.steps("scratch", known)]


def test_no_entry_of_the_file_is_forgotten():
    words = {"key", "chapter", "title", "paths", "optional", "needs", "redo", "what", "why", "gives", "time", "care", "check", "proof", "commands", "stored",
             "settings", "confirm", "ask", "links", "read", "reads_of", "experiment", "rest"}
    for entry in ENTRIES:
        assert set(entry) <= words, entry
        for name in entry.get("reads_of", ()):
            assert name in {e.get("key") for e in ENTRIES}
        assert "experiment" not in entry or entry["experiment"] in KNOWN


def test_the_texts_are_plain():
    """The person has just arrived: no word of the workshop, no very long sentence."""
    for entry in ENTRIES:
        for part in ("what", "why", "gives", "time", "care"):
            text = entry.get(part, "")
            assert not re.search(r"\b(grade|célula|script|deploy|pipeline|commit)\b", text, re.I), (entry.get("key"), text)
            assert all(len(s.split()) <= 45 for s in re.split(r"(?<=[.:?!])\s", text)), (entry.get("key"), part)


def test_every_reading_matches_its_file():
    """The columns the texts explain are in the files, and the examples can be made from them. A file that no run made yet is left for later."""
    seen = 0
    for way in ("stored", "scratch"):
        steps = guide.steps(way, KNOWN)
        for step in steps:
            for r in guide.readings(step, {s.key: s for s in steps}):
                assert "não consegui" not in r.example, f"{step.key}: {r.file}: {r.example}"
                if r.path is None or r.path.suffix != ".csv" or "…" in str(r.columns):
                    continue
                with r.path.open(encoding="utf-8", newline="") as file:
                    header = next(csv.reader(file))
                assert {n for names, _ in r.columns for n in names.split(", ")} <= set(header), r.file
                seen += 1
    assert seen > 10


def test_the_example_says_the_number_of_the_file(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text("source,eer\nEEG,0.5\nVoz,0.2339\n")
    entry = {"example": "{source}: {eer:pct}, {eer:of100} de 100, {eer:n3}, {eer}", "row": {"source": "Voz"}}
    assert guide.example_of(entry, table) == "Voz: 23,4 %, 23 de 100, 0,234, 0,2339"
    data = tmp_path / "t.json"
    data.write_text(json.dumps({"a/b": {"c": [{"d": 1.25}]}, "v": "6.1.38"}))
    assert guide.example_of({"example": "{a/b.c.0.d:n1} {v}"}, data) == "1,2 6.1.38"
    with pytest.raises(ValueError):
        guide.example_of({**entry, "row": {"source": "x"}}, table)


# ── Following it ──────────────────────────────────────────────────────────────────────────────


class Machine:
    """A machine just installed: nothing is there. work() does what the guide asks for in a step."""

    def __init__(self, tmp_path, monkeypatch):
        self.folder, self.history, self.tasks, self.fetched, self.cluster_said, self.logged = tmp_path / "bases", {}, {}, {}, False, False
        self.clock = time.time() + 60  # later than the files it touches
        monkeypatch.setattr(guide, "place", lambda text: text.replace("{bases}", str(self.folder)).replace("{nn}", str(tmp_path / "nn")).replace("{repo}", str(tmp_path / "repo")))
        monkeypatch.setattr(guide.engine, "read_history", lambda: self.history)
        monkeypatch.setattr(guide, "programs", lambda: {"ok": True, "items": []})
        monkeypatch.setattr(guide, "study_paths", lambda: "")
        monkeypatch.setattr(settings, "login_problem", lambda: "" if self.logged else "falta o usuário")
        monkeypatch.setattr(settings.raspberry_pi, "problem", lambda: "" if self.logged else "falta o endereço")

    def snapshot(self):
        """What the grid says."""
        said = {k: {"tasks": {t: {"state": "COMPLETED", "job": f"{k}{i}"} for i, t in enumerate(names)}, "paused": False, "error": "", "stale": False, "folder": KNOWN[k].folder}
                for k, names in self.tasks.items()}
        installs = {c.folder: {"state": "ready", "at": 4e9} for c in KNOWN.values()}
        return workflow.Snapshot({"campaigns": said, "installs": installs, "loop": True, "now": 0}, KNOWN,
                                 guide_state.trusted(frozenset(KNOWN)), self.fetched, self.history)

    def looks(self):
        """How every step stands."""
        state = guide_state.load()
        return guide.look(state, guide.facts(state["way"], self.snapshot(), KNOWN))

    def work(self, one):
        """Do the step as a person with the window would."""
        self.clock += 1
        step = one.step
        if step.campaign:
            key = step.campaign.key
            self.tasks[key] = [t.name for t in step.campaign.tasks]
            self.fetched[key] = {"at": self.clock, "jobs": [f"{key}{i}" for i in range(len(step.campaign.tasks))]}
        elif step.commands or step.proof:
            for name, _ in one.left:
                self.history[name] = {"ok": True, "at": self.clock, "seconds": 0, "files": []}
            for path in step.proof:
                file = guide.Path(path)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
        elif step.confirm:
            guide.say_done(step.key, self.looks())
        else:
            self.logged = True


@pytest.mark.parametrize("way", ["stored", "scratch"])
def test_following_the_guide_from_an_empty_machine_reaches_the_end(tmp_path, monkeypatch, way):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way=way)
    visited, looks = [], machine.looks()
    if way == "scratch":  # the results in the repository do not count for who wants to run everything
        assert not any(k.state in guide.OVER for k in looks if k.step.campaign)
    while (now := guide.current(looks)).state not in guide.OVER:
        assert now.state in guide.OPEN and now.step.key not in visited, f"stuck at {now.step.key}: {now.state}, {now.fact}, {now.note}"
        done = {k.step.key for k in looks if k.state in guide.OVER}
        assert set(now.step.needs) <= done
        visited.append(now.step.key)
        machine.work(now)
        looks = machine.looks()
        guide_state.save(json.loads(json.dumps(guide_state.load())))  # the machine is turned off and on
    assert {k.state for k in looks} == {"done"} and guide.share(looks)[0] == guide.share(looks)[1]
    order = [v for v in visited if not v.startswith("exp:")]
    assert "read" in order and order.index("rebuild_final" if way == "scratch" else "rebuild_stored") < order.index("read")


def test_tables_are_made_again_after_new_results(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="scratch")
    while guide.current(machine.looks()).state not in guide.OVER:
        machine.work(guide.current(machine.looks()))
    machine.clock += 10
    machine.fetched["perfold"]["at"] = machine.clock
    states = {k.step.key: k.state for k in machine.looks()}
    assert states["choices"] == "done" and states["tables_perfold"] == "ready" and states["tables_fixed"] == "done" and states["rebuild_final"] == "locked"


def test_the_configuration_is_chosen_before_the_main_runs(tmp_path, monkeypatch):
    """A main run made before the choice would have to be made twice. A new result of a configuration test asks for the choice again."""
    order = [e.get("key") or f"exp:{e.get('experiment', '')}" for e in ENTRIES]
    tests, main = ("exp:pfneuron", "exp:pfae", "exp:pfskip"), ("exp:perfold", "exp:pfbiomex")
    assert max(map(order.index, tests)) < order.index("choices") < min(map(order.index, main))
    assert order.index("exp:pfae") < order.index("choice_ae") < min(order.index("exp:pfneuron"), order.index("exp:pfskip"))  # the networks read what the chosen autoencoder writes
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="scratch")
    while guide.current(machine.looks()).state not in guide.OVER:
        machine.work(guide.current(machine.looks()))
    machine.clock += 10
    machine.fetched["pfskip"]["at"] = machine.clock
    states = {k.step.key: k.state for k in machine.looks()}
    assert states["choices"] == "ready" and states["tables_skip"] == "ready" and states["tables_perfold"] == "locked"


def test_no_experiment_comes_before_a_choice_it_depends_on():
    """Every experiment that parameter_decisions.py ties to a choice waits, directly or not, for the step that makes it.
    On 2026-12-29 the shortcut test had been sent before the choice of the autoencoder, and 108 tasks had to run again."""
    steps = {s.key: s for s in guide.steps("scratch", KNOWN)}
    makes = {"window": "window_choice", "pfae": "choice_ae", "pfneuron": "choices", "pfskip": "choices"}
    assert {d.key for d in campaigns.parameter_decisions.DECISIONS} == set(makes)

    def waits_for(key, seen):
        for need in steps[key].needs if key in steps else ():
            if need not in seen:
                seen.add(need)
                waits_for(need, seen)
        return seen
    checked = 0
    for decision in campaigns.parameter_decisions.DECISIONS:
        for dependent in decision.dependents:
            key = f"exp:{dependent.key}"
            if key in steps and not dependent.test:
                assert makes[decision.key] in waits_for(key, set()), f"{key} does not wait for {makes[decision.key]}"
                checked += 1
    assert checked >= 15


def test_the_profiles_are_written_again_after_the_autoencoder_choice(tmp_path, monkeypatch):
    """The networks are trained with the chosen autoencoders only if the profiles are written again after the choice.
    The same command also belongs to the step of the winners, whose readers take hours: they must not look old for it."""
    names = [name for name, _ in next(s for s in guide.steps("scratch", KNOWN) if s.key == "choice_ae").commands]
    assert names == ["other_pipeline_thesis:14_thesis_autoencoder_choice", "other_pipeline_thesis:00_thesis_generate_profiles"]
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="scratch")
    while guide.current(machine.looks()).state not in guide.OVER:
        machine.work(guide.current(machine.looks()))
    for name in names:
        machine.clock += 10
        machine.history[name]["at"] = machine.clock
    states = {k.step.key: k.state for k in machine.looks()}
    assert {states[k] for k in ("winners", "pilot", "lr_scale", "world_margin", "choice_ae")} == {"done"} and states["choices"] == "ready"


def test_the_authors_result_can_take_the_place_of_a_run(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="scratch")
    looks, everything = machine.looks(), frozenset(KNOWN)
    guide.leave_out("exp:phase00", looks, everything)
    by_key = {k.step.key: k for k in machine.looks()}
    assert by_key["exp:phase00"].state == "before" and machine.snapshot().committed == {"phase00"}
    guide.undo("exp:phase00")
    assert machine.snapshot().committed == frozenset()
    with pytest.raises(RuntimeError, match="não pode ser pulado"):
        guide.leave_out("compile", looks, everything)
    guide.leave_out("pi_login", looks, everything)
    assert {k.step.key: k.state for k in machine.looks()}["pi_login"] == "skipped"


def test_a_command_cut_by_a_power_failure_is_told_and_the_ready_ones_are_kept(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="stored")
    for key in ("programs", "compile", "coretto"):
        machine.work(next(k for k in machine.looks() if k.step.key == key))
    machine.history["other_data:coretto_download_mirror"] = {"ok": True, "at": machine.clock}
    guide_state.change(running={"step": "coretto_check", "command": "other_data:coretto_verify_mirror", "at": machine.clock + 5})
    one = next(k for k in machine.looks() if k.step.key == "coretto_check")
    assert (one.state, one.fact) == ("failed", "foi interrompido") and [n for n, _ in one.left] == ["other_data:coretto_verify_mirror", "bases:coretto"]


def test_a_failure_stays_until_the_command_works(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="stored")
    for key in ("programs", "compile", "coretto", "coretto_check", "biomex"):
        machine.work(next(k for k in machine.looks() if k.step.key == key))
    machine.history["bases:facts"] = {"ok": False, "at": time.time() + 9}
    assert guide.current(machine.looks()).state == "failed"
    machine.history["bases:facts"] = {"ok": True, "at": time.time() + 10}
    assert guide.current(machine.looks()).step.key == "rebuild_stored"


# ── What is remembered ────────────────────────────────────────────────────────────────────────


def test_who_did_not_choose_to_run_everything_sees_the_grid_as_before():
    assert guide_state.trusted(frozenset({"a"})) == {"a"}
    guide_state.change(way="stored")
    assert guide_state.trusted(frozenset({"a"})) == {"a"}
    guide_state.change(way="scratch")
    assert guide_state.trusted(frozenset({"a"})) == frozenset()


def test_a_state_that_cannot_be_read_says_what_to_do():
    guide_state.FILE.write_text("{")
    with pytest.raises(guide_state.StateError, match="Apague esse arquivo"):
        guide_state.load()
    guide_state.FILE.write_text('{"other": 1}')
    with pytest.raises(guide_state.StateError):
        guide_state.load()


def test_what_the_grid_said_is_kept_for_when_it_cannot_be_asked(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    guide_state.change(way="scratch")
    machine.work(next(k for k in machine.looks() if k.step.key == "exp:warm"))
    guide.remember(machine.looks())
    state = guide_state.load()
    offline = guide.look(state, guide.facts("scratch", None, KNOWN))
    assert next(k for k in offline if k.step.key == "exp:warm").state == "done"


def test_an_answer_goes_into_the_command_as_one_word(tmp_path):
    folder = tmp_path / "a folder's name"
    (folder / "S01").mkdir(parents=True)
    ask = next(e for e in ENTRIES if e.get("key") == "coretto")["ask"][0]
    assert "não tem" in guide.wrong_answer(ask, str(folder)) and "não existe" in guide.wrong_answer(ask, str(folder / "x")) and guide.wrong_answer(ask, "")
    (folder / "S01/S01_EEG.mat").touch()
    assert guide.wrong_answer(ask, str(folder)) == ""
    step = next(s for s in guide.steps("stored", KNOWN) if any("coretto_folder" in str(b) for _, b in s.commands))
    box = next(b for _, b in step.commands if "coretto_folder" in str(b))
    words = guide.engine.shlex.split(guide.box_of(box, {"coretto_folder": str(folder)}))
    assert words == [str(folder), f"{settings.DATABASES}/database.sqlite"]


def test_the_study_says_when_its_profiles_name_another_account(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASES", tmp_path)
    assert str(tmp_path) in guide.study_paths()


def test_the_descriptions_explain_the_commands_of_the_guide():
    names = {n for way in ("stored", "scratch") for s in guide.steps(way, KNOWN) for n, _ in s.commands}
    assert not [n for n in names if COMMANDS[n].help == descriptions.MISSING]
    assert grid.FAILED  # imported for the states used above


def test_two_threads_do_not_undo_each_other_s_changes():
    """The window reads the grid in a thread of its own, which writes what it said while the person chooses and types."""
    def write(name):
        for i in range(100):
            guide_state.change(said={f"{name}{i}": 1})

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, "abcd"))
    assert len(guide_state.load()["said"]) == 400
