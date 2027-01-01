"""The steps of an experiment, for the situations a person can meet."""
import sys
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import catalogue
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
    assert workflow.next_step(workflow.steps(MAIN, snap)).fact == "usou o programa antigo"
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
        assert step.action == "" and "1 tarefa ainda usa" in step.help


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
        assert {a for a, _, _ in chart.arrows} == set(place) - {workflow.TEXT_BOX}  # and everything leads somewhere
        drawn += [k for k in place if not k.startswith("@") and k != workflow.TEXT_BOX]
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


def test_tables_made_outside_the_centre_are_recognised_by_the_files(tmp_path, monkeypatch):
    import hashlib
    import os
    monkeypatch.setattr(workflow, "REPO", tmp_path)
    monkeypatch.setattr(workflow, "NN", tmp_path)
    target = catalogue.Target("t", (), makes=("data/*", "paper.pdf"))
    monkeypatch.setattr(workflow.discovery, "groups", lambda: {"tables": catalogue.Group("t", {"x": target})})
    (tmp_path / "results/main").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    result, table, other, pdf = (tmp_path / p for p in ("results/main/a.csv", "data/table.tex", "data/older.tex", "paper.pdf"))
    for path in (table, other, pdf, result):
        path.write_text("1")
    now = result.stat().st_ctime

    def age(path, seconds):
        os.utime(path, (now + seconds,) * 2)
    age(other, -9000)  # in the declared folder, but this command does not write it
    age(table, -3600)
    age(pdf, -3600)
    digest = hashlib.md5(b"1").hexdigest()
    (tmp_path / "paper.fdb_latexmk").write_text(f'  "data/table.tex" 1.5 1 {digest} ""\n  "paper.aux" 1.5 1 {"0" * 32} ""\n')
    history = {"tables:x": {"ok": True, "at": now - 3600, "seconds": 5, "files": ["data/older.tex", "data/table.tex", "paper.pdf"]}}
    assert workflow.rebuilt(MAIN, history) is None  # the results arrived after the tables
    age(table, 60)
    assert workflow.rebuilt(MAIN, history) == table.stat().st_mtime  # the PDF is older, but nothing in it changed
    table.write_text("2")
    age(table, 60)
    assert workflow.rebuilt(MAIN, history) is None  # the PDF still has the old table
    assert workflow.rebuilt(MAIN, {}) is None
    assert workflow.rebuilt(MAIN, {"tables:x": {"ok": True, "at": now, "seconds": 5}}) is None  # a record of before the files were kept

    sent = PREPARED | {"main": dict.fromkeys("abc", "COMPLETED")}
    fetched = {"main": {"jobs": [f"main-{n}" for n in "abc"], "at": now}}
    snap = facts(EVERY, sent, fetched=fetched)
    assert situation(MAIN, snap)[0]["tables"] == "ready"
    snap.rebuilt["main"] = now + 60
    step = workflow.steps(MAIN, snap)[-1]
    assert step.state == "done" and "fora da central" in step.help


def test_the_text_says_what_it_still_waits_for():
    main, later = make("main", "a", after=("tables:x",), track="dobra"), make("later", "z", track="dobra")
    snap = facts((main, later), {"later": {"z": "COMPLETED"}}, committed=("main",))
    assert workflow.missing_in_text("dobra", snap) == [("Later", "ainda não existe um programa que faça as tabelas")]
    assert workflow.missing_in_text("fixa", snap) == []


def test_another_window_length_reads_the_runs_of_the_window_test(known):
    """The main comparison (256 samples) comes first and never waits for the choice: its tables take each fold from the run with the chosen window."""
    assert "windowval" not in known["loso"].decided_by and "windowval" in known["00_meeting01_prevalidate_gridunesp"].decided_by
    assert known["windowval"].needs == ("loso", "window")


def test_a_result_that_does_not_follow_the_choice_of_a_test_runs_again(monkeypatch):
    monkeypatch.setattr(workflow.names_on_screen, "experiment", lambda k, kn: kn[k].label if k in kn else k)
    State = workflow.parameter_decisions.State
    main, later = make("main", "a", after=("tables:x",), track="dobra"), make("later", "z", track="dobra", decided_by=("main",), after=("tables:x",))
    differ = State("main", "later", "rerun", 2, ("eegmmidb/fold0: surrogate exponential, chosen sigmoid",))
    snap = replace(facts((main, later), {}, committed=("main", "later")), chosen=(differ, State("main", "local study", "rerun", 1, ("x",))))
    assert workflow.overall(later, snap)[:2] == ("failed", "rodar de novo")
    assert "o teste escolheu sigmoid" in workflow.next_step(workflow.steps(later, snap)).help
    assert workflow.overall(main, snap)[0] == "before"
    assert [label for label, _ in workflow.missing_in_text("dobra", snap)] == ["Later", "local study"]
    assert workflow.missing_in_text("fixa", snap) == []
    # The new run is on its way, then waits to be brought here: until it is, the old results are the ones on this machine.
    for sent in ("RUNNING", "COMPLETED"):
        moving = replace(facts((main, later), {"later": {"z": sent}}, committed=("main",)), chosen=(differ,))
        assert workflow.overall(later, moving)[0] in ("running", "ready")
    here = replace(facts((main, later), {"later": {"z": "COMPLETED"}}, fetched={"later": {"jobs": ["later-z"], "at": 1}}), chosen=(differ,))
    assert workflow.overall(later, here)[0] == "failed"  # it came, and still ran with the old value
    gap = replace(facts((main, later), {}, committed=("later",)), chosen=(State("main", "later", "gap", 2, (), ("eegmmidb/fold1",)),))
    assert "ainda não foi feito na dobra 1 do EEGMMIDB" in workflow.next_step(workflow.steps(later, gap)).help
    unread = replace(facts((main, later), {}, committed=("later",)), unread="arquivo mudou")
    assert "arquivo mudou" in workflow.advice(later, unread) and workflow.missing_in_text("dobra", unread)


def test_nobody_is_told_to_run_again_what_another_test_still_decides():
    """The window ordered "rode de novo" for an experiment whose network was still being chosen on the cluster (2026-12-30)."""
    State = workflow.parameter_decisions.State
    main, later = make("main", "a", track="dobra"), make("perfold", "z", track="dobra", decided_by=("main",), after=("tables:x",))
    differ = State("pfae", "perfold", "rerun", 90, ("coretto2017/eegimag/ae/rep0/fold0: extractor autoencoder model=ann-ae 64-32 #d4f2, chosen autoencoder model=ann-ae 64-16 #7fdf",))
    snap = replace(facts((main, later), {}, committed=("perfold",)), chosen=(differ, State("pfneuron", "perfold", "open"), State("pfskip", "perfold", "open")))
    now = workflow.next_step(workflow.steps(later, snap))
    assert now.state == "waiting" and workflow.overall(later, snap)[:2] == ("waiting", "espera outro teste")
    assert now.help.startswith("Você não precisa fazer nada agora.") and "o teste das redes e o teste das conexões residuais terminarem" in now.help
    assert "usou um ANN-AE com camadas de 64-32 neurônios, e o teste escolheu um ANN-AE com camadas de 64-16 neurônios." in now.help and workflow.advice(later, snap) == ""
    decided = replace(snap, chosen=(differ,))
    assert workflow.next_step(workflow.steps(later, decided)).state == "failed"


def test_the_preliminary_study_waits_for_the_main_experiments():
    State = workflow.parameter_decisions.State
    study, main = make("loso", "z", track="preliminar", after=("tables:x",)), make("perfold", "a", track="dobra")
    gap = (State("window", "loso", "gap", 24, (), ("eegmmidb/fold1", "fsdd/fold1")),)
    now = workflow.next_step(workflow.steps(study, replace(facts((study, main), {}, committed=("loso",)), chosen=gap)))
    assert now.state == "waiting" and "depois dos experimentos principais" in now.help and "na dobra 1 do EEGMMIDB nem na dobra 1 do FSDD" in now.help
    now = workflow.next_step(workflow.steps(study, replace(facts((study, main), {}, committed=("loso", "perfold")), chosen=gap)))
    assert now.state == "waiting" and now.fact == "espera o teste da janela" and "na dobra 1 do EEGMMIDB nem na dobra 1 do FSDD" in now.help


def test_nobody_is_told_to_make_tables_that_would_stop():
    """The numbers of the text refuse to run while any experiment waits for a new run (require_applied)."""
    State = workflow.parameter_decisions.State
    done, other = make("phase", "z", track="fixa", after=("thesis:numbers",)), make("perfold", "a", track="dobra")
    snap = facts((done, other), {"phase": {"z": "COMPLETED"}}, committed=("perfold",), fetched={"phase": {"jobs": ["phase-z"], "at": 1}})
    assert workflow.next_step(workflow.steps(done, snap)).key == "tables" and workflow.overall(done, snap)[0] == "ready"
    waits = replace(snap, chosen=(State("pfae", "perfold", "rerun", 2, ("x: extractor a, chosen b",)),))
    now = workflow.next_step(workflow.steps(done, waits))
    assert (now.key, now.state, now.action) == ("tables", "waiting", "") and other.label in now.help and workflow.overall(done, waits)[0] == "done"


def test_every_test_that_chooses_has_a_name_for_the_sentences():
    assert set(workflow.TESTS) == {d.key for d in workflow.parameter_decisions.DECISIONS}


def test_every_test_that_chooses_a_parameter_points_at_what_depends_on_it(known):
    for decision in workflow.parameter_decisions.DECISIONS:
        assert decision.key in known
        for dependent in decision.dependents:
            if dependent.key in known:
                test = decision.measured_by or decision.key
                if dependent.test:
                    assert dependent.key in known[test].needs and test not in known[dependent.key].decided_by, dependent.key
                else:
                    assert test in known[dependent.key].decided_by, dependent.key


def test_tasks_added_to_an_experiment_wait_for_a_new_install():
    """8 tasks were added to the window test after the install (2026-12-26): the centre offered to send what the cluster did not know."""
    grown = make("grown", "a", "b", "new1", "new2", changed=READY["at"] + 60)
    snap = facts((grown,), {"grown": {"a": "COMPLETED", "b": "PENDING"}})
    path = {s.key: s for s in workflow.steps(grown, snap)}
    assert (path["install"].state, path["install"].fact, path["install"].action) == ("waiting", "faltam 2 tarefas novas", "")
    assert (path["send"].state, path["send"].action) == ("locked", "")
    assert path["run"].state == "waiting"
    ended = {s.key: s for s in workflow.steps(grown, facts((grown,), {"grown": {"a": "COMPLETED", "b": "COMPLETED"}}))}
    assert (ended["install"].state, ended["install"].action, ended["send"].state) == ("ready", "install", "locked")
    fresh = {s.key: s for s in workflow.steps(grown, facts((grown,), {"grown": {"a": "COMPLETED", "b": "PENDING"}}, install=READY | {"at": READY["at"] + 90}))}
    assert (fresh["install"].state, fresh["send"].state, fresh["send"].action) == ("done", "ready", "send_all")


def test_an_experiment_that_another_one_reads_has_no_tables_step():
    first, second = make("first", "a", track="dobra"), make("second", "b", needs=("first",), track="dobra", after=("tables:x",))
    snap = facts((first, second), {"first": {"a": "COMPLETED"}})
    assert "tables" not in {s.key for s in workflow.steps(first, snap)}
    assert [label for label, _ in workflow.missing_in_text("dobra", snap)] == ["Second"]


def test_what_the_steps_say_does_not_contradict_the_rest():
    """The cases found by building every combination of facts (2026-12-26)."""
    half = READY | {"state": "incomplete"}
    broken = {s.key: s for s in workflow.steps(LATER, facts((LATER,), {"later": {"z": "FAILED"}}, install=half))}
    assert broken["run"].state == "failed" and broken["run"].action == "" and "Instale o programa" in broken["run"].help
    assert workflow.overall(LATER, facts((LATER,), {"later": {"z": "FAILED"}}, install=half))[0] == "failed"
    kept = workflow.steps(LATER, facts((LATER,), {}, install=half, committed=("later",)))  # the results are in git
    assert workflow.next_step(kept).state in ("before", "absent") and all(s.state not in ("ready", "failed") for s in kept)
    one = make("one", "a", "b", changed=READY["at"] + 60)
    assert workflow.steps(one, facts((one,), {"one": {"a": "RUNNING"}}))[0].fact == "falta 1 tarefa nova"


def test_the_terminal_does_not_send_what_would_not_run():
    grown = make("grown", "a", "new", changed=READY["at"] + 60)
    snap = facts((grown,), {"grown": {"a": "COMPLETED"}})
    assert "falta 1 tarefa nova" in workflow.cannot_send(grown, snap) and workflow.cannot_send(grown, snap, ["a"]) == ""
    assert "falta fazer" in workflow.cannot_send(MAIN, facts(EVERY)) and workflow.cannot_send(MAIN, facts(EVERY, PREPARED)) == ""


def test_how_long_says_only_what_is_known():
    done = {"state": "COMPLETED", "elapsed": "03:00:00"}
    assert workflow.how_long({"a": done}) == "Cada tarefa que já terminou levou cerca de 3 h."
    text = workflow.how_long({"a": done, "b": {"state": "COMPLETED", "elapsed": "1-12:00:00"}, "c": {"state": "COMPLETED", "elapsed": "00:40:00"},
                              "d": {"state": "PENDING", "begins": "2026-12-28T04:05:06"}, "e": {"state": "PENDING", "begins": "2026-12-27T03:00:00"}})
    assert "de 40 min a 36 h, e metade delas levou até 3 h." in text and text.endswith("a próxima tarefa comece em 27/12 às 03:00.")
    assert workflow.how_long({"d": {"state": "PENDING", "begins": "N/A"}}).startswith("O grid ainda não informou")
    assert workflow.how_long({"d": {"state": "RUNNING"}}) == ""


def test_a_duration_is_told_in_the_unit_of_a_person():
    assert [workflow.lasting(s) for s in (30, 60, 5400, 7200, 100000, 172800)] == ["menos de 1 min", "1 min", "90 min", "2 h", "28 h", "2 dias"]


def moved_to(snap, key, folder):
    """The same facts, with the tasks of an experiment sent from another installed copy."""
    snap.answer["campaigns"][key]["folder"] = folder
    return snap


def test_no_task_is_sent_from_a_copy_other_than_the_one_of_the_first_ones():
    # 2026-12-29: pfskip ran in nn_v4 with nn_v6 chosen. Sending the rest would have moved the waiting tasks to nn_v6.
    some = PREPARED | {"main": {"a": "COMPLETED", "b": "RUNNING"}}
    assert workflow.cannot_send(MAIN, facts(EVERY, some)) == ""
    snap = moved_to(facts(EVERY, some), "main", "old/copy")
    assert "old/copy" in workflow.cannot_send(MAIN, snap) and FOLDER in workflow.cannot_send(MAIN, snap)
    path = {s.key: s for s in workflow.steps(MAIN, snap)}
    assert "old/copy" in path["install"].fact and (path["send"].state, path["send"].action) == ("waiting", "")


@pytest.mark.parametrize("left", [{}, {"c": "CANCELLED"}, {"c": "TIMEOUT"}])  # never sent, cancelled, failed
def test_an_experiment_in_another_copy_always_has_a_way_out(left):
    """Its results come home first, and only then it starts again: "reset" forgets the folder they are in."""
    sent = PREPARED | {"main": {"a": "COMPLETED", "b": "COMPLETED"} | left}
    _, now = situation(MAIN, moved_to(facts(EVERY, sent), "main", "old/copy"))
    assert (now.state, now.action) == ("failed", "fetch") and "old/copy" in now.help
    home = {"main": {"at": 50, "jobs": ["main-a", "main-b"]}}
    _, now = situation(MAIN, moved_to(facts(EVERY, sent, fetched=home), "main", "old/copy"))
    assert (now.state, now.action) == ("failed", "reset")


def test_a_whole_experiment_from_another_copy_goes_on_to_its_results():
    snap = moved_to(facts(EVERY, PREPARED | {"main": dict.fromkeys("abc", "COMPLETED")}), "main", "old/copy")
    assert situation(MAIN, snap)[1].key == "fetch" and workflow.moved(PREPARE, snap) == ""


def test_cancelled_tasks_are_not_failures():
    going = facts(EVERY, PREPARED | {"main": {"a": "COMPLETED", "b": "CANCELLED", "c": "RUNNING"}})
    assert situation(MAIN, going)[0]["run"] == "running" and workflow.overall(MAIN, going)[0] == "running"
    over = facts(EVERY, PREPARED | {"main": {"a": "COMPLETED", "b": "CANCELLED", "c": "COMPLETED"}})
    _, now = situation(MAIN, over)
    assert (now.key, now.action) == ("run", "retry") and "1 cancelada" in now.fact
    assert "1 cancelada" in workflow.overall(MAIN, over)[1] and "falharam" not in workflow.overall(MAIN, over)[1]


def test_results_made_with_other_profiles_are_not_taken_for_done():
    snap = facts(EVERY, committed=("later",))
    assert workflow.overall(LATER, snap)[1] == "já feita"
    snap = replace(snap, outdated={"later": "x.json was not made with the profile of today"})
    state, words, _ = workflow.overall(LATER, snap)
    assert state == "failed" and words == "rodar de novo"
    again = replace(facts(EVERY, {"later": {"z": "RUNNING"}}, committed=("later",)), outdated={"later": "x"})
    assert workflow.overall(LATER, again)[0] == "running"  # the new run is under way


def test_the_check_of_the_profiles_reads_the_files_again_when_they_change(tmp_path, monkeypatch):
    results, profiles = tmp_path / "results/thesis/later", tmp_path / workflow.parameter_decisions.PROFILES / "later"
    results.mkdir(parents=True)
    profiles.mkdir(parents=True)
    monkeypatch.setattr(workflow, "NN", tmp_path)
    monkeypatch.setattr(workflow, "_CHECKED", {})
    campaign = make("later", "z", results="results/thesis/later")
    config = '{"experiment": {"seed_rule": "mixed-v2", "run_tag": "%s"}, "training": {"epochs": %d}}'
    (profiles / "p.json").write_text(config % ("p", 5))
    (results / "e05_e05_p_rep0_summary.json").write_text('{"config": %s}' % (config % ("p_rep0", 5)))
    assert workflow.not_of_today(campaign) == ""
    (profiles / "p.json").write_text(config % ("p", 60))
    said = workflow.not_of_today(campaign)
    assert "training.epochs" in said and str(tmp_path) not in said
    assert workflow.not_of_today(make("other", "z", results="results/somewhere")) == ""


def test_an_old_answer_is_marked_until_the_new_run_ends(monkeypatch):
    monkeypatch.setattr(workflow.explain, "experiment", lambda *_: (("Pergunta", "?"), ("Resposta", "Não.")))
    snap = facts(EVERY, committed=("later",))
    assert workflow.about(LATER, snap)[1][0] == "Resposta"
    assert workflow.about(LATER, replace(snap, outdated={"later": "x"}))[1][0].startswith("Resposta da execução anterior")
    assert workflow.about(LATER, facts(EVERY, {"later": {"z": "RUNNING"}}, committed=("later",)))[1][0].startswith("Resposta da execução anterior")
    assert workflow.about(LATER, facts(EVERY, {"later": {"z": "COMPLETED"}}))[1][0] == "Resposta"


def _setup_here_tree(tmp_path, phase, units, monkeypatch):
    """Build a minimal results/thesis/<phase> + profiles tree under tmp_path and patch workflow.NN / _HERE."""
    import json
    results = tmp_path / "results/thesis" / phase
    done = results / ".done"
    profiles = tmp_path / workflow.parameter_decisions.PROFILES / phase
    done.mkdir(parents=True)
    profiles.mkdir(parents=True)
    monkeypatch.setattr(workflow, "NN", tmp_path)
    monkeypatch.setattr(workflow, "_HERE", {})
    tasks = []
    for unit, rev, dataset, write_summary in units:
        prof_name = unit.split(".rep")[0]
        prof = {"experiment": {"run_tag": prof_name, "repeats": 1}, "dataset": dataset}
        (profiles / f"{prof_name}.json").write_text(json.dumps(prof), encoding="utf-8")
        marker_rel = f"results/thesis/{phase}/.done/{unit}.done"
        (tmp_path / marker_rel).write_text(f"{rev} threads=1\n", encoding="utf-8")
        if write_summary:
            (results / f"e05_{prof_name}_rep0_summary.json").write_text("{}", encoding="utf-8")
        tasks.append(campaigns.Task(unit, (), {}, (marker_rel,)))
    return campaigns.Campaign(phase, phase.title(), "thesis", "s.sbatch", "thesis-run", f"results/thesis/{phase}",
                              tuple(tasks), after=("tables:x",))


def test_complete_here_one_revision(tmp_path, monkeypatch):
    camp = _setup_here_tree(tmp_path, "pflocal", [
        ("u1.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
        ("u2.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
    ], monkeypatch)
    assert workflow.revisions_here(camp) == 1
    snap = replace(facts((camp,), {"pflocal": {"u1.rep0": "COMPLETED"}}, fetched={"pflocal": {"at": 50, "jobs": ["pflocal-u1.rep0"]}},
                         history={"tables:x": {"ok": True, "at": 60}}), here={"pflocal": 1})
    path = {s.key: s for s in workflow.steps(camp, snap)}
    assert path["send"].state == "done" and path["run"].state == "done" and path["fetch"].state == "done"
    assert path["tables"].state == "done"
    assert all(s.action not in ("reset", "send_all") for s in path.values())
    assert workflow.overall(camp, snap) == ("done", "2 de 2 prontas", 1.0)


def test_complete_here_two_declared_revisions(tmp_path, monkeypatch):
    older, newer = workflow.unit_results.SPLIT_REVISIONS["pfskip"]
    camp = _setup_here_tree(tmp_path, "pfskip", [
        ("p_other.rep0", older, {"source": "coretto2017", "modality": "voice"}, True),
        ("p_bx.rep0", newer, {"source": "biomex2021", "modality": "voice"}, True),
    ], monkeypatch)
    assert workflow.revisions_here(camp) == 2
    snap = replace(facts((camp,), {"pfskip": {"p_bx.rep0": "COMPLETED"}}, fetched={"pfskip": {"at": 50, "jobs": ["pfskip-p_bx.rep0"]}},
                         history={"tables:x": {"ok": True, "at": 60}}), here={"pfskip": 2})
    path = {s.key: s for s in workflow.steps(camp, snap)}
    assert "outra. Isso foi de propósito" in path["run"].help
    assert workflow.overall(camp, snap) == ("done", "2 de 2 prontas", 1.0)


def test_marker_without_summary_is_not_complete_here(tmp_path, monkeypatch):
    camp = _setup_here_tree(tmp_path, "pflocal", [
        ("u1.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, False),
    ], monkeypatch)
    assert workflow.revisions_here(camp) == 0


def test_complete_here_blocked_by_running_task_or_unfetched_task(tmp_path, monkeypatch):
    camp = _setup_here_tree(tmp_path, "pflocal", [
        ("u1.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
    ], monkeypatch)
    running = replace(facts((camp,), {"pflocal": {"u1.rep0": "RUNNING"}}), here={"pflocal": 1})
    assert not workflow.complete_here(camp, running)
    assert workflow.overall(camp, running)[0] == "running"

    unfetched = replace(facts((camp,), {"pflocal": {"u1.rep0": "COMPLETED"}}), here={"pflocal": 1})
    assert not workflow.complete_here(camp, unfetched)
    assert workflow.overall(camp, unfetched)[1] == "falta: trazer"


def test_complete_here_still_respects_outdated_profiles_and_old_tables(tmp_path, monkeypatch):
    camp = _setup_here_tree(tmp_path, "pflocal", [
        ("u1.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
    ], monkeypatch)
    outdated = replace(facts((camp,), {"pflocal": {"u1.rep0": "COMPLETED"}}, fetched={"pflocal": {"at": 50, "jobs": ["pflocal-u1.rep0"]}},
                             history={"tables:x": {"ok": True, "at": 60}}),
                       here={"pflocal": 1}, outdated={"pflocal": "u1.json old"})
    assert workflow.overall(camp, outdated) == ("failed", "rodar de novo", None)

    old_tables = replace(facts((camp,), {"pflocal": {"u1.rep0": "COMPLETED"}}, fetched={"pflocal": {"at": 50, "jobs": ["pflocal-u1.rep0"]}},
                               history={"tables:x": {"ok": True, "at": 40}}),
                         here={"pflocal": 1})
    path = {s.key: s for s in workflow.steps(camp, old_tables)}
    assert path["run"].state == "done" and path["tables"].state == "ready"
    assert workflow.overall(camp, old_tables) == ("ready", "falta: tabelas", 1.0)


def test_results_here_do_not_hide_a_run_that_was_asked_for_or_that_failed(tmp_path, monkeypatch):
    camp = _setup_here_tree(tmp_path, "pflocal", [
        ("u1.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
        ("u2.rep0", "abc/123", {"source": "coretto2017", "modality": "voice"}, True),
    ], monkeypatch)
    # "Rodar de novo" in the guide takes the experiment out of `committed`, and nothing was sent yet: it can be sent.
    asked = replace(facts((camp,)), here={"pflocal": 1})
    assert not workflow.complete_here(camp, asked)
    assert {s.key: s for s in workflow.steps(camp, asked)}["send"].action == "send_all"
    # One task of the new run failed: the results of the run before do not make it ready.
    failed = replace(facts((camp,), {"pflocal": {"u1.rep0": "COMPLETED", "u2.rep0": "FAILED"}},
                           fetched={"pflocal": {"at": 50, "jobs": ["pflocal-u1.rep0"]}}), here={"pflocal": 1})
    assert not workflow.complete_here(camp, failed)
    assert workflow.overall(camp, failed)[0] == "failed"


def test_the_box_of_the_text_names_the_study_only_when_nothing_else_is_left(monkeypatch):
    """The numbers of the text read the experiments of both maps of the thesis."""
    monkeypatch.setattr(workflow.names_on_screen, "experiment", lambda k, kn: kn[k].label if k in kn else k)
    a = replace(make("a", "1", after=("thesis:numbers",)), track="dobra")
    b = replace(make("b", "1", after=("thesis:numbers",)), track="fixa")
    study = SimpleNamespace(decision="window", dependent="local study", state=next(iter(workflow.parameter_decisions.BLOCKING)))
    home = {"a": {"at": 1, "jobs": ["a-1"]}, "b": {"at": 1, "jobs": ["b-1"]}}
    both = replace(facts((a, b), {"a": {"1": "COMPLETED"}, "b": {"1": "COMPLETED"}}, fetched=home), chosen=(study,))
    assert workflow.text_waits(workflow.missing_in_text("dobra", both)) == "espera o estudo preliminar"
    running = replace(facts((a, b), {"a": {"1": "COMPLETED"}, "b": {"1": "RUNNING"}}, fetched=home), chosen=(study,))
    assert workflow.text_waits(workflow.missing_in_text("dobra", running)) == "falta 1"
    assert workflow.text_waits(workflow.missing_in_text("dobra", replace(both, outdated={"b": "old"}))) == "falta 1"
    assert workflow.text_waits([]) == "em dia"


def test_parameter_decision_six_states_with_invented_name(monkeypatch):
    """All six states of part-148/149 work for any Decision without hardcoding 'window'."""
    Decision = workflow.parameter_decisions.Decision
    State = workflow.parameter_decisions.State
    dec = Decision("decx", ("window_size",), (), measured_by="measx", first="calibx")
    monkeypatch.setattr(workflow.parameter_decisions, "DECISIONS", (*workflow.parameter_decisions.DECISIONS, dec))

    test_c = make("decx", "M64_fsdd_dobra2", "M64_eegmmidb_dobra2", track="preliminar")
    meas_c = make("measx", "M64_fsdd_dobra2", "M64_eegmmidb_dobra2", track="preliminar", after=("tables:x",))
    calib_c = make("calibx", "c1", track="preliminar")
    dep_c = make("depx", "d1", track="preliminar", after=("thesis:numbers",))
    rr_c = make("rrx", "r1", track="preliminar")
    all_c = (test_c, meas_c, calib_c, dep_c, rr_c)
    monkeypatch.setitem(workflow.FIRST, "calibx", ("a calibração inventada", "a calibração", "o valor"))

    gap_state = State("decx", "depx", "gap", 24, (), ("eegmmidb/fold1", "fsdd/fold1"))
    calib_rerun = State("decx", "calibx", "rerun", 2, ("eegmmidb/fold0: window_size 256, chosen 64",))
    rr_rerun = State("decx", "rrx", "rerun", 2, ("eegmmidb/fold0: window_size 256, chosen 64", "fsdd/fold0: window_size 256, chosen 128"))

    # 1. Before calibration: test failed, measured_by waiting (tables waiting), dep waiting, rr waiting & no "não precisa fazer nada"
    s1 = replace(facts(all_c, committed=("decx", "measx", "calibx", "depx", "rrx")), chosen=(gap_state, calib_rerun, rr_rerun))
    assert workflow.overall(test_c, s1)[:2] == ("failed", "faltam 2 de 24 dobras")
    assert workflow.next_step(workflow.steps(test_c, s1)).help.startswith("Refaça primeiro a calibração inventada. Depois, faça o teste")
    assert workflow.overall(meas_c, s1)[:2] == ("waiting", "faltam 2 de 24 dobras")
    assert {s.key: s for s in workflow.steps(meas_c, s1)}["tables"].state == "waiting"
    assert workflow.overall(dep_c, s1)[0] == "waiting"
    assert "Você não precisa fazer nada nesta caixa" in workflow.next_step(workflow.steps(dep_c, s1)).help
    rr_steps = {s.key: s for s in workflow.steps(rr_c, s1)}
    assert workflow.overall(rr_c, s1)[0] == "waiting" and "espera a" in workflow.overall(rr_c, s1)[1]
    assert "Você não precisa fazer nada" not in rr_steps["send"].help
    assert "Você não precisa fazer nada" not in rr_steps["fetch"].help
    # Tables of dep_c never say it waits for itself
    assert dep_c.label not in {s.key: s for s in workflow.steps(dep_c, s1)}["tables"].help

    # 2. After calibration, criterion unchanged (calib ok, gap remains)
    s2 = replace(s1, chosen=(gap_state, rr_rerun))
    assert "continuam valendo" in workflow.next_step(workflow.steps(test_c, s2)).help
    assert "critério mudar" not in workflow.next_step(workflow.steps(test_c, s2)).help
    assert workflow.overall(rr_c, s2)[:2] == ("failed", "rodar de novo")

    # 3. After calibration, criterion changed (test outdated)
    s3 = replace(s2, outdated={"decx": "old criterion"})
    assert workflow.overall(test_c, s3)[:2] == ("failed", "rodar de novo")

    # 4. Fold 1 added to tasks, not yet sent -> normal path (send ready)
    test_with_f1 = make("decx", "M64_fsdd_dobra2", "M64_fsdd_dobra1", "M64_eegmmidb_dobra1", track="preliminar")
    s4 = replace(facts((test_with_f1, meas_c, dep_c)), chosen=(gap_state,))
    assert workflow.overall(test_with_f1, s4)[0] == "ready"

    # 5. Fold 1 sent and running -> normal path (running)
    s5 = replace(facts((test_with_f1, meas_c, dep_c), {"decx": {"M64_fsdd_dobra2": "COMPLETED", "M64_fsdd_dobra1": "RUNNING", "M64_eegmmidb_dobra1": "PENDING"}}), chosen=(gap_state,))
    assert workflow.overall(test_with_f1, s5)[0] == "running"
    assert "ainda não terminaram na dobra 1" in workflow.next_step(workflow.steps(meas_c, replace(s5, committed=frozenset(("measx",))))).help
    assert "ainda não terminou na dobra 1" in workflow.next_step(workflow.steps(dep_c, replace(s5, committed=frozenset(("depx",))))).help

    # 5b. Fold 1 trained, and its error not measured yet: the work is the measure's, and the box of the trainings waits for it
    s5b = replace(facts((test_with_f1, meas_c, dep_c), committed=("decx", "measx")), chosen=(gap_state,))
    assert workflow.overall(test_with_f1, s5b)[:2] == ("waiting", "faltam 2 de 24 dobras")
    assert workflow.overall(meas_c, s5b)[:2] == ("failed", "faltam 2 de 24 dobras")

    # 6. Trained and measured, choice not yet recorded: no fold lacks a run
    meas_with_f1 = replace(meas_c, tasks=test_with_f1.tasks)
    s6 = replace(facts((test_with_f1, meas_with_f1, dep_c), committed=("decx", "measx")), chosen=(gap_state,))
    assert workflow.overall(meas_with_f1, s6)[:2] == ("failed", "falta registrar a escolha")
    assert workflow.overall(test_with_f1, s6)[:2] == ("waiting", "falta registrar a escolha")
    assert "ainda não foi gravada" in workflow.next_step(workflow.steps(meas_with_f1, s6)).help


def test_what_runs_again_comes_before_what_only_lacks_a_test():
    """An experiment may have old results for one decision and lack a fold of another: then its tasks did not "end well"."""
    State = workflow.parameter_decisions.State
    study = make("loso", "z", track="preliminar")
    gap, old = State("window", "loso", "gap", 24, (), ("fsdd/fold1",)), State("pfae", "loso", "rerun", 2, ("fsdd/fold0: extractor a, chosen b",))
    for chosen, more in (((gap, old), {}), ((gap,), {"outdated": {"loso": "O critério de parada mudou. Hoje ele é 0,1."}})):
        now = workflow.next_step(workflow.steps(study, replace(facts((study,), {}, committed=("loso",)), chosen=chosen, **more)))
        assert (now.state, now.fact) == ("failed", "rodar de novo") and "terminaram bem" not in now.help


def test_a_base_with_another_window_in_each_fold_is_not_summed_up_in_one_number():
    State = workflow.parameter_decisions.State
    differ = ("fsdd/fold0: window_size 256, chosen 64", "fsdd/fold1: window_size 256, chosen 128")
    assert workflow._with_window("a calibração", State("window", "x", "rerun", 2, differ)) == ""
    assert "64 amostras no FSDD" in workflow._with_window("a calibração", State("window", "x", "rerun", 2, differ[:1]))
