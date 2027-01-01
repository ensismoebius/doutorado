"""The grid tab, worked as a person would, on a cluster that is not there. Skipped where PySide6 is not installed (the CI)."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
# The tests must not depend on the desktop they run on.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import flow_view
import grid
import grid_panel
import grid_remote
import gui
import workflow
from fake_slurm import FakeSlurm


def tasks(*names):
    """Tasks that say their own name to the job."""
    return tuple(campaigns.Task(n, ("--array=0-0",), {"UNIT": n}) for n in names)


def known():
    """A preparation and an experiment that needs it."""
    prep = campaigns.Campaign("prep", "Preparação", "fake", "job.sbatch", "thesis-run", "", tasks("p1"), track="dobra", tied=True)
    main = campaigns.Campaign("main", "Experimento", "fake", "job.sbatch", "thesis-run", "results/none", tasks("a", "b", "c"), ("a",),
                              track="dobra", needs=("prep",), after=("tables:x",))
    return {"prep": prep, "main": main}


@pytest.fixture
def tab(cluster, tmp_path, monkeypatch):
    """(the tab, the fake Slurm, press(button)); every question is answered yes."""
    slurm = cluster(FakeSlurm())
    app = gui.QApplication.instance() or gui.application()
    monkeypatch.setitem(campaigns.PROGRAMS, "fake", ("fake_folder", "built", "grid:install"))
    monkeypatch.setattr(campaigns.settings, "load", lambda *_: {"cluster": "gridunesp", "fake_folder": "work", "update_minutes": "2"})
    (tmp_path / "work/out/build/max-performance").mkdir(parents=True)
    monkeypatch.setattr(campaigns, "load", known)
    monkeypatch.setattr(grid, "call", lambda do, **r: json.loads(json.dumps(grid_remote.REQUESTS[do](json.loads(json.dumps(r))))))
    monkeypatch.setattr(grid, "FETCHED", tmp_path / "fetched.json")
    monkeypatch.setattr(workflow.engine, "HISTORY", tmp_path / "history.json")
    monkeypatch.setattr(workflow, "rebuilt", lambda *_: None)  # its command is not in the catalogue
    monkeypatch.setattr(workflow.parameter_decisions, "states", lambda: ())  # of the real results: seconds of reading that this tab does not show
    monkeypatch.setattr(grid_panel.SendDialog, "exec", lambda self: grid_panel.QDialog.DialogCode.Accepted)
    monkeypatch.setattr(grid_panel.QMessageBox, "question", lambda *_: grid_panel.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(grid_panel.shutil, "which", lambda _: None)
    panel = grid_panel.GridPanel()
    panel.resize(1000, 800)

    answers, asked, start = [], [], panel.worker.start
    panel.worker.start = lambda work: asked.append(1) or start(work)
    panel.worker.done.connect(lambda *_: answers.append(1))  # after the tab's own slot: the screen is up to date

    def wait():
        limit = time.time() + 10
        while len(answers) < len(asked) and time.time() < limit:
            app.processEvents()
        assert len(answers) == len(asked)

    def press(button):
        assert button.isEnabled(), button.text()
        button.click()
        wait()
    panel.shown()
    wait()
    yield panel, slurm, press
    panel.timer.stop()
    panel.deleteLater()


def install(tmp_path):
    """What a finished install leaves."""
    for path in ("work/SOURCE_REVISION", "work/out/build/max-performance/built"):
        (tmp_path / path).write_text("commit=abc\n")
        os.utime(tmp_path / path, (time.time() - 60,) * 2)


def send(*names):
    """Ask for tasks of the experiment (all without names), as grid.submit does."""
    grid_remote.submit({"campaign": "main", "folder": "work", "script": "job.sbatch", "job_name": "j",
                        "tasks": grid._tasks(known()["main"], list(names) or None)})


def end(slurm, state="COMPLETED"):
    """Every running job ends."""
    for job in slurm.jobs.values():
        if job["state"] == "RUNNING":
            job["state"] = state


def test_the_button_of_the_next_step_leads_from_nothing_to_the_tables(tab, tmp_path, monkeypatch):
    panel, slurm, press = tab
    go, update, asked = panel.next.button, panel.update_button, []
    panel.wanted.connect(asked.extend)
    press(go)
    assert asked == ["grid:install"]
    install(tmp_path)
    press(update)
    panel.choose("main")
    assert "Preparação" in go.text()
    press(go)
    assert panel.key == "prep"
    press(go)  # send the preparation
    assert "parou" in panel.state.text() and go.text() == "Retomar o envio"  # the sender is not running
    grid_remote.loop()
    end(slurm)
    press(update)
    panel.choose("main")
    press(go)  # the short trial
    grid_remote.loop()
    end(slurm, "TIMEOUT")
    press(update)
    assert "Reenviar" in go.text() and panel.map.boxes["main"].state == "failed"
    press(go)
    grid_remote.loop()
    end(slurm)
    press(update)
    press(go)  # the rest
    grid_remote.loop()
    press(update)
    assert not go.isVisibleTo(panel) and panel.bar.counts["rodando"] == 2
    end(slurm)
    press(update)
    monkeypatch.setattr(grid, "fetch", lambda c, show: grid.FETCHED.write_text(json.dumps(
        {c.key: {"at": 1, "jobs": [t["job"] for t in panel.sent().values()]}})))
    press(go)
    asked.clear()
    press(go)
    assert asked == ["tables:x"]
    assert [v["env"]["UNIT"] for v in slurm.jobs.values()] == ["p1", "a", "a", "b", "c"]


def test_pausing_cancelling_and_starting_over(tab, tmp_path):
    panel, slurm, press = tab
    install(tmp_path)
    send()
    press(panel.update_button)
    panel.choose("main")
    press(panel.buttons["pause"])
    grid_remote.loop()
    assert not slurm.jobs and panel.buttons["pause"].text() == "Continuar o envio"
    press(panel.buttons["pause"])
    grid_remote.loop()
    press(panel.update_button)
    panel.tree.topLevelItem(1).setSelected(True)
    press(panel.buttons["output"])
    assert "ainda não escreveu" in panel.output.toPlainText()
    press(panel.buttons["cancel"])
    assert [j["state"][:9] for j in slurm.jobs.values()] == ["RUNNING", "CANCELLED", "RUNNING"]
    assert not panel.buttons["reset"].isEnabled()
    panel.tree.clearSelection()
    press(panel.buttons["cancel"])
    press(panel.buttons["reset"])
    assert panel.sent() == {}


def test_the_list_can_show_one_kind_of_task(tab, tmp_path):
    panel, slurm, press = tab
    install(tmp_path)
    send("a", "b")
    grid_remote.loop()
    slurm.jobs["100"]["state"] = "FAILED"
    press(panel.update_button)
    panel.choose("main")
    panel.bar.buttons["com falha"].click()

    def shown():
        rows = [panel.tree.topLevelItem(i) for i in range(panel.tree.topLevelItemCount())]
        return [r.text(0) for r in rows if not r.isHidden()]
    assert shown() == ["a"]
    press(panel.update_button)  # an update keeps the filter
    assert shown() == ["a"]
    panel.bar.buttons["com falha"].click()
    assert shown() == ["a", "b", "c"]


def test_older_results_are_kept_under_another_name(tab, tmp_path, monkeypatch):
    panel, _, _ = tab
    folder, calls = campaigns.NN / "results/some_folder", []

    def fetch(campaign, _show):
        calls.append(campaign.key)
        if len(calls) == 1:
            raise grid.MixedResults(folder, ["x.csv"])
    monkeypatch.setattr(grid, "fetch", fetch)
    monkeypatch.setattr(grid, "set_aside", lambda f: calls.append(f.name) or f)
    install(tmp_path)
    panel.choose("main")
    panel.fetch()
    limit = time.time() + 10
    while (len(calls) < 3 or panel.worker.busy) and time.time() < limit:
        gui.QApplication.processEvents()
    assert calls == ["main", "some_folder", "main"]


def test_an_error_keeps_the_last_state_on_the_screen(tab, monkeypatch):
    panel, _, press = tab

    def broken(_known):
        raise grid.GridError("o grid não respondeu")
    monkeypatch.setattr(grid, "status", broken)
    press(panel.update_button)
    assert "não respondeu" in panel.state.text() and "mostra a situação" in panel.state.text()
    assert panel.update_button.isEnabled() and panel.map.boxes


def test_a_wrong_time_limit_cannot_be_sent(tab):
    panel, *_ = tab
    dialog = grid_panel.SendDialog(panel, known()["main"], 1, "x", {"short": "1-00:00:00", "gpu": "1-00:00:00"})
    assert dialog.partition.count() == 2 and dialog.partition.itemText(1) == "short (até 1 dia)"
    for text, good in (("", True), ("2-00:00:00", True), ("12:00:00", True), ("2 dias", False), ("2", False)):
        dialog.time.setText(text)
        assert dialog.go.isEnabled() == good, text
    dialog.time.setText("12:00:00")
    dialog.partition.setCurrentIndex(1)
    assert dialog.extra() == ["--partition=short", "--time=12:00:00"]


def test_long_titles_are_cut_at_a_word(tab):
    measure = flow_view.QFontMetrics(tab[0].font())
    lines = flow_view.two_lines("Escolha das redes de autenticação", measure, measure.horizontalAdvance("Escolha das"))
    assert lines[0] == "Escolha das" and lines[1].startswith("redes")


def test_the_order_is_shown_before_it_changes(tab, tmp_path, monkeypatch):
    panel, slurm, press = tab
    install(tmp_path)
    send("b")
    grid_remote.submit({"campaign": "prep", "folder": "work", "script": "job.sbatch", "job_name": "j", "tasks": grid._tasks(known()["prep"], None)})
    texts = []
    monkeypatch.setattr(grid_panel.QMessageBox, "question", lambda *a: texts.append(a[2]) or grid_panel.QMessageBox.StandardButton.Yes)
    press(panel.update_button)
    panel.choose("main")
    assert not panel.buttons["first"].isEnabled()  # it is the first already
    panel.choose("prep")
    press(panel.buttons["first"])
    now, then = texts[0].split("Ordem depois")
    assert now.index("Experimento") < now.index("Preparação") and then.index("Preparação") < then.index("Experimento")
    grid_remote.loop()
    assert [v["env"]["UNIT"] for v in slurm.jobs.values()] == ["p1", "b"]


def test_a_refused_login_leads_to_the_settings_and_is_not_tried_again_by_itself(tab, monkeypatch):
    panel, _, press = tab
    opened, working = [], grid.status
    panel.access.connect(lambda: opened.append(1))

    def refused(_known):
        raise grid.LoginError("o grid recusou o usuário ou a senha")
    monkeypatch.setattr(grid, "status", refused)
    press(panel.update_button)
    assert not panel.timer.isActive() and "Configurações" in panel.next.button.text()
    press(panel.next.button)
    assert opened == [1]
    monkeypatch.setattr(grid, "status", working)
    press(panel.update_button)
    assert not panel.shut_out and panel.next.button.text() == "Instalar…"


def test_a_click_explains_and_only_a_click(tab, tmp_path, monkeypatch):
    """The window is told what to explain for the clicked experiment or step, and to close it when the choice changes by itself."""
    panel, _, press = tab
    monkeypatch.setitem(grid_panel.explain.EXPERIMENTS, "main", (("Pergunta", "Funciona?"),))
    said = []
    panel.explained.connect(lambda title, text: said.append((title, text)))
    install(tmp_path)
    press(panel.update_button)
    assert not said

    panel.map.boxes["main"].click()
    assert said[-1][0] == "Experimento" and "Funciona?" in said[-1][1] and "3 tarefas" in said[-1][1] and panel.key == "main"
    panel.strip.boxes["send"].click()
    assert "Enviar" in said[-1][0] and "servidor do grid" in said[-1][1] and panel.step == "send"
    count = len(said)
    press(panel.update_button)
    assert len(said) == count  # an update neither opens nor closes it
    panel.strip.boxes["prepare"].click()
    panel.next.button.click()  # "Ir para Preparação"
    assert panel.key == "prep" and said[-1] == ("", "")
    panel.map.boxes["@work"].click()
    assert "Instalar" in said[-1][0]
    here = panel.key
    panel.map.boxes[workflow.TEXT_BOX].click()
    assert said[-1][0] == "Texto da tese" and "Experimento" in said[-1][1] and panel.key == here
    assert not panel.map.boxes[workflow.TEXT_BOX].isChecked()


def pick(panel, name):
    """Select a task and double-click it."""
    panel.tree.clearSelection()
    row = next(panel.tree.topLevelItem(i) for i in range(panel.tree.topLevelItemCount()) if panel.tree.topLevelItem(i).text(0) == name)
    row.setSelected(True)
    panel.tree.itemDoubleClicked.emit(row, 0)


def test_reading_an_output_says_so_at_once_and_waits_for_its_turn(tab, tmp_path, monkeypatch):
    panel, _, press = tab
    install(tmp_path)
    grid_remote.submit({"campaign": "prep", "folder": "work", "script": "job.sbatch", "job_name": "thesis-run",
                        "tasks": [{"name": "p1", "args": ["--array=0-0"], "env": {}}]})
    grid_remote.loop()
    press(panel.update_button)
    panel.show()
    panel.choose("prep")
    call, asked = grid.call, []
    monkeypatch.setattr(grid, "call", lambda do, **r: asked.append(do) or ({"text": "epoch 1"} if do == "log" else call(do, **r)))

    def settle():
        limit = time.time() + 10
        while (panel.worker.busy or panel.reading or panel.next_reading) and time.time() < limit:
            gui.QApplication.processEvents()

    pick(panel, "p1")
    assert "Buscando a saída de p1" in panel.output_title.text() and panel.output_moving.isVisible() and panel.moving.isVisible()
    settle()
    assert panel.output.toPlainText() == "epoch 1" and panel.output_title.text() == "Saída de p1" and not panel.output_moving.isVisible()
    assert asked == ["log"]  # it does not wait for a whole look at the grid

    panel.update_button.click()  # busy with something else: the double click is kept, not lost
    pick(panel, "p1")
    assert "esperando" in panel.output_title.text() and panel.output.toPlainText() == ""
    settle()
    assert panel.output.toPlainText() == "epoch 1" and not panel.moving.isVisible()

    monkeypatch.setattr(grid, "call", lambda *_, **__: (_ for _ in ()).throw(grid.GridError("sem rede")))
    pick(panel, "p1")
    settle()
    assert "Não consegui" in panel.output_title.text() and "sem rede" in panel.output.toPlainText()


@pytest.mark.parametrize("size", [(1900, 1200), (1250, 640), (1250, 560), (900, 400)])
def test_nothing_overlaps_whatever_the_window(tab, tmp_path, size):
    """A tiling desktop gives the window the size it wants: the boxes get lower, then the tab scrolls, and nothing is squeezed."""
    panel, _, press = tab
    install(tmp_path)
    press(panel.update_button)
    panel.show()
    panel.resize(*size)
    for key in ("main", "prep"):
        panel.choose(key)
        gui.QApplication.processEvents()
        parts = [panel.room, panel.tracks, panel.map, panel.legend, panel.title, panel.strip, panel.next, panel.bar, panel.tree, panel.buttons["output"]]
        if panel.bar.geometry().left() > panel.next.geometry().right():
            parts.remove(panel.bar)  # beside the box, not under it
        places = [(p.mapTo(panel.content, p.rect().topLeft()).y(), p.height(), p) for p in parts if p.isVisible()]
        for (top, height, part), (below, _, _) in zip(places, places[1:], strict=False):
            assert top + height <= below, part
        for part in (*panel.map.boxes.values(), *panel.strip.boxes.values()):
            assert part.parentWidget().rect().contains(part.geometry())
        assert panel.content.height() == max(panel.scroll.viewport().height(), panel.content.minimumHeight())  # no scrolling without need


def test_the_line_at_the_top_agrees_with_the_steps(tab):
    """It once said that nothing was waiting while an experiment had its sending paused or refused."""
    panel, _, _ = tab

    def said(loop=True, **campaign):
        panel.answer = {"loop": loop, "campaigns": {"main": {"tasks": {"a": {"state": "WAITING"}}, "paused": False, "error": "", "watched": False} | campaign}}
        return panel.sender_text()
    assert "1 tarefa está esperando vaga" in said() and "parou" in said(loop=False)
    assert "pausou" in said(paused=True) and "Nenhuma tarefa está esperando" not in said(paused=True, loop=False)
    assert "recusou" in said(paused=True, error="invalid partition")
    assert "Nenhuma tarefa está esperando" in said(tasks={"a": {"state": "RUNNING"}}) and "envia essa tarefa" not in said()
    assert "envia essa tarefa de novo" in said(watched=True)


def test_a_fact_that_does_not_fit_loses_its_last_word_before_it_is_cut():
    measure = flow_view.QFontMetrics(flow_view.QFont())
    for text, kept in (("10 de 33 prontas", "10 de 33"), ("desde 16/12 09:34", "desde 16/12")):
        assert flow_view.short(text, measure, measure.horizontalAdvance(text) + 20) == text
        assert flow_view.short(text, measure, measure.horizontalAdvance(kept) + 4) == kept


def line(panel, name):
    """The row of a task in the list."""
    return next(row for i in range(panel.tree.topLevelItemCount()) if (row := panel.tree.topLevelItem(i)).text(0) == name)


def test_results_already_here_are_ready_and_cannot_be_sent_again(tab, tmp_path, monkeypatch):
    panel, slurm, press = tab
    install(tmp_path)
    send("a")
    grid_remote.loop()
    end(slurm)
    press(panel.update_button)
    panel.choose("main")
    monkeypatch.setattr(workflow, "complete_here", lambda campaign, _snap: campaign.key == "main")
    panel.snap.here["main"] = 1
    panel.refresh()

    assert panel.bar.counts["prontas"] == 3 and panel.bar.counts["não enviadas"] == 0
    local = line(panel, "b")
    assert local.text(1) == "pronta"
    assert local.text(5) == "rodou em outra pasta do grid; o resultado está neste computador"
    assert not panel.buttons["some"].isEnabled() and not panel.buttons["reset"].isEnabled()
    assert "resultados já estão neste computador" in panel.buttons["reset"].toolTip()

    panel.choose("prep")
    assert panel.bar.counts["não enviadas"] == 1
    monkeypatch.setattr(workflow, "steps", lambda *_: (workflow.Step("run", "Rodar", "failed", "rodar de novo", ""),))
    assert not panel.results_here(panel.campaigns["main"])


def test_a_running_task_shows_how_far_it_is(tab, tmp_path):
    """The count comes from the job's output on the grid and reaches the bar."""
    panel, slurm, press = tab
    install(tmp_path)
    send("a", "b")
    grid_remote.loop()
    press(panel.update_button)
    panel.choose("main")
    row = line(panel, "a")
    assert row.text(1) == "rodando" and row.text(3) == "ainda sem previsão" and row.data(3, grid_panel.ROLE) is None
    job = row.text(4)
    slurm.jobs[job]["start"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 600))
    (tmp_path / f"work/thesis_run_{job}_0.out").write_text(time.strftime("[progress] %Y-%m-%d %H:%M:%S 2/5\n"))
    press(panel.update_button)
    row = line(panel, "a")
    assert row.text(3).startswith("40%, fim por volta de") and row.data(3, grid_panel.ROLE) == pytest.approx(0.4)
    assert "2 de 5 partes" in row.toolTip(3) and panel.bar.ends.text().startswith("fim de 1 das 2 rodando: ") and "1 das 2" in panel.bar.ends.toolTip()
    assert line(panel, "b").text(3) == "ainda sem previsão"


EVERY_KIND = (["COMPLETED", "RUNNING", "PENDING", "WAITING", "CANCELLED", "FAILED", None], "fim de 1 das 2 rodando: talvez 29/12 às 00:10")


@pytest.mark.parametrize("width, together", [(1900, True), (1250, False)])
def test_the_bar_goes_beside_the_box_when_there_is_room(tab, tmp_path, width, together):
    """Height is what the tab has least of. With every kind of task at once a common screen has no room for both on one line."""
    panel, _, press = tab
    install(tmp_path)
    press(panel.update_button)
    panel.choose("main")
    panel.bar.draw(*EVERY_KIND)
    panel.show()
    for size in (width, 1250 + 1900 - width, width):  # and it comes back after another width
        panel.resize(size, 900)
        gui.QApplication.processEvents()
    assert (panel.bar.geometry().left() > panel.next.geometry().right()) == together
    assert panel.content.width() == panel.scroll.viewport().width()  # nothing to scroll sideways


@pytest.mark.parametrize("width, lines", [(1200, 1), (720, 2)])
def test_the_bar_is_never_cut(width, lines):
    """Buttons, bar and end take two lines when one is too short."""
    app = gui.QApplication.instance() or gui.application()
    bar = grid_panel.flow_view.TaskBar()
    bar.draw(*EVERY_KIND)
    bar.show()
    bar.resize(width, 80)
    app.processEvents()
    parts = [*bar.buttons.values(), bar.shares, bar.ends]
    assert all(p.isVisible() and bar.rect().contains(p.geometry()) for p in parts)
    assert (bar.shares.y() > bar.buttons["prontas"].geometry().bottom()) == (lines == 2)
    assert bar.shares.width() >= bar.shares.LEAST and bar.ends.width() >= bar.ends.sizeHint().width()
