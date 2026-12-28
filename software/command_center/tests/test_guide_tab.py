"""The guide's tab, driven without a screen: the choice, a step's commands one after the other, a failure, and the grid."""
import os
import time
import types

import pytest

pytest.importorskip("PySide6")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QObject, QUrl, Signal  # noqa: E402

import campaigns  # noqa: E402
import grid_panel  # noqa: E402
import gui  # noqa: E402
import guide  # noqa: E402
import guide_panel  # noqa: E402
import guide_state  # noqa: E402

KNOWN = campaigns.load()


class Grid(QObject):
    """The part of the grid's tab that the guide uses."""

    moved = Signal()

    def __init__(self):
        super().__init__()
        self.snap, self.shut_out, self.did = None, False, []
        self.worker, self.state = types.SimpleNamespace(busy=False), types.SimpleNamespace(text=lambda: "Consultando o grid…")

    def update_status(self):
        self.did.append("ask")

    def choose(self, key):
        self.did.append(key)

    def choose_step(self, key):
        self.did.append(key)

    def act(self):
        self.did.append("act")


@pytest.fixture
def tab(tmp_path, monkeypatch):
    """(the tab, its commands, wait()) with a state and a history of its own; every question is answered yes."""
    app = gui.QApplication.instance() or gui.application()
    history = {}
    monkeypatch.setattr(guide_state, "FILE", tmp_path / "guide.json")
    monkeypatch.setattr(guide.engine, "read_history", lambda: history)
    monkeypatch.setattr(guide, "programs", lambda: {"ok": True, "items": [{"key": "git", "label": "Git", "why": "x", "essential": True, "ok": True, "found": "", "fix": ""}]})
    monkeypatch.setattr(campaigns, "load", lambda: KNOWN)
    monkeypatch.setattr(guide_panel.settings, "login_problem", lambda: "falta o usuário")
    monkeypatch.setattr(guide_panel.QMessageBox, "question", lambda *_: guide_panel.QMessageBox.StandardButton.Yes)
    panel, asked = guide_panel.GuidePanel(Grid()), []
    panel.run.connect(lambda name, arguments: asked.append((name, arguments)))
    panel.history = history

    def wait():
        limit = time.time() + 20
        app.processEvents()
        while panel.worker.busy and time.time() < limit:
            app.processEvents()
            time.sleep(0.01)
        # Flush queued worker completion signals that arrive right as busy drops.
        for _ in range(5):
            app.processEvents()
            time.sleep(0.005)
    yield panel, asked, wait
    panel.deleteLater()


def test_the_first_screen_asks_what_to_do_and_the_answer_is_kept(tab):
    panel, _, wait = tab
    panel.refresh()
    assert panel.pages.currentIndex() == 0 and set(panel.choices) == {"stored", "scratch"}
    panel.choices["stored"].click()
    wait()
    assert panel.pages.currentIndex() == 1 and guide_state.load()["way"] == "stored" and panel.looks
    panel.open("read")
    again = guide_panel.GuidePanel(Grid())  # the window is opened another day
    again.refresh()
    limit = time.time() + 20
    while not again.looks and time.time() < limit:
        gui.QApplication.instance().processEvents()
    assert again.key == "read"


def test_the_commands_of_a_step_run_one_after_the_other_and_stop_at_a_failure(tab):
    panel, asked, wait = tab
    panel.choose_way("stored")
    wait()
    panel.open("tests")
    assert panel.go.text() == "Rodar"
    panel.go.click()
    assert asked == [("code:all", [])] and guide_state.load()["running"]["command"] == "code:all" and not panel.go.isVisibleTo(panel)
    panel.take_line("[10/200] Building")
    assert "Building" in panel.note.text()
    panel.history["code:all"] = {"ok": True, "at": time.time() + 1}
    panel.command_ended("code:all", 0)
    assert asked[-1][0] == "code:test"
    panel.history["code:test"] = {"ok": False, "at": time.time() + 1}
    panel.command_ended("code:test", 1)
    wait()
    limit = time.time() + 20
    while (panel.one().state != "failed" or panel.go.text() != "Continuar") and time.time() < limit:
        gui.QApplication.instance().processEvents()
        time.sleep(0.01)
    assert len(asked) == 2 and guide_state.load()["running"] is None and panel.one().state == "failed" and panel.go.text() == "Continuar"
    panel.go.click()
    assert asked[-1][0] == "code:test"  # what was ready is not repeated


def test_a_question_without_a_good_answer_starts_nothing(tab, tmp_path, monkeypatch):
    panel, asked, wait = tab
    monkeypatch.setattr(guide_panel.settings, "DATABASES", tmp_path / "bases")
    panel.choose_way("stored")
    wait()
    panel.open("coretto")
    panel.go.click()
    assert not asked and "Falta dizer" in panel.note.text()
    (tmp_path / "mat/S01").mkdir(parents=True)
    (tmp_path / "mat/S01/S01_EEG.mat").touch()
    panel.fields["coretto_folder"].setText(str(tmp_path / "mat"))
    assert guide_state.load()["answers"]["coretto_folder"] == str(tmp_path / "mat")
    panel.go.click()
    assert asked == [("other_data:import_mat_dataset_to_sqlite", ["--set", f"args={tmp_path / 'mat'} {tmp_path / 'bases'}/database.sqlite"])]


def test_the_results_can_be_opened_and_the_author_result_used(tab):
    panel, _, wait = tab
    panel.choose_way("scratch")
    wait()
    panel.open("read")
    assert "Onde estão os resultados" in panel.text.toHtml() and "perfold_auth.csv" in panel.text.toPlainText()
    shown = []
    panel.show_file.connect(shown.append)
    path = guide.NN / "results/thesis/base_facts.csv"
    panel.clicked(QUrl(f"show:{path}"))
    assert shown == [path]
    panel.open("exp:phase00")
    panel.committed = frozenset(KNOWN)
    panel.draw_actions()
    assert panel.leave.text() == "Usar o resultado do autor"
    panel.leave.click()
    wait()
    assert "exp:phase00" in guide_state.load()["kept"] and panel.one().state == "before" and panel.leave.text() == "Desfazer a escolha"


def test_an_experiment_is_moved_on_by_the_grid_tab(tab, monkeypatch):
    panel, _, wait = tab
    panel.choose_way("scratch")
    wait()
    panel.open("exp:warm")
    panel.looks = [guide.replace(k, state="ready") if k.step.key == "exp:warm" else k for k in panel.looks]
    panel.act()
    assert panel.grid.did[-1] == "ask"
    step = guide.workflow.Step("send", "Enviar", "ready", "11 tarefas", "", "send_all", "Enviar…")
    monkeypatch.setattr(panel, "grid_step", lambda _: step)
    panel.act()
    assert panel.grid.did[-3:] == ["warm", "send", "act"]
    monkeypatch.setattr(panel, "grid_step", lambda _: guide.replace(step, action="go:phase00"))
    panel.act()
    assert panel.key == "exp:phase00"


def test_the_grid_tab_has_what_the_guide_uses():
    for name in ("moved", "update_status", "choose", "choose_step", "act"):
        assert hasattr(grid_panel.GridPanel, name)
