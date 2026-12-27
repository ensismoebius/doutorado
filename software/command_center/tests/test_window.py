"""The window, driven without a screen. Skipped where PySide6 is not installed (the CI)."""
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
# The tests must not depend on the desktop they run on.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import gui  # noqa: E402


@pytest.fixture(scope="module")
def window():
    """One window, after it has read the repository."""
    app = gui.QApplication.instance() or gui.application()
    window = gui.Window()
    limit = time.time() + 30
    while not window.groups and time.time() < limit:
        app.processEvents()
        time.sleep(0.01)
    assert window.groups
    yield window
    window.close()


def category(window, name):
    """The row of the category a command is in."""
    return next(leaf.parent() for leaf in window.leaves() if leaf.data(0, gui.ROLE) == name)


FIGURE = "figures:lif_spikes_figure"


def test_a_group_box_ticks_every_command_in_it(window):
    window.untick()
    branch = category(window, FIGURE)
    branch.setCheckState(0, gui.CHECKED)
    assert FIGURE in window.ticked() and window.ticked() == [branch.child(i).data(0, gui.ROLE) for i in range(branch.childCount())]
    window.boxes(branch)[0].setCheckState(0, gui.UNCHECKED)
    assert branch.checkState(0) == gui.Qt.CheckState.PartiallyChecked
    branch.setCheckState(0, gui.UNCHECKED)
    assert window.ticked() == []


def test_every_command_is_in_the_list_once_and_only_endless_ones_have_no_box(window):
    rows = [leaf.data(0, gui.ROLE) for leaf in window.leaves()]
    assert sorted(rows) == sorted(f"{g}:{t}" for g, content in window.groups.items() for t in content.targets)
    boxed = {row.data(0, gui.ROLE) for i in range(window.commands.topLevelItemCount()) for row in window.boxes(window.commands.topLevelItem(i))}
    assert {name for name in rows if name not in boxed} == {name for name in rows if window.target(name).endless}


def test_the_search_reads_the_descriptions_too(window):
    window.filter.setText("rouquidão")
    shown = {leaf.data(0, gui.ROLE) for leaf in window.leaves() if not leaf.isHidden()}
    window.filter.setText("")
    assert shown == {"other_data:world_voicing"}


def test_a_click_on_a_category_says_what_it_is_for(window):
    branch = category(window, "bases:coretto")
    window.about_category(branch)
    assert "Bases de dados" in window.description.title.text() and "Baixar" in window.description.about.text()
    window.about_category(branch.child(0))
    assert window.description.isHidden()


def test_with_a_filter_the_group_box_ticks_only_what_is_in_view(window):
    window.untick()
    window.filter.setText("corrente ruidosa")
    category(window, FIGURE).setCheckState(0, gui.CHECKED)
    window.filter.setText("")
    assert set(window.ticked()) == {FIGURE}
    window.untick()
    assert category(window, FIGURE).checkState(0) == gui.UNCHECKED


def test_the_form_opens_for_every_command(window):
    for key, content in window.groups.items():
        for name, target in content.targets.items():
            form = gui.ValuesForm(f"{key}:{name}", target, narrow=True)
            assert form.changes() == {} and not form.touched()
            form.deleteLater()


def row(window, name):
    """The row of a command."""
    return next(leaf for leaf in window.leaves() if leaf.data(0, gui.ROLE) == name)


def field(window, name):
    """The field of a parameter in the box."""
    return next(f for _, p, f in window.panel.form.fields if p.name == name)


@pytest.fixture
def started(window, monkeypatch, tmp_path):
    """The commands that would have run, with their arguments."""
    ran = []
    monkeypatch.setattr(gui.valid, "FILE", tmp_path / "valid.json")
    monkeypatch.setattr(window, "enqueue", lambda name, arguments: ran.append((name, arguments)))
    yield ran
    window.panel.kept.clear()
    window.untick()


def test_choosing_a_command_opens_its_values_and_they_are_kept(window, started):
    lif = "figures:lif_spikes_figure"
    window.commands.setCurrentItem(row(window, lif))
    assert window.panel.isVisibleTo(window) and window.panel.form.name == lif
    field(window, "SEED").setText("3")
    assert "✎" in row(window, lif).text(0) and window.panel.original.isEnabled()
    window.commands.setCurrentItem(row(window, "thesis:pdf"))
    assert window.panel.form.name == "thesis:pdf"
    window.commands.setCurrentItem(row(window, lif))
    assert field(window, "SEED").text() == "3"
    window.panel.go.click()
    row(window, lif).setCheckState(0, gui.CHECKED)
    window.run_ticked()  # the ticked run uses what was typed too
    assert len(started) == 2 and all(name == lif and "SEED" in " ".join(arguments) for name, arguments in started)
    window.panel.original.click()
    assert "✎" not in row(window, lif).text(0) and field(window, "SEED").text() != "3"
    window.panel.go.click()
    assert started[-1] == (lif, [])


def test_a_value_that_cannot_run_blocks_the_button(window, started):
    window.commands.setCurrentItem(row(window, "figures:lif_spikes_figure"))
    field(window, "SEED").setText("três")
    assert not window.panel.go.isEnabled()
    window.commands.itemDoubleClicked.emit(row(window, "figures:lif_spikes_figure"), 0)
    assert started == []


def test_the_panel_opens_under_the_list_and_closes(window, started):
    window.resize(1280, 760)
    window.show()
    window.activateWindow()  # Esc only reaches the window in use
    assert QTest.qWaitForWindowActive(window)
    before = window.split.sizes()
    window.commands.setCurrentItem(row(window, "figures:lif_spikes_figure"))
    panel = window.panel
    QTest.qWait(gui.QApplication.doubleClickInterval() + 100)  # it waits when it would open under the pointer
    assert panel.isVisible() and window.split.sizes() == before  # the views on the right keep their width
    bottom = window.commands.mapTo(window, window.commands.rect().bottomLeft()).y()
    assert bottom <= panel.mapTo(window, panel.rect().topLeft()).y() and window.commands.height() > 80
    seen = window.commands.visualItemRect(window.commands.currentItem())
    assert window.commands.viewport().rect().contains(seen)  # the chosen command stays in sight
    height = panel.height()
    window.commands.setCurrentItem(row(window, "thesis:pdf"))
    QTest.qWait(20)
    assert panel.height() == height  # the list does not move from one command to the next, so a double click hits
    panel.go.click()
    assert started and panel.isVisible()  # ready for another run
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not panel.isVisible()
    window.commands.itemClicked.emit(row(window, "thesis:pdf"), 0)
    assert panel.isVisible()
    window.hide()


def test_a_double_click_on_a_low_row_is_not_covered_by_the_panel(window, started):
    window.resize(1280, 760)
    window.show()
    window.commands.scrollToTop()
    view = window.commands.viewport()
    low = window.commands.itemAt(QPoint(200, view.height() - 12))
    while low is not None and not low.data(0, gui.ROLE):
        low = window.commands.itemAbove(low)
    window.panel.hide()
    where = window.commands.visualItemRect(low).center()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, where)
    assert window.commands.currentItem() is low and window.commands.itemAt(where) is low  # still under the pointer
    window.hide()


def test_the_description_shares_the_column_of_the_commands(window, monkeypatch):
    monkeypatch.setattr(window.grid, "shown", lambda: None)
    window.resize(1280, 760)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    window.tabs.setCurrentWidget(window.grid)
    box = window.description
    assert not box.isVisible()
    window.grid.explained.emit("Etapa: Rodar", "<p>O grid fazendo as contas.</p>" * 40)
    QTest.qWait(20)
    assert box.isVisible() and window.commands.isVisible() and window.commands.height() > 80
    assert window.commands.mapTo(window, window.commands.rect().bottomLeft()).y() <= box.mapTo(window, box.rect().topLeft()).y()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not box.isVisible()
    window.grid.explained.emit("Etapa: Rodar", "x")
    window.tabs.setCurrentIndex(0)  # it is about the grid tab
    assert not box.isVisible()
    window.hide()


def test_one_panel_at_a_time_and_the_height_the_author_gave(window, monkeypatch):
    monkeypatch.setattr(window.grid, "shown", lambda: None)
    window.resize(1280, 760)
    window.show()
    window.tabs.setCurrentWidget(window.grid)
    window.commands.setCurrentItem(row(window, "thesis:pdf"))
    window.open_panel()
    window.grid.explained.emit("Etapa: Rodar", "x")
    assert window.description.isVisible() and not window.panel.isVisible()
    window.commands.itemClicked.emit(row(window, "thesis:pdf"), 0)
    window.open_panel()
    assert window.panel.isVisible() and not window.description.isVisible()
    window.column.chosen = 250
    window.grid.explained.emit("Etapa: Rodar", "x")
    QTest.qWait(20)
    assert abs(window.description.height() - 250) <= 3
    window.column.chosen = None
    window.tabs.setCurrentIndex(0)
    window.hide()


def run_to_the_end(window, *commands):
    """Queue commands and wait for the last one."""
    for name, arguments in commands:
        window.enqueue(name, arguments)
    assert ("se um falhar, os outros rodam" in window.status.text()) == (len(commands) > 1)
    assert not window.progress.isHidden()
    limit = time.time() + 60
    while window.runner.running() and time.time() < limit:
        gui.QApplication.processEvents()
        time.sleep(0.01)


def test_a_failure_is_told_at_the_end_wherever_it_was_in_the_queue(window, tmp_path, monkeypatch):
    """`empty` used to be told before the last command was counted: the window said "Concluído" after a failure."""
    monkeypatch.setattr(gui, "SEEN", tmp_path / "seen.json")
    refused = (FIGURE, ["--set", "no_such_value=1"])  # engine.py refuses it before anything runs or is recorded
    run_to_the_end(window, refused)
    assert (window.finished, window.failed) == (1, 1) and window.status.text().startswith("O comando falhou")
    run_to_the_end(window, refused, refused)
    assert window.status.text().startswith("Falhou: ") and "(2 de 2)" in window.status.text()
    assert "nenhum destes comandos pede no_such_value" in window.log.toPlainText()


def test_the_trial_box_stays_beside_the_button_only_where_it_can_protect(window):
    window.commands.setCurrentItem(row(window, FIGURE))
    window.describe()
    assert window.panel.form.trial.parent() is window.panel and not window.panel.form.trial.isHidden()
    window.panel.form.trial.setChecked(True)
    assert "--trial" in window.panel.form.arguments()
    window.panel.put_back()
    unprotected = next(leaf for leaf in window.leaves() if not window.target(leaf.data(0, gui.ROLE)).makes)
    window.commands.setCurrentItem(unprotected)
    window.describe()
    assert window.panel.form.trial.isHidden()


def test_the_end_points_to_the_files_only_when_there_are_some(window, monkeypatch):
    window.finished, window.failed, window.stopped, window.began = 1, 0, 0, 100
    for run, place in (({"at": 101, "files": ["a.pdf"]}, "Arquivos"), ({"at": 101, "files": []}, "Execução"), ({"at": 99, "files": ["old.pdf"]}, "Execução")):
        monkeypatch.setattr(gui.engine, "read_history", lambda run=run: {"x:y": {"ok": True, "seconds": 1, **run}})
        window.queue_empty()
        assert window.status.text().endswith(f"está na aba {place}.")


def test_putting_the_values_back_says_what_went_back(window):
    window.commands.setCurrentItem(row(window, FIGURE))
    window.describe()
    _, parameter, field = next(x for x in window.panel.form.fields if isinstance(x[2], gui.QLineEdit))
    field.setText("3")
    window.panel.put_back()
    assert window.status.text() == f"Voltou ao original: {parameter.name}. Os arquivos já gerados não mudaram."
