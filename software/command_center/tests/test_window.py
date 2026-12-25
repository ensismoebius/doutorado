"""The window, driven without a screen. Skipped where PySide6 is not installed (the CI)."""
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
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


def group(window, key):
    """The row of a group."""
    return next(window.commands.topLevelItem(i) for i in range(window.commands.topLevelItemCount())
                if window.commands.topLevelItem(i).text(0) == window.groups[key].label)


def test_a_group_box_ticks_every_command_in_it(window):
    window.untick()
    branch = group(window, "figures")
    branch.setCheckState(0, gui.CHECKED)
    assert window.ticked() == [f"figures:{t}" for t in window.groups["figures"].targets]
    window.boxes(branch)[0].setCheckState(0, gui.UNCHECKED)
    assert branch.checkState(0) == gui.Qt.CheckState.PartiallyChecked
    branch.setCheckState(0, gui.UNCHECKED)
    assert window.ticked() == []


def test_every_group_has_a_box_and_only_endless_commands_have_none(window):
    for key, content in window.groups.items():
        branch = group(window, key)
        assert branch.data(0, gui.Qt.ItemDataRole.CheckStateRole) is not None or all(t.endless for t in content.targets.values())
        assert len(window.boxes(branch)) == sum(not t.endless for t in content.targets.values())


def test_with_a_filter_the_group_box_ticks_only_what_is_in_view(window):
    window.untick()
    window.filter.setText("neurônio lif")
    group(window, "figures").setCheckState(0, gui.CHECKED)
    window.filter.setText("")
    assert set(window.ticked()) == {"figures:lif_implemented_figures", "figures:lif_spikes_figure"}
    window.untick()
    assert group(window, "figures").checkState(0) == gui.UNCHECKED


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


def test_the_box_leaves_the_grid_alone_and_comes_back(window, started, monkeypatch):
    monkeypatch.setattr(window.grid, "shown", lambda: None)
    window.commands.setCurrentItem(row(window, "thesis:pdf"))
    window.tabs.setCurrentWidget(window.grid)
    assert not window.panel.isVisibleTo(window)
    window.commands.itemClicked.emit(row(window, "thesis:pdf"), 0)
    assert window.panel.isVisibleTo(window)
    window.tabs.setCurrentIndex(0)


def drag(widget, start, end):
    """Hold the left button at start and let it go at end."""
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(widget, end)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)


def test_the_box_floats_moves_and_closes(window, started):
    window.resize(1280, 760)
    window.show()
    window.activateWindow()  # Esc only reaches the window in use
    assert QTest.qWaitForWindowActive(window)
    before = window.split.sizes()
    window.commands.setCurrentItem(row(window, "figures:lif_spikes_figure"))
    panel = window.panel
    assert panel.isVisible() and window.split.sizes() == before  # nothing gives way to it
    place = panel.pos()
    drag(panel, QPoint(40, 15), QPoint(140, 25))
    assert panel.pos() != place and panel.moved
    kept = panel.pos()
    size = panel.size()
    drag(panel, QPoint(size.width() - 4, size.height() - 4), QPoint(size.width() + 36, size.height() - 44))
    assert panel.width() == size.width() + 40 and panel.height() == size.height() - 40
    drag(panel, QPoint(40, 15), QPoint(5000, 5000))
    assert panel.parentWidget().rect().contains(panel.geometry())  # never lost outside the window
    panel.move(kept)
    window.commands.setCurrentItem(row(window, "thesis:pdf"))
    assert panel.pos() == kept  # it stays where it was put
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not panel.isVisible()
    window.commands.itemClicked.emit(row(window, "figures:lif_spikes_figure"), 0)
    panel.go.click()
    assert not panel.isVisible() and started  # the view is the output's
    window.hide()
