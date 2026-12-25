"""The window, driven without a screen. Skipped where PySide6 is not installed (the CI)."""
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gui


@pytest.fixture(scope="module")
def window():
    """One window, after it has read the repository."""
    app = gui.application()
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
            dialog = gui.ValuesDialog(window, f"{key}:{name}", target)
            assert dialog.changes() == {}
            dialog.deleteLater()
