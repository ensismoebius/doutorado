"""What the tests share: grid_remote.py on a cluster that is not there, and a copy of the parameter file."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grid_remote
import parameter_file
import settings
import valid


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """grid_remote.py with its files in a temporary folder and no real Slurm."""
    (tmp_path / "work").mkdir()
    (tmp_path / "work/job.sbatch").write_text("#SBATCH --output=logs/%A.out\n#SBATCH --signal=B:USR1@900\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("RESUME", "1")
    monkeypatch.setattr(grid_remote, "ROOT", str(tmp_path / "state"))
    monkeypatch.setattr(grid_remote, "start_loop", lambda: None)
    monkeypatch.setattr(grid_remote.time, "sleep", lambda s: None)
    monkeypatch.setattr(grid_remote, "alive", lambda: [])  # the loop ends when everything is in, without waiting for the jobs
    (tmp_path / "state").mkdir()

    def install(slurm):
        monkeypatch.setattr(grid_remote, "run", slurm)
        return slurm
    return install


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of the parameter file, in the place of the real one; the version of the repository is what the file has now."""
    path = tmp_path / "thesis_parameters.toml"
    shutil.copy(parameter_file.FILE, path)
    now = parameter_file.read()
    monkeypatch.setattr(parameter_file, "FILE", path)
    monkeypatch.setattr(parameter_file, "committed", lambda: dict(now))
    return path


@pytest.fixture(autouse=True)
def records_of_their_own(tmp_path, monkeypatch):
    """No test writes in the author's record of the last settings that worked."""
    monkeypatch.setattr(valid, "FILE", tmp_path / "valid_values.json")


@pytest.fixture(autouse=True)
def raspberry_login_of_its_own(tmp_path, monkeypatch):
    """No test reads or writes the author's login of the Raspberry Pi."""
    monkeypatch.setattr(settings.raspberry_pi, "LOGIN", tmp_path / "no-raspberry.env")


@pytest.fixture(scope="session", autouse=True)
def windows_are_closed_before_python_ends():
    """Without this Qt is taken down while Python forgets its modules, in any order, and the process crashed at the very end about once in a few runs."""
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    import shiboken6
    from PySide6.QtCore import QEvent
    app = sys.modules["PySide6.QtWidgets"].QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    shiboken6.delete(app)
