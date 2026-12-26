"""The Raspberry Pi: its login, what the tab says in each situation, and that following a measurement never connects."""
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catalogue
import raspberry
import settings
from settings import raspberry_pi


@pytest.fixture
def device(tmp_path, monkeypatch):
    """The measuring script with its files in a temporary folder, a compiled program, and a login; every connection fails."""
    script = raspberry.measurement()
    for name, path in (("OUT", "times"), ("PROGRESS", "progress.json"), ("PROGRAM", "program")):
        monkeypatch.setattr(script, name, tmp_path / path)
    script.OUT.mkdir()
    script.PROGRAM.write_text("x")
    monkeypatch.setattr(raspberry_pi, "LOGIN", tmp_path / "login/pi.env")
    monkeypatch.setattr(raspberry_pi.shutil, "which", lambda name: f"/usr/bin/{name}")  # the CI has no sshpass
    raspberry_pi.write("10.0.0.7", "maria", "")

    def refuse(*_):
        raise AssertionError("connected to the device")
    monkeypatch.setattr(raspberry_pi.Pi, "_call", refuse)
    return script


def write_table(script, name, slowest=30.0, throttled="0x0", program=None):
    """A complete table of times, as the measurement leaves it."""
    count = script.expected_rows(name)
    kinds = ["cosine"] + ["network"] * (0 if name.endswith("autoencoders") else 1)
    kinds = ["extractor"] * (count - len(kinds)) + kinds
    text = "stage,index,description,dims,median_ms,max_ms\n" + "".join(
        f"{k},{i},{'snn-ae linear:8:leaky linear:4:identity' if k == 'extractor' else k},8,1.0,{slowest if k == 'extractor' else 2.0}\n" for i, k in enumerate(kinds))
    (script.OUT / f"{name}.csv").write_text(text)
    path = script.OUT / "device.json"
    known = json.loads(path.read_text()) if path.is_file() else {"runs": {}}
    sha = program or script.hashlib.sha256(script.PROGRAM.read_bytes()).hexdigest()
    known["runs"][name] = {"program_sha256": sha, "date": "2026-12-26", "before": {"throttled": "0x0"}, "after": {"throttled": throttled}}
    path.write_text(json.dumps(known))


def write_report(script, slowest=300.0, too_slow=()):
    """A report newer than the tables."""
    attempt = {"extractor": "handcrafted", "extractor_ms": slowest - 4, "attempt_ms": slowest, "kind": "handcrafted"}
    bases = {b: {"network": {"max_ms": 3.9}, "cosine": {"max_ms": 0.1}, "attempts": {s: {"handcrafted": attempt, "snn-ae 4 layers": {
        **attempt, "extractor_ms": 30.0, "attempt_ms": 34.0}} for s in script.SOURCES}} for b in script.BASES}
    path = script.OUT / "response_time.json"
    path.write_text(json.dumps({"limit_ms": 2000.0, "bases": bases, "too_slow": list(too_slow)}))
    later = time.time() + 5
    os.utime(path, (later, later))


def test_every_table_has_a_name_in_words():
    names = [r[0] for r in raspberry.measurement().RUNS]
    assert len({raspberry.label_of(n) for n in names}) == len(names) == 16


def test_the_next_step_in_each_situation(device):
    device.PROGRAM.rename(device.PROGRAM.with_name("away"))
    assert raspberry.look()[3].action == "raspberry:build"
    device.PROGRAM.with_name("away").rename(device.PROGRAM)
    tables, now, found, step, weak = raspberry.look()
    assert step.action == "raspberry:missing" and "16 ainda não medidas" in step.help and {r.state for r in tables} == {"missing"}
    for name, *_ in device.RUNS:
        write_table(device, name)
    write_table(device, "coretto_voice", program="another")
    tables, now, found, step, weak = raspberry.look()
    assert step.action == "raspberry:missing" and "1 medidas com outro programa" in step.help and tables[2].state == "old"
    write_table(device, "coretto_voice", throttled="0x50005")
    tables, now, found, step, weak = raspberry.look()
    assert step.action == "raspberry:report" and "lento" in tables[2].warning and weak
    write_report(device)
    tables, now, found, step, weak = raspberry.look()
    assert step.state == "done" and "300 ms" in step.help and "15 % do limite" in step.help
    assert raspberry.attempts(found)[1][2] == "SNN-AE, 4 camadas"
    write_report(device, 2500.0, ["x"])
    assert raspberry.look()[3].state == "failed"
    raspberry_pi.LOGIN.unlink()
    assert raspberry.look()[3].action == "access"


def test_during_a_measurement_it_only_reads_and_refuses_to_connect(device):
    names = [r[0] for r in device.RUNS]
    write_table(device, names[0])
    write_table(device, names[2])  # of the round before: it is measured again
    device.PROGRESS.write_text(json.dumps({"pid": os.getpid(), "runs": names, "started": time.time(), "run": names[1], "rows": 7, "of": 82}))
    tables, now, found, step, weak = raspberry.look()
    assert [r.state for r in tables[:3]] == ["done", "running", "queued"] and tables[1].fact == "7 de 82"
    assert step.state == "running" and not step.action and "Tabela 2 de 16" in step.help
    with pytest.raises(raspberry_pi.PiError, match="medição em andamento"):
        raspberry.try_access()
    device.PROGRESS.write_text(json.dumps({"pid": 2**22 + 1, "runs": names, "started": 0, "run": names[1], "rows": 7, "of": 82}))
    assert device.progress() is None  # its process is gone


@pytest.mark.parametrize("password", ["simples", "a b", "p$HOME#x", "it's", '"aspas"', "a\\b&;|*`id`", "ção", "=x="])
def test_the_password_is_kept_as_it_was_typed_and_only_the_author_reads_it(device, password):
    settings.write_raspberry("10.0.0.8", "jose", password)
    assert raspberry_pi.read() == {"host": "10.0.0.8", "user": "jose", "password": password}
    assert stat.S_IMODE(raspberry_pi.LOGIN.stat().st_mode) == 0o600
    pi = raspberry_pi.Pi()
    assert password not in " ".join(pi.command("true")) and pi.environment["SSHPASS"] == password


def test_an_empty_password_keeps_the_one_of_that_same_device(device):
    settings.write_raspberry("10.0.0.8", "jose", "x")
    settings.write_raspberry("10.0.0.8", "jose")
    assert raspberry_pi.read()["password"] == "x"
    with pytest.raises(settings.SettingsError, match="Falta a senha"):
        settings.write_raspberry("10.0.0.9", "jose")
    settings.write_raspberry("10.0.0.9", "jose", key=True)
    assert raspberry_pi.read()["password"] == ""
    for host, user in (("", "jose"), ("-oProxyCommand=x", "jose"), ("10.0.0.9", ""), ("10.0.0.9", "a b")):
        with pytest.raises(settings.SettingsError, match="Raspberry Pi"):
            settings.write_raspberry(host, user, key=True)


def test_the_test_of_the_access_says_what_the_device_is(device, monkeypatch):
    state = {"model": "Raspberry Pi 3 Model B Rev 1.2", "throttled": "0x50000", "temperature": "50.5'C", "clock_hz": 1, "governor": "x"}
    monkeypatch.setattr(raspberry_pi.Pi, "state", lambda _: dict(state))
    assert "50.5 °C" in raspberry.try_access()
    state["throttled"] = "0x50005"
    with pytest.raises(raspberry_pi.PiError, match="fonte ou o calor"):
        raspberry.try_access()
    state["model"] = "Raspberry Pi 5"
    with pytest.raises(raspberry_pi.PiError, match="Model B"):
        raspberry.try_access()


def test_the_commands_run_the_measuring_script_and_are_never_ticked_with_the_group(device):
    group = catalogue.GROUPS["raspberry"]
    assert all(t.manual and t.steps[0].argv[1] == catalogue.RESPONSE_TIME for t in group.targets.values()) and raspberry.SCRIPT.is_file()
    assert group.targets["all"].confirm and "--missing" in group.targets["missing"].steps[0].argv


@pytest.fixture
def app(monkeypatch):
    """Qt without a screen."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import gui
    return gui.QApplication.instance() or gui.application()


def read_now(app, panel):
    """Let the tab read the files once."""
    panel.step = None
    panel.refresh()
    limit = time.time() + 20
    while panel.step is None and panel.problem.isHidden() is False and time.time() < limit or panel.worker.busy:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def test_the_tab_follows_and_offers_the_next_step(device, app):
    from pi_panel import PiPanel
    panel, asked = PiPanel(), []
    panel.wanted.connect(asked.extend)
    read_now(app, panel)
    assert panel.next.button.text() == "Medir o que falta" and panel.bar.isHidden() and panel.tables.topLevelItemCount() == 16
    panel.next.button.click()
    assert asked == ["raspberry:missing"]
    names = [r[0] for r in device.RUNS]
    device.PROGRESS.write_text(json.dumps({"pid": os.getpid(), "runs": names, "started": time.time(), "run": names[0], "rows": 41, "of": 82}))
    read_now(app, panel)
    assert not panel.bar.isHidden() and "41 de 82" in panel.bar.text() and not any(b.isEnabled() for b in panel.buttons[:3]) and panel.next.button.isHidden()
    device.PROGRESS.unlink()
    for name in names:
        write_table(device, name)
    write_report(device)
    read_now(app, panel)
    assert panel.attempts.topLevelItemCount() == 8 and panel.attempts.topLevelItem(0).childCount() == 1
    assert panel.attempts.topLevelItem(0).text(0) == "Pressel Coretto, Voz: extração manual" and panel.tables.topLevelItem(0).text(2) == "30,0"


def test_the_settings_window_writes_the_login_and_never_shows_the_password(device, app, tmp_path, monkeypatch):
    import settings_dialog
    monkeypatch.setattr(settings, "FILE", tmp_path / "out/settings.json")
    monkeypatch.setenv("GRIDUNESP_ENV_FILE", "")
    monkeypatch.setenv("CLUSTER_FILE", "")
    settings.save(login_file=str(tmp_path / "grid_login"))
    monkeypatch.setitem(catalogue.GROUPS, "grid", catalogue.GROUPS["grid"])
    raspberry_pi.LOGIN.unlink()
    assert settings_dialog.pending()["raspberry"] == 1
    dialog = settings_dialog.SettingsDialog(tab="raspberry")
    assert dialog.tabs.tabText(dialog.tabs.currentIndex()) == "Raspberry Pi" and dialog.save() and not raspberry_pi.LOGIN.exists()
    dialog.pi_host.setText("10.0.0.7")
    dialog.pi_user.setText("maria")
    assert not dialog.save() and "Falta a senha" in dialog.message.text()
    dialog.pi_password.setText("s3nha")
    monkeypatch.setattr(raspberry, "try_access", lambda: "Raspberry Pi 3 Model B")
    dialog.try_raspberry()
    while dialog.worker.busy or not dialog.pi_button.isEnabled():
        app.processEvents()
    assert "aceitou" in dialog.pi_result.text() and raspberry_pi.read()["password"] == "s3nha" and settings_dialog.pending()["raspberry"] == 0
    assert dialog.pi_password.text() == "" and "guardada" in dialog.pi_password.placeholderText()
    dialog.pi_auth.setCurrentIndex(1)
    assert dialog.save() and raspberry_pi.read() == {"host": "10.0.0.7", "user": "maria", "password": ""} and dialog.pi_auth.currentData() == "key"


def test_a_stopped_measurement_leaves_nothing_behind(device, monkeypatch):
    calls = []

    class Fake:
        address = "x"

        def __init__(self, _):
            self.state = lambda: {"model": "Raspberry Pi 3 Model B", "throttled": "0x0", "temperature": "50'C"}
            self.run = calls.append
            self.send = lambda *_: None

        def follow(self, _text, line):
            line("7 82")
            assert device.progress()["rows"] == 7
            os.kill(os.getpid(), 15)
            time.sleep(1)
    monkeypatch.setattr(raspberry_pi, "Pi", Fake)
    before = device.signal.getsignal(15)
    try:
        with pytest.raises(SystemExit):
            device.measure(None, ["coretto_voice_autoencoders"])
    finally:
        device.signal.signal(15, before)
    assert not device.PROGRESS.exists() and list(device.OUT.iterdir()) == [] and calls[0].startswith("pkill -x thesis_response;".replace("thesis_response", device.PROGRAM.name[:15]))


def test_a_copy_that_breaks_does_not_touch_the_table(device, tmp_path, monkeypatch):
    target = tmp_path / "t.csv"
    target.write_text("old")

    def broken(_, command):
        Path(command[-1]).write_text("ha")
        raise raspberry_pi.PiError("x")
    monkeypatch.setattr(raspberry_pi.Pi, "_call", broken)
    with pytest.raises(raspberry_pi.PiError):
        raspberry_pi.Pi().fetch("t.csv", target)
    assert target.read_text() == "old"
