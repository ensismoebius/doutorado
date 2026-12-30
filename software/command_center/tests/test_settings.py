"""The settings: what is refused, how the login is kept, and that every reader sees the same password."""
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import catalogue
import grid
import settings


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Settings of their own, with a login file outside the repository."""
    monkeypatch.setattr(settings, "FILE", tmp_path / "out/settings.json")
    monkeypatch.setattr(settings, "DATABASES", tmp_path / "home/databases")
    monkeypatch.setattr(settings, "LOGINS", tmp_path / "logins")
    monkeypatch.setattr(settings, "CLUSTERS", tmp_path / "clusters")
    (tmp_path / "clusters").mkdir()
    shutil.copy(settings.cluster_file.FOLDER / "gridunesp.env", tmp_path / "clusters")
    monkeypatch.setenv("GRIDUNESP_ENV_FILE", "")
    monkeypatch.setenv("CLUSTER_FILE", "")
    settings.save(login_file=str(tmp_path / "login"))
    return tmp_path


def test_the_defaults_are_what_the_scripts_use(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "FILE", tmp_path / "none.json")
    env = settings.load()
    assert Path(env["login_file"]) == Path(grid.gridunesp_config.ENV_FILE)
    ignored = subprocess.run(["git", "check-ignore", "-q", env["login_file"]], cwd=settings.REPO, check=False)
    assert ignored.returncode == 0  # a password there never goes to git
    sys.path.insert(0, str(catalogue.NN / "scripts/data"))
    import databases_dir
    assert str(settings.DATABASES) == databases_dir.databases_dir()


@pytest.mark.parametrize("name, value", [
    ("build_cpus", "0"), ("build_cpus", "100"), ("build_cpus", "seis"), ("update_minutes", "0"), ("thesis_folder", "~/x"),
    ("thesis_folder", "/abs"), ("thesis_folder", "a b"), ("thesis_folder", "../x"), ("thesis_folder", "software/nn"), ("nome", "x"), ("cluster", "nenhum"), ("cluster", "../x"),
    ("login_file", "relativo"), ("login_file", str(settings.REPO / "senha.txt")), ("login_file", str(settings.REPO / "software/nn/../nn/x"))])
def test_a_value_that_would_fail_later_or_leak_is_refused(home, name, value):
    before = settings.load()
    with pytest.raises(settings.SettingsError):
        settings.save(**{name: value})
    assert settings.load() == before


def test_a_damaged_file_is_an_error_and_not_the_defaults(home):
    settings.FILE.write_text('{"of": {"gridunesp": {"build_cpus": "999"}}}')
    with pytest.raises(settings.SettingsError, match=r"settings\.json"):
        settings.load()


def test_folders_and_processors_reach_the_jobs_and_the_installs(home):
    settings.save(thesis_folder="work/tese", build_cpus="4")
    assert campaigns.load()["pfneuron"].folder == "work/tese" and campaigns.load()["loso"].folder == "software/nn"
    step = catalogue.grid_group().targets["deploy_networks"].steps[0]
    assert (step.env["GRIDUNESP_REMOTE_DIR"], step.env["GRIDUNESP_BUILD_CPUS"]) == ("work/tese", "4")


@pytest.mark.parametrize("password", ["simples", "a b", "p$HOME#x", "it's", '"aspas"', "a\\b&;|*`id`", "'", "ção", "=x="])
def test_the_shell_and_python_read_the_password_that_was_written(home, password):
    path = settings.load()["login_file"]
    settings.write_login(path, "maria", password)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 and settings.login_problem() == ""
    config = grid.gridunesp_config.load_config()
    assert (config.user, config.password) == ("maria", password)
    script = catalogue.NN / "scripts/pipeline/meeting01/_gridunesp_env.sh"
    tools = home / "bin"  # the script asks for sshpass, which the CI does not have
    tools.mkdir(exist_ok=True)
    (tools / "sshpass").write_text("#!/bin/sh\n")
    (tools / "sshpass").chmod(0o755)
    shell = subprocess.run(["bash", "-c", f'source "{script}"; printf %s "$SSHPASS"'], stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, check=True, env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"})
    assert shell.stdout == password


def test_writing_the_login_keeps_the_rest_of_the_file_and_an_unchanged_password(home):
    path = Path(settings.load()["login_file"])
    path.write_text("# minha nota\nGRIDUNESP_USER=velho\nGRIDUNESP_PASSWORD='a b'\nOUTRA=coisa\n")
    path.chmod(0o644)
    assert "outras contas" in settings.login_problem()
    settings.write_login(path, "novo")
    assert settings.login(path) == {"user": "novo", "host": "access.grid.unesp.br", "auth": "password", "key": "", "password": True}
    assert "# minha nota" in path.read_text() and "OUTRA=coisa" in path.read_text()
    assert settings.login_problem() == "" and grid.gridunesp_config.load_config().password == "a b"


def test_what_is_wrong_with_the_login_is_said_before_connecting(home):
    path = Path(settings.load()["login_file"])
    with pytest.raises(grid.LoginError, match="ainda não existe"):
        grid.connection()
    with pytest.raises(settings.SettingsError, match="Falta a senha"):
        settings.write_login(path, "maria")
    settings.write_login(path, "maria", "x")
    with path.open("a") as file:
        file.write("GRIDUNESP_REMOTE_DIR=software/nn\n")
    assert "mesma pasta" in settings.login_problem()


def test_the_bases_somewhere_else_get_a_link_and_nothing_is_replaced(home):
    real = home / "disco"
    real.mkdir()
    with pytest.raises(settings.SettingsError, match="nenhuma das bases"):
        settings.link_databases(real)
    (real / "database.sqlite").write_text("x")
    settings.link_databases(real)
    assert (settings.DATABASES / "database.sqlite").read_text() == "x"
    with pytest.raises(settings.SettingsError, match="já existe"):
        settings.link_databases(real)


def test_the_settings_window_saves_and_never_shows_the_password(home, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import gui
    import settings_dialog
    app = gui.QApplication.instance() or gui.application()
    monkeypatch.setitem(catalogue.GROUPS, "grid", catalogue.GROUPS["grid"])
    dialog = settings_dialog.SettingsDialog()
    assert dialog.link_button.isEnabled()  # the bases are not in this home
    dialog.user.setText("maria")
    assert not dialog.save() and "Falta a senha" in dialog.message.text()
    dialog.password.setText("s3nha")
    dialog.fields["build_cpus"].setText("500")
    assert not dialog.save() and not Path(settings.load()["login_file"]).exists()  # all or nothing
    dialog.fields["build_cpus"].setText("4")
    assert dialog.save() and settings.load()["build_cpus"] == "4"
    assert dialog.password.text() == "" and "guardada" in dialog.password.placeholderText()
    assert catalogue.GROUPS["grid"].targets["deploy_paper"].steps[0].env["GRIDUNESP_BUILD_CPUS"] == "4"
    tried = []
    monkeypatch.setattr(grid, "try_login", lambda: tried.append(settings.login()["user"]))
    dialog.try_login()
    while dialog.worker.busy or not dialog.try_button.isEnabled():
        app.processEvents()
    assert tried == ["maria"] and "aceitou" in dialog.result.text()


# ── Another grid ──────────────────────────────────────────────────────────────────────────────

OTHER = {**settings.NEW_CLUSTER, "CLUSTER_NAME": "Outro Grid", "CLUSTER_HOST": "login.outro.br", "CLUSTER_PORT": "2222", "CLUSTER_CONDA_ENV": "",
         "CLUSTER_SBATCH_DAY": "--partition=dia --account=tese", "CLUSTER_SBATCH_DAYS": "--partition=semana --account=tese"}


def connect_from_the_shell(home):
    """What the shell scripts would connect with, or their complaint."""
    tools = home / "bin"
    tools.mkdir(exist_ok=True)
    (tools / "sshpass").write_text("#!/bin/sh\n")
    (tools / "sshpass").chmod(0o755)
    script = catalogue.NN / "scripts/pipeline/meeting01/_gridunesp_env.sh"
    done = subprocess.run(["bash", "-c", f'source "{script}"; echo "${{GRID_SSH[*]}} $GRIDUNESP_USER@$HOST"'], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, check=False, env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"})
    return done.stdout.strip() or done.stderr


def test_each_grid_has_its_own_login_folders_and_queues(home):
    settings.save(thesis_folder="work/tese")
    settings.write_login(settings.load()["login_file"], "maria", "da unesp")
    settings.write_cluster("outro", OTHER)
    settings.save(cluster="outro", build_cpus="40")
    now = settings.load()
    assert (now["thesis_folder"], now["build_cpus"], now["login_file"]) == ("software/nn_neuron", "40", str(home / "logins/outro.env"))
    assert "ainda não existe" in settings.login_problem()
    known = campaigns.load()
    assert all("--partition=dia" in t.args and "--account=tese" in t.args for t in known["perfold"].tasks)
    assert all("--partition=dia" in t.args for t in known["window"].tasks) and "--partition=semana" in known["00_meeting01_prevalidate_gridunesp"].tasks[0].args
    settings.write_login(now["login_file"], "jose", "do outro")
    assert "sshpass -e ssh -p 2222 jose@login.outro.br" in connect_from_the_shell(home)
    config = grid.gridunesp_config.load_config()
    assert (config.ssh_target, config.port, config.password, config.remote_activate()) == ("jose@login.outro.br", 2222, "do outro", "true")
    settings.save(cluster="gridunesp")
    assert settings.load()["thesis_folder"] == "work/tese" and grid.gridunesp_config.load_config().password == "da unesp"
    assert settings.load("outro")["build_cpus"] == "40"


def test_the_password_of_one_grid_is_never_offered_to_another(home):
    unesp = settings.load()["login_file"]
    Path(unesp).write_text("GRIDUNESP_USER=maria\nGRIDUNESP_PASSWORD=x\n")  # a file from before there were other grids
    Path(unesp).chmod(0o600)
    assert settings.login_problem() == ""
    settings.write_cluster("outro", OTHER)
    settings.save(cluster="outro", login_file=unesp)
    assert "é de access.grid.unesp.br" in settings.login_problem()
    with pytest.raises(grid.LoginError):
        grid.connection()
    with pytest.raises(SystemExit, match=r"is for access\.grid\.unesp\.br"):
        grid.gridunesp_config.load_config()
    assert "REFUSED" in connect_from_the_shell(home)
    with pytest.raises(settings.SettingsError, match="Digite a senha deste"):
        settings.write_login(unesp, "maria")


def test_a_key_needs_no_password_and_no_sshpass(home, monkeypatch):
    key = home / "id_teste"
    key.write_text("x")
    path = settings.load()["login_file"]
    settings.write_login(path, "maria", "velha")
    settings.write_login(path, "maria", auth="key", key=str(key))
    assert "velha" not in Path(path).read_text() and settings.login_problem() == ""
    monkeypatch.setattr(catalogue.shutil, "which", lambda name: None if name == "sshpass" else name)
    assert catalogue.NEEDS["grid"].check()[0]
    ssh, target, _ = grid.connection()
    assert ssh[:7] == ["ssh", "-o", "BatchMode=yes", "-i", str(key), "-o", "IdentitiesOnly=yes"] and target == "maria@access.grid.unesp.br"
    assert f"ssh -o BatchMode=yes -p 22 -i {key} -o IdentitiesOnly=yes maria@access.grid.unesp.br" in connect_from_the_shell(home)


@pytest.mark.parametrize("line", ["CLUSTER_HOST='a b'", "CLUSTER_SBATCH_DAY='--qos=x'", "CLUSTER_STAGER='rsync'", "CLUSTER_EXTRA='1'", "CLUSTER_NAME=a b", "nada"])
def test_a_description_that_cannot_be_used_is_refused(home, line):
    path = settings.cluster_path("gridunesp")
    key = line.partition("=")[0]
    path.write_text("\n".join(x for x in path.read_text().splitlines() if not x.startswith(f"{key}=")) + f"\n{line}\n")
    with pytest.raises(settings.SettingsError):
        settings.cluster()


def test_the_shell_and_python_read_the_same_description(home):
    tricky = {**OTHER, "CLUSTER_JOB_SETUP": "source /etc/profile && module load 'a b' # \"$HOME\""}
    settings.write_cluster("outro", tricky)
    assert settings.cluster("outro") == tricky
    script = f'source "{catalogue.NN}/scripts/pipeline/cluster/_cluster.sh"; cluster_load "{settings.cluster_path("outro")}"; printf %s "$CLUSTER_JOB_SETUP"'
    assert subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout == tricky["CLUSTER_JOB_SETUP"]


def test_the_copier_for_grids_without_one_keeps_its_contract():
    if not shutil.which("rsync"):
        pytest.skip("rsync is not installed")
    done = subprocess.run(["bash", str(catalogue.NN / "scripts/pipeline/cluster/_own_nanny.sh"), "--self-test"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_examining_a_grid_says_what_does_not_match_its_description(home, monkeypatch):
    answer = {"slurm": "slurm 23.02", "accounting": "Slurm accounting storage is disabled", "python": "3.9.1", "internet": True, "free_gb": 100.0,
              "programs": {"rsync": "/usr/bin/rsync", "c++": "/usr/bin/c++", "cmake": "", "ninja": "", "pkg-config": "x", "git": "x", "conda": "", "job-nanny": ""},
              "partitions": [{"name": "dia", "default": True, "limit": "12:00:00", "nodes": 3, "cpus": "8", "memory": "16000+"}]}
    monkeypatch.setattr(grid, "call", lambda *_, **__: answer)
    wrong = [text for good, text in grid.examine(OTHER) if not good]
    assert len(wrong) == 4 and "disabled" in wrong[0] and "cmake, ninja" in wrong[1] and "menos tempo do que o pedido" in wrong[2] and "não existe semana; há dia" in wrong[3]
    assert not any(good for good, text in grid.examine({**OTHER, "CLUSTER_CONDA_ENV": "x", "CLUSTER_STAGER": "job-nanny"}) if text.startswith(("conda", "job-nanny")))


def test_a_new_grid_from_the_settings_window(home, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import gui
    import settings_dialog
    app = gui.QApplication.instance() or gui.application()
    monkeypatch.setitem(catalogue.GROUPS, "grid", catalogue.GROUPS["grid"])
    monkeypatch.setattr(settings_dialog.QInputDialog, "getText", lambda *_: ("outro", True))
    dialog = settings_dialog.SettingsDialog()
    dialog.new_cluster()
    assert not dialog.save() and "Nome" in dialog.message.text() and settings.clusters() == ["gridunesp"]
    dialog.described["CLUSTER_NAME"].setText("Outro Grid")
    dialog.described["CLUSTER_HOST"].setText("login.outro.br")
    assert dialog.save()  # described before there is a login for it
    assert settings.load()["cluster"] == "outro" and settings_dialog.pending()["grid"] == 1 and settings_dialog.pending()["login"] == 1
    dialog.user.setText("jose")
    dialog.password.setText("x")
    monkeypatch.setattr(grid, "examine", lambda: [(True, "Slurm"), (False, "não existe a_definir; há dia")])
    dialog.examine()
    while dialog.worker.busy or not dialog.examine_button.isEnabled():
        app.processEvents()
    assert "há dia" in dialog.found.text() and settings.login()["host"] == "login.outro.br"
    dialog.which.setCurrentIndex(dialog.which.findData("gridunesp"))
    assert dialog.described["CLUSTER_STAGER"].currentText() == "job-nanny" and dialog.user.text() == ""
    assert catalogue.GROUPS["grid"].label.startswith("Outro Grid")
