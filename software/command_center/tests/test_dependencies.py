"""Unit tests for dependencies.py and run.sh (fake commands in temp PATH/HOME, no network/sudo)."""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import stat
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import dependencies  # noqa: E402


def _make_exe(path: pathlib.Path, body: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _fake_item(key="alpha", label="Alfa", kind="program", check="alpha", essential=True, pkgs=None, **extra):
    item = {
        "key": key,
        "label": label,
        "why": "Para teste.",
        "essential": essential,
        "kind": kind,
        "check": check,
        "packages": pkgs or {"arch": [key], "debian": [key], "fedora": [key]},
    }
    item.update(extra)
    return item


def test_toml_manifest_loads_and_matches_simple_parser():
    items = dependencies.load_manifest()
    raw = (HERE / "dependencies.toml").read_text(encoding="utf-8")
    simple = dependencies._parse_simple_toml(raw)["item"]
    assert items == simple
    assert any(it["key"] == "python" and it["essential"] for it in items)
    assert any(it["key"] == "py_torch" and it.get("torch_cpu") for it in items)
    assert any(it["key"] == "tex_abntex2" and it["kind"] == "tex" for it in items)
    assert any(it["key"] == "docker" and not it["essential"] for it in items)


def test_all_present_quiet_has_no_output(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    _make_exe(bin_dir / "alpha", "exit 0")
    monkeypatch.setenv("PATH", str(bin_dir))
    item = _fake_item()
    ok, results, _ = dependencies.check_all([item])
    assert ok is True
    assert results[0]["ok"] is True
    assert results[0]["fix"] == ""


def test_missing_installs_with_monotonic_percentage_ending_at_100(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    _make_exe(bin_dir / "sudo", 'exec "$@"')
    # Real piped pacman (LC_ALL=C) output format, NOT "(1/2)".
    _make_exe(
        bin_dir / "pacman",
        f"""
cat <<'LOG'
resolving dependencies...
looking for conflicting packages...

Package (2)    New Version  Net Change

extra/alpha    1.0.0-1      1.00 MiB
extra/beta     1.0.0-1      1.00 MiB

:: Retrieving packages...
 alpha-1.0.0-1-x86_64 downloading...
 beta-1.0.0-1-x86_64 downloading...
installing alpha...
installing beta...
LOG
cat <<'EOF' > "{bin_dir}/alpha"
#!/usr/bin/env bash
exit 0
EOF
cat <<'EOF' > "{bin_dir}/beta"
#!/usr/bin/env bash
exit 0
EOF
chmod +x "{bin_dir}/alpha" "{bin_dir}/beta"
""",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setattr(dependencies, "LOG_PATH", str(tmp_path / "install.log"))
    monkeypatch.setattr(dependencies, "detect_distro", lambda: ("arch", "arch"))
    monkeypatch.setattr(dependencies, "_sudo_prefix", lambda: [])

    buf = io.StringIO()
    orig_progress = dependencies.Progress
    monkeypatch.setattr(dependencies, "Progress", lambda: orig_progress(stream=buf))

    items = [_fake_item("alpha", "Alfa"), _fake_item("beta", "Beta")]
    assert dependencies.install_missing(items) is True

    lines = buf.getvalue().splitlines()
    pcts = [int(m.group(1)) for line in lines if (m := re.search(r"(\d+)\s*%", line))]
    assert len(pcts) >= 4, f"Expected intermediate progress inside pacman step, got: {buf.getvalue()}"
    assert pcts == sorted(pcts), f"Percentage went backwards: {pcts}"
    assert pcts[-1] == 100
    assert all("\r" not in line for line in lines)


def test_apt_status_fd_parser_moves_monotonically():
    parser = dependencies._SystemProgressParser("debian")
    sample = [
        "dlstatus:1:0.0000:Retrieving file 1 of 10",
        "dlstatus:1:40.0000:Retrieving file 4 of 10",
        "dlstatus:1:100.0000:Retrieving file 10 of 10",
        "pmstatus:cmake:10.0000:Unpacking cmake",
        "pmstatus:cmake:60.0000:Configuring cmake",
        "pmstatus:cmake:100.0000:Installed cmake",
    ]
    fracs = [parser.feed(line) for line in sample]
    assert all(f is not None for f in fracs)
    assert fracs == sorted(fracs)
    assert fracs[0] == 0.0 and fracs[-1] == 1.0


def test_step_weights_prioritize_system_and_torch():
    assert dependencies._step_weight("sys", "Pacotes do sistema") > dependencies._step_weight("py", {"key": "py_torch"})
    assert dependencies._step_weight("py", {"key": "py_torch"}) > dependencies._step_weight("py", {"key": "py_tqdm"})


def test_essential_media_and_torch_index_rules():
    items = {it["key"]: it for it in dependencies.load_manifest()}
    for key in ("wget", "curl", "sox", "bsdtar", "py_torch", "py_torchvision"):
        assert key in items and items[key]["essential"] is True
    assert items["py_torch"]["torch_cpu"] is True
    assert items["py_torchvision"]["torch_cpu"] is True
    fix = dependencies.fix_command(items["py_torch"], "debian")
    assert "--index-url " in fix and "--extra-index-url" not in fix


def test_installed_versions_raises_on_failure(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "_run_quiet",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 1, "", "boom"),
    )
    with pytest.raises(RuntimeError, match="versões já instaladas"):
        dependencies._installed_versions("/nonexistent/python")


def test_old_version_after_install_suggests_newer_system(monkeypatch, tmp_path, capsys):
    bin_dir = tmp_path / "bin"
    _make_exe(bin_dir / "pacman", "exit 0")
    _make_exe(bin_dir / "cmake", 'echo "cmake version 3.22.1"')
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setattr(dependencies, "LOG_PATH", str(tmp_path / "install.log"))
    monkeypatch.setattr(dependencies, "detect_distro", lambda: ("arch", "arch"))
    monkeypatch.setattr(dependencies, "_sudo_prefix", lambda: [])
    item = _fake_item("cmake", "CMake 3.28+", check="cmake", min_version="3.28")
    assert dependencies.install_missing([item]) is False
    err = capsys.readouterr().err
    assert "3.22.1" in err and "3.28" in err and "mais nova" in err


def test_run_sh_detaches_gui_when_launched_from_menu_terminal(tmp_path):
    fake_home = tmp_path / "home"
    vbin = fake_home / ".venv" / "bin"
    vbin.mkdir(parents=True)
    marker = tmp_path / "gui_ran"
    _make_exe(vbin / "python", f'echo "$@" > "{marker}"; exit 0')
    bin_dir = tmp_path / "bin"
    _make_exe(bin_dir / "setsid", 'exec "$@"')
    _make_exe(
        bin_dir / "python3",
        """
if [[ "${1:-}" == */dependencies.py && "${2:-}" == "--quiet" ]]; then
  exit 0
fi
exec /usr/bin/python3 "$@"
""",
    )
    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    env["DEPS_IN_TERMINAL"] = "1"
    proc = subprocess.run(
        ["bash", str(HERE / "run.sh")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "outra janela" in proc.stdout
    assert "fechar este terminal" in proc.stdout


def test_installer_failure_reports_log_path_and_tail(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "install.log"
    _make_exe(bin_dir / "pacman", 'echo "error: failed retrieving file 404"; exit 1')
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setattr(dependencies, "LOG_PATH", str(log_path))
    monkeypatch.setattr(dependencies, "detect_distro", lambda: ("arch", "arch"))
    monkeypatch.setattr(dependencies, "_sudo_prefix", lambda: [])

    with pytest.raises(RuntimeError) as exc:
        dependencies.install_missing([_fake_item("alpha", "Alfa")])
    msg = str(exc.value)
    assert str(log_path) in msg
    assert "404" in msg


def test_existing_broken_venv_is_never_deleted_or_recreated(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    vdir = fake_home / ".venv"
    vdir.mkdir(parents=True)
    sentinel = vdir / "KEEP_ME"
    sentinel.write_text("do not delete", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    log_path = tmp_path / "install.log"
    monkeypatch.setattr(dependencies, "LOG_PATH", str(log_path))

    with log_path.open("w", encoding="utf-8") as handle:
        with pytest.raises(RuntimeError, match="quebrado"):
            dependencies._create_venv_if_missing(handle)
    assert sentinel.exists()


def test_pip_dry_run_refuses_replacing_installed_package(monkeypatch, tmp_path):
    log_path = tmp_path / "install.log"
    fake_vpy = tmp_path / "fake_py"
    _make_exe(
        fake_vpy,
        """
if [[ "${4:-}" == "--dry-run" ]]; then
  report="$6"
  printf '{"install":[{"metadata":{"name":"numpy","version":"2.0.0"}}]}' > "$report"
  exit 0
fi
exit 0
""",
    )
    monkeypatch.setattr(dependencies, "LOG_PATH", str(log_path))
    monkeypatch.setattr(dependencies, "_installed_versions", lambda _vpy: {"numpy": "1.26.4"})

    with log_path.open("w", encoding="utf-8") as handle:
        with pytest.raises(RuntimeError, match="numpy"):
            dependencies._check_pip_no_replace(str(fake_vpy), ["numpy>=2.0"], handle)


def test_unknown_distro_refuses_to_install(monkeypatch, capsys):
    monkeypatch.setattr(dependencies, "detect_distro", lambda: ("unknown", "weirdos"))
    monkeypatch.setattr(dependencies, "check_all", lambda items=None: (
        False,
        [{"key": "alpha", "label": "Alfa", "why": "w", "essential": True, "ok": False, "found": "no", "fix": "manual", "_item": _fake_item()}],
        "unknown",
    ))
    assert dependencies.install_missing([_fake_item()]) is False
    err = capsys.readouterr().err
    assert "desconhecido" in err.lower()
    assert "Alfa" in err


def test_run_sh_opens_terminal_when_no_tty_and_display(tmp_path):
    marker = tmp_path / "term_called"
    bin_dir = tmp_path / "bin"
    _make_exe(bin_dir / "kitty", f'printf "%s\\n" "$@" > "{marker}"; exit 0')
    _make_exe(
        bin_dir / "python3",
        """
if [[ "${1:-}" == */dependencies.py && "${2:-}" == "--quiet" ]]; then
  exit 1
fi
exec /usr/bin/python3 "$@"
""",
    )
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    env["DISPLAY"] = ":0"
    env.pop("DEPS_IN_TERMINAL", None)
    env.pop("TERMINAL", None)
    proc = subprocess.run(
        ["bash", str(HERE / "run.sh"), "--help"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert marker.exists()
    assert "run.sh" in marker.read_text(encoding="utf-8")


def test_non_essential_items_are_not_installed(monkeypatch):
    monkeypatch.setattr(dependencies, "check_all", lambda items=None: (
        True,
        [{"key": "docker", "label": "Docker", "why": "w", "essential": False, "ok": False, "found": "no", "fix": "x", "_item": _fake_item("docker", essential=False)}],
        "arch",
    ))
    assert dependencies.install_missing([_fake_item("docker", essential=False)]) is True
