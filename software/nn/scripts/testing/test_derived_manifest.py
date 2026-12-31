#!/usr/bin/env python3
"""Permanent tests for scripts/lib/derived_manifest.py (sys.addaudithook v3)."""
from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys

import pytest

NN_ROOT = pathlib.Path(__file__).resolve().parents[2]
LIB_DIR = NN_ROOT / "scripts/lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import derived_manifest as dm  # noqa: E402
import thesis_parameters as tp  # noqa: E402


@pytest.fixture(autouse=True)
def nothing_read_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """In one process with other tests, what they read is not what these mini repositories read."""
    monkeypatch.setattr(tp, "READ", {})


def _make_mini_repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    repo = tmp_path / "repo"
    res = repo / "res"
    tables = repo / "documentation/00-thesis/monography/tables"
    chapters = repo / "documentation/00-thesis/monography/chapters"
    for d in (res, tables, chapters):
        d.mkdir(parents=True, exist_ok=True)
    manifest = res / "derived_manifest.json"
    monkeypatch.setattr(dm, "_REPO_RESOLVED", repo.resolve())
    monkeypatch.setattr(dm, "_MANIFEST_RESOLVED", manifest.resolve())
    return repo, manifest, chapters


def _write_tracked_group(
    repo: pathlib.Path,
    manifest: pathlib.Path,
    *,
    summary_name: str = "a_summary.json",
    out_name: str = "t.csv",
) -> tuple[pathlib.Path, pathlib.Path]:
    inp = repo / "res" / summary_name
    inp.write_text(json.dumps({"acc": 0.5}), encoding="utf-8")
    out = repo / "documentation/00-thesis/monography/tables" / out_name
    dm.track()
    _ = inp.read_text(encoding="utf-8")
    out.write_text("col\n0.5\n", encoding="utf-8")
    dm.record("grp", manifest_path=manifest, repo_root=repo)
    return inp, out


def test_digit_changed_in_input_fails(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, chapters = _make_mini_repo(tmp_path, monkeypatch)
    inp, _ = _write_tracked_group(repo, manifest)
    (chapters / "ch.tex").write_text(r"\csvreader{tables/t.csv}", encoding="utf-8")
    errs, _ = dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)
    assert errs == []
    inp.write_text(json.dumps({"acc": 0.6}), encoding="utf-8")
    errs, _ = dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)
    assert any("input results changed" in e for e in errs), errs


def test_summary_file_added_fails(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, chapters = _make_mini_repo(tmp_path, monkeypatch)
    _write_tracked_group(repo, manifest)
    (chapters / "ch.tex").write_text(r"\csvreader{tables/t.csv}", encoding="utf-8")
    (repo / "res" / "b_summary.json").write_text(json.dumps({"acc": 0.9}), encoding="utf-8")
    errs, _ = dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)
    assert any("summary file count" in e for e in errs), errs


def test_old_output_modified_fails(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, chapters = _make_mini_repo(tmp_path, monkeypatch)
    _, out = _write_tracked_group(repo, manifest)
    (chapters / "ch.tex").write_text(r"\csvreader{tables/t.csv}", encoding="utf-8")
    out.write_text("col\n0.9\n", encoding="utf-8")
    errs, _ = dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)
    assert any("derived output changed or outdated" in e for e in errs), errs


def test_uncovered_chapter_table_fails(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, chapters = _make_mini_repo(tmp_path, monkeypatch)
    _write_tracked_group(repo, manifest)
    (chapters / "ch.tex").write_text(r"\csvreader{tables/t.csv}" "\n" r"\input{tables/untracked.tex}", encoding="utf-8")
    errs, _ = dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)
    assert any("uncovered table referenced by chapter" in e and "untracked.tex" in e for e in errs), errs


def test_zero_inputs_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, _ = _make_mini_repo(tmp_path, monkeypatch)
    out = repo / "documentation/00-thesis/monography/tables/only_out.csv"
    dm.track()
    out.write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero inputs recorded"):
        dm.record("empty_in", manifest_path=manifest, repo_root=repo)


def _calls_dm_method(py_file: pathlib.Path, method: str) -> bool:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == method and isinstance(node.func.value, ast.Name):
                if node.func.value.id in {"_dm", "derived_manifest"}:
                    return True
    return False


def test_every_chapter_table_writer_calls_track_and_record() -> None:
    """Every script referenced as rebuild_cmd for a chapter table calls track() and record()."""
    if not dm.DEFAULT_MANIFEST.is_file():
        pytest.skip("derived_manifest.json not generated yet")
    data = json.loads(dm.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    referenced = dm.referenced_chapter_tables()
    missing: list[str] = []
    checked = 0
    for name, entry in sorted(data.get("groups", {}).items()):
        if not (set(entry.get("outputs", [])) & referenced):
            continue
        cmd = entry.get("rebuild_cmd", "")
        script_rel = next((tok for tok in cmd.split() if tok.endswith(".py")), None)
        assert script_rel, f"group {name} has no .py in rebuild_cmd: {cmd}"
        script_path = dm.NN / script_rel
        if not script_path.is_file():
            script_path = dm.REPO / script_rel
        assert script_path.is_file(), f"group {name} rebuild script missing: {script_rel}"
        checked += 1
        has_track = _calls_dm_method(script_path, "track")
        has_record = _calls_dm_method(script_path, "record")
        if not (has_track and has_record):
            missing.append(f"{name} ({script_rel}): track={has_track} record={has_record}")
    assert checked > 0, "expected at least one group writing a chapter table"
    assert not missing, "missing track()/record():\n" + "\n".join(missing)


def test_only_the_parameters_that_were_read_make_a_table_outdated(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, chapters = _make_mini_repo(tmp_path, monkeypatch)
    toml = repo / dm.PARAMETERS
    toml.parent.mkdir(parents=True)
    toml.write_text("[report.a]\nused = 0.05\nother = 3\n", encoding="utf-8")
    assert tp.load(toml).get("report.a.used") == 0.05
    _write_tracked_group(repo, manifest)
    entry = json.loads(manifest.read_text(encoding="utf-8"))["groups"]["grp"]
    assert entry["parameters"] == {"report.a.used": 0.05}
    assert not any(i.endswith(".toml") for i in entry["inputs"])

    def errors() -> list[str]:
        return dm.verify_manifest(repo_root=repo, manifest_path=manifest, chapters_dir=chapters)[0]
    toml.write_text("# a comment\n[report.a]\nused = 0.05\nother = 4\n", encoding="utf-8")
    assert errors() == []
    toml.write_text("[report.a]\nused = 0.01\nother = 3\n", encoding="utf-8")
    assert any("report.a.used 0.05 -> 0.01" in e for e in errors())
    toml.write_text("[report.a]\nother = 3\n", encoding="utf-8")
    assert any("<removed>" in e for e in errors())


def test_the_rebuild_command_works_from_the_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(dm.NN)
    home = pathlib.Path.home()
    command = dm._repo_relative_cmd([str(dm.NN / "scripts/x.py"), "--db", str(home / "a b.sqlite"), "--out", str(dm.REPO / "documentation"), "results"])
    assert command == "cd software/nn && ~/.venv/bin/python scripts/x.py --db ~/'a b.sqlite' --out ../../documentation results"


def test_a_run_that_writes_outside_the_repository_is_not_recorded(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    repo, manifest, _ = _make_mini_repo(tmp_path, monkeypatch)
    inp, _ = _write_tracked_group(repo, manifest)
    before = manifest.read_bytes()
    dm.track()
    inp.read_text(encoding="utf-8")
    (tmp_path / "trial.csv").write_text("x\n", encoding="utf-8")
    assert dm.record("grp", manifest_path=manifest, repo_root=repo) is None
    assert "not recorded" in capsys.readouterr().err and manifest.read_bytes() == before


def test_a_run_that_writes_nothing_is_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, manifest, _ = _make_mini_repo(tmp_path, monkeypatch)
    inp, _ = _write_tracked_group(repo, manifest)
    dm.track()
    inp.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero outputs recorded"):
        dm.record("grp", manifest_path=manifest, repo_root=repo)


def test_results_in_the_git_history_are_a_source(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """git opens those files, not the program: they are declared, stored with the whole commit, and refused when they do not exist."""
    repo, manifest, _ = _make_mini_repo(tmp_path, monkeypatch)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    (repo / "res/old.csv").write_text("1\n", encoding="utf-8")
    subprocess.run([*git[:3], "init", "-q"], check=True)
    subprocess.run([*git, "add", "res/old.csv"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "old result"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    dm.track()
    (repo / "res/facts.csv").write_text("k,1\n", encoding="utf-8")
    entry = dm.record("facts", history=[f"{commit[:9]}:res/old.csv"], manifest_path=manifest, repo_root=repo)
    assert entry["history"] == [f"{commit}:res/old.csv"]
    for wrong in (f"{commit}:res/absent.csv", "0123456789:res/old.csv", commit):
        with pytest.raises(RuntimeError, match="history source"):
            dm.record("facts", history=[wrong], manifest_path=manifest, repo_root=repo)
