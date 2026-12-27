"""The last settings a command worked with: what is kept, when, and what is said when the script changed since."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import discovery
import engine
import valid
from catalogue import PY, Ask, Group, Step, Target

SCRIPT = '''"""Draws."""
import argparse, sys
SEED = {seed}
parser = argparse.ArgumentParser()
parser.add_argument("--level", type=int, default=4)
parser.add_argument("--word", required=True)
a = parser.parse_args()
sys.exit(a.level > 9)
'''


@pytest.fixture
def command(tmp_path, monkeypatch):
    """(the command x:draw, a function that rewrites its script)."""
    monkeypatch.setattr(valid, "FILE", tmp_path / "out/valid.json")
    for name in ("OUT", "HISTORY"):
        monkeypatch.setattr(engine, name, tmp_path / "out" / ("history.json" if name == "HISTORY" else ""))
    script = tmp_path / "draw.py"

    def write(text=SCRIPT.format(seed=129)):
        script.write_text(text)
    write()
    target = Target("Desenho", (Step((PY, "draw.py", "--word", "{word}"), tmp_path),), asks=(Ask("word", "Palavra", "luz", ".*"),), makes=())
    monkeypatch.setattr(engine, "find", lambda _: target)
    monkeypatch.setattr(engine, "touched", lambda *_: [])
    monkeypatch.setattr(engine, "REPO", tmp_path)
    return target, write


def run(changes=None, given=None):
    """Run it, as the window does."""
    return engine.run_target("x:draw", given or {"word": "luz"}, True, changes=changes)


def test_every_value_of_a_good_run_is_kept_and_a_bad_one_changes_nothing(command):
    target, write = command
    assert run({"0": [["option", "--level", "7"]]}, {"word": "sol"})
    entry = valid.load()["x:draw"]
    kept = {n: t for _, n, t in entry["steps"][0]}
    assert (kept["--level"], kept["SEED"], entry["answers"], entry["from"]) == ("7", "129", {"word": "sol"}, "run")
    assert not run({"0": [["option", "--level", "10"]]})
    assert valid.load()["x:draw"] == entry
    assert valid.differences(target, entry) == [("--level", "7", ""), ("Palavra", "sol", "luz")]
    write(SCRIPT.format(seed=130))  # the script itself changed since
    assert ("SEED", "129", "130") in valid.differences(target, entry)
    assert sorted(valid.changes_to(target, entry)["0"]) == [["constant", "SEED", "129"], ["option", "--level", "7"]]
    write(SCRIPT.format(seed=130).replace("--level", "--depth").replace("a.level", "a.depth"))
    with pytest.raises(ValueError, match="--level: não existe mais"):
        valid.changes_to(target, entry)


def test_the_first_record_comes_from_the_values_of_now_and_never_replaces_a_run(command):
    target, _ = command
    groups = {"x": Group("X", {"draw": target, "lacks": Target("Sem valor", (Step((PY, "draw.py"), target.steps[0].cwd),))})}
    left = valid.seed(groups)
    assert valid.load()["x:draw"]["from"] == "now" and valid.differences(target, valid.load()["x:draw"]) == []
    assert left == {"x:lacks": "--word é obrigatório"} and "x:lacks" not in valid.load()
    run({"0": [["option", "--level", "2"]]})
    valid.seed(groups)
    assert valid.load()["x:draw"]["from"] == "run"


def test_every_command_of_the_repository_has_values_to_start_from(monkeypatch, tmp_path):
    monkeypatch.setattr(valid, "FILE", tmp_path / "out/valid.json")
    assert valid.seed(discovery.groups()) == {}


def test_a_call_written_over_several_lines_is_read_whole():
    path = discovery.NN / "scripts/pipeline/thesis/thesis_build_text_numbers.py"
    (_, arguments, _), = discovery.usages(path)
    assert "--phase00-results results/thesis/phase00 " in arguments and arguments.endswith("thesis_numbers.tex")


@pytest.mark.parametrize("header, expected", [
    ("# tool.sh — what it does\n# Usage: ./tool.sh --once\n", ["--once"]),
    ("# tool.sh -- what it does\n#   ./tool.sh   (what it shows without options)\n", [""]),
])
def test_the_title_and_the_comments_of_a_header_are_not_arguments(tmp_path, monkeypatch, header, expected):
    monkeypatch.setattr(discovery, "REPO", tmp_path)
    path = tmp_path / "tool.sh"
    path.write_text("#!/usr/bin/env bash\n" + header, encoding="utf-8")
    assert [arguments for _, arguments, _ in discovery.usages(path)] == expected


def test_a_reading_that_outlives_a_change_of_file_writes_where_it_read(monkeypatch, tmp_path, command):
    """The window seeds in a thread. A test that ended meanwhile once made it write an empty start over the author's record."""
    groups = {"x": Group("X", {"draw": discovery.groups()["figures"].targets["lif_spikes_figure"]})}
    mine, other = tmp_path / "mine.json", tmp_path / "other.json"
    monkeypatch.setattr(valid, "FILE", mine)
    original = valid.values_of
    monkeypatch.setattr(valid, "values_of", lambda *a: monkeypatch.setattr(valid, "FILE", other) or original(*a))
    valid.seed(groups)
    assert mine.exists() and not other.exists()
