"""Tests for split code revisions in thesis_build_text_numbers._layout_revision."""
import importlib.util
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
THESIS_SCRIPTS = NN / "scripts/pipeline/thesis"
PROFILES = NN / "src/experiments/thesis/profiles"
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(THESIS_SCRIPTS))

spec = importlib.util.spec_from_file_location("thesis_build_text_numbers", THESIS_SCRIPTS / "thesis_build_text_numbers.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

TRAINED_REV = "de237b25/54bae656f6f9"
SCORED_REV = "d66b98a9+dirty/2ab830a229f0"


def _make_done(root: pathlib.Path, phase: str, items: list[tuple[str, str]]) -> pathlib.Path:
    run = root / phase
    done = run / ".done"
    done.mkdir(parents=True, exist_ok=True)
    for unit, rev in items:
        (done / f"{unit}.done").write_text(f"{rev} threads=1\n", encoding="utf-8")
    return run


def test_declared_pair_passes_for_perfold(tmp_path):
    pdir = PROFILES / "perfold"
    train_unit = "pf01_cosine_voice_dep.rep0"
    score_unit = "pf01_dsnn_voice_dep.rep0"
    run = _make_done(tmp_path, "perfold", [(train_unit, TRAINED_REV), (score_unit, SCORED_REV)])
    scored, trained = mod._layout_revision(run, "done", pdir=pdir)
    assert scored == SCORED_REV
    assert trained == TRAINED_REV


def test_declared_pair_passes_for_pfbiomex(tmp_path):
    pdir = PROFILES / "pfbiomex"
    train_unit = "pfbx01_cosine_voice_dep.rep0"
    score_unit = "pfbx01_dsnn_voice_dep.rep0"
    run = _make_done(tmp_path, "pfbiomex", [(train_unit, TRAINED_REV), (score_unit, SCORED_REV)])
    scored, trained = mod._layout_revision(run, "done", pdir=pdir)
    assert scored == SCORED_REV
    assert trained == TRAINED_REV


def test_swapped_revisions_are_refused_naming_unit(tmp_path):
    pdir = PROFILES / "perfold"
    run = _make_done(tmp_path, "perfold", [
        ("pf01_cosine_voice_dep.rep0", SCORED_REV),
        ("pf01_dsnn_voice_dep.rep0", TRAINED_REV),
    ])
    with pytest.raises(SystemExit, match=r"pf01_cosine_voice_dep\.rep0"):
        mod._layout_revision(run, "done", pdir=pdir)


def test_third_revision_is_refused(tmp_path):
    pdir = PROFILES / "perfold"
    run = _make_done(tmp_path, "perfold", [
        ("pf01_cosine_voice_dep.rep0", TRAINED_REV),
        ("pf01_dsnn_voice_dep.rep0", SCORED_REV),
        ("pf01_ann_voice_dep.rep0", "deadbeef/0123456789ab"),
    ])
    with pytest.raises(SystemExit, match="deadbeef/0123456789ab"):
        mod._layout_revision(run, "done", pdir=pdir)


def test_pair_in_other_folder_is_refused(tmp_path):
    pdir = PROFILES / "phase01"
    run = _make_done(tmp_path, "phase01", [
        ("p01_dsnn_voice_dep_flat_raw.rep0", TRAINED_REV),
        ("p01_ann_voice_dep_flat_raw.rep0", SCORED_REV),
    ])
    with pytest.raises(SystemExit, match="expected one code revision"):
        mod._layout_revision(run, "done", pdir=pdir)
