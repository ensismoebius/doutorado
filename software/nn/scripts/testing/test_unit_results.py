import json
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(NN / "scripts/pipeline/thesis"))
import unit_results  # noqa: E402


def profile(path, tag="p", repeats=1, classifier="cosine", degraded=False):
    path.write_text(json.dumps({
        "experiment": {"run_tag": tag, "repeats": repeats},
        "classifier": {"type": classifier},
        "degradation": {"enabled": degraded},
    }))


def marker(run, name, revision):
    path = run / ".done" / f"{name}.done"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(revision)
    return path


def test_missing_marker_and_results_for_one_unit(tmp_path):
    run, profiles = tmp_path / "phase", tmp_path / "profiles"
    run.mkdir(); profiles.mkdir()
    profile(profiles / "p.json", repeats=3)
    m = marker(run, "p", "rev")
    assert unit_results.revisions(run, profiles) == ("rev", None)
    assert [p.name for p in unit_results.missing([m], profiles)] == ["e05_p_rep0_summary.json", "e05_p_rep1_summary.json", "e05_p_rep2_summary.json"]
    (run / "e05_p_rep0_summary.json").write_text("{}")
    assert [p.name for p in unit_results.missing([m], profiles)] == ["e05_p_rep1_summary.json", "e05_p_rep2_summary.json"]
    m.unlink()
    assert unit_results.missing([m], profiles) == [m]


def test_one_repetition_unit_only_requires_that_repetition(tmp_path):
    run, profiles = tmp_path / "phase", tmp_path / "profiles"
    run.mkdir(); profiles.mkdir()
    profile(profiles / "p.json", repeats=3)
    m = marker(run, "p.rep1", "rev")
    assert [p.name for p in unit_results.missing([m], profiles)] == ["e05_p_rep1_summary.json"]


def test_one_revision_and_declared_revisions_by_kind(tmp_path):
    run, profiles = tmp_path / "perfold", tmp_path / "profiles"
    run.mkdir(); profiles.mkdir()
    profile(profiles / "train.json", classifier="cosine")
    profile(profiles / "score.json", classifier="dsnn", degraded=True)
    old, new = unit_results.SPLIT_REVISIONS["perfold"]
    train = marker(run, "train", old)
    score = marker(run, "score", new)
    assert unit_results.revisions(run, profiles) == (new, old)
    train.write_text(new)
    score.write_text(old)
    with pytest.raises(unit_results.UnitError):
        unit_results.revisions(run, profiles)


def test_undeclared_and_empty_revisions_are_rejected(tmp_path):
    run, profiles = tmp_path / "perfold", tmp_path / "profiles"
    run.mkdir(); profiles.mkdir()
    profile(profiles / "train.json", classifier="cosine")
    profile(profiles / "score.json", classifier="dsnn", degraded=True)
    old, _ = unit_results.SPLIT_REVISIONS["perfold"]
    marker(run, "train", old)
    marker(run, "score", "unlisted")
    with pytest.raises(unit_results.UnitError):
        unit_results.revisions(run, profiles)
    for path in (run / ".done").glob("*.done"):
        path.unlink()
    marker(run, "train", "")
    with pytest.raises(unit_results.UnitError):
        unit_results.revisions(run, profiles)
