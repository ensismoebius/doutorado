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


def test_real_pfskip_pfneuron_pflvl4_markers():
    results = NN / "results/thesis"
    skip_new, skip_old = mod._layout_revision(results / "pfskip", "done", pdir=PROFILES / "pfskip")
    assert (skip_new, skip_old) == ("de237b25/54bae656f6f9", "e41ba42f/a7a01f1869c9")
    assert mod._layout_revision(results / "pfneuron", "done", pdir=PROFILES / "pfneuron") == ("de237b25/54bae656f6f9", None)
    assert mod._layout_revision(results / "pflvl4", "done", pdir=PROFILES / "pflvl4") == ("de237b25/54bae656f6f9", None)


def test_swapped_pfskip_revisions_are_refused(tmp_path):
    pdir = PROFILES / "pfskip"
    run = _make_done(tmp_path, "pfskip", [
        ("pfbxskip_ann_voice_dep_b0.rep0", "e41ba42f/a7a01f1869c9"),
        ("pfbxskip_ann_eegpron_dep_b0.rep0", "de237b25/54bae656f6f9"),
    ])
    with pytest.raises(SystemExit, match=r"pfbxskip_ann_eegpron_dep_b0\.rep0"):
        mod._layout_revision(run, "done", pdir=pdir)


def test_distinct_models_used_counts_unique_and_refuses_missing(tmp_path):
    import json

    res_root = tmp_path / "results/thesis"
    run = res_root / "perfold"
    other = res_root / "pfneuron/models"
    run.mkdir(parents=True)
    other.mkdir(parents=True)
    model_file = other / "m0.bin"
    model_file.write_bytes(b"ok")
    rel = "results/thesis/pfneuron/models/m0.bin"
    (run / "e05_net_summary.json").write_text(json.dumps({
        "config": {"classifier": {"type": "dsnn"}},
        "results": [{"fold_models": [{"fold": 0, "model_path": rel}, {"fold": 1, "model_path": rel}]}],
    }), encoding="utf-8")
    (run / "e05_cos_summary.json").write_text(json.dumps({
        "config": {"classifier": {"type": "cosine"}},
        "results": [{"fold_models": [{"fold": 0, "model_path": "results/thesis/missing.bin"}]}],
    }), encoding="utf-8")
    assert mod._distinct_models_used(run, res_root) == 1
    model_file.unlink()
    with pytest.raises(SystemExit, match="does not exist"):
        mod._distinct_models_used(run, res_root)
    (run / "e05_net_summary.json").write_text(json.dumps({
        "config": {"classifier": {"type": "dsnn"}},
        "results": [{"fold_models": [{"fold": 2}]}],
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"fold 2: missing model_path"):
        mod._distinct_models_used(run, res_root)


def test_snorm_report_rejects_missing_or_unknown_network_layer():
    sn_spec = importlib.util.spec_from_file_location("snorm_report", THESIS_SCRIPTS / "18_thesis_snorm_report.py")
    sn = importlib.util.module_from_spec(sn_spec)
    sn_spec.loader.exec_module(sn)
    assert sn._inner_eer_layer({"network": {"layer": "output"}}, "out") == "output"
    assert sn._inner_eer_layer({"network": {"layer": "hidden"}}, "hid") == "hidden"
    with pytest.raises(sn.DecisionError, match="missing network block"):
        sn._inner_eer_layer({}, "old")
    with pytest.raises(sn.DecisionError, match="missing or invalid network.layer"):
        sn._inner_eer_layer({"network": {}}, "missing_layer")
    with pytest.raises(sn.DecisionError, match="missing or invalid network.layer"):
        sn._inner_eer_layer({"network": {"layer": "middle"}}, "bad_layer")

