#!/usr/bin/env python3
"""Synthetic tests for 17_thesis_skip_report.py and 18_thesis_snorm_report.py.

Reads real profile names directly from src/experiments/thesis/profiles/ (never invented stems).
"""
from __future__ import annotations

import csv
import importlib
import json
import pathlib
import sys
import tempfile
import numpy as np

NN = pathlib.Path(__file__).resolve().parents[2]
PROFILES = NN / "src/experiments/thesis/profiles"
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(NN / "scripts/pipeline/thesis"))

from parameter_decisions import DecisionError  # noqa: E402

skip_mod = importlib.import_module("17_thesis_skip_report")
snorm_mod = importlib.import_module("18_thesis_snorm_report")


def _write_unit(
    rdir: pathlib.Path,
    stem: str,
    rep: int,
    eers: list[float],
    inner_eers: list[float],
    snorms: list[dict] | None = None,
    write_metrics: bool = True,
) -> None:
    fold_models = []
    for f in range(5):
        fm = {
            "fold": f,
            "epochs_run": 10,
            "final_train_loss": 0.5,
            "test_layer_silent_share": [0.1],
            "energy": {"spikes": 12.0},
            "selection": {
                "grid": [{"mean_inner_eer": inner_eers[f], "mean_inner_eer_snorm": inner_eers[f] - 0.01}],
                "grid_index": 0,
            },
            "network": {"layer": "output"},
        }
        if snorms is not None:
            fm["snorm"] = snorms[f]
        fold_models.append(fm)
    summary = {
        "config": {"experiment": {"seed_rule": "mixed-v2"}},
        "results": [{"fold_models": fold_models}],
    }
    (rdir / f"e05_e05_{stem}_rep{rep}_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if write_metrics:
        with (rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["fold", "eer"])
            for f, e in enumerate(eers):
                w.writerow([f, e])


def _real_skip_stems() -> set[str]:
    return {p.stem for p in (PROFILES / "pfskip").glob("*.json")}


def _real_perfold_stems(phase: str) -> set[str]:
    return {p.stem for p in (PROFILES / phase).glob("*.json")}


def _make_skip_fixture(rdir: pathlib.Path, effect_b8: float = 0.0, trap: bool = False) -> None:
    real = _real_skip_stems()
    rng = np.random.default_rng(123)
    seen = set()
    for prefix, base, sources in skip_mod.BASES:
        for net in skip_mod.NETWORKS:
            for src in sources:
                for text in skip_mod.TEXTS:
                    for arm, b in skip_mod.OPTIONS:
                        stem = skip_mod._profile_stem(prefix, net, src, text, b, arm)
                        assert stem in real, f"invented pfskip stem: {stem}"
                        seen.add(stem)
                        for rep in skip_mod.REPS:
                            noise = rng.normal(0.0, 0.005, size=5)
                            base_eer = 0.30 + noise
                            base_inner = 0.30 + noise
                            if b == 8 and arm == "plain" and effect_b8 != 0.0:
                                base_eer = base_eer + effect_b8
                            if trap:
                                if b == 8 and arm == "plain":
                                    base_eer = np.full(5, 0.05) + rng.normal(0.0, 0.001, 5)
                                    base_inner = np.full(5, 0.90)
                                elif b == 2 and arm == "skip":
                                    base_eer = np.full(5, 0.40) + rng.normal(0.0, 0.001, 5)
                                    base_inner = np.full(5, 0.05)
                                else:
                                    base_inner = np.full(5, 0.50)
                            _write_unit(rdir, stem, rep, base_eer.tolist(), base_inner.tolist())
    assert seen == real, f"missing pfskip profiles: {real - seen}"


def _make_snorm_fixture(pf: pathlib.Path, pfbx: pathlib.Path, effect: float = 0.0) -> None:
    real_pf = _real_perfold_stems("perfold")
    real_bx = _real_perfold_stems("pfbiomex")
    rng = np.random.default_rng(456)
    for base, prefix, rdir, sources, real in (
        ("coretto", "pf01", pf, snorm_mod.CORETTO_SOURCES, real_pf),
        ("biomex", "pfbx01", pfbx, snorm_mod.BIOMEX_SOURCES, real_bx),
    ):
        for clf in snorm_mod.CLFS:
            for src in sources:
                for text in snorm_mod.TEXTS:
                    stem = f"{prefix}_{clf}_{src}_{text}"
                    assert stem in real, f"invented clean stem: {stem}"
                    for rep in snorm_mod.REPS:
                        raw = 0.35 + rng.normal(0.0, 0.005, size=5)
                        sn = raw - effect + rng.normal(0.0, 0.002, size=5)
                        snorms = [
                            {"eer_snorm": float(sn[f]), "auc_snorm": 0.7, "eer_znorm": float(sn[f]), "eer_tnorm": float(sn[f]), "mean_cohort_score": 0.1, "constant_cohorts": 0}
                            for f in range(5)
                        ]
                        _write_unit(rdir, stem, rep, raw.tolist(), raw.tolist(), snorms)
    for base, prefix, rdir, real in (
        ("coretto", "pf01_dysph", pf, real_pf),
        ("biomex", "pfbx01_dysph", pfbx, real_bx),
    ):
        for src in snorm_mod.WHISPER_SOURCES:
            for scope in snorm_mod.WHISPER_SCOPES:
                for lvl in snorm_mod.WHISPER_LEVELS:
                    stem = f"{prefix}_{src}_{scope}_l{lvl}"
                    assert stem in real, f"invented whisper stem: {stem}"
                    for rep in snorm_mod.REPS:
                        raw = 0.40 + rng.normal(0.0, 0.005, size=5)
                        sn = raw - effect + rng.normal(0.0, 0.002, size=5)
                        snorms = [
                            {"eer_snorm": float(sn[f]), "auc_snorm": 0.65, "eer_znorm": float(sn[f]), "eer_tnorm": float(sn[f]), "mean_cohort_score": 0.05, "constant_cohorts": 0}
                            for f in range(5)
                        ]
                        _write_unit(rdir, stem, rep, raw.tolist(), raw.tolist(), snorms)


def test_skip_planted_effect_trap_and_labels() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        rdir, out, tbl = root / "pfskip", root / "out", root / "tables"
        rdir.mkdir()
        _make_skip_fixture(rdir, effect_b8=0.10, trap=True)
        rep = skip_mod.run_report(rdir, out, tbl)
        assert rep["units"] == 540
        assert rep["selection_pick_counts"]["skip_B2"] == 300
        assert rep["selection_pick_counts"]["plain_B8"] == 0
        with (tbl / "skip_test.csv").open(encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["base", "network", "blocks", "eer_skip", "eer_plain", "delta", "p_value", "p_holm"]
        assert rows[1][0] == "Pressel Coretto"
        assert rows[1][1] == "Rede de pulsos (DSNN)"
        with (tbl / "skip_depth.csv").open(encoding="utf-8") as fh:
            drows = list(csv.reader(fh))
        assert drows[0] == ["base", "network", "blocks", "eer_b", "eer_b1", "delta", "p_value", "p_holm"]

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        rdir, out, tbl = root / "pfskip", root / "out", root / "tables"
        rdir.mkdir()
        _make_skip_fixture(rdir, effect_b8=0.12, trap=False)
        rep = skip_mod.run_report(rdir, out, tbl)
        b8_rows = [r for r in rep["test1_shortcut"] if r["blocks"] == 8]
        assert all(r["delta"] > 0.08 and r["p_holm"] < 0.05 and r["verdict"] == "helps" for r in b8_rows)


def test_skip_no_effect_and_refusals() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        rdir, out, tbl = root / "pfskip", root / "out", root / "tables"
        rdir.mkdir()
        _make_skip_fixture(rdir, effect_b8=0.0, trap=False)
        rep = skip_mod.run_report(rdir, out, tbl)
        assert rep["verdict_shortcut"] == "no effect detected"
        # Missing metrics.csv must refuse (no fallback to summary).
        mpath = next(rdir.glob("*_metrics.csv"))
        mpath.unlink()
        try:
            skip_mod.run_report(rdir, out, tbl)
            raise AssertionError("Expected DecisionError on missing metrics CSV")
        except DecisionError:
            pass


def test_snorm_real_names_labels_and_refusals() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        pf, pfbx = root / "perfold", root / "pfbiomex"
        pf.mkdir()
        pfbx.mkdir()
        _make_snorm_fixture(pf, pfbx, effect=0.08)
        rep = snorm_mod.run_report(pf, pfbx, root / "out", root / "tables")
        assert rep["verdict_clean"] == "S-norm helps"
        assert rep["verdict_whisper"] == "S-norm helps"
        with (root / "tables/snorm_test.csv").open(encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["voice", "base", "classifier", "source", "eer_raw", "eer_snorm", "change", "p_holm"]
        assert rows[1][:4] == ["limpa", "Pressel Coretto", "DSNN", "todas"]
        assert len(rows) == 1 + 6 + 12
        assert '"' not in (root / "tables/snorm_test.csv").read_text(encoding="utf-8")  # LaTeX's csvreader drops a quoted row in silence
        for row in rows[1:]:  # what a reader computes from the two printed columns; the fixture's S-norm errs less
            assert abs(float(row[5]) - float(row[4]) - float(row[6])) < 1e-9 and float(row[6]) < 0
        # Missing metrics.csv must refuse (no fallback to summary).
        next(pf.glob("*_metrics.csv")).unlink()
        try:
            snorm_mod.run_report(pf, pfbx, root / "out", root / "tables")
            raise AssertionError("Expected DecisionError on missing metrics CSV")
        except DecisionError:
            pass

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        pf, pfbx = root / "perfold", root / "pfbiomex"
        pf.mkdir()
        pfbx.mkdir()
        _make_snorm_fixture(pf, pfbx, effect=0.0)
        rep = snorm_mod.run_report(pf, pfbx, root / "out", root / "tables")
        assert rep["verdict_clean"] == "no effect detected"
        assert rep["verdict_whisper"] == "no effect detected"

    try:
        snorm_mod.require_snorm_cell({"hidden_layer": {"cohort_zero_embeddings": 2, "snorm": None}}, "test", hidden=True)
        raise AssertionError("Expected DecisionError on silent cohort")
    except DecisionError:
        pass


if __name__ == "__main__":
    test_skip_planted_effect_trap_and_labels()
    test_skip_no_effect_and_refusals()
    test_snorm_real_names_labels_and_refusals()
    print("OK: all skip and snorm report synthetic tests passed (real profile names verified)")
