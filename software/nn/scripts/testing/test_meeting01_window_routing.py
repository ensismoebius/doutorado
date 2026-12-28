"""Tests for automatic per-fold window routing (Part 22) across 02, 03, 04, and 09."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
M01 = NN / "scripts/pipeline/meeting01"
sys.path.insert(0, str(M01))
import meeting01_results as mr  # noqa: E402
import meeting01_window_choices as wc  # noqa: E402


def _make_tree(tmp: pathlib.Path):
    loso = tmp / "results/meeting01"
    win = tmp / "results/meeting01_window"
    dec = tmp / "results/decisions"
    for d in (loso, win, dec):
        d.mkdir(parents=True)
    inp = tmp / "results/val.json"
    inp.write_text("ok", encoding="utf-8")
    rel = "results/val.json"
    sha = hashlib.sha256(f"{rel}\0{hashlib.sha256(b'ok').hexdigest()}\n".encode()).hexdigest()
    cells = {
        "fsdd/fold2": {"window_size": 64},
        "fsdd/fold3": {"window_size": 256},
        "eegmmidb/fold2": {"window_size": 64},
        "eegmmidb/fold3": {"window_size": 256},
    }
    wpath = dec / "window.json"
    wpath.write_text(json.dumps({
        "decision": "window", "inputs": [rel], "inputs_sha256": sha, "cells": cells,
    }), encoding="utf-8")
    for ds, fold in (("fsdd", 2), ("fsdd", 3), ("eegmmidb", 2), ("eegmmidb", 3)):
        (loso / f"meeting01_loso_{ds}_fold{fold}_per_window_errors.csv").write_text("v=256\n", encoding="utf-8")
        if fold == 2:
            (win / f"meeting01_window64_{ds}_fold{fold}_per_window_errors.csv").write_text("v=64\n", encoding="utf-8")
    return loso, win, wpath


def test_routed_fold_files_reads_64_and_ignores_256(tmp_path: pathlib.Path) -> None:
    loso, win, wpath = _make_tree(tmp_path)
    wmap = wc.load_window_map(wpath, root=tmp_path)
    rows = wc.routed_fold_files(loso, "meeting01_loso", r"per_window_errors\.csv", window_dir=win, wmap=wmap)
    by_key = {(ds, f): (p, m) for p, ds, f, _, _, _, m in rows}
    assert by_key[("fsdd", 2)][1] == 64
    assert by_key[("eegmmidb", 2)][1] == 64
    assert by_key[("fsdd", 3)][1] == 256
    assert by_key[("eegmmidb", 3)][1] == 256

    def read_all():
        r = wc.routed_fold_files(loso, "meeting01_loso", r"per_window_errors\.csv", window_dir=win, wmap=wmap)
        return {(ds, f): p.read_text(encoding="utf-8") for p, ds, f, _, _, _, _ in r}

    before = read_all()
    # Mutating the 256 file of fsdd/fold2 (which chose 64) must NOT change anything.
    (loso / "meeting01_loso_fsdd_fold2_per_window_errors.csv").write_text("v=256-MUTATED\n", encoding="utf-8")
    assert read_all() == before

    # Mutating the 64 file of fsdd/fold2 MUST change the routed output.
    (win / "meeting01_window64_fsdd_fold2_per_window_errors.csv").write_text("v=64-MUTATED\n", encoding="utf-8")
    after = read_all()
    assert after != before
    assert after[("fsdd", 2)] == "v=64-MUTATED\n"


def test_no_dead_window_choices_flag_in_02_03_04_09() -> None:
    for name in (
        "02_meeting01_build_loso_paper_data.py",
        "03_meeting01_pca_mean_baselines.py",
        "04_meeting01_significance_tests.py",
        "09_meeting01_energy_breakeven.py",
    ):
        txt = (M01 / name).read_text(encoding="utf-8")
        assert "--window-choices" not in txt, f"{name} still has dead --window-choices flag"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, M01 / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_main_mutation_routing_all_five_scripts(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end mutation test calling main() of 02, 03, 04, 09, and 10.

    Two headline folds (fsdd/fold2, eegmmidb/fold2) choose M=64; the rest choose M=256.
    Mutating the M=256 run of fsdd/fold2 must NOT change any script's output.
    Mutating the M=64 run of fsdd/fold2 MUST change every script's output.
    """
    import csv
    import numpy as np
    import meeting01_results as mr

    m02 = _load_mod("m02_p22b", "02_meeting01_build_loso_paper_data.py")
    m03 = _load_mod("m03_p22b", "03_meeting01_pca_mean_baselines.py")
    m04 = _load_mod("m04_p22b", "04_meeting01_significance_tests.py")
    m09 = _load_mod("m09_p22b", "09_meeting01_energy_breakeven.py")
    m10 = _load_mod("m10_p22b", "10_meeting01_learning_curves.py")

    # 02_ calls require_applied({"window"}) against repo results/decisions/window.json;
    # keep the test isolated inside tmp_path.
    monkeypatch.setattr(m02, "require_applied", lambda _names: None)

    loso = tmp_path / "results/meeting01"
    win = tmp_path / "results/meeting01_window"
    dec = tmp_path / "results/decisions"
    out_root = tmp_path / "out"
    for d in (loso, win, dec, out_root):
        d.mkdir(parents=True)

    # Four folds (0..3) per dataset for fsdd and eegmmidb: folds 0,1 are dev/design-informed;
    # folds 2,3 are headline (>=2 groups for 04_). Fold 2 chooses 64; all others choose 256.
    datasets = ("fsdd", "eegmmidb")
    n_folds = 4
    n_runs = 2
    # As in the real profiles (11_meeting01_window_profiles.py): the latent width and the bounds of the SNN-AE's
    # width follow the window, and the window test's profile names itself.
    latent_at_256 = {"fsdd": 4, "eegmmidb": 8}

    def scaled(value: int, win_size: int) -> int:
        assert value * win_size % 256 == 0
        return value * win_size // 256

    def make_cfg(ds: str, fold: int, win_size: int) -> dict:
        cfg = mr.synthetic_run_config(fold, baselines=("ann-ae",))
        cfg["experiment"]["run_tag"] = "meeting01_loso" if win_size == 256 else f"meeting01_window{win_size}"
        cfg["experiment"]["repeats"] = n_runs
        cfg["experiment"]["seed"] = 42
        cfg["experiment"]["seed_deterministic"] = False
        cfg["dataset"]["results_dir"] = "results/meeting01" if win_size == 256 else "results/meeting01_window"
        cfg["dataset"]["window_size"] = win_size
        cfg["dataset"]["cv_num_folds"] = n_folds
        cfg["dataset"]["sources"] = [
            {"name": "fsdd", "window_size": win_size, "latent_dim": scaled(4, win_size), "cv_num_folds": n_folds,
             "sample_rate": 8000, "max_windows_per_recording": 0,
             "loso_max_train_windows": 100, "loso_max_val_windows": 20, "loso_max_test_windows": 20},
            {"name": "eegmmidb", "window_size": win_size, "latent_dim": scaled(8, win_size), "cv_num_folds": n_folds,
             "sample_rate": 160, "max_windows_per_recording": 0,
             "loso_max_train_windows": 100, "loso_max_val_windows": 20, "loso_max_test_windows": 20},
        ]
        cfg["evaluation"]["datasets"] = [ds]
        cfg["evaluation"]["encodings"] = ["direct", "latency"]
        cfg["evaluation"]["ga"]["snn"]["time_steps_min"] = 4
        cfg["evaluation"]["ga"]["snn"]["time_steps_max"] = 8
        cfg["model"]["latent_dim"] = scaled(latent_at_256[ds], win_size)
        for bound, value in (("min_width", 4), ("max_width", 128)):
            cfg["evaluation"]["ga"]["snn"][bound] = scaled(value, win_size)
        return cfg

    rng = np.random.default_rng(20261228)
    meta_hdr = ["speaker_id", "recording_id", "window_id", "source_window_index", "valid_length"]

    def write_fold(folder: pathlib.Path, tag: str, ds: str, fold: int, win_size: int,
                   snn_mse: float, ann_mse: float, snn_width: int, snn_energy: float,
                   snn_epoch1_loss: float, train_fill_shift: float = 0.0) -> None:
        stem = f"{tag}_{ds}_fold{fold}"
        cfg = make_cfg(ds, fold, win_size)
        k = scaled(latent_at_256[ds], win_size)
        n_tr, n_va, n_te = 12, 6, 4
        parts = {}
        wid = fold * 1000
        for p_idx, (part, cnt) in enumerate((("train", n_tr), ("val", n_va), ("test", n_te))):
            x = rng.standard_normal((cnt, win_size)).astype(np.float32) + np.float32(train_fill_shift)
            meta = []
            for i in range(cnt):
                meta.append({
                    "speaker_id": fold * 10 + (0 if p_idx < 2 else (i % 2)),
                    "recording_id": fold * 100 + p_idx * 20 + i,
                    "window_id": wid,
                    "source_window_index": 0,
                    "valid_length": win_size,
                })
                wid += 1
            np.save(folder / f"{stem}_target_{part}_windows.npy", x)
            with (folder / f"{stem}_target_{part}_windows_meta.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=meta_hdr, lineterminator="\n")
                w.writeheader()
                w.writerows(meta)
            parts[part] = meta

        src_info = mr.resolve_source(cfg, ds)["source"]
        manifest = {
            "dataset": ds, "cv_fold": fold, "results_format": mr.RESULTS_FORMAT,
            "latent_dim": k, "window_size": win_size,
            "config": cfg, "source": src_info,
            "window_counts": {p: len(parts[p]) for p in ("train", "val", "test")},
            "recordings": {
                p: [{"recording_id": m["recording_id"], "window_count": 1} for m in parts[p]]
                for p in ("train", "val", "test")
            },
        }
        (folder / f"{stem}_split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        comp_cols = list(m02._COMPARATIVE_COLUMNS)
        syn_e = {
            "energy_nj": 1.0, "energy_nj_as_executed": 1.5, "arith_energy_nj": 0.3,
            "energy_ops_nj": 0.4, "energy_mem_nj": 0.6, "energy_nj_sram8k": 0.8,
            "energy_nj_sram32k": 1.1, "energy_nj_sram1m": 3.0, "mem_accesses": 10.0,
        }
        with (folder / f"{stem}_comparative_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=comp_cols, lineterminator="\n")
            w.writeheader()
            for run_id in range(1, n_runs + 1):
                for model, enc, mse_v, e_v in (
                    ("snn-ae", "latency", snn_mse + 0.01 * run_id, snn_energy),
                    ("ann-ae", "direct", ann_mse + 0.01 * run_id, 200.0),
                ):
                    row = {
                        "dataset": ds, "model": model, "encoding": enc,
                        "architecture": "dense", "run": run_id, "seed": 41 + run_id,
                        "split": "test", "cv_fold": fold,
                        "mse": f"{mse_v:.6f}", "mae": f"{mse_v:.6f}", "r2": "0.1",
                        "train_ms": "1000.0", "infer_ms": "1.0",
                        "param_count": "100", "macs": "1000", "acs": "0",
                        **{c: f"{val * e_v:.6g}" for c, val in syn_e.items()},
                        "energy_nj_encoder": f"{0.5 * e_v:.6g}",
                        "spike_rate": "0.25" if model == "snn-ae" else "nan",
                        "hidden_silent_share": "0.4" if model == "snn-ae" else "0.5",
                        "hidden_always_share": "0.1" if model == "snn-ae" else "nan",
                        "lif_v_th_mean": "0.9" if model == "snn-ae" else "nan",
                        "lif_v_th_min": "0.7" if model == "snn-ae" else "nan",
                        "lif_beta_mean": "0.8" if model == "snn-ae" else "nan",
                        "train_mse": f"{0.5 * mse_v + (0.2 if model == 'snn-ae' else 0.0):.6f}",
                    }
                    w.writerow(row)
                snn_sel = {
                    "architecture": "dense", "encoding": "latency",
                    "v_th": 1.0, "alpha": 0.9, "time_steps": 6,
                    "encoder_widths": [snn_width, k], "val_mse": snn_mse,
                }
                ann_sel = {
                    "copied_from": "snn-ae winner of the same (dataset, fold, run)",
                    "encoder_widths": [snn_width, k], "encoding": "direct", "val_mse": None,
                }
                for seg, sel in (("latency", snn_sel), ("ann-ae", ann_sel)):
                    (folder / f"{stem}_{seg}_run{run_id}_model_selection_manifest.json").write_text(
                        json.dumps({
                            "dataset": ds, "cv_fold": fold, "run_id": run_id,
                            "seed": 41 + run_id, "results_format": mr.RESULTS_FORMAT,
                            "test_speaker": str(fold), "selection_split": "val (speaker 9)",
                            "selected": sel,
                        }), encoding="utf-8",
                    )

        with (folder / f"{stem}_per_window_errors.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=mr.PW_HEADER, lineterminator="\n")
            w.writeheader()
            for run_id in range(1, n_runs + 1):
                for model, enc, mse_v in (
                    ("snn-ae", "latency", snn_mse + 0.01 * run_id),
                    ("ann-ae", "direct", ann_mse + 0.01 * run_id),
                ):
                    for idx, m in enumerate(parts["test"]):
                        w.writerow({
                            "model": model, "encoding": enc, "architecture": "dense",
                            "v_th": "0.00000000", "alpha": "0.00000000",
                            "run_id": str(run_id), "seed": str(41 + run_id),
                            "cv_fold": str(fold), "split": "test",
                            "speaker_id": str(m["speaker_id"]),
                            "recording_id": str(m["recording_id"]),
                            "window_id": str(m["window_id"]),
                            "source_window_index": "0",
                            "mse": f"{mse_v + 0.005 * (idx + 1):.8f}",
                            "mae": f"{mse_v + 0.005 * (idx + 1):.8f}",
                        })

        ev_lines = []
        for run_id in range(1, n_runs + 1):
            for role, cid, l1, l2 in (
                ("snn_final", f"snn_{run_id}", snn_epoch1_loss, snn_epoch1_loss * 0.5),
                ("ann_final", f"ann_{run_id}", 0.8, 0.4),
            ):
                ev_lines.append({"type": "config_begin", "config_id": cid})
                ev_lines.append({"type": "epoch", "config_id": cid, "epoch": 1, "train_loss": l1})
                ev_lines.append({"type": "epoch", "config_id": cid, "epoch": 2, "train_loss": l2})
                ev_lines.append({"type": "train_end", "config_id": cid, "epochs_run": 2})
                ev_lines.append({"type": "config_end", "config_id": cid, "role": role})
        (folder / f"{stem}_events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in ev_lines) + "\n", encoding="utf-8",
        )

    # Profile for 03_.
    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json.dumps({
        "experiment": {"run_tag": "meeting01_loso"}, "training": {},
        "dataset": {"window_size": 256, "sources": [
            {"name": "fsdd", "latent_dim": 4}, {"name": "eegmmidb", "latent_dim": 8},
        ]},
        "model": {"latent_dim": 4},
        "evaluation": {"datasets": ["fsdd", "eegmmidb"], "encodings": ["direct", "latency"]},
    }), encoding="utf-8")

    # Populate all 256 folds and the two chosen 64 folds.
    # Random Gaussian windows give PCA MSE ~1.0; put SNN > ANN > PCA so 04_'s findings() accepts.
    for ds in datasets:
        for fold in range(n_folds):
            write_fold(loso, "meeting01_loso", ds, fold, 256,
                       snn_mse=2.20, ann_mse=1.60, snn_width=59, snn_energy=500.0,
                       snn_epoch1_loss=1.2)
            if fold == 2:
                write_fold(win, "meeting01_window64", ds, fold, 64,
                           snn_mse=2.10, ann_mse=1.55, snn_width=40, snn_energy=400.0,
                           snn_epoch1_loss=1.0)

    inp_file = tmp_path / "results/val.json"
    inp_file.write_text("ok", encoding="utf-8")
    rel = "results/val.json"
    sha = hashlib.sha256(f"{rel}\0{hashlib.sha256(b'ok').hexdigest()}\n".encode()).hexdigest()
    cells = {
        f"{ds}/fold{f}": {"window_size": 64 if f == 2 else 256}
        for ds in datasets for f in range(n_folds)
    }
    (dec / "window.json").write_text(json.dumps({
        "decision": "window", "inputs": [rel], "inputs_sha256": sha, "cells": cells,
    }), encoding="utf-8")

    def run_all(tag: str) -> dict[str, str]:
        d02 = out_root / f"{tag}_02"
        d04 = out_root / f"{tag}_04"
        d09 = out_root / f"{tag}_09"
        d10 = out_root / f"{tag}_10"
        assert m03.main(["--results-dir", str(loso), "--run-tag", "meeting01_loso",
                         "--profile", str(prof_path)]) == 0
        assert m02.main(["--results-dir", str(loso), "--run-tag", "meeting01_loso",
                         "--data-dir", str(d02)]) == 0
        m04.RNG = np.random.default_rng(20260908)
        assert m04.main(["--results-dir", str(loso), "--run-tag", "meeting01_loso",
                         "--out-dir", str(d04)]) == 0
        assert m09.main(["--report", "--results-dir", str(loso), "--data-dir", str(d09)]) == 0
        assert m10.main(["--report", "--results-dir", str(loso), "--data-dir", str(d10)]) == 0
        return {
            "03": (win / "meeting01_window64_fsdd_fold2_per_window_errors.csv").read_text(encoding="utf-8"),
            "02": (d02 / "paper_loso_overview.csv").read_text(encoding="utf-8"),
            "04": (d04 / "meeting01_loso_significance.json").read_text(encoding="utf-8"),
            "09": (d09 / "paper_breakeven.tex").read_text(encoding="utf-8"),
            "10": ((d10 / "paper_loso_learning.tex").read_text(encoding="utf-8")
                   + (d10 / "paper_loso_learning_figure.tex").read_text(encoding="utf-8")),
        }

    base = run_all("base")

    # 1) Mutate the UNUSED 256 run of fsdd/fold2 -> NONE of the 5 outputs may change.
    write_fold(loso, "meeting01_loso", "fsdd", 2, 256,
               snn_mse=4.50, ann_mse=1.20, snn_width=99, snn_energy=9999.0,
               snn_epoch1_loss=9.9, train_fill_shift=5.0)
    mut256 = run_all("mut256")
    for k in ("03", "02", "04", "09", "10"):
        assert mut256[k] == base[k], f"script {k} changed when unused 256 fsdd/fold2 was mutated"

    # 2) Mutate the CHOSEN 64 run of fsdd/fold2 -> EVERY one of the 5 outputs must change.
    write_fold(win, "meeting01_window64", "fsdd", 2, 64,
               snn_mse=2.60, ann_mse=1.50, snn_width=24, snn_energy=1200.0,
               snn_epoch1_loss=3.3, train_fill_shift=2.5)
    mut64 = run_all("mut64")
    for k in ("03", "02", "04", "09", "10"):
        assert mut64[k] != base[k], f"script {k} did NOT change when chosen 64 fsdd/fold2 was mutated"


RECORDED = pathlib.Path(__file__).resolve().parent / "data"  # two real manifests, without the list of recordings


@pytest.mark.parametrize("change", [None, "window", "epochs", "max_width"])
def test_a_real_fold_of_the_window_test_is_the_main_comparison_scaled(tmp_path, change):
    """Two recorded manifests, one of each kind: made-up ones do not have every field the window profiles change."""
    loso, win = tmp_path / "results/meeting01", tmp_path / "results/meeting01_window"
    loso.mkdir(parents=True)
    win.mkdir()
    (loso / "meeting01_loso_fsdd_fold2_split_manifest.json").write_bytes((RECORDED / "meeting01_main_split_manifest.json").read_bytes())
    other = json.loads((RECORDED / "meeting01_window64_split_manifest.json").read_text(encoding="utf-8"))
    if change == "window":
        other["source"]["window_size"] = 128
    elif change == "epochs":
        other["config"]["training"]["epochs"] += 1
    elif change == "max_width":
        other["config"]["evaluation"]["ga"]["snn"]["max_width"] *= 2
    (win / "meeting01_window64_fsdd_fold2_split_manifest.json").write_text(json.dumps(other), encoding="utf-8")
    if change is None:
        config, datasets = mr.run_configuration(loso, "meeting01_loso", wmap={("fsdd", 2): 64})
        assert config["dataset"]["window_size"] == 256 and datasets["fsdd"]["windows"] == [64]
    else:
        with pytest.raises(mr.ResultsError):
            mr.run_configuration(loso, "meeting01_loso", wmap={("fsdd", 2): 64})
