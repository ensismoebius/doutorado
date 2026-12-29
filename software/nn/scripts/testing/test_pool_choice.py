#!/usr/bin/env python3
"""Synthetic tests for 20_thesis_pool_choice.py (uses real profile names)."""
from __future__ import annotations

import csv
import importlib
import json
import pathlib
import sys
import tempfile

NN = pathlib.Path(__file__).resolve().parents[2]
PROFILES = NN / "src/experiments/thesis/profiles"
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(NN / "scripts/pipeline/thesis"))

from parameter_decisions import DecisionError  # noqa: E402

pool_mod = importlib.import_module("20_thesis_pool_choice")


def _write_unit(
    nn_root: pathlib.Path,
    rdir: pathlib.Path,
    stem: str,
    phase: str,
    arm: str,
    blocks: int | None,
    rep: int,
    inner_out: float,
    inner_hid: float | None,
    test_out: float,
    test_hid: float | None,
    seed_rule: str = "mixed-v2",
    net: str = "dsnn",
    abs_model: bool = False,
    bad_config: bool = False,
    wavelet: str = "haar",
) -> None:
    fms = []
    for f in range(5):
        out_m = rdir / f"models/{stem}/fold_{f}.bin"
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_bytes(f"out:{stem}:{rep}:{f}".encode())
        hid_m = rdir / f"models/{stem}_hidden/fold_{f}.bin"
        hid_m.parent.mkdir(parents=True, exist_ok=True)
        hid_m.write_bytes(f"hid:{stem}:{rep}:{f}".encode())

        out_m_str = str(out_m.resolve()) if not abs_model else f"/outside/not_in_nn/{stem}/fold_{f}.bin"
        hid_m_str = str(hid_m.resolve())
        gp = {
            "hidden_width": 128,
            "residual_blocks": blocks if blocks is not None else 1,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "mean_inner_eer": inner_out,
        }
        sel = {
            "extractors": [{"label": "handcrafted-lfcc", "d_penalized": 1.0}],
            "extractor_index": 0,
            "grid": [gp],
            "grid_index": 0,
        }
        fm = {"fold": f, "model_path": out_m_str, "selection": sel}
        if phase == "pfneuron":
            gp["mean_inner_eer_hidden"] = inner_hid
            sel["hidden_grid_index"] = 0
            fm["hidden_layer"] = {"eer": test_hid, "model_path": hid_m_str}
        fms.append(fm)

    if phase == "pfneuron":
        exp = dict(pool_mod.EXPECTED_PFN_SPEC[arm])
        sc = True
        rbs = [0, 1, 2]
        if bad_config:
            if net == "dsnn":
                exp["surrogate"] = "wrong_shape"
            else:
                exp["activation"] = "wrong_act"
    else:
        sc = (arm == "skip")
        rbs = [blocks]
        exp = {"surrogate": "exponential", "membrane_reset": "zero", "snn_time_steps": 16} if net == "dsnn" else {"activation": "relu"}

    trn = {k: exp[k] for k in ("surrogate", "membrane_reset", "snn_time_steps", "activation") if k in exp}
    cfg = {
        "experiment": {"seed_rule": seed_rule},
        "classifier": {"type": net, "residual_shortcut": sc},
        "training": trn,
        "selection": {"residual_blocks": rbs, "extractor_candidates": [{"feature_extraction": {"strategy": "handcrafted", "handcrafted": {"wavelet": wavelet}}}]},
    }
    (rdir / f"e05_e05_{stem}_rep{rep}_summary.json").write_text(
        json.dumps({"run_tag": f"e05_{stem}_rep{rep}", "config": cfg, "results": [{"fold_models": fms}]}),
        encoding="utf-8",
    )
    with (rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "eer"])
        for f in range(5):
            w.writerow([f, test_out])


def _populate(
    nn_root: pathlib.Path,
    pfn_dir: pathlib.Path,
    skip_dir: pathlib.Path,
    hidden_wins: bool = False,
    nan_first: bool = False,
    all_tie: bool = False,
    bad_seed_one: bool = False,
    bad_config_one: bool = False,
    abs_path_one: bool = False,
) -> None:
    real_pfn = {p.stem for p in (PROFILES / "pfneuron").glob("*.json")}
    real_skip = {p.stem for p in (PROFILES / "pfskip").glob("*.json")}
    for base, pfn_prefix, skip_prefix, sources, single_sources in pool_mod.BASES:
        for src in sources:
            has_skip = src in single_sources
            for text in pool_mod.TEXTS:
                for net in pool_mod.NETWORKS:
                    for arm in pool_mod.PFN_ARMS[net]:
                        stem = f"{pfn_prefix}_{arm}_{src}_{text}"
                        assert stem in real_pfn, f"invented pfneuron stem: {stem}"
                        for rep in pool_mod.REPS:
                            i_out, i_hid = (0.30, 0.30) if all_tie else (0.35, 0.36)
                            t_out, t_hid = 0.35, 0.36
                            if hidden_wins and arm == "subtract":
                                i_out, i_hid = 0.40, 0.08  # hidden wins by inner EER
                                t_out, t_hid = 0.05, 0.45  # trap: output had better test EER
                            if nan_first and arm in ("base", "ann"):
                                i_out = float("nan")
                            sr = "additive-v1" if (bad_seed_one and stem.endswith("voice_dep") and rep == 0 and arm == "subtract") else "mixed-v2"
                            bc = bad_config_one and stem.endswith("voice_dep") and rep == 0 and arm == "base"
                            ap = abs_path_one and stem.endswith("voice_dep") and rep == 0 and arm == "base"
                            _write_unit(nn_root, pfn_dir, stem, "pfneuron", arm, None, rep, i_out, i_hid, t_out, t_hid, sr, net, ap, bc)
                    if has_skip:
                        for s_arm, blocks in pool_mod.PFSKIP_OPTIONS:
                            stem = pool_mod._skip_stem(skip_prefix, net, src, text, s_arm, blocks)
                            assert stem in real_skip, f"invented pfskip stem: {stem}"
                            for rep in pool_mod.REPS:
                                i_out = 0.30 if all_tie else 0.42
                                _write_unit(nn_root, skip_dir, stem, "pfskip", s_arm, blocks, rep, i_out, None, 0.42, None, "mixed-v2", net)


def main() -> None:
    # 1. Hidden layer wins + pool sizes + stale model file detection.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, hidden_wins=True)
        res = pool_mod.build_pool(pfn, sk, out, nn_root=r, write_decisions=True)
        assert res["n_choices"] == 660
        c_voice = res["choices"]["coretto2017/voice/dep/dsnn/rep0/fold0"]
        assert c_voice["arm"] == "pfneuron:subtract:hidden" and c_voice["layer"] == "hidden"
        assert c_voice["pool_size"] == 23
        assert res["choices"]["coretto2017/voice/dep/ann/rep0/fold0"]["pool_size"] == 15
        assert res["choices"]["coretto2017/earlypron/dep/dsnn/rep0/fold0"]["pool_size"] == 14
        assert res["choices"]["coretto2017/earlypron/dep/ann/rep0/fold0"]["pool_size"] == 6
        assert not pathlib.Path(c_voice["summary_path"]).is_absolute()
        assert not pathlib.Path(c_voice["model_path"]).is_absolute()
        assert (r / "results/decisions/pfneuron.json").is_file()
        assert (r / "results/decisions/pfskip.json").is_file()
        pool_mod.verify_choices_file(out / "fold_choices.json", nn_root=r)

        # Stale winning model file must be refused.
        w_model = r / c_voice["model_path"]
        w_model.write_bytes(b"corrupted")
        try:
            pool_mod.verify_choices_file(out / "fold_choices.json", nn_root=r)
            raise AssertionError("expected DecisionError on stale model file")
        except DecisionError:
            pass

    # 2. Ties: initial config, output before hidden.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, all_tie=True)
        res = pool_mod.build_pool(pfn, sk, out, nn_root=r)
        assert set(res["win_counts"].keys()) == {"pfneuron:base:output", "pfneuron:ann:output"}, res["win_counts"]

    # 3. NaN first must be refused.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, nan_first=True)
        try:
            pool_mod.build_pool(pfn, sk, out, nn_root=r)
            raise AssertionError("expected DecisionError on NaN inner EER")
        except DecisionError:
            pass

    # 4. Name and config disagree must be refused.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, bad_config_one=True)
        try:
            pool_mod.build_pool(pfn, sk, out, nn_root=r)
            raise AssertionError("expected DecisionError on config mismatch")
        except DecisionError:
            pass

    # 5. Path outside software/nn must be refused.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, abs_path_one=True)
        try:
            pool_mod.build_pool(pfn, sk, out, nn_root=r)
            raise AssertionError("expected DecisionError on path outside nn root")
        except DecisionError:
            pass

    # 6. Mixed seed rule must be refused.
    with tempfile.TemporaryDirectory() as td:
        r = pathlib.Path(td)
        pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
        pfn.mkdir(parents=True); sk.mkdir(parents=True)
        _populate(r, pfn, sk, bad_seed_one=True)
        try:
            pool_mod.build_pool(pfn, sk, out, nn_root=r)
            raise AssertionError("expected DecisionError on mixed seed rule")
        except DecisionError:
            pass

    # 7. A shortcut network that read another vector (other extractor, or another training of it) stops the choice:
    #    it may not leave the pool in silence.
    for change in (lambda c, s: c["extractor_candidates"][0]["feature_extraction"]["handcrafted"].update(wavelet="db4"),
                   lambda c, s: s["extractors"][0].update(d_penalized=1.2)):
        with tempfile.TemporaryDirectory() as td:
            r = pathlib.Path(td)
            pfn, sk, out = r / "results/thesis/pfneuron", r / "results/thesis/pfskip", r / "results/thesis/pool_choice"
            pfn.mkdir(parents=True); sk.mkdir(parents=True)
            _populate(r, pfn, sk)
            path = next(iter(sorted(sk.glob("*pfbxskip_dsnn_voice_dep_b2_plain_rep0_summary.json"))))
            d = json.loads(path.read_text(encoding="utf-8"))
            for fm in d["results"][0]["fold_models"]:
                change(d["config"]["selection"], fm["selection"])
            path.write_text(json.dumps(d), encoding="utf-8")
            try:
                pool_mod.build_pool(pfn, sk, out, nn_root=r)
                raise AssertionError("expected DecisionError on networks that read different vectors")
            except DecisionError as e:
                assert "one vector" in str(e), e

    print("OK: all part-14c pool choice tests passed (real profile names, hidden layer, NaN, config check, relative paths, stale model)")


if __name__ == "__main__":
    main()
