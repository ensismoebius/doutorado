"""Unit tests for 19_thesis_ubm_reference.py (Part 19 Section A)."""
from __future__ import annotations

import csv
import importlib.util
import json
import pathlib
import sqlite3
import sys
import zlib

import numpy as np
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
MOD_PATH = NN / "scripts/pipeline/thesis/19_thesis_ubm_reference.py"
_spec = importlib.util.spec_from_file_location("ubm_ref", MOD_PATH)
assert _spec and _spec.loader
ubm = importlib.util.module_from_spec(_spec)
sys.modules["ubm_ref"] = ubm
_spec.loader.exec_module(ubm)


def test_eer_tie_handling_matches_cpp_eer_from_trials() -> None:
    # All tied scores must give 0.5 (never genuine-before-impostor bias).
    assert ubm.compute_eer(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.5)
    assert ubm.compute_eer(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])) == pytest.approx(0.5)
    # Separated untied scores give 0.0; inverted give 1.0.
    assert ubm.compute_eer(np.array([2.0, 3.0]), np.array([-1.0, -2.0])) == pytest.approx(0.0)
    assert ubm.compute_eer(np.array([-2.0, -3.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)


def test_quiet_10pct_mask_is_always_nonempty() -> None:
    # Even a constant-amplitude signal where 30 dB VAD keeps 100% has a non-empty quietest 10%.
    sig = np.ones(ubm.FS, dtype=np.float32) * 0.5
    feats, vad, quiet = ubm.extract_mfcc_vad_quiet(sig)
    assert feats.shape[1] == 38
    assert vad.all()
    assert quiet.any()
    assert quiet.sum() == int(np.ceil(len(feats) * ubm.QUIET_FRACTION))


def test_verify_fold_cosine_eer_refuses_mismatch() -> None:
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    got = ubm.verify_fold_cosine_eer(vecs, [0, 1], {10: 0, 11: 1}, [2, 3], [10, 11], 0.0, "ok")
    assert got == pytest.approx(0.0)
    with pytest.raises(ValueError, match="do not match thesis"):
        ubm.verify_fold_cosine_eer(vecs, [0, 1], {10: 0, 11: 1}, [2, 3], [10, 11], 0.5, "bad")


def test_run_compare_uses_summaries_and_refuses_bad_seed_rule(tmp_path: pathlib.Path) -> None:
    co = tmp_path / "ubm_reference_coretto.csv"
    bx = tmp_path / "ubm_reference_biomex.csv"
    pf = tmp_path / "perfold"
    pfbx = tmp_path / "pfbiomex"
    pf.mkdir()
    pfbx.mkdir()
    out_csv = tmp_path / "tests.csv"
    out_json = tmp_path / "report.json"

    fields = ["base", "text", "repeat", "fold", "seed_rule", "ubm256_cms", "ubm256_nocms", "ubm256_quiet_nocms"]
    for base, path in (("coretto", co), ("biomex", bx)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for text in ("dep", "indep"):
                for rep in range(3):
                    for fold in range(5):
                        w.writerow({
                            "base": base, "text": text, "repeat": rep, "fold": fold,
                            "seed_rule": "mixed-v2",
                            "ubm256_cms": f"{0.20 + 0.01 * fold:.6f}",
                            "ubm256_nocms": f"{0.18 + 0.01 * fold:.6f}",
                            "ubm256_quiet_nocms": f"{0.48:.6f}",
                        })

    def write_summaries(seed_rule: str) -> None:
        for base, prefix, rdir in (("coretto", "pf01", pf), ("biomex", "pfbx01", pfbx)):
            for clf in ("dsnn", "ann", "cosine"):
                for text in ("dep", "indep"):
                    for rep in range(3):
                        stem = f"e05_e05_{prefix}_{clf}_voice_{text}_rep{rep}"
                        (rdir / f"{stem}_summary.json").write_text(
                            json.dumps({"config": {"experiment": {"seed_rule": seed_rule}}}), encoding="utf-8"
                        )
                        with (rdir / f"{stem}_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
                            w = csv.DictWriter(fh, fieldnames=["fold", "eer"])
                            w.writeheader()
                            for fold in range(5):
                                w.writerow({"fold": fold, "eer": 0.35 + 0.005 * fold})

    write_summaries("mixed-v2")
    tests = ubm.run_compare(co, bx, out_csv, out_json, perfold_results=pf, pfbiomex_results=pfbx, table=tmp_path / "table.csv")
    assert len(tests) == 12
    assert out_csv.is_file() and out_json.is_file()
    assert all(0.0 <= r["p_holm"] <= 1.0 for r in tests)
    table = list(csv.reader((tmp_path / "table.csv").open(encoding="utf-8")))
    assert table[1] == ["Pressel Coretto", "vistos", "0.2200", "0.2000", "0.3600", "0.3600", "0.3600"] and len(table) == 5
    exploratory = json.loads(out_json.read_text(encoding="utf-8"))["exploratory"]
    assert len(exploratory["nocms_tests"]) == 12 and exploratory["nocms_tests"][0]["ubm_mean"] == pytest.approx(0.20)
    # Every quiet EER is 0.48: no variance, so there is no test, and nothing may be called significant.
    assert [r["p_holm"] for r in exploratory["quiet_nocms_vs_chance"]] == [1.0] * 4

    # Refuse wrong seed_rule
    write_summaries("additive-v1")
    with pytest.raises(ValueError, match="seed_rule"):
        ubm.run_compare(co, bx, out_csv, out_json, perfold_results=pf, pfbiomex_results=pfbx, table=tmp_path / "table.csv")


def test_default_output_paths_are_separate_per_base() -> None:
    co = ubm.NN / "results/thesis/ubm_reference/ubm_reference_coretto.csv"
    bx = ubm.NN / "results/thesis/ubm_reference/ubm_reference_biomex.csv"
    assert co != bx


def test_load_baselines_from_summaries_and_refusals(tmp_path: pathlib.Path) -> None:
    pf = tmp_path / "perfold"
    bx = tmp_path / "pfbiomex"
    pf.mkdir()
    bx.mkdir()

    def write_all(seed_rule: str | None = "mixed-v2", drop_fold: int | None = None) -> None:
        for base, prefix, rdir in (("coretto", "pf01", pf), ("biomex", "pfbx01", bx)):
            for clf in ("dsnn", "ann", "cosine"):
                for text in ("dep", "indep"):
                    for rep in (0, 1, 2):
                        stem = f"e05_e05_{prefix}_{clf}_voice_{text}_rep{rep}"
                        cfg = {"experiment": {}} if seed_rule is None else {"experiment": {"seed_rule": seed_rule}}
                        (rdir / f"{stem}_summary.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
                        with (rdir / f"{stem}_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
                            w = csv.DictWriter(fh, fieldnames=["fold", "eer"])
                            w.writeheader()
                            for f in range(5):
                                if drop_fold is not None and base == "coretto" and clf == "cosine" and text == "dep" and rep == 0 and f == drop_fold:
                                    continue
                                w.writerow({"fold": f, "eer": 0.30 + 0.01 * f})

    write_all("mixed-v2")
    got = ubm.load_baselines_from_summaries(pf, bx)
    assert len(got) == 2 * 3 * 2 * 3 * 5

    # Missing seed_rule refused
    write_all(None)
    with pytest.raises(ValueError, match="seed_rule"):
        ubm.load_baselines_from_summaries(pf, bx)

    # Wrong seed_rule refused
    write_all("additive-v1")
    with pytest.raises(ValueError, match="seed_rule"):
        ubm.load_baselines_from_summaries(pf, bx)

    # Missing fold refused
    write_all("mixed-v2", drop_fold=4)
    with pytest.raises(ValueError, match="expected folds 0..4"):
        ubm.load_baselines_from_summaries(pf, bx)

    # Fold list different from UBM dump refused
    write_all("mixed-v2")
    partial = {(b, t, r, f) for b in ("coretto", "biomex") for t in ("dep", "indep") for r in range(3) for f in range(4)}
    with pytest.raises(ValueError, match="not in UBM CSVs"):
        ubm.load_baselines_from_summaries(pf, bx, expected_folds=partial)


def _small_coretto(path: pathlib.Path) -> list[dict]:
    """Two speakers whose trial numbers overlap, as in the real base; returns what the C++ dump would say."""
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE modalities(id, name); INSERT INTO modalities VALUES (1, 'Pronounced'), (2, 'Imagined');"
                      "CREATE TABLE trial(id, subject_id, modality_id, original_row);"
                      "CREATE TABLE audio_samples(trial_id, audio_row, samples);")
    rng, expected, trial = np.random.default_rng(0), [], 0
    for speaker, first_row in ((1, 5), (2, 4)):  # speaker 2 holds the lowest trial number
        for k in range(3):
            trial += 1
            blob = rng.normal(size=ubm.FS // 10).astype(np.float32).tobytes()
            con.execute("INSERT INTO trial VALUES (?, ?, 1, ?)", (trial, speaker, first_row + k))
            con.execute("INSERT INTO audio_samples VALUES (?, ?, ?)", (trial, k, blob))
            expected.append({"subject_id": speaker, "text": "a", "voice_values": len(blob) // 4, "voice_crc32": zlib.crc32(blob)})
    con.commit()
    con.close()
    return expected


def test_recordings_are_read_in_the_order_of_the_thesis_program(tmp_path: pathlib.Path) -> None:
    expected = _small_coretto(tmp_path / "database.sqlite")
    speakers, speech, quiet = ubm.load_voice_mfcc("coretto", tmp_path, expected)
    assert speakers.tolist() == [1, 1, 1, 2, 2, 2] and len(speech) == len(quiet) == 6
    swapped = [expected[1], expected[0], *expected[2:]]  # two recordings of ONE speaker: only the voice tells
    for wrong in (swapped, expected[:-1], [*expected, expected[0]]):
        with pytest.raises(ValueError, match="thesis"):
            ubm.load_voice_mfcc("coretto", tmp_path, wrong)


def test_the_proof_needs_every_fold_equal(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(1)
    speakers = np.repeat(np.arange(6), 5)
    vecs = rng.normal(size=(30, 4)) + speakers[:, None] * 0.3
    with (tmp_path / "v.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "subject_id", "stimulus", "text", *(f"f{d}" for d in range(4))])
        w.writerows([i, speakers[i], 1, "a", *map(repr, map(float, v))] for i, v in enumerate(vecs))
    folds, eers = [], {}
    for text in ("dep", "indep"):
        for rep in range(3):
            for fold in range(5):
                test = [i for i in range(30) if speakers[i] in (fold, fold + 1)]
                enrol = {str(s): next(i for i in test if speakers[i] == s) for s in (fold, fold + 1)}
                probes = [i for i in test if i not in enrol.values()]
                train = [i for i in range(30) if i not in test]
                folds.append({"text": text, "repeat": rep, "fold": fold, "seed": 42 + rep, "train_idx": train,
                              "enrol_idx": enrol, "probe_idx": probes})
                eers[text, rep, fold] = ubm.cosine_eer(vecs, train, {int(k): v for k, v in enrol.items()}, probes,
                                                       [speakers[i] for i in probes])
    (tmp_path / "folds.json").write_text(json.dumps(
        {"seed_rule": "mixed-v2", "samples": [{"subject_id": int(s)} for s in speakers], "folds": folds}), encoding="utf-8")

    def write_program_results(change: float) -> None:
        for text in ("dep", "indep"):
            for rep in range(3):
                stem = tmp_path / f"e05_proof_coretto_{text}_rep{rep}"
                pathlib.Path(f"{stem}_summary.json").write_text(json.dumps({"config": {"experiment": {"seed_rule": "mixed-v2"}}}), encoding="utf-8")
                with open(f"{stem}_metrics.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["fold", "eer"])
                    w.writerows([f, f"{eers[text, rep, f] + (change if (text, rep, f) == ('indep', 2, 4) else 0):.6f}"] for f in range(5))

    write_program_results(0.0)
    assert ubm.prove("coretto", tmp_path / "folds.json", tmp_path / "v.csv", tmp_path) == 30
    write_program_results(0.001)
    with pytest.raises(ValueError, match="do not match thesis"):
        ubm.prove("coretto", tmp_path / "folds.json", tmp_path / "v.csv", tmp_path)


def test_the_profiles_of_the_proof_offer_one_extractor(tmp_path: pathlib.Path) -> None:
    ubm.write_proof_profiles(tmp_path)
    for base in ("coretto", "biomex"):
        fixed = json.loads((tmp_path / f"proof_{base}_features.json").read_text(encoding="utf-8"))
        for text, mode in (("dep", "dependent"), ("indep", "independent")):
            run = json.loads((tmp_path / f"proof_{base}_{text}.json").read_text(encoding="utf-8"))
            assert run["selection"]["extractor_candidates"] == [{"feature_extraction": fixed["feature_extraction"]}]
            assert run["classifier"]["type"] == "cosine" and run["classifier"]["text_mode"] == mode
            assert run["dataset"]["results_dir"] == str(tmp_path) and run["dataset"]["root"] == fixed["dataset"]["root"]
