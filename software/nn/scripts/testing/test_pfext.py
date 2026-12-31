"""Tests for pfext pre-registered report (24_), choices builder (25_), and AE-only equivalence."""
import csv
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
THESIS = NN / "scripts/pipeline/thesis"
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(THESIS))

def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, THESIS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

rep24 = _load("rep24", "24_thesis_extractor_fragility_report.py")
ch25 = _load("ch25", "25_thesis_pfext_choices.py")


def test_verdict_rules_exhaustive_all_36():
    sig_pos = {"p_holm": 0.01, "delta": 0.10}
    sig_neg = {"p_holm": 0.01, "delta": -0.10}
    ns_pos = {"p_holm": 0.50, "delta": 0.05}
    assert rep24._base_contrast_verdict(sig_pos, sig_pos) == "more fragile"
    assert rep24._base_contrast_verdict(sig_neg, sig_neg) == "less fragile"
    assert rep24._base_contrast_verdict(sig_pos, ns_pos) == "partial (more fragile)"
    assert rep24._base_contrast_verdict(ns_pos, sig_neg) == "partial (less fragile)"
    assert rep24._base_contrast_verdict(sig_pos, sig_neg) == "contradictory"
    assert rep24._base_contrast_verdict(ns_pos, ns_pos) == "no effect detected"
    states = ("more fragile", "partial (more fragile)", "no effect detected",
              "partial (less fragile)", "less fragile", "contradictory")
    pos = {"more fragile", "partial (more fragile)"}
    neg = {"less fragile", "partial (less fragile)"}
    checked = 0
    for a in states:
        for b in states:
            got = rep24._overall_verdict([a, b])
            if a == b == "more fragile":
                want = "supported"
            elif a == b == "less fragile":
                want = "opposite"
            elif a == b == "no effect detected":
                want = "no effect detected"
            elif "contradictory" in (a, b) or ({a, b} & pos and {a, b} & neg):
                want = "contradictory"
            elif {a, b} & pos:
                want = "partial support"
            else:
                want = "partial opposite"
            assert got == want, f"({a!r}, {b!r}): got {got!r}, want {want!r}"
            checked += 1
    assert checked == 36


def _write_unit(rdir: pathlib.Path, stem: str, rep: int, eers: list[float], label: str) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    fms = [{"fold": f, "selection": {"extractor_index": 0, "extractors": [{"label": label}]}} for f in range(5)]
    (rdir / f"e05_e05_{stem}_rep{rep}_summary.json").write_text(
        json.dumps({"config": {"experiment": {"seed_rule": "mixed-v2"}}, "results": [{"fold_models": fms}]}),
        encoding="utf-8",
    )
    with (rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "eer"])
        for f, e in enumerate(eers):
            w.writerow([f, e])


def test_24_report_planted_fragility_effect(tmp_path):
    res = tmp_path / "results/thesis"
    rng = np.random.default_rng(7)
    for base in ("coretto2017", "biomex2021"):
        for fam in ("hc", "ae", "pca"):
            subdir, stem = rep24.CLEAN_RUNS[(base, fam)]
            for rep in range(3):
                clean = (0.28 + rng.normal(0.0, 0.004, 5)).tolist()
                _write_unit(res / subdir, stem, rep, clean, f"{fam}-label")
                _write_unit(res / "pfext", f"{rep24.WHISPER_PREFIX[base]}_{fam}_clean", rep, clean, f"{fam}-label")
                for scope in ("probes", "test"):
                    bump = 0.14 if fam == "ae" else 0.02
                    w_eers = (np.array(clean) + bump + rng.normal(0.0, 0.004, 5)).tolist()
                    _write_unit(res / "pfext", f"{rep24.WHISPER_PREFIX[base]}_{fam}_{scope}_l100", rep, w_eers, f"{fam}-label")
    report = rep24.run_report(res, tmp_path / "out", tmp_path / "tables")
    assert report["verdicts_overall"]["ae_vs_hc"] == "supported"
    assert report["verdicts_overall"]["pca_vs_hc"] == "no effect detected"
    assert (tmp_path / "tables/extractor_fragility.csv").is_file()
    assert "mean_whisper_probes" in report["described"]["coretto2017:ae"]
    assert "mean_clean_eer" in report["described"]["coretto2017:ae"]
    # Clean scoring mismatch > 1e-6 must refuse.
    bad_m = res / "pfext/e05_e05_pfext_hc_clean_rep0_metrics.csv"
    bad_m.write_text(bad_m.read_text().replace("0,", "0,0.999999 #").splitlines()[0] + "\n0,0.99\n1,0.2\n2,0.2\n3,0.2\n4,0.2\n", encoding="utf-8")
    with pytest.raises(rep24.DecisionError, match="clean score-only EER"):
        rep24.run_report(res, tmp_path / "out2", tmp_path / "tables2")
    # Missing clean scoring unit must refuse.
    bad_m.unlink()
    with pytest.raises(rep24.DecisionError, match="Missing summary or metrics CSV"):
        rep24.run_report(res, tmp_path / "out3", tmp_path / "tables3")


def test_biomex_ae_only_list_chooses_same_extractor_all_15_folds():
    pdir = NN / "results/thesis/pfneuron"
    for rep in range(3):
        d = json.loads((pdir / f"e05_e05_pfbxn_base_voice_dep_rep{rep}_summary.json").read_text(encoding="utf-8"))
        cands = d["config"]["selection"]["extractor_candidates"]
        ae_idx = [i for i, c in enumerate(cands) if c["feature_extraction"]["strategy"] == "autoencoder"]
        for fm in d["results"][0]["fold_models"]:
            sel = fm["selection"]
            w_idx = int(sel["extractor_index"])
            assert cands[w_idx]["feature_extraction"]["strategy"] == "autoencoder"
            assert min(ae_idx, key=lambda i: sel["extractors"][i]["d_penalized"]) == w_idx
