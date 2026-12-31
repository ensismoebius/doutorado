#!/usr/bin/env python3
"""What the per-signal DTWPT level did to the EEG authentication cells (ch. 9).

Compares two result directories under the SAME seed rule, network, folds, and candidates:
  - level-4 side:  results/thesis/pflvl4  (18 profiles x 3 repetitions = 54 units)
  - chosen-level:  results/thesis/pfneuron (pfn_base_*/pfn_ann_*/pfbxn_base_*/pfbxn_ann_*,
                   output layer) for DSNN/ANN, and results/thesis/{perfold,pfbiomex} cosine
                   for the cosine control.

selection.score_hidden_layer may differ ONLY between pflvl4 (False) and pfneuron (True),
because the output-layer search is identical (660 folds verified bit-identical).

Usage (from software/nn):
    python3 scripts/analysis/thesis_eeg_level_effect.py \\
        --level4-results results/thesis/pflvl4 \\
        --results results/thesis \\
        --out results/thesis/eeg_level_effect.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pipeline"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
from parameter_decisions import require_current_profiles  # noqa: E402
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
REPS = tuple(range(_PARAMS.get("experiment.seed.repeats")))
FOLDS = tuple(range(_PARAMS.get("experiment.folds.outer")))
TOLERANCE = 0.005  # another kind of processor moves the autoencoders a little (14_thesis_autoencoder_choice.py)

# (phase_label, l4_prefix, now_subdir, now_prefix, sources)
CELL_SPECS = (
    ("perfold", "pfl4", "pfneuron", "pfn_base", "dsnn", ("eegpron", "eegimag")),
    ("perfold", "pfl4", "pfneuron", "pfn_ann", "ann", ("eegpron", "eegimag")),
    ("perfold", "pfl4", "perfold", "pf01_cosine", "cosine", ("eegpron", "eegimag")),
    ("pfbiomex", "pfbxl4", "pfneuron", "pfbxn_base", "dsnn", ("eegpron",)),
    ("pfbiomex", "pfbxl4", "pfneuron", "pfbxn_ann", "ann", ("eegpron",)),
    ("pfbiomex", "pfbxl4", "pfbiomex", "pfbx01_cosine", "cosine", ("eegpron",)),
)


def _strip_dtwpt_level(obj):
    if isinstance(obj, dict):
        return {k: (_strip_dtwpt_level(v) if k != "dtwpt_level" else "<level>") for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_dtwpt_level(x) for x in obj]
    return obj


def _verify_pair_compatible(d4: dict, dn: dict, label: str, allow_hidden_diff: bool) -> None:
    cfg4 = d4.get("config", {})
    cfgn = dn.get("config", {})
    r4 = cfg4.get("experiment", {}).get("seed_rule")
    rn = cfgn.get("experiment", {}).get("seed_rule")
    if r4 != rn:
        raise SystemExit(f"[eeg-level] {label}: seed_rule mismatch ({r4!r} vs {rn!r})")
    for section in ("classifier", "training", "selection"):
        a = _strip_dtwpt_level(cfg4.get(section))
        b = _strip_dtwpt_level(cfgn.get(section))
        if section == "selection" and allow_hidden_diff and isinstance(a, dict) and isinstance(b, dict):
            a = {k: v for k, v in a.items() if k != "score_hidden_layer"}
            b = {k: v for k, v in b.items() if k != "score_hidden_layer"}
        if a != b:
            raise SystemExit(f"[eeg-level] {label}: {section} differs between level-4 and chosen-level runs")
    fm4 = d4.get("results", [{}])[0].get("fold_models", [])
    fmn = dn.get("results", [{}])[0].get("fold_models", [])
    if [int(x["fold"]) for x in fm4] != list(FOLDS) or [int(x["fold"]) for x in fmn] != list(FOLDS):
        raise SystemExit(f"[eeg-level] {label}: expected folds {list(FOLDS)}")
    # The same training speakers: the PCA and the autoencoders do not read the DTWPT, so their D_penalized,
    # measured on the fold's training speakers, has to be the same on both sides.
    without_level = [i for i, c in enumerate(cfg4["selection"]["extractor_candidates"])
                     if c["feature_extraction"]["strategy"] != "handcrafted"]
    if not without_level:
        raise SystemExit(f"[eeg-level] {label}: no candidate without a level, so the folds cannot be compared")
    for x4, xn in zip(fm4, fmn, strict=True):
        a, b = ([x["selection"]["extractors"][i]["d_penalized"] for i in without_level] for x in (x4, xn))
        worst = max(abs(p - q) for p, q in zip(a, b, strict=True))
        if worst > TOLERANCE:
            raise SystemExit(f"[eeg-level] {label} fold {x4['fold']}: the training speakers differ "
                             f"(D_penalized of the same extractor differs by {worst:.4f})")


def _load_3reps(l4_dir: str, res_dir: str, now_sub: str, p4: str, pnow: str,
                kind: str, src: str, text: str, phase: str) -> tuple[float, float]:
    eer4, eern = [], []
    allow_hidden = now_sub == "pfneuron"
    for rep in REPS:
        f4 = os.path.join(l4_dir, f"e05_e05_{p4}_{kind}_{src}_{text}_rep{rep}_summary.json")
        fn = os.path.join(res_dir, now_sub, f"e05_e05_{pnow}_{src}_{text}_rep{rep}_summary.json")
        if not os.path.isfile(f4) or not os.path.isfile(fn):
            raise SystemExit(f"[eeg-level] missing summary pair for rep{rep}: {f4} / {fn}")
        require_current_profiles([f4, fn])
        with open(f4, encoding="utf-8") as fh:
            d4 = json.load(fh)
        with open(fn, encoding="utf-8") as fh:
            dn = json.load(fh)
        _verify_pair_compatible(d4, dn, f"{phase}/{kind}/{src}/{text}/rep{rep}", allow_hidden)
        eer4.append(float(d4["results"][0]["mean_eer"]))
        eern.append(float(dn["results"][0]["mean_eer"]))
    return statistics.mean(eer4), statistics.mean(eern)


def main(argv=None) -> int:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[1] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level4-results", required=True, help="directory holding the pflvl4 summaries")
    ap.add_argument("--results", required=True, help="results/thesis directory")
    ap.add_argument("--out", required=True, help="output CSV path")
    args = ap.parse_args(argv)

    l4_dir = os.path.abspath(args.level4_results)
    res_dir = os.path.abspath(args.results)
    rows = []
    for phase, p4, now_sub, pnow, kind, sources in CELL_SPECS:
        pf = "pf01" if phase == "perfold" else "pfbx01"
        for src in sources:
            for text in ("dep", "indep"):
                e4, en = _load_3reps(l4_dir, res_dir, now_sub, p4, pnow, kind, src, text, phase)
                rows.append([phase, f"e05_{pf}_{kind}_{src}_{text}", f"{e4:.6f}", f"{en:.6f}"])
    if len(rows) != 18:
        raise SystemExit(f"[eeg-level] expected 18 rows, got {len(rows)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "cell", "eer_level4", "eer_now"])
        w.writerows(rows)
    print(f"[eeg-level] verified {len(rows)} cells (3 reps each) -> {args.out}")
    _dm.record("eeg_level_effect")
    return 0


if __name__ == "__main__":
    sys.exit(main())
