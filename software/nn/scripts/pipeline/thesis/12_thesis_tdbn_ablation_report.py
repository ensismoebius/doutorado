#!/usr/bin/env python3
"""12_thesis_tdbn_ablation_report.py — the verdict of the tdBN ablation (profiles/pftdbn).

WHY. tdBN (Zheng et al., AAAI 2021) was off in every thesis run (training.batch_normalization
"none" since the July profiles), and the logs could not say whether that hurt the DSNN: they
record one spike rate pooled over every LIF layer. Decided 2026-12-17.

PRE-REGISTERED 2026-12-17, BEFORE ANY RUN (with 00_thesis_generate_profiles.py, "tdBN ablation"):
  cells    the 22 per-fold DSNN cells without degradation: Coretto, 7 sources x dep/indep
           (pftd_<arm>_<src>_<text>); BIOMEX-DB, 4 sources x dep/indep (pfbxtd_...). Two arms,
           none and tdbn (alpha 1), one deploy, otherwise identical profiles (pinned by
           test_thesis_phase_scripts.py).
  test     per cell, the test EER of the tdbn arm against the none arm (pfn_base_*/pfbxn_base_*
           in pfneuron, which are identical to pftd_none_*/pfbxtd_none_* except for
           selection.score_hidden_layer, saving 352.73 core-hours): Nadeau-Bengio corrected
           t on the 15 (repetition, fold) pairs (12_thesis_tdbn_ablation.sh); Holm over the 22
           cells, one family.
  verdict  "running without tdBN hurt the DSNN" if at least one cell has
           delta = EER(tdbn) - EER(none) < 0 with p_holm < 0.05. The thesis's DSNN results must
           then be re-examined; whether to re-run them is the author's decision.
           "tdBN hurt the DSNN" if at least one cell has delta > 0 with p_holm < 0.05.
           "no effect detected" if no cell has p_holm < 0.05.
           The two first can both hold (cells that disagree); every significant cell is listed.
  described, not tested
           per LIF layer (input LIF, then each residual block), the test-pass spike rate and the
           share of neurons that never spiked, over the fold models of each arm; the final
           training loss of each arm; and the none arm against the 2026-11-19 runs it repeats
           (perfold pf01_dsnn_*, pfbiomex pfbx01_dsnn_*): the mean EER difference per cell, a
           reproducibility check of the re-run, not part of the verdict.

Outputs (--out-dir): tdbn_ablation_cells.csv, tdbn_ablation_layers.csv,
tdbn_ablation_verdict.json; and --tables-dir/tdbn_ablation.csv, the thesis table. Refused rather than skipped: a missing cell, summary or metric.

Usage (from software/nn, after 12_thesis_tdbn_ablation.sh):
    python3 scripts/pipeline/thesis/12_thesis_tdbn_ablation_report.py \\
        --results-dir results/thesis/pftdbn \\
        --perfold-results results/thesis/perfold --pfbiomex-results results/thesis/pfbiomex \\
        --out-dir results/thesis/pftdbn_report \\
        --tables-dir ../../documentation/00-thesis/monography/tables
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lib")))
import thesis_parameters as _tp  # noqa: E402

ALPHA = _tp.load().get("report.statistics.alpha")
CORETTO_SOURCES = ("voice", "eegpron", "eegimag", "earlypron", "earlyimag", "latepron", "lateimag")
BIOMEX_SOURCES = ("voice", "eegpron", "earlypron", "latepron")
TEXTS = ("dep", "indep")
ARMS = ("none", "tdbn")
# The names the other tables of chapter 4 use (thesis_build_phase01_auth_tables.py).
BASE_LABEL = {"pftd": "Pressel Coretto", "pfbxtd": "BIOMEX-DB"}
SOURCE_LABEL = {"voice": "Voz", "eegpron": "EEG (fala pronunciada)",
                "eegimag": "EEG (fala imaginada)", "earlypron": "Fusão precoce (pronunciada)",
                "earlyimag": "Fusão precoce (imaginada)", "latepron": "Fusão tardia (pronunciada)",
                "lateimag": "Fusão tardia (imaginada)"}
TEXT_LABEL = {"dep": "vistos", "indep": "não vistos"}
# (prefix in pftdbn, none-arm prefix in pfneuron, the 2026-11-19 prefix it repeats, its results directory argument)
BASES = (("pftd", "pfn_base", "pf01_dsnn", "perfold_results", CORETTO_SOURCES),
         ("pfbxtd", "pfbxn_base", "pfbx01_dsnn", "pfbiomex_results", BIOMEX_SOURCES))


def cells():
    for prefix, base_prefix, old, old_dir, sources in BASES:
        for text in TEXTS:
            for src in sources:
                yield prefix, base_prefix, old, old_dir, src, text


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def verdict(rows):
    """The pre-registered reading of the per-cell rows (delta, p_holm)."""
    helps = [r["cell"] for r in rows if r["p_holm"] < ALPHA and r["delta"] < 0]
    hurts = [r["cell"] for r in rows if r["p_holm"] < ALPHA and r["delta"] > 0]
    if helps and hurts:
        text = "cells disagree: running without tdBN hurt the DSNN in some, tdBN hurt it in others"
    elif helps:
        text = "running without tdBN hurt the DSNN"
    elif hurts:
        text = "tdBN hurt the DSNN"
    else:
        text = "no effect detected"
    return {"verdict": text, "tdbn_better_cells": helps, "tdbn_worse_cells": hurts}


def read_significance(results_dir, prefix, base_prefix, src, text):
    path = os.path.join(results_dir, f"significance_tdbn_{prefix}_{src}_{text}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"[tdbn] {path} is missing: run 12_thesis_tdbn_ablation.sh first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    want = f"e05_{prefix}_tdbn_{src}_{text}"
    want_ref = {f"e05_{prefix}_none_{src}_{text}", f"e05_{base_prefix}_{src}_{text}"}
    rows = [r for r in rows if r["condition"] == want]
    if len(rows) != 1 or rows[0]["reference"] not in want_ref:
        raise SystemExit(f"[tdbn] {path}: expected one row, {want} against the none arm")
    r = rows[0]
    if r["p_value"] == "" or r["n_folds_ref"] != "15" or r["n_folds_cond"] != "15":
        raise SystemExit(f"[tdbn] {path}: no test on 15 paired folds ({r['note']!r})")
    return float(r["mean_ref"]), float(r["mean_cond"]), float(r["delta_mean"]), float(r["p_value"])


def summaries(results_dir, run_tag_stem):
    paths = sorted(glob.glob(os.path.join(results_dir, f"e05_e05_{run_tag_stem}_rep[0-9]_summary.json")))
    if len(paths) != 3:
        raise SystemExit(f"[tdbn] {results_dir}: {len(paths)} summaries of {run_tag_stem}, expected 3")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from parameter_decisions import require_same_seed_rule
    require_same_seed_rule(paths, "12_tdbn")
    out = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if len(d["results"]) != 1:
            raise SystemExit(f"[tdbn] {p}: expected one result")
        out.append(d["results"][0])
    return out


def mean_eer(results_dir, run_tag_stem):
    vals = [r["mean_eer"] for r in summaries(results_dir, run_tag_stem)]
    return sum(vals) / len(vals)


def fold_models(results_dir, run_tag_stem):
    models = [fm for r in summaries(results_dir, run_tag_stem) for fm in r["fold_models"]]
    if len(models) != 15:
        raise SystemExit(f"[tdbn] {run_tag_stem}: {len(models)} fold models, expected 15")
    for fm in models:
        for key in ("test_layer_spike_rate", "test_layer_silent_share", "final_train_loss"):
            if key not in fm:
                raise SystemExit(f"[tdbn] {run_tag_stem} fold {fm['fold']}: no {key} (a binary "
                                 f"older than the per-layer statistics?)")
    return models


def main(argv=None):
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--pfneuron-results", default=None,
                    help="Directory holding pfn_base_*/pfbxn_base_* summaries (default: sibling pfneuron/ of --results-dir). "
                         "Used as the none arm when pftd_none_*/pfbxtd_none_* are omitted.")
    ap.add_argument("--perfold-results", required=True)
    ap.add_argument("--pfbiomex-results", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tables-dir", required=True)
    args = ap.parse_args(argv)
    if args.pfneuron_results is None:
        args.pfneuron_results = os.path.join(os.path.dirname(os.path.normpath(args.results_dir)), "pfneuron")

    rows = []
    layer_acc = {}
    for prefix, base_prefix, old, old_dir, src, text in cells():
        cell = f"{prefix}_{src}_{text}"
        m_none, m_tdbn, delta, p = read_significance(args.results_dir, prefix, base_prefix, src, text)
        old_eer = mean_eer(getattr(args, old_dir), f"{old}_{src}_{text}")
        loss = {}
        for arm in ARMS:
            if arm == "none":
                # Prefer pfn_base_*/pfbxn_base_* from pfneuron (identical except score_hidden_layer=True).
                none_dir, none_stem = args.results_dir, f"{prefix}_none_{src}_{text}"
                if not glob.glob(os.path.join(none_dir, f"e05_e05_{none_stem}_rep[0-9]_summary.json")):
                    none_dir, none_stem = args.pfneuron_results, f"{base_prefix}_{src}_{text}"
                models = fold_models(none_dir, none_stem)
            else:
                models = fold_models(args.results_dir, f"{prefix}_{arm}_{src}_{text}")
            loss[arm] = sum(fm["final_train_loss"] for fm in models) / len(models)
            for fm in models:
                for i, (rate, silent) in enumerate(zip(fm["test_layer_spike_rate"],
                                                       fm["test_layer_silent_share"])):
                    acc = layer_acc.setdefault((prefix, arm, i), [])
                    acc.append((rate, silent))
        rows.append({"cell": cell, "eer_none": m_none, "eer_tdbn": m_tdbn, "delta": delta,
                     "p_value": p, "train_loss_none": loss["none"],
                     "train_loss_tdbn": loss["tdbn"], "eer_2026_11_19": old_eer,
                     "rerun_minus_2026_11_19": m_none - old_eer})
    for r, ph in zip(rows, holm([r["p_value"] for r in rows])):
        r["p_holm"] = ph
        r["significant_0.05"] = int(ph < ALPHA)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "tdbn_ablation_cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "tdbn_ablation_layers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base", "arm", "layer", "n_fold_models", "mean_rate", "mean_silent_share",
                    "max_silent_share"])
        for (prefix, arm, i), acc in sorted(layer_acc.items()):
            w.writerow([prefix, arm, "input" if i == 0 else f"block{i}", len(acc),
                        sum(a for a, _ in acc) / len(acc), sum(s for _, s in acc) / len(acc),
                        max(s for _, s in acc)])
    with open(os.path.join(args.tables_dir, "tdbn_ablation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base", "source", "text", "eer_none", "eer_tdbn", "delta", "p_value", "p_holm"])
        for (prefix, _, _, _, src, text), r in zip(cells(), rows):
            w.writerow([BASE_LABEL[prefix], SOURCE_LABEL[src], TEXT_LABEL[text],
                        f"{r['eer_none']:.4f}", f"{r['eer_tdbn']:.4f}", f"{r['delta']:+.4f}",
                        f"{r['p_value']:.3f}", f"{r['p_holm']:.3f}"])
    v = verdict(rows)
    v.update({"cells": len(rows), "alpha": ALPHA, "family": "Holm over the 22 cells"})
    if any(math.isnan(r["p_value"]) for r in rows):
        raise SystemExit("[tdbn] a p-value is NaN")
    with open(os.path.join(args.out_dir, "tdbn_ablation_verdict.json"), "w") as f:
        json.dump(v, f, indent=2)
        f.write("\n")
    _dm.record("tdbn_report")
    print(f"[tdbn] {v['verdict']} ({len(rows)} cells, Holm, alpha {ALPHA})")


if __name__ == "__main__":
    main()
