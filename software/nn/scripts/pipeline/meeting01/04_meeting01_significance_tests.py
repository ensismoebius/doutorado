#!/usr/bin/env python3
"""04_meeting01_significance_tests.py — hierarchical significance analysis for the
nested-LOSO comparison.

Reads every  results/meeting01/<tag>_<dataset>_fold<f>_per_window_errors.csv  (written by
the meeting01 binary, with the mean / pca reference rows added by
03_meeting01_pca_mean_baselines.py) and compares each trained family against every other
model at four levels of aggregation, from the paper's primary estimand down to the
descriptive:

  group-level      (PRIMARY)  d_g = mean error of model m minus reference b on held-out
                              speaker or subject g, seeds averaged: mean(d_g), 95% Student t
                              interval over groups, one-sample t p, Holm across b, each d_g
                              printed. Groups, not recordings, are what a new user samples:
                              recordings of one subject share an effect (EEG ICC 0.33), so
                              recording-level precision is inflated. The t interval, not a
                              bootstrap: a percentile bootstrap undercovers at the 4 FSDD
                              speakers, and a rank test cannot reach 0.05 there (floor 2/2^n).
                              Subjects of one fold share their models, so the same interval is
                              also computed over FOLD means; that one has few points and is
                              wide, and the margin rule needs both inside.
  recording-level  (descriptive) d_r on recordings: bootstrap CI, Wilcoxon, Holm.
  window-level      (descriptive) paired bootstrap — explicitly pseudoreplicated.
  seed-level        (optimization robustness) one mean error per seed, paired by seed.

Effect size: absolute Delta = mean(d_r) and relative Delta / mean(E_{b,.}) * 100 %.

Pairing against a reference (mean, pca). A reference is fitted once, deterministically, on
train + val: it HAS no seed (03_ writes it with seed 0 to mark that). Every seed of a
family is therefore paired with the one reference error of the same window -- the window-
and seed-level comparisons against references used to pair on seed VALUE, found no common
seed, and returned nothing.

Coverage. Both sides of a comparison must cover exactly the same windows, and a family
must have every window under every one of its seeds. A missing fold, recording or seed
(a crashed fold, a fold resumed from checkpoints) is refused instead of compared on the
shared part only, which would silently shrink n and change what the mean is a mean of.

Small n. With n non-zero paired differences the exact two-sided Wilcoxon test cannot go
below 2 / 2^n. Each small-n level reports that floor (min_attainable_p) next to its p:
5 seeds give 0.0625, so the seed level can describe agreement but never reach 0.05.

  --self-test   synthetic known-answer checks instead of reading real data (identical
                predictions -> p ~ 1, CI spans 0; constant offset -> significant, CI
                excludes 0, Delta matches; label permutation -> not significant; references
                paired across seeds; every refusal). Exits non-zero on any failure.

Usage:
    python scripts/pipeline/meeting01/04_meeting01_significance_tests.py \\
        --results-dir results/meeting01 --run-tag meeting01_loso \\
        --out-dir <paper-data-dir>
    python scripts/pipeline/meeting01/04_meeting01_significance_tests.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import shutil
import sys
import tempfile
from collections import defaultdict

import numpy as np
from scipy import stats

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from meeting01_results import (  # noqa: E402
    DATASET_MODALITY,
    DATASET_ORDER,
    DATASET_SHORT,
    DESIGN_INFORMED_FOLDS,
    DEVELOPMENT_FOLDS,
    EQUIVALENCE_MARGIN,
    PW_HEADER,
    REFERENCE_MODELS,
    REFERENCE_SEED,
    RESULTS_FORMAT,
    ResultsError,
    configured_families,
    fold_files,
    folds_text,
    is_headline_fold,
    paper_datasets,
    printed_configuration,
    read_per_window,
    resolve_source,
    run_configuration,
    split_manifest,
    synthetic_run_config,
)

BOOT = 10000
RNG = np.random.default_rng(20260908)

_WINDOW_KEY = ("cv_fold", "window_id", "seed")


# --------------------------------------------------------------------------- io

def load_per_window(results_dir: pathlib.Path, run_tag: str, wmap=None) -> list[dict]:
    """Test rows of every fold of the run, typed. Each fold must be in the current results
    format (meeting01_results.split_manifest), hold one run's rows (read_per_window), and
    already carry 03_'s reference rows."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from meeting01_window_choices import routed_fold_files
    rows: list[dict] = []
    for path, ds, fold, _, src_dir, src_tag, _ in routed_fold_files(
            results_dir, run_tag, re.escape("per_window_errors.csv"), wmap=wmap):
        split_manifest(src_dir, src_tag, ds, fold)
        fold_rows = [r for r in read_per_window(path, fold) if r["split"] == "test"]
        missing = [m for m in REFERENCE_MODELS if not any(r["model"] == m for r in fold_rows)]
        if missing:
            raise ResultsError(
                f"{path.name} has no {'/'.join(missing)} reference rows: run "
                "03_meeting01_pca_mean_baselines.py first (it adds them; this script "
                "compares against them).")
        for r in fold_rows:
            mse, mae = float(r["mse"]), float(r["mae"])
            if not (math.isfinite(mse) and math.isfinite(mae)):
                raise ResultsError(
                    f"{path.name}: {r['model']} window {r['window_id']} seed {r['seed']} has "
                    f"mse={r['mse']} mae={r['mae']}: the model diverged on it. Dropping the "
                    "window would flatter the model, keeping it makes every mean NaN -- look "
                    "into the run before comparing.")
            rows.append({
                "dataset": ds,
                "model": r["model"],
                "encoding": r["encoding"],
                "seed": int(r["seed"]),
                "cv_fold": fold,
                "speaker_id": int(r["speaker_id"]),
                "recording_id": int(r["recording_id"]),
                "window_id": int(r["window_id"]),
                "mse": mse,
            })
    return rows


# ------------------------------------------------------------------ statistics

def _wilcoxon_p(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p (scipy uses the exact null distribution at these
    sample sizes). Zero differences carry no sign and are dropped; if every difference is
    zero there is no evidence of any difference at all: p = 1."""
    if np.allclose(d, 0.0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def _min_attainable_p(d: np.ndarray) -> float:
    """The smallest two-sided p the exact Wilcoxon test can return for these differences:
    every non-zero difference of one sign, probability 2 / 2^n under the null."""
    n = int(np.count_nonzero(~np.isclose(d, 0.0)))
    return min(1.0, 2.0 / 2.0 ** n)


def _sign_test_p(d: np.ndarray) -> float:
    d = d[d != 0.0]
    if d.size == 0:
        return 1.0
    pos = int((d > 0).sum())
    return float(stats.binomtest(pos, d.size, 0.5).pvalue)


def _bootstrap_ci(values: np.ndarray, n: int = BOOT, alpha: float = 0.05):
    idx = RNG.integers(0, values.size, size=(n, values.size))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def _without_seed(ref: str, key_fields: tuple) -> tuple:
    """The key a model's rows are matched on: a reference has no seed, so against one,
    every seed of the other model meets the same reference row."""
    return tuple(k for k in key_fields if not (ref in REFERENCE_MODELS and k == "seed"))


def _means(rows: list[dict], model: str, key_fields: tuple) -> dict:
    acc: dict = defaultdict(list)
    for r in rows:
        if r["model"] == model:
            acc[tuple(r[k] for k in key_fields)].append(r["mse"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def check_coverage(rows: list[dict], model: str, ref: str) -> None:
    """Refuses a comparison whose two sides do not cover the same windows -- and, against a
    reference, a model that lacks some window under some of its seeds (the seed-level mean
    of that seed would then average fewer windows than the reference's)."""
    have = {tuple(r[k] for k in _WINDOW_KEY) for r in rows if r["model"] == model}
    if ref in REFERENCE_MODELS:
        windows = {(r["cv_fold"], r["window_id"]) for r in rows if r["model"] == ref}
        seeds = {key[2] for key in have}
        want = {(f, w, s) for (f, w) in windows for s in seeds}
    else:
        want = {tuple(r[k] for k in _WINDOW_KEY) for r in rows if r["model"] == ref}
    if have == want:
        return
    only_want, only_have = sorted(want - have), sorted(have - want)
    raise ResultsError(
        f"{model} vs {ref}: {len(only_want)} (fold, window, seed) combination(s) the "
        f"comparison needs have no {model} row (first: {only_want[:3]}), and {len(only_have)} "
        f"{model} row(s) have nothing to pair with (first: {only_have[:3]}). Pairing on the "
        "shared part only would silently shrink n: a fold, recording or seed is missing from "
        "one side (crashed fold? fold resumed from checkpoints, which does not regenerate "
        "per-window rows?). Complete the run first.")


def _paired_by_key(rows, model, ref, key_fields):
    """Aligned per-key means of `model` and `ref` (see _without_seed); check_coverage()
    has already guaranteed both sides have the same keys."""
    a = _means(rows, model, key_fields)
    b = _means(rows, ref, _without_seed(ref, key_fields))
    project = [key_fields.index(k) for k in _without_seed(ref, key_fields)]
    keys = sorted(a)
    return (np.array([a[k] for k in keys]),
            np.array([b[tuple(k[i] for i in project)] for k in keys]), keys)


def recording_level(rows, model, ref):
    m, b, keys = _paired_by_key(rows, model, ref, ("cv_fold", "recording_id"))
    d = m - b
    lo, hi = _bootstrap_ci(d)
    base = float(np.mean(b))
    return {
        "n_recordings": len(keys),
        "mean_d": float(np.mean(d)),
        "ci95": [lo, hi],
        "wilcoxon_p": _wilcoxon_p(d),
        "delta_abs": float(np.mean(d)),
        "delta_rel_pct": float(np.mean(d) / base * 100.0) if base else math.nan,
    }


def group_level(rows, model, ref):
    """The primary estimand: one difference per held-out group. Needs two groups, because a
    single group has no spread to build an interval from."""
    m, b, keys = _paired_by_key(rows, model, ref, ("cv_fold", "speaker_id"))
    d = m - b
    n = len(keys)
    if n < 2:
        raise ResultsError(f"{model} vs {ref}: {n} group(s). A group-level interval needs at "
                           "least two; check the folds selected for this table.")
    mean = float(np.mean(d))
    se = float(np.std(d, ddof=1)) / math.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1)) * se
    p = 1.0 if se == 0.0 and mean == 0.0 else (
        0.0 if se == 0.0 else float(2.0 * stats.t.sf(abs(mean) / se, n - 1)))
    lo, hi = mean - half, mean + half
    by_fold: dict = defaultdict(list)
    for k, v in zip(keys, d):
        by_fold[k[0]].append(float(v))
    fold_means = np.array([np.mean(v) for _, v in sorted(by_fold.items())])
    k_folds = fold_means.size
    # One fold has no between-fold spread, so nothing can be claimed from it.
    fold_half = (float(stats.t.ppf(0.975, k_folds - 1)) * float(np.std(fold_means, ddof=1))
                 / math.sqrt(k_folds) if k_folds > 1 else math.inf)
    fold_lo = float(np.mean(fold_means)) - fold_half
    fold_hi = float(np.mean(fold_means)) + fold_half
    return {
        "n_groups": n,
        "n_folds": int(k_folds),
        "mean_d": mean,
        "ci95": [lo, hi],
        "fold_ci95": [fold_lo, fold_hi],
        "t_p": p,
        "inside_margin": bool(-EQUIVALENCE_MARGIN < lo and hi < EQUIVALENCE_MARGIN
                              and -EQUIVALENCE_MARGIN < fold_lo
                              and fold_hi < EQUIVALENCE_MARGIN),
        "d_per_group": [{"fold": k[0], "group": k[1], "d": float(v)} for k, v in zip(keys, d)],
    }


def speaker_level(rows, model, ref):
    m, b, keys = _paired_by_key(rows, model, ref, ("cv_fold", "speaker_id"))
    d = m - b
    return {
        "n_speakers": len(keys),
        "mean_d": float(np.mean(d)),
        "wilcoxon_p": _wilcoxon_p(d),
        "min_attainable_p": _min_attainable_p(d),
        "sign_test_p": _sign_test_p(d),
        "note": "n = held-out groups (speakers or subjects) over all folds; robustness only, "
                "not population inference",
    }


def window_level(rows, model, ref):
    m, b, keys = _paired_by_key(rows, model, ref, _WINDOW_KEY)
    d = m - b
    lo, hi = _bootstrap_ci(d)
    note = "pseudoreplicated (windows of one recording are not independent) -- descriptive only"
    if ref in REFERENCE_MODELS:
        note += f"; each of the {model} seeds is paired with the same {ref} error"
    return {"n_windows": len(keys), "mean_d": float(np.mean(d)), "ci95": [lo, hi], "note": note}


def seed_level(rows, model, ref):
    m, b, keys = _paired_by_key(rows, model, ref, ("seed",))
    d = m - b
    return {
        "n_seeds": len(keys),
        "mean_d": float(np.mean(d)),
        "d_per_seed": {str(k[0]): float(v) for k, v in zip(keys, d)},
        "wilcoxon_p": _wilcoxon_p(d),
        "min_attainable_p": _min_attainable_p(d),
    }


def analyse(rows, families: list[str], references=REFERENCE_MODELS) -> dict:
    """Every trained model of `families` (configured_families: the SNN-AE first) against
    every other one and every reference, Holm-corrected per model. The comparisons, and so
    each Holm family, are fixed by the configuration, not by the rows: taken from the rows, a
    family whose folds crashed would drop out of the table and shrink the correction without
    a word. A configured model without rows, or rows of a model the configuration does not
    run, is refused."""
    models = sorted({r["model"] for r in rows})
    expected = set(families) | set(references)
    if set(models) != expected:
        raise ResultsError(
            f"the rows hold {models} but the configuration runs {sorted(expected)} (missing "
            f"{sorted(expected - set(models))}, unexpected {sorted(set(models) - expected)}): "
            "finish or rerun the folds, and 03_ for mean/pca, before testing.")
    out: dict = {"models_present": models, "comparisons": {}}
    refs = [m for m in families if m != "snn-ae"] + list(references)
    for model in families:
        rec_p: dict[str, float] = {}
        group_p: dict[str, float] = {}
        per_ref: dict[str, dict] = {}
        for ref in refs:
            if ref == model:
                continue
            check_coverage(rows, model, ref)
            rec = recording_level(rows, model, ref)
            rec_p[ref] = rec["wilcoxon_p"]
            group = group_level(rows, model, ref)
            group_p[ref] = group["t_p"]
            per_ref[ref] = {
                "group_level": group,
                "recording_level": rec,
                "speaker_level": speaker_level(rows, model, ref),
                "window_level": window_level(rows, model, ref),
                "seed_level": seed_level(rows, model, ref),
            }
        holm = _holm(rec_p) if rec_p else {}
        for ref, adj in holm.items():
            per_ref[ref]["recording_level"]["wilcoxon_p_holm"] = adj
        for ref, adj in (_holm(group_p) if group_p else {}).items():
            per_ref[ref]["group_level"]["t_p_holm"] = adj
        out["comparisons"][model] = per_ref
    return out


def write_recording_tex(analysis: dict, path: pathlib.Path):
    lines = [
        r"% auto-generated by 04_meeting01_significance_tests.py",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Reference & $n_{\text{rec}}$ & $\overline{d_r}$ & 95\% CI & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    for model, refs in analysis["comparisons"].items():
        for ref, blk in refs.items():
            rec = blk["recording_level"]
            lo, hi = rec["ci95"]
            p = rec.get("wilcoxon_p_holm", rec["wilcoxon_p"])
            lines.append(
                f"{model} & {ref} & {rec['n_recordings']} & {rec['mean_d']:.4f} & "
                f"[{lo:.4f}, {hi:.4f}] & {p:.3g} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# The 8-page paper's tables (author's decision 2026-11-02): one row per dataset, the SNN-AE
# against every reference, on the HEADLINE folds; and the sensitivity analysis -- the SNN-AE
# against its matched control with the development folds in (DEVELOPMENT_FOLDS). Like 02_'s,
# they list every configured dataset, "--" where a dataset has no results yet, and only the
# configured families: a column for a family the run left out would read as "not run yet".
_SIG_LABEL = {"ann-ae": "ANN-AE", "lstm-ae": "LSTM-AE", "gru-ae": "GRU-AE",
              "transformer-ae": "Transf.-AE", "pca": "PCA", "mean": "Mean"}
_NONE = "--"


def significance_references(config: dict) -> list[tuple[str, str]]:
    """(model, column label) of each reference the SNN-AE is tested against: the configured
    families after it, then PCA and Mean."""
    families = configured_families(config)
    if not families or families[0] != "snn-ae":
        raise ResultsError("the significance tables test the SNN-AE against its references, "
                           "but evaluation.snn_architectures is empty.")
    return [(m, _SIG_LABEL[m]) for m in families[1:] + ["pca", "mean"]]


def _group(analysis: dict | None, model: str, ref: str) -> dict | None:
    if not analysis:
        return None
    blk = analysis["comparisons"].get(model, {}).get(ref)
    return blk["group_level"] if blk else None


def write_overview_tex(combined: dict, refs: list[tuple[str, str]], datasets: list[str],
                       path: pathlib.Path) -> None:
    """SNN-AE minus each reference of `refs` (significance_references), group level: mean d_g
    (* where the Holm-corrected t p < 0.05; a dagger where the whole interval lies inside the
    margin EQUIVALENCE_MARGIN) over its 95% t interval. Positive = the SNN-AE errs more."""
    cols = "c" * len(refs)
    lines = [r"% auto-generated by 04_meeting01_significance_tests.py",
             r"\begin{tabular}{lr" + cols + "}", r"\toprule",
             r"Dataset & $n_{\text{groups}}$ & " + " & ".join(n for _, n in refs)
             + r" \\", r"\midrule"]
    for ds in datasets:
        recs = [_group(combined.get(ds), "snn-ae", ref) for ref, _ in refs]
        n = next((r["n_groups"] for r in recs if r), None)
        top, ci = [], []
        for r in recs:
            if r is None:
                top.append(_NONE)
                ci.append("")
                continue
            top.append(f"${r['mean_d']:+.3f}$" + ("$^{*}$" if r["t_p_holm"] < 0.05 else "")
                       + (r"$^{\dagger}$" if r["inside_margin"] else ""))
            ci.append(r"{\scriptsize $[" + f"{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}" + r"]$}")
        lines.append(f"{DATASET_SHORT.get(ds, ds)} & {_NONE if n is None else n} & "
                     + " & ".join(top) + r" \\")
        lines.append(" & & " + " & ".join(ci) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sensitivity_tex(combined: dict, refs: list[tuple[str, str]], datasets: list[str],
                          path: pathlib.Path) -> None:
    """SNN-AE minus ANN-AE, group level, on the headline folds and with the development and
    design-informed folds in, for each dataset that has them."""
    if "ann-ae" not in dict(refs):
        raise ResultsError("the sensitivity table compares the SNN-AE with its matched "
                           "control, but evaluation.baselines has no ann-ae.")
    lines = [r"% auto-generated by 04_meeting01_significance_tests.py",
             r"\begin{tabular}{llrrcr}", r"\toprule",
             (r"Dataset & Folds & $n_{\text{groups}}$ & $\overline{d_g}$ & 95\% CI & "
              r"$p_{\text{Holm}}$ \\"), r"\midrule"]
    for ds in [d for d in datasets if DEVELOPMENT_FOLDS.get(d) or DESIGN_INFORMED_FOLDS.get(d)]:
        head = combined.get(ds)
        scopes = [head, head.get("sensitivity_all_folds") if head else None]
        for i, analysis in enumerate(scopes):
            r = _group(analysis, "snn-ae", "ann-ae")
            name = DATASET_SHORT.get(ds, ds) if i == 0 else ""
            folds = folds_text(analysis["folds"]) if analysis else _NONE
            if r is None:
                lines.append(f"{name} & {folds} & {_NONE} & {_NONE} & {_NONE} & {_NONE} " + r"\\")
                continue
            lines.append(f"{name} & {folds} & {r['n_groups']} & ${r['mean_d']:+.3f}$ & "
                         f"$[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]$ & {r['t_p_holm']:.2g} "
                         + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_forest(combined: dict, datasets: list[str], data_dir: pathlib.Path) -> None:
    """The forest figure's data: paper_loso_forest_groups.csv (one row per group: row, the
    dataset's line in the figure, a fixed vertical offset so groups do not overlap, and d) and
    paper_loso_forest_means.csv (row, mean, the interval's half-widths). SNN-AE minus ANN-AE,
    headline folds. Both are written with the header alone before any result."""
    groups = ["row,y,d"]
    means = ["row,mean,minus,plus"]
    for row, ds in enumerate(reversed(datasets)):
        g = _group(combined.get(ds), "snn-ae", "ann-ae")
        if g is None:
            continue
        n = g["n_groups"]
        for i, item in enumerate(sorted(g["d_per_group"], key=lambda x: x["d"])):
            groups.append(f"{row},{row + 0.25 * (2 * i / max(1, n - 1) - 1):.4f},{item['d']:.6f}")
        lo, hi = g["ci95"]
        means.append(f"{row},{g['mean_d']:.6f},{g['mean_d'] - lo:.6f},{hi - g['mean_d']:.6f}")
    (data_dir / "paper_loso_forest_groups.csv").write_text("\n".join(groups) + "\n",
                                                           encoding="utf-8")
    (data_dir / "paper_loso_forest_means.csv").write_text("\n".join(means) + "\n",
                                                          encoding="utf-8")


FINDINGS_MACROS = ("sigGapVerdict", "sigGapSpeech", "sigGapEeg", "sigGapMargin", "sigPcaVerdict",
                   "sigAnnPcaSpeech", "sigAnnPcaEeg", "sigSensShift")


def _d3(x: float) -> str:
    return f"{x:.3f}"


def _up3(x: float) -> str:
    """A bound ("at most") rounds up, so the printed number never understates it."""
    return f"{math.ceil(x * 1000 - 1e-9) / 1000:.3f}"


def _span3(values: list[float]) -> str:
    lo, hi = _d3(min(values)), _d3(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _significant(g: dict) -> bool:
    return g["mean_d"] > 0 and g["ci95"][0] > 0 and g["t_p_holm"] < 0.05


def findings(combined: dict, datasets: list[str]) -> dict[str, str]:
    """Every number and ordering the Results, abstract and conclusion state about quality, each
    checked here first. A claim the data do not support raises: the sentence around its macro
    would then be false, and a human has to rewrite it, not this script."""
    g_ctrl = {ds: _group(combined.get(ds), "snn-ae", "ann-ae") for ds in datasets}
    if any(g is None for g in g_ctrl.values()):
        missing = [ds for ds, g in g_ctrl.items() if g is None]
        raise ResultsError(f"findings: no SNN-AE vs ANN-AE comparison for {missing}.")
    not_sig = [ds for ds, g in g_ctrl.items() if not _significant(g)]
    if not_sig:
        raise ResultsError(f"findings: the SNN-AE does not err significantly more than its "
                           f"control on {not_sig}; the paper's gap sentence says it does on every "
                           "dataset and must be rewritten.")
    by_mod: dict[str, list[str]] = defaultdict(list)
    for ds in datasets:
        by_mod[DATASET_MODALITY[ds]].append(ds)
    if set(by_mod) != {"speech", "eeg"}:
        raise ResultsError(f"findings: the text reads speech and EEG, the run has {sorted(by_mod)}.")
    m = {"sigGapVerdict": ("the SNN-AE erred more than its control on every dataset, every "
                           "Holm-corrected $p$ below 0.05 and every interval excluding zero"),
         "sigGapSpeech": _span3([g_ctrl[ds]["mean_d"] for ds in by_mod["speech"]]),
         "sigGapEeg": _span3([g_ctrl[ds]["mean_d"] for ds in by_mod["eeg"]])}
    beyond = [ds for ds in datasets if g_ctrl[ds]["ci95"][0] > EQUIVALENCE_MARGIN]
    near = [ds for ds in datasets if ds not in beyond]
    if not near:
        m["sigGapMargin"] = "every interval lies wholly above $\\Delta$"
    elif not beyond:
        m["sigGapMargin"] = "no interval lies wholly above $\\Delta$"
    else:
        m["sigGapMargin"] = (f"every interval lies wholly above $\\Delta$ except on "
                             f"{_and([DATASET_SHORT[d] for d in near])}, where it starts at "
                             f"{_and([_d3(g_ctrl[d]['ci95'][0]) for d in near])}")
    g_pca = {(ds, mod): _group(combined.get(ds), mod, "pca")
             for ds in datasets for mod in ("snn-ae", "ann-ae")}
    pca_fails = [f"{mod} on {ds}" for (ds, mod), g in g_pca.items() if g is None or not _significant(g)]
    if pca_fails:
        raise ResultsError(f"findings: PCA does not err significantly less than {pca_fails}; the "
                           "paper reports PCA's lead first (framing A) and must be rewritten.")
    m["sigPcaVerdict"] = ("PCA erred less than both autoencoders on every dataset, every "
                          "Holm-corrected $p$ below 0.05")
    m["sigAnnPcaSpeech"] = _span3([g_pca[(ds, "ann-ae")]["mean_d"] for ds in by_mod["speech"]])
    m["sigAnnPcaEeg"] = _span3([g_pca[(ds, "ann-ae")]["mean_d"] for ds in by_mod["eeg"]])
    shifts = []
    for ds in datasets:
        sens = (combined.get(ds) or {}).get("sensitivity_all_folds")
        g_all = _group(sens, "snn-ae", "ann-ae") if sens else None
        if g_all is not None:
            if not _significant(g_all):
                raise ResultsError(f"findings: with the development folds in, the gap on {ds} is "
                                   "no longer significant; the sensitivity sentence must change.")
            shifts.append(abs(g_all["mean_d"] - g_ctrl[ds]["mean_d"]))
    if not shifts:
        raise ResultsError("findings: no dataset has development folds to put back in.")
    m["sigSensShift"] = _up3(max(shifts))
    return m


def write_findings(macros: dict[str, str] | None, path: pathlib.Path) -> None:
    status = "results" if macros else "placeholder"
    lines = ["% auto-generated by 04_meeting01_significance_tests.py -- do not edit",
             f"\\newcommand{{\\sigDataStatus}}{{{status}}}"]
    for k in FINDINGS_MACROS:
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k] if macros else '$-$'}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(results_dir: pathlib.Path, run_tag: str, out_dir: pathlib.Path, wmap=None) -> list[str]:
    """Analyses each dataset on its headline folds (development folds left out) and, where
    it has development folds, again with them in (`sensitivity_all_folds` in the JSON)."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from meeting01_window_choices import default_window_map
    if wmap is None:
        wmap = default_window_map(results_dir=results_dir, quiet=True)
    rows = load_per_window(results_dir, run_tag, wmap=wmap)
    if not rows:
        raise ResultsError(f"no {run_tag}_<dataset>_fold<f>_per_window_errors.csv with test "
                           f"rows under {results_dir}.")
    config, _datasets_info = run_configuration(results_dir, run_tag, wmap=wmap)
    families = configured_families(config)
    refs = significance_references(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = sorted({r["dataset"] for r in rows},
                      key=lambda d: (DATASET_ORDER.index(d) if d in DATASET_ORDER else 99, d))
    combined: dict = {}
    for ds in datasets:
        d_rows = [r for r in rows if r["dataset"] == ds]
        head = [r for r in d_rows if is_headline_fold(ds, r["cv_fold"])]
        analysis = (analyse(head, families) if head
                    else {"models_present": [], "comparisons": {}})
        analysis["folds"] = sorted({r["cv_fold"] for r in head})
        if len(head) != len(d_rows):
            sens = analyse(d_rows, families)
            sens["folds"] = sorted({r["cv_fold"] for r in d_rows})
            analysis["sensitivity_all_folds"] = sens
        combined[ds] = analysis
        write_recording_tex(analysis, out_dir / f"{run_tag}_{ds}_significance_recording.tex")
    (out_dir / f"{run_tag}_significance.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8")
    write_overview_tex(combined, refs, paper_datasets(config),
                       out_dir / "paper_loso_significance.tex")
    write_sensitivity_tex(combined, refs, paper_datasets(config),
                          out_dir / "paper_loso_sensitivity.tex")
    write_forest(combined, paper_datasets(config), out_dir)
    if datasets == paper_datasets(config):
        write_findings(findings(combined, datasets), out_dir / "paper_loso_findings.tex")
    else:
        write_findings(None, out_dir / "paper_loso_findings.tex")
    return datasets


def run_placeholders(printed_config: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    """The paper's two tables before any fold has run, every cell "--"."""
    config, _ = printed_configuration(printed_config)
    refs = significance_references(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = paper_datasets(config)
    write_overview_tex({}, refs, datasets, out_dir / "paper_loso_significance.tex")
    write_sensitivity_tex({}, refs, datasets, out_dir / "paper_loso_sensitivity.tex")
    write_forest({}, datasets, out_dir)
    write_findings(None, out_dir / "paper_loso_findings.tex")
    return datasets


# ------------------------------------------------------------------- self test

def _synthetic_rows(effect: float, seed_noise: float, permute: bool,
                    model_noise: float = 0.02) -> list[dict]:
    rng = np.random.default_rng(7)
    rows: list[dict] = []
    for fold in range(6):
        speaker = fold
        for rec in range(fold * 20, fold * 20 + 20):
            base = rng.uniform(0.2, 0.6)
            for seed in range(5):
                for w in range(8):
                    wid = rec * 100 + w
                    err_ref = base + rng.normal(0, 0.02) + rng.normal(0, seed_noise)
                    err_mod = err_ref + effect + rng.normal(0, model_noise)
                    m1, m2 = "snn-ae", "lstm-ae"
                    if permute and rng.random() < 0.5:
                        err_mod, err_ref = err_ref, err_mod
                    rows.append({"model": m1, "encoding": "direct", "seed": seed,
                                 "cv_fold": fold, "speaker_id": speaker,
                                 "recording_id": rec, "window_id": wid, "mse": err_mod})
                    rows.append({"model": m2, "encoding": "direct", "seed": seed,
                                 "cv_fold": fold, "speaker_id": speaker,
                                 "recording_id": rec, "window_id": wid, "mse": err_ref})
    return rows


def _family_vs_reference_rows(offset: float) -> list[dict]:
    """2 folds x 3 recordings x 4 windows. pca: one error per window, written under two
    encodings (as 03_ does). snn-ae: seeds 42/43/44 at pca + offset + (-0.01, 0, +0.01)."""
    rng = np.random.default_rng(11)
    rows: list[dict] = []
    for fold in range(2):
        for rec in range(fold * 3, fold * 3 + 3):
            for w in range(4):
                wid = rec * 10 + w
                ref_err = float(rng.uniform(0.5, 1.0))
                ident = {"cv_fold": fold, "speaker_id": fold, "recording_id": rec,
                         "window_id": wid}
                for enc in ("direct", "poisson"):
                    rows.append({"model": "pca", "encoding": enc, "seed": 0, "mse": ref_err,
                                 **ident})
                for seed in (42, 43, 44):
                    rows.append({"model": "snn-ae", "encoding": "latency", "seed": seed,
                                 "mse": ref_err + offset + 0.01 * (seed - 43), **ident})
    return rows


def _write_fold(d: pathlib.Path, stem: str, manifest: dict, rows: list[dict]) -> None:
    (d / f"{stem}_split_manifest.json").write_text(json.dumps(manifest))
    with (d / f"{stem}_per_window_errors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PW_HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _csv_fold(fold: int) -> tuple:
    """One fold's manifest and per-window rows as 03_ leaves them: snn-ae seeds 42/43,
    mean and pca under two encodings, two windows."""
    config = synthetic_run_config(fold, baselines=("ann-ae",))
    manifest = {"dataset": "fsdd", "cv_fold": fold, "results_format": RESULTS_FORMAT,
                "config": config, "source": resolve_source(config, "fsdd")["source"]}
    rows = []
    for w in range(2):
        ident = {"cv_fold": str(fold), "split": "test", "speaker_id": str(fold),
                 "recording_id": str(10 * fold + w), "window_id": str(100 * fold + w),
                 "source_window_index": "0", "v_th": "0.00000000", "alpha": "0.00000000"}
        for seed in ("42", "43"):
            for model, err in (("snn-ae", "0.40000000"), ("ann-ae", "0.30000000")):
                # Development fold 0 errs 10x more, so any of its rows in a headline shows.
                e = f"{float(err) * (10 if fold == 0 else 1):.8f}"
                rows.append({"model": model, "encoding": "latency" if model == "snn-ae"
                             else "direct", "architecture": "dense",
                             "run_id": str(int(seed) - 41), "seed": seed,
                             "mse": e, "mae": "0.50000000", **ident})
        for model, err in (("mean", "1.00000000"), ("pca", "0.60000000")):
            for enc in ("direct", "latency"):
                rows.append({"model": model, "encoding": enc, "architecture": model,
                             "run_id": "0", "seed": REFERENCE_SEED, "mse": err, "mae": err,
                             **ident})
    return manifest, rows


def _self_test_checks(tmp_root: pathlib.Path) -> list[str]:
    failures: list[str] = []

    def expect(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)

    def expect_refusal(fn, needle: str, what: str) -> None:
        try:
            fn()
        except ResultsError as e:
            expect(needle in str(e), f"{what}: refused, but message lacks {needle!r}: {e}")
        else:
            failures.append(f"{what}: not refused")

    # 1. identical predictions -> p == 1, CI spans 0, Delta == 0.
    rec = recording_level(
        _synthetic_rows(0.0, 0.0, permute=False, model_noise=0.0), "snn-ae", "lstm-ae")
    expect(rec["wilcoxon_p"] > 0.99 and rec["ci95"][0] <= 0 <= rec["ci95"][1]
           and abs(rec["mean_d"]) < 1e-9, f"identical: {rec}")

    # 2. constant offset -> significant, CI excludes 0, Delta matches injected offset.
    rec = recording_level(_synthetic_rows(0.10, 0.0, permute=False), "snn-ae", "lstm-ae")
    expect(rec["wilcoxon_p"] < 0.01 and rec["ci95"][0] > 0 and abs(rec["mean_d"] - 0.10) < 0.02,
           f"offset: {rec}")

    # 3. label permutation -> not significant.
    ps = [recording_level(_synthetic_rows(0.0, 0.01, permute=True), "snn-ae", "lstm-ae")
          ["wilcoxon_p"] for _ in range(5)]
    expect(np.mean(ps) >= 0.1, f"permutation p too small: {ps}")

    # 4. hierarchy sanity: recording n < window n, speaker n == 6.
    rows = _synthetic_rows(0.05, 0.0, permute=False)
    r = recording_level(rows, "snn-ae", "lstm-ae")
    w = window_level(rows, "snn-ae", "lstm-ae")
    s = speaker_level(rows, "snn-ae", "lstm-ae")
    expect(r["n_recordings"] == 120 and w["n_windows"] == 120 * 8 * 5 and s["n_speakers"] == 6,
           f"counts: rec={r['n_recordings']} win={w['n_windows']} spk={s['n_speakers']}")

    # 5. against a reference every level answers, each seed meets the same reference error,
    #    and the per-seed differences are exactly the injected ones.
    ref_rows = _family_vs_reference_rows(0.2)
    blk = analyse(ref_rows, ["snn-ae"], ("pca",))["comparisons"]["snn-ae"]["pca"]
    win, seed = blk["window_level"], blk["seed_level"]
    expect(win["n_windows"] == 2 * 3 * 4 * 3 and abs(win["mean_d"] - 0.2) < 1e-12,
           f"window level vs reference: {win}")
    expect(seed["n_seeds"] == 3 and all(
        abs(seed["d_per_seed"][str(s_)] - (0.2 + 0.01 * (s_ - 43))) < 1e-12 for s_ in (42, 43, 44)),
        f"seed level vs reference: {seed}")
    expect(seed["min_attainable_p"] == 0.25, f"3 seeds: floor {seed['min_attainable_p']}")
    expect(blk["recording_level"]["n_recordings"] == 6
           and abs(blk["recording_level"]["mean_d"] - 0.2) < 1e-12,
           f"recording level vs reference: {blk['recording_level']}")

    # 6. a fold, or one seed's windows, missing on one side is refused, not shrunk away.
    no_fold1 = [x for x in ref_rows if not (x["model"] == "snn-ae" and x["cv_fold"] == 1)]
    expect_refusal(lambda: analyse(no_fold1, ["snn-ae"], ("pca",)), "silently shrink n",
                   "family lacks a fold")
    no_seed44_fold1 = [x for x in ref_rows if not (x["model"] == "snn-ae" and x["cv_fold"] == 1
                                                  and x["seed"] == 44)]
    expect_refusal(lambda: analyse(no_seed44_fold1, ["snn-ae"], ("pca",)), "silently shrink n",
                   "one seed lacks a fold (seed-level mean over fewer windows)")
    rows4 = _synthetic_rows(0.05, 0.0, permute=False)
    lopsided = [x for x in rows4 if not (x["model"] == "lstm-ae" and x["cv_fold"] == 5)]
    expect_refusal(lambda: analyse(lopsided, ["snn-ae", "lstm-ae"], ()), "silently shrink n",
                   "family vs family, a fold short")
    # The comparisons come from the configuration: a configured family with no rows at all
    # (crashed in every fold) is refused, not dropped from the table and its Holm family.
    expect_refusal(lambda: analyse(ref_rows, ["snn-ae", "lstm-ae"], ("pca",)),
                   "missing ['lstm-ae']", "a configured family without rows")
    expect_refusal(lambda: analyse(rows4, ["snn-ae"], ()), "unexpected ['lstm-ae']",
                   "rows of a family the configuration does not run")

    # 7. files: the format gate, references required, the name rules, one run per file.
    d = tmp_root / "results"
    d.mkdir()
    for fold in (0, 1, 2):
        _write_fold(d, f"t_fsdd_fold{fold}", *_csv_fold(fold))
    out = tmp_root / "out"
    expect(run(d, "t", out) == ["fsdd"], "a clean run is read")
    sig = json.loads((out / "t_significance.json").read_text())
    blk = sig["fsdd"]["comparisons"]["snn-ae"]["pca"]
    expect(sig["fsdd"]["folds"] == [1, 2], f"headline folds: {sig['fsdd']['folds']}")
    expect(blk["seed_level"]["n_seeds"] == 2 and blk["window_level"]["n_windows"] == 8,
           f"file round trip (headline folds 1-2 only): {blk['seed_level']} {blk['window_level']}")
    expect(abs(blk["recording_level"]["mean_d"] - (0.4 - 0.6)) < 1e-9, "file round trip: d")
    sens = sig["fsdd"]["sensitivity_all_folds"]["comparisons"]["snn-ae"]["ann-ae"]
    # with fold 0 in: 2 of 6 recordings differ by 4.0 - 3.0, 4 by 0.4 - 0.3 -> 0.4
    expect(sig["fsdd"]["sensitivity_all_folds"]["folds"] == [0, 1, 2]
           and abs(sens["recording_level"]["mean_d"] - (2 * 1.0 + 4 * 0.1) / 6) < 1e-9,
           f"sensitivity with the development fold: {sens['recording_level']}")
    overview = (out / "paper_loso_significance.tex").read_text()
    expect("FSDD & 2 & $+0.100$" in overview and "Siena & -- & --" in overview,
           f"overview table: {overview}")
    # Columns of the configured references only (baselines: ann-ae): no LSTM/GRU/Transformer.
    expect(r"Dataset & $n_{\text{groups}}$ & ANN-AE & PCA & Mean \\" in overview
           and r"\begin{tabular}{lrccc}" in overview, f"overview columns: {overview}")
    sensitivity = (out / "paper_loso_sensitivity.tex").read_text()
    expect("FSDD & 1--2 & 2 & $+0.100$" in sensitivity and " & 0--2 & 3 & $+0.400$" in
           sensitivity, f"sensitivity table: {sensitivity}")
    printed = tmp_root / "printed.json"
    printed.write_text(json.dumps({"results_format": RESULTS_FORMAT,
                                   "config": synthetic_run_config(0, ("ann-ae",)),
                                   "datasets": {}}))
    expect(run_placeholders(printed, tmp_root / "ph") == ["fsdd", "siena"], "placeholders")
    expect("ANN-AE & PCA & Mean" in (tmp_root / "ph" / "paper_loso_significance.tex").read_text(),
           "placeholder columns: the configured references only")
    # A configured searched baseline gets its column (and only a configured one does).
    printed.write_text(json.dumps({"results_format": RESULTS_FORMAT,
                                   "config": synthetic_run_config(0, ("gru-ae", "ann-ae")),
                                   "datasets": {}}))
    run_placeholders(printed, tmp_root / "ph2")
    ph2 = (tmp_root / "ph2" / "paper_loso_significance.tex").read_text()
    expect("ANN-AE & GRU-AE & PCA & Mean" in ph2 and "LSTM" not in ph2, f"gru configured: {ph2}")
    # Every fold configured with lstm-ae, none of its rows written: refused, not a "--" column.
    for fold in (0, 1, 2):
        manifest_l, rows_l = _csv_fold(fold)
        manifest_l["config"] = synthetic_run_config(fold, ("lstm-ae", "ann-ae"))
        _write_fold(d, f"t_fsdd_fold{fold}", manifest_l, rows_l)
    expect_refusal(lambda: run(d, "t", out), "missing ['lstm-ae']",
                   "a configured family with no rows in any fold")
    for fold in (0, 1, 2):
        _write_fold(d, f"t_fsdd_fold{fold}", *_csv_fold(fold))

    (d / "t_smoke_fsdd_fold0_per_window_errors.csv").write_text("another run's\n")
    expect(run(d, "t", out) == ["fsdd"], "another run's prefix-sharing file is not read")
    (d / "t_smoke_fsdd_fold0_per_window_errors.csv").unlink()

    nameless = d / "t_fold3_per_window_errors.csv"
    nameless.write_text("which dataset?\n")
    expect_refusal(lambda: run(d, "t", out), "no dataset segment", "file without a dataset")
    nameless.unlink()

    manifest, rows0 = _csv_fold(0)
    _write_fold(d, "t_fsdd_fold0", {k: v for k, v in manifest.items() if k != "results_format"},
                rows0)
    expect_refusal(lambda: run(d, "t", out), "older than 2026-10-06", "older binary's fold")
    # A numbered older format says WHY it is unusable; a newer one says to update the scripts.
    _write_fold(d, "t_fsdd_fold0", dict(manifest, results_format=2), rows0)
    expect_refusal(lambda: run(d, "t", out), "strided gather", "interim format 2 fold")
    _write_fold(d, "t_fsdd_fold0", dict(manifest, results_format=3), rows0)
    expect_refusal(lambda: run(d, "t", out), "under-trained baseline", "format 3 fold")
    _write_fold(d, "t_fsdd_fold0", dict(manifest, results_format=RESULTS_FORMAT + 1), rows0)
    expect_refusal(lambda: run(d, "t", out), "newer than the scripts", "newer format's fold")
    _write_fold(d, "t_fsdd_fold0", dict(manifest, results_format=True), rows0)
    expect_refusal(lambda: run(d, "t", out), "newer than the scripts", "boolean format stamp")
    _write_fold(d, "t_fsdd_fold0", manifest, [x for x in rows0 if x["model"] != "pca"])
    expect_refusal(lambda: run(d, "t", out), "run 03_", "no reference rows")
    _write_fold(d, "t_fsdd_fold0", manifest, rows0 + rows0[:1])
    expect_refusal(lambda: run(d, "t", out), "mixes two runs", "two runs in one file")
    _write_fold(d, "t_fsdd_fold0", manifest, [dict(rows0[0], encoding="")] + rows0[1:])
    expect_refusal(lambda: run(d, "t", out), "without an encoding", "empty encoding")
    _write_fold(d, "t_fsdd_fold0", manifest, [dict(rows0[0], model="vae")] + rows0[1:])
    expect_refusal(lambda: run(d, "t", out), "unknown model", "unknown model")
    _write_fold(d, "t_fsdd_fold0", manifest, [dict(rows0[0], mse="nan")] + rows0[1:])
    expect_refusal(lambda: run(d, "t", out), "diverged", "NaN error")
    return failures


def _group_checks() -> list:
    """Known answer for the primary estimand: d = 1, 2, 3 on three groups gives mean 2, s = 1,
    SE 1/sqrt(3), t(2, 0.975) = 4.3027, so half-width 2.4842 and p = 0.0742; a tight difference
    inside the margin is flagged, a wide one with the same mean is not."""
    def rows(ds):
        out = []
        for i, d in enumerate(ds):
            base = {"seed": 42, "cv_fold": i, "speaker_id": i, "recording_id": 0, "window_id": 0}
            out.append({**base, "model": "snn-ae", "mse": 1.0 + d})
            out.append({**base, "model": "ann-ae", "mse": 1.0})
        return out

    failures = []
    g = group_level(rows([1.0, 2.0, 3.0]), "snn-ae", "ann-ae")
    if (abs(g["mean_d"] - 2.0) > 1e-12 or abs(g["ci95"][1] - 4.4842) > 1e-3
            or abs(g["t_p"] - 0.0742) > 1e-3 or g["n_groups"] != 3 or len(g["d_per_group"]) != 3):
        failures.append(f"group level: {g}")
    if not group_level(rows([0.001, 0.002, 0.003]), "snn-ae", "ann-ae")["inside_margin"]:
        failures.append("a tight difference near 0 should be inside the margin")
    if group_level(rows([-0.5, 0.0, 0.5]), "snn-ae", "ann-ae")["inside_margin"]:
        failures.append("a wide difference with mean 0 must not count as inside the margin")
    # Two subjects in each of three folds: tight within a fold, folds apart. The subject
    # interval passes only if the fold interval is ignored.
    clustered = rows([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for r in clustered:
        r["speaker_id"] = r["cv_fold"]
        r["cv_fold"] //= 2
        if r["model"] == "snn-ae":
            r["mse"] += {0: -0.012, 1: 0.0, 2: 0.012}[r["cv_fold"]]
    c = group_level(clustered, "snn-ae", "ann-ae")
    half = c["ci95"][1] - c["mean_d"]
    if not (0.0 < half < 0.02 and c["n_folds"] == 3 and c["fold_ci95"][1] > 0.02
            and not c["inside_margin"]):
        failures.append(f"a fold effect must not pass the margin on subject counts: {c}")
    try:
        group_level(rows([1.0]), "snn-ae", "ann-ae")
        failures.append("one group was not refused")
    except ResultsError:
        pass
    return failures


def _findings_checks() -> list:
    """The findings refuse what the data do not support and print what they do."""
    def g(d, lo, p=1e-6):
        return {"group_level": {"mean_d": d, "ci95": [lo, 2 * d - lo], "t_p_holm": p}}

    def run(ctrl, pca_snn=0.2, pca_ann=0.1, sens=None):
        out = {}
        for ds, (d, lo) in ctrl.items():
            out[ds] = {"comparisons": {"snn-ae": {"ann-ae": g(d, lo), "pca": g(pca_snn, pca_snn / 2)},
                                       "ann-ae": {"pca": g(pca_ann, pca_ann / 2)}}}
        out["fsdd"]["sensitivity_all_folds"] = {
            "comparisons": {"snn-ae": {"ann-ae": g(sens if sens is not None else 0.0512, 0.03)}}}
        return out

    dss = ["fsdd", "audiomnist", "eegmmidb", "siena"]
    good = {"fsdd": (0.051, 0.018), "audiomnist": (0.039, 0.035), "eegmmidb": (0.110, 0.104),
            "siena": (0.103, 0.097)}
    failures = []
    m = findings(run(good), dss)
    want = {"sigGapSpeech": "0.039 to 0.051", "sigGapEeg": "0.103 to 0.110", "sigSensShift": "0.001",
            "sigGapMargin": ("every interval lies wholly above $\\Delta$ except on FSDD, where it "
                             "starts at 0.018")}
    for k, v in want.items():
        if m[k] != v:
            failures.append(f"findings {k}: {m[k]!r}, want {v!r}")
    for name, bad in (("a gap whose interval reaches 0", {**good, "siena": (0.01, -0.002)}),
                      ("PCA losing on one dataset", None)):
        try:
            findings(run(bad) if bad else run(good, pca_ann=-0.05), dss)
            failures.append(f"findings accepted {name}")
        except ResultsError:
            pass
    return failures


def self_test() -> int:
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="significance_selftest_"))
    # The fixtures use fold 1 as a headline fold (02_'s self-test checks the real table).
    design = dict(DESIGN_INFORMED_FOLDS)
    DESIGN_INFORMED_FOLDS.clear()
    try:
        failures = _self_test_checks(tmp_root) + _group_checks() + _findings_checks()
    finally:
        DESIGN_INFORMED_FOLDS.update(design)
        shutil.rmtree(tmp_root, ignore_errors=True)
    if failures:
        for f in failures:
            print(f"[self-test] FAIL: {f}", file=sys.stderr)
        return 1
    print("[self-test] all synthetic known-answer checks passed")
    return 0


# ------------------------------------------------------------------------ main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results/meeting01"))
    ap.add_argument("--run-tag", default="meeting01_loso")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/meeting01"))
    ap.add_argument("--placeholders", type=pathlib.Path, metavar="PRINTED_CONFIG",
                    help="write the paper's tables with empty cells (PRINTED_CONFIG: "
                         "`meeting01 ... --print-resolved-config` output)")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.placeholders:
        try:
            run_placeholders(args.placeholders, args.out_dir)
        except ResultsError as e:
            print(f"[significance] ERROR: {e}", file=sys.stderr)
            return 1
        print(f"[significance] placeholders written to {args.out_dir}")
        return 0
    try:
        datasets = run(args.results_dir, args.run_tag, args.out_dir)
    except ResultsError as e:
        print(f"[significance] ERROR: {e}", file=sys.stderr)
        return 1
    print(f"[significance] wrote {args.run_tag}_significance.json + per-dataset "
          f"_significance_recording.tex ({', '.join(datasets)}) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
