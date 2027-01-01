#!/usr/bin/env python3
"""24_thesis_extractor_fragility_report.py -- PRE-REGISTERED test of extractor fragility to full whisper.

PRE-REGISTRATION (2026-12-31, WRITTEN BEFORE ANY pfext RUN; verdict rule tightened & clean check added 2026-12-31 before any run):
- Question: Does the extractor family chosen for clean voice (handcrafted, autoencoder, or PCA)
  make voice authentication more fragile to full whisper (l100), under the same folds and network?
- Fixed setup: voice, seen stimuli (text_mode = dependent), DSNN in the initial configuration
  (exponential surrogate, zero reset, T = 16, output layer, 36-point inner search), seed_rule = mixed-v2,
  3 repetitions x 5 outer folds = 15 (rep, fold) pairs per base.
- Sources:
  * Coretto clean:  perfold/pf01_cmp-{hc,ae,pca}_voice_dep
  * BIOMEX-DB clean: pfext/pfbxext_cmp-{hc,pca}_voice_dep and pfneuron/pfbxn_base_voice_dep (AE)
  * Whisper l100 (both bases, both scopes `probes` and `test`): pfext/{pfext,pfbxext}_{hc,ae,pca}_{probes,test}_l100
- Statistic: per (rep, fold),
      rise(family, scope) = EER(whisper l100, scope) - EER(clean)
  Contrasts:
      delta_ae  = rise(autoencoder, scope) - rise(handcrafted, scope)
      delta_pca = rise(PCA, scope)         - rise(handcrafted, scope)
  Tested with the Nadeau-Bengio corrected repeated k-fold t-test on the 15 pairs (k = 5, df = 14).
- ONE Holm-Bonferroni family: 2 bases x 2 contrasts (ae vs hc, pca vs hc) x 2 scopes (probes, test) = 8 tests, alpha = 0.05.
- Decision rule per (base, contrast), zero post-hoc freedom:
  * "more fragile":         both scopes have p_holm < 0.05 and delta > 0
  * "less fragile":         both scopes have p_holm < 0.05 and delta < 0
  * "partial (more fragile)": exactly one scope has p_holm < 0.05 and delta > 0 (the other not sig)
  * "partial (less fragile)": exactly one scope has p_holm < 0.05 and delta < 0 (the other not sig)
  * "contradictory":        both scopes have p_holm < 0.05 with opposite signs
  * "no effect detected":   neither scope has p_holm < 0.05
- Overall verdict per contrast (across the two bases, exhaustive over all 6 x 6 pairs):
  * "supported":            "more fragile" on BOTH bases
  * "opposite":             "less fragile" on BOTH bases
  * "no effect detected":   "no effect detected" on BOTH bases (and only then)
  * "partial support":      at least one base "more fragile" or "partial (more fragile)", and no significant negative delta anywhere
  * "partial opposite":     at least one base "less fragile" or "partial (less fragile)", and no significant positive delta anywhere
  * "contradictory":        every other combination
  ("No effect detected" never proves equality.)
- Clean check: 6 clean scoring units ({pfext,pfbxext}_{hc,ae,pca}_clean) go through the same choice file;
  whisper results of a (base, family, rep) are refused if its clean scoring unit is missing or differs from the training EER by > 1e-6 in any fold.
- Described, not tested: clean EER per family, whisper EER per family, mean rise per family, chosen extractor per fold, and per-fold values.

# command-center: label="Relatório de fragilidade por família de extrator (pfext)" after="pfext" makes="software/nn/results/thesis/pfext_report/extractor_fragility_report.json" cost="segundos"
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np
from scipy import stats

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from parameter_decisions import DecisionError, require_same_seed_rule  # noqa: E402
from thesis_cross_profile_significance import corrected_t, holm  # noqa: E402

sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
ALPHA = _PARAMS.get("report.statistics.alpha")
K_FOLDS = _PARAMS.get("experiment.folds.outer")
REPS = tuple(range(_PARAMS.get("experiment.seed.repeats")))
FOLDS = tuple(range(K_FOLDS))
PAIRS = [(r, f) for r in REPS for f in FOLDS]
FAMILIES = ("hc", "ae", "pca")
CONTRASTS = (("ae", "hc"), ("pca", "hc"))
SCOPES = ("probes", "test")
BASE_LABEL = {"coretto2017": "Pressel Coretto", "biomex2021": "BIOMEX-DB"}
SCOPE_LABEL = {"probes": "só sondas", "test": "cadastro e sondas"}  # the words of tab:perfoldDysphonia
FAM_LABEL = {"hc": "Manual", "ae": "Autoencoder", "pca": "PCA"}

# (results_subdir, stem) for each (base, family) clean trained run.
CLEAN_RUNS: dict[tuple[str, str], tuple[str, str]] = {
    ("coretto2017", "hc"): ("perfold", "pf01_cmp-hc_voice_dep"),
    ("coretto2017", "ae"): ("perfold", "pf01_cmp-ae_voice_dep"),
    ("coretto2017", "pca"): ("perfold", "pf01_cmp-pca_voice_dep"),
    ("biomex2021", "hc"): ("pfext", "pfbxext_cmp-hc_voice_dep"),
    ("biomex2021", "ae"): ("pfneuron", "pfbxn_base_voice_dep"),
    ("biomex2021", "pca"): ("pfext", "pfbxext_cmp-pca_voice_dep"),
}
WHISPER_PREFIX = {"coretto2017": "pfext", "biomex2021": "pfbxext"}


def _read_unit(results_root: pathlib.Path, subdir: str, stem: str, rep: int) -> tuple[pathlib.Path, dict[int, float], dict[int, str]]:
    rdir = results_root / subdir
    summary = rdir / f"e05_e05_{stem}_rep{rep}_summary.json"
    metrics = rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv"
    if not summary.is_file() or not metrics.is_file():
        raise DecisionError(f"Missing summary or metrics CSV: {summary} / {metrics}")
    data = json.loads(summary.read_text(encoding="utf-8"))
    fms = {int(fm["fold"]): fm for fm in data["results"][0]["fold_models"]}
    if set(fms) != set(FOLDS):
        raise DecisionError(f"{summary}: expected folds {FOLDS}, got {sorted(fms)}")
    eers = {int(r["fold"]): float(r["eer"]) for r in csv.DictReader(metrics.open(newline="", encoding="utf-8"))}
    if set(eers) != set(FOLDS):
        raise DecisionError(f"{metrics}: expected folds {FOLDS}, got {sorted(eers)}")
    chosen = {f: str(fms[f]["selection"]["extractors"][int(fms[f]["selection"]["extractor_index"])]["label"]) for f in FOLDS}
    return summary, eers, chosen


def corrected_interval(d: np.ndarray, k: int) -> tuple[float, float]:
    """95% interval of the mean fold difference, with the same corrected variance and degrees of freedom as corrected_t.
    Described only: the verdicts come from p_holm, and the interval carries no Holm correction."""
    half = stats.t.ppf(1 - ALPHA / 2, df=d.size - 1) * math.sqrt((1 / d.size + 1 / (k - 1)) * float(np.var(d, ddof=1)))
    return float(d.mean() - half), float(d.mean() + half)


def _base_contrast_verdict(probes_row: dict, test_row: dict) -> str:
    p_sig = probes_row["p_holm"] < ALPHA
    t_sig = test_row["p_holm"] < ALPHA
    p_pos = probes_row["delta"] > 0
    t_pos = test_row["delta"] > 0
    if p_sig and t_sig:
        if p_pos and t_pos:
            return "more fragile"
        if (not p_pos) and (not t_pos):
            return "less fragile"
        return "contradictory"
    if p_sig:
        return "partial (more fragile)" if p_pos else "partial (less fragile)"
    if t_sig:
        return "partial (more fragile)" if t_pos else "partial (less fragile)"
    return "no effect detected"


def _overall_verdict(base_verdicts: list[str]) -> str:
    pos = {"more fragile", "partial (more fragile)"}
    neg = {"less fragile", "partial (less fragile)"}
    s = set(base_verdicts)
    if all(v == "more fragile" for v in base_verdicts):
        return "supported"
    if all(v == "less fragile" for v in base_verdicts):
        return "opposite"
    if all(v == "no effect detected" for v in base_verdicts):
        return "no effect detected"
    if "contradictory" in s or (s & pos and s & neg):
        return "contradictory"
    if s & pos:
        return "partial support"
    if s & neg:
        return "partial opposite"
    return "contradictory"


def run_report(results_root: pathlib.Path, out_dir: pathlib.Path, tables_dir: pathlib.Path) -> dict:
    seen: list[pathlib.Path] = []
    clean_eer: dict[tuple[str, str], dict[tuple[int, int], float]] = {}
    whisper_eer: dict[tuple[str, str, str], dict[tuple[int, int], float]] = {}
    rise: dict[tuple[str, str, str], dict[tuple[int, int], float]] = {}
    chosen_extractors: dict[tuple[str, str], dict[str, str]] = {}

    for base in ("coretto2017", "biomex2021"):
        for fam in FAMILIES:
            subdir, stem = CLEAN_RUNS[(base, fam)]
            ce, ex = {}, {}
            for rep in REPS:
                sp, eers, ch = _read_unit(results_root, subdir, stem, rep)
                seen.append(sp)
                cstem = f"{WHISPER_PREFIX[base]}_{fam}_clean"
                csp, ceers, _ = _read_unit(results_root, "pfext", cstem, rep)
                seen.append(csp)
                for f in FOLDS:
                    if abs(ceers[f] - eers[f]) > 1e-6:
                        raise DecisionError(
                            f"{cstem} rep{rep} fold{f}: clean score-only EER {ceers[f]:.9f} != "
                            f"training EER {eers[f]:.9f} (tol 1e-6)"
                        )
                    ce[(rep, f)] = eers[f]
                    ex[f"rep{rep}/fold{f}"] = ch[f]
            clean_eer[(base, fam)] = ce
            chosen_extractors[(base, fam)] = ex

            for scope in SCOPES:
                wstem = f"{WHISPER_PREFIX[base]}_{fam}_{scope}_l100"
                we, ri = {}, {}
                for rep in REPS:
                    sp, eers, _ = _read_unit(results_root, "pfext", wstem, rep)
                    seen.append(sp)
                    for f in FOLDS:
                        we[(rep, f)] = eers[f]
                        ri[(rep, f)] = eers[f] - ce[(rep, f)]
                whisper_eer[(base, fam, scope)] = we
                rise[(base, fam, scope)] = ri

    seed_rule = require_same_seed_rule(seen, "24_pfext")

    rows: list[dict] = []
    pvals: dict[str, float] = {}
    for base in ("coretto2017", "biomex2021"):
        for cand, ref in CONTRASTS:
            for scope in SCOPES:
                a = np.asarray([rise[(base, cand, scope)][p] for p in PAIRS], dtype=float)
                b = np.asarray([rise[(base, ref, scope)][p] for p in PAIRS], dtype=float)
                p, note = corrected_t(a, b, K_FOLDS)
                key = f"{base}:{cand}_vs_{ref}:{scope}"
                pvals[key] = 1.0 if p is None else p
                low, high = corrected_interval(a - b, K_FOLDS)
                rows.append({
                    "key": key,
                    "base": base,
                    "family": cand,
                    "reference": ref,
                    "scope": scope,
                    "mean_clean_family": float(np.mean([clean_eer[(base, cand)][k] for k in PAIRS])),
                    "mean_clean_ref": float(np.mean([clean_eer[(base, ref)][k] for k in PAIRS])),
                    "mean_rise_family": float(a.mean()),
                    "mean_rise_ref": float(b.mean()),
                    "delta": float((a - b).mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "p_raw": p,
                    "note": note,
                    "per_fold_delta": {f"rep{r}/fold{f}": float(rise[(base, cand, scope)][(r, f)] - rise[(base, ref, scope)][(r, f)]) for r, f in PAIRS},
                })

    adj = holm(pvals)
    for r in rows:
        r["p_holm"] = adj[r["key"]]

    by_key = {r["key"]: r for r in rows}
    verdicts_per_base = {}
    verdicts_overall = {}
    for cand, ref in CONTRASTS:
        bvs = []
        for base in ("coretto2017", "biomex2021"):
            v = _base_contrast_verdict(by_key[f"{base}:{cand}_vs_{ref}:probes"], by_key[f"{base}:{cand}_vs_{ref}:test"])
            verdicts_per_base[f"{base}:{cand}_vs_{ref}"] = v
            bvs.append(v)
        verdicts_overall[f"{cand}_vs_{ref}"] = _overall_verdict(bvs)

    described = {}
    for base in ("coretto2017", "biomex2021"):
        for fam in FAMILIES:
            described[f"{base}:{fam}"] = {
                "mean_clean_eer": float(np.mean([clean_eer[(base, fam)][k] for k in PAIRS])),
                "mean_whisper_probes": float(np.mean([whisper_eer[(base, fam, "probes")][k] for k in PAIRS])),
                "mean_whisper_test": float(np.mean([whisper_eer[(base, fam, "test")][k] for k in PAIRS])),
                "mean_rise_probes": float(np.mean([rise[(base, fam, "probes")][k] for k in PAIRS])),
                "mean_rise_test": float(np.mean([rise[(base, fam, "test")][k] for k in PAIRS])),
                "extractors": chosen_extractors[(base, fam)],
            }

    report = {
        "units": len(seen),
        "seed_rule": seed_rule,
        "alpha": ALPHA,
        "verdicts_overall": verdicts_overall,
        "verdicts_per_base": verdicts_per_base,
        "tests": rows,
        "described": described,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "extractor_fragility_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_path = tables_dir / "extractor_fragility.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["base", "family", "reference", "scope", "clean_family", "clean_ref", "rise_family", "rise_ref", "delta", "p_value", "p_holm",
                    "ci_low", "ci_high", "whisper_family", "whisper_ref", "scope_pt"])
        for r in rows:
            w.writerow([
                BASE_LABEL[r["base"]],
                FAM_LABEL[r["family"]],
                FAM_LABEL[r["reference"]],
                r["scope"],
                f"{r['mean_clean_family']:.6f}",
                f"{r['mean_clean_ref']:.6f}",
                f"{r['mean_rise_family']:.6f}",
                f"{r['mean_rise_ref']:.6f}",
                f"{r['delta']:.6f}",
                "" if r["p_raw"] is None else f"{r['p_raw']:.6g}",
                f"{r['p_holm']:.6g}",
                f"{r['ci_low']:.6f}",
                f"{r['ci_high']:.6f}",
                f"{r['mean_clean_family'] + r['mean_rise_family']:.6f}",
                f"{r['mean_clean_ref'] + r['mean_rise_ref']:.6f}",
                SCOPE_LABEL[r["scope"]],
            ])

    print(f"[24_pfext] units={len(seen)} seed_rule={seed_rule} verdicts={verdicts_overall}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=pathlib.Path, default=NN / "results/thesis")
    ap.add_argument("--out-dir", type=pathlib.Path, default=NN / "results/thesis/pfext_report")
    ap.add_argument("--tables-dir", type=pathlib.Path, default=NN / "../../documentation/00-thesis/monography/tables")
    args = ap.parse_args()
    run_report(args.results_root, args.out_dir, args.tables_dir)


if __name__ == "__main__":
    main()
