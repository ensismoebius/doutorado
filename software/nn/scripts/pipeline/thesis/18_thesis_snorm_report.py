#!/usr/bin/env python3
"""18_thesis_snorm_report.py -- pre-registered analysis of symmetric score normalization (S-norm).

PRE-REGISTERED (2026-12-27, BEFORE ANY RUN WITH S-NORM):
- Score: S-norm, Matejka et al. (Interspeech 2017) eq. (5):
      s_snorm(e, t) = 0.5 * ((s(e,t) - mu_e)/sd_e + (s(e,t) - mu_t)/sd_t)
  Cohort = outer-fold training rows (clean, same text split; never test speakers).
  mu and sd are speaker-equal-weighted mean and weighted population sd across all cohort recordings.
  No outlier rejection (at n=12 speakers, max |z| = (n-1)/sqrt(n) = 3.18 < 4).
  In the `test` dysphonia scope, enrolment is degraded too, so the Z half also sees the shift.
- Inner search and extractor selection keep using raw cosine EER.
- Raw EER/AUC remain the main result and stay bit-identical.
- Test statistic: EER(raw) - EER(s-norm), averaged over the cells of a base inside each (rep, fold)
  pair, Nadeau-Bengio corrected t on the 15 pairs.
  - Family A (clean): 2 bases x {dsnn, ann, cosine} = 6 tests, Holm.
  - Family B (whisper, DSNN): 2 bases x {voice, earlypron, latepron} x {probes, test} = 12 tests,
    averaged over the 4 whisper levels, Holm.
- A network that gives one output for every input leaves the cohort without spread (sd = 0): its S-norm
  score is 0 and the program counts it. The folds with that are counted in described.folds_constant_cohort.
- Described, not tested: Z-norm and T-norm alone, imagined fusion (Coretto only),
  mean cohort score per fold, and inner-fold raw vs S-norm EER bias check.

Outputs (--out-dir): snorm_report.json (verdicts, Family A, Family B, described).
Outputs (--tables-dir): snorm_test.csv (thesis table).

# command-center: label="Relatório da normalização S-norm" after="perfold" makes="software/nn/results/thesis/snorm_report/snorm_report.json" cost="segundos"
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import numpy as np

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from parameter_decisions import DecisionError, require_same_seed_rule  # noqa: E402
from thesis_cross_profile_significance import corrected_t, holm  # noqa: E402

sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
ALPHA = _PARAMS.get("report.statistics.alpha")
VOICE_LABEL = {"clean": "limpa", "probes": "sussurro (sondas)", "test": "sussurro (cadastro e sondas)"}  # no comma: LaTeX drops such a row in silence
NETWORK_LABEL = {"dsnn": "DSNN", "ann": "Rede gêmea", "cosine": "Cosseno"}
SOURCE_LABEL = {"all_clean": "todas", "voice": "voz", "earlypron": "fusão precoce", "latepron": "fusão tardia"}
K_FOLDS = _PARAMS.get("experiment.folds.outer")
REPS = tuple(range(_PARAMS.get("experiment.seed.repeats")))
FOLDS = tuple(range(K_FOLDS))
CLFS = ("dsnn", "ann", "cosine")
TEXTS = ("dep", "indep")
BASE_LABEL = {"coretto": "Pressel Coretto", "biomex": "BIOMEX-DB"}
CORETTO_SOURCES = ("voice", "eegpron", "eegimag", "earlypron", "earlyimag", "latepron", "lateimag")
BIOMEX_SOURCES = ("voice", "eegpron", "earlypron", "latepron")
WHISPER_SOURCES = ("voice", "earlypron", "latepron")
WHISPER_SCOPES = ("probes", "test")
WHISPER_LEVELS = tuple(round(x * 100) for x in _PARAMS.get("experiment.dysphonia.whisper_levels"))


def require_snorm_cell(fold_entry: dict, where: str, hidden: bool = False) -> dict:
    """Return the S-norm dict of a fold (or its hidden layer); refuse missing or silent cohort."""
    container = fold_entry.get("hidden_layer") if hidden else fold_entry
    if container is None:
        raise DecisionError(f"{where}: missing hidden_layer entry")
    if hidden:
        if "cohort_zero_embeddings" not in container or container["cohort_zero_embeddings"] is None:
            raise DecisionError(f"{where}: missing cohort_zero_embeddings field")
        _ = int(container["cohort_zero_embeddings"])  # Rule Z: zero cohort rows score 0.0 and remain valid
    sn = container.get("snorm")
    if sn is None:
        raise DecisionError(f"{where}: missing snorm metrics; refusing to average")
    if "constant_cohorts" not in sn:
        raise DecisionError(f"{where}: missing constant_cohorts (made by a program older than 2026-12-28)")
    return sn


def _inner_eer_layer(fold_entry: dict, where: str) -> str:
    """Return 'output' or 'hidden' for a neural fold.

    Every neural unit of perfold/pfbiomex with S-norm is scored with a chosen network and carries a
    'network' block with layer in {'output', 'hidden'}. A missing block means an old result is in
    the folder and must be refused.
    """
    net_info = fold_entry.get("network")
    if net_info is None:
        raise DecisionError(
            f"{where}: missing network block (old result in folder; expected a fold scored with the chosen network)"
        )
    layer = net_info.get("layer")
    if layer not in ("output", "hidden"):
        raise DecisionError(f"{where}: missing or invalid network.layer {layer!r}")
    return layer


def _load_unit(results_dir: pathlib.Path, stem: str, rep: int) -> tuple[pathlib.Path, dict[int, float], dict[int, dict]]:
    summary = results_dir / f"e05_e05_{stem}_rep{rep}_summary.json"
    metrics = results_dir / f"e05_e05_{stem}_rep{rep}_metrics.csv"
    if not summary.is_file():
        raise DecisionError(f"Missing summary: {summary}")
    data = json.loads(summary.read_text(encoding="utf-8"))
    results = data.get("results") or []
    if len(results) != 1:
        raise DecisionError(f"{summary}: expected 1 result entry, got {len(results)}")
    fms = {int(fm["fold"]): fm for fm in results[0].get("fold_models", [])}
    if set(fms.keys()) != set(FOLDS):
        raise DecisionError(f"{summary}: expected folds {FOLDS}, got {sorted(fms.keys())}")
    if not metrics.is_file():
        raise DecisionError(f"Missing metrics CSV (refusing fallback to summary): {metrics}")
    raw_eers: dict[int, float] = {}
    with metrics.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw_eers[int(row["fold"])] = float(row["eer"])
    if set(raw_eers.keys()) != set(FOLDS):
        raise DecisionError(f"{stem} rep{rep}: expected EER for folds {FOLDS}, got {sorted(raw_eers.keys())}")
    for f, fm in fms.items():
        require_snorm_cell(fm, f"{stem} rep{rep} fold{f}", hidden=False)
    return summary, raw_eers, fms


def _paired_test(raw_map: dict[tuple[int, int], float], sn_map: dict[tuple[int, int], float]) -> tuple[float, float | None, str]:
    keys = sorted(raw_map)
    if keys != sorted(sn_map):
        raise DecisionError("Mismatched (rep, fold) pairs in S-norm test")
    r = np.asarray([raw_map[k] for k in keys], dtype=float)
    s = np.asarray([sn_map[k] for k in keys], dtype=float)
    delta = float(np.mean(r - s))  # positive = S-norm reduced EER
    p, note = corrected_t(r, s, K_FOLDS)
    return delta, p, note


def _verdict_label(delta: float, p_holm: float) -> str:
    if p_holm < ALPHA and delta > 0.0:
        return "helps"
    if p_holm < ALPHA and delta < 0.0:
        return "hurts"
    return "no effect detected"


def _family_verdict(rows: list[dict]) -> str:
    helps = any(r["p_holm"] < ALPHA and r["delta"] > 0 for r in rows)
    hurts = any(r["p_holm"] < ALPHA and r["delta"] < 0 for r in rows)
    if helps and hurts:
        return "mixed: S-norm helps in some cells, hurts in others"
    if helps:
        return "S-norm helps"
    if hurts:
        return "S-norm hurts"
    return "no effect detected"


def run_report(
    perfold_dir: pathlib.Path,
    pfbiomex_dir: pathlib.Path,
    out_dir: pathlib.Path,
    tables_dir: pathlib.Path,
) -> dict:
    seen: list[pathlib.Path] = []
    # Family A (clean): 2 bases x {dsnn, ann, cosine} = 6 tests (all 7 Coretto sources, 4 BIOMEX-DB).
    fam_a_rows: list[dict] = []
    fam_a_pvals: dict[str, float] = {}
    cohort_means: list[float] = []
    z_deltas: list[float] = []
    t_deltas: list[float] = []
    inner_biases: list[float] = []
    inner_hidden_left_out = 0
    constant_folds = 0

    clean_bases = (
        ("coretto", "pf01", perfold_dir, CORETTO_SOURCES),
        ("biomex", "pfbx01", pfbiomex_dir, BIOMEX_SOURCES),
    )
    for base, prefix, rdir, sources in clean_bases:
        for clf in CLFS:
            raw_rf: dict[tuple[int, int], float] = {}
            sn_rf: dict[tuple[int, int], float] = {}
            per_cell_raw: dict[tuple[int, int], list[float]] = {(r, f): [] for r in REPS for f in FOLDS}
            per_cell_sn: dict[tuple[int, int], list[float]] = {(r, f): [] for r in REPS for f in FOLDS}
            for src in sources:
                for text in TEXTS:
                    stem = f"{prefix}_{clf}_{src}_{text}"
                    for rep in REPS:
                        sp, raw_eers, fms = _load_unit(rdir, stem, rep)
                        seen.append(sp)
                        for f in FOLDS:
                            sn = require_snorm_cell(fms[f], f"{stem} rep{rep} fold{f}")
                            constant_folds += int(sn["constant_cohorts"]) > 0
                            per_cell_raw[(rep, f)].append(raw_eers[f])
                            per_cell_sn[(rep, f)].append(float(sn["eer_snorm"]))
                            cohort_means.append(float(sn["mean_cohort_score"]))
                            z_deltas.append(raw_eers[f] - float(sn["eer_znorm"]))
                            t_deltas.append(raw_eers[f] - float(sn["eer_tnorm"]))
                            sel = fms[f].get("selection")
                            if clf != "cosine":
                                if not sel or not sel.get("grid"):
                                    raise DecisionError(f"{stem} rep{rep} fold{f}: missing selection.grid")
                                gp = sel["grid"][int(sel["grid_index"])]
                                if "mean_inner_eer_snorm" not in gp or gp["mean_inner_eer_snorm"] is None:
                                    raise DecisionError(f"{stem} rep{rep} fold{f}: missing mean_inner_eer_snorm")
                                layer = _inner_eer_layer(fms[f], f"{stem} rep{rep} fold{f}")
                                if layer == "output":
                                    inner_biases.append(float(gp["mean_inner_eer"]) - float(gp["mean_inner_eer_snorm"]))
                                else:
                                    inner_hidden_left_out += 1
            for k in sorted(per_cell_raw):
                raw_rf[k] = float(np.mean(per_cell_raw[k]))
                sn_rf[k] = float(np.mean(per_cell_sn[k]))
            delta, p, note = _paired_test(raw_rf, sn_rf)
            key = f"clean:{base}:{clf}"
            fam_a_pvals[key] = 1.0 if p is None else p
            fam_a_rows.append({
                "family": "A_clean",
                "key": key,
                "base": base,
                "classifier": clf,
                "source": "all_clean",
                "scope": "clean",
                "mean_raw": float(np.mean(list(raw_rf.values()))),
                "mean_snorm": float(np.mean(list(sn_rf.values()))),
                "delta": delta,
                "p_raw": p,
                "note": note,
            })
    fam_a_holm = holm(fam_a_pvals)
    for r in fam_a_rows:
        r["p_holm"] = fam_a_holm[r["key"]]
        r["verdict"] = _verdict_label(r["delta"], r["p_holm"])

    # Family B (whisper, DSNN): real profile names in perfold/pfbiomex: pf01_dysph_<src>_<scope>_l<lvl>.
    fam_b_rows: list[dict] = []
    fam_b_pvals: dict[str, float] = {}
    whisper_bases = (
        ("coretto", "pf01_dysph", perfold_dir),
        ("biomex", "pfbx01_dysph", pfbiomex_dir),
    )
    for base, prefix, rdir in whisper_bases:
        for src in WHISPER_SOURCES:
            for scope in WHISPER_SCOPES:
                raw_rf = {}
                sn_rf = {}
                per_lvl_raw: dict[tuple[int, int], list[float]] = {(r, f): [] for r in REPS for f in FOLDS}
                per_lvl_sn: dict[tuple[int, int], list[float]] = {(r, f): [] for r in REPS for f in FOLDS}
                for lvl in WHISPER_LEVELS:
                    stem = f"{prefix}_{src}_{scope}_l{lvl}"
                    for rep in REPS:
                        sp, raw_eers, fms = _load_unit(rdir, stem, rep)
                        seen.append(sp)
                        for f in FOLDS:
                            sn = require_snorm_cell(fms[f], f"{stem} rep{rep} fold{f}")
                            constant_folds += int(sn["constant_cohorts"]) > 0
                            per_lvl_raw[(rep, f)].append(raw_eers[f])
                            per_lvl_sn[(rep, f)].append(float(sn["eer_snorm"]))
                for k in sorted(per_lvl_raw):
                    raw_rf[k] = float(np.mean(per_lvl_raw[k]))
                    sn_rf[k] = float(np.mean(per_lvl_sn[k]))
                delta, p, note = _paired_test(raw_rf, sn_rf)
                key = f"whisper:{base}:{src}:{scope}"
                fam_b_pvals[key] = 1.0 if p is None else p
                fam_b_rows.append({
                    "family": "B_whisper",
                    "key": key,
                    "base": base,
                    "classifier": "dsnn",
                    "source": src,
                    "scope": scope,
                    "mean_raw": float(np.mean(list(raw_rf.values()))),
                    "mean_snorm": float(np.mean(list(sn_rf.values()))),
                    "delta": delta,
                    "p_raw": p,
                    "note": note,
                })
    fam_b_holm = holm(fam_b_pvals)
    for r in fam_b_rows:
        r["p_holm"] = fam_b_holm[r["key"]]
        r["verdict"] = _verdict_label(r["delta"], r["p_holm"])

    seed_rule = require_same_seed_rule(seen, "18_snorm")

    report = {
        "units": len(seen),
        "seed_rule": seed_rule,
        "verdict_clean": _family_verdict(fam_a_rows),
        "verdict_whisper": _family_verdict(fam_b_rows),
        "family_a_clean": fam_a_rows,
        "family_b_whisper": fam_b_rows,
        "described": {
            "mean_znorm_delta": float(np.mean(z_deltas)),
            "mean_tnorm_delta": float(np.mean(t_deltas)),
            "mean_cohort_score": float(np.mean(cohort_means)),
            "mean_inner_eer_minus_snorm_output_only": float(np.mean(inner_biases)) if inner_biases else None,
            "inner_eer_output_folds": len(inner_biases),
            "inner_eer_hidden_folds_left_out": inner_hidden_left_out,
            "folds_constant_cohort": constant_folds,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "snorm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_path = tables_dir / "snorm_test.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        # The thesis reads this file: labels in Portuguese, and the change as S-norm minus raw (negative = fewer errors).
        w.writerow(["voice", "base", "classifier", "source", "eer_raw", "eer_snorm", "change", "p_holm"])
        for r in fam_a_rows + fam_b_rows:
            w.writerow([
                VOICE_LABEL[r["scope"]],
                BASE_LABEL[r["base"]],
                NETWORK_LABEL[r["classifier"]],
                SOURCE_LABEL[r["source"]],
                f"{r['mean_raw']:.4f}",
                f"{r['mean_snorm']:.4f}",
                f"{round(r['mean_snorm'], 4) - round(r['mean_raw'], 4):.4f}",
                f"{r['p_holm']:.3f}",
            ])

    print(f"[18_snorm] units={len(seen)} seed_rule={seed_rule} "
          f"clean='{report['verdict_clean']}' whisper='{report['verdict_whisper']}'")
    return report


def main() -> None:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=pathlib.Path, default=NN / "results/thesis",
                    help="Root thesis results directory containing perfold/ and pfbiomex/.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=NN / "results/thesis/snorm_report")
    ap.add_argument("--tables-dir", type=pathlib.Path, default=NN / "../../documentation/00-thesis/monography/tables")
    args = ap.parse_args()
    run_report(
        args.results_dir / "perfold",
        args.results_dir / "pfbiomex",
        args.out_dir,
        args.tables_dir,
    )
    _dm.record("snorm_report")


if __name__ == "__main__":
    main()
