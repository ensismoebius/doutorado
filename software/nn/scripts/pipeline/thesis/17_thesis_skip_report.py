#!/usr/bin/env python3
"""17_thesis_skip_report.py -- pre-registered analysis of phase pfskip (residual shortcut, without tdBN).

PRE-REGISTERED (2026-12-27, BEFORE ANY RUN OF pfskip):
- Arms: `skip` (residual_shortcut=true) | `plain` (residual_shortcut=false) for residual_blocks B in
  {1, 2, 4, 8}; single arm for B = 0 (no shortcut: both versions are the exact same network).
- Networks: dsnn, ann. Width fixed at 128, tdBN off.
- Cells: Coretto (voice, eegpron, eegimag) and BIOMEX-DB (voice, eegpron), each dep and indep = 10 cells.
  Total: 10 x 2 x (1 + 2 x 4) = 180 profiles x 3 repetitions = 540 units.
- Per fold: extractor chosen on training speakers among HANDCRAFTED candidates only; inner search
  chooses (learning_rate, weight_decay) (2 x 2 of SELECTION_GRID) separately for each arm. Same folds.
  AMENDED 2026-12-29, before any EER of these units was read: the fold also offers the autoencoders that won a fold in
  phase pfae, so that both tests of networks read one vector. It changes BIOMEX-DB voice only (108 units, run again).
- Test 1 (the shortcut question, answers and chooses nothing):
    delta = EER(plain) - EER(skip), averaged over cells of a base inside each (rep, fold) pair;
    Nadeau-Bengio corrected t on the 15 pairs; Holm over 2 networks x 4 depths x 2 bases = 16 tests.
    "helps" if delta > 0 and p_holm < 0.05; "hurts" if delta < 0 and p_holm < 0.05; else "no effect detected".
- Test 2 (does depth help without tdBN? answers and chooses nothing):
    delta = EER(skip, B) - EER(skip, 1) for B in {0, 4, 8}; same statistic; Holm over 2 x 3 x 2 = 12 tests.
- Selection rule (replaces outer-test selection):
    Each outer fold picks among the 9 options {(skip,0)} U ({skip,plain} x {1,2,4,8}) by lowest INNER EER
    (training speakers only). The picked option's outer test EER is compared with (skip, B=1) on the
    same folds: corrected t, Holm over 10 cells x 2 networks = 20 tests.
- Described, not tested: per-signal and per-text-mode deltas; final training loss, epochs used,
  silent neuron share, spikes per inference (dsnn). (Per-layer gradient norms are not recorded in
  summary.json by the C++ binary today and therefore are not reported here.)

Outputs (--out-dir): report.json (verdicts, all tests, selection counts, described values).
Outputs (--tables-dir): skip_test.csv (thesis table).

# command-center: label="Relatório das conexões residuais (pfskip)" after="pfskip" makes="software/nn/results/thesis/pfskip_report/report.json" cost="segundos"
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
K_FOLDS = _PARAMS.get("experiment.folds.outer")
REPS = tuple(range(_PARAMS.get("experiment.seed.repeats")))
FOLDS = tuple(range(K_FOLDS))
NETWORKS = ("dsnn", "ann")
TEXTS = ("dep", "indep")
_PFSKIP_BLOCKS = tuple(_PARAMS.get("experiment.selection.pfskip_blocks"))
DEPTHS_PAIRED = _PFSKIP_BLOCKS[1:]
DEPTHS_VS_1 = (_PFSKIP_BLOCKS[0], _PFSKIP_BLOCKS[3], _PFSKIP_BLOCKS[4])
BASE_LABEL = {"coretto": "Pressel Coretto", "biomex": "BIOMEX-DB"}
NETWORK_LABEL = {"dsnn": "Rede de pulsos (DSNN)", "ann": "Rede sem pulsos (ANN)"}
BASES = (
    ("pfskip", "coretto", ("voice", "eegpron", "eegimag")),
    ("pfbxskip", "biomex", ("voice", "eegpron")),
)
OPTIONS: list[tuple[str, int]] = [("skip", 0)] + [
    (arm, b) for b in DEPTHS_PAIRED for arm in ("skip", "plain")
]


def _profile_stem(prefix: str, net: str, src: str, text: str, b: int, arm: str) -> str:
    if b == 0:
        return f"{prefix}_{net}_{src}_{text}_b0"
    return f"{prefix}_{net}_{src}_{text}_b{b}_{arm}"


def _read_fold_eers(results_dir: pathlib.Path, stem: str, rep: int) -> tuple[pathlib.Path, dict[int, float], dict[int, dict]]:
    summary = results_dir / f"e05_e05_{stem}_rep{rep}_summary.json"
    metrics = results_dir / f"e05_e05_{stem}_rep{rep}_metrics.csv"
    if not summary.is_file():
        raise DecisionError(f"Missing summary: {summary}")
    data = json.loads(summary.read_text(encoding="utf-8"))
    results = data.get("results") or []
    if len(results) != 1:
        raise DecisionError(f"{summary}: expected 1 result entry, got {len(results)}")
    fold_models = {int(fm["fold"]): fm for fm in results[0].get("fold_models", [])}
    if set(fold_models.keys()) != set(FOLDS):
        raise DecisionError(f"{summary}: expected folds {FOLDS}, got {sorted(fold_models.keys())}")

    if not metrics.is_file():
        raise DecisionError(f"Missing metrics CSV (refusing fallback to summary): {metrics}")
    eers: dict[int, float] = {}
    with metrics.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eers[int(row["fold"])] = float(row["eer"])
    if set(eers.keys()) != set(FOLDS):
        raise DecisionError(f"{stem} rep{rep}: expected EER for folds {FOLDS}, got {sorted(eers.keys())}")
    return summary, eers, fold_models


def _inner_eer_of(fold_entry: dict, where: str) -> float:
    sel = fold_entry.get("selection")
    if not sel:
        raise DecisionError(f"{where}: missing selection block")
    grid = sel.get("grid")
    idx = sel.get("grid_index")
    if not grid or idx is None or not (0 <= int(idx) < len(grid)):
        raise DecisionError(f"{where}: invalid selection.grid / grid_index")
    val = grid[int(idx)].get("mean_inner_eer")
    if val is None or not np.isfinite(float(val)):
        raise DecisionError(f"{where}: non-finite mean_inner_eer")
    return float(val)


def _verdict_label(delta: float, p_holm: float) -> str:
    if p_holm < ALPHA and delta > 0.0:
        return "helps"
    if p_holm < ALPHA and delta < 0.0:
        return "hurts"
    return "no effect detected"


def _paired_test(a_map: dict[tuple[int, int], float], b_map: dict[tuple[int, int], float]) -> tuple[float, float | None, str]:
    keys = sorted(a_map)
    if keys != sorted(b_map):
        raise DecisionError("Mismatched (rep, fold) pairs in paired test")
    a = np.asarray([a_map[k] for k in keys], dtype=float)
    b = np.asarray([b_map[k] for k in keys], dtype=float)
    delta = float(np.mean(a - b))
    p, note = corrected_t(a, b, K_FOLDS)
    return delta, p, note


def _family_verdict(rows: list[dict], positive_word: str, negative_word: str) -> str:
    pos = any(r["p_holm"] < ALPHA and r["delta"] > 0 for r in rows)
    neg = any(r["p_holm"] < ALPHA and r["delta"] < 0 for r in rows)
    if pos and neg:
        return f"mixed: {positive_word} in some, {negative_word} in others"
    if pos:
        return positive_word
    if neg:
        return negative_word
    return "no effect detected"


def run_report(results_dir: pathlib.Path, out_dir: pathlib.Path, tables_dir: pathlib.Path) -> dict:
    # Load all 540 summaries strictly (missing cell = refused).
    summaries_seen: list[pathlib.Path] = []
    data: dict[tuple[str, str, str, str, int, str, int], tuple[dict[int, float], dict[int, dict]]] = {}
    for prefix, base, sources in BASES:
        for net in NETWORKS:
            for src in sources:
                for text in TEXTS:
                    for arm, b in OPTIONS:
                        stem = _profile_stem(prefix, net, src, text, b, arm)
                        for rep in REPS:
                            s_path, eers, fms = _read_fold_eers(results_dir, stem, rep)
                            summaries_seen.append(s_path)
                            data[(base, net, src, text, b, arm, rep)] = (eers, fms)

    seed_rule = require_same_seed_rule(summaries_seen, "17_pfskip")

    # Test 1: shortcut question — delta = EER(plain) - EER(skip), 2 nets x 4 depths x 2 bases = 16 tests.
    test1_rows: list[dict] = []
    t1_pvals: dict[str, float] = {}
    for prefix, base, sources in BASES:
        for net in NETWORKS:
            for b in DEPTHS_PAIRED:
                plain_rf: dict[tuple[int, int], float] = {}
                skip_rf: dict[tuple[int, int], float] = {}
                for rep in REPS:
                    for f in FOLDS:
                        plain_vals = [data[(base, net, src, text, b, "plain", rep)][0][f] for src in sources for text in TEXTS]
                        skip_vals = [data[(base, net, src, text, b, "skip", rep)][0][f] for src in sources for text in TEXTS]
                        plain_rf[(rep, f)] = float(np.mean(plain_vals))
                        skip_rf[(rep, f)] = float(np.mean(skip_vals))
                delta, p, note = _paired_test(plain_rf, skip_rf)
                key = f"{base}:{net}:B{b}"
                t1_pvals[key] = 1.0 if p is None else p
                test1_rows.append({
                    "test": "shortcut",
                    "key": key,
                    "base": base,
                    "network": net,
                    "blocks": b,
                    "mean_plain": float(np.mean(list(plain_rf.values()))),
                    "mean_skip": float(np.mean(list(skip_rf.values()))),
                    "delta": delta,
                    "p_raw": p,
                    "note": note,
                })
    t1_holm = holm(t1_pvals)
    for r in test1_rows:
        r["p_holm"] = t1_holm[r["key"]]
        r["verdict"] = _verdict_label(r["delta"], r["p_holm"])

    # Test 2: depth without tdBN — delta = EER(skip, B) - EER(skip, 1), 2 nets x 3 depths x 2 bases = 12 tests.
    test2_rows: list[dict] = []
    t2_pvals: dict[str, float] = {}
    for prefix, base, sources in BASES:
        for net in NETWORKS:
            for b in DEPTHS_VS_1:
                cur_rf: dict[tuple[int, int], float] = {}
                ref_rf: dict[tuple[int, int], float] = {}
                for rep in REPS:
                    for f in FOLDS:
                        cur_rf[(rep, f)] = float(np.mean([data[(base, net, src, text, b, "skip", rep)][0][f] for src in sources for text in TEXTS]))
                        ref_rf[(rep, f)] = float(np.mean([data[(base, net, src, text, 1, "skip", rep)][0][f] for src in sources for text in TEXTS]))
                delta, p, note = _paired_test(cur_rf, ref_rf)
                key = f"{base}:{net}:B{b}_vs_B1"
                t2_pvals[key] = 1.0 if p is None else p
                test2_rows.append({
                    "test": "depth_vs_b1",
                    "key": key,
                    "base": base,
                    "network": net,
                    "blocks": b,
                    "mean_b": float(np.mean(list(cur_rf.values()))),
                    "mean_b1": float(np.mean(list(ref_rf.values()))),
                    "delta": delta,
                    "p_raw": p,
                    "note": note,
                })
    t2_holm = holm(t2_pvals)
    for r in test2_rows:
        r["p_holm"] = t2_holm[r["key"]]
        r["verdict"] = _verdict_label(-r["delta"], r["p_holm"])  # positive delta = worse than B=1

    # Selection rule: pick among the 9 options per (cell, net, rep, fold) by lowest INNER EER only.
    sel_rows: list[dict] = []
    sel_pvals: dict[str, float] = {}
    pick_counts: dict[str, int] = {f"{arm}_B{b}": 0 for arm, b in OPTIONS}
    for prefix, base, sources in BASES:
        for net in NETWORKS:
            for src in sources:
                for text in TEXTS:
                    picked_rf: dict[tuple[int, int], float] = {}
                    ref_rf: dict[tuple[int, int], float] = {}
                    for rep in REPS:
                        for f in FOLDS:
                            best_opt = None
                            best_inner = float("inf")
                            for arm, b in OPTIONS:
                                inner = _inner_eer_of(
                                    data[(base, net, src, text, b, arm, rep)][1][f],
                                    f"{base}/{net}/{src}/{text}/B{b}/{arm}/rep{rep}/fold{f}",
                                )
                                if inner < best_inner:
                                    best_inner = inner
                                    best_opt = (arm, b)
                            assert best_opt is not None
                            pick_counts[f"{best_opt[0]}_B{best_opt[1]}"] += 1
                            picked_rf[(rep, f)] = data[(base, net, src, text, best_opt[1], best_opt[0], rep)][0][f]
                            ref_rf[(rep, f)] = data[(base, net, src, text, 1, "skip", rep)][0][f]
                    delta, p, note = _paired_test(picked_rf, ref_rf)
                    key = f"{base}:{net}:{src}:{text}"
                    sel_pvals[key] = 1.0 if p is None else p
                    sel_rows.append({
                        "test": "selection_vs_skip_b1",
                        "key": key,
                        "base": base,
                        "network": net,
                        "source": src,
                        "text_mode": text,
                        "mean_picked": float(np.mean(list(picked_rf.values()))),
                        "mean_skip_b1": float(np.mean(list(ref_rf.values()))),
                        "delta": delta,
                        "p_raw": p,
                        "note": note,
                    })
    sel_holm = holm(sel_pvals)
    for r in sel_rows:
        r["p_holm"] = sel_holm[r["key"]]
        r["verdict"] = _verdict_label(-r["delta"], r["p_holm"])

    # Described diagnostics per (network, blocks, arm) — refuse missing fields loudly.
    described: list[dict] = []
    for net in NETWORKS:
        for arm, b in OPTIONS:
            losses, epochs, silent, spikes = [], [], [], []
            for prefix, base, sources in BASES:
                for src in sources:
                    for text in TEXTS:
                        for rep in REPS:
                            _, fms = data[(base, net, src, text, b, arm, rep)]
                            for f, fm in fms.items():
                                where = f"{base}/{net}/{src}/{text}/B{b}/{arm}/rep{rep}/fold{f}"
                                if "final_train_loss" not in fm or fm["final_train_loss"] is None:
                                    raise DecisionError(f"{where}: missing final_train_loss")
                                if "epochs_run" not in fm or fm["epochs_run"] is None:
                                    raise DecisionError(f"{where}: missing epochs_run")
                                losses.append(float(fm["final_train_loss"]))
                                epochs.append(float(fm["epochs_run"]))
                                if net == "dsnn":
                                    sl = fm.get("test_layer_silent_share")
                                    if not sl:
                                        raise DecisionError(f"{where}: missing test_layer_silent_share")
                                    en = fm.get("energy")
                                    if not en or "spikes" not in en:
                                        raise DecisionError(f"{where}: missing energy.spikes")
                                    silent.append(float(np.mean(sl)))
                                    spikes.append(float(en["spikes"]))
            described.append({
                "network": net,
                "blocks": b,
                "arm": arm,
                "mean_final_train_loss": float(np.mean(losses)),
                "mean_epochs_run": float(np.mean(epochs)),
                "mean_silent_share": float(np.mean(silent)) if net == "dsnn" else None,
                "mean_spikes": float(np.mean(spikes)) if net == "dsnn" else None,
            })

    # Per-signal and per-text-mode mean shortcut deltas (plain - skip), described only.
    per_signal_text_deltas: list[dict] = []
    for prefix, base, sources in BASES:
        for net in NETWORKS:
            for src in sources:
                for text in TEXTS:
                    for b in DEPTHS_PAIRED:
                        diffs = [
                            data[(base, net, src, text, b, "plain", rep)][0][f]
                            - data[(base, net, src, text, b, "skip", rep)][0][f]
                            for rep in REPS
                            for f in FOLDS
                        ]
                        per_signal_text_deltas.append({
                            "base": BASE_LABEL[base],
                            "network": NETWORK_LABEL[net],
                            "source": src,
                            "text_mode": text,
                            "blocks": b,
                            "mean_delta_plain_minus_skip": float(np.mean(diffs)),
                        })

    report = {
        "units": len(summaries_seen),
        "seed_rule": seed_rule,
        "verdict_shortcut": _family_verdict(test1_rows, "shortcut helps", "shortcut hurts"),
        "verdict_depth_vs_b1": _family_verdict(test2_rows, "depth hurts vs B=1", "depth helps vs B=1"),
        "verdict_selection_vs_skip_b1": _family_verdict(sel_rows, "picked worse than skip B=1", "picked better than skip B=1"),
        "test1_shortcut": test1_rows,
        "test2_depth_vs_b1": test2_rows,
        "selection_vs_skip_b1": sel_rows,
        "selection_pick_counts": pick_counts,
        "described": described,
        "per_signal_text_deltas": per_signal_text_deltas,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_path = tables_dir / "skip_test.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["base", "network", "blocks", "eer_skip", "eer_plain", "delta", "p_value", "p_holm"])
        for r in test1_rows:
            w.writerow([
                BASE_LABEL[r["base"]],
                NETWORK_LABEL[r["network"]],
                r["blocks"],
                f"{r['mean_skip']:.6f}",
                f"{r['mean_plain']:.6f}",
                f"{r['delta']:.6f}",
                "" if r["p_raw"] is None else f"{r['p_raw']:.6g}",
                f"{r['p_holm']:.6g}",
            ])

    depth_path = tables_dir / "skip_depth.csv"
    with depth_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["base", "network", "blocks", "eer_b", "eer_b1", "delta", "p_value", "p_holm"])
        for r in test2_rows:
            w.writerow([
                BASE_LABEL[r["base"]],
                NETWORK_LABEL[r["network"]],
                r["blocks"],
                f"{r['mean_b']:.6f}",
                f"{r['mean_b1']:.6f}",
                f"{r['delta']:.6f}",
                "" if r["p_raw"] is None else f"{r['p_raw']:.6g}",
                f"{r['p_holm']:.6g}",
            ])

    print(f"[17_pfskip] units={len(summaries_seen)} seed_rule={seed_rule} "
          f"shortcut='{report['verdict_shortcut']}' depth='{report['verdict_depth_vs_b1']}' "
          f"selection='{report['verdict_selection_vs_skip_b1']}'")
    return report


def main() -> None:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=pathlib.Path, default=NN / "results/thesis/pfskip")
    ap.add_argument("--out-dir", type=pathlib.Path, default=NN / "results/thesis/pfskip_report")
    ap.add_argument("--tables-dir", type=pathlib.Path, default=NN / "../../documentation/00-thesis/monography/tables")
    args = ap.parse_args()
    run_report(args.results_dir, args.out_dir, args.tables_dir)
    _dm.record("skip_report")


if __name__ == "__main__":
    main()
