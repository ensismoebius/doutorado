#!/usr/bin/env python3
"""12_meeting01_window_choice.py -- which window length the preliminary study uses, in each fold.

The problem. The study was run with 256 samples. The window test (11_) repeats it with other lengths.
The length has to come from the people the networks did not train on and the final test did not see,
or the result would be measured on the data that chose it.

The rule, written on 2026-12-26 before any score was compared:

    score(M) = mean over the 5 runs of (validation error of the SNN-AE + of the ANN-AE) / 2
    the fold takes the length with the smallest score; an exact tie keeps 256, or takes the shorter

Each network's error is the mean over fresh seeds, trained on the fold's training people and measured
on its validation person or block (`meeting01 --validate-selected`). No test error is read. The two
networks weigh the same, so the length favours neither side of the comparison.

Two limits of the score. Each window is standardised on its own, so its mean and deviation are given
to every length for free, and a short window gets them more often per second of signal. The number of
windows is capped, not the seconds: 150 long windows cover more signal than 150 short ones, and a
base of short recordings may have fewer than 150 long ones.

The test measured one base of each kind, FSDD (voice) and EEGMMIDB (EEG), in the result folds. When
every fold of a kind takes 256, the other cells of that kind keep 256 and the choice file says they
were not measured. When some fold takes another length, they are left out of the choice:
parameter_decisions.py then reports them as a gap, and nothing is published until they are measured.

The scores are made here from the finished folds, one call per length, base and fold (M = 256 uses
meeting01-loso.json):

    out/build/max-performance/src/experiments/meeting01/meeting01 --comparative-config <profile> \\
        --dataset <base> --cv-fold <fold> --no-tui --validate-selected results/meeting01_window/validation

# command-center: label="Escolher o tamanho da janela" after="windowval" makes="software/nn/results/decisions/window.json" cost="segundos"

Usage, from software/nn: ~/.venv/bin/python scripts/pipeline/meeting01/12_meeting01_window_choice.py
                         ~/.venv/bin/python scripts/pipeline/meeting01/12_meeting01_window_choice.py --self-test
"""
import argparse
import itertools
import json
import pathlib
import statistics
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))
from meeting01_results import RESULTS_FORMAT  # noqa: E402
from parameter_decisions import DecisionError, write_choice  # noqa: E402

LENGTHS = (64, 128, 256, 512, 1024)
# Single-line per-(base, fold) length specification (decision 2026-12-28):
# AudioMNIST & Siena: 64, 128, 256 (stored), 512 across all 6 folds; FSDD & EEGMMIDB: fold 0 at 64, 128, 256, 512, folds 2..5 at all 5.
EXPECTED_LENGTHS = {
    **{(b, f): (64, 128, 256, 512) for b in ("audiomnist", "siena") for f in range(6)},
    **{(b, 0): (64, 128, 256, 512) for b in ("fsdd", "eegmmidb")},
    **{(b, f): (64, 128, 256, 512, 1024) for b in ("fsdd", "eegmmidb") for f in (2, 3, 4, 5)},
}
IN_USE = 256
FOLDS = (0, 2, 3, 4, 5)
KINDS = {"fsdd": ("fsdd", "audiomnist"), "eegmmidb": ("eegmmidb", "siena")}  # measured base: bases of its kind
ALL_BASES = ("fsdd", "audiomnist", "eegmmidb", "siena")
ALL_FOLDS = range(6)
RUNS = 5
SEEDS = 3  # evaluation.ga.snn.winner_seeds
SAME = 1e-5  # the SNN-AE is measured again: it must give back the error its run recorded
SCORES = "results/meeting01_window/validation"
RULE = ("smallest mean, over 5 runs, of the validation errors of the SNN-AE and the ANN-AE, in each fold; "
        "an exact tie keeps 256; no test error read")


def lengths_for(base, fold):
    """The window lengths tested for (base, fold)."""
    return EXPECTED_LENGTHS[(base, fold)]


def untested_lengths(base, fold):
    """Lengths in LENGTHS that were intentionally not tested for (base, fold)."""
    tested = set(lengths_for(base, fold))
    return tuple(m for m in LENGTHS if m not in tested)


def name(length, base, fold):
    """The file --validate-selected writes for a cell."""
    tag = "meeting01_loso" if length == IN_USE else f"meeting01_window{length}"
    return f"{tag}_{base}_fold{fold}_validation_scores.json"


def score(path, length, base, fold):
    """score(M) of one cell, after checking that the file is what its name says."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if (d["window_size"], d["dataset"], d["cv_fold"], len(d["runs"])) != (length, base, fold, RUNS):
        raise DecisionError(f"{path} holds {d['window_size']}/{d['dataset']}/fold {d['cv_fold']} with {len(d['runs'])} runs; measure it again.")
    if d["results_format"] != RESULTS_FORMAT or {r["run_id"] for r in d["runs"]} != set(range(1, RUNS + 1)):
        raise DecisionError(f"{path}: results_format {d['results_format']}, or repeated runs; fetch the fold and measure it again.")
    means = []
    for run in d["runs"]:
        if len(run["snn_val_mse"]) != SEEDS or len(run["ann_val_mse"]) != SEEDS:
            raise DecisionError(f"{path}, run {run['run_id']}: the two networks need {SEEDS} seeds each; measure it again.")
        snn, ann = statistics.fmean(run["snn_val_mse"]), statistics.fmean(run["ann_val_mse"])
        if abs(snn - run["recorded_snn_val_mse"]) > SAME:
            raise DecisionError(f"{path}, run {run['run_id']}: the SNN-AE gave {snn:.6f} and its run recorded {run['recorded_snn_val_mse']:.6f}. "
                                "This machine does not reproduce the run; measure it where the run was made.")
        means.append((snn + ann) / 2)
    return statistics.fmean(means)


def choose(scores):
    """The length of one fold; scores: {length: score}."""
    best = min(scores.values())
    return IN_USE if scores[IN_USE] == best else min(m for m, s in scores.items() if s == best)


def cells(chosen):
    """({cell: value}, {cell: why it was not measured}) for the choice file; chosen: {(base, fold): length}."""
    values = {f"{b}/fold{f}": {"window_size": m} for (b, f), m in chosen.items()}
    kept = {}
    for (b, f) in chosen:
        untested = untested_lengths(b, f)
        if untested:
            kept[f"{b}/fold{f}"] = f"length(s) {', '.join(str(x) for x in untested)} not tested"
    for measured, bases in KINDS.items():
        for b in bases:
            for f in ALL_FOLDS:
                c = f"{b}/fold{f}"
                if c in values:
                    continue
                if {m for (bm, _), m in chosen.items() if bm == measured} == {IN_USE}:
                    kept[c] = f"not measured: every measured fold of {measured}, the same kind of signal, takes {IN_USE}"
    return values | {c: {"window_size": IN_USE} for c in kept if c not in values}, kept


def run(root):
    """Read every score, choose, write the choice and print it."""
    wanted = {
        (m, b, f): root / SCORES / name(m, b, f)
        for (b, f), ms in sorted(EXPECTED_LENGTHS.items())
        for m in ms
    }
    absent = [p.name for p in wanted.values() if not p.is_file()]
    if absent:
        raise DecisionError(f"{len(absent)} of {len(wanted)} scores are missing ({absent[0]}). Fetch the fold and measure it (see the header).")
    chosen = {}
    print(f"{'base':12}{'fold':>5}" + "".join(f"{m:>10}" for m in LENGTHS) + "   chosen")
    for b, f in sorted(EXPECTED_LENGTHS):
        ms = lengths_for(b, f)
        scores = {m: score(wanted[m, b, f], m, b, f) for m in ms}
        chosen[b, f] = choose(scores)
        cols = "".join(f"{scores[m]:>10.4f}" if m in scores else f"{'n/t':>10}" for m in LENGTHS)
        print(f"{b:12}{f:>5}{cols}   {chosen[b, f]}")
    values, kept = cells(chosen)
    out = write_choice("window", RULE, values, list(wanted.values()), kept, root)
    print(f"{out}: {len(values)} cells, {len(kept)} of them not measured")
    return values, kept


def self_test():
    """Made-up scores with known answers."""
    import tempfile
    if choose({64: 2.0, 256: 1.0, 512: 1.0}) != 256 or choose({64: 1.0, 128: 1.0, 256: 2.0}) != 64 or choose({128: 0.5, 256: 0.6}) != 128:
        raise AssertionError("choose")
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / SCORES).mkdir(parents=True)

        def put(best, recorded=0.0):
            for (b, f), ms in EXPECTED_LENGTHS.items():
                for m in ms:
                    snn, ann = (0.4, 0.2) if m == best[b] else (0.3, 0.5)  # means 0.3 and 0.4; the SNN alone would choose otherwise
                    rows = [{"run_id": r, "snn_val_mse": [snn] * 3, "ann_val_mse": [ann] * 3, "recorded_snn_val_mse": snn + recorded} for r in range(1, RUNS + 1)]
                    (root / SCORES / name(m, b, f)).write_text(json.dumps({"window_size": m, "dataset": b, "cv_fold": f, "results_format": RESULTS_FORMAT, "runs": rows}))
        put({"fsdd": 256, "audiomnist": 256, "eegmmidb": 256, "siena": 256})
        values, kept = run(root)
        if len(values) != 24 or {v["window_size"] for v in values.values()} != {256}:
            raise AssertionError(f"every fold takes 256: expected 24 cells, got {len(values)}")
        if "1024" not in kept.get("fsdd/fold0", "") or "1024" not in kept.get("audiomnist/fold0", ""):
            raise AssertionError("1024 must be recorded in not_tested for fsdd/fold0 and audiomnist/fold0")
        if "fsdd/fold2" in kept:
            raise AssertionError("fsdd/fold2 tests all 5 lengths")
        put({"fsdd": 128, "audiomnist": 256, "eegmmidb": 256, "siena": 256})
        values, kept = run(root)
        if values["fsdd/fold2"]["window_size"] != 128 or "fsdd/fold1" in values or "eegmmidb/fold1" not in kept:
            raise AssertionError("another length for fsdd leaves fsdd/fold1 as a gap, and eegmmidb/fold1 kept")
        put({"fsdd": 256, "audiomnist": 256, "eegmmidb": 256, "siena": 256}, recorded=0.01)
        for broken in (lambda: None, lambda: (root / SCORES / name(64, "fsdd", 2)).unlink()):
            broken()
            try:
                run(root)
            except DecisionError:
                continue
            raise AssertionError("a score that does not reproduce, or is missing, has to be refused")
    print("[window-choice] self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Choose the window length of the preliminary study in each fold.")
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        self_test()
    else:
        try:
            run(NN)
        except DecisionError as e:
            sys.exit(f"[window-choice] ERROR: {e}")
