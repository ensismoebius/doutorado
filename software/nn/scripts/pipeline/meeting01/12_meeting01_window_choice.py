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

With --tables DIR it writes instead the two tables of the thesis's appendix, on the folds that enter the results:

    prelim_window_choice.csv   base; validation error (mean over folds) and folds that chose each length
    prelim_window_test.csv     base, length; test error of the PCA, the ANN-AE and the SNN-AE, mean over the
                               held-out speakers or subjects, ANN-AE minus PCA, and in how many of them the
                               ANN-AE erred less. Read after the choice; it does not enter it.

The PCA is fitted here for every length (03_ stores it only for the chosen one), with k in the same proportion.

Usage, from software/nn: ~/.venv/bin/python scripts/pipeline/meeting01/12_meeting01_window_choice.py
                         ~/.venv/bin/python scripts/pipeline/meeting01/12_meeting01_window_choice.py --tables DIR
                         ~/.venv/bin/python scripts/pipeline/meeting01/12_meeting01_window_choice.py --self-test
"""
import argparse
import collections
import csv
import importlib.util
import json
import pathlib
import statistics
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))
from meeting01_results import RESULTS_FORMAT, ResultsError, is_headline_fold  # noqa: E402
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


SHOWN = {"fsdd": "FSDD", "audiomnist": "AudioMNIST", "eegmmidb": "EEGMMIDB", "siena": "Siena"}


def choice_rows(scores):
    """Rows of prelim_window_choice.csv; scores: {(base, fold): {length: validation error}}."""
    rows = []
    for b in ALL_BASES:
        folds = [s for (base, _), s in sorted(scores.items()) if base == b]
        chosen = collections.Counter(choose(s) for s in folds)
        row = {"base": SHOWN[b], "folds": len(folds)}
        for m in LENGTHS:
            tested = [s[m] for s in folds if m in s]
            if tested and len(tested) != len(folds):
                raise DecisionError(f"{b}: {m} samples tested in {len(tested)} of {len(folds)} folds; the means would not compare.")
            row |= {f"error{m}": f"{statistics.fmean(tested):.4f}" if tested else "", f"chosen{m}": chosen[m] if tested else ""}
        rows.append(row)
    return rows


def test_errors(root, base, fold, length, baselines, profile):
    """{model: {speaker or subject: mean test error}} of one fold, with the PCA fitted here."""
    folder, tag = ("meeting01", "meeting01_loso") if length == IN_USE else ("meeting01_window", f"meeting01_window{length}")
    result = baselines._process_fold(root / "results" / folder, tag, base, fold, profile)
    errors = collections.defaultdict(lambda: collections.defaultdict(list))
    one_code = profile.encodings[0]  # the references are the same number under every encoding
    for r in result.family_rows + [r for r in result.reference_rows if r["encoding"] == one_code]:
        if r["split"] == "test":
            errors[r["model"]][r["speaker_id"]].append(float(r["mse"]))
    means = {model: {who: statistics.fmean(e) for who, e in people.items()} for model, people in errors.items()}
    if len({frozenset(people) for people in means.values()}) != 1:
        raise DecisionError(f"{base}/fold{fold}, {length} samples: the models were not tested on the same people.")
    return means


def test_row(base, length, folds):
    """A row of prelim_window_test.csv; folds: what test_errors gives, one per fold."""
    people = [(f["pca"][who], f["ann-ae"][who], f["snn-ae"][who]) for f in folds for who in sorted(f["pca"])]
    pca, ann, snn = zip(*people)
    return {"base": SHOWN[base], "length": length, "groups": len(pca), "pca": f"{statistics.fmean(pca):.4f}",
            "ann": f"{statistics.fmean(ann):.4f}", "snn": f"{statistics.fmean(snn):.4f}",
            "ann_minus_pca": f"{statistics.fmean(a - p for a, p in zip(ann, pca)):.4f}",
            "ann_wins": sum(a < p for a, p in zip(ann, pca))}


def write_tables(root, out):
    """The appendix's tables: the validation errors that chose the length, and the test errors at every length."""
    spec = importlib.util.spec_from_file_location("baselines", pathlib.Path(__file__).with_name("03_meeting01_pca_mean_baselines.py"))
    baselines = importlib.util.module_from_spec(spec)
    sys.modules["baselines"] = baselines  # its dataclasses look their module up
    spec.loader.exec_module(baselines)
    profile = baselines.load_profile(root / "src/experiments/meeting01/profiles/meeting01-loso.json")
    cells_used = [(b, f) for b, f in sorted(EXPECTED_LENGTHS) if is_headline_fold(b, f)]
    scores = {(b, f): {m: score(root / SCORES / name(m, b, f), m, b, f) for m in lengths_for(b, f)} for b, f in cells_used}
    tests = []
    for b in ALL_BASES:
        for m in LENGTHS:
            folds = [test_errors(root, b, f, m, baselines, profile) for base, f in cells_used if base == b and m in lengths_for(b, f)]
            if folds:
                tests.append(test_row(b, m, folds))
    for file, rows in (("prelim_window_choice.csv", choice_rows(scores)), ("prelim_window_test.csv", tests)):
        with (out / file).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"[window-choice] {out / file}: {len(rows)} rows")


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
    rows = choice_rows({(b, 2): {64: 0.5, 256: 0.25} for b in ALL_BASES} | {("siena", 3): {64: 0.1, 256: 0.75}})
    if rows[3] != {"base": "Siena", "folds": 2, "error64": "0.3000", "chosen64": 1, "error128": "", "chosen128": "", "error256": "0.5000",
                   "chosen256": 1, "error512": "", "chosen512": "", "error1024": "", "chosen1024": ""}:
        raise AssertionError(f"choice_rows: {rows[3]}")
    row = test_row("fsdd", 64, [{"pca": {"1": 0.5, "2": 0.2}, "ann-ae": {"1": 0.4, "2": 0.4}, "snn-ae": {"1": 0.6, "2": 0.6}}])
    if (row["ann_minus_pca"], row["ann_wins"], row["groups"], row["pca"]) != ("0.0500", 1, 2, "0.3500"):
        raise AssertionError(f"test_row: {row}")
    print("[window-choice] self-test passed")


if __name__ == "__main__":
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description="Choose the window length of the preliminary study in each fold.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tables", type=pathlib.Path, metavar="DIR", help="write the appendix's two tables in DIR and choose nothing")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            if args.tables:
                write_tables(NN, args.tables)
                _dm.record("prelim_window_tables")
            else:
                run(NN)
        except (DecisionError, ResultsError) as e:
            sys.exit(f"[window-choice] ERROR: {e}")
