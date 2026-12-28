#!/usr/bin/env python3
"""14_thesis_autoencoder_choice.py -- which extractor each outer fold uses, with every tested autoencoder offered.

The problem. In each outer fold the thesis builds the feature vector with every candidate extractor
and keeps the one with the lowest D_penalized (paraconsistent feature engineering), measured on the
training speakers. The candidates held 12 autoencoders (3 ANN-AEs, 9 SNN-AEs), all with 2 encoder
layers and, in the SNN-AE, the initial surrogate gradient and membrane reset. The test of those two
(p00neuron) found settings that score a little better, and the number of layers had never been
tested, so the others have to be offered too. Phase pfae ranks 81 autoencoders in each fold.

The rule, written on 2026-12-26 before any run of pfae:

    the fold keeps its present extractor unless one of the 69 new autoencoders has a strictly lower
    D_penalized on the fold's training speakers; then it takes the lowest of them

A configuration that does not answer within 2 s on a Raspberry Pi 3 is not offered
(15_thesis_response_time.py measures it; the limit was stated before the measurement).

It is the rule the program applies to its candidates, with the new ones placed after the old. The
same is done for the comparison that offers autoencoders only. No test error is read.

The 12 initial autoencoders are ranked again as a check: their D_penalized has to come back. The
poisson code gives slightly different numbers on another kind of processor, so a difference up to
TOLERANCE is accepted and printed; a larger one stops the script.

What follows. The choice goes to results/decisions/pfae.json, and parameter_decisions.py lists the
experiments with a fold whose extractor changed: those run again, with the new extractor offered.

# command-center: label="Escolher a configuração dos autoencoders" after="pfae" makes="software/nn/results/decisions/pfae.json" cost="segundos"

Usage, from software/nn: ~/.venv/bin/python scripts/pipeline/thesis/14_thesis_autoencoder_choice.py
"""
import argparse
import collections
import json
import pathlib
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
from parameter_decisions import DecisionError, extractor_of_summary, in_one_line, require_same_seed_rule, write_choice  # noqa: E402

RANKED = "results/thesis/pfae"
RESPONSE_TIME = "results/thesis/response_time/response_time.json"
IN_USE = ("perfold", "pfbiomex")  # every other phase uses the extractors of these folds (parameter_decisions checks it)
INITIAL, ALL = 12, 81
UNITS, FOLDS = 15, 5  # 5 signals of a base x 3 repetitions
TOLERANCE = 0.005
RULE = ("the fold's present extractor, unless a new autoencoder configuration has a strictly lower D_penalized on the fold's "
        "training speakers; no test error read")


def candidates(path):
    """{cell without the family: [(extractor, D_penalized)]} of a summary, in the order they were offered."""
    d = json.loads(path.read_text(encoding="utf-8"))
    offered = [in_one_line(c["feature_extraction"]) for c in d["config"]["selection"]["extractor_candidates"]]
    found = {}
    for cell, fold in zip(extractor_of_summary(path), d["results"][0]["fold_models"], strict=True):
        scores = [e["d_penalized"] for e in fold["selection"]["extractors"]]
        if len(scores) != len(offered):
            raise DecisionError(f"{path}, {cell}: {len(scores)} scores for {len(offered)} extractors; run the unit again.")
        found[cell] = list(zip(offered, scores, strict=True))
    return found


def base_cell(cell):
    """A cell's base, signal, repetition and fold."""
    source, signal, _, rep, fold = cell.split("/")
    return source, signal, rep, fold


def ranked_again(root):
    """{(base, signal, repetition, fold): the ALL (extractor, D_penalized)}, and the files."""
    files = sorted((root / RANKED).glob("*_summary.json"))
    if len(files) != UNITS:
        raise DecisionError(f"{root / RANKED} holds {len(files)} of {UNITS} units. Wait for pfae to end and fetch it.")
    require_same_seed_rule(files, "14_pfae")
    found = {}
    for path in files:
        for cell, scores in candidates(path).items():
            if len(scores) != ALL:
                raise DecisionError(f"{path}: {len(scores)} extractors, expected {ALL}.")
            found[base_cell(cell)] = scores
    if len(found) != UNITS * FOLDS:
        raise DecisionError(f"{RANKED} covers {len(found)} of {UNITS * FOLDS} folds.")
    return found, files


def in_use(root, cosine_only: bool = False):
    """{cell: its scored candidates} of the folds the experiments ran, and the files; every file of a cell must agree."""
    found, files = {}, []
    for phase in IN_USE:
        for path in sorted((root / f"results/thesis/{phase}").glob("*_summary.json")):
            if cosine_only and "_cosine_" not in path.name:
                continue
            cells = candidates(path) if extractor_of_summary(path) else {}
            files += [path] if cells else []
            for cell, scores in cells.items():
                if found.setdefault(cell, scores) != scores:
                    raise DecisionError(f"{path}: {cell} was ranked differently in another unit; the folds do not match.")
    return found, files


def choose(old, new):
    """(extractor, whether it changed) of a cell. old: the scored candidates it had; new: the autoencoders that were not among them."""
    kept = min(old, key=lambda x: x[1])  # min keeps the first of a tie, as the program does
    best = min(new, key=lambda x: x[1])
    return (best[0], True) if best[1] < kept[1] else (kept[0], False)


def check_response_time(root):
    """Every extractor has to answer in time on the device; none is over the limit today, so none is taken out here."""
    path = root / RESPONSE_TIME
    if not path.is_file():
        raise DecisionError(f"{path} is missing: measure the response time on the device first (15_thesis_response_time.py).")
    measured = json.loads(path.read_text(encoding="utf-8"))
    if measured["limit_ms"] != 2000 or set(measured["bases"]) != {"coretto2017", "biomex2021"}:
        raise DecisionError(f"{path} does not hold the two bases against the limit of 2 s: run 15_thesis_response_time.py again.")
    slow = measured["too_slow"]
    if slow:
        raise DecisionError(f"{len(slow)} configurations are over the time limit ({slow[0]}, ...): take them out of the candidates of "
                            "00_thesis_generate_profiles.py and rank again.")
    return path


def run(root, cosine_only: bool = False):
    """Choose every cell, write the choice, print what changed."""
    response_time = check_response_time(root)
    ranked, ranked_files = ranked_again(root)
    present, present_files = in_use(root, cosine_only=cosine_only)
    if {base_cell(c) for c in present} != set(ranked):
        raise DecisionError("the folds of pfae are not the folds of the experiments.")
    worst, cells, changed, total = 0.0, {}, collections.Counter(), collections.Counter()
    for cell, old in present.items():
        scores, had = ranked[base_cell(cell)], dict(old)
        initial, new = scores[:INITIAL], scores[INITIAL:]
        if not {e for e, _ in initial} <= set(had) or {e for e, _ in new} & set(had):
            raise DecisionError(f"{cell}: the first {INITIAL} extractors of pfae are not the autoencoders the fold had.")
        worst = max([worst, *(abs(d - had[e]) for e, d in initial)])
        extractor, is_new = choose(old, new)
        cells[cell] = {"extractor": extractor}
        group = "/".join(cell.split("/")[:3])
        total[group] += 1
        changed[group] += is_new
    print(f"largest difference in the {INITIAL} autoencoders ranked again: {worst:.6f}")
    if worst > TOLERANCE:
        raise DecisionError(f"the autoencoders ranked again differ by {worst:.4f} (accepted: {TOLERANCE}). Same revision and seeds?")
    for group in sorted(total):
        print(f"{group:28} {changed[group]:>3} of {total[group]} folds take a new autoencoder")
    print(write_choice("pfae", RULE, cells, ranked_files + present_files + [response_time], root=root))
    return changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Choose the extractor of each outer fold with every tested autoencoder offered.")
    ap.add_argument("--cosine-only", action="store_true",
                    help="Read only pf01_cosine_*/pfbx01_cosine_* (33.22 h total) as the present ranking when running before pfneuron.")
    args = ap.parse_args()
    try:
        run(NN, cosine_only=args.cosine_only)
    except DecisionError as e:
        sys.exit(f"[autoencoder-choice] ERROR: {e}")
