#!/usr/bin/env python3
"""14_thesis_autoencoder_choice.py -- which extractor each outer fold uses, with every tested autoencoder offered.

The problem. In each outer fold the thesis builds the feature vector with every candidate extractor
and keeps the one with the lowest D_penalized (paraconsistent feature engineering), measured on the
training speakers. The candidates held 12 autoencoders (3 ANN-AEs, 9 SNN-AEs), all with 2 encoder
layers and, in the SNN-AE, the initial surrogate gradient and membrane reset. The test of those two
(p00neuron) found settings that score a little better, and the number of layers had never been
tested, so the others have to be offered too. Phase pfae ranks, in each fold, 81 autoencoders (units pfae_*,
pfbxae_*) and the handcrafted and PCA candidates of the main runs (units pfcl_*, pfbxcl_*). It needs
no main run before it, so the main runs can wait for the choice and be made once.

The rule, written on 2026-12-26 before any run of pfae:

    the fold keeps its present extractor unless one of the 69 new autoencoders has a strictly lower
    D_penalized on the fold's training speakers; then it takes the lowest of them

A configuration that does not answer within 2 s on a Raspberry Pi 3 is not offered
(15_thesis_response_time.py measures it; the limit was stated before the measurement).

It is the rule the program applies to its candidates, with the new ones placed after the old. The
same is done for the comparison that offers autoencoders only. No test error is read.

"Its present extractor" is the lowest of the candidates of the main runs: the handcrafted and PCA ones
(141 for the voice; 49 for the EEG, whose DTWPT level 2 leaves 4 sub-bands and so fewer scales to group
them by) and the 12 initial autoencoders. When the main runs exist, parameter_decisions.py compares
the extractor each one recorded with this choice.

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
sys.path.insert(0, str(NN / "scripts/lib"))
from parameter_decisions import DecisionError, in_one_line, ranked_folds, require_same_seed_rule, write_choice  # noqa: E402
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
RANKED = "results/thesis/pfae"
RESPONSE_TIME = "results/thesis/response_time/response_time.json"
INITIAL, ALL = 12, 81  # autoencoders of the main runs, and of pfae
CLASSIC = {"voice": 141, "eegpron": 49, "eegimag": 49}  # the handcrafted and PCA candidates of each signal
FOLDS = _PARAMS.get("experiment.folds.outer")
UNITS = 5 * _PARAMS.get("experiment.seed.repeats")  # of each list: 5 signals of a base x repeats
_RESPONSE_LIMIT_MS = _PARAMS.get("report.response_time.limit_ms")
RULE = ("the fold's present extractor, unless a new autoencoder configuration has a strictly lower D_penalized on the fold's "
        "training speakers; no test error read")


def candidates(path):
    """{(base, signal, repetition, fold): [(extractor, D_penalized)]} of a summary, in the order they were offered."""
    d = json.loads(path.read_text(encoding="utf-8"))
    offered = [in_one_line(c["feature_extraction"]) for c in d["config"]["selection"]["extractor_candidates"]]
    found = {}
    for fold, record in ranked_folds(path):
        scores = [e["d_penalized"] for e in record["selection"]["extractors"]]
        if len(scores) != len(offered):
            raise DecisionError(f"{path}, {fold}: {len(scores)} scores for {len(offered)} extractors; run the unit again.")
        found[fold] = list(zip(offered, scores, strict=True))
    return found


def ranked(root):
    """({(base, signal, repetition, fold): the scored autoencoders}, {the same: the scored other extractors}), and the files."""
    files = sorted((root / RANKED).glob("*_summary.json"))
    if len(files) != 2 * UNITS:
        raise DecisionError(f"{root / RANKED} holds {len(files)} of {2 * UNITS} units. Wait for pfae to end and fetch it.")
    require_same_seed_rule(files, "14_pfae")
    autoencoders, others = {}, {}
    for path in files:
        for cell, scores in candidates(path).items():
            only_autoencoders = all(name.startswith("autoencoder ") for name, _ in scores)
            expected = ALL if only_autoencoders else CLASSIC[cell[1]]
            if len(scores) != expected:
                raise DecisionError(f"{path}: {len(scores)} extractors, expected {expected}.")
            (autoencoders if only_autoencoders else others)[cell] = scores
    if not len(autoencoders) == len(others) == UNITS * FOLDS or set(autoencoders) != set(others):
        raise DecisionError(f"{RANKED} covers {len(autoencoders)} and {len(others)} of {UNITS * FOLDS} folds, or not the same ones.")
    return autoencoders, others, files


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
    if measured["limit_ms"] != _RESPONSE_LIMIT_MS or set(measured["bases"]) != {"coretto2017", "biomex2021"}:
        raise DecisionError(f"{path} does not hold the two bases against the limit of 2 s: run 15_thesis_response_time.py again.")
    slow = measured["too_slow"]
    if slow:
        raise DecisionError(f"{len(slow)} configurations are over the time limit ({slow[0]}, ...): take them out of the candidates of "
                            "00_thesis_generate_profiles.py and rank again.")
    return path


def main_candidate_order(root: pathlib.Path, source: str, signal: str) -> list[str]:
    """Exact candidate order of the main per-fold profile (so exact D_penalized ties match C++)."""
    folder, prefix = (("perfold", "pf01") if source == "coretto2017" else ("pfbiomex", "pfbx01"))
    prof = root / f"src/experiments/thesis/profiles/{folder}/{prefix}_dsnn_{signal}_dep.json"
    if not prof.is_file():
        raise DecisionError(f"{prof}: missing main profile to match candidate tie-break order")
    d = json.loads(prof.read_text(encoding="utf-8"))
    return [in_one_line(c["feature_extraction"]) for c in d["selection"]["extractor_candidates"]]


def order_like_main(candidates_list: list[tuple[str, float]], main_order: list[str]) -> list[tuple[str, float]]:
    """Return candidates sorted to match the exact index order of the main profile."""
    pos = {name: i for i, name in enumerate(main_order)}
    different = sorted({name for name, _ in candidates_list} ^ set(pos))
    if different:
        raise DecisionError(f"{len(different)} candidate(s) only in pfae or only in the main profile: {different[:3]}")
    return sorted(candidates_list, key=lambda x: pos[x[0]])


def run(root):
    """Choose every cell, write the choice, print what changed."""
    response_time = check_response_time(root)
    autoencoders, others, files = ranked(root)
    order_cache: dict[tuple[str, str], list[str]] = {}
    cells, changed, total = {}, collections.Counter(), collections.Counter()
    for (source, signal, rep, fold), scores in autoencoders.items():
        initial, new = scores[:INITIAL], scores[INITIAL:]
        if (source, signal) not in order_cache:
            # Once the profiles were made again with this choice, the main profile offers some of the new ones too, last.
            added = {name for name, _ in new}
            order_cache[(source, signal)] = [n for n in main_candidate_order(root, source, signal) if n not in added]
        all_old = order_like_main(others[source, signal, rep, fold] + initial, order_cache[(source, signal)])
        # "ae": the comparison that offers autoencoders only.
        for family, old in (("all", all_old), ("ae", initial)):
            extractor, is_new = choose(old, new)
            cells[f"{source}/{signal}/{family}/{rep}/{fold}"] = {"extractor": extractor}
            group = f"{source}/{signal}/{family}"
            total[group] += 1
            changed[group] += is_new
    for group in sorted(total):
        print(f"{group:28} {changed[group]:>3} of {total[group]} folds take a new autoencoder")
    print(write_choice("pfae", RULE, cells, [*files, response_time], root=root))
    return changed


if __name__ == "__main__":
    argparse.ArgumentParser(description="Choose the extractor of each outer fold with every tested autoencoder offered.").parse_args()
    try:
        run(NN)
    except DecisionError as e:
        sys.exit(f"[autoencoder-choice] ERROR: {e}")
