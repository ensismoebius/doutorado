#!/usr/bin/env python3
"""parameter_decisions.py -- whether every experiment ran with the parameters the tests chose.

The problem. Some experiments exist only to choose a parameter: `window` chooses the length of the
window, `pfneuron` the configuration of the networks. Other experiments use that parameter. If the
test chooses another value and those are not run again, the thesis states one value and reports
results obtained with another, and nothing fails.

What this does. DECISIONS says which test decides what and which results depend on it. The test's
report script writes its choice, per cell (one fold of one dataset), with write_choice(). This file
compares each choice with the value every dependent result RECORDED when it ran. Each pair is:

    open    the test has not chosen yet
    ok      every cell ran with the chosen value
    rerun   some cell ran with another value: run that experiment again
    gap     some cell has no choice: the test has to cover it before anything can be said

require_applied() makes the scripts that write the tables and the numbers of the text refuse to run
on a "rerun" or a "gap". The command centre shows the same answer on each experiment.

Usage, from software/nn:
    ~/.venv/bin/python scripts/pipeline/parameter_decisions.py            (the state of every pair)
    ~/.venv/bin/python scripts/pipeline/parameter_decisions.py --check    (exit 1 on rerun or gap)
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import pathlib
import re
import sys
import tempfile
from collections.abc import Callable

NN = pathlib.Path(__file__).resolve().parents[2]
CHOICES = "results/decisions"  # <decision>.json
SOURCES = ("voice", "eegpron", "eegimag", "earlypron", "earlyimag", "latepron", "lateimag")
BLOCKING = ("rerun", "gap")


SEED_RULE = "mixed-v2"
LEGACY_SEED_RULE = "additive-v1"
KNOWN_SEED_RULES = (LEGACY_SEED_RULE, SEED_RULE)


class DecisionError(RuntimeError):
    """A choice or a result that cannot be read as this file expects, with the remedy."""


def seed_rule_of(path_or_data) -> str:
    """Return the seed_rule recorded in a summary/profile JSON (missing = additive-v1)."""
    d = _json(path_or_data) if isinstance(path_or_data, (str, pathlib.Path)) else path_or_data
    exp = d.get("config", d).get("experiment", {})
    rule = exp.get("seed_rule")
    if rule is None:
        return LEGACY_SEED_RULE
    if rule not in KNOWN_SEED_RULES:
        raise DecisionError(
            f"{path_or_data}: unknown experiment.seed_rule {rule!r} "
            f"(expected one of {KNOWN_SEED_RULES})."
        )
    return rule


PROFILES = "src/experiments/thesis/profiles"  # beside results/thesis, one folder per phase
# What a run writes in its own way: its repetition's name and seed, and where it wrote.
OF_THE_RUN = (("experiment", "run_tag"), ("experiment", "seed"), ("dataset", "results_dir"))


def _comparable(value):
    """Numbers as six digits: the program records single precision (0.2 comes out as 0.20000000298), a profile says 0.2."""
    if isinstance(value, dict):
        return {k: _comparable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_comparable(v) for v in value]
    return float(f"{value:.6g}") if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def _differences(profile, run, where=""):
    if isinstance(profile, dict) and isinstance(run, dict):
        for key in sorted({*profile, *run}):
            name = f"{where}.{key}" if where else key
            if key not in run or key not in profile:
                yield f"{name} is only in the {'profile' if key in profile else 'result'}"
            else:
                yield from _differences(profile[key], run[key], name)
    elif profile != run:
        yield f"{where}: the profile says {str(profile)[:90]}, the result was made with {str(run)[:90]}"


def require_run_of_profile(path, profile) -> None:
    """Refuse a thesis summary made with another configuration than its profile has today.

    The tables take the names (which extractor, which network) from the profile and the numbers from the summary. A profile
    written again after a choice, with its old results still in the folder, gave a table that says "5 layers" beside the EER of
    the network with 2 (found on 2026-12-29, before it reached the thesis). Both are found by the same name, so nothing failed.
    """
    run = _json(pathlib.Path(path))["config"]
    here, there = ({b: {k: v for k, v in block.items() if (b, k) not in OF_THE_RUN} if isinstance(block, dict) else block
                    for b, block in _comparable(d).items()} for d in (profile, run))
    if "seed_rule" not in there["experiment"]:
        # Only a run that trains nothing gives the same numbers under both rules (the sweeps of the DTWPT levels and frames).
        trains = profile["classifier"]["enabled"] or profile["feature_extraction"]["strategy"] != "handcrafted"
        if not trains:
            here["experiment"].pop("seed_rule", None)
    different = list(_differences(here, there))
    if different:
        raise DecisionError(f"{path} was not made with the profile of today ({len(different)} differences; {different[0]}). "
                            "Run it again, or write the profiles again if the choice behind them is the old one.")


def require_current_profiles(paths) -> None:
    """require_run_of_profile() for the summaries of a program's folder: <program>/results/thesis/<phase>/*_summary.json. A
    folder of results with no program around it (a copy, a test) has no profile to be compared with."""
    for path in map(pathlib.Path, paths):
        phase = path.resolve().parent
        if phase.parent.name != "thesis" or phase.parent.parent.name != "results":
            continue
        profiles = phase.parents[2] / PROFILES
        if not profiles.is_dir():
            continue
        name = re.fullmatch(r"e05_e05_(.+?)(?:_rep\d+)?_summary\.json", path.name)
        profile = profiles / phase.name / f"{name[1]}.json" if name else None
        if profile is None or not profile.is_file():
            raise DecisionError(f"{path} has no profile ({profile}): it belongs to no experiment of today. Move it out of the folder.")
        require_run_of_profile(path, _json(profile))


def require_same_seed_rule(paths, label: str = "") -> str:
    """Refuse reading two seed rules together, naming one file of each, and print the rule. Every program that reads thesis
    results calls this, so it is also where each result is compared with its profile."""
    paths = list(paths)
    by_rule: dict[str, pathlib.Path] = {}
    for p in paths:
        path = pathlib.Path(p)
        if not path.is_file():
            continue
        rule = seed_rule_of(path)
        by_rule.setdefault(rule, path)
    if not by_rule:
        return LEGACY_SEED_RULE
    if len(by_rule) > 1:
        detail = ", ".join(f"{r}: {p}" for r, p in sorted(by_rule.items()))
        raise DecisionError(f"Mixed seed rules ({detail}). Do not combine results from two rules.")
    require_current_profiles(p for p in paths if pathlib.Path(p).is_file())
    (rule,) = by_rule.keys()
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}seed_rule={rule}")
    return rule


def residual_shortcut_of(path_or_data) -> bool:
    """Return classifier.residual_shortcut recorded in a summary/profile JSON (missing = True)."""
    d = _json(path_or_data) if isinstance(path_or_data, (str, pathlib.Path)) else path_or_data
    clf = d.get("config", d).get("classifier", {})
    val = clf.get("residual_shortcut")
    if val is None:
        return True
    if not isinstance(val, bool):
        raise DecisionError(f"{path_or_data}: classifier.residual_shortcut must be bool, got {val!r}.")
    return val


def require_same_residual_shortcut(paths, label: str = "") -> bool:
    """Refuse reading summaries that mix residual_shortcut=True and False."""
    by_flag: dict[bool, pathlib.Path] = {}
    for p in paths:
        path = pathlib.Path(p)
        if not path.is_file():
            continue
        flag = residual_shortcut_of(path)
        by_flag.setdefault(flag, path)
    if not by_flag:
        return True
    if len(by_flag) > 1:
        detail = ", ".join(f"{f}: {p}" for f, p in sorted(by_flag.items()))
        raise DecisionError(f"Mixed residual_shortcut flags ({detail}). Do not mix skip and plain.")
    (flag,) = by_flag.keys()
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}residual_shortcut={flag}")
    return flag


def require_seed_rule(paths, expected: str = SEED_RULE) -> None:
    """Refuse summary JSONs missing experiment.seed_rule or disagreeing on it."""
    rule = require_same_seed_rule(paths)
    if rule != expected:
        raise DecisionError(
            f"experiment.seed_rule is {rule!r}, expected {expected!r}. "
            "Re-run with the mixed-v2 seed rule."
        )


@dataclasses.dataclass(frozen=True)
class Dependent:
    """A set of results that depends on a decision.

    key     the experiment's name in the command centre, or its script's number and name
    files   the files that record how it ran, as a glob from software/nn
    read    (path) -> {cell: {parameter: value it ran with, None when the file does not say}}
    before  the values of the runs whose files do not say: they predate the parameter's option
    test    the runs of the test itself, as a glob, when its tables take each cell from the run with the chosen
            value (the window test runs the whole protocol): a cell is then right when one of its runs has that value
    """

    key: str
    files: str
    read: Callable
    before: dict
    test: str = ""


@dataclasses.dataclass(frozen=True)
class Decision:
    """A test that chooses parameters. key: its name in the command centre and of its choice file.

    measured_by: the experiment whose results the choice is read from, when it is another one.
    first: the dependent to run again before the others and before the test covers a fold it lacks: its result (the stopping
           threshold, for the window) is a setting of all their trainings, so what ran before it would have to run once more.
    """

    key: str
    parameters: tuple
    dependents: tuple
    measured_by: str = ""
    first: str = ""


@dataclasses.dataclass(frozen=True)
class State:
    """How a dependent stands towards a decision; differ/missing: the cells behind a rerun/gap."""

    decision: str
    dependent: str
    state: str
    cells: int = 0
    differ: tuple = ()
    missing: tuple = ()


# ── What each result recorded ─────────────────────────────────────────────────────────────────


def _json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DecisionError(f"{path}: {e}. Fetch or run it again.") from e


def window_of_split(path):
    """A split manifest of the C++ program (meeting01)."""
    d = _json(path)
    return {f"{d['dataset']}/fold{d['cv_fold']}": {"window_size": d["source"]["window_size"]}}


def window_of_row(path):
    """A training of the PyTorch studies 07 (one row) and 08 (a list, one row per budget), on the development fold.

    Neither records the window: a new run with another length has to write "window_size", or it is reported again.
    """
    d = _json(path)
    rows = d if isinstance(d, list) else [d]
    ran = {(r["dataset"], r.get("window_size")) for r in rows}
    if len(ran) != 1:
        raise DecisionError(f"{path}: its rows disagree on the dataset or the window ({sorted(map(str, ran))}). Run it again.")
    (dataset, window), = ran
    return {f"{dataset}/fold0": {"window_size": window}}


def network_folds(path):
    """[(cell, the fold's record, config)] of a repetition of a thesis unit; [] when it does not depend on the network's choice.

    The cosine baseline has no network. The comparison of extractor types offers one family at a time and keeps the initial
    network for all of them, like the other tests that change one item (pfneuron, pftdbn).
    """
    d = _json(path)
    config, tag = d["config"], d["config"]["experiment"]["run_tag"]
    network = config["classifier"]["type"]
    offered = config["selection"].get("extractor_candidates", ())
    if network == "cosine" or len({c["feature_extraction"]["strategy"] for c in offered}) == 1:
        return []
    source = re.findall(rf"_({'|'.join(SOURCES)})(?=_|$)", tag)
    rep = re.search(r"_rep(\d+)_summary\.json$", path.name)
    if network not in NETWORK or len(source) != 1 or not rep:
        raise DecisionError(f"{path}: no single signal, repetition or known network in its name; teach network_folds() to read it.")
    unit = f"{config['dataset']['source']}/{source[0]}/{config['classifier']['text_mode']}/{network}/rep{rep[1]}"
    return [(f"{unit}/fold{m['fold']}", m, config) for m in d["results"][0]["fold_models"]]


def network_of_summary(path):
    """The network of each outer fold. A unit that only scored says it in the fold ("network"); one that trained, in its profile."""
    found = {}
    for cell, fold, config in network_folds(path):
        parameters = NETWORK[config["classifier"]["type"]]
        if "network" in fold:
            found[cell] = {p: fold["network"][p] for p in parameters}
        else:
            # Such a run compares by the output layer; it does not write which.
            found[cell] = {p: None if p == "layer" else config["training"].get(p) for p in parameters}
    return found


def extractor_of_summary(path):
    """The extractor each outer fold used: a cell per base, signal it is ranked on, family offered, repetition and fold.

    family is "ae" when only autoencoders were offered (the comparison of extractor types), else "all". A profile that
    offers no autoencoder does not depend on this choice.
    """
    d = _json(path)
    offered = [c["feature_extraction"] for c in d["config"]["selection"]["extractor_candidates"]]
    if not any(fe["strategy"] == "autoencoder" for fe in offered):
        return {}
    family = "ae" if {fe["strategy"] for fe in offered} == {"autoencoder"} else "all"
    return {f"{source}/{signal}/{family}/{rep}/{fold}": {"extractor": in_one_line(offered[m["selection"]["extractor_index"]])}
            for (source, signal, rep, fold), m in ranked_folds(path)}


def extractor_of_shortcut_test(path):
    """As extractor_of_summary, for pfskip: it offers the handcrafted extractors and every other one that won a fold, so
    each of its folds has to end with the extractor chosen among all."""
    offered = [c["feature_extraction"] for c in _json(path)["config"]["selection"]["extractor_candidates"]]
    return {f"{source}/{signal}/all/{rep}/{fold}": {"extractor": in_one_line(offered[m["selection"]["extractor_index"]])}
            for (source, signal, rep, fold), m in ranked_folds(path)}


def ranked_folds(path):
    """[((base, signal the extractors are ranked on, repetition, fold), the fold's record)] of a summary."""
    d = _json(path)
    config = d["config"]
    signal = config["selection"]["rank_modality"]
    if signal == "eeg":
        signal = {"pronounced": "eegpron", "imagined": "eegimag"}[config["dataset"]["eeg_condition"]]
    rep = re.search(r"_rep(\d+)_summary\.json$", path.name)
    if not rep:
        raise DecisionError(f"{path}: no repetition in its name; teach ranked_folds() to read it.")
    return [((config["dataset"]["source"], signal, f"rep{rep[1]}", f"fold{m['fold']}"), m) for m in d["results"][0]["fold_models"]]


def in_one_line(feature_extraction):
    """A short name for an extractor, plus a digest of its whole configuration: two extractors never share it."""
    kind = feature_extraction["strategy"]
    block = dict(feature_extraction[kind])
    if block.get("model") == "snn-ae":
        # Runs older than 2026-12-24 do not say these two, which were not options yet. One step ("direct") has no reset.
        block.setdefault("surrogate", NETWORK_BEFORE["surrogate"])
        if block["encoding"] != "direct":
            block.setdefault("membrane_reset", NETWORK_BEFORE["membrane_reset"])
    said = {"autoencoder": ("model", "encoding", "surrogate", "membrane_reset"), "handcrafted": ("wavelet", "scale", "cepstral")}.get(kind, ())
    widths = re.findall(r"linear:(\d+)", " ".join(block.get("encoder_layer_spec", ())))
    # The program records single precision (0.2 comes out as 0.20000000298); a profile says 0.2.
    whole = json.dumps({**feature_extraction, kind: {k: float(f"{v:.6g}") if isinstance(v, float) else v for k, v in block.items()}},
                       sort_keys=True).encode()
    words = [kind, *(f"{k}={block[k]}" for k in said if k in block), *(["-".join(widths)] if widths else [])]
    return f"{' '.join(words)} #{hashlib.sha256(whole).hexdigest()[:12]}"


NETWORK = {"dsnn": ("surrogate", "membrane_reset", "snn_time_steps", "layer"), "ann": ("activation", "layer")}
# What the program did before these were options (2026-12-24): Thesis-Per-Fold-Protocol.md section 8.
NETWORK_BEFORE = {"surrogate": "exponential", "membrane_reset": "zero", "snn_time_steps": 16, "activation": "relu", "layer": "output"}
WINDOW_BEFORE = {"window_size": 256}


def _thesis(phase):
    return Dependent(phase, f"results/thesis/{phase}/*_summary.json", network_of_summary, NETWORK_BEFORE)


def skip_of_summary(path):
    """residual_shortcut and residual_blocks of each outer fold: of its network, or what its profile offered when it trained one."""
    found = {}
    for cell, fold, config in network_folds(path):
        if "network" in fold:
            found[cell] = {p: fold["network"][p] for p in ("residual_shortcut", "residual_blocks")}
        else:
            found[cell] = {"residual_shortcut": config["classifier"].get("residual_shortcut"),
                           "residual_blocks": tuple(int(b) for b in config["selection"]["residual_blocks"])}
    return found


SKIP_BEFORE = {"residual_shortcut": True, "residual_blocks": (0, 1, 2)}


def _thesis_skip(phase):
    return Dependent(phase, f"results/thesis/{phase}/*_summary.json", skip_of_summary, SKIP_BEFORE)


DECISIONS = (
    Decision("window", ("window_size",), (
        Dependent("00_meeting01_prevalidate_gridunesp", "results/meeting01_prevalidation/*/*_split_manifest.json", window_of_split, WINDOW_BEFORE),
        Dependent("loso", "results/meeting01/*_split_manifest.json", window_of_split, WINDOW_BEFORE,
                  test="results/meeting01_window/*_split_manifest.json"),
        # The stopping threshold every training uses was calibrated on these runs.
        Dependent("06_meeting01_stopping_calibration", "results/meeting01_s_calibration/**/*_split_manifest.json", window_of_split, WINDOW_BEFORE),
        Dependent("05_meeting01_t1_transformer", "results/meeting01_t1/*/*_split_manifest.json", window_of_split, WINDOW_BEFORE),
        Dependent("07_meeting01_design_study", "results/meeting01_design/rows/*.json", window_of_row, WINDOW_BEFORE),
        Dependent("08_meeting01_budget_test", "results/meeting01_budget/rows/*.json", window_of_row, WINDOW_BEFORE)),
        measured_by="windowval", first="06_meeting01_stopping_calibration"),
    # The networks' own choice (pfneuron, pftdbn) was measured on the vectors of these extractors, so it depends on them too.
    # So do those of the shortcut test: until 2026-12-29 it was left out here and ran on another vector in BIOMEX-DB voice.
    Decision("pfae", ("extractor",), (
        *(Dependent(phase, f"results/thesis/{phase}/*_summary.json", extractor_of_summary, {})
          for phase in ("pfneuron", "pftdbn", "perfold", "pfbiomex", "pfworld", "pfbxworld")),
        Dependent("pfskip", "results/thesis/pfskip/*_summary.json", extractor_of_shortcut_test, {}))),
    # pftdbn is not listed: like the arms of pfneuron, it changes one item of the initial network and is compared with it.
    Decision("pfneuron", tuple(NETWORK_BEFORE), tuple(map(_thesis, ("perfold", "pfbiomex", "pfworld", "pfbxworld")))),
    Decision("pfskip", tuple(SKIP_BEFORE), tuple(map(_thesis_skip, ("perfold", "pfbiomex", "pfworld", "pfbxworld")))),
)


# ── The choice of a test ──────────────────────────────────────────────────────────────────────


def fingerprint(paths, root=NN):
    """One digest of the files a choice was made from: their names and contents."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(f"{path.relative_to(root)}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def write_choice(key, rule, cells, inputs, not_tested=None, root=NN):
    """Record what a test chose. rule: how, in words; cells: {cell: {parameter: value}}; inputs: the files it was read from.

    not_tested: {cell: why}, the cells whose value was kept without measuring it. They are in cells too: the value is
    declared, and the reason stays on record.
    """
    decision = next((d for d in DECISIONS if d.key == key), None)
    if decision is None:
        raise DecisionError(f"\"{key}\" is not in DECISIONS; add it there, with the results that depend on it.")
    unknown = {p for chosen in cells.values() for p in chosen} - set(decision.parameters)
    if not cells or not inputs or unknown:
        raise DecisionError(f"the choice of {key} is empty or names {sorted(unknown)}, which DECISIONS does not declare.")
    not_tested = not_tested or {}
    if not set(not_tested) <= set(cells) or not all(not_tested.values()):
        raise DecisionError(f"the choice of {key} leaves cells out of the test without a value or a reason.")
    out = root / CHOICES / f"{key}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [str(p.relative_to(root)) for p in sorted(inputs)]
    out.write_text(json.dumps({"decision": key, "rule": rule, "inputs": names, "inputs_sha256": fingerprint(inputs, root),
                               "cells": cells, "not_tested": not_tested}, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def read_choice(decision, root=NN):
    """{cell: {parameter: value}}, or None while the test has not chosen."""
    path = root / CHOICES / f"{decision.key}.json"
    return cells_of(path, root) if path.is_file() else None


def cells_of(path, root=NN):
    """The cells of a choice file, refused when the results it was made from changed or are gone."""
    choice = _json(path)
    inputs = [root / name for name in choice["inputs"]]
    gone = [str(p) for p in inputs if not p.is_file()]
    if not inputs or gone or fingerprint(inputs, root) != choice["inputs_sha256"]:
        raise DecisionError(f"{path} was made from files that changed or are gone ({', '.join(gone[:2]) or 'contents'}). "
                            f"Run the report of \"{choice['decision']}\" again.")
    return choice["cells"]


# ── The comparison ────────────────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def _recorded(read, path, _changed):
    """read(path), once per version of the file: the command centre asks again at every refresh."""
    return read(path)


def compare(decision, dependent, chosen, root=NN):
    """The State of one dependent. Whether its set of files is complete is checked by the scripts that write its tables."""
    if chosen is None:
        return State(decision.key, dependent.key, "open")
    files = sorted(root.glob(dependent.files))
    if not files:
        return State(decision.key, dependent.key, "not_run")
    seen, differ, missing = set(), {}, set()
    for path in files:
        for cell, ran in _recorded(dependent.read, path, path.stat().st_mtime_ns).items():
            seen.add(cell)
            if cell not in chosen:
                missing.add(cell)
                continue
            if set(chosen[cell]) != set(ran):
                raise DecisionError(f"\"{decision.key}\" chose {sorted(chosen[cell])} for {cell}, and {dependent.key} uses {sorted(ran)}. "
                                    "The report of the test has to give every parameter a value.")
            used = {p: dependent.before[p] if v is None else v for p, v in ran.items()}
            other = [f"{p} {used[p]}, chosen {v}" for p, v in sorted(chosen[cell].items()) if used[p] != v]
            if other:
                differ[cell] = f"{cell}: {'; '.join(other)}"
    if differ and dependent.test:
        for path in sorted(root.glob(dependent.test)):
            for cell, ran in _recorded(dependent.read, path, path.stat().st_mtime_ns).items():
                if cell in differ and ran == chosen[cell]:
                    del differ[cell]
    state = "rerun" if differ else "gap" if missing else "ok"
    return State(decision.key, dependent.key, state, len(seen), tuple(differ[c] for c in sorted(differ)), tuple(sorted(missing)))


def states(root=NN, only=None):
    """Every (decision, dependent) pair; only: these decisions."""
    return [compare(d, dependent, chosen, root) for d in DECISIONS if only is None or d.key in only
            for chosen in (read_choice(d, root),) for dependent in d.dependents]


def in_words(s):
    """One line for a State."""
    if s.state == "open":
        return f"{s.dependent}: \"{s.decision}\" has not chosen yet"
    if s.state == "not_run":
        return f"{s.dependent}: not run yet (choice of \"{s.decision}\" is already recorded)"
    if s.state == "ok":
        return f"{s.dependent}: all {s.cells} cells ran with what \"{s.decision}\" chose"
    if s.state == "rerun":
        return f"{s.dependent}: RUN AGAIN, {len(s.differ)} of {s.cells} cells differ from what \"{s.decision}\" chose ({s.differ[0]})"
    return f"{s.dependent}: \"{s.decision}\" chose nothing for {len(s.missing)} of {s.cells} cells ({s.missing[0]}); extend the test to them"


def require_applied(only=None, root=NN):
    """Refuse to go on while a result that depends on a choice was obtained with another value."""
    wrong = [in_words(s) for s in states(root, only) if s.state in BLOCKING]
    if wrong:
        raise DecisionError("results obtained with parameters that the tests did not choose:\n  " + "\n  ".join(wrong) +
                            "\nRun those experiments again with the chosen values, then this script.")


# Config JSON path -> TOML key in src/experiments/thesis/thesis_parameters.toml (used for readable diagnostics).
TOML_KEY_FOR_CONFIG = {
    "training.snn_time_steps": "experiment.dsnn.snn_time_steps",
    "training.membrane_reset": "experiment.dsnn.membrane_reset",
    "training.surrogate": "experiment.dsnn.surrogate",
    "training.activation": "experiment.ann.activation",
    "training.epochs": "experiment.training.epochs_fixed",
    "training.samples_per_batch": "experiment.training.batch_size",
    "training.optimizer_type": "experiment.training.optimizer",
    "training.learning_rate": "experiment.training.learning_rate",
    "training.weight_decay": "experiment.training.weight_decay",
    "training.gradient_clip_norm": "experiment.training.gradient_clip_norm",
    "training.early_stop_patience": "experiment.training.early_stop_patience",
    "dataset.eeg_pairing_seed": "experiment.seed.eeg_pairing",
    "dataset.cv_folds": "experiment.folds.outer",
    "degradation.seed": "experiment.seed.degradation",
    "feature_extraction.autoencoder.snn_time_steps": "experiment.autoencoder.snn_time_steps",
    "feature_extraction.autoencoder.vth": "experiment.autoencoder.vth_direct / vth_temporal",
    "feature_extraction.autoencoder.firing_rate_reg_lambda": "experiment.autoencoder.firing_rate_reg_lambda",
    "feature_extraction.autoencoder.firing_rate_min": "experiment.autoencoder.firing_rate_min",
    "feature_extraction.autoencoder.firing_rate_max": "experiment.autoencoder.firing_rate_max",
    "feature_extraction.autoencoder.epochs": "experiment.autoencoder.epochs",
    "feature_extraction.autoencoder.learning_rate": "experiment.autoencoder.learning_rate",
    "feature_extraction.autoencoder.samples_per_batch": "experiment.autoencoder.batch_size",
    "feature_extraction.autoencoder.optimizer_type": "experiment.autoencoder.optimizer",
    "feature_extraction.autoencoder.gradient_clip_norm": "experiment.autoencoder.gradient_clip_norm",
    "feature_extraction.handcrafted.dtwpt_level": "experiment.dtwpt.level_*",
    "feature_extraction.handcrafted.frame_samples": "experiment.dtwpt.frame_samples",
    "feature_extraction.handcrafted.hop_samples": "experiment.dtwpt.hop_samples",
}


def _manifest_args(profiles_dir: pathlib.Path) -> tuple[str, str, str]:
    manifest = profiles_dir / "profiles.manifest"
    if not manifest.is_file():
        raise DecisionError(f"{manifest}: missing profiles.manifest; run 00_thesis_generate_profiles.py first.")
    winners = fused = calibration = None
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("# winners:"):
            parts = line.split()
            winners, fused = parts[2], parts[-1]
        elif line.startswith("# calibration:"):
            calibration = line.split()[2]
    if not winners or not fused or not calibration:
        raise DecisionError(f"{manifest}: could not read winners/fused/calibration headers.")
    return winners, fused, calibration


# Explicit allowlist of folders under results/thesis/ that intentionally have no generated profiles.
SKIP_RESULT_DIRS = frozenset({
    "ablation_snn_lr_scale",
    "authentication_example",
    "dysphonia_calibration",
    "identity_margin",
    "p00probe",
    "pca_sizes",
    "pfext_report",
    "pfskip_report",
    "pftdbn_report",
    "pool_choice",
    "response_time",
    "snorm_report",
    "ubm_reference",
    "world_analysis",
    "world_margin",
})


def _diff_toml_keys(toml_a: pathlib.Path, toml_b: pathlib.Path) -> list[str]:
    import tomllib
    def _flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(_flat(v, full))
            else:
                out[full] = v
        return out
    a = _flat(tomllib.loads(toml_a.read_text(encoding="utf-8")))
    b = _flat(tomllib.loads(toml_b.read_text(encoding="utf-8")))
    lines = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            lines.append(f"{k}: current={a.get(k)!r}, edited={b.get(k)!r}")
    return lines


def _generate_expected_profiles(toml_path: pathlib.Path, out_dir: pathlib.Path, root: pathlib.Path) -> None:
    import importlib.util
    lib_dir = str(root / "scripts" / "lib")
    pipe_dir = str(root / "scripts" / "pipeline")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    import thesis_parameters as tp  # noqa: E402

    winners, fused, calibration = _manifest_args(root / PROFILES)
    gen_py = root / "scripts" / "pipeline" / "thesis" / "00_thesis_generate_profiles.py"
    orig_load = tp.load
    orig_argv = list(sys.argv)
    tp.load = lambda path=None: orig_load(toml_path)
    try:
        spec = importlib.util.spec_from_file_location("_gen_check_params", gen_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.PROFILES = str(out_dir)
        sys.argv = [
            str(gen_py),
            "--winners", str(root / winners),
            "--fused", fused,
            "--calibration", str(root / calibration),
            "--decisions-dir", str(root / CHOICES),
        ]
        # Suppress generator stdout banner during gate checks.
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    except SystemExit as e:
        default_toml = root / "src/experiments/thesis/thesis_parameters.toml"
        diffs = _diff_toml_keys(default_toml, toml_path) if toml_path.resolve() != default_toml.resolve() else []
        detail = "; ".join(diffs) if diffs else "parameter file disagrees with stored decision files"
        raise DecisionError(
            f"cannot generate expected profiles from {toml_path} because a stored decision was made with the old value "
            f"({detail}). Original error: {e}. "
            "Rerun the deciding phase first (for example p00lvl/p00lvle -> pfae -> dependent phases), or restore the value."
        ) from e
    finally:
        tp.load = orig_load
        sys.argv = orig_argv


def check_parameters(toml_path: pathlib.Path | str | None = None, root: pathlib.Path = NN,
                     results_root: pathlib.Path | str | None = None) -> list[str]:
    """Compare [experiment.*] values (via profiles generated from TOML) against stored thesis summaries.

    Generating expected profiles from `toml_path` preserves intentional per-arm variations
    (for example T = 8, 16, 32 in pfneuron). Returns formatted mismatch lines; [] when clean.
    """
    toml = pathlib.Path(toml_path) if toml_path is not None else root / "src/experiments/thesis/thesis_parameters.toml"
    res = pathlib.Path(results_root) if results_root is not None else root / "results/thesis"
    if not toml.is_file():
        raise DecisionError(f"{toml}: parameter file not found.")
    if not res.is_dir():
        raise DecisionError(f"{res}: results directory not found (cannot verify thesis_parameters.toml without results).")

    def _diff_pairs(profile, run, where=""):
        if isinstance(profile, dict) and isinstance(run, dict):
            for key in sorted({*profile, *run}):
                name = f"{where}.{key}" if where else key
                if key not in run or key not in profile:
                    yield (name, run.get(key, "<missing>"), profile.get(key, "<missing>"))
                else:
                    yield from _diff_pairs(profile[key], run[key], name)
        elif profile != run:
            yield (where, run, profile)

    grouped: dict[tuple[str, str, str], set[str]] = {}
    counts: dict[tuple[str, str, str], int] = {}
    with tempfile.TemporaryDirectory() as td:
        expected_dir = pathlib.Path(td) / "profiles"
        _generate_expected_profiles(toml, expected_dir, root)
        for phase_dir in sorted(p for p in res.iterdir() if p.is_dir()):
            exp_phase = expected_dir / phase_dir.name
            if not exp_phase.is_dir():
                if phase_dir.name in SKIP_RESULT_DIRS:
                    continue
                raise DecisionError(
                    f"{phase_dir}: unknown folder in results/thesis/ with no generated profiles "
                    "and not listed in SKIP_RESULT_DIRS. Add it explicitly or remove it."
                )
            for summary in sorted(phase_dir.glob("*_summary.json")):
                m = re.fullmatch(r"e05_e05_(.+?)(?:_rep\d+)?_summary\.json", summary.name)
                if not m:
                    continue
                exp_profile = exp_phase / f"{m[1]}.json"
                if not exp_profile.is_file():
                    key = ("<profile>", m[1], "missing from TOML-generated profiles")
                    grouped.setdefault(key, set()).add(phase_dir.name)
                    counts[key] = counts.get(key, 0) + 1
                    continue
                profile = _json(exp_profile)
                run = _json(summary)["config"]
                here, there = (
                    {b: {k: v for k, v in block.items() if (b, k) not in OF_THE_RUN} if isinstance(block, dict) else block
                     for b, block in _comparable(d).items()}
                    for d in (profile, run)
                )
                if "seed_rule" not in there["experiment"]:
                    trains = profile["classifier"]["enabled"] or profile["feature_extraction"]["strategy"] != "handcrafted"
                    if not trains:
                        here["experiment"].pop("seed_rule", None)
                for path, old_v, new_v in _diff_pairs(here, there):
                    toml_key = TOML_KEY_FOR_CONFIG.get(path)
                    label = f"{toml_key} ({path})" if toml_key else path
                    gkey = (label, repr(old_v)[:60], repr(new_v)[:60])
                    grouped.setdefault(gkey, set()).add(phase_dir.name)
                    counts[gkey] = counts.get(gkey, 0) + 1

    lines = []
    for (label, old_v, new_v), phases in sorted(grouped.items()):
        lines.append(
            f"{label}: result has {old_v}, TOML has {new_v} "
            f"({counts[(label, old_v, new_v)]} summaries) — rerun phases: {', '.join(sorted(phases))}"
        )
    return lines


def require_current_parameters(toml_path: pathlib.Path | str | None = None, root: pathlib.Path = NN,
                               results_root: pathlib.Path | str | None = None) -> None:
    """Raise DecisionError if any stored thesis summary disagrees with thesis_parameters.toml."""
    mismatches = check_parameters(toml_path=toml_path, root=root, results_root=results_root)
    if mismatches:
        raise DecisionError(
            "thesis_parameters.toml disagrees with stored results:\n  "
            + "\n  ".join(mismatches)
            + "\nRegenerate profiles and rerun the affected phases, or restore the parameter value."
        )


def main():
    ap = argparse.ArgumentParser(description="Whether every experiment ran with the parameters the tests chose.")
    ap.add_argument("--check", action="store_true", help="exit 1 when an experiment has to run again or a choice is missing")
    ap.add_argument("--params", default=None, help="optional path to thesis_parameters.toml to check against stored results")
    args = ap.parse_args()
    try:
        found = states()
        param_mismatches = check_parameters(toml_path=args.params) if args.params or args.check else []
    except DecisionError as e:
        sys.exit(f"[parameter-decisions] ERROR: {e}")
    for s in found:
        print(f"{s.state:6} {in_words(s)}")
    for line in param_mismatches:
        print(f"rerun  {line}")
    if not param_mismatches and (args.params or args.check):
        print("ok     thesis_parameters.toml matches all stored thesis summaries")
    return int(args.check and (any(s.state in BLOCKING for s in found) or bool(param_mismatches)))


if __name__ == "__main__":
    sys.exit(main())
