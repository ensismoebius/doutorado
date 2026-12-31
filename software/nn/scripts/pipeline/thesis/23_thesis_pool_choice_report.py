#!/usr/bin/env python3
"""23_thesis_pool_choice_report.py -- what choosing the network inside each fold did to the test EER.

The rule and the tests were written before any run (.wiki/Experiments/Thesis-Per-Fold-Protocol.md, section 8):
- Primary: per cell (base, source, text mode), EER(chosen) - EER(initial) on the test speakers, the Nadeau-Bengio
  corrected t on the 15 (repetition, fold) pairs, Holm over the 22 cells, one family per network. The initial
  configuration is the arm `base` (DSNN) or `ann` (twin), compared by its output layer.
- Descriptive: each arm against the initial one, output layer, Holm inside each question (reset 22 comparisons,
  surrogate 66, time steps 44, activation 44), and hidden against output layer of the initial arm (44).
- The two networks at their initial configuration, each fold choosing only the layer by its inner EER (a tie keeps the
  output layer): EER(DSNN) - EER(twin), Holm over 22. The DSNN has more options than the twin in the full choice.
- How often each configuration is chosen.
"No effect detected" does not prove equality.

A fold whose hidden vector is all zero for some test sample has no hidden EER (recorded as null); the embedding
comparison leaves that pair out and says how many pairs it left out.

Reads fold_choices.json (20_thesis_pool_choice.py) and the results of pfneuron and pfskip it was made from; a file
that changed since the choice is refused.

Writes report.json (--out-dir) and pool_choice_test.csv, pool_choice_counts.csv (--tables-dir). From software/nn:
    ~/.venv/bin/python scripts/pipeline/thesis/23_thesis_pool_choice_report.py

# command-center: label="Relatório da escolha das redes (pfneuron e pfskip)" after="pfneuron" makes="software/nn/results/thesis/pool_choice/report.json" cost="segundos"
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import pathlib
import sys

import numpy as np

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from parameter_decisions import DecisionError  # noqa: E402
from thesis_cross_profile_significance import corrected_t, holm  # noqa: E402

sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
ALPHA = _PARAMS.get("report.statistics.alpha")
K_FOLDS = _PARAMS.get("experiment.folds.outer")
PAIRS = [(rep, fold) for rep in range(_PARAMS.get("experiment.seed.repeats")) for fold in range(K_FOLDS)]
SOURCES = {"coretto2017": ("voice", "eegpron", "eegimag", "earlypron", "earlyimag", "latepron", "lateimag"),
           "biomex": ("voice", "eegpron", "earlypron", "latepron")}
PREFIX = {"coretto2017": "pfn", "biomex": "pfbxn"}
TEXTS = ("dep", "indep")
CELLS = [(base, source, text) for base, sources in SOURCES.items() for source in sources for text in TEXTS]
INITIAL = {"dsnn": "base", "ann": "ann"}
# question -> (network, the arms compared with the initial one)
QUESTIONS = {"reset": ("dsnn", ("subtract",)), "surrogate": ("dsnn", ("fastsigmoid", "sigmoid", "linear")),
             "time_steps": ("dsnn", ("t8", "t32")), "activation": ("ann", ("annleaky", "anntanh"))}


def read_arm(results: pathlib.Path, base: str, source: str, text: str, arm: str):
    """({pair: output EER}, {pair: hidden EER or None}, {pair: EER of the layer with the lower inner EER}) of one arm in one cell."""
    output, hidden, by_layer = {}, {}, {}
    for rep in range(3):
        stem = results / "pfneuron" / f"e05_e05_{PREFIX[base]}_{arm}_{source}_{text}_rep{rep}"
        metrics, summary = pathlib.Path(f"{stem}_metrics.csv"), pathlib.Path(f"{stem}_summary.json")
        for file in (metrics, summary):
            if not file.is_file():
                raise DecisionError(f"{file} is missing: bring the results of pfneuron")
        with metrics.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                output[(rep, int(row["fold"]))] = float(row["eer"])
        for model in json.loads(summary.read_text(encoding="utf-8"))["results"][0]["fold_models"]:
            pair, search = (rep, int(model["fold"])), model["selection"]
            hidden[pair] = model["hidden_layer"]["eer"]
            inner = search["grid"][search["grid_index"]]["mean_inner_eer"], search["grid"][search["hidden_grid_index"]]["mean_inner_eer_hidden"]
            by_layer[pair] = hidden[pair] if inner[1] < inner[0] else output[pair]
    if sorted(output) != PAIRS or sorted(hidden) != PAIRS:
        raise DecisionError(f"{arm} {base} {source} {text}: expected the 15 pairs (repetition, fold)")
    return output, hidden, by_layer


def compared(new: dict, old: dict) -> dict:
    """new - old over the pairs both have: means, difference and the corrected t (p None when it cannot be made)."""
    pairs = [p for p in PAIRS if new[p] is not None and old[p] is not None]
    a, b = (np.asarray([x[p] for p in pairs], dtype=float) for x in (new, old))
    # The correction 1/(k - 1) is that of complete folds; with a pair left out it is an approximation, and "left_out" says so.
    p, note = corrected_t(a, b, K_FOLDS)
    return {"eer": float(a.mean()), "eer_initial": float(b.mean()), "delta": float((a - b).mean()), "p": p, "note": note,
            "left_out": len(PAIRS) - len(pairs)}


def adjust(rows: list[dict]) -> list[dict]:
    """Holm over the rows. A row without a test (every pair equal) counts as p = 1, so the family keeps its declared size."""
    adjusted = holm({i: 1.0 if r["p"] is None else r["p"] for i, r in enumerate(rows)})
    for i, r in enumerate(rows):
        r["p_holm"] = adjusted[i]
        r["verdict"] = "no effect detected" if r["p_holm"] >= ALPHA else "lower EER" if r["delta"] < 0 else "higher EER"
    return rows


def check_inputs(root: pathlib.Path, inputs: dict) -> None:
    """The choice was made from these very files."""
    changed = [name for name, sha in inputs.items()
               if not (root / name).is_file() or hashlib.sha256((root / name).read_bytes()).hexdigest() != sha]
    if changed:
        raise DecisionError(f"{len(changed)} files are missing or changed since the choice (first: {changed[0]}): run 20_thesis_pool_choice.py again")


def build(root: pathlib.Path) -> dict:
    """The whole report, from software/nn (root)."""
    results = root / "results/thesis"
    record = json.loads((results / "pool_choice/fold_choices.json").read_text(encoding="utf-8"))
    check_inputs(root, record["inputs"])
    choices = record["choices"]
    expected = {f"{b}/{s}/{t}/{n}/rep{r}/fold{f}" for b, s, t in CELLS for n in INITIAL for r, f in PAIRS}
    if set(choices) != expected:
        raise DecisionError(f"fold_choices.json does not hold the {len(expected)} choices of the {len(CELLS)} cells")

    arms = {(net, arm) for net, arm in INITIAL.items()} | {(net, arm) for net, group in QUESTIONS.values() for arm in group}
    eers = {(arm, *cell): read_arm(results, *cell, arm) for _, arm in sorted(arms) for cell in CELLS}

    primary = {}
    for net, start in INITIAL.items():
        rows = []
        for cell in CELLS:
            new = {(r, f): choices["/".join(cell) + f"/{net}/rep{r}/fold{f}"]["test_eer"] for r, f in PAIRS}
            rows.append({"cell": "/".join(cell), **compared(new, eers[(start, *cell)][0])})
        primary[net] = adjust(rows)

    described = {}
    for question, (net, group) in QUESTIONS.items():
        described[question] = adjust([{"arm": arm, "cell": "/".join(cell),
                                       **compared(eers[(arm, *cell)][0], eers[(INITIAL[net], *cell)][0])} for arm in group for cell in CELLS])
    described["embedding"] = adjust([{"arm": f"{arm}, hidden layer", "cell": "/".join(cell),
                                      **compared(eers[(arm, *cell)][1], eers[(arm, *cell)][0])} for arm in INITIAL.values() for cell in CELLS])

    described["dsnn_vs_twin_initial"] = adjust([{"arm": "dsnn - twin", "cell": "/".join(cell),
                                                 **compared(eers[("base", *cell)][2], eers[("ann", *cell)][2])} for cell in CELLS])

    counts = {net: collections.Counter(c["arm"] for k, c in choices.items() if k.split("/")[3] == net) for net in INITIAL}
    return {"seed_rule": record["seed_rule"], "inputs_sha256": record["inputs_sha256"], "primary": primary, "descriptive": described,
            "chosen": {net: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))) for net, c in counts.items()}}


def write(report: dict, out: pathlib.Path, tables: pathlib.Path) -> None:
    """report.json and the two tables."""
    for folder in (out, tables):
        folder.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with (tables / "pool_choice_test.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["network", "base", "source", "text", "eer_initial", "eer_chosen", "delta", "p", "p_holm"])
        for net, rows in report["primary"].items():
            for r in rows:
                w.writerow([net, *r["cell"].split("/"), f"{r['eer_initial']:.6f}", f"{r['eer']:.6f}", f"{r['delta']:.6f}",
                            "" if r["p"] is None else f"{r['p']:.6g}", f"{r['p_holm']:.6g}"])
    with (tables / "pool_choice_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["network", "phase", "arm", "layer", "folds"])
        for net, counts in report["chosen"].items():
            for arm, n in counts.items():
                w.writerow([net, *arm.split(":"), n])


def main() -> None:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=pathlib.Path, default=NN / "results/thesis/pool_choice")
    ap.add_argument("--tables-dir", type=pathlib.Path, default=NN / "../../documentation/00-thesis/monography/tables")
    a = ap.parse_args()
    report = build(NN)
    write(report, a.out_dir, a.tables_dir)
    _dm.record("pool_choice_report")
    families = {**{f"chosen-{n}": r for n, r in report["primary"].items()}, **report["descriptive"]}
    for name, rows in families.items():
        delta = [r["delta"] for r in rows]
        print(f"[pool-report] {name}: {len(rows)} comparisons, lower EER in {sum(d < 0 for d in delta)}, mean difference {np.mean(delta):+.4f}, "
              f"smallest p_holm {min(r['p_holm'] for r in rows):.3f}, significant {sum(r['p_holm'] < ALPHA for r in rows)}, "
              f"pairs left out {sum(r['left_out'] for r in rows)}")


if __name__ == "__main__":
    main()
