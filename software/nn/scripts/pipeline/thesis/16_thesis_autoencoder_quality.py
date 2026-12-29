#!/usr/bin/env python3
"""16_thesis_autoencoder_quality.py -- which autoencoder builds the best feature vector? The two tables of ch. 4.

Quality is D_penalized (paraconsistent feature engineering): a distance, so the lowest is the best. The tables of
Phase 00 list every configuration of one family and signal; none of them answers three questions side by side:

  tables/ae_quality.csv         the best extractor of each kind on the whole Coretto base, with the SNN-AE twice: as every
                                experiment ran it, and with the best other neuron (surrogate gradient or membrane reset)
                                of the 33 alternatives tried in phase p00neuron
  tables/ae_quality_folds.csv   the ANN-AE against the SNN-AE when only the training speakers of a fold are read, on both
                                bases: the configuration of each with the lowest mean over the 15 folds, and in how many
                                folds the best ANN-AE scored lower than the best SNN-AE

Nothing is trained and nothing is typed: the values come from results/thesis/{phase00,p00depth,p00neuron,pfae}.
thesis_build_text_numbers.py reads the same functions, so the prose and the tables cannot disagree.

It refuses: a profile without its three repetitions; an initial SNN-AE that scored differently in p00neuron and in
Phase 00 (they are the same training); a result made with another profile than today's.

Usage, from software/nn: ~/.venv/bin/python scripts/pipeline/thesis/16_thesis_autoencoder_quality.py
"""
import collections
import csv
import importlib.util
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[2]
TABLES = NN.parents[1] / "documentation/00-thesis/monography/tables"


def load(name):
    """A sibling script as a module (some names start with a number)."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P00, P01, NEURONS = (load(n) for n in ("thesis_build_phase00_paraconsistent_tables", "thesis_build_phase01_auth_tables",
                                       "13_thesis_neuron_ablation_tables"))
SIGNALS = {"voice": "Voz", "eegpron": "EEG (fala pronunciada)", "eegimag": "EEG (fala imaginada)"}
BASES = {"co": ("Pressel Coretto", "pfae", tuple(SIGNALS)), "bx": ("BIOMEX-DB", "pfbxae", ("voice", "eegpron"))}
FOLDS = 15  # 5 folds x 3 repetitions
WHOLE_BASE = ("phase00", "p00depth")  # the autoencoders with 2 encoder layers, and with 3 to 6
TOLERANCE = 0.005  # as 14_: the poisson code gives slightly other numbers on another kind of processor


def fail(message):
    sys.exit(f"[autoencoder-quality] ERROR: {message}")


def neuron_words(changed):
    """What an arm of p00neuron changes in the SNN-AE, in words."""
    (key, value), = changed.items()
    return NEURONS.SHAPES[value][1].lower() if key == "surrogate" else f"reinício por {NEURONS.RESETS[value]}"


def neuron_arms(results=NN / "results/thesis/p00neuron"):
    """{signal: [{"label", "neuron" ("" in the initial one), "mean", "sd"}]}, the lowest mean first."""
    sys.path.insert(0, str(NN / "scripts/pipeline"))
    from parameter_decisions import require_same_seed_rule
    summary_files = sorted(results.glob("*_summary.json"))
    require_same_seed_rule(summary_files, "16_p00neuron")
    scores, configs = collections.defaultdict(list), {}
    for path in summary_files:
        run = json.loads(path.read_text(encoding="utf-8"))
        arm, cell = path.name.removeprefix("e05_e05_p00n_").split("_ae_", 1)
        key = (P00.signal_of(run["config"]), arm, cell.rpartition("_rep")[0])
        scores[key].append(run["best_d_penalized"])
        configs[key] = run["config"]["feature_extraction"]
    if not scores:
        fail(f"{results} has no summaries: fetch phase p00neuron first.")
    found = collections.defaultdict(list)
    for (signal, arm, cell), values in scores.items():
        if len(values) != 3:
            fail(f"{results}: {arm} {cell} has {len(values)} of 3 repetitions.")
        mine, initial = (configs[signal, a, cell]["autoencoder"] for a in (arm, "base"))
        changed = {k: v for k, v in mine.items() if v != initial[k]}
        if (arm == "base") != (not changed) or len(changed) > 1:
            fail(f"{results}: {arm} {cell} changes {sorted(changed)}; an arm changes one thing.")
        found[signal].append({"label": P01.extractor_label(configs[signal, arm, cell]), "neuron": neuron_words(changed) if changed else "",
                              "mean": statistics.mean(values), "sd": statistics.stdev(values)})  # sample SD (P6-F2)
    return {s: sorted(rows, key=lambda r: r["mean"]) for s, rows in found.items()}


def whole_base(phase00=None):
    """{signal: {kind: {"label", "neuron", "mean", "sd"}}} of the best of each kind on the whole Coretto base."""
    ranked = phase00 or P00.collect([NN / f"src/experiments/thesis/profiles/{d}" for d in WHOLE_BASE], [NN / f"results/thesis/{d}" for d in WHOLE_BASE])
    arms, found = neuron_arms(), {}
    for signal in SIGNALS:
        row = lambda r: {"label": r["label"], "neuron": "", "mean": r["mean_d_penalized"], "sd": r["std_d_penalized"]}  # noqa: E731
        aes = sorted((r for group in ("ae", "deeper") for r in ranked[f"{group}_{signal}"]), key=lambda r: r["mean_d_penalized"])
        initial = {r["label"]: r["mean"] for r in arms[signal] if not r["neuron"]}
        for r in aes:
            if r["label"] in initial and abs(initial[r["label"]] - r["mean_d_penalized"]) > TOLERANCE:
                fail(f"{signal}, {r['label']}: {initial[r['label']]:.4f} in p00neuron and {r['mean_d_penalized']:.4f} in phase00.")
        found[signal] = {"hc": row(ranked[f"hc_{signal}"][0]), "pca": row(ranked[f"pca_{signal}"][0]),
                         "ann": row(next(r for r in aes if r["label"].startswith("ANN-AE"))),
                         "snn": row(next(r for r in aes if r["label"].startswith("SNN-AE"))),
                         "other": next(r for r in arms[signal] if r["neuron"])}
    return found


def alternatives():
    """How many other neurons were tried on each signal."""
    counts = {sum(bool(r["neuron"]) for r in rows) for rows in neuron_arms().values()}
    if len(counts) != 1:
        fail(f"p00neuron tried a different number of neurons on each signal: {sorted(counts)}.")
    return counts.pop()


def within_folds():
    """{base: {signal: {"ann"/"snn": {"label", "mean"}, "ann_wins"}}} from the ranking each fold made on its training speakers."""
    found = {}
    sys.path.insert(0, str(NN / "scripts/pipeline"))
    from parameter_decisions import NETWORK_BEFORE, require_same_seed_rule
    for base, (_, prefix, signals) in BASES.items():
        found[base] = {}
        for signal in signals:
            folds = {}
            paths = sorted((NN / "results/thesis/pfae").glob(f"e05_e05_{prefix}_{signal}_dep_rep?_summary.json"))
            require_same_seed_rule(paths, "16_pfae")
            for path in paths:
                run = json.loads(path.read_text(encoding="utf-8"))
                offered = [c["feature_extraction"] for c in run["config"]["selection"]["extractor_candidates"]]
                # The initial neuron only, as the table says: the ANN-AEs and the SNN-AEs, with every number of layers.
                initial = [all(fe["autoencoder"].get(k, NETWORK_BEFORE[k]) == NETWORK_BEFORE[k] for k in ("surrogate", "membrane_reset")) for fe in offered]
                labels = [P01.extractor_label(fe) for fe in offered]
                rep = path.name.removesuffix("_summary.json")[-1]
                for k, fold in enumerate(run["results"][0]["fold_models"]):
                    kept = [(label, e["d_penalized"]) for label, e, ok in zip(labels, fold["selection"]["extractors"], initial, strict=True) if ok]
                    folds[rep, k] = dict(kept)
                    if len(folds[rep, k]) != len(kept):
                        fail(f"{path}: two autoencoders have the same name.")
            if len(folds) != FOLDS:
                fail(f"{prefix}, {signal}: {len(folds)} of {FOLDS} folds.")
            row = {"ann_wins": 0}
            for kind in ("ann", "snn"):
                mean = {label: statistics.mean(s[label] for s in folds.values()) for label in next(iter(folds.values()))
                        if label.startswith(kind.upper())}
                label = min(mean, key=mean.get)
                row[kind] = {"label": label, "mean": mean[label]}
            for s in folds.values():
                best = {kind: min(v for label, v in s.items() if label.startswith(kind.upper())) for kind in ("ann", "snn")}
                row["ann_wins"] += best["ann"] < best["snn"]
            found[base][signal] = row
    return found


def configuration(row):
    """A configuration without the name of its kind, which the table has in its own column."""
    label = row["label"].removeprefix("ANN-AE ").removeprefix("SNN-AE ").removeprefix("PCA ").strip()
    label = label[1:-1] if label.startswith("(") else label
    return label + (f" com {row['neuron']}" if row["neuron"] else "")


KINDS = {"ann": "ANN-AE", "snn": "SNN-AE (neurônio inicial)", "other": "SNN-AE (melhor alternativa)", "pca": "PCA", "hc": "Manual"}


def write(name, header, rows):
    """One table. A comma inside a field is refused: \\csvreader (csvsimple) drops such a row from the PDF without an error."""
    for row in rows:
        if any("," in cell for cell in row):
            fail(f"{name}: a field with a comma in {row}; LaTeX would leave the row out. Word it without the comma.")
    path = TABLES / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)
    print(path)


def main():
    best = whole_base()
    write("ae_quality.csv", ["extractor", *(f"{s}_{c}" for s in SIGNALS for c in ("configuration", "d_penalized"))],
          [[name, *(cell for s in SIGNALS for cell in (configuration(best[s][kind]), f"{best[s][kind]['mean']:.4f}"))] for kind, name in KINDS.items()])
    folds = within_folds()
    write("ae_quality_folds.csv", ["base", "signal", "ann_configuration", "ann_d", "snn_configuration", "snn_d", "ann_wins"],
          [[BASES[b][0], SIGNALS[s], configuration({**r["ann"], "neuron": ""}), f"{r['ann']['mean']:.4f}",
            configuration({**r["snn"], "neuron": ""}), f"{r['snn']['mean']:.4f}", f"{r['ann_wins']}/{FOLDS}"]
           for b, signals in folds.items() for s, r in signals.items()])


if __name__ == "__main__":
    main()
