#!/usr/bin/env python3
"""16_thesis_autoencoder_quality.py -- which autoencoder builds the best feature vector? The four tables of ch. 4.

Quality is D_penalized (paraconsistent feature engineering): a distance, so the lowest is the best. The tables of
Phase 00 list every configuration of one family and signal; none of them answers these questions side by side:

  tables/ae_quality.csv         the best extractor of each kind on the whole Coretto base, with the SNN-AE twice: as every
                                experiment ran it, and with the best other neuron (surrogate gradient or membrane reset)
                                of the 33 alternatives tried in phase p00neuron
  tables/ae_quality_folds.csv   the ANN-AE against the SNN-AE when only the training speakers of a fold are read, on both
                                bases: the configuration of each with the lowest mean over the 15 folds, and in how many
                                folds the best ANN-AE scored lower than the best SNN-AE
  tables/ae_depth.csv           what more encoder layers do when nothing else changes: the ANN-AE and the latency SNN-AE with 8
                                values in the code layer, the only size tested with every depth from 2 to 6 layers
  tables/ae_against_others.csv  the best autoencoder of each fold against the best handcrafted extractor and the best PCA of
                                the same fold: the comparison that decides which vector the networks receive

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
sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
FOLDS = _PARAMS.get("experiment.folds.outer") * _PARAMS.get("experiment.seed.repeats")  # outer folds x repetitions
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
        found[signal] = {"hc": {**row(ranked[f"hc_{signal}"][0]), "loso": ranked[f"hc_{signal}"][0]["loso_sd"]}, "pca": row(ranked[f"pca_{signal}"][0]),
                         "ann": row(next(r for r in aes if r["label"].startswith("ANN-AE"))),
                         "snn": row(next(r for r in aes if r["label"].startswith("SNN-AE"))),
                         "snn2": row(next(r for r in ranked[f"ae_{signal}"] if r["label"].startswith("SNN-AE"))),  # two layers, as the alternatives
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


DEPTHS = (2, *tuple(_PARAMS.get("experiment.autoencoder.depths")))
SIZE = "tiny"  # 8 values in the code layer
ENCODERS = {"ann": "ann", "snn": "snn_latency"}


def by_depth():
    """{kind: {signal: {layers: [D_penalized of the three repetitions]}}} for the autoencoders of SIZE."""
    found = {}
    for kind, name in ENCODERS.items():
        found[kind] = {}
        for signal in SIGNALS:
            found[kind][signal] = {}
            for layers in DEPTHS:
                phase, start = ("phase00", "p00_ae") if layers == 2 else ("p00depth", f"p00d_l{layers}_ae")
                paths = sorted((NN / "results/thesis" / phase).glob(f"e05_e05_{start}_{name}_{SIZE}_{signal}_rep?_summary.json"))
                if len(paths) != 3:
                    fail(f"{phase}: {len(paths)} of 3 repetitions of {name} {SIZE} {signal} with {layers} layers.")
                runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
                if any(len(r["config"]["feature_extraction"]["autoencoder"]["encoder_layer_spec"]) != layers for r in runs):
                    fail(f"{paths[0]}: the encoder does not have {layers} layers.")
                found[kind][signal][layers] = [r["best_d_penalized"] for r in runs]
    return found


def against_the_others():
    """{(base, signal): {"hc"/"pca"/"two"/"ae": mean over the folds of the best of each kind, "wins": folds where the best
    autoencoder beats the best handcrafted extractor, "wins_two": the same with the autoencoders of two layers and the initial neuron,
    "pca_wins": folds where the best PCA beats the handcrafted one, "wins_pca": folds where the best autoencoder beats the best PCA, "layers": the encoder layers of the winners, "kinds": their models,
    "n": candidates of each family}}. The scores are the ones 14_ chooses from."""
    choice = load("14_thesis_autoencoder_choice")
    aes, others, _ = choice.ranked(NN)
    folds = collections.defaultdict(list)
    for cell, scores in aes.items():
        family = lambda name, cell=cell: [s for s in others[cell] if s[0].startswith(name)]  # noqa: E731
        folds[cell[:2]].append({"hc": family("handcrafted"), "pca": family("pca"), "two": scores[:choice.INITIAL], "ae": scores})
    bases = {"coretto2017": "co", "biomex2021": "bx"}
    found = {}
    for (source, signal), rows in folds.items():
        if len(rows) != FOLDS:
            fail(f"{source}, {signal}: {len(rows)} of {FOLDS} folds.")
        best = [{k: min(v, key=lambda s: s[1]) for k, v in r.items()} for r in rows]
        won = [b["ae"][0] for b in best if b["ae"][1] < b["hc"][1]]
        found[bases[source], signal] = {
            **{k: statistics.mean(b[k][1] for b in best) for k in ("hc", "pca", "two", "ae")},
            "wins": len(won), "wins_two": sum(b["two"][1] < b["hc"][1] for b in best), "pca_wins": sum(b["pca"][1] < b["hc"][1] for b in best),
            "wins_pca": sum(b["ae"][1] < b["pca"][1] for b in best),
            "layers": sorted({len(name.split()[2].split("-")) for name in won}), "kinds": sorted({name.split()[1].removeprefix("model=") for name in won}),
            "n": {k: len(rows[0][k]) for k in ("hc", "pca", "ae")}}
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
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    best = whole_base()
    write("ae_quality.csv", ["extractor", *(f"{s}_{c}" for s in SIGNALS for c in ("configuration", "d_penalized"))],
          [[name, *(cell for s in SIGNALS for cell in (configuration(best[s][kind]), f"{best[s][kind]['mean']:.4f}"))] for kind, name in KINDS.items()])
    folds = within_folds()
    write("ae_quality_folds.csv", ["base", "signal", "ann_configuration", "ann_d", "snn_configuration", "snn_d", "ann_wins"],
          [[BASES[b][0], SIGNALS[s], configuration({**r["ann"], "neuron": ""}), f"{r['ann']['mean']:.4f}",
            configuration({**r["snn"], "neuron": ""}), f"{r['snn']['mean']:.4f}", f"{r['ann_wins']}/{FOLDS}"]
           for b, signals in folds.items() for s, r in signals.items()])
    depth = by_depth()
    write("ae_depth.csv", ["autoencoder", "signal", *(f"layers{k}" for k in DEPTHS)],
          [[{"ann": "ANN-AE", "snn": "SNN-AE latency"}[kind], SIGNALS[s], *(f"{statistics.mean(v[k]):.4f}" for k in DEPTHS)]
           for kind, signals in depth.items() for s, v in signals.items()])
    others = against_the_others()
    write("ae_against_others.csv", ["base", "signal", "handcrafted", "pca", "autoencoder_two_layers", "autoencoder", "wins"],
          [[BASES[b][0], SIGNALS[s], *(f"{r[k]:.4f}" for k in ("hc", "pca", "two", "ae")), f"{r['wins']}/{FOLDS}"]
           for b, (_, _, signals) in BASES.items() for s in signals for r in [others[b, s]]])
    _dm.record("ae_quality")


if __name__ == "__main__":
    main()
