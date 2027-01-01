#!/usr/bin/env python3
"""One real fold followed from its choices to the authentication, for the process figures of ch. 3.

WHY. "The answer of the network, a vector, is compared by the cosine" does not tell the reader what the
vector is, what the cosine says or how a wrong decision becomes the EER. The figure follows the recording
of thesis_vector_example.py (first pronounced trial of S01) through one fold in which S01 is a test speaker.

WHAT. Takes the first repeat and fold of the per-fold DSNN on the pronounced EEG where that recording is
the enrolment of S01 and the fold chose the extractor of the example (haar, linear, six descriptors).
Rebuilds the fold in NumPy: features of every recording, standardisation with the training rows, forward
pass of the saved network, cosine with the three enrolments, error rates. Writes the `aex.*` keys.

PROOF. The EER computed here must be the one the C++ program wrote in the metrics file (1e-6), or
nothing is written. The network is the one the fold scored: `network` in the summary when the per-fold phase
only scores networks trained elsewhere, `config.training` when it trained them. tdBN is refused, and so is a
fold compared by the hidden layer: its answer has one number per neuron, and the table of the figure 15.

The `cex.*` keys show how the same fold made its choices: the speakers of the five folds, the best extractor
of each family by D_penalized, and the best network of each width with its error in the four inner rounds. They
are read from the `selection` the C++ program wrote. The networks are all those the fold could choose, in every run of
pfneuron and pfskip (20_thesis_pool_choice.py), and the best of them must be the network the fold scored.

folds.json holds which recordings each fold trains, enrols and tests, the speakers each inner round validates
and the words of the experiment with unseen words. It comes from the C++ (thesis_dump_folds and
inner_fold_rows) and depends only on the seed and on the base.

Usage (from software/nn):
    python3 scripts/analysis/thesis_authentication_example.py --db <database.sqlite> \\
        --results results/thesis/perfold --folds results/thesis/authentication_example/folds.json \\
        --out ../../documentation/00-thesis/monography/tables/thesis_authentication_example.tex
"""
import argparse
import csv
import importlib.util
import json
import os
import pathlib
import re
import sqlite3
import struct

import numpy as np

from thesis_vector_example import CHANNELS, DESCRIPTORS, descriptors, haar_packet

RUN = "pf01_dsnn_eegpron_dep"
SPEAKER = "1"  # S01


def load_state(path: pathlib.Path) -> dict[str, np.ndarray]:
    """A state dictionary written by nn::io::save_state_dict (include/io/StateIO.hpp)."""
    raw, at, state = path.read_bytes(), 4, {}
    for _ in range(struct.unpack_from("<I", raw, 0)[0]):
        size = struct.unpack_from("<I", raw, at)[0]
        name = raw[at + 4:at + 4 + size].decode()
        rows, cols = struct.unpack_from("<QQ", raw, at + 4 + size)
        at += 20 + size
        state[name] = np.frombuffer(raw, np.float32, rows * cols, at).reshape(rows, cols)
        at += 4 * rows * cols
    return state


def lif(current: np.ndarray, state: dict, name: str, reset: str) -> np.ndarray:
    """Spikes of a LIF layer over (steps, recordings, neurons)."""
    tau = state[f"{name}.resistance"][0, 0] * state[f"{name}.capacitance"][0, 0]
    beta, threshold = np.float32(np.exp(-1 / tau)), state[f"{name}.voltage_threshold"][0, 0]
    v, spikes = np.zeros_like(current[0]), np.zeros_like(current)
    for t, i in enumerate(current):
        v = v * beta + i
        spikes[t] = fired = v > threshold
        v = np.where(fired, 0 if reset == "zero" else v - threshold, v)
    return spikes


def answer(state: dict, x: np.ndarray, steps: int, reset: str, shortcut: bool) -> np.ndarray:
    """The answer of ThesisDsnnClassifier::forward: mean over the steps of the output layer."""
    def linear(name: str, h: np.ndarray) -> np.ndarray:
        return h @ state[f"{name}.weight"].T + state[f"{name}.bias"].ravel()
    h = lif(np.repeat(linear("fc_in", x)[None], steps, 0), state, "lif_in", reset)
    for i in range(sum(k.startswith("hidden_fc.") and k.endswith(".weight") for k in state)):
        block = lif(linear(f"hidden_fc.{i}", h), state, f"hidden_lif.{i}", reset)
        h = h + block if shortcut else block
    return linear("fc_out", h).mean(0)


def equal_error(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """(EER, threshold), the sweep of eer_from_trials (src/core/statistics/eer_scorer.cpp)."""
    before = (0.0, 1.0)
    for threshold in np.unique(np.concatenate([genuine, impostor]))[::-1]:
        far, frr = float((impostor >= threshold).mean()), float((genuine < threshold).mean())
        if far >= frr:
            step = (far - before[0]) + (before[1] - frr)
            return before[0] + (far - before[0]) * (before[1] - before[0]) / step, float(threshold)
        before = (far, frr)
    raise ValueError("the two error rates never cross")


WORDS = {"Atras": "atrás"}  # the base writes it without the accent


def describe(extractor: dict) -> tuple[str, str, int]:
    """(family, Portuguese name, length of the vector) of a candidate extractor of the pronounced EEG."""
    if extractor["strategy"] == "handcrafted":
        h = extractor["handcrafted"]
        bands = 2 ** h["dtwpt_level"]
        name = "Haar" if h["wavelet"] == "haar" else h["wavelet"].replace("daub", "Daubechies ")
        return "hc", f"wavelet {name}, {bands} faixas" + (", cepstral" if h["cepstral"] else ""), bands * len(h["descriptors"])
    if extractor["strategy"] == "pca":
        size = extractor["pca"]["n_components"]
        return "pca", f"PCA de {size} números", size
    ae = extractor["autoencoder"]
    size = int(ae["encoder_layer_spec"][-1].split(":")[1])
    coding = {"direct": ", entrada direta", "latency": ", por latência", "poisson": ", de Poisson"}
    suffix = coding[ae["encoding"]] if ae["model"] == "snn-ae" else ""
    return "ae", f"{ae['model'].upper()} de {len(ae['encoder_layer_spec'])} camadas{suffix}", size


# What sets a candidate apart from the initial configuration, in the words of the table of the figure.
ARM_NAMES = {"base": "", "subtract": "perde o limiar", "fastsigmoid": "gradiente: sigmoide rápida", "sigmoid": "gradiente: sigmoide",
             "linear": "gradiente: linear por partes", "t8": "8 passos de tempo", "t32": "32 passos de tempo"}


def tried_networks(results: pathlib.Path, run: str, repeat: int, fold: int) -> list[dict]:
    """Every network the fold could choose: width, blocks, what differs from the initial configuration, error of the inner rounds."""
    path = pathlib.Path(__file__).resolve().parents[1] / "pipeline/thesis/20_thesis_pool_choice.py"
    spec = importlib.util.spec_from_file_location("thesis_pool_choice", path)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    _, net, source, text = run.split("_")
    if net != "dsnn":
        raise SystemExit(f"{run}: the figure shows the choice of the DSNN")
    units = [("pfneuron", f"pfn_{arm}_{source}_{text}", ARM_NAMES[arm]) for arm in pool.PFN_ARMS[net]]
    units += [("pfskip", pool._skip_stem("pfskip", net, source, text, arm, blocks), "sem conexão residual" if arm == "plain" else "")
              for arm, blocks in pool.PFSKIP_OPTIONS]
    tried = []
    for phase, stem, name in units:
        summary = json.loads((results.parent / phase / f"e05_e05_{stem}_rep{repeat}_summary.json").read_text())
        grid = next(m for m in summary["results"][0]["fold_models"] if m["fold"] == fold)["selection"]["grid"]
        for layer, suffix in (("output", ""), ("hidden", "_hidden")):
            if layer == "hidden" and phase == "pfskip":
                continue  # compared by the output layer only
            words = ", ".join(w for w in (name, "camada oculta" if layer == "hidden" else "") if w)
            tried += [{"hidden_width": g["hidden_width"], "residual_blocks": g["residual_blocks"], "param_count": g["param_count"],
                       "mean_inner_eer": g["mean_inner_eer" + suffix], "inner_eer": g["inner_eer" + suffix],
                       "differs": words or "configuração inicial"} for g in grid]
    return tried


def choices(fold: dict, folds: dict, config: dict, selection: dict, grid: list[dict]) -> dict[str, str]:
    """The cex.* keys: how the fold of the example chose its extractor and its network (decimal point)."""
    keys: dict[str, str] = {}
    same_draw = [f for f in folds["folds"] if f["repeat"] == fold["repeat"]]
    for f in same_draw:
        test = sorted(map(int, f["enrol_idx"]))
        train = sorted({s for s, _ in folds["samples"]} - set(test))
        keys[f"cex.fold{f['fold'] + 1}"] = f"{f['fold'] + 1}" + (" (exemplo)" if f is fold else "")
        for i, s in enumerate(test + train, 1):
            keys[f"cex.fold{f['fold'] + 1}.{i}"] = f"S{s:02d}"
    keys["cex.fold"] = str(fold["fold"] + 1)
    seen = sorted({folds["samples"][i][1] for i in fold["train_idx"]})
    for key, words in (("seen", seen), ("unseen", folds["other_words"][fold["repeat"]])):
        words = sorted((WORDS.get(w, w.lower()) for w in words), key=lambda w: (len(w), w))
        keys[f"cex.words.{key}"] = ", ".join(words[:-1]) + " e " + words[-1]
    keys["cex.train.recordings"] = str(len(fold["train_idx"]))
    keys["cex.epochs"] = str(config["training"]["epochs"])

    # A stable sort: among equal distances the first candidate stays first, as in extractor_winner().
    ranked = sorted(zip((e["d_penalized"] for e in selection["extractors"]),
                        (describe(c["feature_extraction"]) for c in config["selection"]["extractor_candidates"]),
                        strict=True), key=lambda r: r[0])
    keys["cex.extractors"] = str(len(ranked))
    if ranked[0][1][0] != "hc":
        raise SystemExit("the fold did not choose a handcrafted extractor: redraw the figure of the choices")
    for family in ("hc", "pca", "ae"):
        d, (_, name, size) = next(r for r in ranked if r[1][0] == family)
        keys |= {f"cex.{family}.name": name, f"cex.{family}.size": str(size), f"cex.{family}.d": f"{d:.4f}"}

    keys["cex.networks"] = str(len(grid))
    widths = sorted({g["hidden_width"] for g in grid}, reverse=True)
    if len(widths) != 3:
        raise SystemExit(f"the figure shows the best network of three widths; this fold tested {widths}")
    best = [min((g for g in grid if g["hidden_width"] == w), key=lambda g: (g["mean_inner_eer"], g["param_count"]))
            for w in widths]
    best.sort(key=lambda g: (g["mean_inner_eer"], g["param_count"]))  # the tie rule of grid_winner()
    scored = selection["grid"][selection["grid_index"]]
    if any(best[0][k] != scored[k] for k in ("hidden_width", "residual_blocks", "mean_inner_eer", "inner_eer")):
        raise SystemExit("the lowest inner error is not the network the fold scored")
    for i, g in enumerate(best, 1):
        blocks = g["residual_blocks"]
        keys[f"cex.net{i}"] = f"{g['hidden_width']} neurônios, {blocks} bloco{'' if blocks == 1 else 's'}"
        keys[f"cex.net{i}.differs"] = g["differs"]
        keys[f"cex.net{i}.mean"] = f"{g['mean_inner_eer']:.4f}"
        for j, e in enumerate(g["inner_eer"], 1):
            keys[f"cex.net{i}.{j}"] = f"{e:.4f}"
        printed = sum(float(keys[f"cex.net{i}.{j}"]) for j in range(1, 5)) / 4
        if abs(printed - g["mean_inner_eer"]) > 1e-4:
            raise SystemExit("the printed errors of the rounds do not give the printed mean")
    keys["cex.chosen"] = keys["cex.net1"].replace(", ", " e ")
    for j, speakers in enumerate(fold["inner_validation"], 1):
        keys[f"cex.round{j}"] = ", ".join(f"S{s:02d}" for s in speakers)
    return keys


def main() -> None:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[1] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the thesis SQLite database (Pressel Coretto)")
    ap.add_argument("--results", required=True, help="results/thesis/perfold")
    ap.add_argument("--run", default=RUN, help=f"the experiment of the example (default: {RUN})")
    ap.add_argument("--folds", required=True, help="the recordings of each fold (thesis_dump_folds)")
    ap.add_argument("--out", required=True, help="the .tex file with the aex.* keys")
    args = ap.parse_args()

    results, folds = pathlib.Path(args.results), json.loads(pathlib.Path(args.folds).read_text())
    chosen = None
    for f in folds["folds"]:
        if f["enrol_idx"].get(SPEAKER) != 0:
            continue
        run = results / f"e05_e05_{args.run}_rep{f['repeat']}"
        summary = json.loads(pathlib.Path(f"{run}_summary.json").read_text())
        model = next(m for m in summary["results"][0]["fold_models"] if m["fold"] == f["fold"])
        candidates = summary["config"]["selection"]["extractor_candidates"]
        hc = candidates[model["selection"]["extractor_index"]]["feature_extraction"].get("handcrafted", {})
        if model.get("network", {}).get("layer", "output") != "output":
            continue
        if (hc.get("wavelet"), hc.get("scale"), hc.get("cepstral"), hc.get("transform")) == (
                "haar", "lfcc", False, "dtwpt") and tuple(hc["descriptors"]) == DESCRIPTORS:
            chosen = f, run, summary["config"], model, hc
            break
    if chosen is None:
        raise SystemExit("no fold enrols the recording of the example with the haar / linear extractor and compares "
                         "by the output layer: choose another recording or redraw the figure")
    fold, run, config, model, hc = chosen
    training = config["training"]
    if training["batch_normalization"] != "none":
        raise SystemExit("this fold uses tdBN, which this script does not compute")
    if not training["standardize_features"]:
        raise SystemExit("this fold does not standardise the vector: the figure would be wrong")
    if "network" in model:  # score-only phase: the profile keeps the initial network, not the chosen one
        used = model["network"]
        steps, reset, shortcut = used["snn_time_steps"], used["membrane_reset"], used["residual_shortcut"]
    elif "snn_time_steps" in training:
        steps, reset = training["snn_time_steps"], training["membrane_reset"]
        # The code always had the shortcut before this key existed; the EER check refuses a wrong value.
        shortcut = config["classifier"].get("residual_shortcut", True)
    else:  # runs older still: these were constants of the code; the EER check guards them as well
        steps, reset, shortcut = 16, "zero", True
    if reset not in ("zero", "subtract"):
        raise SystemExit(f"unknown membrane reset {reset!r}")

    con = sqlite3.connect(f"file:{os.path.expanduser(args.db)}?mode=ro", uri=True)
    rows = con.execute(
        f"""select s.id, st.name, {','.join('e.' + c for c in CHANNELS)}
            from trial t join subject s on s.id = t.subject_id
            join modalities m on m.id = t.modality_id join stimulus st on st.id = t.stimulus_id
            join eeg_samples e on e.trial_id = t.id where m.name = 'Pronounced' order by t.id""").fetchall()
    if [[r[0], r[1]] for r in rows] != folds["samples"]:
        raise SystemExit("the base and folds.json do not list the same recordings in the same order")
    vectors = []
    for r in rows:
        signal = np.concatenate([np.frombuffer(b, np.float32) for b in r[2:]]).astype(np.float64)
        padded = np.zeros(1 << int(np.ceil(np.log2(signal.size))))
        padded[:signal.size] = signal
        vectors.append([v for band in haar_packet(padded, hc["dtwpt_level"]) for v in descriptors(band).values()])
    x = np.array(vectors)
    train = x[fold["train_idx"]]
    z = ((x - train.mean(0)) / train.std(0)).astype(np.float32)
    out = answer(load_state(pathlib.Path(model["model_path"])), z, steps, reset, shortcut)
    unit = out / np.linalg.norm(out, axis=1, keepdims=True)

    speakers = sorted(fold["enrol_idx"], key=int)
    probes = np.array(fold["probe_idx"])
    cosine = unit[probes] @ unit[[fold["enrol_idx"][s] for s in speakers]].T
    own = np.array([[int(s) == folds["samples"][p][0] for s in speakers] for p in probes])
    eer, threshold = equal_error(cosine[own], cosine[~own])
    with pathlib.Path(f"{run}_metrics.csv").open(newline="", encoding="utf-8") as fh:
        recorded = next(float(r["eer"]) for r in csv.DictReader(fh) if int(r["fold"]) == fold["fold"])
    if abs(eer - recorded) > 1e-6:
        raise SystemExit(f"EER {eer:.6f} here, {recorded:.6f} in {run}_metrics.csv: not the same network")
    refused, accepted = int((cosine[own] < threshold).sum()), int((cosine[~own] >= threshold).sum())
    if refused * int((~own).sum()) != accepted * int(own.sum()):
        raise SystemExit("the two rates are not exactly equal at the threshold: rewrite the last box of the figure")

    probe = next(i for i, p in enumerate(probes) if folds["samples"][p][0] == int(SPEAKER))
    ex: dict[str, tuple[str, str]] = {}

    def put(key: str, en: str) -> None:
        ex[key] = (en.replace(".", "{,}"), en)

    put("raw", f"{x[0, 0]:.0f}")
    put("std", f"{z[0, 0]:.2f}")
    put("mean", f"{train[:, 0].mean():.0f}")
    put("sd", f"{train[:, 0].std():.0f}")
    put("steps", str(steps))
    put("outputs", str(out.shape[1]))
    put("text", folds["samples"][probes[probe]][1].lower())
    for i, s in enumerate(speakers, 1):
        put(f"s{i}", f"S{int(s):02d}")
        put(f"cos{i}", f"{cosine[probe, i - 1]:.2f}")
        ok, same = cosine[probe, i - 1] >= threshold, own[probe, i - 1]
        ex[f"decision{i}"] = ("aceita", "accepts") if ok else ("recusa", "refuses")
        ex[f"verdict{i}"] = (("Sim" if ok == same else "Não") + (", é a mesma pessoa" if same else ", é outra pessoa"),
                             ("Yes" if ok == same else "No") + (", the same person" if same else ", another person"))
        for j, v in enumerate(out[fold["enrol_idx"][s]], 1):
            put(f"e{i}.{j}", f"{v:.2f}")
    for j, v in enumerate(out[probes[probe]], 1):
        put(f"p.{j}", f"{v:.2f}")
    # A reader who redoes the sums with the printed numbers must find the printed results.
    printed = np.array([[float(ex[f"{row}.{j}"][1]) for j in range(1, out.shape[1] + 1)] for row in ("p", "e1", "e2", "e3")])
    printed /= np.linalg.norm(printed, axis=1, keepdims=True)
    for i in (1, 2, 3):
        if f"{printed[0] @ printed[i]:.2f}" != ex[f"cos{i}"][1]:
            raise SystemExit(f"the printed numbers give a cosine of {printed[0] @ printed[i]:.4f}, not {ex[f'cos{i}'][1]}")
    put("threshold", f"{threshold:.2f}")
    put("probes", str(len(probes)))
    put("trials", str(own.size))
    put("genuine", str(int(own.sum())))
    put("impostor", str(int((~own).sum())))
    put("refused", str(refused))
    put("accepted", str(accepted))
    put("eer", f"{eer:.4f}")
    text = choices(fold, folds, config, model["selection"],
                   tried_networks(results, args.run, fold["repeat"], fold["fold"]))
    named = {k: (re.sub(r"(?<=\d)\.(?=\d)", "{,}", v), v) for k, v in text.items()}
    lines = ["% GENERATED by software/nn/scripts/analysis/thesis_authentication_example.py. Do not edit: re-run it.",
             f"% {args.run}, repeat {fold['repeat']}, fold {fold['fold']}; read with \\tn{{aex.<key>}} and \\tn{{cex.<key>}}."]
    for key, (pt, en) in ({f"aex.{k}": v for k, v in ex.items()} | named).items():
        lines += [f"\\expandafter\\def\\csname tn@{key}\\endcsname{{{pt}}}%",
                  f"\\expandafter\\def\\csname tnen@{key}\\endcsname{{{en}}}%"]
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    _dm.record("authentication_example")
    print(f"[authentication-example] EER {eer:.6f} = the recorded one; {len(ex) + len(named)} keys -> {args.out}")


if __name__ == "__main__":
    main()
