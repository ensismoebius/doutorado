#!/usr/bin/env python3
"""22_thesis_short_vectors.py -- does the paraconsistent score prefer very short vectors?

The question. PCA has three candidates, k = 8, 16 and 32 values: the sizes of the autoencoders' code layer. A smaller PCA
often gets a better (lower) D_penalized. Before reading that as "it separates the speakers better", one has to know what the
score does with the length of the vector: alpha and beta are plain averages over the features, so a feature that separates
the speakers less than the average of the others worsens the score, also when it carries information the others do not have.

Three pieces of evidence, each a table of ch. 4 (sec:vetoresCurtos):

    by hand      two speakers, two features: the second one ends every confusion between them, and the score gets worse
    simulation   12 speakers; the extra features (a) carry a weaker signal, (b) carry none. Score and EER by length
    real data    PCA with k = 2 ... 32 on the five signals: D_penalized inside each of the 15 folds (training speakers), and the
                 EER of the DSNN of Fase 01 with its fixed configuration, where only k changes (3 repetitions, speakers never
                 seen in training). k is not chosen by this EER: the rule of equal sizes is older than this test

Criterion for the real data, written on 2026-12-29 before any of these EERs was read. "The score prefers very short vectors
also when longer ones authenticate better" is REFUTED if one of these happens:

    1. on the BIOMEX-DB voice, the only signal where a smaller PCA would take folds, mean EER(k = 3) <= mean EER(k = 8)
    2. on 3 or more of the 5 signals, the best k below 8 has a mean EER lower than that of k = 8, or less than 0.01 above it

Result (2026-12-29): not refuted. The score takes fewer than 8 values in 55 of the 75 folds; the EER gets clearly worse on two signals,
hardly changes on two, and on the Coretto voice the score itself prefers 8.

Writes, in documentation/00-thesis/monography/tables: short_vectors_real.csv (read by images/generate_short_vectors_figures.py),
short_vectors_simulation.csv, short_vectors_summary.csv.
Runs go to results/thesis/pca_sizes; a finished one is not repeated.

# command-center: label="Mostrar o que a pontuação faz com vetores curtos" after="pfae" cost="segundos (com run, algumas horas)"

Usage, from software/nn: ~/.venv/bin/python scripts/pipeline/thesis/22_thesis_short_vectors.py            the tables
                         ~/.venv/bin/python scripts/pipeline/thesis/22_thesis_short_vectors.py --run --jobs 4  what is missing, then the tables
"""
import argparse
import collections
import concurrent.futures
import csv
import importlib.util
import json
import math
import pathlib
import statistics
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[2]
PROFILES = NN / "src/experiments/thesis/profiles"
RESULTS = NN / "results/thesis/pca_sizes"
TABLES = NN.parents[1] / "documentation/00-thesis/monography/tables"
BINARY = NN / "out/build/max-performance/src/experiments/thesis/thesis"
sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
_SV_SIZE = _PARAMS.get("report.short_vectors.sizes")
SIZES = tuple(_SV_SIZE)
OFFERED = tuple(_PARAMS.get("experiment.pca.components"))  # PCA_K of 00_thesis_generate_profiles.py
REPETITIONS = _PARAMS.get("experiment.seed.repeats")
PENALTY = 2 - math.sqrt(2)  # kContradictionPenalty, ThesisParaconsistent.hpp
CLOSE = 0.01  # criterion 2
# signal: (base, name in the tables, ranking profile of pfae, profile whose data and training the EER uses)
SIGNALS = {
    ("coretto2017", "voice"): ("Pressel Coretto", "Voz", "pfcl_voice_dep", "phase01/p01_dsnn_voice_dep_flat_std"),
    ("coretto2017", "eegpron"): ("Pressel Coretto", "EEG (fala pronunciada)", "pfcl_eegpron_dep", "phase01/p01_dsnn_eegpron_dep_flat_std"),
    ("coretto2017", "eegimag"): ("Pressel Coretto", "EEG (fala imaginada)", "pfcl_eegimag_dep", "phase01/p01_dsnn_eegimag_dep_flat_std"),
    ("biomex2021", "voice"): ("BIOMEX-DB", "Voz", "pfbxcl_voice_dep", "biomex/bx01_dsnn_voice_dep_flat_std"),
    ("biomex2021", "eegpron"): ("BIOMEX-DB", "EEG (fala pronunciada)", "pfbxcl_eegpron_dep", "biomex/bx01_dsnn_eegpron_dep_flat_std"),
}


def fail(message):
    sys.exit(f"[short-vectors] ERROR: {message}")


def load(name):
    spec = importlib.util.spec_from_file_location(name.lstrip("0123456789_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the score

def score(vectors, speakers):
    """(alpha, beta, D_penalized), as ThesisParaconsistent.cpp computes them: every feature scaled to [0, 1] over all recordings,
    alpha the least compact speaker, beta the overlap of the ranges, both averaged over the features."""
    x = np.asarray(vectors, float)
    low, span = x.min(0), np.ptp(x, axis=0)
    x = np.divide(x - low, span, out=np.zeros_like(x), where=span > 0)
    groups = [x[np.asarray(speakers) == s] for s in sorted(set(speakers))]
    n = min(map(len, groups))
    groups = [g[:n] for g in groups]
    alpha = min(float((1 - np.ptp(g, axis=0)).mean()) for g in groups)
    inside = sum(((a >= b.min(0)) & (a <= b.max(0))).sum() for a in groups for b in groups if a is not b)
    beta = float(inside) / (len(groups) * (len(groups) - 1) * n * x.shape[1])
    g1, g2 = alpha - beta, alpha + beta - 1
    return alpha, beta, math.hypot(g1 - 1, g2) + PENALTY * abs(g2)


def by_hand():
    """The example of the thesis: {"one"/"two": (alpha, beta, D)} with the first feature and with both, and the recordings."""
    a = [(0.0, 0.0), (0.2, 0.0), (0.2, 1.0), (0.5, 0.0)]
    b = [(0.5, 1.0), (0.8, 1.0), (0.8, 0.0), (1.0, 1.0)]
    who = ["A"] * 4 + ["B"] * 4
    both = np.array(a + b)
    return {"one": score(both[:, :1], who), "two": score(both, who), "A": a, "B": b}


def eer(distance_same, distance_other):
    """The error rate where false rejections and false acceptances meet."""
    same, other = np.sort(distance_same), np.sort(distance_other)
    rejected = 1 - np.arange(1, len(same) + 1) / len(same)
    accepted = np.searchsorted(other, same, side="right") / len(other)
    i = int(np.argmin(np.abs(rejected - accepted)))
    return float(rejected[i] + accepted[i]) / 2


SPEAKERS = _PARAMS.get("report.short_vectors.speakers")
RECORDINGS = _PARAMS.get("report.short_vectors.recordings")
ENROL = _PARAMS.get("report.short_vectors.enrol")
DRAWS = _PARAMS.get("report.short_vectors.draws")
USEFUL = _PARAMS.get("report.short_vectors.useful")
_SV_SEED = _PARAMS.get("report.short_vectors.seed")
_SV_SPREAD = _PARAMS.get("report.short_vectors.spread")
_SV_DECAY = _PARAMS.get("report.short_vectors.decay")


def simulate():
    """[(case, k, mean score, mean EER)]. Feature j of a recording = the speaker's value, spread s_j over the speakers, plus noise of
    spread 1. weaker: s_j = SPREAD exp(-j/DECAY), each feature a little less useful; none: s_j = SPREAD for the first USEFUL and 0
    after. A speaker is enrolled with the mean of ENROL recordings, and the others are compared by Euclidean distance."""
    rng = np.random.default_rng(_SV_SEED)
    j = np.arange(max(SIZES))
    spreads = {"weaker": _SV_SPREAD * np.exp(-j / _SV_DECAY), "none": np.where(j < USEFUL, _SV_SPREAD, 0.0)}
    who = np.repeat(np.arange(SPEAKERS), RECORDINGS)
    rows = []
    for case, spread in spreads.items():
        found = collections.defaultdict(list)
        for _ in range(DRAWS):
            centre = rng.normal(size=(SPEAKERS, 1, len(j))) * spread
            x = centre + rng.normal(size=(SPEAKERS, RECORDINGS, len(j)))
            for k in SIZES:
                y = x[:, :, :k]
                enrolled = y[:, :ENROL].mean(1)
                d = np.linalg.norm(y[:, ENROL:, None] - enrolled[None, None], axis=-1)
                own = np.eye(SPEAKERS, dtype=bool)[:, None, :].repeat(RECORDINGS - ENROL, 1)
                found[k].append((score(y.reshape(-1, k), who)[2], eer(d[own], d[~own])))
        rows += [(case, k, *(statistics.fmean(v) for v in zip(*found[k]))) for k in SIZES]
    return rows


# ---------------------------------------------------------------- the real data

def profiles():
    """{(kind, signal, k or None): profile}: "rank" ranks the eight sizes inside every fold, "eer" authenticates with one size."""
    made = {}
    for signal, (_, _, ranking, authentication) in SIGNALS.items():
        rank = json.loads((PROFILES / "pfae" / f"{ranking}.json").read_text(encoding="utf-8"))
        pca = next(c for c in rank["selection"]["extractor_candidates"] if c["feature_extraction"]["strategy"] == "pca")
        rank["selection"]["extractor_candidates"] = [dict(pca, feature_extraction={"strategy": "pca", "pca": {"n_components": k}}) for k in SIZES]
        made["rank", signal, None] = rank
        for k in SIZES:
            one = json.loads((PROFILES / f"{authentication}.json").read_text(encoding="utf-8"))
            one["feature_extraction"] = {"strategy": "pca", "pca": {"n_components": k}}
            made["eer", signal, k] = one
    for (kind, (base, name), k), p in made.items():
        p["experiment"]["run_tag"] = f"{kind}_{base}_{name}" + (f"_k{k}" if k else "")
        p["dataset"]["results_dir"] = str((RESULTS / kind).relative_to(NN))
        if p["experiment"]["repeats"] != REPETITIONS:
            fail(f"{p['experiment']['run_tag']}: {p['experiment']['repeats']} repetitions in its profile, the text says {REPETITIONS}.")
    return made


def summary_of(profile, repetition):
    return NN / profile["dataset"]["results_dir"] / f"e05_{profile['experiment']['run_tag']}_rep{repetition}_summary.json"


def run_missing(jobs):
    """Run what has no result yet, one thread each."""
    (RESULTS / "profiles").mkdir(parents=True, exist_ok=True)
    todo = []
    for p in profiles().values():
        path = RESULTS / "profiles" / f"{p['experiment']['run_tag']}.json"
        path.write_text(json.dumps(p, indent=2) + "\n", encoding="utf-8")
        (NN / p["dataset"]["results_dir"]).mkdir(exist_ok=True)
        todo += [(path, p, r) for r in range(REPETITIONS) if not summary_of(p, r).is_file()]
    print(f"[short-vectors] {len(todo)} runs to do", flush=True)

    def one(task):
        path, p, r = task
        done = subprocess.run([str(BINARY), "--config", str(path), "--repeat", str(r)], cwd=NN, capture_output=True, text=True, check=False)
        if done.returncode or not summary_of(p, r).is_file():
            return f"{path.stem} rep{r}: exit {done.returncode}: {(done.stderr or done.stdout)[-400:]}"
        print(f"[short-vectors] done {path.stem} rep{r}", flush=True)
        return None

    # A voice run keeps the 4 GB of its recordings in memory to the end, so voice goes one at a time.
    wrong = []
    for voice, workers in ((False, jobs), (True, 1)):
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            wrong += [w for w in pool.map(one, [t for t in todo if (t[1]["dataset"]["modality"] == "voice") == voice]) if w]
    if wrong:
        fail(f"{len(wrong)} of {len(todo)} runs failed:\n  " + "\n  ".join(wrong))


def read_real():
    """({signal: {k: [D of each fold]}}, {signal: {k: [EER of each repetition]}}), each summary checked against its profile."""
    choice = load("14_thesis_autoencoder_choice")
    ranks, errors = collections.defaultdict(dict), collections.defaultdict(lambda: collections.defaultdict(list))
    for (kind, signal, k), p in profiles().items():
        for r in range(REPETITIONS):
            path = summary_of(p, r)
            if not path.is_file():
                fail(f"{path} is missing; run this program with --run.")
            d = json.loads(path.read_text(encoding="utf-8"))
            if kind == "rank":
                offered = [c["feature_extraction"]["pca"]["n_components"] for c in d["config"]["selection"]["extractor_candidates"]]
                if tuple(offered) != SIZES:
                    fail(f"{path} ranked the sizes {offered}; run it again.")
                for fold, record in choice.ranked_folds(path):
                    ranks[signal][fold] = dict(zip(offered, (e["d_penalized"] for e in record["selection"]["extractors"]), strict=True))
            else:
                if d["config"]["feature_extraction"]["pca"]["n_components"] != k:
                    fail(f"{path} used another size than {k}; run it again.")
                (result,) = d["results"]
                errors[signal][k].append(result["mean_eer"])
    return ranks, errors


def against_the_rest(ranks):
    """{signal: folds where the best autoencoder beats the best PCA of the offered sizes / of all sizes, folds a PCA of all sizes
    would take from the extractor in use}."""
    choice = load("14_thesis_autoencoder_choice")
    autoencoders, others, _ = choice.ranked(NN)
    found = {}
    for signal, folds in ranks.items():
        if len(folds) != choice.UNITS // choice.FOLDS * choice.FOLDS or not set(folds) <= set(others):
            fail(f"{signal}: {len(folds)} folds, not those of phase pfae.")
        rows = []
        for fold, d in folds.items():
            recorded = [s for name, s in others[fold] if name.startswith("pca")]
            if any(abs(d[k] - s) > 1e-4 for k, s in zip(OFFERED, recorded, strict=True)):
                fail(f"{fold}: the scores of k = {OFFERED} are not those phase pfae recorded.")
            ae = min(s for _, s in autoencoders[fold])
            manual = min(s for name, s in others[fold] if name.startswith("handcrafted"))
            rows.append((ae < min(recorded), ae < min(d.values()), min(d.values()) < min(ae, manual)))
        found[signal] = tuple(sum(column) for column in zip(*rows))
    return found


def summary(folds, by_size):
    """(folds where the score takes fewer than 8 values, size with the lowest mean score, its EER, EER of k = 8, size with the lowest EER)."""
    d = {k: statistics.fmean(f[k] for f in folds.values()) for k in SIZES}
    e = {k: statistics.fmean(v) for k, v in by_size.items()}
    k = min(d, key=d.get)
    return sum(min(f, key=f.get) < 8 for f in folds.values()), k, f"{e[k]:.4f}", f"{e[8]:.4f}", min(e, key=e.get)


def by_repetition(folds, by_size):
    """(repetitions where the size with the lowest mean score has a higher EER than k = 8, repetitions where k = 16 has a lower one)."""
    k = summary(folds, by_size)[1]
    return sum(a > b for a, b in zip(by_size[k], by_size[8], strict=True)), sum(a < b for a, b in zip(by_size[16], by_size[8], strict=True))


def refuted(errors):
    """The criterion of the header: (1 holds, 2 holds, signals counted in 2)."""
    mean = {s: {k: statistics.fmean(v) for k, v in by.items()} for s, by in errors.items()}
    voice = mean["biomex2021", "voice"]
    close = [s for s, m in mean.items() if min(m[k] for k in SIZES if k < 8) < m[8] + CLOSE]
    return voice[3] <= voice[8], len(close) >= 3, close


def write(name, header, rows):
    with (TABLES / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"[short-vectors] {name}: {len(rows)} rows")


def main():
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run the missing results first")
    ap.add_argument("--jobs", type=int, default=1, help="EEG runs at the same time; voice always goes one by one")
    args = ap.parse_args()
    if args.run:
        run_missing(args.jobs)
    ranks, errors = read_real()
    columns = [f"k{k}" for k in SIZES]
    rows = []
    for signal, (base, name, _, _) in SIGNALS.items():
        rows.append([base, name, "D", *(f"{statistics.fmean(d[k] for d in ranks[signal].values()):.4f}" for k in SIZES)])
        rows.append([base, name, "EER", *(f"{statistics.fmean(errors[signal][k]):.4f}" for k in SIZES)])
    write("short_vectors_real.csv", ["base", "signal", "measure", *columns], rows)
    simulated = simulate()
    write("short_vectors_simulation.csv", ["case", "measure", *columns],
          [[case, m, *(f"{r[i]:.4f}" for r in simulated if r[0] == case)] for case in ("weaker", "none") for m, i in (("D", 2), ("EER", 3))])
    wins = against_the_rest(ranks)
    write("short_vectors_summary.csv",
          ["base", "signal", "folds_short", "k_score", "eer_score", "eer_8", "k_eer", "ae_wins_offered", "ae_wins_all", "folds_taken", "folds_offered_8",
           "repetitions_worse", "repetitions_16_better"],
          [[*SIGNALS[s][:2], *summary(ranks[s], errors[s]), *wins[s], sum(min(OFFERED, key=d.get) == 8 for d in ranks[s].values()),
            *by_repetition(ranks[s], errors[s])] for s in SIGNALS])
    print("[short-vectors] by hand:", {k: tuple(round(v, 4) for v in s) for k, s in by_hand().items() if k in ("one", "two")})
    first, second, close = refuted(errors)
    print(f"[short-vectors] criterion 1 (BIOMEX voice, k = 3 as good as 8): {first}; criterion 2 (3 or more signals): {second} {close}")
    print(f"[short-vectors] the claim is " + ("REFUTED" if first or second else "not refuted"))
    _dm.record("short_vectors")


if __name__ == "__main__":
    main()
