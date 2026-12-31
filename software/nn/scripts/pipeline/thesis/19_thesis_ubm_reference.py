#!/usr/bin/env python3
"""19_thesis_ubm_reference.py -- Classic GMM-UBM external voice reference (Reynolds et al., 2000).

Pre-registered rules (fixed before ubm_pilot.py; pilot results on separate random folds were known
before this official script was written, and NO rule was changed after seeing them):
  - Clean voice only, both bases (coretto, biomex), text modes dep and indep, 3 reps x 5 folds.
  - Fold membership, enrolment recording, and probes come ONLY from C++-dumped fold manifests
    (never re-implemented by shuffling in Python). Every recording read here has to be the one the
    C++ program has at that index (speaker, length and CRC-32 of the voice): --run refuses otherwise.
  - Before --run, --prove shows that the same folds, enrolments, probes and EER routine give the
    error of the thesis program: a cosine run with one handcrafted extractor, 30 folds per base,
    every EER equal to 1e-6. The profiles of that run come from --proof-profiles.
  - Front-end: 19 MFCCs + first deltas, 20 ms window / 10 ms hop (N=882, H=441, NFFT=1024 at
    44.1 kHz). Energy VAD (max_energy - 30 dB) is computed on the PRE-EMPHASISED signal (fixed
    rule, kept unchanged from the pilot).
  - Global mean/std scaling for conditioning is computed in float64 over ALL training frames of
    the fold (it cancels exactly in the LLR and only sets the initial variance and 0.01 floor).
  - Primary model: M = 256 diagonal Gaussians, 60,000 subsampled training frames (SeedMix seed),
    20 EM passes, MIN_WEIGHT_COUNT = 1e-3 (fixed rule), MAP adaptation of means with relevance r=16.
  - Described (not primary): M = 64, M = 512, and M = 256 without CMS (nocms).
  - Quiet-frame control (pre-registered): the QUIETEST 10% of frames of EACH recording (every
    recording has them; avoids the empty-cell problem of the 30 dB VAD on Coretto), evaluated with
    the same M = 256 model (both CMS and no-CMS). Caveat: quiet frames may still hold breath or
    reverberated speech, so a low EER does NOT prove "microphone/channel only"; an EER near 0.5
    does show that the quiet part alone does not identify speakers.
  - Tie-handling in EER: exact match to C++ statistics::eer_from_trials() — processes every tied
    score group together before checking FAR >= FRR, with linear interpolation at the crossing.
  - Modes, in the order 19_thesis_ubm_reference.sh calls them:
      1. --proof-profiles and --prove (above).
      2. --run: runs ONE base in memory and writes ubm_reference_<base>.csv (separate file per base
         so the second never erases the first).
      3. --compare: joins ubm_reference_coretto.csv + ubm_reference_biomex.csv with the baselines
         (DSNN, ANN, and cosine from perfold/pfbiomex summaries under --perfold-results and
         --pfbiomex-results), refuses wrong seed_rule or missing folds/base, runs the 12
         Holm-adjusted Nadeau-Bengio corrected-t tests, and writes ubm_reference_tests.csv +
         ubm_reference_report.json + the thesis table (--table).
  - Added on 2026-12-31, AFTER the results were seen, and reported as exploratory: the no-CMS variant against the
    three classifiers (12 tests, Holm), and its quiet-frame EER against chance, 0.5 (4 tests, Holm).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import sys
import zlib

import numpy as np
from scipy.fft import dct, rfft

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from thesis_cross_profile_significance import corrected_t, holm  # noqa: E402
from parameter_decisions import require_current_profiles  # noqa: E402  (its folder is put on the path by the module above)

sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
FS = 44100
FRAME_N = _PARAMS.get("experiment.gmm_ubm.frame_samples")
FRAME_H = _PARAMS.get("experiment.gmm_ubm.hop_samples")
NFFT = _PARAMS.get("experiment.gmm_ubm.nfft")
VAD_DB = _PARAMS.get("experiment.gmm_ubm.vad_db")
QUIET_FRACTION = _PARAMS.get("experiment.gmm_ubm.quiet_fraction")
SUBSAMPLE_FRAMES = _PARAMS.get("experiment.gmm_ubm.subsample_frames")
EM_ITERS = _PARAMS.get("experiment.gmm_ubm.em_iters")
RELEVANCE_R = _PARAMS.get("experiment.gmm_ubm.relevance_r")
VAR_FLOOR = _PARAMS.get("experiment.gmm_ubm.var_floor")
MIN_WEIGHT_COUNT = _PARAMS.get("experiment.gmm_ubm.min_weight_count")
MEL_FILTERS = _PARAMS.get("experiment.gmm_ubm.mel_filters")
MEL_FMIN_HZ = _PARAMS.get("experiment.gmm_ubm.f_min_hz")
MEL_FMAX_HZ = _PARAMS.get("experiment.gmm_ubm.f_max_hz")
PRE_EMPHASIS = _PARAMS.get("experiment.gmm_ubm.pre_emphasis")
MFCC_COEFFS = _PARAMS.get("experiment.gmm_ubm.mfcc_coeffs")
UBM_MIXTURES = _PARAMS.get("experiment.gmm_ubm.mixtures")
UBM_CHECK_MIXTURES = tuple(_PARAMS.get("experiment.gmm_ubm.check_mixtures"))
# The columns of the stored file carry these numbers in their names (ubm256_cms, ubm64_cms, ubm512_cms).
if (UBM_MIXTURES, *UBM_CHECK_MIXTURES) != (256, 64, 512):
    raise ValueError("experiment.gmm_ubm: other numbers of mixtures need other column names in the stored file, "
                     "in --compare and in thesis_build_text_numbers.py; change them together")
K_FOLDS = _PARAMS.get("experiment.folds.outer")
COSINE_VERIFY_TOL = 1e-6
# The extractor of the proof: any handcrafted one serves; this is the initial one of the fixed configuration.
PROOF_SOURCE = {"coretto": ("phase01/p01_cosine_voice_dep_flat_std.json", "perfold/pf01_cosine_voice_{}.json"),
                "biomex": ("biomex/bx01_cosine_voice_dep_flat_std.json", "pfbiomex/pfbx01_cosine_voice_{}.json")}

_FNV_OFFSET = 1469598103934665603
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


def seed_mix(values: list[int]) -> int:
    """Match nn::seed::mix_seed / fnv1a_64 (SeedMix.hpp) returning uint32."""
    h = _FNV_OFFSET
    for v in values:
        h ^= (int(v) & _MASK64)
        h = (h * _FNV_PRIME) & _MASK64
    return (h ^ (h >> 32)) & _MASK32


def mel(f_hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f_hz) / 700.0)


def mel_filterbank(n_mels: int = MEL_FILTERS, lo_hz: float = MEL_FMIN_HZ, hi_hz: float = MEL_FMAX_HZ) -> np.ndarray:
    edges = 700.0 * (10.0 ** (np.linspace(mel(lo_hz), mel(hi_hz), n_mels + 2) / 2595.0) - 1.0)
    freqs = np.arange(NFFT // 2 + 1) * FS / NFFT
    return np.array([
        np.clip(np.minimum((freqs - a) / (b - a), (c - freqs) / (c - b)), 0.0, None)
        for a, b, c in zip(edges, edges[1:], edges[2:])
    ], dtype=np.float64)


_BANK = mel_filterbank()
_WIN = np.hamming(FRAME_N).astype(np.float64)


def extract_mfcc_vad_quiet(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (features [T, 38] float32, speech_vad [T] bool, quiet_10pct [T] bool)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < FRAME_N:
        empty_b = np.empty((0,), dtype=bool)
        return np.empty((0, 2 * MFCC_COEFFS), dtype=np.float32), empty_b, empty_b
    x_pre = np.append(x[0], x[1:] - PRE_EMPHASIS * x[:-1])
    k = 1 + (len(x_pre) - FRAME_N) // FRAME_H
    frames = np.lib.stride_tricks.sliding_window_view(x_pre, FRAME_N)[::FRAME_H][:k]
    power = np.abs(rfft(frames * _WIN, NFFT)) ** 2
    energy_db = 10.0 * np.log10((frames ** 2).sum(axis=1) + 1e-12)
    vad = energy_db > (energy_db.max() - VAD_DB)
    n_quiet = max(1, int(math.ceil(k * QUIET_FRACTION)))
    quiet_idx = np.argsort(energy_db, kind="stable")[:n_quiet]
    quiet = np.zeros(k, dtype=bool)
    quiet[quiet_idx] = True
    cep = dct(np.log(power @ _BANK.T + 1e-10), norm="ortho", axis=1)[:, 1:1 + MFCC_COEFFS]
    padded = np.pad(cep, ((2, 2), (0, 0)), mode="edge")
    deltas = (2.0 * (padded[4:] - padded[:-4]) + (padded[3:-1] - padded[1:-3])) / 10.0
    feats = np.hstack([cep, deltas]).astype(np.float32)
    return feats, vad, quiet


def load_voice_mfcc(base: str, db_dir: pathlib.Path,
                    expected: list[dict]) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Load ONE base's clean voice waveforms, extract MFCC + VAD + quietest 10%, close DB.

    expected: "samples" of the C++ dump. Recording i has to be the one the thesis program has at index i."""
    if base == "coretto":
        db_path = db_dir / "database.sqlite"
        query = (
            "SELECT t.subject_id, a.samples FROM trial t "
            "JOIN modalities m ON m.id = t.modality_id "
            "JOIN audio_samples a ON a.trial_id = t.id "
            "WHERE m.name = 'Pronounced' ORDER BY t.subject_id, a.audio_row"
        )
    elif base == "biomex":
        db_path = db_dir / "biomex.sqlite"
        query = (
            "SELECT p.speaker_id, p.voice FROM pair p "
            "JOIN speaker s ON s.id = p.speaker_id "
            "WHERE s.excluded = 0 ORDER BY p.id"
        )
    else:
        raise ValueError(f"Unknown base: {base}")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    speakers: list[int] = []
    speech_list: list[np.ndarray] = []
    quiet_list: list[np.ndarray] = []
    try:
        for i, (sid, blob) in enumerate(con.execute(query)):
            wav = np.frombuffer(blob, dtype=np.float32)
            here = (int(sid), len(wav), zlib.crc32(blob))
            there = (tuple(expected[i][k] for k in ("subject_id", "voice_values", "voice_crc32"))
                     if i < len(expected) else None)
            if here != there:
                raise ValueError(f"{base}: recording {i} is (speaker, values, crc32) {here} here and {there} in the thesis "
                                 "program: the two do not read the same recordings in the same order")
            feats, vad, quiet = extract_mfcc_vad_quiet(wav)
            speakers.append(int(sid))
            speech_list.append(feats[vad])
            quiet_list.append(feats[quiet])
    finally:
        con.close()
    if len(speakers) != len(expected):
        raise ValueError(f"{base}: {len(speakers)} recordings here, {len(expected)} in the thesis program")
    return np.asarray(speakers, dtype=np.int64), speech_list, quiet_list


def compute_eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Exact match to C++ statistics::eer_from_trials (eer_scorer.cpp:82–147).

    Processes every tied score group together before checking FAR >= FRR, and linearly
    interpolates between the previous and current operating points at the crossing.
    """
    g = np.asarray(genuine, dtype=np.float64)
    im = np.asarray(impostor, dtype=np.float64)
    if len(g) == 0 or len(im) == 0:
        raise ValueError("Empty genuine or impostor score array")
    trials = [(float(s), True) for s in g] + [(float(s), False) for s in im]
    trials.sort(key=lambda t: t[0], reverse=True)
    n_gen, n_imp = len(g), len(im)
    fa = 0
    fr = n_gen
    prev_far, prev_frr = 0.0, 1.0
    i = 0
    n = len(trials)
    while i < n:
        thr = trials[i][0]
        while i < n and trials[i][0] == thr:
            if trials[i][1]:
                fr -= 1
            else:
                fa += 1
            i += 1
        far = fa / n_imp
        frr = fr / n_gen
        if far >= frr:
            d_far = far - prev_far
            d_frr = prev_frr - frr
            denom = d_far + d_frr
            if denom > 0.0:
                return float(prev_far + d_far * (prev_frr - prev_far) / denom)
            return float(0.5 * (far + frr))
        prev_far, prev_frr = far, frr
    raise RuntimeError("EER sweep ended without crossing")


def _log_gauss_diag(X: np.ndarray, mu: np.ndarray, var: np.ndarray, weights: np.ndarray) -> np.ndarray:
    inv_v = 1.0 / var
    const = np.log(weights) - 0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)
    quad = (X * X) @ inv_v.T - 2.0 * X @ (mu * inv_v).T + np.sum(mu * mu * inv_v, axis=1)
    return const - 0.5 * quad


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def fit_diag_gmm_em(
    X_all: np.ndarray,
    n_components: int,
    seed: int,
    n_iter: int = EM_ITERS,
    subsample: int = SUBSAMPLE_FRAMES,
    var_floor: float = VAR_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit diagonal GMM-UBM with float64 global scaling over ALL training frames."""
    X64 = np.asarray(X_all, dtype=np.float64)
    gm = X64.mean(axis=0)
    gs = np.maximum(X64.std(axis=0), 1e-8)
    rng = np.random.default_rng(seed)
    if len(X64) > subsample:
        idx = rng.choice(len(X64), size=subsample, replace=False)
        D = (X64[idx] - gm) / gs
    else:
        D = (X64 - gm) / gs
    init_idx = rng.choice(len(D), size=n_components, replace=False)
    mu = D[init_idx].copy()
    var = np.ones_like(mu, dtype=np.float64)
    weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)
    prev_ll: float | None = None
    last_gain = 0.0
    for _ in range(n_iter):
        log_p = _log_gauss_diag(D, mu, var, weights)
        lse = _logsumexp(log_p, axis=1)
        resp = np.exp(log_p - lse[:, None])
        nk = np.maximum(resp.sum(axis=0), MIN_WEIGHT_COUNT)
        mu = (resp.T @ D) / nk[:, None]
        var = np.maximum((resp.T @ (D * D)) / nk[:, None] - mu * mu, var_floor)
        weights = nk / nk.sum()
        cur_ll = float(lse.mean())
        if prev_ll is not None:
            last_gain = cur_ll - prev_ll
        prev_ll = cur_ll
    return gm, gs, mu, var, weights, last_gain


def map_adapt_and_score(
    frames_by_rec: list[np.ndarray],
    train_idx: list[int],
    enrol_idx: dict[int, int],
    probe_idx: list[int],
    probe_speakers: list[int],
    n_components: int,
    seed: int,
    relevance: float = RELEVANCE_R,
    cms: bool = True,
) -> tuple[float, float]:
    def _prep(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        return (x - x.mean(axis=0)) if cms else x

    train_frames = [_prep(frames_by_rec[i]) for i in train_idx if len(frames_by_rec[i]) > 0]
    pool = np.concatenate(train_frames, axis=0)
    gm, gs, mu, var, weights, last_gain = fit_diag_gmm_em(pool, n_components, seed)

    sp_order = sorted(enrol_idx)
    adapted_mu: list[np.ndarray] = []
    for sp in sp_order:
        x = (_prep(frames_by_rec[enrol_idx[sp]]).astype(np.float64) - gm) / gs
        log_p = _log_gauss_diag(x, mu, var, weights)
        lse = _logsumexp(log_p, axis=1)
        resp = np.exp(log_p - lse[:, None])
        nk = resp.sum(axis=0)
        ek = (resp.T @ x) / np.maximum(nk, 1e-6)[:, None]
        alpha = (nk / (nk + relevance))[:, None]
        adapted_mu.append(alpha * ek + (1.0 - alpha) * mu)

    genuine, impostor = [], []
    for p_rec, p_sp in zip(probe_idx, probe_speakers):
        x = (_prep(frames_by_rec[p_rec]).astype(np.float64) - gm) / gs
        ubm_ll = float(_logsumexp(_log_gauss_diag(x, mu, var, weights), axis=1).mean())
        for sp, m_sp in zip(sp_order, adapted_mu):
            sp_ll = float(_logsumexp(_log_gauss_diag(x, m_sp, var, weights), axis=1).mean())
            llr = sp_ll - ubm_ll
            (genuine if sp == p_sp else impostor).append(llr)
    return compute_eer(np.asarray(genuine), np.asarray(impostor)), last_gain


def cosine_eer(
    vecs: np.ndarray,
    train_idx: list[int],
    enrol_idx: dict[int, int],
    probe_idx: list[int],
    probe_speakers: list[int],
) -> float:
    mu = vecs[train_idx].mean(axis=0)
    sd = np.maximum(vecs[train_idx].std(axis=0), 1e-12)
    z = (vecs - mu) / sd
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    sp_order = sorted(enrol_idx)
    genuine, impostor = [], []
    for p_rec, p_sp in zip(probe_idx, probe_speakers):
        vp = z[p_rec]
        for sp in sp_order:
            s = float(np.dot(z[enrol_idx[sp]], vp))
            (genuine if sp == p_sp else impostor).append(s)
    return compute_eer(np.asarray(genuine), np.asarray(impostor))


def verify_fold_cosine_eer(
    vecs: np.ndarray,
    train_idx: list[int],
    enrol_idx: dict[int, int],
    probe_idx: list[int],
    probe_speakers: list[int],
    expected_eer: float,
    label: str,
    tol: float = COSINE_VERIFY_TOL,
) -> float:
    got = cosine_eer(vecs, train_idx, enrol_idx, probe_idx, probe_speakers)
    if abs(got - expected_eer) > tol:
        raise ValueError(
            f"{label}: dumped-fold cosine EER {got:.6f} != stored thesis EER {expected_eer:.6f} "
            f"(diff {abs(got - expected_eer):.6g} > {tol}); folds do not match thesis!"
        )
    return got


def compare_ubm_vs_baselines(
    ubm_scores: dict[tuple[str, str, int, int], float],
    baseline_scores: dict[tuple[str, str, str, int, int], float],
) -> list[dict]:
    """Run the 12 Holm-adjusted Nadeau-Bengio corrected-t tests: UBM primary minus {dsnn, ann, cosine}."""
    rows = []
    pvals: dict[str, float] = {}
    for base in ("coretto", "biomex"):
        for text in ("dep", "indep"):
            keys = sorted(k for k in ubm_scores if k[0] == base and k[1] == text)
            if len(keys) != 15:
                raise ValueError(f"Expected 15 (rep, fold) pairs for {base}/{text}, got {len(keys)}")
            for clf in ("dsnn", "ann", "cosine"):
                b_vals = []
                for k in keys:
                    bk = (base, text, clf, k[2], k[3])
                    if bk not in baseline_scores:
                        raise ValueError(f"Missing baseline score for {bk}")
                    b_vals.append(baseline_scores[bk])
                u = np.asarray([ubm_scores[k] for k in keys], dtype=float)
                b = np.asarray(b_vals, dtype=float)
                p, note = corrected_t(u, b, K_FOLDS)
                tag = f"{base}:{text}:{clf}"
                pvals[tag] = 1.0 if p is None else p
                rows.append({
                    "key": tag,
                    "base": base,
                    "text": text,
                    "baseline": clf,
                    "ubm_mean": float(u.mean()),
                    "baseline_mean": float(b.mean()),
                    "delta": float(np.mean(u - b)),
                    "p_value": p,
                    "note": note,
                })
    adj = holm(pvals)
    for r in rows:
        r["p_holm"] = adj[r["key"]]
    return rows


def load_baselines_from_summaries(
    perfold_dir: pathlib.Path,
    pfbiomex_dir: pathlib.Path,
    expected_folds: set[tuple[str, str, int, int]] | None = None,
) -> dict[tuple[str, str, str, int, int], float]:
    """Read dsnn, ann, cosine voice EERs directly from perfold/pfbiomex summaries (no hand-made JSON)."""
    out: dict[tuple[str, str, str, int, int], float] = {}
    specs = (
        ("coretto", "pf01", perfold_dir),
        ("biomex", "pfbx01", pfbiomex_dir),
    )
    for base, prefix, rdir in specs:
        for clf in ("dsnn", "ann", "cosine"):
            for text in ("dep", "indep"):
                for rep in (0, 1, 2):
                    sp = rdir / f"e05_e05_{prefix}_{clf}_voice_{text}_rep{rep}_summary.json"
                    mc = rdir / f"e05_e05_{prefix}_{clf}_voice_{text}_rep{rep}_metrics.csv"
                    if not sp.is_file() or not mc.is_file():
                        raise FileNotFoundError(f"Missing baseline summary/metrics: {sp} / {mc}")
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    sr = data.get("config", {}).get("experiment", {}).get("seed_rule")
                    if sr != "mixed-v2":
                        raise ValueError(f"{sp}: seed_rule must be 'mixed-v2', got {sr!r}")
                    require_current_profiles([sp])
                    with mc.open(newline="", encoding="utf-8") as fh:
                        frows = {int(r["fold"]): float(r["eer"]) for r in csv.DictReader(fh)}
                    if set(frows) != {0, 1, 2, 3, 4}:
                        raise ValueError(f"{mc}: expected folds 0..4, got {sorted(frows)}")
                    for f, eer in frows.items():
                        if expected_folds is not None and (base, text, rep, f) not in expected_folds:
                            raise ValueError(f"Baseline fold ({base}, {text}, rep{rep}, fold{f}) not in UBM CSVs")
                        out[(base, text, clf, rep, f)] = eer
    return out


CHANCE = 0.5  # the EER of a system that decides at random
BASE_LABEL = {"coretto": "Pressel Coretto", "biomex": "BIOMEX-DB"}
TEXT_LABEL = {"dep": "vistos", "indep": "não vistos"}


def quiet_vs_chance(quiet: dict[tuple[str, str], list[float]]) -> list[dict]:
    """Exploratory: is the EER of the quiet frames different from chance (0.5)? One corrected t per base and text mode, Holm."""
    rows = []
    for (base, text), eers in quiet.items():
        u = np.asarray(eers, dtype=float)
        p, note = corrected_t(u, np.full_like(u, CHANCE), K_FOLDS)
        rows.append({"key": f"{base}:{text}", "base": base, "text": text, "mean": float(u.mean()), "p_value": p, "note": note})
    adj = holm({r["key"]: 1.0 if r["p_value"] is None else r["p_value"] for r in rows})
    for r in rows:
        r["p_holm"] = adj[r["key"]]
    return rows


def write_thesis_table(path: pathlib.Path, tests: list[dict]) -> None:
    """One row per base and text mode: the EER of the UBM (primary, no CMS) and of the three classifiers."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["base", "stimuli", "ubm", "ubm_nocms", "dsnn", "ann", "cosine"])
        for base in BASE_LABEL:
            for text in TEXT_LABEL:
                of = {t["baseline"]: t for t in tests if (t["base"], t["text"]) == (base, text)}
                one = of["dsnn"]
                w.writerow([BASE_LABEL[base], TEXT_LABEL[text], f"{one['ubm_mean']:.4f}", f"{one['ubm256_nocms_mean']:.4f}",
                            *(f"{of[c]['baseline_mean']:.4f}" for c in ("dsnn", "ann", "cosine"))])


def run_compare(
    coretto_csv: pathlib.Path,
    biomex_csv: pathlib.Path,
    out_csv: pathlib.Path,
    out_json: pathlib.Path,
    perfold_results: pathlib.Path,
    pfbiomex_results: pathlib.Path,
    table: pathlib.Path,
) -> list[dict]:
    """Join both per-base UBM CSVs with perfold/pfbiomex summaries and run all 12 tests."""
    for p in (coretto_csv, biomex_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input: {p}")
    ubm_scores: dict[tuple[str, str, int, int], float] = {}
    nocms_scores: dict[tuple[str, str, int, int], float] = {}
    nocms_means: dict[tuple[str, str], list[float]] = {}
    quiet_means: dict[tuple[str, str], list[float]] = {}
    for base, path in (("coretto", coretto_csv), ("biomex", biomex_csv)):
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"{path}: empty UBM CSV")
        for r in rows:
            if r.get("seed_rule") != "mixed-v2":
                raise ValueError(f"{path}: seed_rule must be 'mixed-v2', got {r.get('seed_rule')!r}")
            key = (base, r["text"], int(r["repeat"]), int(r["fold"]))
            ubm_scores[key] = float(r["ubm256_cms"])
            nocms_scores[key] = float(r["ubm256_nocms"])
            nocms_means.setdefault((base, r["text"]), []).append(float(r["ubm256_nocms"]))
            quiet_means.setdefault((base, r["text"]), []).append(float(r["ubm256_quiet_nocms"]))
    baseline_scores = load_baselines_from_summaries(perfold_results, pfbiomex_results, set(ubm_scores))
    tests = compare_ubm_vs_baselines(ubm_scores, baseline_scores)
    for t in tests:
        bt = (t["base"], t["text"])
        t["ubm256_nocms_mean"] = float(np.mean(nocms_means[bt]))
        t["ubm256_quiet_nocms_mean"] = float(np.mean(quiet_means[bt]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tests[0].keys()))
        w.writeheader()
        w.writerows(tests)
    write_thesis_table(table, tests)
    exploratory = {"nocms_tests": compare_ubm_vs_baselines(nocms_scores, baseline_scores), "quiet_nocms_vs_chance": quiet_vs_chance(quiet_means)}
    out_json.write_text(json.dumps({"tests": tests, "exploratory": exploratory, "seed_rule": "mixed-v2"}, indent=2) + "\n", encoding="utf-8")
    print(f"[19_ubm] wrote {len(tests)} Holm-adjusted tests -> {out_csv}")
    return tests


def _load_features(path: pathlib.Path) -> tuple[np.ndarray, list[int]]:
    """(vectors, speaker of each row) of a thesis_features CSV."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if [int(r["sample"]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: the rows are not the samples 0, 1, 2, ...")
    fcols = sorted((k for k in rows[0] if k.startswith("f") and k[1:].isdigit()), key=lambda k: int(k[1:]))
    return (np.asarray([[float(r[k]) for k in fcols] for r in rows], dtype=np.float64),
            [int(r["subject_id"]) for r in rows])


def write_proof_profiles(out_dir: pathlib.Path) -> None:
    """proof_<base>_features.json (for thesis_features) and proof_<base>_<text>.json (for thesis): the cosine
    runs of the thesis with ONE handcrafted extractor, writing into out_dir."""
    profiles = NN / "src/experiments/thesis/profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    for base, (fixed, per_fold) in PROOF_SOURCE.items():
        features = json.loads((profiles / fixed).read_text(encoding="utf-8"))
        features["experiment"]["run_tag"] = f"proof_{base}"
        todo = {f"proof_{base}_features": features}
        for text in ("dep", "indep"):
            run = json.loads((profiles / per_fold.format(text)).read_text(encoding="utf-8"))
            run["experiment"]["run_tag"] = f"proof_{base}_{text}"
            run["dataset"]["results_dir"] = str(out_dir)
            run["selection"]["extractor_candidates"] = [{"feature_extraction": features["feature_extraction"]}]
            todo[f"proof_{base}_{text}"] = run
        for name, profile in todo.items():
            (out_dir / f"{name}.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")


def prove(base: str, folds_json: pathlib.Path, features_csv: pathlib.Path, results_dir: pathlib.Path) -> int:
    """Every fold's cosine EER, from the dumped folds and the exported vectors, equals the thesis program's."""
    spec = json.loads(folds_json.read_text(encoding="utf-8"))
    vecs, speakers = _load_features(features_csv)
    if speakers != [s["subject_id"] for s in spec["samples"]]:
        raise ValueError(f"{features_csv} and {folds_json} do not have the same speakers in the same order")
    want: dict[tuple[str, int, int], float] = {}
    for text in ("dep", "indep"):
        for rep in range(3):
            found = list(results_dir.glob(f"*proof_{base}_{text}_rep{rep}_summary.json"))
            if len(found) != 1:
                raise FileNotFoundError(f"{results_dir}: expected one summary of proof_{base}_{text}_rep{rep}, found {len(found)}")
            data = json.loads(found[0].read_text(encoding="utf-8"))
            if data["config"]["experiment"]["seed_rule"] != spec["seed_rule"]:
                raise ValueError(f"{found[0]}: seed_rule is not the one of {folds_json}")
            metrics = found[0].with_name(found[0].name.replace("_summary.json", "_metrics.csv"))
            with metrics.open(newline="", encoding="utf-8") as fh:  # 6 decimals, hence the 1e-6
                for row in csv.DictReader(fh):
                    want[text, rep, int(row["fold"])] = float(row["eer"])
    have = {(e["text"], int(e["repeat"]), int(e["fold"])): e for e in spec["folds"]}
    if set(have) != set(want) or len(have) != 30:
        raise ValueError(f"{base}: {len(have)} dumped folds and {len(want)} folds of the thesis program; expected the same 30")
    worst = 0.0
    for key, e in sorted(have.items()):
        probes = [int(i) for i in e["probe_idx"]]
        got = verify_fold_cosine_eer(vecs, [int(i) for i in e["train_idx"]], {int(k): int(v) for k, v in e["enrol_idx"].items()},
                                     probes, [speakers[i] for i in probes], want[key], f"{base}/{key}")
        worst = max(worst, abs(got - want[key]))
    print(f"[19_ubm] {base}: cosine EER of {len(have)} folds equal to the thesis program (largest difference {worst:.1e}; "
          f"mean EER {np.mean(list(want.values())):.4f})")
    return len(have)


def run_single_base(
    base: str,
    db_dir: pathlib.Path,
    folds_json: pathlib.Path,
    out_csv: pathlib.Path,
) -> list[dict]:
    spec = json.loads(folds_json.read_text(encoding="utf-8"))
    if spec.get("seed_rule") != "mixed-v2":
        raise ValueError(f"{folds_json}: seed_rule must be 'mixed-v2', got {spec.get('seed_rule')!r}")
    speakers, speech_list, quiet_list = load_voice_mfcc(base, db_dir, spec["samples"])
    out_rows = []
    for entry in spec["folds"]:
        text = entry["text"]
        rep = int(entry["repeat"])
        fold = int(entry["fold"])
        tr = [int(i) for i in entry["train_idx"]]
        en = {int(k): int(v) for k, v in entry["enrol_idx"].items()}
        pr = [int(i) for i in entry["probe_idx"]]
        pr_sp = [int(speakers[i]) for i in pr]
        if set(pr_sp) != set(en):  # the scorer of the thesis refuses it too: that speaker has no genuine trial
            raise ValueError(f"{base}/{text}/rep{rep}/fold{fold}: a test speaker has an enrolment and no other recording")
        sd = seed_mix([int(entry["seed"]), rep, fold])
        e256, gain = map_adapt_and_score(speech_list, tr, en, pr, pr_sp, UBM_MIXTURES, sd, cms=True)
        e64, _ = map_adapt_and_score(speech_list, tr, en, pr, pr_sp, UBM_CHECK_MIXTURES[0], sd, cms=True)
        e512, _ = map_adapt_and_score(speech_list, tr, en, pr, pr_sp, UBM_CHECK_MIXTURES[1], sd, cms=True)
        e_nocms, _ = map_adapt_and_score(speech_list, tr, en, pr, pr_sp, UBM_MIXTURES, sd, cms=False)
        e_q_cms, _ = map_adapt_and_score(quiet_list, tr, en, pr, pr_sp, UBM_MIXTURES, sd, cms=True)
        e_q_nocms, _ = map_adapt_and_score(quiet_list, tr, en, pr, pr_sp, UBM_MIXTURES, sd, cms=False)
        out_rows.append({
            "base": base, "text": text, "repeat": rep, "fold": fold, "seed_rule": "mixed-v2",
            "ubm256_cms": f"{e256:.6f}", "ubm64_cms": f"{e64:.6f}",
            "ubm512_cms": f"{e512:.6f}", "ubm256_nocms": f"{e_nocms:.6f}",
            "ubm256_quiet_cms": f"{e_q_cms:.6f}", "ubm256_quiet_nocms": f"{e_q_nocms:.6f}",
            "last_em_gain": f"{gain:.3e}",
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[19_ubm] wrote {len(out_rows)} fold rows -> {out_csv}")
    return out_rows


def self_test() -> int:
    # 1. SeedMix parity
    s1 = seed_mix([42, 0, 1])
    assert s1 == seed_mix([42, 0, 1]) and s1 != seed_mix([42, 0, 2])
    # 2. EM parity vs scikit-learn
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-2.0, 0.6, (400, 6)), rng.normal(2.0, 0.8, (400, 6))])
    gm, gs, mu, var, w, _ = fit_diag_gmm_em(X, 2, 123, n_iter=40, subsample=1000, var_floor=1e-4)
    Xs = (X - gm) / gs
    sk = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=1e-4, max_iter=100, random_state=123).fit(Xs)
    ll_ours = float(_logsumexp(_log_gauss_diag(Xs, mu, var, w), axis=1).mean())
    ll_sk = float(sk.score(Xs))
    assert abs(ll_ours - ll_sk) < 0.05
    # 3. Tie-symmetric EER (identical to C++ eer_from_trials)
    assert compute_eer(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert compute_eer(np.array([1.0, 2.0]), np.array([-1.0, -2.0])) == 0.0
    assert compute_eer(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])) == 0.5
    # 4. MFCC + VAD + quietest 10%
    sig = np.zeros(FS, dtype=np.float32)
    t = np.arange(FS // 2) / FS
    sig[FS // 4 : 3 * FS // 4] = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    feats, vad, quiet = extract_mfcc_vad_quiet(sig)
    assert feats.shape[1] == 2 * MFCC_COEFFS and vad.any() and quiet.any()
    # 5. Mandatory cosine verification refuses mismatch
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    try:
        verify_fold_cosine_eer(vecs, [0, 1], {10: 0, 11: 1}, [2, 3], [10, 11], 0.99, "bad")
        raise AssertionError("must refuse cosine mismatch")
    except ValueError:
        pass
    print(f"[19_ubm] self-test passed (EM ll ours={ll_ours:.4f} sklearn={ll_sk:.4f}, ties=0.5, seed_mix={s1})")
    return 0


def main(argv=None) -> int:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--proof-profiles", type=pathlib.Path, metavar="DIR", help="Write the profiles of the proof into DIR.")
    mode.add_argument("--prove", action="store_true", help="Compare ONE base's cosine EERs with the thesis program's.")
    mode.add_argument("--run", action="store_true", help="Run ONE base (one waveform load in memory).")
    mode.add_argument("--compare", action="store_true", help="Join both bases with baselines and run 12 tests.")
    ap.add_argument("--base", choices=("coretto", "biomex"))
    ap.add_argument("--db-dir", type=pathlib.Path, default=pathlib.Path.home() / "Documentos/academico/UNESP/doutorado/databases")
    ap.add_argument("--folds-json", type=pathlib.Path)
    ap.add_argument("--features-csv", type=pathlib.Path)
    ap.add_argument("--proof-results", type=pathlib.Path)
    ap.add_argument("--out-csv", type=pathlib.Path)
    ap.add_argument("--coretto-csv", type=pathlib.Path)
    ap.add_argument("--biomex-csv", type=pathlib.Path)
    ap.add_argument("--perfold-results", type=pathlib.Path)
    ap.add_argument("--pfbiomex-results", type=pathlib.Path)
    ap.add_argument("--out-json", type=pathlib.Path)
    ap.add_argument("--table", type=pathlib.Path, default=NN / "../../documentation/00-thesis/monography/tables/ubm_reference.csv")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.proof_profiles:
        write_proof_profiles(args.proof_profiles)
        return 0
    if args.prove:
        if not (args.base and args.folds_json and args.features_csv and args.proof_results):
            ap.error("--prove requires --base, --folds-json, --features-csv, and --proof-results")
        prove(args.base, args.folds_json, args.features_csv, args.proof_results)
        return 0
    if args.run:
        if not (args.base and args.folds_json):
            ap.error("--run requires --base and --folds-json")
        out = args.out_csv or (NN / f"results/thesis/ubm_reference/ubm_reference_{args.base}.csv")
        run_single_base(args.base, args.db_dir, args.folds_json, out)
        return 0
    if not (args.coretto_csv and args.biomex_csv and args.perfold_results and args.pfbiomex_results):
        ap.error("--compare requires --coretto-csv, --biomex-csv, --perfold-results, and --pfbiomex-results")
    out_csv = args.out_csv or (NN / "results/thesis/ubm_reference/ubm_reference_tests.csv")
    out_json = args.out_json or (NN / "results/thesis/ubm_reference/ubm_reference_report.json")
    run_compare(args.coretto_csv, args.biomex_csv, out_csv, out_json,
                perfold_results=args.perfold_results, pfbiomex_results=args.pfbiomex_results, table=args.table)
    _dm.record("ubm_reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
