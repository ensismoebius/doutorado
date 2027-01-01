#!/usr/bin/env python3
"""Measure the effect of `kLogEnergyFloor` on Category-2 cepstral coefficients (ch. 2, L621).

WHY. Chapter 2 claimed that adding `kLogEnergyFloor` (1e-10) inside the natural logarithm
changes the cepstral coefficients by at most "5 partes em 100 mil" on the thesis recordings.
No script in the repository produced that number.

WHAT. For both thesis databases — Coretto (`database.sqlite`) and BIOMEX-DB (`biomex.sqlite`,
excluding volunteers with `speaker.excluded != 0`) — extracts Category-2 group energies using
the exact pipeline of `ThesisHandcraftedFeatures.cpp` (audio pre-emphasis y[n] = x[n] - alpha*x[n-1]
for voice only, zero-padding to the next power of two, periodic DTWPT in frequency order,
Bark/Mel/LFCC grouping via `thesis_build_text_numbers.scale_bins`, natural log, unnormalised
DCT-II) across every wavelet and scale in the Phase 00 Category-2 profiles.

Compares:
  - C_floor = DCT-II(ln(E + kLogEnergyFloor))
  - C_raw   = DCT-II(ln(E))          (when every group has E > 0; zero-energy groups counted)

STATISTICS REPORTED (the two honest measures; see note below):
  - max_abs_diff:          max |C_floor[k] - C_raw[k]|
  - max_rel_to_max_coeff:  max |C_floor[k] - C_raw[k]| / max_j |C_raw[j]|
  - zero_energy_groups:    total count of groups with E == 0.0 (never silently skipped)

Why `|dC_k| / |C_k|` is omitted: an individual cepstral coefficient can be arbitrarily close to
zero for reasons unrelated to the logarithm floor, which makes any tiny perturbation look large
as a fraction of `|C_k|` and does not measure the effect of the floor on the vector.

UPPER BOUND CHECK. For every recording with all E_g > 0, asserts:
    max_k |C_floor[k] - C_raw[k]| <= sum_g ln(1 + floor / E_g) + 1e-12.

The packet transform is the one of the C++ (wavelets::malat): circular indexing, 2^-L of the padded length per sub-band.
In PyWavelets this is mode="periodization" on the signal rotated by half the filter minus one; the other mode, "periodic",
repeats coefficients at the borders, which for a long filter multiplies the energy of a nearly empty sub-band by ten.
test_log_floor_effect.py compares the energies with the C++ algorithm. `scale_bins` comes from `thesis_build_text_numbers.py`.

Usage (from software/nn):
    ~/.venv/bin/python scripts/analysis/thesis_log_floor_effect.py \\
        --db "$HOME/Documentos/academico/UNESP/doutorado/databases/database.sqlite" \\
        --biomex "$HOME/Documentos/academico/UNESP/doutorado/databases/biomex.sqlite" \\
        --profiles src/experiments/thesis/profiles/phase00 \\
        --out results/thesis/log_floor_effect.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import sqlite3
import sys
import time

import numpy as np
import pywt

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[1]
for p in (HERE, HERE.parent / "lib", HERE.parent / "pipeline/thesis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import thesis_build_text_numbers as TBN  # noqa: E402
from thesis_vector_example import CHANNELS  # noqa: E402


BLOCK = 64  # recordings transformed together


def _read_cpp_double(rel_path: str, name: str) -> float:
    path = NN / rel_path
    m = re.search(rf"constexpr\s+double\s+{re.escape(name)}\s*=\s*([0-9.eE+\-]+)\s*;", path.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"could not read {name} from {path}")
    return float(m.group(1))


def scale_group_map(level: int, scale: str, signal: str) -> list[list[int]]:
    """Indices of sub-bands concatenated into each non-empty group, reusing TBN.scale_bins."""
    n_parts = 1 << level
    if scale == "lfcc":
        return [[p] for p in range(n_parts)]
    bins_1based = TBN.scale_bins(level, signal=signal)[scale]
    buckets: dict[int, list[int]] = {}
    for p, b in enumerate(bins_1based):
        buckets.setdefault(b, []).append(p)
    return [buckets[b] for b in sorted(buckets)]


def dct_ii_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    idx = np.arange(n)[None, :]
    return np.cos(math.pi / n * (idx + 0.5) * k)


def dtwpt_band_energies(signals: np.ndarray, wavelet: str, level: int) -> np.ndarray:
    """Energy of each sub-band, in order of frequency: one row per signal (the rows of `signals`)."""
    taps = 2 if wavelet == "haar" else int(wavelet.removeprefix("daub"))
    n_pad = 1 << math.ceil(math.log2(signals.shape[1]))
    padded = np.pad(signals.astype(np.float64), ((0, 0), (0, n_pad - signals.shape[1])))
    bands = [np.roll(padded, taps // 2 - 1, axis=1)]
    for _ in range(level):  # pywt.WaveletPacket does the same, but its nodes refer to each other and the memory is not given back
        pairs = [pywt.dwt(b, f"db{taps // 2}", mode="periodization", axis=1) for b in bands]
        bands = [half for i, pair in enumerate(pairs) for half in (pair if i % 2 == 0 else pair[::-1])]
    return np.stack([(b**2).sum(axis=1) for b in bands], axis=1)


def load_c2_configs(profiles_dir: pathlib.Path) -> dict[str, tuple[int, list[str], list[str]]]:
    """Read (dtwpt_level, sorted wavelets, sorted scales) per modality from Category-2 Phase 00 profiles."""
    levels: dict[str, set[int]] = {}
    wavelets: dict[str, set[str]] = {}
    scales: dict[str, set[str]] = {}
    for p in sorted(profiles_dir.glob("p00_hc_*_c2_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        mod = p.stem.split("_")[-1]
        hc = d["feature_extraction"]["handcrafted"]
        if not hc.get("cepstral"):
            continue
        levels.setdefault(mod, set()).add(int(hc["dtwpt_level"]))
        wavelets.setdefault(mod, set()).add(str(hc["wavelet"]))
        scales.setdefault(mod, set()).add(str(hc["scale"]))
    out: dict[str, tuple[int, list[str], list[str]]] = {}
    for mod in sorted(levels):
        if len(levels[mod]) != 1:
            raise SystemExit(f"expected single dtwpt_level for {mod}, got {sorted(levels[mod])}")
        out[mod] = (next(iter(levels[mod])), sorted(wavelets[mod]), sorted(scales[mod]))
    return out


def measure_wavelet(
    signals: list[np.ndarray],
    base: str,
    modality: str,
    wavelet: str,
    level: int,
    scales: list[str],
    tbn_signal: str,
    floor: float,
    alpha: float = 0.0,
) -> list[dict[str, object]]:
    """Band energies of each recording (pre-emphasis first, when alpha > 0), then every requested scale."""
    group_maps = {s: scale_group_map(level, s, tbn_signal) for s in scales}
    dcts = {s: dct_ii_matrix(len(group_maps[s])) for s in scales}
    acc = {
        s: {
            "n_recordings": len(signals),
            "n_zero_recordings": 0,
            "n_zero_groups": 0,
            "min_pos_energy": float("inf"),
            "max_abs_diff": 0.0,
            "max_rel_to_max_coeff": 0.0,
        }
        for s in scales
    }

    for first in range(0, len(signals), BLOCK):
        block = np.stack(signals[first:first + BLOCK]).astype(np.float64)
        if alpha:
            block[:, 1:] -= alpha * block[:, :-1].copy()
        band_e = dtwpt_band_energies(block, wavelet, level)
        for s in scales:
            group_e = np.stack([band_e[:, g].sum(axis=1) for g in group_maps[s]], axis=1)
            st = acc[s]
            empty = group_e == 0.0
            st["n_zero_groups"] += int(empty.sum())
            st["n_zero_recordings"] += int(empty.any(axis=1).sum())
            group_e = group_e[~empty.any(axis=1)]
            if not len(group_e):
                continue
            st["min_pos_energy"] = min(st["min_pos_energy"], float(group_e.min()))
            c_raw = np.log(group_e) @ dcts[s].T
            diff = np.abs(np.log(group_e + floor) @ dcts[s].T - c_raw).max(axis=1)
            bound = np.log1p(floor / group_e).sum(axis=1)
            if (diff > bound + 1e-12).any():
                raise AssertionError(f"upper bound violated ({base}/{modality}/{wavelet}/{s}): {(diff - bound).max():.3e}")
            st["max_abs_diff"] = max(st["max_abs_diff"], float(diff.max()))
            st["max_rel_to_max_coeff"] = max(st["max_rel_to_max_coeff"], float((diff / np.abs(c_raw).max(axis=1)).max()))

    return [
        {"base": base, "modality": modality, "wavelet": wavelet, "scale": s, "level": level, "floor": floor, **acc[s]}
        for s in scales
    ]


def iter_coretto(db_path: pathlib.Path):
    """Yield (modality, list_of_float32_signals) one modality at a time to keep RAM small."""
    con = sqlite3.connect(f"file:{os.path.expanduser(str(db_path))}?mode=ro", uri=True)
    voice = [np.frombuffer(b, dtype=np.float32)
             for (b,) in con.execute("select samples from audio_samples").fetchall()]
    yield "voice", voice
    del voice
    for mod_sql, mod_key in (("Pronounced", "eegpron"), ("Imagined", "eegimag")):
        rows = con.execute(
            f"select {','.join('e.' + c for c in CHANNELS)} "
            "from trial t join modalities m on m.id = t.modality_id join eeg_samples e on e.trial_id = t.id "
            "where m.name = ?",
            (mod_sql,),
        ).fetchall()
        sigs = [np.concatenate([np.frombuffer(b, dtype=np.float32) for b in r]) for r in rows]
        yield mod_key, sigs
        del sigs, rows


def iter_biomex(db_path: pathlib.Path):
    """Yield BIOMEX-DB pairs one modality at a time, never reading excluded volunteers."""
    con = sqlite3.connect(f"file:{os.path.expanduser(str(db_path))}?mode=ro", uri=True)
    voice = [np.frombuffer(v, dtype=np.float32)
             for (v,) in con.execute(
                 "select p.voice from pair p join speaker s on s.id = p.speaker_id where s.excluded = 0"
             ).fetchall()]
    yield "voice", voice
    del voice
    eeg = [np.frombuffer(e, dtype=np.float32).copy()
           for (e,) in con.execute(
               "select p.eeg from pair p join speaker s on s.id = p.speaker_id where s.excluded = 0"
           ).fetchall()]
    yield "eegpron", eeg
    del eeg


def main() -> int:
    import derived_manifest as _dm  # noqa: E402

    _dm.track()
    t0 = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="Coretto SQLite database")
    ap.add_argument("--biomex", required=True, help="BIOMEX-DB SQLite database")
    ap.add_argument("--profiles", required=True, help="src/experiments/thesis/profiles/phase00")
    ap.add_argument("--out", required=True, help="CSV output path (results/thesis/log_floor_effect.csv)")
    args = ap.parse_args()

    floor = _read_cpp_double("src/experiments/thesis/lib/src/ThesisHandcraftedFeatures.cpp", "kLogEnergyFloor")
    alpha = _read_cpp_double("src/experiments/thesis/lib/src/ThesisFeatureExtractionInternal.hpp", "kPreEmphasisAlpha")
    c2_cfgs = load_c2_configs(pathlib.Path(args.profiles))

    out_rows: list[dict[str, object]] = []
    for base_name, it in (
        ("coretto", iter_coretto(pathlib.Path(args.db))),
        ("biomex", iter_biomex(pathlib.Path(args.biomex))),
    ):
        for mod, sigs in it:
            level, wavelets, scales = c2_cfgs[mod]
            tbn_sig = "voice" if mod == "voice" else "eeg"
            for wav in wavelets:
                rows = measure_wavelet(sigs, base_name, mod, wav, level, scales, tbn_sig, floor,
                                       alpha if mod == "voice" else 0.0)
                out_rows.extend(rows)
                for r in rows:
                    print(
                        f"{base_name:7s} {mod:7s} {wav:6s} {r['scale']:4s} L{level}: "
                        f"n={r['n_recordings']} zero_rec={r['n_zero_recordings']} zero_grp={r['n_zero_groups']} "
                        f"maxAbs={r['max_abs_diff']:.3e} maxRelMax={r['max_rel_to_max_coeff']:.3e}",
                        flush=True,
                    )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(out_rows[0].keys())
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    max_abs = max(out_rows, key=lambda r: float(r["max_abs_diff"]))
    max_rel = max(out_rows, key=lambda r: float(r["max_rel_to_max_coeff"]))
    tot_zero = sum(int(r["n_zero_groups"]) for r in out_rows)
    elapsed = time.monotonic() - t0
    print(
        f"OVERALL max_abs_diff={max_abs['max_abs_diff']:.3e} "
        f"({max_abs['base']}/{max_abs['modality']}/{max_abs['wavelet']}/{max_abs['scale']})"
    )
    print(
        f"OVERALL max_rel_to_max_coeff={max_rel['max_rel_to_max_coeff']:.3e} "
        f"({max_rel['base']}/{max_rel['modality']}/{max_rel['wavelet']}/{max_rel['scale']})"
    )
    print(f"OVERALL zero_energy_groups={tot_zero} rows={len(out_rows)} elapsed={elapsed:.1f}s")

    _dm.record("log_floor_effect")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
