#!/usr/bin/env python3
"""Measure the initial firing rate of the SNN-AE first Linear+LIF layer under He/Kaiming uniform init.

Mirrors `kaimingSNNInitializer` (`include/initializers/kaiming_snn.hpp`):
  limit = sqrt(6 / fan_in), W ~ Uniform(-limit, +limit), bias = 0.
At T = 1 (direct encoding), the LIF starts from V_mem = 0 and fires when W @ x > V_th.
Uses real recordings transformed by `spectral_input` (`thesis_ae_input_reference.py`) for all
three thesis signals: `voice`, `eegpron`, and `eegimag`.
Reads `r_min` from the Phase 00 SNN-AE profiles; refuses missing or inconsistent profiles.

Usage (from software/nn):
    python3 scripts/analysis/thesis_initial_firing_rate.py \
        --phase00-profiles src/experiments/thesis/profiles/phase00 \
        --out results/thesis/initial_firing_rate.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "lib"))
from databases_dir import in_databases  # noqa: E402
from thesis_ae_input_reference import spectral_input  # noqa: E402
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
FAN_IN = _PARAMS.get("experiment.autoencoder.input_width")
FAN_OUT = _PARAMS.get("experiment.autoencoder.sizes_tiny")[0]
BATCH = 64
V_TH = _PARAMS.get("experiment.autoencoder.vth_direct")
SCALES = tuple(_PARAMS.get("report.initial_firing_rate.scales"))
DRAWS = _PARAMS.get("report.initial_firing_rate.draws")
SEED = _PARAMS.get("report.initial_firing_rate.seed")
PRE_EMPHASIS = _PARAMS.get("experiment.dtwpt.pre_emphasis")
SIGNALS = ("voice", "eegpron", "eegimag")


def read_r_min(phase00_profiles: pathlib.Path) -> float:
    vals = set()
    for p in sorted(phase00_profiles.glob("p00_ae_snn_*.json")):
        ae = json.loads(p.read_text(encoding="utf-8"))["feature_extraction"]["autoencoder"]
        if "firing_rate_min" in ae:
            vals.add(float(ae["firing_rate_min"]))
    if len(vals) != 1:
        sys.exit(f"[initial-firing-rate] expected one firing_rate_min in {phase00_profiles}, got {sorted(vals)}")
    return vals.pop()


def load_real_inputs(db_path: pathlib.Path) -> dict[str, np.ndarray]:
    if not db_path.is_file():
        sys.exit(f"[initial-firing-rate] database not found: {db_path}")
    con = sqlite3.connect(str(db_path))
    try:
        pron = con.execute(
            """select a.samples, e.F3, e.F4, e.C3, e.C4, e.P3, e.P4
               from trial t join audio_samples a on a.trial_id = t.id
                            join eeg_samples e on e.trial_id = t.id
                            join modalities m on m.id = t.modality_id
               where m.name = 'Pronounced' order by t.id"""
        ).fetchall()
        imag = con.execute(
            """select e.F3, e.F4, e.C3, e.C4, e.P3, e.P4
               from trial t join eeg_samples e on e.trial_id = t.id
                            join modalities m on m.id = t.modality_id
               where m.name = 'Imagined' order by t.id"""
        ).fetchall()
    finally:
        con.close()
    if not pron or not imag:
        sys.exit(f"[initial-firing-rate] empty Pronounced ({len(pron)}) or Imagined ({len(imag)}) rows in {db_path}")

    voice_list, eegpron_list, eegimag_list = [], [], []
    for audio, *channels in pron:
        x = np.frombuffer(audio, dtype=np.float32).astype(np.float64)
        voice = np.append(x[0], x[1:] - PRE_EMPHASIS * x[:-1])
        eeg = np.concatenate([np.frombuffer(c, dtype=np.float32) for c in channels]).astype(np.float64)
        voice_list.append(spectral_input(voice))
        eegpron_list.append(spectral_input(eeg))
    for channels in imag:
        eeg = np.concatenate([np.frombuffer(c, dtype=np.float32) for c in channels]).astype(np.float64)
        eegimag_list.append(spectral_input(eeg))

    return {
        "voice": np.asarray(voice_list, dtype=np.float64),
        "eegpron": np.asarray(eegpron_list, dtype=np.float64),
        "eegimag": np.asarray(eegimag_list, dtype=np.float64),
    }


def measure_signal(
    signal: str,
    features: np.ndarray,
    r_min: float,
    draws: int = DRAWS,
    seed: int = SEED,
    fan_out: int = FAN_OUT,
    batch: int = BATCH,
    v_th: float = V_TH,
    scales: tuple[int, ...] = SCALES,
) -> list[dict[str, float | str | int]]:
    n_rows, fan_in = features.shape
    if fan_in != FAN_IN:
        sys.exit(f"[initial-firing-rate] signal {signal!r} has width {fan_in}, expected FAN_IN={FAN_IN}")
    if n_rows < batch:
        sys.exit(f"[initial-firing-rate] signal {signal!r} has {n_rows} rows, fewer than batch={batch}")
    rng = np.random.default_rng(seed)
    limit = math.sqrt(6.0 / fan_in)
    input_mean = float(np.mean(features))
    rates_by_scale: dict[int, list[float]] = {s: [] for s in scales}
    for _ in range(draws):
        idx = rng.choice(n_rows, size=batch, replace=False)
        x = features[idx]
        w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
        base_out = x @ w  # bias = 0.0 per kaiming_snn.hpp
        for s in scales:
            rates_by_scale[s].append(float(np.mean((s * base_out) > v_th)))
    rows: list[dict[str, float | str | int]] = []
    for s in scales:
        arr = np.asarray(rates_by_scale[s], dtype=float)
        rows.append({
            "signal": signal,
            "scale": s,
            "input_mean": input_mean,
            "mean": float(np.mean(arr)),
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
            "share_below_rmin": float(np.mean(arr < r_min)),
        })
    return rows


def main() -> int:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[1] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase00-profiles", type=pathlib.Path, required=True)
    ap.add_argument("--db", type=pathlib.Path, default=pathlib.Path(in_databases("database.sqlite")))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    r_min = read_r_min(args.phase00_profiles)
    inputs = load_real_inputs(args.db)
    all_rows: list[dict[str, float | str | int]] = []
    for i, sig in enumerate(SIGNALS):
        all_rows.extend(measure_signal(sig, inputs[sig], r_min=r_min, draws=args.draws, seed=args.seed + i))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["signal", "scale", "input_mean", "mean", "p05", "p95", "share_below_rmin"]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({
                "signal": r["signal"],
                "scale": r["scale"],
                "input_mean": f"{float(r['input_mean']):.6f}",
                "mean": f"{float(r['mean']):.6f}",
                "p05": f"{float(r['p05']):.6f}",
                "p95": f"{float(r['p95']):.6f}",
                "share_below_rmin": f"{float(r['share_below_rmin']):.6f}",
            })
    print(f"[initial-firing-rate] r_min={r_min}, draws={args.draws}, seed={args.seed}, db={args.db} -> {args.out}")
    for sig in SIGNALS:
        sub = [r for r in all_rows if r["signal"] == sig]
        print(f"  [{sig}] input_mean={float(sub[0]['input_mean']):.4f} (n={len(inputs[sig])})")
        for r in sub:
            print(
                f"    {int(r['scale']):2d}x: mean={100*float(r['mean']):.2f}%  "
                f"p05={100*float(r['p05']):.1f}%  p95={100*float(r['p95']):.1f}%  "
                f"below_rmin={100*float(r['share_below_rmin']):.1f}%"
            )
    _dm.record("initial_firing_rate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
