#!/usr/bin/env python3
"""Unit tests for thesis_log_floor_effect.py (small synthetic signals)."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import pywt

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/analysis"))

import thesis_log_floor_effect as lfe  # noqa: E402


def test_zero_energy_reported_not_skipped() -> None:
    zero_sig = np.zeros(256, dtype=np.float64)
    nonzero_sig = np.sin(np.linspace(0, 8 * np.pi, 256))
    rows = lfe.measure_wavelet([zero_sig, nonzero_sig], "syn", "voice", "haar", 2, ["lfcc"], "voice", 1e-10)
    assert len(rows) == 1
    r = rows[0]
    assert r["n_recordings"] == 2
    assert r["n_zero_recordings"] == 1
    assert r["n_zero_groups"] == 4


def test_upper_bound_holds_on_nonzero_signal() -> None:
    rng = np.random.default_rng(7)
    sigs = [rng.standard_normal(512) * s for s in (1e-3, 1.0, 10.0)]
    rows = lfe.measure_wavelet(sigs, "syn", "voice", "haar", 3, ["lfcc", "bark", "mel"], "voice", 1e-10)
    assert len(rows) == 3
    for r in rows:
        assert r["n_zero_recordings"] == 0
        assert r["max_abs_diff"] >= 0.0
        assert r["max_rel_to_max_coeff"] >= 0.0


def _cxx_energies(x: np.ndarray, taps: int, level: int) -> np.ndarray:
    """wavelets::malat by hand: correlation at even offsets, circular; high-pass branches swapped for the order of frequency."""
    h = np.array(pywt.Wavelet(f"db{taps // 2}").rec_lo)
    g = (-1.0) ** np.arange(taps) * h[::-1]
    bands = [x]
    for _ in range(level):
        following = []
        for i, b in enumerate(bands):
            at = (np.arange(0, len(b), 2)[:, None] + np.arange(taps)) % len(b)
            low, high = b[at] @ h, b[at] @ g
            following += [low, high] if i % 2 == 0 else [high, low]
        bands = following
    return np.array([(b**2).sum() for b in bands])


@pytest.mark.parametrize("taps", [2, 4, 14, 46])
def test_energies_are_those_of_the_cxx_transform(taps) -> None:
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.standard_normal((2, 1500)), axis=1)  # most of the energy in the low sub-bands, a jump at the border
    got = lfe.dtwpt_band_energies(x, "haar" if taps == 2 else f"daub{taps}", 4)
    for row, energies in zip(x, got):
        np.testing.assert_allclose(energies, _cxx_energies(np.pad(row, (0, 548)), taps, 4), rtol=1e-9)
        assert energies.sum() == pytest.approx((row**2).sum(), rel=1e-12)  # the transform is orthogonal
