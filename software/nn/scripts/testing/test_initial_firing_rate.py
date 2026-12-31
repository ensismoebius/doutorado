#!/usr/bin/env python3
"""Unit tests for thesis_initial_firing_rate.py."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/analysis"))

import thesis_initial_firing_rate as ifr  # noqa: E402


def test_read_r_min_from_profiles() -> None:
    assert ifr.read_r_min(NN / "src/experiments/thesis/profiles/phase00") == pytest.approx(0.1)


def test_measure_signal_deterministic_and_monotonic() -> None:
    rng = np.random.default_rng(7)
    feats = rng.uniform(0.0, 0.5, size=(128, 256))
    r1 = ifr.measure_signal("voice", feats, r_min=0.1, draws=80, seed=42)
    r2 = ifr.measure_signal("voice", feats, r_min=0.1, draws=80, seed=42)
    assert r1 == r2
    assert all(r["signal"] == "voice" for r in r1)
    means = [float(r["mean"]) for r in r1]
    assert means == sorted(means)
    assert 0.0 <= float(r1[0]["mean"]) < 0.25
    assert all(0.0 <= float(r["p05"]) <= float(r["p95"]) <= 1.0 for r in r1)
    assert all(0.0 <= float(r["share_below_rmin"]) <= 1.0 for r in r1)
