#!/usr/bin/env python3
"""Unit tests for thesis_parameters.toml, reader, and staleness check."""
from __future__ import annotations

import pathlib
import sys
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/lib"))

import thesis_parameters as tp  # noqa: E402


def test_load_default_toml_and_sections() -> None:
    p = tp.load()
    assert p.get("experiment.folds.outer") == 5
    assert p.get("experiment.dsnn.snn_time_steps") == 16
    assert p.get("report.statistics.alpha") == pytest.approx(0.05)
    assert all(k.startswith(("experiment.", "report.")) for k in p.keys())


def test_missing_key_stops() -> None:
    p = tp.load()
    with pytest.raises(SystemExit) as exc:
        p.get("experiment.nonexistent.key")
    assert "[thesis-params]" in str(exc.value)


def test_unknown_root_table_stops(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[oops]\nx = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        tp.load(bad)
    assert "unknown top-level table" in str(exc.value)


def test_unused_tracking() -> None:
    p = tp.load()
    before = len(p.unused("report.statistics"))
    assert before >= 1
    _ = p.get("report.statistics.alpha")
    assert "report.statistics.alpha" not in p.unused("report.statistics")


def test_every_toml_key_is_read_by_a_program() -> None:
    p = tp.load()
    sources = []
    for folder in (NN / "scripts/pipeline/thesis", NN / "scripts/analysis", NN / "scripts/lib"):
        for f in sorted(folder.glob("*.py")):
            sources.append(f.read_text(encoding="utf-8"))
    parity_test = NN / "scripts/testing/test_thesis_parameters_cpp_parity.py"
    if parity_test.exists():
        sources.append(parity_test.read_text(encoding="utf-8"))
    blob = "\n".join(sources)
    unread = [k for k in p.keys() if f'"{k}"' not in blob and f"'{k}'" not in blob]
    assert unread == [], f"TOML keys not read by any thesis program: {unread}"


def test_check_parameters_refuses_missing_results_dir(tmp_path: pathlib.Path) -> None:
    sys.path.insert(0, str(NN / "scripts/pipeline"))
    import parameter_decisions as pd
    missing = tmp_path / "does_not_exist"
    with pytest.raises(pd.DecisionError, match="results directory not found"):
        pd.check_parameters(results_root=missing)

