#!/usr/bin/env python3
"""Parity and guard tests for `generate_thesis_parameters_hpp.py` and shared-core constants."""
from __future__ import annotations

import pathlib
import re
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/lib"))

import generate_thesis_parameters_hpp as gen  # noqa: E402
import thesis_parameters as tp  # noqa: E402


def _extract_float(path: pathlib.Path, pattern: str) -> float:
    text = path.read_text(encoding="utf-8")
    m = re.search(pattern, text)
    assert m is not None, f"Pattern {pattern!r} not found in {path}"
    return float(m.group(1))


def test_shared_core_constants_match_toml() -> None:
    p = tp.load()
    assert _extract_float(
        NN / "src/core/training/TrainerConfig.hpp",
        r"float\s+snn_lr_scale\s*=\s*([0-9eE.+-]+)[fF]?;",
    ) == pytest.approx(float(p.get("experiment.dsnn.snn_lr_scale")), rel=0.0, abs=1e-12)

    assert _extract_float(
        NN / "include/layers/spiking/ThresholdDependentBatchNorm.hpp",
        r"float\s+eps\s*=\s*([0-9eE.+-]+)[fF]?;",
    ) == pytest.approx(float(p.get("experiment.dsnn.tdbn_eps")), rel=0.0, abs=1e-12)

    expected_min_pos = float(p.get("experiment.dsnn.min_positive_param"))
    for rel in (
        "include/layers/spiking/Lif.hpp",
        "include/layers/spiking/LifBPTT.hpp",
        "include/layers/spiking/LifIntegrator.hpp",
    ):
        path = NN / rel
        hits = re.findall(
            r"constexpr\s+float\s+kMinPositiveParam\s*=\s*([0-9eE.+-]+)[fF]?;",
            path.read_text(encoding="utf-8"),
        )
        assert hits, f"kMinPositiveParam not found in {rel}"
        for h in hits:
            assert float(h) == pytest.approx(expected_min_pos, rel=0.0, abs=1e-12)


def test_generator_rejects_report_key(tmp_path: pathlib.Path) -> None:
    toml = tmp_path / "p.toml"
    toml.write_text("[report.x]\na = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="forbidden"):
        gen.render_header(toml, schema=(("report.x.a", "kA", "int"),))


def test_generator_rejects_missing_key(tmp_path: pathlib.Path) -> None:
    toml = tmp_path / "p.toml"
    toml.write_text("[experiment.x]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing required key"):
        gen.render_header(toml, schema=(("experiment.x.a", "kA", "int"),))


def test_generator_rejects_wrong_type(tmp_path: pathlib.Path) -> None:
    toml = tmp_path / "p.toml"
    toml.write_text("[experiment.x]\na = 1.5\nb = true\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected int"):
        gen.render_header(toml, schema=(("experiment.x.a", "kA", "int"),))
    with pytest.raises(SystemExit, match="bool"):
        gen.render_header(toml, schema=(("experiment.x.b", "kB", "int"),))


def test_generator_rejects_unused_declared_key(tmp_path: pathlib.Path) -> None:
    toml = tmp_path / "p.toml"
    toml.write_text("[experiment.x]\na = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="unused"):
        gen.render_header(toml, schema=(("experiment.x.a", "kA", "int"),), used_keys=frozenset())


def test_compiled_constants_fingerprint_differs_on_value_change(tmp_path: pathlib.Path) -> None:
    t1 = tmp_path / "t1.toml"
    t2 = tmp_path / "t2.toml"
    t1.write_text("[experiment.dtwpt]\npre_emphasis = 0.97\n", encoding="utf-8")
    t2.write_text("[experiment.dtwpt]\npre_emphasis = 0.95\n", encoding="utf-8")
    schema = (("experiment.dtwpt.pre_emphasis", "kPreEmphasisAlpha", "double"),)
    h1 = gen.render_header(t1, schema=schema)
    h2 = gen.render_header(t2, schema=schema)
    line1 = [l for l in h1.splitlines() if "kCompiledConstants" in l][0]
    line2 = [l for l in h2.splitlines() if "kCompiledConstants" in l][0]
    assert line1 != line2
    assert "experiment.dtwpt.pre_emphasis=0.97" in line1
    assert "experiment.dtwpt.pre_emphasis=0.95" in line2


def test_check_compiled_parameters_stops_on_mismatch(tmp_path: pathlib.Path) -> None:
    sys.path.insert(0, str(NN / "scripts/pipeline/thesis"))
    import thesis_build_text_numbers as tbn

    # Passing with actual repo files
    tbn.check_compiled_parameters()

    # Failing when one value changes in a scratch TOML
    scratch_toml = tmp_path / "thesis_parameters.toml"
    src_toml = (NN / "src/experiments/thesis/thesis_parameters.toml").read_text(encoding="utf-8")
    scratch_toml.write_text(src_toml.replace("pre_emphasis = 0.97", "pre_emphasis = 0.95", 1), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        tbn.check_compiled_parameters(toml_path=scratch_toml)
    msg = str(exc.value)
    assert "experiment.dtwpt.pre_emphasis" in msg
    assert "0.97" in msg
    assert "0.95" in msg
    assert "run again" in msg


def test_the_neurons_use_the_constants_of_the_parameter_file() -> None:
    """The threshold once reached only the tdBN, while make_dsnn_lif kept its own 1.0: changing the parameter would have given a
    network and a normalisation with different thresholds, and no error."""
    source = (NN / "src/experiments/thesis/lib/src/ThesisDsnnClassifier.hpp").read_text(encoding="utf-8")
    for argument, name in (("delta_t", "kSnnDeltaT"), ("resistance", "kSnnResistance"), ("capacitance", "kSnnCapacitance"),
                           ("voltage_threshold", "kSnnVth")):
        assert f"/*{argument}=*/thesis::params::{name}" in source, argument


def test_the_autoencoder_neurons_use_them_too() -> None:
    source = (NN / "src/experiments/thesis/lib/src/ThesisFeatureExtractionInternal.hpp").read_text(encoding="utf-8")
    for field, name in (("delta_t", "kSnnDeltaT"), ("resistance", "kSnnResistance"), ("capacitance", "kSnnCapacitance")):
        assert f"ae_cfg.{field} = thesis::params::{name};" in source, field


def test_a_run_of_a_program_built_before_the_file_changed_is_refused(tmp_path: pathlib.Path) -> None:
    sys.path.insert(0, str(NN / "scripts/pipeline/thesis"))
    import json

    import thesis_build_text_numbers as tbn

    text = gen.compiled_constants(tp.DEFAULT_TOML)
    # the function of the check and the generated header must write the same text
    assert text.replace("\n", "\\n") in gen.render_header(tp.DEFAULT_TOML)
    run = tmp_path / "phase"
    run.mkdir()
    (run / "e05_old_summary.json").write_text("{}", encoding="utf-8")  # made before the constants were recorded
    (run / "e05_new_summary.json").write_text(json.dumps({"compiled_constants": text}), encoding="utf-8")
    tbn.check_summary_constants(tmp_path, tp.DEFAULT_TOML)

    stale = text.replace("experiment.dtwpt.pre_emphasis=0.97", "experiment.dtwpt.pre_emphasis=0.95")
    assert stale != text
    (run / "e05_new_summary.json").write_text(json.dumps({"compiled_constants": stale}), encoding="utf-8")
    with pytest.raises(SystemExit, match="pre_emphasis: run=0.95, file=0.97"):
        tbn.check_summary_constants(tmp_path, tp.DEFAULT_TOML)
