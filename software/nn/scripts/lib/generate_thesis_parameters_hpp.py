#!/usr/bin/env python3
"""Generate `ThesisParameters.hpp` from `[experiment.*]` of `thesis_parameters.toml`.

Rules enforced (hard exit non-zero, never fall back):
- Requires stdlib `tomllib` (Python 3.11+, invoked with `$HOME/.venv/bin/python` only).
- Explicit C++ type per key: `float`, `double`, or `int`.
- Only `[experiment.*]` keys are allowed; any `[report.*]` key fails immediately.
- Stops on any missing TOML key, any wrong type, any duplicate C++ name/key,
  or any declared key that is not emitted/used in the schema.
- `double` uses `repr(float(v))` (exact IEEE-754 round-trip); `float` adds `F`.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    sys.exit(
        "[gen-thesis-params] ERROR: stdlib 'tomllib' is not available. "
        "Run this generator with $HOME/.venv/bin/python (Python 3.11+)."
    )

# (toml_key, cpp_identifier, cpp_type)
# Only `[experiment.*]` keys used by `src/experiments/thesis/{lib,tools,thesis.cpp}`.
SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("experiment.folds.enrol_per_speaker", "kEnrolUtterancesPerSpeaker", "int"),
    ("experiment.dtwpt.pre_emphasis", "kPreEmphasisAlpha", "double"),
    ("experiment.dtwpt.log_energy_floor", "kLogEnergyFloor", "double"),
    ("experiment.dtwpt.bark_bins", "kBarkBins", "int"),
    ("experiment.dtwpt.mel_bins", "kMelBins", "int"),
    ("experiment.autoencoder.input_width", "kAeInputFeatures", "int"),
    ("experiment.dsnn.vth", "kSnnVth", "float"),
    ("experiment.dsnn.resistance", "kSnnResistance", "float"),
    ("experiment.dsnn.capacitance", "kSnnCapacitance", "float"),
    ("experiment.dsnn.delta_t", "kSnnDeltaT", "float"),
    ("experiment.dysphonia.world_analysis_frame_period_ms", "kWorldAnalysisFramePeriodMs", "double"),
    ("experiment.dysphonia.world_control_frame_period_ms", "kWorldControlFramePeriodMs", "double"),
    ("experiment.dysphonia.world_f0_floor_hz", "kWorldF0FloorHz", "double"),
    ("experiment.dysphonia.world_tremor_amp_phase_rad", "kWorldTremorAmplitudePhaseRad", "double"),
    ("experiment.dysphonia.world_tremor_amp_to_f0_ratio", "kWorldTremorAmplitudeToF0Ratio", "double"),
    ("experiment.dysphonia.world_pitch_jump_up", "kWorldPitchJumpUp", "double"),
    ("experiment.dysphonia.world_pitch_jump_down", "kWorldPitchJumpDown", "double"),
    ("experiment.dysphonia.world_min_analysis_rate_hz", "kWorldMinAnalysisRateHz", "double"),
)

# Constants that stay in the shared core (src/core, include/); test_thesis_parameters_cpp_parity.py compares them with the TOML.
SHARED_CORE_KEYS: tuple[str, ...] = (
    "experiment.dsnn.snn_lr_scale", "experiment.dsnn.min_positive_param", "experiment.dsnn.tdbn_eps")

VALID_TYPES = frozenset({"int", "float", "double"})


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, full))
        else:
            out[full] = v
    return out


def _format_literal(key: str, val: Any, cpp_type: str) -> str:
    if isinstance(val, bool):
        sys.exit(f"[gen-thesis-params] ERROR: '{key}' has bool value {val!r}; expected {cpp_type}")
    if cpp_type == "int":
        if not isinstance(val, int):
            sys.exit(f"[gen-thesis-params] ERROR: '{key}' has type {type(val).__name__} ({val!r}); expected int")
        return str(val)
    if cpp_type in ("float", "double"):
        if not isinstance(val, (int, float)):
            sys.exit(
                f"[gen-thesis-params] ERROR: '{key}' has type {type(val).__name__} ({val!r}); expected {cpp_type}"
            )
        lit = repr(float(val))
        return f"{lit}F" if cpp_type == "float" else lit
    sys.exit(f"[gen-thesis-params] ERROR: unknown C++ type '{cpp_type}' for '{key}'")


def render_header(
    toml_path: pathlib.Path,
    schema: tuple[tuple[str, str, str], ...] = SCHEMA,
    used_keys: frozenset[str] | None = None,
) -> str:
    if not toml_path.exists():
        sys.exit(f"[gen-thesis-params] ERROR: missing TOML file: {toml_path}")
    with toml_path.open("rb") as f:
        data = tomllib.load(f)
    flat = _flatten(data)

    seen_keys: set[str] = set()
    seen_names: set[str] = set()
    lines = [
        "// GENERATED FILE — DO NOT EDIT.",
        f"// Source: {toml_path.name}",
        "// Generator: software/nn/scripts/lib/generate_thesis_parameters_hpp.py",
        "#pragma once",
        "",
        "namespace thesis::params",
        "{",
        "",
    ]

    canonical_entries: list[str] = []
    for key, name, cpp_type in schema:
        if key.startswith("report.") or not key.startswith("experiment."):
            sys.exit(
                f"[gen-thesis-params] ERROR: key '{key}' is forbidden in ThesisParameters.hpp "
                "(only [experiment.*] keys are allowed)."
            )
        if cpp_type not in VALID_TYPES:
            sys.exit(f"[gen-thesis-params] ERROR: invalid type '{cpp_type}' for key '{key}'")
        if key in seen_keys:
            sys.exit(f"[gen-thesis-params] ERROR: duplicate TOML key in schema: '{key}'")
        if name in seen_names:
            sys.exit(f"[gen-thesis-params] ERROR: duplicate C++ identifier in schema: '{name}'")
        seen_keys.add(key)
        seen_names.add(name)

        if key not in flat:
            sys.exit(f"[gen-thesis-params] ERROR: missing required key '{key}' in {toml_path}")

        if used_keys is not None and key not in used_keys:
            sys.exit(
                f"[gen-thesis-params] ERROR: declared schema key '{key}' is unused by C++ sources"
            )

        literal = _format_literal(key, flat[key], cpp_type)
        lines.append(f"inline constexpr {cpp_type} {name} = {literal}; // {key}")
        canonical_entries.append(f"{key}={literal}")

    canonical_sorted = sorted(canonical_entries)
    cpp_escaped = "\\n".join(canonical_sorted)
    lines.extend(
        [
            "",
            "// Canonical sorted list of compiled constants included in disk-cache keys.",
            f'inline constexpr const char* kCompiledConstants = "{cpp_escaped}";',
            "",
            "} // namespace thesis::params",
            "",
        ]
    )
    return "\n".join(lines)


def compiled_constants(toml_path: pathlib.Path) -> str:
    """The text a program built from this file carries (kCompiledConstants) and writes into each run's summary."""
    with toml_path.open("rb") as f:
        flat = _flatten(tomllib.load(f))
    return "\n".join(sorted(f"{key}={_format_literal(key, flat[key], cpp_type)}" for key, _, cpp_type in SCHEMA))


def _scan_cpp_used_names(cpp_root: pathlib.Path, schema: tuple[tuple[str, str, str], ...]) -> frozenset[str]:
    blob_parts: list[str] = []
    for sub in ("lib", "tools"):
        d = cpp_root / sub
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix in (".hpp", ".h", ".cpp"):
                blob_parts.append(p.read_text(encoding="utf-8"))
    thesis_cpp = cpp_root / "thesis.cpp"
    if thesis_cpp.exists():
        blob_parts.append(thesis_cpp.read_text(encoding="utf-8"))
    blob = "\n".join(blob_parts)
    used = {key for key, name, _ in schema if f"thesis::params::{name}" in blob or f"params::{name}" in blob}
    return frozenset(used)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ThesisParameters.hpp from thesis_parameters.toml")
    parser.add_argument("--toml", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument(
        "--check-used-in",
        type=pathlib.Path,
        default=None,
        help="Optional src/experiments/thesis directory to verify every declared schema key is referenced in C++.",
    )
    args = parser.parse_args()

    used_keys = _scan_cpp_used_names(args.check_used_in, SCHEMA) if args.check_used_in else None
    content = render_header(args.toml, SCHEMA, used_keys=used_keys)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Only rewrite when content changed so Ninja does not needlessly rebuild dependents.
    if args.out.exists() and args.out.read_text(encoding="utf-8") == content:
        return
    args.out.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
