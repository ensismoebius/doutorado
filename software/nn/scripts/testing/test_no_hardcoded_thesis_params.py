#!/usr/bin/env python3
"""Guard tests:
1. Refuse new hardcoded uppercase numeric constants (scalars, lists, tuples, dicts)
   in `scripts/pipeline/thesis/`, `scripts/analysis/`, and `images/*.py` unless listed
   in ALLOWED with an explicit non-parameter category (BASE_FACT, FORMULA, FORMAT,
   EXAMPLE, TOLERANCE, LOOKS, CPP_MIRROR). "INTERNAL_SOLVER" is forbidden.
2. Verify every key in `thesis_parameters.toml` is read by at least one program.
"""
from __future__ import annotations

import ast
import pathlib
import sys

NN = pathlib.Path(__file__).resolve().parents[2]
REPO = NN.parents[1]
SCAN_DIRS = (
    NN / "scripts/pipeline/thesis",
    NN / "scripts/analysis",
)

ALLOWED_REASONS = ("BASE_FACT:", "FORMULA:", "FORMAT:", "EXAMPLE:", "TOLERANCE:", "LOOKS:", "CPP_MIRROR:")

ALLOWED: dict[tuple[str, str], str] = {
    ("05_thesis_dysphonia_calibration.py", "FS"): "BASE_FACT: Coretto audio sample rate (44.1 kHz)",
    ("16_thesis_autoencoder_quality.py", "TOLERANCE"): "TOLERANCE: cross-CPU Poisson float tolerance",
    ("19_thesis_ubm_reference.py", "FS"): "BASE_FACT: Coretto audio sample rate (44.1 kHz)",
    ("19_thesis_ubm_reference.py", "COSINE_VERIFY_TOL"): "TOLERANCE: cosine proof verification tolerance",
    ("19_thesis_ubm_reference.py", "CHANCE"): "FORMULA: random-decision binary EER = 0.5",
    ("20_thesis_pool_choice.py", "SAME_VECTOR"): "TOLERANCE: duplicate-vector detection tolerance",
    ("22_thesis_short_vectors.py", "CLOSE"): "TOLERANCE: tie-proximity criterion (0.01)",
    ("thesis_build_phase01_auth_tables.py", "MAX_TIED_LISTED"): "FORMAT: max tied labels printed in table",
    ("thesis_build_text_numbers.py", "WINDOW_SECONDS"): "BASE_FACT: Coretto voice window length (4 s)",
    ("thesis_grid_status.py", "NEAR_LIMIT"): "LOOKS: dashboard warning fraction (85%)",
    ("thesis_base_facts.py", "PROTOCOL_PAIRS"): "BASE_FACT: BIOMEX-DB Table 1 protocol pairs (140)",
    ("thesis_eeg_band_power.py", "FS"): "BASE_FACT: Coretto EEG sample rate (1024 Hz)",
    ("thesis_eeg_level_effect.py", "TOLERANCE"): "TOLERANCE: cross-CPU Poisson float tolerance",
    ("thesis_initial_firing_rate.py", "BATCH"): "EXAMPLE: probe batch size (64 recordings per draw)",
    ("thesis_initial_firing_rate.py", "PRE_EMPHASIS"): "CPP_MIRROR: kPreEmphasisAlpha = 0.97 (pending step 5)",
    ("thesis_scale_groups_figure.py", "NYQUIST_HZ"): "BASE_FACT: Coretto voice Nyquist (22050 Hz)",
    ("thesis_vector_example.py", "RATE"): "BASE_FACT: Coretto EEG sample rate (1024 Hz)",
}


def test_allowed_reasons_are_valid() -> None:
    bad = [f"{k}: {v}" for k, v in ALLOWED.items() if not v.startswith(ALLOWED_REASONS)]
    assert bad == [], f"Invalid ALLOWED reason categories (INTERNAL_SOLVER forbidden): {bad}"


def test_no_unlisted_hardcoded_numeric_constants() -> None:
    unexpected = []
    for folder in SCAN_DIRS:
        for f in sorted(folder.glob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id.isupper() and not target.id.startswith("_"):
                            if (
                                isinstance(node.value, ast.Constant)
                                and isinstance(node.value.value, (int, float))
                                and not isinstance(node.value.value, bool)
                            ):
                                key = (f.name, target.id)
                                if key not in ALLOWED:
                                    unexpected.append(f"{f.name}:{node.lineno} {target.id} = {node.value.value!r}")
    assert unexpected == [], (
        "New hardcoded uppercase numeric constants found (read from thesis_parameters.toml "
        "or add to ALLOWED with reason):\n  " + "\n  ".join(unexpected)
    )


def test_every_toml_key_is_read_by_a_program_across_repo() -> None:
    sys.path.insert(0, str(NN / "scripts/lib"))
    import thesis_parameters as tp
    p = tp.load()
    blobs = []
    for folder in (*SCAN_DIRS, REPO / "documentation/00-thesis/monography/images"):
        for f in sorted(folder.glob("*.py")):
            blobs.append(f.read_text(encoding="utf-8"))
    blob = "\n".join(blobs)
    unread = [k for k in p.keys() if f'"{k}"' not in blob and f"'{k}'" not in blob]
    assert unread == [], f"TOML keys not read by any program: {unread}"
