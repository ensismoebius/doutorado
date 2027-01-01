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
    ("thesis_log_floor_effect.py", "BLOCK"): "FORMAT: recordings transformed together; only the memory depends on it",
    ("thesis_initial_firing_rate.py", "BATCH"): "EXAMPLE: probe batch size (64 recordings per draw)",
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


def _is_num(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _has_num(node: ast.AST) -> bool:
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_is_num(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return any(_is_num(v) for v in node.values if v is not None)
    return _is_num(node)


def scan_file_constants(path: pathlib.Path) -> list[tuple[str, int, str]]:
    """Return [(name, lineno, kind)] for module-level numeric scalars/containers and numeric function defaults."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper() and not target.id.startswith("_"):
                    if _has_num(node.value):
                        found.append((target.id, node.lineno, type(node.value).__name__))
                elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                    for elt, val in zip(target.elts, node.value.elts):
                        if isinstance(elt, ast.Name) and elt.id.isupper() and _has_num(val):
                            found.append((elt.id, node.lineno, type(val).__name__))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for d in list(args.defaults) + [x for x in args.kw_defaults if x is not None]:
                if _is_num(d):
                    found.append((f"{node.name}()`default`", node.lineno, "default"))
    return found


def test_guard_catches_tuple_and_kwarg_default(tmp_path: pathlib.Path) -> None:
    sample = tmp_path / "bad_sample.py"
    sample.write_text("MY_TUPLE = (1, 2, 3)\n\ndef foo(alpha=0.05):\n    return alpha\n", encoding="utf-8")
    hits = scan_file_constants(sample)
    kinds = {(name, kind) for name, _, kind in hits}
    assert ("MY_TUPLE", "Tuple") in kinds, f"missed tuple constant: {hits}"
    assert ("foo()`default`", "default") in kinds, f"missed kwarg default: {hits}"


def test_no_unused_parameter_bindings() -> None:
    """Fail if any module-level name assigned from _PARAMS.get(...) / _tp.load().get(...) is never used."""
    unused: list[str] = []
    for folder in (*SCAN_DIRS, REPO / "documentation/00-thesis/monography/images"):
        for f in sorted(folder.glob("*.py")):
            src = f.read_text(encoding="utf-8")
            tree = ast.parse(src)
            bound: list[tuple[str, int]] = []
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    val_src = ast.unparse(node.value)
                    if "_PARAMS.get(" in val_src or "_tp.load().get(" in val_src:
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                bound.append((target.id, node.lineno))
            if not bound:
                continue
            counts: dict[str, int] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    counts[node.id] = counts.get(node.id, 0) + 1
            for name, lineno in bound:
                if counts.get(name, 0) == 0:
                    unused.append(f"{f.name}:{lineno} {name}")
    assert unused == [], "Parameter bindings never used anywhere in the file:\n  " + "\n  ".join(unused)


def test_every_toml_key_is_read_by_a_program_across_repo() -> None:
    sys.path.insert(0, str(NN / "scripts/lib"))
    import thesis_parameters as tp
    p = tp.load()
    blobs = []
    for folder in (*SCAN_DIRS, NN / "scripts/lib", REPO / "documentation/00-thesis/monography/images"):
        for f in sorted(folder.glob("*.py")):
            blobs.append(f.read_text(encoding="utf-8"))
    parity_test = NN / "scripts/testing/test_thesis_parameters_cpp_parity.py"
    if parity_test.exists():
        blobs.append(parity_test.read_text(encoding="utf-8"))
    blob = "\n".join(blobs)
    unread = [k for k in p.keys() if f'"{k}"' not in blob and f"'{k}'" not in blob]
    assert unread == [], f"TOML keys not read by any program: {unread}"
