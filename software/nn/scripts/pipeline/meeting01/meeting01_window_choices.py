#!/usr/bin/env python3
"""Optional per-fold window routing helper for meeting01 scripts 02, 03, 04, and 09.

When --window-choices is omitted, scripts keep reading a single (results_dir, run_tag) unchanged.
When --window-choices <results/decisions/window.json> is supplied, this verifies the file's
SHA-256 against its inputs and maps each (dataset, fold) to its chosen window_size, routing
M == 256 to (loso_dir, "meeting01_loso") and any other M to (window_dir, f"meeting01_window{M}").
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
IN_USE_WINDOW = 256


class WindowChoiceError(RuntimeError):
    pass


def _fingerprint(paths: list[pathlib.Path], root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(f"{p.relative_to(root)}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def load_window_map(choices_path: pathlib.Path, root: pathlib.Path = NN) -> dict[tuple[str, int], int]:
    """Verify window.json and return {(dataset, fold): window_size}."""
    if not choices_path.is_file():
        raise WindowChoiceError(f"missing window choices file: {choices_path}")
    data = json.loads(choices_path.read_text(encoding="utf-8"))
    if data.get("decision") != "window":
        raise WindowChoiceError(f"{choices_path}: expected decision='window', got {data.get('decision')!r}")
    inputs = [root / rel for rel in data.get("inputs", [])]
    missing = [str(p) for p in inputs if not p.is_file()]
    if not inputs or missing:
        raise WindowChoiceError(f"{choices_path}: missing input(s): {missing[:3]}")
    if _fingerprint(inputs, root) != data.get("inputs_sha256"):
        raise WindowChoiceError(f"{choices_path}: inputs_sha256 mismatch (stale decision file)")
    out: dict[tuple[str, int], int] = {}
    for cell, val in data.get("cells", {}).items():
        ds, fold_str = cell.split("/")
        fold = int(fold_str.removeprefix("fold"))
        out[(ds, fold)] = int(val["window_size"])
    if not out:
        raise WindowChoiceError(f"{choices_path}: empty cells map")
    return out


def route_for_cell(
    window_size: int,
    loso_dir: pathlib.Path,
    loso_tag: str,
    window_dir: pathlib.Path,
) -> tuple[pathlib.Path, str]:
    """Return (results_dir, run_tag) for a chosen window length."""
    if window_size == IN_USE_WINDOW:
        return loso_dir, loso_tag
    return window_dir, f"meeting01_window{window_size}"
