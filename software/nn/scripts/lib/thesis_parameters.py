#!/usr/bin/env python3
"""Strict reader for `src/experiments/thesis/thesis_parameters.toml`.

Rules:
- Uses stdlib `tomllib` (Python 3.11+); scripts sent to the cluster never read the TOML.
- No defaults, no fallbacks: missing or unknown keys exit non-zero.
- Tracks accessed keys so tests can verify no key is orphaned.
- `READ` holds every value handed out in this process: derived_manifest.py stores them, so a table is outdated only when a
  parameter that its program read changed.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    sys.exit("[thesis-params] tomllib is required (Python 3.11+). Cluster scripts read generated JSON profiles only.")

DEFAULT_TOML = pathlib.Path(__file__).resolve().parents[2] / "src/experiments/thesis/thesis_parameters.toml"
READ: dict[str, Any] = {}
ALLOWED_ROOTS = frozenset({"experiment", "report"})


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, full))
        else:
            out[full] = v
    return out


class ThesisParameters:
    """Loaded parameter table with strict lookup and usage tracking."""

    def __init__(self, path: pathlib.Path, data: dict[str, Any]) -> None:
        self.path = path
        unknown_roots = set(data) - ALLOWED_ROOTS
        if unknown_roots:
            sys.exit(f"[thesis-params] {path}: unknown top-level table(s) {sorted(unknown_roots)}; allowed: {sorted(ALLOWED_ROOTS)}")
        self._flat = _flatten(data)
        self._used: set[str] = set()

    def get(self, key: str) -> Any:
        if key not in self._flat:
            sys.exit(f"[thesis-params] {self.path}: missing required key '{key}'")
        self._used.add(key)
        READ[key] = self._flat[key]
        return self._flat[key]

    def keys(self, prefix: str = "") -> list[str]:
        if not prefix:
            return sorted(self._flat)
        p = prefix if prefix.endswith(".") else prefix + "."
        return sorted(k for k in self._flat if k.startswith(p))

    def unused(self, prefix: str = "") -> list[str]:
        return [k for k in self.keys(prefix) if k not in self._used]

    def as_dict(self) -> dict[str, Any]:
        READ.update(self._flat)
        return dict(self._flat)


def current_values(path: pathlib.Path = DEFAULT_TOML) -> dict[str, Any]:
    """Every value of the file now, without counting as read."""
    with path.open("rb") as f:
        return _flatten(tomllib.load(f))


def load(path: pathlib.Path = DEFAULT_TOML) -> ThesisParameters:
    if not path.exists():
        sys.exit(f"[thesis-params] missing parameter file: {path}")
    with path.open("rb") as f:
        data = tomllib.load(f)
    return ThesisParameters(path, data)
