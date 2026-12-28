#!/usr/bin/env python3
"""Shared per-fold window routing helper for meeting01 scripts 02, 03, 04, and 09.

When <nn_root>/results/decisions/window.json exists, its per-(dataset, fold) choices are
MANDATORY (no CLI flag that could be forgotten):
  - M == 256 -> (loso_dir, loso_tag)          (e.g. results/meeting01, meeting01_loso)
  - M != 256 -> (window_dir, f"meeting01_window{M}")  (results/meeting01_window)
When window.json does not exist, every fold uses 256 and a one-line notice is printed.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
DECISION_REL = pathlib.Path("results/decisions/window.json")
IN_USE_WINDOW = 256


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from meeting01_results import ResultsError, fold_files  # noqa: E402


class WindowChoiceError(ResultsError):
    """The choice, or a run it points to, cannot be used."""


def _fingerprint(paths: list[pathlib.Path], root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(f"{p.relative_to(root)}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def load_window_map(choices_path: pathlib.Path, root: pathlib.Path = NN) -> dict[tuple[str, int], int]:
    """Verify window.json SHA-256 and return {(dataset, fold): window_size}."""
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


def default_window_map(results_dir: pathlib.Path | None = None, nn_root: pathlib.Path = NN, quiet: bool = False) -> dict[tuple[str, int], int] | None:
    """Load decisions/window.json next to results_dir (never leaking repo decisions into /tmp tests)."""
    if results_dir is not None:
        base_root = results_dir.resolve().parents[1]
        path = base_root / DECISION_REL
    else:
        base_root = nn_root
        path = nn_root / DECISION_REL
    if not path.is_file():
        if not quiet:
            print(f"[window-routing] no {DECISION_REL}; using {IN_USE_WINDOW} for every fold", file=sys.stderr)
        return None
    return load_window_map(path, root=base_root)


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


def resolve_fold_source(
    dataset: str,
    fold: int,
    loso_dir: pathlib.Path,
    loso_tag: str,
    window_dir: pathlib.Path,
    wmap: dict[tuple[str, int], int] | None,
) -> tuple[pathlib.Path, str, int]:
    """Return (src_dir, src_tag, window_size) for one (dataset, fold)."""
    if wmap is None:
        return loso_dir, loso_tag, IN_USE_WINDOW
    if (dataset, fold) not in wmap:
        raise WindowChoiceError(f"window.json has no entry for {dataset}/fold{fold}")
    m = wmap[(dataset, fold)]
    d, t = route_for_cell(m, loso_dir, loso_tag, window_dir)
    return d, t, m


def routed_fold_files(
    loso_dir: pathlib.Path,
    loso_tag: str,
    suffix_re: str,
    window_dir: pathlib.Path | None = None,
    wmap: dict[tuple[str, int], int] | None = None,
) -> list[tuple[pathlib.Path, str, int, object, pathlib.Path, str, int]]:
    """Return [(path, ds, fold, match, src_dir, src_tag, window_size)] routed per fold.

    When wmap is None, returns every matching file from (loso_dir, loso_tag) with M=256.
    When wmap is provided, routes each (ds, fold) exclusively to its chosen window's folder/tag
    and refuses a missing file for a chosen non-256 fold. A fold at 256 without the file is left out, as it is without
    a choice: check_complete_grid (02_) is what refuses an unfinished main comparison.
    """
    if wmap is None:
        return [(p, ds, f, m, loso_dir, loso_tag, IN_USE_WINDOW)
                for p, ds, f, m in fold_files(loso_dir, loso_tag, suffix_re)]
    if window_dir is None:
        window_dir = loso_dir.parent / "meeting01_window"
    out = []
    cache: dict[tuple[pathlib.Path, str], dict[tuple[str, int], list[tuple]]] = {}
    for (ds, f), win_len in sorted(wmap.items()):
        src_dir, src_tag = route_for_cell(win_len, loso_dir, loso_tag, window_dir)
        key = (src_dir, src_tag)
        if key not in cache:
            grouped: dict[tuple[str, int], list[tuple]] = {}
            for p, d, fd, m in fold_files(src_dir, src_tag, suffix_re):
                grouped.setdefault((d, fd), []).append((p, d, fd, m))
            cache[key] = grouped
        if (ds, f) not in cache[key]:
            if win_len != IN_USE_WINDOW:
                raise WindowChoiceError(
                    f"missing file matching {suffix_re!r} for chosen {ds}/fold{f} at M={win_len} in {src_dir}"
                )
            continue
        for p, d, fd, m in cache[key][(ds, f)]:
            out.append((p, d, fd, m, src_dir, src_tag, win_len))
    return out
