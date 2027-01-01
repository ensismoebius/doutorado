#!/usr/bin/env python3
"""derived_manifest.py -- measure real inputs/outputs via sys.addaudithook (no guessed lists).

Design:
- `track()` installed at program startup records every file opened via `open` inside the repo
  (excluding `.py`, `.pyc`, `__pycache__`, `.git`, the build folder, the manifest itself, and files written then
  read back during the same run). External `.sqlite` databases are recorded by `(name, size)`.
- `record(name)` at program exit hashes all measured inputs and outputs, records the count of
  `*_summary.json` files per directory read (so adding a new result file is caught), and saves
  the command that rebuilds it from the repository root. Zero inputs or zero outputs raises RuntimeError.
- Of `thesis_parameters.toml` it stores the values the program read, not the hash of the file: changing one parameter
  makes outdated only the tables that depend on it, and changing a comment none.
- A program that reads old results from the git history declares them (`record(name, history=["<commit>:<path>"])`), because
  git, not the program, opens those files. The full commit hash is stored; it cannot change, so `--check` has nothing to compare.
- `--check` verifies input hashes, output hashes, directory `*_summary.json` counts, AND
  chapter table coverage (`\\csvreader`, `\\Phaseonetable`, `\\input{tables/...}`).
  `PENDING_TABLES` entries emit a warning instead of failing or passing in silence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Iterable

NN = pathlib.Path(__file__).resolve().parents[2]
REPO = NN.parents[1]
CHAPTERS_DIR = REPO / "documentation/00-thesis/monography/chapters"
VERSION = 4
PARAMETERS = "software/nn/src/experiments/thesis/thesis_parameters.toml"
DEFAULT_MANIFEST = NN / "results/thesis/derived_manifest.json"

STATIC_TABLES: dict[str, str] = {
    "documentation/00-thesis/monography/tables/packetWaveletExample.tex": "STATIC: hand-written conceptual table",
    "documentation/00-thesis/monography/tables/regularWaveletExample.tex": "STATIC: hand-written conceptual table",
    "documentation/00-thesis/monography/tables/someWaveletsProperties.tex": "STATIC: hand-written literature properties table",
}

PENDING_TABLES: dict[str, str] = {}

_TABLE_REF_RE = re.compile(
    r"(?:\\csvreader(?:\[[^\]]*\])?|\\Phaseonetable(?:\[[^\]]*\])?|\\input)\s*\{([^}]*tables/[^}]+)\}"
)

_HOOK_INSTALLED = False
_TRACKING = False
_READS: set[pathlib.Path] = set()
_WRITES: set[pathlib.Path] = set()
_WRITES_OUTSIDE: set[pathlib.Path] = set()
_EXTERNAL: dict[str, int] = {}
_REPO_RESOLVED = REPO.resolve()
_MANIFEST_RESOLVED = DEFAULT_MANIFEST.resolve()
_BUILD_RESOLVED = (NN / "out").resolve()


def _is_ignored(p: pathlib.Path) -> bool:
    parts = p.parts
    if "__pycache__" in parts or ".git" in parts:
        return True
    if p.suffix in {".py", ".pyc", ".pyo", ".so"}:
        return True
    if p == _MANIFEST_RESOLVED or p.name == "derived_manifest.json":
        return True
    if p.is_relative_to(_BUILD_RESOLVED):  # compiled programs: not in git, so another clone could never match their hash
        return True
    return False


def _audit_hook(event: str, args: tuple) -> None:
    if not _TRACKING or event != "open":
        return
    raw_path, mode, flags = args
    if not isinstance(raw_path, (str, bytes, os.PathLike)):
        return
    try:
        p = pathlib.Path(os.fsdecode(raw_path))
        if not p.is_absolute():
            p = pathlib.Path.cwd() / p
        p = p.resolve()
    except OSError:
        return
    if _is_ignored(p):
        return
    is_write = False
    if isinstance(mode, str):
        is_write = any(c in mode for c in ("w", "a", "x", "+"))
    elif isinstance(flags, int):
        is_write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    try:
        p.relative_to(_REPO_RESOLVED)
        in_repo = True
    except ValueError:
        in_repo = False
    if not in_repo:
        if not is_write and p.suffix == ".sqlite" and p.is_file():
            _EXTERNAL[p.name] = p.stat().st_size
        if is_write:
            _WRITES_OUTSIDE.add(p)
        return
    if is_write:
        _WRITES.add(p)
    else:
        if p not in _WRITES and p.is_file():
            _READS.add(p)


def track() -> None:
    """Start recording every file opened by this process via sys.addaudithook."""
    global _HOOK_INSTALLED, _TRACKING
    _READS.clear()
    _WRITES.clear()
    _WRITES_OUTSIDE.clear()
    _EXTERNAL.clear()
    _TRACKING = True
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True


def _rel_posix(p: pathlib.Path, base: pathlib.Path) -> str:
    try:
        return p.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _repo_relative_cmd(argv: list[str] | None = None) -> str:
    """The command to paste in the repository root: it enters the folder the program ran in, because relative arguments start there."""
    repo, home, here = str(REPO.resolve()), str(pathlib.Path.home().resolve()), str(pathlib.Path.cwd())
    cleaned = []
    for tok in list(sys.argv if argv is None else argv):
        if tok == repo or tok.startswith(repo + "/"):
            cleaned.append(shlex.quote(os.path.relpath(tok, here)))
        elif tok.startswith(home + "/"):
            cleaned.append("~/" + shlex.quote(tok[len(home) + 1:]))
        else:
            cleaned.append(shlex.quote(tok))
    if cleaned and cleaned[0].endswith(".py"):
        cleaned.insert(0, "~/.venv/bin/python")
    folder = os.path.relpath(here, repo)
    return ("" if folder == "." else f"cd {shlex.quote(folder)} && ") + " ".join(cleaned)


def _parameters_read(repo_root: pathlib.Path, in_set: set[pathlib.Path]) -> dict[str, Any]:
    """The thesis parameters this process read; their file leaves in_set, because the values say it better."""
    module = sys.modules.get("thesis_parameters")
    if module is None:
        return {}
    in_set.discard((repo_root / PARAMETERS).resolve())
    return dict(sorted(module.READ.items()))


def _changed_parameters(stored: dict[str, Any], repo_root: pathlib.Path) -> list[str]:
    """What changed among the parameters a table was made with, one text per parameter."""
    if not stored:
        return []
    from thesis_parameters import current_values
    now = current_values(repo_root / PARAMETERS)
    return [f"{key} {value} -> {now.get(key, '<removed>')}" for key, value in stored.items() if key not in now or now[key] != value]


def _hash_paths(paths: Iterable[pathlib.Path], base: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(set(paths), key=lambda x: _rel_posix(x, base)):
        rel = _rel_posix(p, base)
        h.update(f"{rel}\0".encode("utf-8"))
        if not p.is_file():
            h.update(b"<MISSING>\n")
        else:
            h.update(hashlib.sha256(p.read_bytes()).digest())
            h.update(b"\n")
    return h.hexdigest()


def _full_commit(source: str, repo_root: pathlib.Path) -> str:
    """'<commit>:<path>' with the whole commit hash; an error when that commit does not hold that path."""
    commit, _, path = source.partition(":")
    if not path:
        raise RuntimeError(f"history source {source!r}: write it as <commit>:<path>")
    found = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--verify", f"{commit}^{{commit}}"], capture_output=True, text=True)
    if found.returncode != 0:
        raise RuntimeError(f"history source {source!r}: commit not in this clone")
    full = found.stdout.strip()
    if subprocess.run(["git", "-C", str(repo_root), "cat-file", "-e", f"{full}:{path}"], capture_output=True).returncode != 0:
        raise RuntimeError(f"history source {source!r}: path not in that commit")
    return f"{full}:{path}"


def _summary_dir_counts(paths: Iterable[pathlib.Path], base: pathlib.Path) -> dict[str, int]:
    dirs: set[pathlib.Path] = set()
    for p in paths:
        if p.name.endswith("_summary.json"):
            dirs.add(p.parent)
    return {
        _rel_posix(d, base): len(list(d.glob("*_summary.json")))
        for d in sorted(dirs, key=lambda x: _rel_posix(x, base))
        if d.is_dir()
    }


def record(
    name: str,
    *,
    command: str | None = None,
    history: Iterable[str] = (),
    manifest_path: pathlib.Path = DEFAULT_MANIFEST,
    repo_root: pathlib.Path = REPO,
) -> dict | None:
    """Record measured inputs (from track()), outputs, and summary counts. No hand-made lists.

    A run that wrote only outside the repository (a test, a trial in another folder) made no table of the thesis: it says so and
    returns None, and the stored entry of `name` stays as it is."""
    global _TRACKING
    was_tracking = _TRACKING
    _TRACKING = False
    try:
        if not was_tracking:
            raise RuntimeError(f"derived_manifest.record({name!r}): track() must be called before reading inputs")
        in_set = set(_READS - _WRITES)
        parameters = _parameters_read(repo_root, in_set)
        in_paths = sorted(in_set)
        out_paths = sorted(p for p in _WRITES if p.is_file())
        old_sources = [_full_commit(source, repo_root) for source in history]

        if not out_paths and _WRITES_OUTSIDE:
            print(f"[derived-manifest] {name}: written outside the repository, not recorded", file=sys.stderr)
            return None
        if not in_paths and not parameters and not old_sources:
            raise RuntimeError(f"derived_manifest.record({name!r}): zero inputs recorded — refusing empty entry")
        if not out_paths:
            raise RuntimeError(f"derived_manifest.record({name!r}): zero outputs recorded — refusing empty entry")

        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            data = {"version": VERSION, "groups": {}}
        data["version"] = VERSION
        entry = {
            "inputs": sorted({_rel_posix(p, repo_root) for p in in_paths}),
            "inputs_sha256": _hash_paths(in_paths, repo_root),
            "outputs": sorted({_rel_posix(p, repo_root) for p in out_paths}),
            "outputs_sha256": _hash_paths(out_paths, repo_root),
            "parameters": parameters,
            "summary_counts": _summary_dir_counts(in_paths, repo_root),
            "external": dict(sorted(_EXTERNAL.items())),
            "rebuild_cmd": command if command is not None else _repo_relative_cmd(),
        }
        if old_sources:
            entry["history"] = old_sources
        data.setdefault("groups", {})[name] = entry
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return entry
    finally:
        if was_tracking:
            _TRACKING = True


def referenced_chapter_tables(chapters_dir: pathlib.Path = CHAPTERS_DIR, repo_root: pathlib.Path = REPO) -> set[str]:
    found: set[str] = set()
    if not chapters_dir.is_dir():
        return found
    for tex in sorted(chapters_dir.glob("*.tex")):
        for m in _TABLE_REF_RE.finditer(tex.read_text(encoding="utf-8")):
            raw = m.group(1).strip()
            if "{" in raw or "#" in raw:
                continue
            if raw.startswith("tables/"):
                rel = f"documentation/00-thesis/monography/{raw}"
            else:
                idx = raw.find("tables/")
                rel = f"documentation/00-thesis/monography/{raw[idx:]}" if idx >= 0 else raw
            if not rel.endswith((".csv", ".tex")):
                if (repo_root / f"{rel}.tex").is_file():
                    rel += ".tex"
                elif (repo_root / f"{rel}.csv").is_file():
                    rel += ".csv"
            found.add(rel)
    return found


def verify_manifest(
    repo_root: pathlib.Path = REPO,
    manifest_path: pathlib.Path = DEFAULT_MANIFEST,
    chapters_dir: pathlib.Path = CHAPTERS_DIR,
    check_coverage: bool = True,
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    if not manifest_path.is_file():
        return ([f"missing derived manifest: {manifest_path}"], [])
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []
    covered_outputs: set[str] = set()
    for name, entry in sorted(data.get("groups", {}).items()):
        in_files = [repo_root / r for r in entry["inputs"]]
        if _hash_paths(in_files, repo_root) != entry["inputs_sha256"]:
            errors.append(f"{name}: input results changed (hash mismatch) — rerun: {entry['rebuild_cmd']}")
        changed = _changed_parameters(entry["parameters"], repo_root)
        if changed:
            errors.append(f"{name}: parameter changed ({'; '.join(changed)}) — rerun: {entry['rebuild_cmd']}")
        for rel_dir, expected_cnt in sorted(entry.get("summary_counts", {}).items()):
            d = repo_root / rel_dir
            cur_cnt = len(list(d.glob("*_summary.json"))) if d.is_dir() else -1
            if cur_cnt != expected_cnt:
                errors.append(
                    f"{name}: summary file count in {rel_dir} changed ({expected_cnt} -> {cur_cnt}) — rerun: {entry['rebuild_cmd']}"
                )
        out_files = [repo_root / r for r in entry["outputs"]]
        if _hash_paths(out_files, repo_root) != entry["outputs_sha256"]:
            errors.append(f"{name}: derived output changed or outdated (hash mismatch) — rerun: {entry['rebuild_cmd']}")
        covered_outputs.update(entry["outputs"])

    if check_coverage:
        known = covered_outputs | set(STATIC_TABLES)
        for rel in sorted(referenced_chapter_tables(chapters_dir=chapters_dir, repo_root=repo_root)):
            if rel in PENDING_TABLES:
                warnings.append(f"PENDING {rel}: {PENDING_TABLES[rel]}")
            elif rel not in known:
                errors.append(
                    f"uncovered table referenced by chapter: {rel} (record it via derived_manifest.track()/record() or add to STATIC_TABLES)"
                )
    return errors, warnings


def require_fresh(
    repo_root: pathlib.Path = REPO,
    manifest_path: pathlib.Path = DEFAULT_MANIFEST,
    chapters_dir: pathlib.Path = CHAPTERS_DIR,
    check_coverage: bool = True,
) -> None:
    errs, warns = verify_manifest(
        repo_root=repo_root,
        manifest_path=manifest_path,
        chapters_dir=chapters_dir,
        check_coverage=check_coverage,
    )
    for w in warns:
        print(f"[derived-manifest] WARNING: {w}", file=sys.stderr)
    if errs:
        raise RuntimeError(
            "outdated or uncovered derived thesis files:\n  "
            + "\n  ".join(errs)
            + "\nRun the listed command(s) to refresh them."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify recorded hashes, counts, and chapter coverage")
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--no-coverage", action="store_true", help="skip checking chapter table references")
    args = ap.parse_args()
    if not args.check:
        ap.print_help()
        return 2
    t0 = time.monotonic()
    errs, warns = verify_manifest(manifest_path=args.manifest, check_coverage=not args.no_coverage)
    for w in warns:
        print(f"WARN   {w}", file=sys.stderr)
    if errs:
        print("\n".join(f"STALE  {e}" for e in errs), file=sys.stderr)
        return 1
    print(f"[derived-manifest] OK ({time.monotonic() - t0:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
