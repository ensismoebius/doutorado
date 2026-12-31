#!/usr/bin/env python3
"""derived_manifest.py -- detect stale derived thesis tables/reports without relying on mtimes.

Records SHA-256 fingerprints of BOTH input result files and output derived files for each
rebuilt group in ONE JSON manifest (`results/thesis/derived_manifest.json`).
- Changing a single digit in any input result invalidates `inputs_sha256`.
- Restoring an older output file (for example `world_eer.csv`) invalidates `outputs_sha256`.

Usage (from software/nn):
    ~/.venv/bin/python scripts/lib/derived_manifest.py --record
    ~/.venv/bin/python scripts/lib/derived_manifest.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from typing import Iterable

NN = pathlib.Path(__file__).resolve().parents[2]
REPO = NN.parents[1]
DEFAULT_MANIFEST = NN / "results/thesis/derived_manifest.json"

# Each entry: (group_name, input_globs_rel_to_nn, output_paths_rel_to_repo, rebuild_cmd)
GROUPS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        "phase00_tables",
        ("results/thesis/phase00/*_summary.json", "results/thesis/p00depth/*_summary.json", "results/thesis/p00neuron/*_summary.json"),
        ("documentation/00-thesis/monography/tables/phase00_hc_voice.csv", "documentation/00-thesis/monography/tables/phase00_ae_voice.csv", "documentation/00-thesis/monography/tables/phase00_pca_voice.csv"),
        "python3 scripts/pipeline/thesis/thesis_build_phase00_paraconsistent_tables.py ...",
    ),
    (
        "phase01_tables",
        ("results/thesis/phase01/*_summary.json",),
        ("documentation/00-thesis/monography/tables/phase01_auth.csv", "documentation/00-thesis/monography/tables/phase01_controls.csv", "documentation/00-thesis/monography/tables/phase01_dysphonia.csv"),
        "python3 scripts/pipeline/thesis/thesis_build_phase01_auth_tables.py --protocol fixed ...",
    ),
    (
        "perfold_tables",
        ("results/thesis/perfold/*_summary.json", "results/thesis/phase01/*_summary.json"),
        ("documentation/00-thesis/monography/tables/perfold_auth.csv", "documentation/00-thesis/monography/tables/perfold_controls.csv", "documentation/00-thesis/monography/tables/perfold_dysphonia.csv"),
        "python3 scripts/pipeline/thesis/thesis_build_phase01_auth_tables.py --protocol per-fold ...",
    ),
    (
        "biomex_tables",
        ("results/thesis/biomex/*_summary.json", "results/thesis/phase01/*_summary.json"),
        ("documentation/00-thesis/monography/tables/biomex_auth.csv", "documentation/00-thesis/monography/tables/biomex_dysphonia.csv"),
        "python3 scripts/pipeline/thesis/thesis_build_biomex_tables.py --protocol fixed ...",
    ),
    (
        "pfbiomex_tables",
        ("results/thesis/pfbiomex/*_summary.json", "results/thesis/perfold/*_summary.json"),
        ("documentation/00-thesis/monography/tables/pfbiomex_auth.csv", "documentation/00-thesis/monography/tables/pfbiomex_dysphonia.csv"),
        "python3 scripts/pipeline/thesis/thesis_build_biomex_tables.py --protocol per-fold ...",
    ),
    (
        "world_analysis",
        ("results/thesis/world/*_summary.json", "results/thesis/bxworld/*_summary.json", "results/thesis/pfworld/*_summary.json", "results/thesis/pfbxworld/*_summary.json"),
        ("software/nn/results/thesis/world_analysis/world_eer.csv", "software/nn/results/thesis/world_analysis/world_eer_perfold.csv", "software/nn/results/thesis/world_analysis/world_floor.json"),
        "python3 scripts/pipeline/thesis/08_thesis_world_analysis.py (fixed & per-fold) && 09_thesis_world_floor.py",
    ),
    (
        "authentication_example",
        ("results/thesis/perfold/*_summary.json", "results/thesis/authentication_example/folds.json"),
        ("documentation/00-thesis/monography/tables/thesis_authentication_example.tex",),
        "python3 scripts/analysis/thesis_authentication_example.py ...",
    ),
    (
        "tdbn_report",
        ("results/thesis/pftdbn/*_summary.json", "results/thesis/perfold/*_summary.json", "results/thesis/pfbiomex/*_summary.json"),
        ("documentation/00-thesis/monography/tables/tdbn_ablation.csv",),
        "python3 scripts/pipeline/thesis/12_thesis_tdbn_ablation_report.py ...",
    ),
    (
        "initial_firing_rate",
        ("src/experiments/thesis/profiles/phase00/p00_ae_snn_*.json",),
        ("software/nn/results/thesis/initial_firing_rate.csv",),
        "python3 scripts/analysis/thesis_initial_firing_rate.py --phase00-profiles src/experiments/thesis/profiles/phase00 --out results/thesis/initial_firing_rate.csv",
    ),
)


def _hash_paths(paths: Iterable[pathlib.Path], base: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        rel = p.relative_to(base).as_posix()
        h.update(f"{rel}\0".encode("utf-8"))
        if not p.is_file():
            h.update(b"<MISSING>\n")
        else:
            h.update(hashlib.sha256(p.read_bytes()).digest())
            h.update(b"\n")
    return h.hexdigest()


def _expand_inputs(nn_root: pathlib.Path, patterns: tuple[str, ...]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for pat in patterns:
        out.extend(sorted(nn_root.glob(pat)))
    return out


def record_manifest(nn_root: pathlib.Path = NN, repo_root: pathlib.Path = REPO,
                    manifest_path: pathlib.Path = DEFAULT_MANIFEST) -> dict:
    entries = {}
    for name, in_pats, out_rels, cmd in GROUPS:
        in_files = _expand_inputs(nn_root, in_pats)
        out_files = [repo_root / r for r in out_rels]
        entries[name] = {
            "inputs": list(in_pats),
            "inputs_sha256": _hash_paths(in_files, nn_root),
            "input_count": len(in_files),
            "outputs": list(out_rels),
            "outputs_sha256": _hash_paths(out_files, repo_root),
            "rebuild_cmd": cmd,
        }
    data = {"version": 1, "groups": entries}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def verify_manifest(nn_root: pathlib.Path = NN, repo_root: pathlib.Path = REPO,
                    manifest_path: pathlib.Path = DEFAULT_MANIFEST) -> list[str]:
    if not manifest_path.is_file():
        return [f"missing derived manifest: {manifest_path} (run derived_manifest.py --record)"]
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for name, entry in sorted(data.get("groups", {}).items()):
        in_files = _expand_inputs(nn_root, tuple(entry["inputs"]))
        cur_in = _hash_paths(in_files, nn_root)
        if cur_in != entry["inputs_sha256"]:
            errors.append(
                f"{name}: input results changed (hash mismatch) — rerun: {entry['rebuild_cmd']}"
            )
        out_files = [repo_root / r for r in entry["outputs"]]
        cur_out = _hash_paths(out_files, repo_root)
        if cur_out != entry["outputs_sha256"]:
            errors.append(
                f"{name}: derived output file changed or outdated (hash mismatch) — rerun: {entry['rebuild_cmd']}"
            )
    return errors


def require_fresh(nn_root: pathlib.Path = NN, repo_root: pathlib.Path = REPO,
                  manifest_path: pathlib.Path = DEFAULT_MANIFEST) -> None:
    errs = verify_manifest(nn_root=nn_root, repo_root=repo_root, manifest_path=manifest_path)
    if errs:
        raise RuntimeError(
            "outdated derived thesis files detected:\n  "
            + "\n  ".join(errs)
            + "\nRun the listed command(s) and update derived_manifest.json."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true", help="record SHA-256 manifest of current inputs and outputs")
    ap.add_argument("--check", action="store_true", help="verify current inputs and outputs against manifest")
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()
    t0 = time.monotonic()
    if args.record:
        data = record_manifest(manifest_path=args.manifest)
        print(f"[derived-manifest] recorded {len(data['groups'])} groups -> {args.manifest} ({time.monotonic() - t0:.2f}s)")
        return 0
    if args.check:
        errs = verify_manifest(manifest_path=args.manifest)
        if errs:
            print("\n".join(f"STALE  {e}" for e in errs), file=sys.stderr)
            return 1
        print(f"[derived-manifest] OK ({time.monotonic() - t0:.2f}s)")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
