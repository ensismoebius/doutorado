#!/usr/bin/env python3
"""Measure historical facts directly from git commits and write results/thesis/historical_facts.csv.

Commits read (fails loudly if absent from the clone):
1. 1acda4abe: software/nn/results/phase00/*hc_*_eeg_rep*_paraconsistent.csv (414 files)
   EEG in three scales (bark, mel, lfcc) across 46 (wavelet, category) pairs x 3 repetitions.
2. c0607e33b: software/nn/results/thesis/phase01/*cmp-{ae,pca}_*_summary.json (36 files)
   Discarded block-mean input: mean EER of 3 repetitions per configuration for AE, PCA, and both.

Writes results/thesis/historical_facts.csv with columns: key,value,commit,path_pattern,description.
All floating-point values are stored at full precision (`repr`) so rounding happens only once in the builder.
It needs the whole git history: a shallow clone does not have these commits, and the script stops.

Usage (from software/nn):
    python3 scripts/analysis/thesis_historical_facts.py
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[1]
REPO = NN.parents[1]
OUT_CSV = NN / "results/thesis/historical_facts.csv"

COMMIT_EEG_SCALES = "1acda4abe"
PAT_EEG_SCALES = "software/nn/results/phase00/*hc_*_eeg_rep*_paraconsistent.csv"
COMMIT_BLOCK_MEAN = "c0607e33b"
PAT_BLOCK_MEAN = "software/nn/results/thesis/phase01/*cmp-{ae,pca}_*_summary.json"

_EEG_RE = re.compile(r"p00_hc_([^_]+)_(bark|mel|lfcc)_(c\d+)_eeg_rep(\d+)_paraconsistent\.csv$")
_BM_RE = re.compile(r"p01_(cmp-(ae|pca)_[^_]+_[^_]+)_rep(\d+)_summary\.json$")


def fail(msg: str) -> None:
    sys.exit(f"[historical-facts] ERROR: {msg}")


def ensure_commit(commit: str) -> None:
    r = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        fail(f"commit {commit} not found in clone {REPO}")


def archive_dir(commit: str, subdir: str, dest: pathlib.Path) -> None:
    proc = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", commit, subdir],
        capture_output=True,
    )
    if proc.returncode != 0:
        fail(f"git archive failed for {commit}:{subdir}: {proc.stderr.decode('utf-8', 'replace')}")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        tf.extractall(dest)


def measure_eeg_three_scales(tmp: pathlib.Path) -> list[tuple[str, str, str, str, str]]:
    ensure_commit(COMMIT_EEG_SCALES)
    base = tmp / "eeg_scales"
    base.mkdir(parents=True, exist_ok=True)
    archive_dir(COMMIT_EEG_SCALES, "software/nn/results/phase00", base)
    folder = base / "software/nn/results/phase00"
    by_pair_rep: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    n_files = 0
    for p in sorted(folder.glob("*hc_*_eeg_rep*_paraconsistent.csv")):
        m = _EEG_RE.search(p.name)
        if not m:
            fail(f"unexpected EEG scale CSV filename: {p.name}")
        wavelet, scale, cat, rep = m.groups()
        with p.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) != 1:
            fail(f"{p.name}: expected 1 row, got {len(rows)}")
        by_pair_rep[(wavelet, cat, rep)][scale] = float(rows[0]["d_truth"])
        n_files += 1
    if n_files != 414:
        fail(f"expected 414 EEG scale CSVs in {COMMIT_EEG_SCALES}, got {n_files}")

    pair_diffs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (wavelet, cat, rep), scales in sorted(by_pair_rep.items()):
        if set(scales) != {"bark", "mel", "lfcc"}:
            fail(f"{wavelet}/{cat}/rep{rep}: missing scale(s), got {sorted(scales)}")
        vals = list(scales.values())
        pair_diffs[(wavelet, cat)].append(max(vals) - min(vals))

    n_pairs = len(pair_diffs)
    n_equal = sum(1 for ds in pair_diffs.values() if max(ds) == 0.0)
    diff_wavelets = sorted({w for (w, _), ds in pair_diffs.items() if max(ds) > 0.0})
    nonzero = [d for ds in pair_diffs.values() for d in ds if d > 0.0]
    min_diff = min(nonzero) if nonzero else 0.0
    max_diff = max(nonzero) if nonzero else 0.0
    return [
        ("hist.eeg_scales.files", str(n_files), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "EEG scale CSV count"),
        ("hist.eeg_scales.pairs", str(n_pairs), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Wavelet x category pairs"),
        ("hist.eeg_scales.pairs_equal", str(n_equal), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Pairs with zero max-min d_truth diff"),
        ("hist.eeg_scales.pairs_differ", str(n_pairs - n_equal), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Pairs with nonzero d_truth diff"),
        ("hist.eeg_scales.diff_wavelets", ",".join(diff_wavelets), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Wavelet(s) with nonzero diff"),
        ("hist.eeg_scales.diff_min", repr(min_diff), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Smallest nonzero max-min d_truth diff"),
        ("hist.eeg_scales.diff_max", repr(max_diff), COMMIT_EEG_SCALES, PAT_EEG_SCALES, "Largest nonzero max-min d_truth diff"),
    ]


def measure_block_mean_eer(tmp: pathlib.Path) -> list[tuple[str, str, str, str, str]]:
    ensure_commit(COMMIT_BLOCK_MEAN)
    base = tmp / "block_mean"
    base.mkdir(parents=True, exist_ok=True)
    archive_dir(COMMIT_BLOCK_MEAN, "software/nn/results/thesis/phase01", base)
    folder = base / "software/nn/results/thesis/phase01"
    by_cfg: dict[tuple[str, str], list[float]] = defaultdict(list)
    loss_by_fam_mod: dict[tuple[str, str], list[float]] = defaultdict(list)
    class_counts: set[int] = set()
    n_files = 0
    for p in sorted([*folder.glob("*cmp-ae_*_summary.json"), *folder.glob("*cmp-pca_*_summary.json")]):
        m = _BM_RE.search(p.name)
        if not m:
            fail(f"unexpected block-mean summary JSON filename: {p.name}")
        cfg, family, _rep = m.groups()
        data = json.loads(p.read_text(encoding="utf-8"))
        res0 = data["results"][0]
        eer = float(res0["mean_eer"])
        by_cfg[(family, cfg)].append(eer)
        mod = "voice" if "_voice_" in cfg else "eeg"
        for fm in res0["fold_models"]:
            loss_by_fam_mod[(family, mod)].append(float(fm["final_train_loss"]))
            if "train_classes" in fm:
                class_counts.add(int(fm["train_classes"]))
            elif "num_classes" in fm:
                class_counts.add(int(fm["num_classes"]))
            elif "train_speakers" in fm:
                class_counts.add(len(fm["train_speakers"]))
        n_files += 1
    if n_files != 36:
        fail(f"expected 36 block-mean summary JSONs in {COMMIT_BLOCK_MEAN}, got {n_files}")

    ae_means = [statistics.fmean(v) for (fam, _), v in sorted(by_cfg.items()) if fam == "ae"]
    pca_means = [statistics.fmean(v) for (fam, _), v in sorted(by_cfg.items()) if fam == "pca"]
    all_means = ae_means + pca_means
    rows = [
        ("hist.block_mean.files", str(n_files), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Block-mean summary JSON count"),
        ("hist.block_mean.configs", str(len(all_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Block-mean configuration count"),
        ("hist.block_mean.ae.eer_min", repr(min(ae_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Min mean EER across AE configs"),
        ("hist.block_mean.ae.eer_max", repr(max(ae_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Max mean EER across AE configs"),
        ("hist.block_mean.pca.eer_min", repr(min(pca_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Min mean EER across PCA configs"),
        ("hist.block_mean.pca.eer_max", repr(max(pca_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Max mean EER across PCA configs"),
        ("hist.block_mean.all.eer_min", repr(min(all_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Min mean EER across AE+PCA configs"),
        ("hist.block_mean.all.eer_max", repr(max(all_means)), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Max mean EER across AE+PCA configs"),
        ("hist.block_mean.ae.voice.final_train_loss", repr(statistics.fmean(loss_by_fam_mod[("ae", "voice")])), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Mean final train loss (AE, voice)"),
        ("hist.block_mean.pca.voice.final_train_loss", repr(statistics.fmean(loss_by_fam_mod[("pca", "voice")])), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Mean final train loss (PCA, voice)"),
        ("hist.block_mean.ae.eeg.final_train_loss", repr(statistics.fmean(loss_by_fam_mod[("ae", "eeg")])), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Mean final train loss (AE, EEG)"),
        ("hist.block_mean.pca.eeg.final_train_loss", repr(statistics.fmean(loss_by_fam_mod[("pca", "eeg")])), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Mean final train loss (PCA, EEG)"),
    ]
    if len(class_counts) == 1:
        rows.append(("hist.block_mean.train_classes", str(next(iter(class_counts))), COMMIT_BLOCK_MEAN, PAT_BLOCK_MEAN, "Training speaker classes per fold"))
    return rows


def main() -> int:
    lib_dir = str(NN / "scripts/lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import derived_manifest as _dm  # noqa: E402
    _dm.track()
    with tempfile.TemporaryDirectory(prefix="hist_facts_") as td:
        tmp = pathlib.Path(td)
        rows = measure_eeg_three_scales(tmp) + measure_block_mean_eer(tmp)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "value", "commit", "path_pattern", "description"])
        w.writerows(rows)
    print(f"[historical-facts] wrote {len(rows)} rows -> {OUT_CSV}")
    for r in rows:
        print(f"  {r[0]} = {r[1]}")
    _dm.record(
        "historical_facts",
        history=[
            f"{COMMIT_EEG_SCALES}:software/nn/results/phase00",
            f"{COMMIT_BLOCK_MEAN}:software/nn/results/thesis/phase01",
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
