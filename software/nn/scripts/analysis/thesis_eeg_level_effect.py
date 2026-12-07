#!/usr/bin/env python3
"""What the per-signal DTWPT level did to the EEG authentication cells (ch. 9).

WHY. Phase 00 chose the EEG levels (pronounced 2, imagined 3) because they lower D_penalized,
and every EEG phase was re-run at them (2026-12-03). Whether that lowered the EER is a
separate question the thesis answers with numbers, so the level-4 EER of each EEG cell is
read from the commit that still held the level-4 results, next to the current one.

WHAT. For each phase (phase01, biomex, perfold, pfbiomex), the mean EER of every EEG cell of
the main grid and the controls (DSNN, ANN, cosine; the extractor-comparison cells are left
out: cmp-hc repeats the DSNN cells in the per-fold phases, cmp-ae/cmp-pca do not read the
DTWPT), from the significance files (`mean_ref` / `mean_cond`, metric eer), at --ref (level 4)
and in --results (now). One CSV row per cell; thesis_build_text_numbers.py reads it (keys
lvl.eer.*). A cell present in one version and not the other is refused.

Usage (from software/nn):
    python3 scripts/analysis/thesis_eeg_level_effect.py --ref 8f362c196 \
        --results results/thesis --out results/thesis/eeg_level_effect.csv
"""
import argparse
import csv
import glob
import io
import os
import re
import subprocess

PHASES = ("phase01", "biomex", "perfold", "pfbiomex")
CELL = re.compile(r"^e05_(p01|bx01|pf01|pfbx01)_(dsnn|ann|cosine)_(eegpron|eegimag)_(dep|indep)")


def eeg_cells(rows):
    out = {}
    for r in rows:
        if r["metric"] != "eer":
            continue
        for cell, mean in ((r["reference"], r["mean_ref"]), (r["condition"], r["mean_cond"])):
            if CELL.match(cell):
                if cell in out and out[cell] != float(mean):
                    raise SystemExit(f"{cell}: two different means in one version")
                out[cell] = float(mean)
    return out


def git(*args):
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         check=True).stdout.strip()
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=top).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True, help="the commit that holds the level-4 results")
    ap.add_argument("--results", required=True, help="results/thesis (the current results)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nn = os.path.relpath(os.path.abspath("."), git("rev-parse", "--show-toplevel").strip())
    rows = []
    for phase in PHASES:
        base = f"{nn}/{args.results}/{phase}"
        old = {}
        for name in git("ls-tree", "--name-only", f"{args.ref}:{base}/").split():
            if name.startswith("significance_"):
                old.update(eeg_cells(csv.DictReader(io.StringIO(git("show", f"{args.ref}:{base}/{name}")))))
        new = {}
        for path in glob.glob(os.path.join(args.results, phase, "significance_*.csv")):
            with open(path, newline="") as fh:
                new.update(eeg_cells(csv.DictReader(fh)))
        if not old or set(old) != set(new):
            raise SystemExit(f"{phase}: the EEG cells differ between {args.ref} and {args.results} "
                             f"({sorted(set(old) ^ set(new))}); regenerate the significance files")
        for cell in sorted(old):
            rows.append([phase, cell, f"{old[cell]:.6f}", f"{new[cell]:.6f}"])
            print(f"{phase:9s} {cell:40s} {old[cell]:.4f} -> {new[cell]:.4f}")
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "cell", "eer_level4", "eer_now"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
