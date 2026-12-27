#!/usr/bin/env python3
"""Where the power of the thesis EEG lies, and what that means for its 32 Hz sub-bands.

WHY. The handcrafted EEG features are descriptors of DTWPT sub-bands at 1024 Hz: 4 of 128 Hz
for the pronounced EEG (level 2), 8 of 64 Hz for the imagined EEG (level 3); level 4 (16 of
32 Hz) is the voice's level and the one the level sweep started from. Whether the 50 Hz mains line, the classic rhythms or nothing at all
sits in each sub-band decides what those features can carry. This script measures it on
the distributed database instead of assuming it (scipy only, none of the C++).

WHAT. Welch spectrum (1 Hz bins) of every trial, mean over the six channels and over all
trials; prints the level at chosen frequencies relative to the 8-12 Hz (alpha) level, the
share of power per range, the number of trials the database flags with a blink, and the median
energy (sum of squares, compute_energy() of the C++) of an EEG and of a voice recording, which
ch. 4 quotes to explain why features that are not standardised fail on the EEG. The CSV
holds all of them, one row per quantity; thesis_build_text_numbers.py reads it (keys eegpow.*).

Measured 2026-11-12 on the 9315 trials: -30 dB at 46 Hz, -58 dB at 50 Hz, -87 dB at 54 Hz
(consistent with the FIR band-pass of 2-40 Hz the database authors apply,
Pressel Coretto et al., SPIE 2017); 98.1% of the power below
32 Hz (sub-band 0), 1.9% in 32-64 Hz (sub-band 1), ~0 above 64 Hz; 2653 trials flagged
with a blink.
"""
import argparse
import csv
import os
import sqlite3

import numpy as np
from scipy.signal import welch

FS = 1024.0
CHANNELS = ("F3", "F4", "C3", "C4", "P3", "P4")
PROBES = (1, 2, 4, 8, 10, 12, 16, 20, 25, 30, 35, 40, 44, 46, 48, 50, 52, 54, 60, 64, 100, 200, 500)
# The first sub-band of each DTWPT level the thesis uses on the EEG (Nyquist 512 Hz): level 4
# 0-32 Hz, level 3 (imagined EEG) 0-64 Hz, level 2 (pronounced EEG) 0-128 Hz.
RANGES = ((0, 4), (4, 8), (8, 13), (13, 30), (0, 32), (32, 64), (64, 512),
          (0, 64), (64, 128), (0, 128), (128, 512))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the thesis SQLite database")
    ap.add_argument("--out", required=True, help="CSV with the level per probe frequency")
    args = ap.parse_args()

    con = sqlite3.connect(os.path.expanduser(args.db))
    rows = con.execute("select %s from eeg_samples" % ",".join(CHANNELS)).fetchall()
    if not rows:
        raise SystemExit("no EEG rows in %s" % args.db)
    total = None
    energy = []
    for r in rows:
        x = np.stack([np.frombuffer(ch, dtype=np.float32) for ch in r])
        if x.shape != (6, 4096):
            raise SystemExit("unexpected EEG shape %s (expected 6 x 4096 float32)" % (x.shape,))
        energy.append(float((x.astype(np.float64) ** 2).sum()))
        f, p = welch(x, fs=FS, nperseg=1024, axis=-1)
        total = p.mean(0) if total is None else total + p.mean(0)
    pm = total / len(rows)
    ref = pm[(f >= 8) & (f <= 12)].mean()
    voice = [float((np.frombuffer(b, dtype=np.float32).astype(np.float64) ** 2).sum())
             for (b,) in con.execute("select samples from audio_samples")]
    if not voice:
        raise SystemExit("no voice rows in %s" % args.db)
    blink = dict(con.execute("select blink, count(*) from eeg_samples group by blink").fetchall())
    if set(blink) != {1, 2}:
        raise SystemExit("unexpected blink flags %s (expected 1 = no blink, 2 = blink)" % blink)
    # One row per quantity, read by thesis_build_text_numbers.py (keys eegpow.*): the thesis
    # quotes these numbers, so they are generated, never typed.
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "at", "value"])
        for hz in PROBES:
            i = int(np.argmin(np.abs(f - hz)))
            level = 10 * np.log10(pm[i] / ref)
            w.writerow(["level_db_re_alpha", hz, "%.4f" % level])
            print("%5d Hz  %7.1f dB re 8-12 Hz" % (hz, level))
        for a, b in RANGES:
            share = 100 * pm[(f >= a) & (f < b)].sum() / pm.sum()
            w.writerow(["share_pct", "%d-%d" % (a, b), "%.4f" % share])
            print("power %3d-%3d Hz: %5.1f%%" % (a, b, share))
        w.writerow(["trials", "", len(rows)])
        w.writerow(["blink_trials", "", blink[2]])
        for name, values in (("eeg", energy), ("voice", voice)):
            w.writerow(["signal_energy_median", name, "%.4f" % np.median(values)])
            print("median energy of a recording, %s: %.4g" % (name, np.median(values)))
    print("trials:", len(rows), " blink flag counts (1 = no blink, 2 = blink):", blink)


if __name__ == "__main__":
    main()
