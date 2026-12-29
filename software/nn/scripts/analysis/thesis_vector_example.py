#!/usr/bin/env python3
"""One real recording turned into its feature vector, for the step-by-step figure of the thesis (ch. 3).

WHY. "Each band is described by six numbers" left the reader asking whether there are six numbers in
all or six per band. The figure answers with one recording: 6 channels -> 1 signal -> 4 bands -> six
descriptors of each band -> 24 values. Those values must come from the data, not from the keyboard.

WHAT. Takes the first pronounced trial of speaker S01, applies the extractor that won Phase 00 on the
pronounced EEG (read from winners.json) and writes every size and value as \\tn keys `vex.*`. It
implements the Haar DTWPT, the linear scale and the six descriptors of ThesisHandcraftedFeatures.cpp in
NumPy; any other winner is refused, because the figure would then show a method that did not win.

Checked on 2026-12-29 against extract_handcrafted() of the C++ on the same recording: the 24 values
agree to a relative difference below 1e-11.

Usage (from software/nn):
    python3 scripts/analysis/thesis_vector_example.py --db <database.sqlite> \\
        --winners results/thesis/phase00/winners.json \\
        --out ../../documentation/00-thesis/monography/tables/thesis_vector_example.tex
"""
import argparse
import json
import os
import pathlib
import sqlite3

import numpy as np

CHANNELS = ("F3", "F4", "C3", "C4", "P3", "P4")
RATE = 1024
DESCRIPTORS = ("energy", "zcr", "entropy", "teager", "jitter", "shimmer")
DECIMALS = {"energy": 0, "zcr": 3, "entropy": 3, "teager": 3, "jitter": 3, "shimmer": 3}


def haar_packet(x: np.ndarray, level: int) -> list[np.ndarray]:
    """The 2**level sub-bands, lowest frequency first (a high-pass parent swaps its two children)."""
    if x.size & (x.size - 1):
        raise ValueError(f"the DTWPT needs a power-of-two length, got {x.size}")
    nodes = [(x, False)]
    for _ in range(level):
        children = []
        for v, high in nodes:
            low_out, high_out = (v[0::2] + v[1::2]) * np.sqrt(0.5), (v[0::2] - v[1::2]) * np.sqrt(0.5)
            first, second = (high_out, low_out) if high else (low_out, high_out)
            children += [(first, False), (second, True)]
        nodes = children
    return [v for v, _ in nodes]


def descriptors(c: np.ndarray) -> dict[str, float]:
    """The six descriptors of one sub-band, as in ThesisHandcraftedFeatures.cpp."""
    positive = c >= 0
    share = np.abs(c)[np.abs(c) > 0] / np.abs(c).sum()
    peaks = np.where((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:]) & (c[1:-1] > 0))[0] + 1
    if peaks.size < 3:
        raise ValueError(f"jitter and shimmer need 3 positive peaks, got {peaks.size}")
    periods, heights = np.diff(peaks), c[peaks]
    return {
        "energy": float((c ** 2).sum()),
        "zcr": float((positive[1:] != positive[:-1]).sum() / (c.size - 1)),
        "entropy": float(-(share * np.log2(share)).sum()),
        "teager": float((c[1:-1] ** 2 - c[:-2] * c[2:]).mean()),
        "jitter": float(np.abs(np.diff(periods)).mean() / periods.mean()),
        "shimmer": float(np.abs(np.diff(heights)).mean() / heights.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the thesis SQLite database (Pressel Coretto)")
    ap.add_argument("--winners", required=True, help="results/thesis/phase00/winners.json")
    ap.add_argument("--out", required=True, help="the .tex file with the vex.* keys")
    args = ap.parse_args()

    winner = json.loads(pathlib.Path(args.winners).read_text())["eegpron"]["by_family"]["hc"]
    hc = winner["feature_extraction"]["handcrafted"]
    if (hc["wavelet"], hc["scale"], hc["transform"], hc["cepstral"], tuple(hc["descriptors"])) != (
            "haar", "lfcc", "dtwpt", False, DESCRIPTORS):
        raise SystemExit(f"the winner of the pronounced EEG is now {winner['label']}: this script only "
                         "computes haar / linear / six descriptors; extend it before using the figure")

    con = sqlite3.connect(f"file:{os.path.expanduser(args.db)}?mode=ro", uri=True)
    row = con.execute(
        f"""select st.name, {','.join('e.' + c for c in CHANNELS)}
            from trial t join subject s on s.id = t.subject_id
            join modalities m on m.id = t.modality_id join stimulus st on st.id = t.stimulus_id
            join eeg_samples e on e.trial_id = t.id
            where s.subject_name = 'S01' and m.name = 'Pronounced' order by t.id limit 1""").fetchone()
    if row is None:
        raise SystemExit("no pronounced trial of S01 in the database")
    channels = [np.frombuffer(b, dtype=np.float32).astype(np.float64) for b in row[1:]]
    if {c.size for c in channels} != {4 * RATE}:
        raise SystemExit(f"unexpected channel lengths {[c.size for c in channels]}")
    signal = np.concatenate(channels)
    padded = np.zeros(1 << int(np.ceil(np.log2(signal.size))))
    padded[:signal.size] = signal
    bands = haar_packet(padded, hc["dtwpt_level"])
    if not np.isclose(sum((b ** 2).sum() for b in bands), (signal ** 2).sum()):
        raise SystemExit("the DTWPT did not keep the energy of the signal")

    keys: dict[str, str] = {
        "speaker": "S01", "stimulus": row[0].lower(),
        "channels": str(len(channels)), "samples.channel": str(channels[0].size),
        "samples": str(signal.size), "padded": str(padded.size),
        "bands": str(len(bands)), "coefs": str(bands[0].size),
        "descriptors": str(len(DESCRIPTORS)), "values": str(len(bands) * len(DESCRIPTORS)),
    }
    width = RATE // 2 // len(bands)
    for i, band in enumerate(bands, 1):
        keys[f"b{i}.lo"], keys[f"b{i}.hi"] = str((i - 1) * width), str(i * width)
        for name, value in descriptors(band).items():
            keys[f"b{i}.{name}"] = f"{value:.{DECIMALS[name]}f}"

    lines = ["% GENERATED by software/nn/scripts/analysis/thesis_vector_example.py. Do not edit: re-run it.",
             "% One real recording turned into its feature vector; read with \\tn{vex.<key>}."]
    for key, en in keys.items():
        pt = en.replace(".", "{,}")
        lines += [f"\\expandafter\\def\\csname tn@vex.{key}\\endcsname{{{pt}}}%",
                  f"\\expandafter\\def\\csname tnen@vex.{key}\\endcsname{{{en}}}%"]
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[vector-example] {keys['values']} values of one recording -> {args.out}")


if __name__ == "__main__":
    main()
