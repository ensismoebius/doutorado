#!/usr/bin/env python3
"""Check the Coretto SQLite's trial counts against the paper's own tables.

WHY. The importer (import_mat_dataset_to_sqlite.py) could drop, duplicate or relabel trials and
nothing downstream would notice: every experiment would still run. The paper that published the
base counts its trials per subject, modality and stimulus (Pressel Coretto, Gareis and Rufiner,
SPIE 10160, 2017, doi 10.1117/12.2255697, Appendix A, Tables 3 and 4), a source the importer
never reads. This script compares every one of those 330 cells with the base.

    cell (subject, modality, stimulus)   e.g. (S01, Pronounced, O)
    paper  Table 3 (vowels) or Table 4 (commands)          10
    base   SELECT count(*) ... GROUP BY the three           11

THE TABLES are transcribed below, with the row and column totals the paper prints. The
transcription is checked against those totals before anything else (a mistyped cell breaks a
row total and a column total), so a typo here fails loudly instead of becoming a "difference".
Source PDF: https://sinc.unl.edu.ar/sinc-publications/2016/PGR16/sinc_PGR16.pdf (the authors'
institute; 3 pages, sha256 4ac4de6748df34b79fe85ff51892ffcd7437f91dd51fd2dc69dc42b8aa9e31a8).

THE ONE KNOWN DIFFERENCE is declared in KNOWN_DIFFERENCES with the base's count and the reason,
and is checked, not skipped: the base must still hold exactly that count, the extra trials must
come from distinct rows of the .mat (original_row) and hold distinct EEG blocks (an import that
duplicated a block would also add one trial). A declared difference that no longer differs is
stale and refused. Any other cell that differs fails the check.

Exit status 1 on any difference; then no stamp is written (an old one is removed first). On
success, <db>.paper-verified: line 1 the sha256 of the base checked, line 2 the counts as JSON,
read by scripts/analysis/thesis_base_facts.py (the thesis quotes the paper's count from it).

Usage (from software/nn):
    python3 scripts/data/coretto_verify_paper.py   # --db <databases>/database.sqlite
with <databases> = ~/Documentos/academico/UNESP/doutorado/databases.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from databases_dir import in_databases  # noqa: E402

MODALITIES = ("Imagined", "Pronounced")       # the paper's I and P columns

# Table 3: vowels. Columns: /a/ I P, /e/ I P, /i/ I P, /o/ I P, /u/ I P, Total.
TABLE3_STIMULI = ("A", "E", "I", "O", "U")
TABLE3 = """
S01 56 14 53 10 55 12 55 10 55 10 330
S02 44 12 44 12 44 12 44 12 44 12 280
S03 42 13 44 12 44 13 44 14 42 13 281
S04 41 11 43 12 43 12 41 11 41 11 266
S05 43 11 43 11 44  9 42  9 43 12 267
S06 43 12 43 12 38 12 43 11 44 12 270
S07 44 12 37 11 38 12 39 12 42 10 257
S08 44 12 42 12 44 12 43 11 45 12 277
S09 49 11 48 12 48 14 47 13 48 13 303
S10 44 14 42 14 44 14 42 13 43 14 284
S11 43 12 44 12 43 12 44 12 44 12 278
S12 44 12 44 11 43 12 44 11 44 11 276
S13 44 11 43 10 43 12 43 12 44 12 274
S14 46 11 46 11 46 11 46 12 45 11 285
S15 45 11 44 11 45 12 38 12 43 12 273
Total 672 179 660 173 662 181 655 175 667 177 4201
"""

# Table 4: commands. Columns: arriba, abajo, adelante, atras, derecha, izquierda (I P each),
# Total. The base spells "atrás" without the accent.
TABLE4_STIMULI = ("Arriba", "Abajo", "Adelante", "Atras", "Derecha", "Izquierda")
TABLE4 = """
S01 51 11 51 10 51  7 51  9 51  7 49  9 357
S02 43 11 44 11 44 12 43 12 43 12 44 12 331
S03 46 13 47 14 48 13 45 14 47 14 45 14 360
S04 44 10 43 13 42 13 45 13 43 13 46 12 337
S05 41 12 39  8 41 12 42  9 40 11 39 12 306
S06 44 13 39 13 44 14 44 14 44 14 41 13 337
S07 41 12 41 14 43 11 43 13 41 13 43 12 327
S08 46 13 47 13 47 14 44 14 47 12 47 13 357
S09 46 12 45 12 46 12 45 12 43 12 45 12 342
S10 45 14 46 14 45 12 43 11 46 14 43 14 347
S11 47 12 47 12 45 12 47 12 46 12 46 12 350
S12 45 11 46 11 45 11 46 11 45 10 45 12 338
S13 43 13 43 14 44 14 45 14 46 14 43 14 347
S14 48 12 48 12 47 12 48 11 48 11 45 12 354
S15 45 11 42 12 43 11 41 12 44 11 40 11 323
Total 675 180 668 183 675 180 672 181 674 180 661 184 5113
"""

# (subject, modality, stimulus) -> (the base's count, why it is not an import error).
KNOWN_DIFFERENCES = {
    ("S01", "Pronounced", "O"): (
        11, ("the base holds one trial more than Table 3; the 11 trials come from distinct "
             "rows of the authors' .mat and hold distinct EEG blocks, so the difference is "
             "between the paper and the distributed data, not in the import")),
}


class TranscriptionError(ValueError):
    """The tables typed in this file disagree with the totals the paper prints."""


def parse(text, stimuli, name):
    """{(subject, modality, stimulus): count} of one table, checked against its own totals."""
    rows = [line.split() for line in text.strip().splitlines()]
    width = 2 * len(stimuli) + 1
    body, total = rows[:-1], rows[-1]
    if total[0] != "Total" or any(len(r) != width + 1 for r in rows):
        raise TranscriptionError(f"{name}: every row needs a name and {width} numbers")
    cells = {}
    sums = [0] * width
    for r in body:
        values = [int(v) for v in r[1:]]
        if sum(values[:-1]) != values[-1]:
            raise TranscriptionError(f"{name} {r[0]}: the cells sum to {sum(values[:-1])}, "
                                     f"the paper's total is {values[-1]}")
        for j, v in enumerate(values):
            sums[j] += v
        for i, stim in enumerate(stimuli):
            for m, mod in enumerate(MODALITIES):
                cells[(r[0], mod, stim)] = values[2 * i + m]
    printed = [int(v) for v in total[1:]]
    if sums != printed:
        bad = [j for j in range(width) if sums[j] != printed[j]]
        raise TranscriptionError(f"{name}: column(s) {bad} sum to {[sums[j] for j in bad]}, "
                                 f"the paper prints {[printed[j] for j in bad]}")
    return cells


def paper_cells():
    cells = parse(TABLE3, TABLE3_STIMULI, "Table 3")
    cells.update(parse(TABLE4, TABLE4_STIMULI, "Table 4"))
    return cells


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=in_databases("database.sqlite"), help="(default: %(default)s)")
    args = ap.parse_args()
    db = os.path.expanduser(args.db)
    stamp = db + ".paper-verified"
    if os.path.exists(stamp):
        os.remove(stamp)
    paper = paper_cells()
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"  DIFF {msg}", flush=True)

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    base = {}
    for subj, mod, stim, n in con.execute(
            "SELECT s.subject_name, mo.name, st.name, count(*) FROM trial t "
            "JOIN subject s ON s.id = t.subject_id JOIN modalities mo ON mo.id = t.modality_id "
            "JOIN stimulus st ON st.id = t.stimulus_id GROUP BY 1, 2, 3"):
        base[(subj, mod, stim)] = n
    for key in sorted(set(base) - set(paper)):
        fail(f"{'/'.join(key)}: {base[key]} trials in the base, a cell the paper does not have")
    declared = []
    for key in sorted(paper):
        have, want = base.get(key, 0), paper[key]
        if key in KNOWN_DIFFERENCES:
            expected, _ = KNOWN_DIFFERENCES[key]
            if have == want:
                fail(f"{'/'.join(key)}: declared in KNOWN_DIFFERENCES but the base now agrees "
                     f"with the paper ({have}); the entry is stale")
                continue
            if have != expected:
                fail(f"{'/'.join(key)}: {have} trials, KNOWN_DIFFERENCES declares {expected}")
                continue
            rows = con.execute(
                "SELECT t.original_row, e.F3, e.F4, e.C3, e.C4, e.P3, e.P4 FROM trial t "
                "JOIN eeg_samples e ON e.trial_id = t.id JOIN subject s ON s.id = t.subject_id "
                "JOIN modalities mo ON mo.id = t.modality_id "
                "JOIN stimulus st ON st.id = t.stimulus_id "
                "WHERE s.subject_name = ? AND mo.name = ? AND st.name = ?", key).fetchall()
            if len({r[0] for r in rows}) != len(rows):
                fail(f"{'/'.join(key)}: two trials come from the same .mat row")
                continue
            if len({hashlib.sha256(b"".join(r[1:])).hexdigest() for r in rows}) != len(rows):
                fail(f"{'/'.join(key)}: two trials hold the same EEG block")
                continue
            declared.append({"subject": key[0], "modality": key[1], "stimulus": key[2],
                             "base": have, "paper": want})
            print(f"[coretto-paper] {'/'.join(key)}: base {have}, paper {want} "
                  f"(declared; distinct rows and EEG blocks)")
        elif have != want:
            fail(f"{'/'.join(key)}: {have} trials in the base, the paper's table has {want}")
    for key in KNOWN_DIFFERENCES:
        if key not in paper:
            fail(f"KNOWN_DIFFERENCES names {'/'.join(key)}, which is not a cell of the paper")
    con.close()
    total_paper, total_base = sum(paper.values()), sum(base.values())
    print(f"[coretto-paper] {len(paper)} cells; paper {total_paper} trials, base {total_base}; "
          f"{len(fails)} difference(s) besides the {len(declared)} declared")
    if fails:
        return 1
    with open(stamp, "w") as f:
        f.write(sha256_file(db) + "\n" + json.dumps({
            "differences": 0, "cells": len(paper), "trials_paper": total_paper,
            "trials_base": total_base, "declared": declared,
            "paper": "Pressel Coretto, Gareis and Rufiner 2017, Appendix A, Tables 3 and 4"}) + "\n")
    print(f"[coretto-paper] stamp written: {stamp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
