#!/usr/bin/env python3
"""The facts about the two bases that the thesis prose states, as a CSV of key, kind, value.

WHY. Chapter 8 says how many volunteers BIOMEX-DB keeps, which were excluded and why, how many
pairs survive, that every pair equals the originals, that the Coretto EEG equals an independent
copy, and how the two bases differ below 2 Hz. Typed by hand, any of these goes stale silently
the next time a base is rebuilt (`.wiki/Experiments/Thesis.md` sec. 10). So they are read here
from the bases themselves and from the verifiers' stamps, and the thesis quotes them through
thesis_build_text_numbers.py (keys base.*).

Sources, and why each is trusted (all in the databases directory,
~/Documentos/academico/UNESP/doutorado/databases):
  biomex.sqlite              the converted base (scripts/data/biomex_to_sqlite.py)
  biomex.sqlite.verified     scripts/data/biomex_verify.py's stamp: line 1 the sha256 of the
                             base it passed, line 2 its counts. Refused unless the sha256 is
                             the current file's: a fact about a base nobody checked is not one.
  database.sqlite            the Coretto base
  database.sqlite.mirror-verified
                             scripts/data/coretto_verify_mirror.py's stamp (same layout)
  database.sqlite.paper-verified
                             scripts/data/coretto_verify_paper.py's stamp (same layout): every
                             trial count against the paper's Tables 3 and 4, and the one
                             declared difference (S01's pronounced /o/), whose paper count the
                             thesis quotes next to the base's

Power below 2 Hz: every pronounced epoch of each base (no sample: an 80-epoch draw moved the
BIOMEX value from 3.3% to 2.5% between two seeds), the periodogram of each channel over the
epoch's own length, power below 2 Hz over the total, averaged over epochs.

Usage (from software/nn; reads both bases, about a minute):
    python3 scripts/analysis/thesis_base_facts.py --out results/thesis/base_facts.csv
(--biomex and --coretto default to the two bases in the databases directory)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from databases_dir import in_databases  # noqa: E402

# The pairs the thesis processes: those of the kept volunteers (excluded = 0). The base stores
# the excluded ones too, for completeness; see the comment where `kept` is read.
KEPT_PAIRS = "FROM pair JOIN speaker ON speaker.id = pair.speaker_id WHERE speaker.excluded = 0"

PROTOCOL_PAIRS = 140           # Moreno-Rodriguez et al. (2021), Table 1: 10x10 + 10x4 digits


def fail(msg: str) -> None:
    sys.exit(f"[base-facts] ERROR: {msg}")


def stamp(db: str, suffix: str) -> dict:
    path = db + suffix
    if not os.path.isfile(path):
        fail(f"{path} is missing: run the verifier that writes it first")
    with open(path) as f:
        lines = f.read().splitlines()
    if len(lines) != 2:
        fail(f"{path}: expected a sha256 line and a JSON line, found {len(lines)} lines "
             f"(a stamp from before 2026-11-13: run the verifier again)")
    h = hashlib.sha256()
    with open(db, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if lines[0] != h.hexdigest():
        fail(f"{path} was written for another version of {db}: verify it again")
    facts = json.loads(lines[1])
    if facts.get("differences") != 0:
        fail(f"{path} records differences: {facts.get('differences')}")
    return facts


def below_2hz_share(x: np.ndarray, fs: int) -> float:
    """Share of one epoch's power (channels x samples) below 2 Hz."""
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    return float(p[..., f < 2].sum() / p.sum())


def blob(b: bytes, n: int) -> np.ndarray:
    if len(b) == 4 * n:
        return np.frombuffer(b, np.float32).astype(np.float64)
    if len(b) == 8 * n:
        return np.frombuffer(b, np.float64)
    fail(f"EEG blob of {len(b)} bytes for {n} samples")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--biomex", default=in_databases("biomex.sqlite"), help="(default: %(default)s)")
    ap.add_argument("--coretto", default=in_databases("database.sqlite"), help="(default: %(default)s)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    bx_db, co_db = os.path.expanduser(args.biomex), os.path.expanduser(args.coretto)
    rows: list[tuple[str, str, str]] = []

    def put(key: str, kind: str, value) -> None:
        if any(k == key for k, _, _ in rows):
            fail(f"duplicate key {key}")
        rows.append((key, kind, str(value)))

    # ── BIOMEX-DB ──────────────────────────────────────────────────────────────────────
    vf = stamp(bx_db, ".verified")
    con = sqlite3.connect(f"file:{bx_db}?mode=ro", uri=True)
    info = dict(con.execute("SELECT key, value FROM recording"))
    # The base also stores the volunteers its strict rule excludes (speaker.excluded = 1; see
    # biomex_to_sqlite.py), and the thesis does not process them: their pairs rest on files
    # that are not named for them or on a choice between two recordings. Neither do these
    # facts, which describe the data the thesis used, so every read selects excluded = 0.
    kept = [n for (n,) in con.execute("SELECT name FROM speaker WHERE excluded = 0 ORDER BY id")]
    excluded = sorted(e.split(":", 1)[0] for e in info["excluded_volunteers"].split(" | ")
                      if ":" in e)
    if excluded != sorted(vf["excluded"]):
        fail(f"excluded volunteers: base {excluded}, verifier {vf['excluded']}")
    pairs = con.execute("SELECT count(*) " + KEPT_PAIRS).fetchone()[0]
    if pairs != vf["pairs_equal"] or len(kept) != vf["volunteers"]:
        fail(f"base holds {len(kept)} volunteers / {pairs} pairs; the verifier passed "
             f"{vf['volunteers']} / {vf['pairs_equal']}")
    edge = [] if info["edge_dropped_pairs"] == "none" else info["edge_dropped_pairs"].split(" | ")
    if edge != vf["edge_dropped"]:
        fail(f"edge-dropped pairs: base {edge}, verifier {vf['edge_dropped']}")
    unlabelled = [p for p in info["excluded_pairs"].split("; ") if p]
    # Voice windows the thesis's WORLD path cannot analyse (biomex_to_sqlite.py
    # UNANALYSABLE_VOICES, decided 2026-11-16): the verifier proved them from the originals.
    unanalysable = ([] if info["unanalysable_voice_pairs"] == "none"
                    else info["unanalysable_voice_pairs"].split(" | "))
    if unanalysable != vf["unanalysable"] or vf["world_refused_stored"] != 0:
        fail(f"WORLD-unanalysable pairs: base {unanalysable}, verifier {vf['unanalysable']} "
             f"(stored windows refused: {vf['world_refused_stored']})")
    if PROTOCOL_PAIRS * len(kept) - pairs != len(edge) + len(unlabelled) + len(unanalysable):
        fail(f"{len(kept)} x {PROTOCOL_PAIRS} - {pairs} pairs is not the {len(edge)} edge + "
             f"{len(unlabelled)} unlabelled + {len(unanalysable)} WORLD-unanalysable pairs "
             f"the base names")
    recorded = kept + excluded
    put("base.biomex.recorded", "count", len(recorded))
    put("base.biomex.recorded.f", "count", sum(v.startswith("F") for v in recorded))
    put("base.biomex.recorded.m", "count", sum(v.startswith("M") for v in recorded))
    put("base.biomex.kept", "count", len(kept))
    put("base.biomex.kept.f", "count", sum(v.startswith("F") for v in kept))
    put("base.biomex.kept.m", "count", sum(v.startswith("M") for v in kept))
    put("base.biomex.excluded", "count", len(excluded))
    put("base.biomex.excluded.list", "text", ", ".join(excluded))
    put("base.biomex.pairs", "count", pairs)
    put("base.biomex.pairs.protocol", "count", PROTOCOL_PAIRS)
    put("base.biomex.pairs.dropped", "count", PROTOCOL_PAIRS * len(kept) - pairs)
    put("base.biomex.pairs.edge", "count", len(edge))
    put("base.biomex.pairs.edge.list", "text", ", ".join(sorted({e.split()[0] for e in edge})))
    put("base.biomex.pairs.unlabelled", "count", len(unlabelled))
    put("base.biomex.pairs.unanalysable", "count", len(unanalysable))
    put("base.biomex.pairs.unanalysable.list", "text",
        ", ".join(sorted({u.split()[0] for u in unanalysable})))
    put("base.biomex.voice.shifted", "count", int(info["voice_windows_shifted"]))
    put("base.biomex.voice.cut", "count", int(info["voice_words_cut"]))
    put("base.biomex.csv.missing", "count", len(vf["sessions_without_csv"]))
    for k in ("voice_native_rate", "eeg_native_rate", "voice_sample_rate", "eeg_sample_rate"):
        put(f"base.biomex.{k.replace('_', '.')}", "count", int(info[k]))
    n_bx, fs_bx = int(info["eeg_epoch_samples"]), int(info["eeg_sample_rate"])
    # The lengths the extractor receives, measured on the stored blobs (float32), not on the
    # header alone: the thesis's zero-padding arithmetic is stated from them.
    bx_channels = len(info["eeg_channels"].split(","))
    bx_lengths = con.execute("SELECT DISTINCT length(voice), length(eeg) " + KEPT_PAIRS).fetchall()
    if bx_lengths != [(4 * int(info["voice_window_samples"]), 4 * bx_channels * n_bx)]:
        fail(f"BIOMEX blob lengths {bx_lengths} (bytes) are not one voice window of "
             f"{info['voice_window_samples']} and one {bx_channels} x {n_bx} EEG epoch, float32")
    put("base.biomex.eeg.channels", "count", bx_channels)
    put("base.biomex.eeg.channel.samples", "count", n_bx)
    put("base.biomex.voice.window.samples", "count", int(info["voice_window_samples"]))
    bx_low = [below_2hz_share(np.frombuffer(e, np.float32).astype(np.float64).reshape(-1, n_bx),
                              fs_bx) for (e,) in con.execute("SELECT eeg " + KEPT_PAIRS)]
    if len(bx_low) != pairs:
        fail(f"read {len(bx_low)} BIOMEX epochs of {pairs}")
    con.close()

    # ── Coretto ────────────────────────────────────────────────────────────────────────
    mf = stamp(co_db, ".mirror-verified")
    con = sqlite3.connect(f"file:{co_db}?mode=ro", uri=True)
    subjects = con.execute("SELECT count(*) FROM subject").fetchone()[0]
    by_mod = dict(con.execute(
        "SELECT mo.name, count(*) FROM trial t JOIN modalities mo ON mo.id = t.modality_id "
        "GROUP BY mo.name"))
    if set(by_mod) != {"Imagined", "Pronounced"}:
        fail(f"modalities {by_mod}")
    if mf["trials_equal"] != sum(by_mod.values()) or mf["subjects"] != subjects:
        fail(f"the mirror stamp covers {mf['trials_equal']} trials of {mf['subjects']} "
             f"subjects; the base has {sum(by_mod.values())} of {subjects}")
    s01o = con.execute(
        "SELECT count(*) FROM trial t JOIN subject s ON s.id = t.subject_id "
        "JOIN modalities mo ON mo.id = t.modality_id JOIN stimulus st ON st.id = t.stimulus_id "
        "WHERE s.subject_name = 'S01' AND mo.name = 'Pronounced' AND st.name = 'O'").fetchone()[0]
    put("base.coretto.subjects", "count", subjects)
    put("base.coretto.trials.imagined", "count", by_mod["Imagined"])
    put("base.coretto.trials.pronounced", "count", by_mod["Pronounced"])
    put("base.coretto.trials", "count", sum(by_mod.values()))
    put("base.coretto.mirror.equal", "count", mf["trials_equal"])
    put("base.coretto.s01o.base", "count", s01o)
    pf = stamp(co_db, ".paper-verified")
    if pf["trials_base"] != sum(by_mod.values()):
        fail(f"the paper stamp covers {pf['trials_base']} trials; the base has "
             f"{sum(by_mod.values())}")
    s01o_paper = [d for d in pf["declared"]
                  if (d["subject"], d["modality"], d["stimulus"]) == ("S01", "Pronounced", "O")]
    if len(s01o_paper) != 1 or s01o_paper[0]["base"] != s01o:
        fail(f"the paper stamp does not declare S01/Pronounced/O with the base's {s01o} trials "
             f"(declared: {pf['declared']}); the thesis sentence about it would be wrong")
    put("base.coretto.s01o.paper", "count", s01o_paper[0]["paper"])
    put("base.coretto.paper.cells", "count", pf["cells"])
    put("base.coretto.paper.trials", "count", pf["trials_paper"])
    co_channels = ("F3", "F4", "C3", "C4", "P3", "P4")
    co_eeg = con.execute("SELECT DISTINCT " + ", ".join(f"length({c})" for c in co_channels)
                         + " FROM eeg_samples").fetchall()
    co_voice = con.execute("SELECT DISTINCT length(samples) FROM audio_samples").fetchall()
    co_counts = con.execute("SELECT DISTINCT eeg_sample_count, audio_sample_count FROM trial "
                            "WHERE audio_sample_count IS NOT NULL").fetchall()
    if (len(co_eeg) != 1 or len(set(co_eeg[0])) != 1 or len(co_voice) != 1
            or co_counts != [(co_eeg[0][0] // 4, co_voice[0][0] // 4)]):
        fail(f"Coretto blob lengths (bytes) EEG {co_eeg}, voice {co_voice} are not uniform "
             f"float32 matching the trial table's sample counts {co_counts}")
    put("base.coretto.eeg.channels", "count", len(co_channels))
    put("base.coretto.eeg.channel.samples", "count", co_eeg[0][0] // 4)
    put("base.coretto.voice.window.samples", "count", co_voice[0][0] // 4)
    co_low = [below_2hz_share(np.array([blob(b, 4096) for b in r]), 1024) for r in con.execute(
        "SELECT e.F3, e.F4, e.C3, e.C4, e.P3, e.P4 FROM eeg_samples e "
        "JOIN trial t ON t.id = e.trial_id JOIN modalities mo ON mo.id = t.modality_id "
        "WHERE mo.name = 'Pronounced'")]
    if len(co_low) != by_mod["Pronounced"]:
        fail(f"read {len(co_low)} pronounced Coretto epochs of {by_mod['Pronounced']}")
    con.close()
    put("base.coretto.below2hz.pct", "num1", f"{100 * np.mean(co_low):.1f}")
    put("base.biomex.below2hz.pct", "num1", f"{100 * np.mean(bx_low):.1f}")
    put("base.biomex.vs.coretto.speakers", "num1", f"{len(kept) / subjects:.1f}")

    with open(os.path.expanduser(args.out), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "kind", "value"])
        w.writerows(rows)
    print(f"[base-facts] {len(rows)} facts -> {args.out}")
    for k, _, v in rows:
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
