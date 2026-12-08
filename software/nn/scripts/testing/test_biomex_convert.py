#!/usr/bin/env python3
"""Tests for scripts/data/biomex_to_sqlite.py on a synthetic BIOMEX-DB volunteer.

The synthetic volunteer has the real layout (EDF at 128 Hz with COUNTER, INTERPOLATED, the
14 channels and MARKER; one WAV + .lab per series) and a signature in every digit: in the
EEG, a 10 Hz burst of amplitude 10 x code uV after the digit's marker; in the voice, a
200 Hz voiced sound (harmonics falling as 1/k^2) of RMS (code/20)/sqrt(2), a sine's of
amplitude code/20, at the word's onset. Harmonics, not a pure tone: WORLD's Harvest, which the
verifier runs on every window, finds no voiced frame in a pure 200 Hz sine (measured
2026-11-16; with harmonics, or at 120 Hz, it does), as no real voice is one. A pair is right only if both
signatures carry the same code, so these tests check the pairing itself, not just counts.

Run:  python3 scripts/testing/test_biomex_convert.py
"""
import contextlib
import io
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONVERT = os.path.join(os.path.dirname(HERE), "data", "biomex_to_sqlite.py")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "data"))
import biomex_to_sqlite as bx  # noqa: E402
import biomex_verify as bv  # noqa: E402

FS = 128
VFS = 16000
OUT_FS = bx.OUT_EEG_RATE      # the rates the converter writes (the Coretto base's)
OUT_VFS = bx.OUT_VOICE_RATE
DIGIT_GAP_S = 2.6     # EEG clock
WORD_GAP_S = 2.0      # voice clock (deliberately different, as in the real base)
WORD_ON_S = 1.1
WORD_LEN_S = 0.35
RNG = np.random.default_rng(3)


def series_codes(per_series):
    return [list(RNG.permutation(np.arange(1, 11))[:per_series]) for _ in range(10)]


def write_edf(path, signals, labels, phys, dig):
    ns, n = len(labels), signals.shape[1]
    n_rec = n // FS
    h = b"0       " + b" " * 80 + b" " * 80 + b"18.07.18" + b"12.29.06"
    h += f"{256 * (ns + 1):<8}".encode() + b" " * 44 + f"{n_rec:<8}".encode()
    h += f"{1:<8}".encode() + f"{ns:<4}".encode()
    h += b"".join(f"{lb:<16}".encode() for lb in labels) + b" " * 80 * ns + b"uV      " * ns
    h += b"".join(f"{p[0]:<8}".encode() for p in phys)
    h += b"".join(f"{p[1]:<8}".encode() for p in phys)
    h += b"".join(f"{d[0]:<8}".encode() for d in dig)
    h += b"".join(f"{d[1]:<8}".encode() for d in dig)
    h += b" " * 80 * ns + f"{FS:<8}".encode() * ns + b" " * 32 * ns
    gain = np.array([(p[1] - p[0]) / (d[1] - d[0]) for p, d in zip(phys, dig)])
    digital = np.round((signals - np.array([p[0] for p in phys])[:, None]) / gain[:, None]
                       + np.array([d[0] for d in dig])[:, None]).astype("<i2")
    body = digital[:, :n_rec * FS].reshape(ns, n_rec, FS).transpose(1, 0, 2).tobytes()
    with open(path, "wb") as f:
        f.write(h + body)


def voiced(tt):
    """A 200 Hz voiced sound of a unit sine's RMS (1/sqrt(2)): harmonics 1..29 at 1/k^2."""
    x = sum(np.sin(2 * np.pi * 200 * k * tt) / k ** 2 for k in range(1, 30))
    return x / np.sqrt(np.mean(x ** 2)) / np.sqrt(2)


def make_volunteer(root, vid="F999", typo=True, break_series=None, bad_marker=False,
                   word_len_s=WORD_LEN_S, g04_cut_s=0.0):
    for sub in ("EEG", "Voice"):
        os.makedirs(os.path.join(root, vid, sub))
    truth = []
    for session, per in bx.SESSIONS.items():
        codes = series_codes(per)
        n = int((25 + 10 * (per * DIGIT_GAP_S + 5)) * FS)
        if session == "01G04":
            n -= int(g04_cut_s * FS)   # a recording stopped early after its last digit
        eeg = np.zeros((14, n)) + 4200.0  # the Emotiv DC offset the filter must remove
        marker = np.zeros(n)
        t = 22.0
        marker[int(1 * FS)] = 99
        marker[int(10 * FS)] = 89
        for k, series in enumerate(codes, 1):
            for j, c in enumerate(series):
                m = int((t + j * DIGIT_GAP_S) * FS)
                marker[m] = c
                tt = np.arange(int(2.0 * FS)) / FS
                eeg[:, m:m + len(tt)] += 10.0 * c * np.sin(2 * np.pi * 10 * tt)
                truth.append((session, k, j + 1, c))
            t += per * DIGIT_GAP_S
            marker[int(t * FS)] = 69
            t += 5
        if bad_marker and session == "01G10":
            marker[int(5 * FS)] = 42
        labels = ["COUNTER", "INTERPOLATED"] + list(bx.EEG_CHANNELS) + ["MARKER"]
        sig = np.vstack([np.arange(n) % 128, np.zeros(n), eeg, marker])
        phys = [(0, 16000)] * len(labels)
        dig = [(0, 31200)] * (len(labels) - 1) + [(0, 16000)]
        write_edf(os.path.join(root, vid, "EEG", f"{vid}-{session}-18.07.18.12.29.05.edf"),
                  sig, labels, phys, dig)
        for k, series in enumerate(codes, 1):
            vn = int((WORD_ON_S + per * WORD_GAP_S + 0.5) * VFS)
            v = np.zeros(vn)
            lab, prev = [], 0
            words = [bx.DIGIT_WORDS[c] for c in series]
            if break_series == (session, k):
                words = words[1:] + words[:1]
            for j, (c, w) in enumerate(zip(series, words)):
                on = int((WORD_ON_S + j * WORD_GAP_S) * VFS)
                end = on + int(word_len_s * VFS)
                tt = np.arange(end - on) / VFS
                v[on:end] = (c / 20) * voiced(tt)
                spelled = "UN0" if (typo and w == "UNO") else w
                lab += [(prev, on - 1, "SILENCIO"), (on, end, spelled)]
                prev = end + 1
            lab.append((prev, vn - 1, "SILENCIO"))
            stem = os.path.join(root, vid, "Voice", f"{vid}_{session}_{k}")
            with wave.open(stem + ".wav", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(VFS)
                w.writeframes((np.clip(v, -1, 1) * 32767).astype("<i2").tobytes())
            with open(stem + ".lab", "w") as f:
                for a, b, word in lab:
                    # 100 ns units; one line in scientific notation, as in the real labels
                    a_txt = f"{a / VFS * 1e7:.6e}" if word == "SILENCIO" else str(int(a / VFS * 1e7))
                    f.write(f"{a_txt} {int(b / VFS * 1e7)} {word}\n")
    return truth


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def run(src, out):
    return subprocess.run([sys.executable, CONVERT, "--src", src, "--out", out],
                          capture_output=True, text=True)


class BiomexConvert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.tmp.name, "src")
        self.out = os.path.join(self.tmp.name, "b.sqlite")

    def tearDown(self):
        self.tmp.cleanup()

    def test_pairs_carry_the_same_digit_in_eeg_and_voice(self):
        truth = make_volunteer(self.src)
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        con = sqlite3.connect(self.out)
        rows = con.execute("SELECT session, series, position, stimulus_id, voice, eeg "
                           "FROM pair ORDER BY session DESC, series, position").fetchall()
        self.assertEqual(len(rows), 140)
        self.assertEqual(sorted((s, k, j, c) for s, k, j, c, _, _ in rows), sorted(truth))
        for s, k, j, c, voice, eeg in rows:
            v = np.frombuffer(voice, dtype=np.float32)
            e = np.frombuffer(eeg, dtype=np.float32).reshape(14, 2 * OUT_FS)
            self.assertEqual(v.size, OUT_VFS)  # 1 s, written at the Coretto rate
            # voice: the tone of this code fills the first WORD_LEN_S of the window
            rms_v = np.sqrt(np.mean(v[int(0.01 * OUT_VFS):int(0.3 * OUT_VFS)] ** 2))
            self.assertAlmostEqual(rms_v, (c / 20) / np.sqrt(2), delta=0.01)
            # EEG: the burst of this code, DC removed by the band-pass (0.5-1.5 s)
            mid = e[:, OUT_FS // 2:3 * OUT_FS // 2]
            self.assertAlmostEqual(float(np.sqrt(np.mean(mid ** 2))), 10 * c / np.sqrt(2),
                                   delta=0.1 * 10 * c)
            self.assertLess(abs(float(e.mean())), 1.0)
        info = dict(con.execute("SELECT key, value FROM recording"))
        con.close()
        self.assertEqual(info["source"], "biomex2021")
        self.assertEqual(info["eeg_sample_rate"], "1024")
        self.assertEqual(info["voice_sample_rate"], "44100")
        self.assertEqual(info["eeg_epoch_samples"], "2048")
        self.assertEqual(info["voice_window_samples"], "44100")
        self.assertEqual((info["voice_native_rate"], info["eeg_native_rate"]), ("16000", "128"))

    def test_the_upsampled_signals_hold_nothing_above_the_native_nyquist(self):
        # Upsampling must not invent content: the band a 16 kHz / 128 Hz recording cannot
        # hold (above 8 kHz / 64 Hz) stays empty at the Coretto rates.
        make_volunteer(self.src)
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        con = sqlite3.connect(self.out)
        voice, eeg = con.execute("SELECT voice, eeg FROM pair LIMIT 1").fetchone()
        con.close()
        for x, fs, nyq in ((np.frombuffer(voice, np.float32), OUT_VFS, VFS / 2),
                           (np.frombuffer(eeg, np.float32).reshape(14, -1)[0], OUT_FS, FS / 2)):
            # Hann-tapered so the cut edges of the window do not leak across the spectrum;
            # -50 dB is far below any band the extractor reads (Coretto: 0.1% voice > 8 kHz).
            p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
            f = np.fft.rfftfreq(x.size, 1 / fs)
            self.assertLess(p[f > 1.05 * nyq].sum() / p.sum(), 1e-5)

    def test_a_series_whose_words_differ_from_its_markers_is_refused(self):
        make_volunteer(self.src, break_series=("01G04", 3))
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("01G04 series 3", r.stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_an_unknown_marker_is_refused(self):
        make_volunteer(self.src, bad_marker=True)
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown MARKER code 42", r.stderr)

    def test_an_unknown_label_is_refused_and_the_known_typo_is_not(self):
        # Every 01G10 series holds all ten digits, so its .lab spells "UN0"; the pairing test
        # above converts that volunteer, so the typo map is exercised there.
        make_volunteer(self.src, typo=True)
        lab = os.path.join(self.src, "F999", "Voice", "F999_01G10_1.lab")
        text = read(lab)
        self.assertIn("UN0", text)
        write(lab, text.replace("SILENCIO", "SILENSIO", 1))
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown label 'SILENSIO'", r.stderr)

    def _move_words(self, series, word1, word2):
        """Relabel the first two words of a 01G10 series to (onset, end) in seconds. Only the
        .lab moves: the window is cut where the label says, which is what is under test."""
        lab = os.path.join(self.src, "F999", "Voice", f"F999_01G10_{series}.lab")
        lines = read(lab).splitlines()
        for i, (a, b) in ((1, word1), (3, word2)):
            lines[i] = f"{int(a * 1e7)} {int(b * 1e7)} {lines[i].split()[2]}"
        write(lab, "\n".join(lines) + "\n")

    def test_a_voice_window_that_reaches_the_next_word_moves_earlier(self):
        make_volunteer(self.src)
        # Word 2 relabelled to start 0.5 s after word 1 (1.1 s): word 1's 1 s window must end
        # at 1.6 s, so it starts at 0.6 s and holds word 1's tone from 0.5 s on.
        self._move_words(2, (WORD_ON_S, WORD_ON_S + WORD_LEN_S), (1.6, 1.9))
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        con = sqlite3.connect(self.out)
        rows = con.execute("SELECT stimulus_id, voice, voice_shift_s, voice_cut FROM pair "
                           "WHERE session='01G10' AND series=2 ORDER BY position").fetchall()
        info = dict(con.execute("SELECT key, value FROM recording"))
        con.close()
        code, voice, shift, cut = rows[0]
        self.assertAlmostEqual(shift, 0.5, places=3)
        self.assertEqual(cut, 0)
        v = np.frombuffer(voice, dtype=np.float32)
        self.assertLess(float(np.abs(v[:int(0.45 * OUT_VFS)]).max()), 1e-3)  # silence before
        rms = np.sqrt(np.mean(v[int(0.51 * OUT_VFS):int(0.8 * OUT_VFS)] ** 2))
        self.assertAlmostEqual(rms, (code / 20) / np.sqrt(2), delta=0.01)  # word 1's own tone
        self.assertEqual([r[2] for r in rows[1:]], [0.0] * 9)
        self.assertEqual(info["voice_windows_shifted"], "1")

    def test_a_voice_window_with_no_room_is_refused(self):
        make_volunteer(self.src)
        # Word 1 at 0.2 s, word 2 at 0.7 s: a 1 s window ending at 0.7 s would start before
        # the WAV does.
        self._move_words(2, (0.2, 0.4), (0.7, 0.9))
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("01G10 series 2 digit 1: no 1.0 s voice window fits", r.stderr)
        self.assertFalse(os.path.exists(self.out))

    # ── exclusions: applied only to files exactly as described, refused otherwise ───────
    def _convert_in_process(self):
        dropped = []
        pairs = bx.convert_volunteer(os.path.join(self.src, "F999"), "F999",
                                     bx.coretto_filters(), dropped)
        self.assertEqual(dropped, [])
        return pairs

    def test_an_unlabelled_digit_is_left_out_only_if_its_span_is_free(self):
        truth = make_volunteer(self.src)
        lab = os.path.join(self.src, "F999", "Voice", "F999_01G10_1.lab")
        lines = read(lab).splitlines()
        a, b, _ = lines[5].split()          # the third word of series 1
        write(lab, "\n".join(lines[:5] + lines[6:]) + "\n")
        with self.assertRaises(bx.ConversionError) as e:
            self._convert_in_process()
        self.assertIn("01G10 series 1", str(e.exception))
        with mock.patch.dict(bx.UNLABELLED_DIGITS, {("F999", "01G10", 1): (3, int(a), int(b))}):
            pairs = self._convert_in_process()
        got = sorted((p["session"], p["series"], p["position"], p["code"]) for p in pairs)
        self.assertEqual(got, sorted(t for t in truth if t[:3] != ("01G10", 1, 3)))
        self.assertEqual(len(pairs), 139)
        # The window of word 2 must not reach the unlabelled word 3, which is still spoken.
        w2 = [p for p in pairs if p["session"] == "01G10" and p["series"] == 1
              and p["position"] == 2][0]
        self.assertEqual(w2["voice_shift_s"], 0.0)
        # A span that a line of the file covers is not the file the entry describes.
        prev_word_end = int(lines[3].split()[1])
        with mock.patch.dict(bx.UNLABELLED_DIGITS,
                             {("F999", "01G10", 1): (3, prev_word_end - 10, int(b))}):
            with self.assertRaises(bx.ConversionError) as e:
                self._convert_in_process()
        self.assertIn("UNLABELLED_DIGITS", str(e.exception))

    # ── the strict rule: one complete 01G10 and one complete 01G04, under the own name ──
    def _short_edf(self, name, codes):
        """An EDF of a few seconds: the start marker, then these digit markers (none = an
        aborted start)."""
        n = (6 + len(codes)) * FS
        labels = ["COUNTER", "INTERPOLATED"] + list(bx.EEG_CHANNELS) + ["MARKER"]
        sig = np.zeros((len(labels), n))
        sig[-1, FS] = 99
        for j, c in enumerate(codes):
            sig[-1, (3 + j) * FS] = c
        write_edf(os.path.join(self.src, "F999", "EEG", name), sig, labels,
                  [(0, 16000)] * len(labels), [(0, 31200)] * (len(labels) - 1) + [(0, 16000)])

    def _convert_all(self):
        """main() over the source, then (kept speaker names, excluded_volunteers); the excluded
        ones are in self.flagged. Also checks that the verifier's own re-implementation of the
        rule reaches the same verdicts."""
        with mock.patch.object(sys, "argv", ["x", "--src", self.src, "--out", self.out]):
            bx.main()
        con = sqlite3.connect(self.out)
        names = [n for (n,) in con.execute(
            "SELECT name FROM speaker WHERE excluded = 0 ORDER BY name")]
        # The excluded volunteers are in the base too, flagged: (id, name, reason, n pairs).
        self.flagged = con.execute(
            "SELECT s.id, s.name, s.excluded_reason, count(p.id) FROM speaker s "
            "LEFT JOIN pair p ON p.speaker_id = s.id WHERE s.excluded = 1 "
            "GROUP BY s.id ORDER BY s.id").fetchall()
        self.kept_ids = [i for (i,) in con.execute(
            "SELECT id FROM speaker WHERE excluded = 0 ORDER BY id")]
        info = dict(con.execute("SELECT key, value FROM recording"))
        con.close()
        for vid in sorted(os.listdir(self.src)):
            chosen, _ = bv.strict_rule(os.path.join(self.src, vid), vid)
            self.assertEqual(chosen is not None, vid in names, vid)
        return names, info["excluded_volunteers"]

    def test_a_session_filed_under_another_name_excludes_the_volunteer(self):
        make_volunteer(self.src)
        make_volunteer(self.src, vid="F998")
        eeg_dir = os.path.join(self.src, "F999", "EEG")
        old = [f for f in os.listdir(eeg_dir) if f.startswith("F999-01G04-")][0]
        os.rename(os.path.join(eeg_dir, old), os.path.join(eeg_dir, "F997" + old[4:]))
        names, excluded = self._convert_all()
        self.assertEqual(names, ["F998"])
        self.assertIn("F999: 01G04: 0 complete recordings", excluded)
        self.assertIn("F997-01G04-", excluded)       # what the folder held instead
        self.assertNotIn("F998", excluded)
        # F999 is stored, flagged, numbered after the kept volunteer, with the reason; the
        # complete 01G04 the folder held under F997's name is paired for the record (the strict
        # rule distrusts it, so it is never read): 140 pairs, 100 + 40 over the two sessions.
        self.assertEqual(self.kept_ids, [1])
        (sid, name, reason, n_pairs), = self.flagged
        self.assertEqual((sid, name, n_pairs), (2, "F999", 140))
        self.assertTrue(reason.startswith("01G04: 0 complete recordings"), reason)
        self.assertIn("01G04 paired from F997-01G04-", reason)

    def test_two_complete_recordings_of_one_session_exclude_the_volunteer(self):
        # Which of the two the voice was recorded with cannot be told.
        make_volunteer(self.src)
        make_volunteer(self.src, vid="F998")
        eeg_dir = os.path.join(self.src, "F999", "EEG")
        first = [f for f in os.listdir(eeg_dir) if f.startswith("F999-01G10-")][0]
        shutil.copy(os.path.join(eeg_dir, first),
                    os.path.join(eeg_dir, "F999-01G10-18.07.18.13.00.00.edf"))
        names, excluded = self._convert_all()
        self.assertEqual(names, ["F998"])
        self.assertIn("F999: 01G10: 2 complete recordings", excluded)
        # Nothing tells which of the two 01G10 recordings the voice belongs to: no pairs for
        # that session; the other session (01G04, 40 pairs) is stored.
        (sid, name, reason, n_pairs), = self.flagged
        self.assertEqual((name, n_pairs), ("F999", 40))
        self.assertIn("nothing tells which one the voice was recorded with, no pairs", reason)

    def test_an_aborted_recording_with_no_digit_is_ignored(self):
        make_volunteer(self.src)
        self._short_edf("F999-01G10-18.07.18.12.00.00.edf", [])
        names, excluded = self._convert_all()
        self.assertEqual((names, excluded), (["F999"], "none"))
        self.assertEqual(self.flagged, [])
        self.assertEqual(len(self._convert_in_process()), 140)

    def test_an_incomplete_recording_with_digits_excludes_the_volunteer(self):
        # Even beside a complete one: the volunteer saw part of the protocol twice.
        make_volunteer(self.src)
        make_volunteer(self.src, vid="F998")
        self._short_edf("F999-01G10-18.07.18.12.00.00.edf", series_codes(10)[0][:3])
        names, excluded = self._convert_all()
        self.assertEqual(names, ["F998"])
        self.assertIn("F999: 01G10: an incomplete recording with digits in it", excluded)

    def test_an_epoch_within_the_filter_edge_is_left_out_and_named(self):
        # The last 01G04 digit is 10.6 s before the session's end; cut 7.9 s and 2.7 s remain,
        # short of the 2 s epoch + 788 samples (2.77 s) the filter needs (M015-like).
        truth = make_volunteer(self.src, g04_cut_s=7.9)
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        con = sqlite3.connect(self.out)
        keys = {(s, k, j) for s, k, j in con.execute("SELECT session, series, position FROM pair")}
        info = dict(con.execute("SELECT key, value FROM recording"))
        con.close()
        self.assertEqual(len(keys), 139)
        self.assertNotIn(("01G04", 10, 4), keys)
        self.assertIn(("01G04", 10, 3), keys)       # 2.6 s earlier: room enough
        self.assertEqual(info["edge_dropped_pairs"], "F999 01G04 series 10 digit 4")
        # The verifier re-derives the rule from its own kernel and agrees. The synthetic
        # series are not the paper's, so it is given them as its Table 1.
        table = {s: [[0 if c == 10 else c for ss, kk, _, c in sorted(truth)
                      if (ss, kk) == (s, k)] for k in range(1, 11)] for s in bx.SESSIONS}
        out = io.StringIO()
        with mock.patch.object(bv, "TABLE1", table), contextlib.redirect_stdout(out), \
                mock.patch.object(sys, "argv", ["x", "--src", self.src, "--db", self.out]):
            status = bv.main()
        self.assertEqual(status, 0, out.getvalue())
        self.assertIn("F999 01G04 series 10 digit 4: absent", out.getvalue())

    def _verify(self, truth, unanalysable):
        """biomex_verify.main() on self.out with the synthetic series as Table 1."""
        table = {s: [[0 if c == 10 else c for ss, kk, _, c in sorted(truth)
                      if (ss, kk) == (s, k)] for k in range(1, 11)] for s in bx.SESSIONS}
        out = io.StringIO()
        with mock.patch.object(bv, "TABLE1", table), contextlib.redirect_stdout(out), \
                mock.patch.object(bx, "UNANALYSABLE_VOICES", unanalysable), \
                mock.patch.object(sys, "argv", ["x", "--src", self.src, "--db", self.out,
                                                "--jobs", "2"]):
            status = bv.main()
        return status, out.getvalue()

    def test_a_listed_unanalysable_voice_is_left_out_and_must_be_refused_by_world(self):
        truth = make_volunteer(self.src)
        key = ("F999", "01G10", 2, 5)
        # Silence word 5 of series 2 in the WAV: its window then holds no voiced frame.
        wav = os.path.join(self.src, "F999", "Voice", "F999_01G10_2.wav")
        lab = os.path.join(self.src, "F999", "Voice", "F999_01G10_2.lab")
        on, end, _ = read(lab).splitlines()[2 * 5 - 1].split()
        with wave.open(wav, "rb") as w:
            params, pcm = w.getparams(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
        pcm = pcm.copy()
        a, b = (int(int(t) * 1e-7 * params.framerate) for t in (on, end))
        pcm[a:b] = 0
        with wave.open(wav, "wb") as w:
            w.setparams(params)
            w.writeframes(pcm.tobytes())
        with mock.patch.object(bx, "UNANALYSABLE_VOICES", {key}), \
                mock.patch.object(sys, "argv", ["x", "--src", self.src, "--out", self.out]):
            bx.main()
        con = sqlite3.connect(self.out)
        keys = {(s, k, j) for s, k, j in con.execute("SELECT session, series, position FROM pair")}
        info = dict(con.execute("SELECT key, value FROM recording"))
        con.close()
        self.assertEqual(len(keys), 139)
        self.assertNotIn(key[1:], keys)
        self.assertEqual(info["unanalysable_voice_pairs"], "F999 01G10 series 2 digit 5")
        # The verifier proves the entry: the rebuilt (silent) window is refused by WORLD, and
        # every stored window (a 200 Hz voiced sound) is accepted.
        status, log = self._verify(truth, {key})
        self.assertEqual(status, 0, log)
        self.assertIn("the WORLD path refuses its rebuilt window", log)
        self.assertIn("139 stored voice windows checked, 0 refused", log)

    def test_the_verifier_catches_a_swapped_voice_a_changed_label_and_a_swapped_epoch(self):
        # The mutation test of the thesis (ch. 3, BIOMEX-DB "Conferência"): a verifier that
        # passes the clean base must refuse a copy with one defect of each kind a converter
        # bug would leave, and name the pair. Each defect leaves every count intact, so only
        # the pair-by-pair comparison can see it.
        truth = make_volunteer(self.src)
        with mock.patch.object(sys, "argv", ["x", "--src", self.src, "--out", self.out]):
            bx.main()
        status, log = self._verify(truth, set())
        self.assertEqual(status, 0, log)
        clean = self.out
        con = sqlite3.connect(clean)
        (a, b), = [tuple(r) for r in con.execute(
            "SELECT p1.id, p2.id FROM pair p1, pair p2 WHERE p1.session = '01G10' "
            "AND p1.series = 1 AND p1.position = 1 AND p2.session = '01G10' "
            "AND p2.series = 1 AND p2.position = 2")]
        stim_a, = con.execute("SELECT stimulus_id FROM pair WHERE id = ?", (a,)).fetchone()
        n_stim, = con.execute("SELECT count(*) FROM stimulus").fetchone()
        con.close()
        mutations = {
            "voice swapped": (lambda c: [c.execute(f"CREATE TEMP TABLE t AS SELECT id, voice "
                                                   f"FROM pair WHERE id IN ({a}, {b})"),
                                         c.execute("UPDATE pair SET voice = (SELECT voice FROM t "
                                                   "WHERE t.id != pair.id) WHERE id IN (?, ?)",
                                                   (a, b))],
                              "voice differs from the rebuilt window"),
            "label changed": (lambda c: c.execute("UPDATE pair SET stimulus_id = ? WHERE id = ?",
                                                  (stim_a % n_stim + 1, a)),
                              "the marker says"),
            "epoch swapped": (lambda c: [c.execute(f"CREATE TEMP TABLE t AS SELECT id, eeg "
                                                   f"FROM pair WHERE id IN ({a}, {b})"),
                                         c.execute("UPDATE pair SET eeg = (SELECT eeg FROM t "
                                                   "WHERE t.id != pair.id) WHERE id IN (?, ?)",
                                                   (a, b))],
                              "EEG differs from the rebuilt epoch"),
        }
        for name, (mutate, expected) in mutations.items():
            with self.subTest(mutation=name):
                self.out = os.path.join(self.tmp.name, name.replace(" ", "_") + ".sqlite")
                shutil.copyfile(clean, self.out)
                con = sqlite3.connect(self.out)
                mutate(con)
                con.commit()
                con.close()
                status, log = self._verify(truth, set())
                self.assertEqual(status, 1, f"{name} passed the verifier:\n{log}")
                self.assertIn(expected, log)
        self.out = clean

    def test_a_listed_voice_world_can_analyse_is_refused_by_the_verifier(self):
        truth = make_volunteer(self.src)
        key = ("F999", "01G10", 2, 5)           # a normal 200 Hz word: WORLD analyses it
        with mock.patch.object(bx, "UNANALYSABLE_VOICES", {key}), \
                mock.patch.object(sys, "argv", ["x", "--src", self.src, "--out", self.out]):
            bx.main()
        status, log = self._verify(truth, {key})
        self.assertEqual(status, 1, log)
        self.assertIn("but the WORLD path accepts its window", log)

    def test_a_stale_unanalysable_entry_is_refused(self):
        make_volunteer(self.src)
        # A listed pair of a kept volunteer that the conversion never meets (no series 11).
        with mock.patch.object(bx, "UNANALYSABLE_VOICES", {("F999", "01G10", 11, 1)}), \
                mock.patch.object(sys, "argv", ["x", "--src", self.src, "--out", self.out]):
            with self.assertRaises(SystemExit) as e:
                bx.main()
        self.assertIn("stale entry", str(e.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_the_eeg_filter_is_the_one_the_coretto_paper_gives(self):
        # Pressel Coretto et al. (SPIE 10160, 2017): FIR low-pass of order 372 and high-pass
        # of order 1204 at 1024 Hz, 2-40 Hz, a 788-sample group delay removed by shifting.
        from scipy.signal import freqz
        lp, hp = bx.coretto_filters()
        self.assertEqual((len(lp) - 1, len(hp) - 1), (372, 1204))
        self.assertEqual(bx.FILTER_EDGE, 788)
        w, h = freqz(np.convolve(lp, hp), worN=1 << 16, fs=bx.OUT_EEG_RATE)
        gain = lambda f: 20 * np.log10(abs(h[np.argmin(abs(w - f))]))  # noqa: E731
        self.assertAlmostEqual(gain(2.0), -6.0, delta=0.2)
        self.assertAlmostEqual(gain(40.0), -6.0, delta=0.2)
        for f in (5.0, 10.0, 20.0, 30.0):
            self.assertLess(abs(gain(f)), 0.1)
        self.assertLess(gain(0.0), -50.0)
        # Applied once with the delay removed: a 10 Hz tone keeps its phase, and the
        # Emotiv's ADC offset leaves no constant behind (it would identify the headset fit).
        t = np.arange(60 * FS) / FS
        native = 4200.0 + 10.0 * np.sin(2 * np.pi * 10 * t)
        out = bx.eeg_chain(native[None, :], (lp, hp))[0]
        mid = slice(20 * bx.OUT_EEG_RATE, 40 * bx.OUT_EEG_RATE)
        t_up = np.arange(out.size) / bx.OUT_EEG_RATE
        ref = 10.0 * np.sin(2 * np.pi * 10 * t_up)
        self.assertLess(np.abs(out[mid] - ref[mid]).max(), 0.05)
        self.assertLess(abs(out[mid].mean()), 0.01)

    def test_an_existing_output_is_never_overwritten(self):
        make_volunteer(self.src)
        write(self.out, "")
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("exists", r.stderr)


if __name__ == "__main__":
    unittest.main()
