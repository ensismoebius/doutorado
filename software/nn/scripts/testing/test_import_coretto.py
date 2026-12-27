#!/usr/bin/env python3
"""The Coretto importer (scripts/data/import_mat_dataset_to_sqlite.py), on small .mat files written here.

What it has to keep true: every code gets the paper's name (it once labelled all trials "Pronounced"), every recording
goes to the EEG row it names, and an import that cannot be trusted leaves no base behind. Also checks that
coretto_download_mirror.py keeps what matches, and refuses what does not.

Run:  ~/.venv/bin/python scripts/testing/test_import_coretto.py
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
sys.path.insert(0, DATA)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(DATA, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IMPORTER = _load("import_mat_dataset_to_sqlite")
MIRROR = _load("coretto_download_mirror")

# (modality code, stimulus code) of each EEG row: 1 imagined, 2 pronounced (Pressel Coretto et al. 2017, sec. 2.3).
TRIALS = [(1, 1), (2, 6), (1, 11), (2, 3)]
NAMES = [("Imagined", "A"), ("Pronounced", "Arriba"), ("Imagined", "Izquierda"), ("Pronounced", "I")]
# (stimulus code, EEG row) of each recording, out of order on purpose.
SOUNDS = [(3, 3), (6, 1)]


def write_volunteer(root, name="S01", trials=TRIALS, sounds=SOUNDS, audio=True):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    eeg = np.zeros((len(trials), IMPORTER.EEG_SIGNAL_COLUMNS + 3))
    for i, (mode, stimulus) in enumerate(trials):
        for ch in range(IMPORTER.EEG_CHANNELS):
            start = ch * IMPORTER.EEG_SAMPLES_PER_CHANNEL
            eeg[i, start:start + IMPORTER.EEG_SAMPLES_PER_CHANNEL] = 10 * i + ch
        eeg[i, -3:] = mode, stimulus, 1
    savemat(os.path.join(folder, f"{name}_EEG.mat"), {"EEG": eeg})
    if audio:
        rows = np.zeros((len(sounds), IMPORTER.AUDIO_SAMPLES + 2))
        for i, (stimulus, eeg_row) in enumerate(sounds):
            rows[i, :IMPORTER.AUDIO_SAMPLES] = 100 + i
            rows[i, -2:] = stimulus, eeg_row
        savemat(os.path.join(folder, f"{name}_Audio.mat"), {"Audio": rows}, do_compression=True)


class Import(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.base = os.path.join(tmp.name, "mat"), os.path.join(tmp.name, "base.sqlite")
        os.makedirs(self.root)

    def run_it(self):
        return subprocess.run([sys.executable, os.path.join(DATA, "import_mat_dataset_to_sqlite.py"), self.root, self.base],
                              capture_output=True, text=True)

    def refused(self, why):
        out = self.run_it()
        self.assertNotEqual(out.returncode, 0, out.stdout)
        self.assertIn(why, out.stderr)
        self.assertFalse(os.path.exists(self.base), "a failed import left a base that looks whole")

    def test_names_channels_and_recordings(self):
        write_volunteer(self.root)
        out = self.run_it()
        self.assertEqual(out.returncode, 0, out.stderr)
        with contextlib.closing(sqlite3.connect(self.base)) as db:
            self.assertEqual(db.execute(
                "SELECT m.name, s.name FROM trial t JOIN modalities m ON m.id = t.modality_id "
                "JOIN stimulus s ON s.id = t.stimulus_id ORDER BY t.original_row").fetchall(), NAMES)
            for row, *blobs in db.execute("SELECT t.original_row, e.F3, e.F4, e.C3, e.C4, e.P3, e.P4 "
                                          "FROM eeg_samples e JOIN trial t ON t.id = e.trial_id"):
                for ch, blob in enumerate(blobs):
                    signal = np.frombuffer(blob, np.float32)
                    self.assertEqual(signal.size, IMPORTER.EEG_SAMPLES_PER_CHANNEL)
                    self.assertTrue((signal == 10 * row + ch).all(), (row, ch))
            linked = {row: (n, np.frombuffer(samples, np.float32)[0]) for row, n, samples in db.execute(
                "SELECT t.original_row, a.audio_row, a.samples FROM audio_samples a JOIN trial t ON t.id = a.trial_id")}
            self.assertEqual(linked, {3: (0, 100.0), 1: (1, 101.0)})

    def test_an_existing_base_is_never_written_to(self):
        write_volunteer(self.root)
        with open(self.base, "w", encoding="utf-8") as f:
            f.write("mine")
        out = self.run_it()
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("already exists", out.stderr)
        with open(self.base, encoding="utf-8") as f:
            self.assertEqual(f.read(), "mine")

    def test_unknown_code(self):
        write_volunteer(self.root, trials=[(0, 1), (2, 6)], sounds=[(6, 1)])
        self.refused("unknown modality code 0")

    def test_rows_counted_from_one_reach_the_same_trials(self):
        write_volunteer(self.root, sounds=[(stimulus, row + 1) for stimulus, row in SOUNDS])
        out = self.run_it()
        self.assertEqual(out.returncode, 0, out.stderr)
        with contextlib.closing(sqlite3.connect(self.base)) as db:
            self.assertEqual(db.execute("SELECT t.original_row, a.audio_row FROM audio_samples a "
                                        "JOIN trial t ON t.id = a.trial_id ORDER BY 1").fetchall(), [(1, 1), (3, 0)])

    def test_recordings_that_do_not_match_the_spoken_trials(self):
        for sounds in ([(1, 0), (3, 3)], [(6, 1)], [(6, 1), (6, 1)], [(6, 1), (3, 9)]):
            with self.subTest(sounds=sounds), tempfile.TemporaryDirectory() as root:
                write_volunteer(root, sounds=sounds)
                self.root = root
                self.refused("do not name exactly the 2 spoken EEG rows")

    def test_recording_of_another_word(self):
        write_volunteer(self.root, sounds=[(3, 1), (6, 3)])
        self.refused("audio row 0 says I and its EEG row 1 says Arriba")

    def test_missing_audio_file(self):
        write_volunteer(self.root)
        write_volunteer(self.root, "S02", audio=False)
        self.refused("no S02_Audio.mat")

    def test_folder_without_volunteers(self):
        self.refused("no folder S01")


class Mirror(unittest.TestCase):
    """No network: the record and the files come from a dictionary."""

    def download(self, dest, served, sums=None):
        listed = {"files": [{"key": n, "size": len(b), "links": {"self": f"http://x/{n}"},
                             "checksum": "md5:" + (sums or {}).get(n, hashlib.md5(b).hexdigest())} for n, b in served.items()]}
        self.asked = []

        def answer(request, timeout):
            self.asked.append(request.full_url)
            if request.full_url == MIRROR.RECORD:
                return io.BytesIO(json.dumps(listed).encode())
            return io.BytesIO(served[request.full_url.rsplit("/", 1)[1]])

        with mock.patch.object(MIRROR.urllib.request, "urlopen", answer), \
                mock.patch.object(sys, "argv", ["x", "--dest", dest]), contextlib.redirect_stdout(io.StringIO()):
            MIRROR.main()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = tmp.name
        self.served = {name: name.encode() * 50 for name in MIRROR.WANTED}

    def test_fetches_only_what_is_not_here(self):
        with open(os.path.join(self.dest, "S01.zip"), "wb") as f:
            f.write(self.served["S01.zip"])
        with open(os.path.join(self.dest, "S02.zip"), "wb") as f:
            f.write(b"damaged")
        self.download(self.dest, self.served)
        self.assertEqual(len(self.asked), 1 + 14)
        self.assertNotIn("http://x/S01.zip", self.asked)
        for name, content in self.served.items():
            with open(os.path.join(self.dest, name), "rb") as f:
                self.assertEqual(f.read(), content, name)

    def test_refuses_a_file_that_does_not_match(self):
        with self.assertRaisesRegex(SystemExit, "S03.zip arrived different"):
            self.download(self.dest, self.served, {"S03.zip": "0" * 32})
        self.assertFalse(os.path.exists(os.path.join(self.dest, "S03.zip")))

    def test_refuses_a_record_that_lost_a_file(self):
        del self.served["S15.zip"]
        with self.assertRaisesRegex(SystemExit, "no longer lists S15.zip"):
            self.download(self.dest, self.served)


if __name__ == "__main__":
    unittest.main()
