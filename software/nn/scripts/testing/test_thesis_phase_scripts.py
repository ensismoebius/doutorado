#!/usr/bin/env python3
"""Tests for the thesis pipeline scripts: 00_thesis_generate_profiles.py,
01_thesis_phase00_rank.py, thesis_build_phase00_paraconsistent_tables.py,
thesis_build_phase01_auth_tables.py, thesis_build_biomex_tables.py and
thesis_cross_profile_significance.py.

Stdlib unittest (no pytest needed). Drives the scripts end-to-end on the profiles
00_thesis_generate_profiles.py generates (in memory or into a temporary directory, never the
tree) and synthetic results in the format thesis writes: winner selection, ranking stability,
the winners written into the Phase 01 profiles, both table builders and the significance
tests. GeneratedTree also checks the tracked profiles are exactly what the generator writes
from the tracked winners.json.

Run:  python3 scripts/testing/test_thesis_phase_scripts.py
"""
import contextlib
import csv
import importlib.util
import io
import json
import re
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(os.path.dirname(HERE), "pipeline", "thesis")
RANK = os.path.join(PIPELINE_DIR, "01_thesis_phase00_rank.py")
TABLES = os.path.join(PIPELINE_DIR, "thesis_build_phase00_paraconsistent_tables.py")
AUTH_TABLES = os.path.join(PIPELINE_DIR, "thesis_build_phase01_auth_tables.py")
SIGNIFICANCE = os.path.join(PIPELINE_DIR, "thesis_cross_profile_significance.py")
BIOMEX_TABLES = os.path.join(PIPELINE_DIR, "thesis_build_biomex_tables.py")

GENERATE = os.path.join(PIPELINE_DIR, "00_thesis_generate_profiles.py")
NN = os.path.dirname(os.path.dirname(HERE))
TRACKED_WINNERS = os.path.join(NN, "results", "thesis", "phase00", "winners.json")
TRACKED_CALIBRATION = os.path.join(NN, "results", "thesis", "dysphonia_calibration",
                                   "calibration.json")
HERE_PIPE = os.path.join(NN, "scripts", "pipeline", "thesis")
CALIBRATION_SCRIPT = os.path.join(NN, "scripts", "pipeline", "thesis",
                                  "05_thesis_dysphonia_calibration.py")
SIGNALS = ("voice", "eegpron", "eegimag")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _load(GENERATE, "thesis_generate_profiles")
RANK_MOD = _load(RANK, "thesis_phase00_rank")
TABLES_MOD = _load(TABLES, "thesis_phase00_tables")
TDBN_REPORT = _load(os.path.join(PIPELINE_DIR, "12_thesis_tdbn_ablation_report.py"),
                    "thesis_tdbn_ablation_report")


def generated(phase, winners=None, fused="voice"):
    """{stem: profile} exactly as 00_thesis_generate_profiles.py writes them, so the fixtures
    carry the real names and the real schema (a hand-written fixture drifted from both and
    left 25 of these tests failing against scripts that were right). Phase 01 and BIOMEX-DB
    carry the tracked winners unless the test passes its own."""
    if phase == "phase00":
        rows = GEN.phase00()
    else:
        winners = winners or GEN.load_winners(TRACKED_WINNERS)
        rows = {"phase01": GEN.phase01, "biomex": GEN.biomex}[phase](winners, fused)
    return {os.path.basename(rel)[:-len(".json")]: prof for rel, prof in rows}


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def rep_tags(prof):
    """thesis.cpp appends _rep<k> to the run_tag only when repeats > 1; files add e05_."""
    tag, reps = prof["experiment"]["run_tag"], prof["experiment"]["repeats"]
    return [f"e05_{tag}"] if reps == 1 else [f"e05_{tag}_rep{k}" for k in range(reps)]


# Speaker subsets as thesis writes them: leave-one-speaker-out and Phase 01 training folds.
SUBSETS = ("loso:1", "loso:2", "loso:3", "fold:0:0", "fold:0:1")


def write_para(res, prof, d, subset_d=None, label="x"):
    """The two CSVs a Phase 00 run writes per repetition (write_paraconsistent_csv and the
    subsets file). g2 = 0, so d_penalized == d_truth."""
    for t in rep_tags(prof):
        os.makedirs(res, exist_ok=True)
        with open(os.path.join(res, f"{t}_paraconsistent.csv"), "w") as f:
            f.write("label,alpha,beta,g1,g2,d_truth,d_penalized\n")
            f.write(f"{label},0.8,0.2,0.6,0.0,{d},{d}\n")
        with open(os.path.join(res, f"{t}_paraconsistent_subsets.csv"), "w") as f:
            f.write("subset,label,alpha,beta,d_truth,d_penalized\n")
            for i, sub in enumerate(SUBSETS):
                v = (subset_d or {}).get(sub, d + 0.001 * i)
                f.write(f"{sub},{label},0.8,0.2,{v},{v}\n")


# Per signal: the handcrafted winner, a handcrafted loser, and the best of the other two
# families (the ranking needs one per family). D_penalized: lower is better.
PHASE00_FIXTURE = {"p00_hc_haar_lfcc_c1": 0.20, "p00_hc_daub10_lfcc_c1": 0.35,
                   "p00_ae_ann_tiny": 0.50, "p00_pca_k8": 0.45}
# Different winners per signal, so the generator test can tell which winner went where.
WINNER = {"voice": "p00_hc_haar_lfcc_c1", "eegpron": "p00_hc_daub10_lfcc_c1",
          "eegimag": "p00_hc_haar_lfcc_c1"}


def phase00_fixture(p00, res):
    all00 = generated("phase00")
    for sig in SIGNALS:
        for stem, d in PHASE00_FIXTURE.items():
            if stem.startswith("p00_hc_"):
                d = 0.20 if stem == WINNER[sig] else 0.35
            name = f"{stem}_{sig}"
            write_json(os.path.join(p00, f"{name}.json"), all00[name])
            write_para(res, all00[name], d)
    return all00


class PhaseScripts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.p00 = os.path.join(self.tmp, "phase00")
        self.res = os.path.join(self.tmp, "results")
        self.all00 = phase00_fixture(self.p00, self.res)
        self.winners = os.path.join(self.tmp, "winners.json")
        self.stability = os.path.join(self.tmp, "winner_stability.csv")

    def rank(self):
        return subprocess.run(
            [sys.executable, RANK, "--profiles-dir", self.p00, "--results-dir", self.res,
             "--out", self.winners, "--stability-out", self.stability],
            check=False, capture_output=True, text=True)

    def run_rank(self):
        r = self.rank()
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(self.winners) as f:
            return json.load(f)

    def para(self, stem, rep=0):
        return os.path.join(self.res, f"e05_e05_{stem}_rep{rep}_paraconsistent.csv")

    def test_rank_refuses_a_missing_repetition(self):
        # 2 of 3 repetitions: averaging what is there would rank a different estimate.
        os.remove(self.para("p00_hc_haar_lfcc_c1_voice", 2))
        r = self.rank()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("rep2_paraconsistent.csv", r.stderr)
        self.assertFalse(os.path.exists(self.winners))

    def test_rank_refuses_a_missing_subsets_file(self):
        os.remove(self.para("p00_pca_k8_eegpron", 1).replace(".csv", "_subsets.csv"))
        r = self.rank()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("rep1_paraconsistent_subsets.csv", r.stderr)

    def test_rank_ignores_a_tag_that_only_shares_the_prefix(self):
        # e05_<tag>* used to glob ..._voice_extra_* into ..._voice's mean.
        stray = dict(self.all00["p00_hc_haar_lfcc_c1_voice"])
        stray["experiment"] = dict(stray["experiment"],
                                   run_tag="e05_p00_hc_haar_lfcc_c1_voice_extra")
        write_para(self.res, stray, 9.0)
        winners = self.run_rank()
        self.assertAlmostEqual(winners["voice"]["d_penalized"], 0.20, places=6)

    def test_rank_refuses_a_csv_without_d_penalized(self):
        with open(self.para("p00_hc_haar_lfcc_c1_voice"), "w") as f:
            f.write("label,alpha,beta,g1,g2,d_truth\nhandcrafted,0.8,0.2,0.6,0.0,0.2\n")
        r = self.rank()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("d_penalized", r.stderr)

    def test_rank_refuses_more_than_one_scored_row(self):
        with open(self.para("p00_hc_haar_lfcc_c1_voice"), "a") as f:
            f.write("other,0.8,0.2,0.6,0.0,0.1,0.1\n")
        r = self.rank()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("2 data rows", r.stderr)

    def test_rank_requires_every_argument(self):
        for drop in ("--out", "--stability-out"):
            args = {"--profiles-dir": self.p00, "--results-dir": self.res,
                    "--out": self.winners, "--stability-out": self.stability}
            del args[drop]
            r = subprocess.run([sys.executable, RANK] + [x for kv in args.items() for x in kv],
                               check=False, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, drop)
            self.assertIn(drop, r.stderr)

    def test_rank_refuses_a_signal_without_one_family(self):
        os.remove(os.path.join(self.p00, "p00_pca_k8_eegimag.json"))
        r = self.rank()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no pca profile", r.stderr)

    def test_rank_picks_min_d_penalized_per_signal_and_family(self):
        winners = self.run_rank()
        for sig in SIGNALS:
            want = self.all00[f"{WINNER[sig]}_{sig}"]["feature_extraction"]
            self.assertEqual(winners[sig]["feature_extraction"], want, sig)
            self.assertAlmostEqual(winners[sig]["d_penalized"], 0.20, places=6)
            self.assertEqual(winners[sig]["by_family"]["pca"]["label"], "pca/k8")
            self.assertEqual(winners[sig]["by_family"]["ae"]["label"], "autoencoder/ann-ae/latent8")

    def others(self, scores):
        """Alternative autoencoders {profile name: D_penalized}, in the folders of their phases; the arguments that rank them too."""
        rows = {os.path.basename(rel)[:-5]: prof for rel, prof in (*GEN.phase00_depth(), *GEN.phase00_neuron())}
        folders = {"p00d": [os.path.join(self.tmp, x) for x in ("p00depth", "res_depth")],
                   "p00n": [os.path.join(self.tmp, x) for x in ("p00neuron", "res_neuron")]}
        for name, d in scores.items():
            profiles, results = folders[name[:4]]
            write_json(os.path.join(profiles, f"{name}.json"), rows[name])
            write_para(results, rows[name], d)
        return rows, ["--profiles-dir", self.p00, *(f[0] for f in folders.values()), "--results-dir", self.res, *(f[1] for f in folders.values()),
                      "--out", self.winners, "--stability-out", self.stability]

    def test_rank_takes_a_deeper_autoencoder_or_another_neuron_when_it_is_the_best(self):
        rows, args = self.others({"p00d_l4_ae_ann_base_voice": 0.21, "p00d_l3_ae_ann_tiny_eegpron": 9.0, "p00n_linear_ae_snn_latency_small_eegpron": 0.22,
                                  # The initial arm repeats phase00: it must not be ranked, whatever it scored.
                                  "p00n_base_ae_snn_latency_small_eegimag": 0.01})
        r = subprocess.run([sys.executable, RANK, *args], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(self.winners) as f:
            winners = json.load(f)
        best = {sig: winners[sig]["by_family"]["ae"] for sig in SIGNALS}
        self.assertEqual({sig: b["label"] for sig, b in best.items()},
                         {"voice": "autoencoder/ann-ae/latent32/layers4", "eegpron": "autoencoder/snn-ae/latency/latent16/surrogate-piecewise_linear",
                          "eegimag": "autoencoder/ann-ae/latent8"})
        self.assertEqual(best["voice"]["feature_extraction"], rows["p00d_l4_ae_ann_base_voice"]["feature_extraction"])
        self.assertEqual(GEN.load_winners(self.winners), winners)
        cell = next(p for rel, p in GEN.phase01(winners, "voice") if rel.endswith("p01_cmp-ae_voice_dep.json"))
        self.assertEqual(cell["feature_extraction"], rows["p00d_l4_ae_ann_base_voice"]["feature_extraction"])

    def test_every_autoencoder_has_a_name_of_its_own_without_a_comma(self):
        # csvsimple drops a row with a comma inside a field from the PDF, without an error.
        auth = _load(AUTH_TABLES, "auth_tables")
        for name in (RANK_MOD.extractor_label, auth.chosen_label):
            labels = [name(fe) for fe in GEN.autoencoder_arms("voice")]
            self.assertEqual(len(set(labels)), 81)
            self.assertFalse([label for label in labels if "," in label])
        for rel, prof in (*GEN.phase00_depth(), *GEN.phase00_neuron()):  # the tables of both chapters call it the same
            stem = os.path.basename(rel)[:-5]
            if not stem.startswith("p00n_base_"):
                self.assertEqual(TABLES_MOD.parse_profile(stem, TABLES_MOD.signal_of(prof))["label"], auth.chosen_label(prof["feature_extraction"]), rel)

    def test_generate_refuses_an_autoencoder_choice_made_from_other_results(self):
        decisions = os.path.join(self.tmp, "decisions")
        write_json(os.path.join(decisions, "pfae.json"), {"decision": "pfae", "inputs": ["results/thesis/pfae/gone.json"], "inputs_sha256": "0",
                                                          "cells": {"coretto2017/voice/all/rep0/fold0": {"extractor": "x"}}})
        r = self.generate("--winners", TRACKED_WINNERS, "--fused", "voice", "--calibration", TRACKED_CALIBRATION, "--decisions-dir", decisions)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("changed or are gone", r.stderr)
        self.assertIn("Nothing was written", r.stderr)

    def test_stability_records_every_subset_of_every_signal(self):
        self.run_rank()
        with open(self.stability, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sorted((r["signal"], r["subset"]) for r in rows),
                         sorted((s, sub) for s in SIGNALS for sub in SUBSETS))
        self.assertTrue(all(r["full_winner_rank"] == "1" for r in rows))

    def generate(self, *args):
        """The generator's CLI, only for calls that must refuse: a success would write the
        real tree."""
        return subprocess.run([sys.executable, GENERATE, *args], check=False,
                              capture_output=True, text=True)

    def test_generate_requires_the_fused_choice(self):
        self.run_rank()
        r = self.generate("--winners", self.winners)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--fused", r.stderr)

    def test_generate_requires_the_calibration(self):
        self.run_rank()
        r = self.generate("--winners", self.winners, "--fused", "voice")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--calibration", r.stderr)

    def test_generate_requires_winners_or_phase00_only(self):
        r = self.generate()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--winners", r.stderr)
        r = self.generate("--phase00-only", "--fused", "voice")
        self.assertNotEqual(r.returncode, 0)

    def test_help_writes_nothing(self):
        # Running the old generator with --help regenerated the tree (it took no arguments).
        manifest = os.path.join(GEN.PROFILES, "profiles.manifest")
        before = os.stat(manifest).st_mtime_ns
        self.assertEqual(self.generate("--help").returncode, 0)
        self.assertEqual(os.stat(manifest).st_mtime_ns, before)

    def test_winners_reach_each_source(self):
        winners = self.run_rank()
        p01 = generated("phase01", GEN.load_winners(self.winners))
        for sig in SIGNALS:
            self.assertEqual(p01[f"p01_dsnn_{sig}_indep_flat_std"]["feature_extraction"],
                             winners[sig]["feature_extraction"], sig)
        # fused <- the declared --fused voice; a comparison profile <- its family's best
        self.assertEqual(p01["p01_dsnn_earlypron_indep_flat_std"]["feature_extraction"],
                         winners["voice"]["feature_extraction"])
        for sig in SIGNALS:
            for fam in ("hc", "ae", "pca"):
                self.assertEqual(p01[f"p01_cmp-{fam}_{sig}_dep"]["feature_extraction"],
                                 winners[sig]["by_family"][fam]["feature_extraction"])
        bx = generated("biomex", GEN.load_winners(self.winners))
        self.assertEqual(bx["bx01_dsnn_eegpron_dep_flat_std"]["feature_extraction"],
                         winners["eegpron"]["feature_extraction"])

    def test_fused_eeg_option(self):
        winners = self.run_rank()
        p01 = generated("phase01", GEN.load_winners(self.winners), fused="eeg")
        # early fusion of pronounced EEG <- the pronounced-EEG winner, not the voice one
        self.assertEqual(p01["p01_dsnn_earlypron_indep_flat_std"]["feature_extraction"],
                         winners["eegpron"]["feature_extraction"])
        self.assertNotEqual(winners["eegpron"]["feature_extraction"],
                            winners["voice"]["feature_extraction"])

    def test_an_autoencoder_winner_outside_its_budget_is_refused(self):
        self.run_rank()
        winners = GEN.load_winners(self.winners)
        winners["voice"] = winners["voice"]["by_family"]["ae"] | {
            "by_family": winners["voice"]["by_family"]}
        with self.assertRaises(SystemExit) as e:
            list(GEN.phase01(winners, "voice"))   # the grid trains 50 epochs, the AE 100
        self.assertIn("ranked at 100 epochs", str(e.exception))

    def test_a_winners_file_missing_a_family_is_refused(self):
        winners = self.run_rank()
        del winners["eegimag"]["by_family"]["pca"]
        write_json(self.winners, winners)
        with self.assertRaises(SystemExit) as e:
            GEN.load_winners(self.winners)
        self.assertIn("'eegimag' has no best ['pca']", str(e.exception))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class GeneratedTree(unittest.TestCase):
    """The tracked profiles are the generator's output from the tracked winners.json.

    Catches the silent failure the placeholder design had: a tree regenerated without its
    winners, a winners.json re-ranked without regenerating, or a hand edit to a profile."""

    # A --phase00-only tree is a committed state too: between a re-run of Phase 00 and its
    # ranking (2026-12-02, the per-signal DTWPT levels). The manifest declares it; then no
    # winners or calibration are named, and the tree must hold Phase 00 and the level sweeps
    # alone -- no profile whose extractor would have to come from winners nobody re-ranked.
    @staticmethod
    def phase00_only():
        with open(os.path.join(GEN.PROFILES, "profiles.manifest"), encoding="utf-8") as f:
            declared = any(l.startswith("# phase00 only:") for l in f)
        named = GEN.manifest_winners() is not None or GEN.manifest_calibration() is not None
        if declared == named:
            raise AssertionError("profiles.manifest must either name winners + calibration or "
                                 "declare '# phase00 only:', exactly one of the two")
        return declared

    def test_the_manifest_names_the_tracked_winners(self):
        if self.phase00_only():
            self.assertIsNone(GEN.manifest_winners())
            return
        rel, sha, fused = GEN.manifest_winners()
        self.assertEqual(os.path.join(NN, rel), TRACKED_WINNERS)
        self.assertEqual(sha, GEN.sha256(TRACKED_WINNERS),
                         "winners.json changed after the profiles were generated: run "
                         "00_thesis_generate_profiles.py --winners ... --fused " + fused)

    def test_the_manifest_names_the_tracked_calibration(self):
        if self.phase00_only():
            self.assertIsNone(GEN.manifest_calibration())
            return
        rel, sha = GEN.manifest_calibration()
        self.assertEqual(os.path.join(NN, rel), TRACKED_CALIBRATION)
        self.assertEqual(sha, GEN.sha256(TRACKED_CALIBRATION),
                         "calibration.json changed after the profiles were generated: run "
                         "00_thesis_generate_profiles.py ... --calibration " + rel)

    def test_world_constants_are_the_calibrated_ones(self):
        # The generator's tremor rate and break length must be those the calibration used.
        # Both read thesis_parameters.toml: what can go wrong is one of them reading another key.
        with open(CALIBRATION_SCRIPT, encoding="utf-8") as f:
            text = f.read()
        for name in ("TREMOR_RATE_HZ", "BREAK_MS"):
            m = re.search(rf'^{name} = _PARAMS\.get\("([a-z0-9_.]+)"\)', text, re.M)
            self.assertIsNotNone(m, name)
            self.assertEqual(GEN._PARAMS.get(m.group(1)), getattr(GEN, name), name)

    def test_world_grid_shape(self):
        rows = list(GEN.world(GEN.load_winners(TRACKED_WINNERS), "voice",
                              GEN.load_calibration(TRACKED_CALIBRATION)))
        by_phase = {}
        for rel, _ in rows:
            by_phase[rel.split("/")[0]] = by_phase.get(rel.split("/")[0], 0) + 1
        self.assertEqual(by_phase, {"world": 5 * 2 * 15, "bxworld": 3 * 2 * 15})
        profiles = [p for _, p in rows]
        self.assertTrue(all(p["degradation"]["profile"] != "diplophonia" for p in profiles))
        controls = [p for p in profiles if p["degradation"]["profile"] == "resynthesis_control"]
        self.assertEqual(len(controls), (5 + 3) * 2)

    def test_every_tracked_profile_is_what_the_generator_writes(self):
        rows = list(GEN.phase00()) + list(GEN.phase00_levels()) + list(GEN.phase00_frames())
        rows += list(GEN.phase00_neuron()) + list(GEN.phase00_depth())
        if not self.phase00_only():
            _, _, fused = GEN.manifest_winners()
            winners = GEN.load_winners(TRACKED_WINNERS)
            requests = GEN.load_calibration(TRACKED_CALIBRATION)
            choice = GEN.manifest_autoencoder_choice()
            taken = None if choice is None else GEN.load_autoencoder_choice(os.path.join(NN, choice[0]))
            if choice is not None:
                self.assertEqual(choice[1], GEN.sha256(os.path.join(NN, choice[0])),
                                 "the autoencoder choice changed after the profiles were generated")
            rows += list(GEN.phase01(winners, fused)) + \
                list(GEN.biomex(winners, fused)) + list(GEN.pilot(winners, fused)) + \
                list(GEN.world(winners, fused, requests)) + list(GEN.per_fold(requests, taken))
        differ = []
        for rel, prof in rows:
            with open(os.path.join(GEN.PROFILES, rel), encoding="utf-8") as f:
                if json.load(f) != prof:
                    differ.append(rel)
        self.assertEqual(differ, [], "profiles that are not the generator's output")
        with open(os.path.join(GEN.PROFILES, "profiles.manifest"), encoding="utf-8") as f:
            listed = sorted(l.strip() for l in f if l.strip() and not l.startswith("#"))
        self.assertEqual(listed, sorted(["debug.json"] + [rel for rel, _ in rows]))


class PerFoldProfiles(unittest.TestCase):
    """The per-fold protocol's profiles (.wiki/Experiments/Thesis-Per-Fold-Protocol.md): the
    mirror of the fixed grid's flat standardized cells, the Phase 00 set as candidates, and
    none of the keys the selection owns."""

    @classmethod
    def setUpClass(cls):
        cls.rows = list(GEN.per_fold(GEN.load_calibration(TRACKED_CALIBRATION)))
        cls.profiles = {os.path.basename(rel)[:-5]: prof for rel, prof in cls.rows}

    def test_shape(self):
        by_dir = {}
        for rel, _ in self.rows:
            by_dir[rel.split("/")[0]] = by_dir.get(rel.split("/")[0], 0) + 1
        self.assertEqual(by_dir, {"perfold": 7 * 2 * 3 + 5 * 8 + 3 * 3 * 2,
                                  "pfbiomex": 4 * 2 * 3 + 3 * 8,
                                  "pfworld": 5 * 2 * 15, "pfbxworld": 3 * 2 * 15,
                                  "pftdbn": 7 * 2 + 4 * 2,  # its arm without tdBN is pfneuron's base
                                  "pflvl4": 3 * (2 + 1) * 2,
                                  "pfneuron": 10 * 7 * 2 + 10 * 4 * 2, "pfae": 2 * (3 + 2),
                                  # 2 networks x (3 + 2 signals) x 2 texts x (0 blocks, and 1, 2, 4, 8 with and without the shortcut)
                                  "pfskip": 2 * (3 + 2) * 2 * (1 + 2 * 4),
                                  # 2 BIOMEX-DB trains (hc, pca) + 6 clean scores + 12 whisper l100 scores (2 bases x 3 families x 2 scopes)
                                  "pfext": 2 + 6 + 12})

    def test_the_autoencoder_choice_ranks_every_tested_autoencoder(self):
        """pfae: the 12 autoencoders of the per-fold cells first, unchanged and in their order; then the 33
        other SNN-AEs of p00neuron; then more encoder layers. Every other key is the cosine cell's own."""
        for prefix, orig, signals in (("pfae", "pf01", SIGNALS), ("pfbxae", "pfbx01", ("voice", "eegpron"))):
            for sig in signals:
                got = json.loads(json.dumps(self.profiles[f"{prefix}_{sig}_dep"]))
                want = json.loads(json.dumps(self.profiles[f"{orig}_cosine_{sig}_dep"]))
                mine, all_ = (p["selection"].pop("extractor_candidates") for p in (got, want))
                self.assertEqual(mine[:12], [c for c in all_ if c["feature_extraction"]["strategy"] == "autoencoder"])
                arms = [prof["feature_extraction"] for rel, prof in GEN.phase00_neuron()
                        if rel.endswith(f"_{sig}.json") and "/p00n_base_" not in rel]
                self.assertEqual([c["feature_extraction"] for c in mine[12:45]], arms)
                self.assertEqual(len({json.dumps(c, sort_keys=True) for c in mine}), 81)
                self.check_depths(mine[:12], mine[45:])
                # The other list of the choice: every candidate of the main runs that is no autoencoder, in their order.
                other = json.loads(json.dumps(self.profiles[f"{prefix[:-2]}cl_{sig}_dep"]))
                self.assertEqual(other["selection"].pop("extractor_candidates"),
                                 [c for c in all_ if c["feature_extraction"]["strategy"] != "autoencoder"])
                for p in (got, want, other):
                    del p["experiment"]["run_tag"], p["dataset"]["results_dir"]
                self.assertEqual(got, want)
                self.assertEqual(other, want)

    def test_a_second_run_touches_only_the_profiles_that_change(self):
        """The date of a profile asks for a new installation on the grid, so an equal profile keeps its date; and the choice
        of the networks (different in each fold) does not stop the generator: the tasks read it from fold_choices.json."""
        with tempfile.TemporaryDirectory() as tmp:
            decisions, tree = os.path.join(tmp, "decisions"), os.path.join(tmp, "profiles")
            os.makedirs(decisions)
            with open(os.path.join(decisions, "pfskip.json"), "w", encoding="utf-8") as f:
                json.dump({"cells": {"a": {"residual_shortcut": True, "residual_blocks": 1},
                                     "b": {"residual_shortcut": False, "residual_blocks": 4}}}, f)
            command = ["--winners", TRACKED_WINNERS, "--fused", "voice", "--calibration", TRACKED_CALIBRATION, "--decisions-dir", decisions]
            with mock.patch.object(GEN, "PROFILES", tree), contextlib.redirect_stdout(io.StringIO()):
                GEN.main(command)
                files = [os.path.join(d, n) for d, _, names in os.walk(tree) for n in names if n != "profiles.manifest"]
                for path in files:
                    os.utime(path, (1, 1))
                edited, extra = os.path.join(tree, "perfold", "pf01_dsnn_voice_dep.json"), os.path.join(tree, "perfold", "by_hand.json")
                with open(edited, encoding="utf-8") as f:
                    before = f.read()
                for path in (edited, extra):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("{}")
                GEN.main(command)
                self.assertEqual([p for p in files if os.path.getmtime(p) != 1], [edited])
                with open(edited, encoding="utf-8") as f:
                    self.assertEqual(f.read(), before)
                self.assertFalse(os.path.exists(extra))
                GEN.main(["--phase00-only", "--decisions-dir", decisions])
                self.assertFalse(os.path.exists(os.path.join(tree, "perfold")))

    def test_the_autoencoders_the_folds_took_are_offered_last_and_only_where_they_won(self):
        new_voice, new_ae = list(GEN.autoencoder_arms("voice"))[57], list(GEN.autoencoder_arms("eegpron"))[20]
        old = GEN.extractor_candidates("voice")[0]["feature_extraction"]
        cells = {"biomex2021/voice/all/rep0/fold0": old, "biomex2021/voice/all/rep0/fold1": new_voice,
                 "biomex2021/voice/all/rep1/fold1": new_voice, "coretto2017/voice/all/rep0/fold0": old,
                 "coretto2017/eegpron/ae/rep2/fold4": new_ae}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pfae.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"cells": {k: {"extractor": GEN.in_one_line(fe)} for k, fe in cells.items()}}, f)
            taken = GEN.load_autoencoder_choice(path)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"cells": {"biomex2021/voice/all/rep0/fold0": {"extractor": "autoencoder of nobody"}}}, f)
            with self.assertRaisesRegex(SystemExit, "is no candidate"):
                GEN.load_autoencoder_choice(path)
        rows = {rel: prof for rel, prof in GEN.per_fold(GEN.load_calibration(TRACKED_CALIBRATION), taken)}
        grown = {}
        for rel, before in self.rows:
            after = rows[rel]
            if after == before:
                continue
            was, now = (p["selection"]["extractor_candidates"] for p in (before, after))
            self.assertEqual(now[:len(was)], was, rel)  # what was offered keeps its place
            grown[rel] = [c["feature_extraction"] for c in now[len(was):]]
            self.assertEqual(now[-1]["training"], GEN.AE_TRAINING, rel)
        for rel, fes in grown.items():
            self.assertEqual(fes, [new_ae] if "cmp-ae" in rel else [new_voice], rel)
        # The voice winner feeds the two fusions too. The rankings themselves (pfae) stay as they are.
        self.assertEqual({rel.split("/")[0] for rel in grown}, {"perfold", "pfbiomex", "pfbxworld", "pftdbn", "pfneuron", "pfskip", "pfext"})
        # The shortcut test reads the same winner, in the one signal where it is new.
        skip = [r for r in grown if r.startswith("pfskip/")]
        self.assertEqual(len(skip), 2 * 2 * 9)
        self.assertTrue(all(r.startswith("pfskip/pfbxskip_") and "_voice_" in r for r in skip))
        self.assertEqual(sorted(r for r in grown if r.startswith("perfold/")),
                         ["perfold/pf01_cmp-ae_eegpron_dep.json", "perfold/pf01_cmp-ae_eegpron_indep.json"])
        self.assertEqual(sum(r.startswith("pfneuron/pfbxn_") for r in grown), 10 * 3 * 2)
        self.assertFalse([r for r in grown if "eegpron" in r and "cmp-ae" not in r])

    def test_the_shortcut_test_offers_every_winner_that_is_not_handcrafted(self):
        """Its networks compete with those of pfneuron, so they have to read the winner's vector, also when an old
        autoencoder or a PCA wins: those are candidates of pfneuron already, but not of the shortcut test."""
        offered = [c["feature_extraction"] for c in GEN.extractor_candidates("eegpron")]
        pca = next(fe for fe in offered if fe["strategy"] == "pca")
        old_ae = next(fe for fe in offered if fe["strategy"] == "autoencoder")
        cells = {f"coretto2017/eegpron/all/rep0/fold{i}": {"extractor": GEN.in_one_line(fe)} for i, fe in enumerate((offered[0], pca, old_ae))}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pfae.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"cells": cells}, f)
            rows = dict(GEN.per_fold(GEN.load_calibration(TRACKED_CALIBRATION), GEN.load_autoencoder_choice(path)))
        got = rows["pfskip/pfskip_dsnn_eegpron_dep_b2_skip.json"]["selection"]["extractor_candidates"]
        classic = GEN.extractor_candidates("eegpron", "hc")
        self.assertEqual(got[:len(classic)], classic)
        self.assertEqual(sorted(GEN.in_one_line(c["feature_extraction"]) for c in got[len(classic):]), sorted(map(GEN.in_one_line, (pca, old_ae))))
        self.assertEqual(["training" in c for c in got[len(classic):]], [c["feature_extraction"]["strategy"] == "autoencoder" for c in got[len(classic):]])
        self.assertEqual(rows["pfneuron/pfn_base_eegpron_dep.json"]["selection"]["extractor_candidates"], GEN.extractor_candidates("eegpron"))

    def check_depths(self, initial, deeper):
        """Each initial autoencoder comes back with every depth whose first layer is at most the 256
        input values wide, and nothing else changed."""
        def widths(cand, side):
            return [s.split(":")[1] for s in cand["feature_extraction"]["autoencoder"][side]]
        found = []
        for cand in deeper:
            enc = [int(w) for w in widths(cand, "encoder_layer_spec")]
            self.assertEqual(enc, [enc[-1] * 2 ** k for k in range(len(enc) - 1, -1, -1)])
            self.assertEqual(widths(cand, "decoder_layer_spec"), [str(w) for w in enc[-2::-1]] + ["output"])
            self.assertLessEqual(enc[0], 256)
            ae = json.loads(json.dumps(cand))["feature_extraction"]["autoencoder"]
            for side in ("encoder_layer_spec", "decoder_layer_spec"):
                self.assertTrue(all(s.endswith(":leaky") for s in ae[side][:-1]))
            # back to 2 layers it is one of the initial ones
            ae["encoder_layer_spec"] = ae["encoder_layer_spec"][-2:]
            ae["decoder_layer_spec"] = [ae["decoder_layer_spec"][0], "linear:output:identity"]
            same = [i for i, c in enumerate(initial) if c["feature_extraction"]["autoencoder"] == ae]
            self.assertEqual(len(same), 1)
            self.assertEqual(cand["training"], initial[same[0]]["training"])
            found.append((same[0], len(enc)))
        depths = {8: (3, 4, 5, 6), 16: (3, 4, 5), 32: (3, 4)}
        want = {(i, n) for i, c in enumerate(initial) for n in depths[int(widths(c, "encoder_layer_spec")[-1])]}
        self.assertEqual((len(found), set(found)), (36, want))

    def test_tdbn_ablation_arms_differ_only_in_the_normalization(self):
        """pftdbn: the arm with tdBN is the network test's initial DSNN (pfneuron, base) plus tdBN; nothing else
        (names, results directory, and the hidden layer that test also scores) may differ, or the ablation measures two things."""
        def strip(prof):
            prof = json.loads(json.dumps(prof))
            prof["experiment"].pop("name", None)
            prof["experiment"].pop("run_tag", None)
            prof["dataset"].pop("results_dir")
            prof["training"].pop("batch_normalization")
            prof["training"].pop("tdbn_alpha", None)
            prof["selection"].pop("score_hidden_layer", None)
            return prof
        n = 0
        for prefix, orig in (("pftd", "pfn"), ("pfbxtd", "pfbxn")):
            for name, tdbn in self.profiles.items():
                if not name.startswith(prefix + "_"):
                    continue
                self.assertTrue(name.startswith(prefix + "_tdbn_"), name)
                without = self.profiles[f"{orig}_base_{name[len(prefix + '_tdbn_'):]}"]
                self.assertEqual(without["training"]["batch_normalization"], "none")
                self.assertNotIn("tdbn_alpha", without["training"])
                self.assertEqual(tdbn["training"]["batch_normalization"], "threshold-dependent")
                self.assertEqual(tdbn["training"]["tdbn_alpha"], GEN.TDBN_ALPHA)
                self.assertEqual(strip(without), strip(tdbn), name)
                n += 1
        self.assertEqual(n, 7 * 2 + 4 * 2)

    def test_the_level_4_cells_differ_only_in_the_level(self):
        """pflvl4: each EEG cell of the per-fold protocol with every handcrafted candidate at level 4."""
        names = [n for n in self.profiles if n.startswith(("pfl4_", "pfbxl4_"))]
        self.assertEqual(len(names), 18)
        self.assertEqual(len({rel for rel, _ in self.rows}), len(self.rows))  # no profile written twice
        for name in names:
            got = json.loads(json.dumps(self.profiles[name]))
            want = json.loads(json.dumps(self.profiles[name.replace("pfbxl4_", "pfbx01_").replace("pfl4_", "pf01_")]))
            changed = 0
            for g, w in zip(got["selection"]["extractor_candidates"], want["selection"]["extractor_candidates"], strict=True):
                if g["feature_extraction"]["strategy"] == "handcrafted":
                    self.assertEqual(g["feature_extraction"]["handcrafted"].pop("dtwpt_level"), 4)
                    self.assertIn(w["feature_extraction"]["handcrafted"].pop("dtwpt_level"), (2, 3))
                    changed += 1
            self.assertEqual(changed, 46, name)
            for prof in (got, want):
                del prof["experiment"]["run_tag"], prof["dataset"]["results_dir"]
            self.assertEqual(got, want, name)

    def test_neuron_ablation_arms_change_one_key_each(self):
        """pfneuron: base is the per-fold DSNN cell with the hidden layer scored; every other DSNN
        arm changes exactly its own key, and the ann arm is the per-fold ANN cell."""
        def comparable(prof):
            prof = json.loads(json.dumps(prof))
            prof["experiment"].pop("run_tag")
            prof["dataset"].pop("results_dir")
            return prof
        changes = {"subtract": ("membrane_reset", "subtract"),
                   "fastsigmoid": ("surrogate", "fast_sigmoid"),
                   "sigmoid": ("surrogate", "sigmoid"),
                   "linear": ("surrogate", "piecewise_linear"),
                   "t8": ("snn_time_steps", 8), "t32": ("snn_time_steps", 32)}
        self.assertEqual(set(changes) | {"base"}, set(GEN.NEURON_ARMS))
        twins = {"annleaky": ("activation", "leaky_relu"), "anntanh": ("activation", "tanh")}
        self.assertEqual(set(twins) | {"ann"}, set(GEN.TWIN_ARMS))
        n = 0
        for prefix, orig in (("pfn", "pf01"), ("pfbxn", "pfbx01")):
            for name in [m for m in self.profiles if m.startswith(prefix + "_base_")]:
                cell = name[len(prefix + "_base_"):]
                for arm, kind in (("base", "dsnn"), ("ann", "ann")):
                    want = comparable(self.profiles[f"{orig}_{kind}_{cell}"])
                    self.assertIs(want["selection"]["score_hidden_layer"], False)
                    want["selection"]["score_hidden_layer"] = True
                    self.assertEqual(comparable(self.profiles[f"{prefix}_{arm}_{cell}"]), want)
                for arm, (key, value) in {**changes, **twins}.items():
                    want = comparable(self.profiles[f"{prefix}_ann_{cell}" if arm in twins else name])
                    self.assertNotEqual(want["training"][key], value)
                    want["training"][key] = value
                    self.assertEqual(comparable(self.profiles[f"{prefix}_{arm}_{cell}"]), want)
                n += 1
        self.assertEqual(n, 7 * 2 + 4 * 2)

    def test_snn_ae_neuron_ablation_changes_one_key_of_each_phase00_cell(self):
        rows = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00_neuron()}
        changes = {"base": {}, "subtract": {"membrane_reset": "subtract"},
                   "fastsigmoid": {"surrogate": "fast_sigmoid"},
                   "sigmoid": {"surrogate": "sigmoid"},
                   "linear": {"surrogate": "piecewise_linear"}}
        cells = 3 * 3 * len(SIGNALS)  # encoding x size x signal; "direct" has no reset arm
        per_arm = {arm: sum(n.startswith(f"p00n_{arm}_") for n in rows) for arm in changes}
        self.assertEqual(per_arm, {arm: cells - (cells // 3 if arm == "subtract" else 0)
                                   for arm in changes})
        base = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00()}
        for name, prof in rows.items():
            arm, cell = name[len("p00n_"):].split("_", 1)
            want = json.loads(json.dumps(base["p00_" + cell]))
            want["experiment"]["run_tag"] = prof["experiment"]["run_tag"]
            want["dataset"]["results_dir"] = "results/thesis/p00neuron"
            want["feature_extraction"]["autoencoder"].update(changes[arm])
            self.assertEqual(prof, want, name)

    def test_the_deeper_autoencoders_of_the_whole_base_are_those_of_the_folds(self):
        rows = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00_depth()}
        self.assertEqual(len(rows), 36 * len(SIGNALS))
        base = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00()}
        for sig in SIGNALS:
            mine = [prof["feature_extraction"] for name, prof in rows.items() if name.endswith(f"_{sig}")]
            self.assertEqual(mine, list(GEN.autoencoder_arms(sig))[45:])
        for name, prof in rows.items():  # only the layers change
            _, layers, cell = name.split("_", 2)
            want = json.loads(json.dumps(base["p00_" + cell]))
            want["experiment"]["run_tag"] = prof["experiment"]["run_tag"]
            want["dataset"]["results_dir"] = "results/thesis/p00depth"
            for key in ("encoder_layer_spec", "decoder_layer_spec"):
                want["feature_extraction"]["autoencoder"][key] = prof["feature_extraction"]["autoencoder"][key]
            self.assertEqual(prof, want, name)
            self.assertEqual(len(prof["feature_extraction"]["autoencoder"]["encoder_layer_spec"]), int(layers[1:]))

    def test_candidates_are_the_phase00_set_in_its_order(self):
        for sig in SIGNALS:
            want = [fe for _, fe in GEN.phase00_extractors(sig)]
            got = [c["feature_extraction"]
                   for c in self.profiles[f"pf01_dsnn_{sig}_dep"]["selection"]["extractor_candidates"]]
            self.assertEqual(got, want, sig)
        # A fusion ranks the voice (its winner feeds both parts).
        fused = self.profiles["pf01_dsnn_latepron_dep"]["selection"]
        self.assertEqual(fused["rank_modality"], "voice")
        self.assertEqual(len(fused["extractor_candidates"]),
                         len(list(GEN.phase00_extractors("voice"))))

    def test_an_autoencoder_candidate_keeps_its_phase00_budget(self):
        for c in self.profiles["pf01_ann_voice_dep"]["selection"]["extractor_candidates"]:
            if c["feature_extraction"]["strategy"] == "autoencoder":
                self.assertEqual(c["training"], GEN.AE_TRAINING)
            else:
                self.assertNotIn("training", c)

    def test_comparison_profiles_hold_one_family(self):
        for fam, strategy in (("hc", "handcrafted"), ("ae", "autoencoder"), ("pca", "pca")):
            cands = self.profiles[f"pf01_cmp-{fam}_eegpron_dep"]["selection"]["extractor_candidates"]
            self.assertTrue(cands)
            self.assertEqual({c["feature_extraction"]["strategy"] for c in cands}, {strategy})

    def test_owned_keys_are_absent_and_the_grid_is_the_rule(self):
        for name, prof in self.profiles.items():
            self.assertNotIn("feature_extraction", prof, name)
            self.assertNotIn("layer_spec", prof["classifier"], name)
            for key in ("learning_rate", "weight_decay", "nested_cv", "early_stop_patience"):
                self.assertNotIn(key, prof["training"], name)
            self.assertFalse(prof["paraconsistent"]["enabled"], name)
            grid = {k: v for k, v in prof["selection"].items() if k in GEN.SELECTION_GRID}
            want = {} if prof["classifier"]["type"] == "cosine" else dict(GEN.SELECTION_GRID)
            if name.startswith(("pfskip_", "pfbxskip_")):  # one width and one number of blocks each: the shortcut is what varies
                want.update(hidden_widths=[128], residual_blocks=[int(re.search(r"_b(\d)", name)[1])])
            self.assertEqual(grid, want, name)
        self.assertEqual(GEN.SELECTION_GRID["hidden_widths"], [64, 128, 256])
        self.assertEqual(GEN.SELECTION_GRID["residual_blocks"], [0, 1, 2])
        self.assertEqual(GEN.SELECTION_GRID["learning_rates"], [0.001, 0.0003])
        self.assertEqual(GEN.SELECTION_GRID["weight_decays"], [0.0, 0.0001])
        self.assertEqual(GEN.SELECTION_GRID["inner_k"], 4)

    def test_every_fixed_profile_declares_the_fixed_configuration(self):
        winners = GEN.load_winners(TRACKED_WINNERS)
        rows = list(GEN.phase01(winners, "voice")) + list(GEN.biomex(winners, "voice"))
        for rel, prof in rows:
            self.assertEqual(prof["selection"], {"enabled": False}, rel)
            self.assertIn("feature_extraction", prof, rel)


class LevelSweepProfiles(unittest.TestCase):
    """The DTWPT level sweep (p00lvl/): every handcrafted Phase 00 configuration at each level of
    LEVEL_SWEEP, identical to its Phase 00 twin except the level, the run tag and the folder."""

    @classmethod
    def setUpClass(cls):
        cls.rows = list(GEN.phase00_levels())
        cls.phase00 = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00()}

    def test_each_signal_uses_the_level_its_sweep_chose(self):
        # Phase 00, and through phase00_extractors the per-fold candidates, at the sweep's
        # minimum per signal (2026-12-02): voice 4, pronounced EEG 2, imagined EEG 3.
        self.assertEqual(GEN.DTWPT_LEVEL, {"voice": 4, "eegpron": 2, "eegimag": 3})
        for sig in SIGNALS:
            levels = {fe["handcrafted"]["dtwpt_level"] for _, fe in GEN.phase00_extractors(sig)
                      if fe["strategy"] == "handcrafted"}
            self.assertEqual(levels, {GEN.DTWPT_LEVEL[sig]}, sig)

    def test_count_and_levels(self):
        n_hc = sum(1 for sig in SIGNALS for _, fe in GEN.phase00_extractors(sig)
                   if fe["strategy"] == "handcrafted")
        self.assertEqual(n_hc, 138 + 46 + 46)
        n_eeg = sum(1 for sig in ("eegpron", "eegimag") for _, fe in GEN.phase00_extractors(sig)
                    if fe["strategy"] == "handcrafted")
        by_dir = {}
        for rel, _ in self.rows:
            by_dir[rel.split("/")[0]] = by_dir.get(rel.split("/")[0], 0) + 1
        self.assertEqual(GEN.LEVEL_SWEEP, (3, 4, 5, 6))  # 4: same binary + reproduction check
        self.assertEqual(GEN.EEG_LEVEL_SWEEP, (1, 2, 3))  # 3: bridge between the two deploys
        self.assertEqual(by_dir, {"p00lvl": 4 * n_hc, "p00lvle": 3 * n_eeg})

    def test_each_profile_is_its_phase00_twin_at_another_level(self):
        for rel, prof in self.rows:
            name = os.path.basename(rel)[:-5]
            level = int(re.match(r"p00l(\d)_", name).group(1))
            twin = json.loads(json.dumps(self.phase00["p00_" + name.split("_", 1)[1]]))
            twin["experiment"]["run_tag"] = "e05_" + name
            twin["dataset"]["results_dir"] = "results/thesis/" + rel.split("/")[0]
            twin["feature_extraction"]["handcrafted"]["dtwpt_level"] = level
            self.assertEqual(prof, twin, rel)


class FrameTestProfiles(unittest.TestCase):
    """The frame test (p00frm/, 2026-12-07): the 138 handcrafted voice configurations of Phase 00
    in three arms -- whole window (identical to Phase 00 but for tag and folder), frames, frames +
    deltas -- that differ from their Phase 00 twin only in transform and the frame keys."""

    @classmethod
    def setUpClass(cls):
        cls.rows = list(GEN.phase00_frames())
        cls.phase00 = {os.path.basename(rel)[:-5]: prof for rel, prof in GEN.phase00()}

    def test_count_arms_and_frame(self):
        self.assertEqual(len(self.rows), 3 * 138)
        self.assertEqual(GEN.FRAME_ARMS, (("p00w", "dtwpt"), ("p00f", "dtwpt_frames"),
                                          ("p00fd", "dtwpt_frames_delta")))
        self.assertEqual((GEN.FRAME_SAMPLES, GEN.HOP_SAMPLES), (1024, 441))
        self.assertEqual({rel.split("/")[0] for rel, _ in self.rows}, {"p00frm"})

    def test_each_profile_is_its_phase00_twin_but_for_the_transform(self):
        arms = dict(GEN.FRAME_ARMS)
        for rel, prof in self.rows:
            name = os.path.basename(rel)[:-5]
            prefix, rest = name.split("_", 1)
            twin = json.loads(json.dumps(self.phase00["p00_" + rest]))
            twin["experiment"]["run_tag"] = "e05_" + name
            twin["dataset"]["results_dir"] = "results/thesis/p00frm"
            hc = twin["feature_extraction"]["handcrafted"]
            hc["transform"] = arms[prefix]
            if arms[prefix] != "dtwpt":
                hc["frame_samples"], hc["hop_samples"] = 1024, 441
            self.assertEqual(prof, twin, rel)
            self.assertEqual(prof["dataset"]["modality"], "voice", rel)

    def test_rank_labels_tell_the_arms_apart(self):
        labels = {}
        for rel, prof in self.rows:
            labels.setdefault(RANK_MOD.extractor_label(prof["feature_extraction"]), []).append(rel)
        self.assertEqual(len(labels), len(self.rows))
        window = [l for l in labels if not l.endswith(("/frames", "/frames_delta"))]
        self.assertEqual(len(window), 138)  # the whole window keeps the Phase 00 label
        for rel, prof in GEN.phase00():
            if prof["feature_extraction"]["strategy"] == "handcrafted" and "voice" in rel:
                self.assertIn(RANK_MOD.extractor_label(prof["feature_extraction"]), window)


class WorldFloor(unittest.TestCase):
    """09_thesis_world_floor.py: the halves share no utterance and keep every (speaker, word);
    the cross-half permutation test finds a planted room-effect relation and not a planted null."""

    def setUp(self):
        self.m09 = _load(os.path.join(HERE_PIPE, "09_thesis_world_floor.py"), "m09")

    def test_halves_are_disjoint_and_cover_every_speaker_word(self):
        meta = [(100 - i, s, w) for i, (s, w) in enumerate(
            (s, w) for s in range(3) for w in range(2) for _ in range(5))]
        a, b = self.m09.halves(meta)
        self.assertEqual(set(a) & set(b), set())
        self.assertEqual(sorted(set(a) | set(b)), list(range(len(meta))))
        for half in (a, b):
            self.assertEqual({(meta[i][1], meta[i][2]) for i in half},
                             {(m[1], m[2]) for m in meta})

    def test_halves_refuse_a_speaker_word_with_three_utterances(self):
        meta = [(i, 0, 0) for i in range(3)] + [(10 + i, 1, 0) for i in range(4)]
        with self.assertRaises(SystemExit):
            self.m09.halves(meta)

    def test_cross_half_finds_a_planted_relation_only(self):
        import numpy as np
        rng = np.random.default_rng(5)
        room = rng.normal(0, 1, 45)
        noise = lambda: rng.normal(0, 0.3, 45)
        tied = self.m09.cross_half(room + noise(), -room + noise(), room + noise(),
                                   -room + noise(), 2000, 1)
        self.assertLess(tied["r"], -0.8)
        self.assertLess(tied["p"], 0.01)
        self.assertEqual(self.m09.verdict(tied), "supported")
        free = self.m09.cross_half(room + noise(), rng.normal(0, 1, 45), room + noise(),
                                   rng.normal(0, 1, 45), 2000, 1)
        self.assertGreater(free["p"], 0.05)
        self.assertEqual(self.m09.verdict(free), "not supported")


class WorldAnalysis(unittest.TestCase):
    """08_thesis_world_analysis.py: its numpy margin is 07's margin (the powered test's
    definition), and its Holm is the textbook one."""

    def setUp(self):
        self.m07 = _load(os.path.join(HERE_PIPE, "07_thesis_identity_margin.py"), "m07")
        self.m08 = _load(os.path.join(HERE_PIPE, "08_thesis_world_analysis.py"), "m08")

    def test_numpy_margin_equals_the_powered_test_margin(self):
        import random
        rng = random.Random(3)
        centres = {s: [rng.gauss(0, 1) for _ in range(6)] for s in range(1, 6)}
        meta, clean, probe = [], [], []
        for s in centres:
            for w in range(3):
                for r in range(3):
                    meta.append((len(meta), s, w))
                    v = [c + rng.gauss(0, 0.8) for c in centres[s]]
                    clean.append(v)
                    probe.append([x + rng.gauss(0, 0.3) for x in v])
        cz, pz = self.m07.standardize(clean, probe)
        want = self.m07.margins(meta, cz, pz)
        import numpy as np
        ncz, npz = self.m08.standardize(np.array(clean), np.array(probe))
        got = self.m08.margins(meta, ncz, npz)
        for a, b in zip(want, got):
            self.assertAlmostEqual(a, b, places=10)

    def test_holm(self):
        adj = self.m08.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)   # monotone: never below the previous step

    def test_levels_are_the_generators(self):
        names = [lv for lv, _ in GEN.world_levels(GEN.load_calibration(TRACKED_CALIBRATION))]
        self.assertEqual(names, ["control"] + self.m08.LEVELS)
        self.assertEqual({b: (ph, pre, src) for b, (ph, pre, src) in self.m08.BASES.items()},
                         {base: (ph, pre, src) for ph, (base, pre, src) in GEN.WORLD_GRIDS.items()})

    def test_per_fold_bases_are_the_generators_per_fold_world_dirs(self):
        # The per-fold WORLD grid mirrors the fixed one: same sources, the generator's prefixes.
        for base, (phase, prefix, sources) in self.m08.PER_FOLD_BASES.items():
            fixed_phase, fixed_prefix, fixed_sources = self.m08.BASES[base]
            self.assertEqual(phase, "pf" + fixed_phase)
            self.assertEqual(prefix, GEN.PER_FOLD_WORLD_PREFIX[fixed_prefix])
            self.assertEqual(sources, fixed_sources)

    def test_protocol_arguments_are_refused_out_of_place(self):
        script = os.path.join(HERE_PIPE, "08_thesis_world_analysis.py")
        common = ["--profiles-root", "x", "--results-root", "y", "--out", tempfile.mkdtemp()]
        cases = (
            (["--protocol", "per-fold"], "needs --bases"),
            (["--protocol", "per-fold", "--bases", "coretto2017", "--features", "f"],
             "--features belongs to --protocol fixed"),
            (["--protocol", "per-fold", "--bases", "coretto2017,coretto2017"], "at most once"),
            (["--protocol", "per-fold", "--bases", "nope"], "at most once"),
            (["--protocol", "fixed"], "needs --features"),
            (["--protocol", "fixed", "--features", "f", "--bases", "coretto2017"],
             "takes no --bases"),
        )
        for extra, message in cases:
            r = subprocess.run([sys.executable, script, *extra, *common], check=False,
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, extra)
            self.assertIn(message, r.stderr + r.stdout, extra)


class Phase00Tables(unittest.TestCase):
    """The tables are defined by the profile set, not by whatever sits in results/."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.p00 = os.path.join(self.tmp, "phase00")
        self.res = os.path.join(self.tmp, "results")
        self.tables = os.path.join(self.tmp, "tables")
        self.all00 = phase00_fixture(self.p00, self.res)
        for rel, prof in (*GEN.phase00_depth(), *GEN.phase00_neuron()):  # one of each per signal is enough
            name = os.path.basename(rel)[:-5]
            if name.startswith(("p00d_l3_ae_ann_tiny_", "p00n_linear_ae_snn_latency_small_")):
                write_json(os.path.join(self.p00, f"{name}.json"), prof)
                write_para(self.res, prof, 5.0)
                self.all00[name] = prof
        for name in os.listdir(self.p00):
            prof = self.all00[name[:-len(".json")]]
            d = 0.1 + 0.01 * len(name)
            for t in rep_tags(prof):
                self.summary(t, d)

    def summary(self, tag, d):
        write_json(os.path.join(self.res, f"{tag}_summary.json"),
                   {"best_d_truth": d, "best_d_penalized": d, "best_alpha": 0.8,
                    "best_beta": 0.2})

    def run_tables(self):
        return subprocess.run(
            [sys.executable, TABLES, "--profiles-dir", self.p00, "--results-dir", self.res,
             "--tables-dir", self.tables], check=False, capture_output=True, text=True)

    def test_writes_every_group_when_complete(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        for fam in ("ae", "deeper", "neuron", "hc", "pca"):
            for sig in SIGNALS:
                self.assertTrue(os.path.isfile(os.path.join(self.tables,
                                                            f"phase00_{fam}_{sig}.csv")))
        with open(os.path.join(self.tables, "phase00_pca_voice.csv"), newline="") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["configuration"], "PCA (k = 8)")
        self.assertEqual(row["std_d_penalized"], "—")  # deterministic: no spread, not 0
        self.assertEqual(row["fold_wins"].split("/")[1], "2")   # the two fold: subsets

    def test_refuses_a_missing_summary(self):
        os.remove(os.path.join(self.res, "e05_e05_p00_pca_k8_eegpron_rep2_summary.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("e05_e05_p00_pca_k8_eegpron_rep2_summary.json", r.stderr)

    def test_refuses_an_empty_group(self):
        os.remove(os.path.join(self.p00, "p00_pca_k8_eegimag.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pca_eegimag", r.stderr)

    def test_a_result_without_a_profile_is_not_read(self):
        self.summary("e05_e05_p00_hc_haar_bark_c1_eegpron_rep0", 0.0)
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.tables, "phase00_hc_eegpron.csv")) as f:
            self.assertNotIn("Bark", f.read())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


ENERGY = {"nj": 100.0, "nj_as_executed": 120.0, "nj_sram8k": 90.0, "nj_sram32k": 110.0,
          "nj_sram1m": 300.0, "ops_nj": 10.0, "spikes": 50.0, "mem_nj": 90.0,
          "accesses": 1000.0, "fp_adds": 100.0, "fp_macs": 10.0}


class Phase01Tables(unittest.TestCase):
    """The Phase 01 tables are defined by the generated profile set; labels come from the
    declared config, and every cell the tables print must have its results."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.p01 = os.path.join(self.tmp, "phase01")
        self.res = os.path.join(self.tmp, "results")
        self.tables = os.path.join(self.tmp, "tables")
        self.all01 = generated("phase01")
        for i, (name, prof) in enumerate(sorted(self.all01.items())):
            write_json(os.path.join(self.p01, f"{name}.json"), prof)
            eer = 0.30 + 0.001 * i
            if name == "p01_dsnn_latepron_dep_flat_std":
                eer = 0.05            # the best cell, by construction
            for k, t in enumerate(rep_tags(prof)):
                self.summary(t, prof, eer + 0.01 * k)

    def summary(self, tag, prof, eer, auc=0.9):
        r = {"mean_eer": eer, "mean_auc": auc}
        if prof["classifier"]["type"] != "cosine":
            r["energy"] = ENERGY
        write_json(os.path.join(self.res, f"{tag}_summary.json"), {"results": [r]})

    def run_tables(self):
        return subprocess.run(
            [sys.executable, AUTH_TABLES, "--protocol", "fixed", "--profiles-dir", self.p01,
             "--results-dir", self.res, "--tables-dir", self.tables],
            check=False, capture_output=True, text=True)

    def read(self, table):
        with open(os.path.join(self.tables, f"phase01_{table}.csv"), newline="") as f:
            return list(csv.DictReader(f))

    def test_refuses_a_per_fold_summary(self):
        prof = self.all01["p01_dsnn_voice_dep_flat_std"]
        tag = "e05_e05_p01_dsnn_voice_dep_flat_std_rep0"
        path = os.path.join(self.res, f"{tag}_summary.json")
        with open(path) as f:
            summary = json.load(f)
        summary["protocol"] = "per-fold"
        write_json(path, summary)
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the summary says protocol 'per-fold'", r.stderr)
        del prof

    def test_the_fixed_protocol_takes_no_fixed_dirs(self):
        r = subprocess.run(
            [sys.executable, AUTH_TABLES, "--protocol", "fixed", "--profiles-dir", self.p01,
             "--results-dir", self.res, "--tables-dir", self.tables,
             "--fixed-profiles-dir", self.p01, "--fixed-results-dir", self.res],
            check=False, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("belong to --protocol per-fold", r.stderr)

    def test_ranks_by_eer_with_labels_from_the_config(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.read("auth")
        self.assertEqual(rows[0]["configuration"],
                         "Fusão tardia (pronunciada) · estímulos vistos · $k$-fold plano · padronizado")
        self.assertEqual(rows[0]["mean_eer"], "0.0600")     # mean of 0.05, 0.06, 0.07
        self.assertEqual(rows[0]["std_eer"], "0.0100")      # sample sd of the three (P6-F2)
        for t in ("controls", "dysphonia", "extractors", "energy"):
            self.assertTrue(self.read(t), t)

    def test_refuses_a_missing_summary(self):
        os.remove(os.path.join(self.res, "e05_e05_p01_ann_voice_dep_flat_std_rep1_summary.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("e05_e05_p01_ann_voice_dep_flat_std_rep1_summary.json", r.stderr)

    def test_refuses_a_non_finite_eer(self):
        prof = self.all01["p01_dsnn_voice_dep_flat_std"]
        self.summary("e05_e05_p01_dsnn_voice_dep_flat_std_rep1", prof, float("nan"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("mean_eer is nan", r.stderr)

    def test_refuses_a_profile_outside_the_generated_sets(self):
        write_json(os.path.join(self.p01, "a_voice.json"), self.all01["p01_dsnn_voice_dep_flat_std"])
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("belongs to no fixed Phase 01 set", r.stderr)

    def test_refuses_a_name_its_config_contradicts(self):
        prof = json.loads(json.dumps(self.all01["p01_dsnn_voice_dep_flat_std"]))
        prof["classifier"]["text_mode"] = "independent"
        write_json(os.path.join(self.p01, "p01_dsnn_voice_dep_flat_std.json"), prof)
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("its name says text mode", r.stderr)

    def test_refuses_a_missing_control_cell(self):
        os.remove(os.path.join(self.p01, "p01_cosine_eegimag_indep_flat_std.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("controls (cosine)", r.stderr)

    def test_a_single_repetition_has_no_spread_rather_than_zero(self):
        name = "p01_dsnn_voice_dep_flat_std"
        prof = json.loads(json.dumps(self.all01[name]))
        prof["experiment"]["repeats"] = 1
        write_json(os.path.join(self.p01, f"{name}.json"), prof)
        self.summary(f"e05_{prof['experiment']['run_tag']}", prof, 0.10)
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        voice = next(x for x in self.read("auth") if x["configuration"].startswith(
            "Voz · estímulos vistos · $k$-fold plano · padronizado"))
        self.assertEqual((voice["mean_eer"], voice["std_eer"], voice["std_auc"]),
                         ("0.1000", "—", "—"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def per_fold_profiles(phase="perfold"):
    """{stem: profile} of one per-fold directory, exactly as the generator writes them."""
    rows = GEN.per_fold(GEN.load_calibration(TRACKED_CALIBRATION))
    return {os.path.basename(rel)[:-len(".json")]: prof
            for rel, prof in rows if rel.split("/")[0] == phase}


def per_fold_summary(prof, eer, extractor_index=0, grid_index=0, k_folds=5):
    """A per-fold summary as thesis writes it: protocol, and per fold the selection record
    (every candidate ranked, the chosen one; for a network every grid point, the chosen one)."""
    sel = prof["selection"]
    n_cands = len(sel["extractor_candidates"])
    folds = []
    for f in range(k_folds):
        record = {"extractors": [{"label": "x", "d_penalized": 1.0}] * n_cands,
                  "extractor_index": extractor_index, "extractor_label": "x",
                  "param_count": 0, "fold_ms": 1.0}
        if prof["classifier"]["type"] != "cosine":
            grid = [{"hidden_width": w, "residual_blocks": b, "learning_rate": lr,
                     "weight_decay": wd, "param_count": 1, "inner_eer": [0.3],
                     "mean_inner_eer": 0.3}
                    for w in sel["hidden_widths"] for b in sel["residual_blocks"]
                    for lr in sel["learning_rates"] for wd in sel["weight_decays"]]
            record.update(grid=grid, grid_index=grid_index)
        folds.append({"fold": f, "selection": record})
    r = {"mean_eer": eer, "mean_auc": 0.9, "fold_models": folds}
    if prof["classifier"]["type"] != "cosine":
        r["energy"] = ENERGY
    return {"protocol": "per-fold", "results": [r]}


class PerFoldTables(unittest.TestCase):
    """The per-fold protocol's tables: the same five sets without the CV/standardization axes,
    the folds' choices reported, and every cell beside its fixed-grid twin."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pf = os.path.join(self.tmp, "perfold")
        self.p01 = os.path.join(self.tmp, "phase01")
        self.res = os.path.join(self.tmp, "results_pf")
        self.res01 = os.path.join(self.tmp, "results_p01")
        self.tables = os.path.join(self.tmp, "tables")
        self.allpf = per_fold_profiles()
        for i, (name, prof) in enumerate(sorted(self.allpf.items())):
            write_json(os.path.join(self.pf, f"{name}.json"), prof)
            for k, t in enumerate(rep_tags(prof)):
                # Folds 0-4 of rep 0 choose candidate 0; reps 1-2 choose candidate 1, so the
                # most chosen extractor is candidate 1 (10/15) wherever there are two.
                idx = 0 if k == 0 or len(prof["selection"]["extractor_candidates"]) == 1 else 1
                write_json(os.path.join(self.res, f"{t}_summary.json"),
                           per_fold_summary(prof, 0.20 + 0.001 * i + 0.01 * k, idx, grid_index=k))
        for name, prof in generated("phase01").items():
            write_json(os.path.join(self.p01, f"{name}.json"), prof)
            for t in rep_tags(prof):
                r = {"mean_eer": 0.30, "mean_auc": 0.9}
                if prof["classifier"]["type"] != "cosine":
                    r["energy"] = ENERGY
                write_json(os.path.join(self.res01, f"{t}_summary.json"), {"results": [r]})

    def run_tables(self, *extra, fixed=True):
        args = [sys.executable, AUTH_TABLES, "--protocol", "per-fold", "--profiles-dir", self.pf,
                "--results-dir", self.res, "--tables-dir", self.tables, *extra]
        if fixed:
            args += ["--fixed-profiles-dir", self.p01, "--fixed-results-dir", self.res01]
        return subprocess.run(args, check=False, capture_output=True, text=True)

    def read(self, table):
        with open(os.path.join(self.tables, f"perfold_{table}.csv"), newline="") as f:
            return list(csv.DictReader(f))

    def test_the_tables_and_the_folds_choices(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self.read("auth")), 7 * 2)
        self.assertEqual({x["configuration"].count("·") for x in self.read("auth")}, {1})
        for t in ("controls", "dysphonia", "extractors", "energy", "selection"):
            self.assertTrue(self.read(t), t)
        voice = self.allpf["pf01_dsnn_voice_dep"]["selection"]["extractor_candidates"]
        AUTH = _load(AUTH_TABLES, "auth_tables")
        want = AUTH.extractor_label(voice[1]["feature_extraction"])
        row = next(x for x in self.read("selection")
                   if x["classifier"] == "DSNN" and x["source"] == "Voz"
                   and x["text"] == "estímulos vistos")
        self.assertEqual(row["extractor"], f"{want} (10/15)")
        self.assertEqual(row["n_extractors"], "2")
        # grid index k per repetition: three points, five folds each -> a three-way tie, counted
        self.assertEqual(row["grid_point"], "3 empatados (5/15 cada)")
        cos = next(x for x in self.read("selection") if x["classifier"] == "Cosseno")
        # the printed names, never the codes of the profiles
        self.assertEqual({x["classifier"] for x in self.read("selection")}, set(AUTH.CLASSIFIER_LABELS.values()))
        self.assertEqual({x["classifier"] for x in self.read("vs_fixed")}, {"DSNN", "ANN", "Cosseno"})
        self.assertEqual((cos["grid_point"], cos["n_grid_points"]), ("—", "—"))

    def test_vs_fixed_is_the_difference_of_the_two_eers(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.read("vs_fixed")
        self.assertEqual(len(rows), 3 * 7 * 2)
        for x in rows:
            self.assertAlmostEqual(float(x["difference"]),
                                   float(x["perfold_eer"]) - float(x["fixed_eer"]), places=3)

    def test_needs_the_fixed_grid(self):
        r = self.run_tables(fixed=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("needs --fixed-profiles-dir", r.stderr)

    def test_refuses_a_fixed_summary_under_the_per_fold_protocol(self):
        prof = self.allpf["pf01_ann_voice_dep"]
        t = rep_tags(prof)[0]
        summary = per_fold_summary(prof, 0.2)
        del summary["protocol"]
        write_json(os.path.join(self.res, f"{t}_summary.json"), summary)
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the summary says protocol None", r.stderr)

    def test_refuses_a_choice_outside_the_profiles_candidates(self):
        prof = self.allpf["pf01_ann_voice_dep"]
        n = len(prof["selection"]["extractor_candidates"])
        write_json(os.path.join(self.res, f"{rep_tags(prof)[0]}_summary.json"),
                   per_fold_summary(prof, 0.2, extractor_index=n))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not this profile's run", r.stderr)

    def test_refuses_a_fixed_profile_in_the_per_fold_set(self):
        write_json(os.path.join(self.pf, "p01_dsnn_voice_dep_flat_std.json"),
                   generated("phase01")["p01_dsnn_voice_dep_flat_std"])
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("selection.enabled is False", r.stderr)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class PerFoldBiomexTables(unittest.TestCase):
    """The BIOMEX-DB replication under the per-fold protocol: pfbx01_* beside the Coretto
    per-fold cell (the method is repeated, so the base it is compared with is read under it)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dirs = {}
        for key, phase in (("bx", "pfbiomex"), ("co", "perfold")):
            profs = per_fold_profiles(phase)
            pdir, rdir = (os.path.join(self.tmp, f"{key}_profiles"),
                          os.path.join(self.tmp, f"{key}_results"))
            for i, (name, prof) in enumerate(sorted(profs.items())):
                write_json(os.path.join(pdir, f"{name}.json"), prof)
                for k, t in enumerate(rep_tags(prof)):
                    write_json(os.path.join(rdir, f"{t}_summary.json"),
                               per_fold_summary(prof, 0.25 + 0.001 * i + 0.01 * k))
            self.dirs[key] = (pdir, rdir)
        self.tables = os.path.join(self.tmp, "tables")

    def run_tables(self, protocol="per-fold"):
        return subprocess.run(
            [sys.executable, BIOMEX_TABLES, "--protocol", protocol,
             "--profiles-dir", self.dirs["bx"][0], "--results-dir", self.dirs["bx"][1],
             "--coretto-profiles-dir", self.dirs["co"][0],
             "--coretto-results-dir", self.dirs["co"][1], "--tables-dir", self.tables],
            check=False, capture_output=True, text=True)

    def read(self, name):
        with open(os.path.join(self.tables, f"pfbiomex_{name}.csv"), newline="") as f:
            return list(csv.DictReader(f))

    def test_tables_sit_beside_the_coretto_per_fold_cell(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self.read("auth")), 4 * 2)
        self.assertEqual(len(self.read("dysphonia")), 3 * 2)
        self.assertTrue(self.read("selection"))
        for row in self.read("auth"):
            self.assertTrue(row["coretto_dsnn_eer"] and row["dsnn_eer"])

    def test_refuses_the_per_fold_set_under_the_fixed_protocol(self):
        r = self.run_tables("fixed")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("selection.enabled is True", r.stderr)

    def test_refuses_a_missing_summary(self):
        os.remove(os.path.join(self.dirs["bx"][1], "e05_e05_pfbx01_ann_voice_dep_rep1_summary.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pfbx01_ann_voice_dep_rep1_summary.json", r.stderr)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class BiomexTables(unittest.TestCase):
    """Every BIOMEX-DB cell is printed next to the same Coretto cell, and only then."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bx, self.co = (os.path.join(self.tmp, d) for d in ("biomex", "phase01"))
        self.bxres, self.cores = (os.path.join(self.tmp, d) for d in ("bxres", "cores"))
        self.tables = os.path.join(self.tmp, "tables")
        self.allbx, self.allco = generated("biomex"), generated("phase01")
        for d, res, profs, base in ((self.bx, self.bxres, self.allbx, 0.20),
                                    (self.co, self.cores, self.allco, 0.30)):
            for i, (name, prof) in enumerate(sorted(profs.items())):
                write_json(os.path.join(d, f"{name}.json"), prof)
                for t in rep_tags(prof):
                    self.summary(res, t, prof, base + 0.001 * i)

    def summary(self, res, tag, prof, eer):
        r = {"mean_eer": eer, "mean_auc": 0.9}
        if prof["classifier"]["type"] != "cosine":
            r["energy"] = ENERGY
        write_json(os.path.join(res, f"{tag}_summary.json"), {"results": [r]})

    def run_tables(self):
        return subprocess.run(
            [sys.executable, BIOMEX_TABLES, "--protocol", "fixed", "--profiles-dir", self.bx, "--results-dir", self.bxres,
             "--coretto-profiles-dir", self.co, "--coretto-results-dir", self.cores,
             "--tables-dir", self.tables], check=False, capture_output=True, text=True)

    def read(self, table):
        with open(os.path.join(self.tables, f"biomex_{table}.csv"), newline="") as f:
            return list(csv.DictReader(f))

    def test_each_row_carries_the_same_coretto_cell(self):
        r = self.run_tables()
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.read("auth")
        self.assertEqual(len(rows), 8)      # 4 sources x 2 text modes
        names = sorted(self.allco)
        late = next(x for x in rows if x["source"] == "Fusão tardia (pronunciada)"
                    and x["text"] == "estímulos vistos")
        want = 0.30 + 0.001 * names.index("p01_dsnn_latepron_dep_flat_std")
        self.assertEqual(late["coretto_dsnn_eer"], f"{want:.4f}")
        bx_names = sorted(self.allbx)
        self.assertEqual(late["dsnn_eer"],
                         f"{0.20 + 0.001 * bx_names.index('bx01_dsnn_latepron_dep_flat_std'):.4f}")
        self.assertEqual(late["dsnn_over_ann"], "1.00")
        dys = self.read("dysphonia")
        self.assertEqual(len(dys), 6)       # voice, early, late fusion x two scopes
        voice = next(x for x in dys if x["source"] == "Voz" and x["scope"] == "só sondas")
        self.assertAlmostEqual(float(voice["rise"]),
                               float(voice["eer_l100"]) - float(voice["eer_l0"]), places=4)

    def test_refuses_a_missing_biomex_summary(self):
        os.remove(os.path.join(self.bxres, "e05_e05_bx01_cosine_voice_dep_flat_std_rep2_summary.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("bx01_cosine_voice_dep_flat_std_rep2_summary.json", r.stderr)

    def test_refuses_a_profile_of_the_other_base(self):
        write_json(os.path.join(self.bx, "bx01_dsnn_voice_dep_flat_std.json"),
                   self.allco["p01_dsnn_voice_dep_flat_std"])
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not biomex2021", r.stderr)

    def test_refuses_when_the_coretto_cell_is_missing(self):
        os.remove(os.path.join(self.co, "p01_dsnn_earlypron_indep_flat_std.json"))
        os.remove(os.path.join(self.cores, "e05_e05_p01_dsnn_earlypron_indep_flat_std_rep0_summary.json"))
        r = self.run_tables()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Coretto", r.stderr + r.stdout)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def p01_profile(tag, modality, fusion_mode=None):
    """A Phase 01 profile for the significance tests: the run_tag, the repetitions, and every
    block the paired test compares to decide whether two profiles hold out the same folds."""
    ds = {"root": "/x", "results_dir": "results/thesis/phase01", "modality": modality}
    if fusion_mode:
        ds["fusion_mode"] = fusion_mode
    ds["max_samples"] = 0
    return {
        "experiment": {"run_tag": tag, "seed": 42, "repeats": 3, "seed_deterministic": False},
        "dataset": ds,
        "feature_extraction": {"strategy": "handcrafted", "handcrafted": {
            "transform": "dtwpt", "scale": "lfcc", "wavelet": "haar", "cepstral": False,
            "descriptors": ["energy", "zcr", "entropy", "teager", "jitter", "shimmer"],
            "dtwpt_level": 4}},
        "paraconsistent": {"enabled": False},
        "selection": {"enabled": False},
        "classifier": {"type": "dsnn",
                       "layer_spec": ["linear:128:relu", "residual:2", "linear:N_speakers:identity"],
                       "text_mode": "independent", "enabled": True},
        "training": {"epochs": 1, "learning_rate": 1e-3, "samples_per_batch": 8,
                     "k_folds": 2, "nested_cv": True, "early_stop_patience": 1,
                     "standardize_features": True, "optimizer_type": "adam",
                     "gradient_clip_norm": 0.0, "weight_decay": 0.0,
                     "firing_rate_reg_lambda": 0.0, "batch_normalization": "none"},
    }


METRICS_HEADER = ("feature_set,classifier,text_mode,fold,accuracy,f1,precision,recall,"
                  "specificity,eer,auc,train_ms,infer_ms,model_path\n")


class DysphoniaRequestSplit(unittest.TestCase):
    """thesis_dysphonia_lib.split_request: the calibration's requests carry a voice_breaks
    level's kind among its numeric parameters, and the C++ binding refuses any key it does not
    know. Passing a request through unsplit stopped the calibration for ten days unnoticed,
    because no CI test ran it (it needs Praat). This needs neither Praat nor a compiler."""

    @classmethod
    def setUpClass(cls):
        cls.dl = _load(os.path.join(NN, "scripts", "lib", "thesis_dysphonia_lib.py"),
                       "thesis_dysphonia_lib_under_test")

    def test_voice_breaks_kind_is_taken_apart(self):
        numeric, kind = self.dl.split_request(
            "voice_breaks", {"break_kind": "aphonic", "breaks_per_second": 1.0, "break_ms": 120})
        self.assertEqual(kind, "aphonic")
        self.assertEqual(numeric, {"breaks_per_second": 1.0, "break_ms": 120})
        self.assertFalse(set(numeric) - set(self.dl.PARAMS))

    def test_other_profiles_pass_through(self):
        params = {"jitter_pct": 1.0, "shimmer_db": 0.4}
        self.assertEqual(self.dl.split_request("rough", params), (params, "pitch_jump"))
        self.assertEqual(self.dl.split_request("resynthesis_control", {}), ({}, "pitch_jump"))

    def test_refusals(self):
        bad = (("voice_breaks", {"breaks_per_second": 1.0}),             # no kind
               ("voice_breaks", {"break_kind": "hum", "break_ms": 120}),  # unknown kind
               ("tremor", {"break_kind": "aphonic", "rate_hz": 5.0}),     # kind off voice_breaks
               ("rough", {"jitter": 1.0}),                                # unknown parameter
               ("whisper", {}))                                           # unknown profile
        for profile, params in bad:
            with self.assertRaises(ValueError, msg=(profile, params)):
                self.dl.split_request(profile, params)


class CompareRebuild(unittest.TestCase):
    """thesis_compare_rebuild.py tells a different result from float rounding and wall-clock
    fields: thesis_rebuild_from_results.sh --check fails on the first and passes the others."""

    SCRIPT = os.path.join(PIPELINE_DIR, "thesis_compare_rebuild.py")

    def compare(self, committed, rebuilt, *opts, suffix=".json"):
        with tempfile.TemporaryDirectory() as d:
            a = pathlib.Path(d, "committed")          # no suffix, as `git show` writes it
            b = pathlib.Path(d, "rebuilt" + suffix)
            a.write_text(committed)
            b.write_text(rebuilt)
            return subprocess.run([sys.executable, self.SCRIPT, *opts, str(a), str(b)],
                                  check=False, capture_output=True, text=True)

    def test_identical_bytes(self):
        r = self.compare('{"r": 0.5}', '{"r": 0.5}', "--rel-tol", "0")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("identical", r.stdout)

    def test_last_digits_of_a_float_are_the_same_result(self):
        # the measured case: world_floor.json, numpy summation order
        r = self.compare('{"r": 0.7091564366639}', '{"r": 0.7091564366639003}',
                         "--rel-tol", "1e-12")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("equal within", r.stdout)

    def test_a_changed_value_is_a_different_result(self):
        r = self.compare('{"r": 0.7091564366639}', '{"r": 0.7091}', "--rel-tol", "1e-12")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("/r", r.stdout)

    def test_wall_clock_key_only_when_named(self):
        a, b = '{"seconds": 2900.9, "x": [1, 2]}', '{"seconds": 6402.9, "x": [1, 2]}'
        self.assertEqual(self.compare(a, b, "--rel-tol", "1e-12").returncode, 1)
        r = self.compare(a, b, "--rel-tol", "1e-12", "--ignore-key", "seconds")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_structure_counts_and_strings_are_exact(self):
        for a, b in (('{"x": [1, 2]}', '{"x": [1, 2, 3]}'), ('{"n": 3}', '{"n": 4}'),
                     ('{"k": "a"}', '{"k": "b"}'), ('{"a": 1}', '{"a": 1, "b": 2}')):
            self.assertEqual(self.compare(a, b, "--rel-tol", "1e-12").returncode, 1, (a, b))

    def test_other_files_must_be_byte_identical(self):
        r = self.compare("x,0.7091564366639\n", "x,0.7091564366639003\n", "--rel-tol", "1e-12",
                         suffix=".csv")
        self.assertEqual(r.returncode, 1, r.stdout)

    def test_the_tolerance_must_be_stated(self):
        r = self.compare('{"r": 1}', '{"r": 1}')
        self.assertNotEqual(r.returncode, 0)


class TextNumbersPerFold(unittest.TestCase):
    """The per-fold keys of thesis_build_text_numbers.py: the stability of the choices is
    counted, a mode is named only when every cell agrees on it, and the per-fold WORLD file
    is required with both bases."""

    @classmethod
    def setUpClass(cls):
        cls.tn = _load(os.path.join(PIPELINE_DIR, "thesis_build_text_numbers.py"), "tn_under_test")

    @staticmethod
    def run_of(extractors, grids):
        return {"choices": [{"extractor": e, "grid": g} for e, g in zip(extractors, grids)]}

    def sets(self, voice_extractors, eeg_extractor="Haar + Linear (c1)"):
        g = ["64/0/1e-03/0e+00", "128/1/1e-03/0e+00", "256/2/3e-04/1e-04"]
        voice = self.run_of(voice_extractors, g)
        eeg = self.run_of([eeg_extractor] * 3, g)
        cos = {"choices": [{"extractor": e, "grid": None} for e in voice_extractors]}
        return {"grid": {("voice", "dep"): voice, ("eegpron", "dep"): eeg},
                "ann": {("voice", "dep"): voice, ("eegpron", "dep"): eeg},
                "cosine": {("voice", "dep"): cos}}

    def test_stability_counts_and_mode(self):
        n = self.tn.Numbers()
        self.tn.selection_summary(n, "pf01", self.sets(["A (c1)", "A (c1)", "B (c1)"]))
        val = {k: v[1] for k, v in n.values.items()}
        self.assertEqual(val["pf01.sel.voice.extractors.max"], "2")
        self.assertEqual(val["pf01.sel.eeg.extractors.max"], "1")
        self.assertEqual(val["pf01.sel.voice.mode.label"], "A (c1)")
        self.assertEqual(val["pf01.sel.voice.mode.folds.min"], "2")
        self.assertEqual(val["pf01.sel.voice.c1only"], "1")
        self.assertEqual(val["pf01.sel.grid.points.min"], "3")

    def test_no_mode_label_when_tied(self):
        n = self.tn.Numbers()
        self.tn.selection_summary(n, "pf01", self.sets(["A (c1)", "B (c1)", "PCA (k = 8)"]))
        self.assertNotIn("pf01.sel.voice.mode.label", n.values)   # a 3-way tie names no mode
        self.assertEqual(n.values["pf01.sel.voice.c1only"][1], "0")

    def test_world_perfold_requires_both_bases(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self.tn.world_perfold(self.tn.Numbers(), pathlib.Path(d))
            path = os.path.join(d, "world_eer_perfold.csv")
            head = "base,source,scope,level,eer_control,eer_level,delta,p,p_holm,significant\n"
            with open(path, "w", encoding="utf-8") as f:
                f.write(head + "coretto2017,voice,test,rough-j1,0.3,0.31,0.01,0.5,1.0,0\n")
            with self.assertRaises(SystemExit):          # no biomex2021 rows: refused
                self.tn.world_perfold(self.tn.Numbers(), pathlib.Path(d))
            with open(path, "a", encoding="utf-8") as f:
                f.write("biomex2021,voice,test,rough-j1,0.3,0.28,-0.02,0.04,0.9,0\n")
            n = self.tn.Numbers()
            self.tn.world_perfold(n, pathlib.Path(d))
            self.assertEqual(n.values["world.pf.eer.n"][1], "2")
            self.assertEqual(n.values["world.pf.eer.absmax"][1], "0.020")


class CrossProfileSignificance(unittest.TestCase):
    """Every choice is declared; paired tests only between profiles that share the folds."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.p01 = os.path.join(self.tmp, "phase01")
        self.res = os.path.join(self.tmp, "results")
        # Two repetitions x 3 folds each. a is best on EER.
        self.add("a", "voice", "independent", [0.10, 0.12, 0.11, 0.13, 0.10, 0.12])
        self.add("b", "eeg", "independent", [0.30, 0.28, 0.33, 0.31, 0.29, 0.35])

    def add(self, name, modality, text_mode, eers, accuracy="0.5"):
        prof = p01_profile(f"e05_{name}", modality)
        prof["experiment"]["repeats"] = 2
        prof["classifier"]["text_mode"] = text_mode
        write_json(os.path.join(self.p01, f"{name}.json"), prof)
        for k in range(2):
            path = os.path.join(self.res, f"e05_e05_{name}_rep{k}_metrics.csv")
            os.makedirs(self.res, exist_ok=True)
            with open(path, "w") as f:
                f.write(METRICS_HEADER)
                f.writelines(f"hc,dsnn,{text_mode},{fold},{accuracy},0.5,0.5,0.5,0.5,"
                             f"{eers[3 * k + fold]},0.9,1.0,1.0,m\n" for fold in range(3))
            run = json.loads(json.dumps(prof))
            run["experiment"]["run_tag"] += f"_rep{k}"
            write_json(path.replace("_metrics.csv", "_summary.json"),
                       {"config": run, "results": [{"mean_eer": sum(eers[3 * k:3 * k + 3]) / 3, "mean_auc": 0.9}]})

    def run_sig(self, *extra, pairing="independent", reference="best", metric="eer",
                select="^e05_"):
        args = [sys.executable, SIGNIFICANCE, "--profiles-dir", self.p01,
                "--results-dir", self.res, *extra]
        for flag, value in (("--metric", metric), ("--reference", reference),
                            ("--pairing", pairing), ("--select", select)):
            if value is not None:
                args += [flag, value]
        return subprocess.run(args, check=False, capture_output=True, text=True)

    def test_independent_against_the_best(self):
        out = os.path.join(self.tmp, "sig.csv")
        r = self.run_sig("--out", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(x["reference"], x["condition"], x["test"]) for x in rows],
                         [("e05_a", "e05_b", "mannwhitneyu(indep)")])
        self.assertLess(float(rows[0]["p_value"]), 0.05)

    def test_numbers_of_another_run_or_profile_are_refused(self):
        path = os.path.join(self.res, "e05_e05_a_rep1_summary.json")
        with open(path, encoding="utf-8") as f:
            good = json.load(f)
        stale, other = (json.loads(json.dumps(good)) for _ in range(2))
        stale["results"][0]["mean_eer"] = 0.4
        other["config"]["training"]["learning_rate"] = 0.5
        for bad, says in ((stale, "of two runs"), (other, "profile of today")):
            write_json(path, bad)
            self.assertIn(says, self.run_sig().stderr)

    def test_holm_adjusts_over_the_tested_family(self):
        # Two conditions worse than the reference a: a Holm family of m = 2.
        self.add("c", "eeg", "independent", [0.20, 0.22, 0.25, 0.21, 0.24, 0.26])
        out = os.path.join(self.tmp, "sig.csv")
        r = self.run_sig("--out", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, newline="") as f:
            rows = {x["condition"]: x for x in csv.DictReader(f)}
        raw = sorted(float(x["p_value"]) for x in rows.values())
        expected = [min(1.0, 2 * raw[0])]
        expected.append(max(expected[0], min(1.0, raw[1])))
        got = sorted(float(x["p_holm"]) for x in rows.values())
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, places=12)
        self.assertEqual({x["holm_family_size"] for x in rows.values()}, {"2"})
        for x in rows.values():
            self.assertEqual(x["significant_0.05"], str(int(float(x["p_holm"]) < 0.05)))
        self.assertIn("biased towards a difference", r.stdout)

    def test_holm_reference_values(self):
        sys.path.insert(0, PIPELINE_DIR)
        try:
            import thesis_cross_profile_significance as sig
        finally:
            sys.path.remove(PIPELINE_DIR)
        got = sig.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        # sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, max(0.06, 1*0.04)
        self.assertAlmostEqual(got["a"], 0.03)
        self.assertAlmostEqual(got["c"], 0.06)
        self.assertAlmostEqual(got["b"], 0.06)

    def test_paired_between_profiles_that_share_the_folds(self):
        r = self.run_sig(pairing="paired")
        self.assertEqual(r.returncode, 1)
        self.assertIn("repeated k-fold splits as independent", r.stderr)

    def add_per_fold(self, name, eers):
        """A per-fold profile on the same split as a and b: no nested_cv (the selection owns
        the inner level), outer folds = the flat CV's."""
        self.add(name, "voice", "independent", eers)

        def per_fold(prof):
            prof["selection"] = {"enabled": True}
            del prof["training"]["nested_cv"]
        self.made_with(name, per_fold)

    def made_with(self, name, change):
        """Change the profile, and the record of its runs with it: they were made with that profile."""
        path = os.path.join(self.p01, f"{name}.json")
        with open(path, encoding="utf-8") as f:
            prof = json.load(f)
        change(prof)
        write_json(path, prof)
        for k in range(2):
            path = os.path.join(self.res, f"e05_e05_{name}_rep{k}_summary.json")
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            change(run["config"])
            write_json(path, run)

    def test_a_per_fold_profile_pairs_with_a_flat_one(self):
        for name in ("a", "b"):
            self.made_with(name, lambda prof: prof["training"].update(nested_cv=False))
        self.add_per_fold("c", [0.20, 0.22, 0.25, 0.21, 0.24, 0.26])
        r = self.run_sig(pairing="corrected", reference="e05_a")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_per_fold_profile_does_not_pair_with_a_nested_one(self):
        self.add_per_fold("c", [0.20, 0.22, 0.25, 0.21, 0.24, 0.26])
        r = self.run_sig(pairing="corrected", reference="e05_a")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("outer_cv: 'nested' vs 'flat'", r.stderr)

    def test_paired_refused_when_the_folds_differ(self):
        self.add("c", "voice", "dependent", [0.2] * 6)
        r = self.run_sig(pairing="paired")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("classifier.text_mode", r.stderr)

    def test_every_choice_is_required(self):
        for missing in ("pairing", "reference", "metric", "select"):
            r = self.run_sig(**{missing: None})
            self.assertNotEqual(r.returncode, 0, missing)
            self.assertIn(f"--{missing}", r.stderr)

    def test_select_keeps_only_the_declared_family(self):
        self.add("c", "eeg", "independent", [0.20, 0.22, 0.25, 0.21, 0.24, 0.26])
        out = os.path.join(self.tmp, "sig.csv")
        r = self.run_sig("--out", out, reference="e05_a", select="^e05_[ab]$")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, newline="") as f:
            self.assertEqual([x["condition"] for x in csv.DictReader(f)], ["e05_b"])
        r = self.run_sig(reference="e05_a", select="^e05_a$")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("a comparison needs 2", r.stderr)

    def test_unknown_reference_refused(self):
        r = self.run_sig(reference="e05_nope")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("neither 'best' nor a profile run_tag", r.stderr)

    def test_missing_metrics_file_refused(self):
        os.remove(os.path.join(self.res, "e05_e05_b_rep1_metrics.csv"))
        r = self.run_sig()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("e05_e05_b_rep1_metrics.csv is missing", r.stderr)

    def test_nan_metric_refused_not_dropped(self):
        self.add("c", "voice", "independent", [0.2] * 6, accuracy="nan")
        r = self.run_sig(metric="accuracy")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("compare on eer or auc", r.stderr)

    def test_tied_values_have_no_p_value_instead_of_a_stand_in(self):
        self.add("c", "voice", "independent", [0.4] * 6)
        self.add("d", "voice", "independent", [0.4] * 6)
        out = os.path.join(self.tmp, "sig.csv")
        r = self.run_sig("--out", out, reference="e05_c")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, newline="") as f:
            row = next(x for x in csv.DictReader(f) if x["condition"] == "e05_d")
        self.assertEqual(row["p_value"], "")
        self.assertEqual(row["p_holm"], "")
        self.assertEqual(row["cohens_d"], "")
        self.assertIn("all values tied", row["note"])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TdbnAblationRule(unittest.TestCase):
    """The pre-registered reading of the tdBN ablation (12_thesis_tdbn_ablation_report.py)."""

    def test_holm_matches_the_hand_computation(self):
        # sorted 0.01, 0.02, 0.04 with m = 3: 3 x 0.01, max(0.03, 2 x 0.02), max(0.04, 1 x 0.04)
        got = TDBN_REPORT.holm([0.04, 0.01, 0.02])
        for g, want in zip(got, [0.04, 0.03, 0.04]):
            self.assertAlmostEqual(g, want)

    def test_the_cells_are_the_22_of_the_profiles(self):
        cells = list(TDBN_REPORT.cells())
        self.assertEqual(len(cells), 7 * 2 + 4 * 2)
        names = {f"{p}_{arm}_{s}_{t}.json" for p, _, _, _, s, t in cells for arm in ("tdbn",)}
        self.assertEqual(names, set(os.listdir(os.path.join(GEN.PROFILES, "pftdbn"))))

    def test_verdict(self):
        row = lambda cell, d, p: {"cell": cell, "delta": d, "p_holm": p}
        V = TDBN_REPORT.verdict
        self.assertEqual(V([row("a", -0.05, 0.2), row("b", 0.03, 0.06)])["verdict"],
                         "no effect detected")
        v = V([row("a", -0.05, 0.01), row("b", 0.03, 0.6)])
        self.assertEqual(v["verdict"], "running without tdBN hurt the DSNN")
        self.assertEqual(v["tdbn_better_cells"], ["a"])
        self.assertEqual(V([row("a", 0.05, 0.01)])["verdict"], "tdBN hurt the DSNN")
        self.assertTrue(V([row("a", -0.05, 0.01), row("b", 0.05, 0.01)])["verdict"]
                        .startswith("cells disagree"))


class AutoencoderQuality(unittest.TestCase):
    """The tables that compare the autoencoders with one another (16_thesis_autoencoder_quality.py)."""

    def setUp(self):
        self.q = _load(os.path.join(os.path.dirname(GEN.__file__), "16_thesis_autoencoder_quality.py"), "ae_quality")
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.q.TABLES = self.tmp

    def test_a_comma_in_a_field_is_refused(self):
        # csvsimple leaves such a row out of the PDF without an error: the two SNN-AE rows vanished this way.
        with self.assertRaises(SystemExit) as stop:
            self.q.write("t.csv", ["a", "b"], [["SNN-AE, other neuron", "1.0"]])
        self.assertIn("comma", str(stop.exception))
        self.assertFalse((self.tmp / "t.csv").exists())

    def test_the_tables_in_the_thesis_are_the_ones_the_results_give(self):
        committed = pathlib.Path(self.q.NN).parents[1] / "documentation/00-thesis/monography/tables"
        self.q.main()
        for name in ("ae_quality.csv", "ae_quality_folds.csv", "ae_depth.csv", "ae_against_others.csv"):
            self.assertEqual((self.tmp / name).read_text(encoding="utf-8"), (committed / name).read_text(encoding="utf-8"), name)

    def test_an_arm_without_its_repetitions_is_refused(self):
        source = next(iter(sorted((self.q.NN / "results/thesis/p00neuron").glob("*_rep1_summary.json"))))
        shutil.copy(source, self.tmp / source.name)
        with self.assertRaises(SystemExit) as stop:
            self.q.neuron_arms(self.tmp)
        self.assertIn("1 of 3 repetitions", str(stop.exception))


class ShortVectors(unittest.TestCase):
    """What the paraconsistent score does with very short vectors (22_thesis_short_vectors.py)."""

    def setUp(self):
        self.s = _load(os.path.join(os.path.dirname(GEN.__file__), "22_thesis_short_vectors.py"), "short_vectors")
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_the_score_at_two_vertices_of_the_plane(self):
        for vectors, alpha, beta in (([[0], [1], [0], [1]], 0.0, 1.0), ([[0], [0], [1], [1]], 1.0, 0.0)):
            a, b, d = self.s.score(vectors, ["A", "A", "B", "B"])
            self.assertEqual((a, b), (alpha, beta))
            self.assertAlmostEqual(d, 2.0 if beta else 0.0)  # Falsidade 2 and Verdade 0, ch. 2

    def test_a_useful_feature_can_raise_the_distance(self):
        found = self.s.by_hand()
        self.assertGreater(found["two"][2], found["one"][2])
        line = lambda r: 10 * r[0] + r[1]  # noqa: E731 -- the dashed line of the figure: x1 + 0.1 x2 = 0.55
        self.assertLess(max(map(line, found["A"])), 5.5)
        self.assertGreater(min(map(line, found["B"])), 5.5)
        self.assertEqual({r[0] for r in found["A"]} & {r[0] for r in found["B"]}, {0.5})

    def test_the_tables_in_the_thesis_are_the_ones_the_results_give(self):
        committed = self.s.TABLES
        self.s.TABLES = self.tmp
        with mock.patch.object(sys, "argv", ["22"]):
            self.s.main()
        for name in ("short_vectors_real.csv", "short_vectors_simulation.csv", "short_vectors_summary.csv"):
            self.assertEqual((self.tmp / name).read_text(encoding="utf-8"), (committed / name).read_text(encoding="utf-8"), name)

    def test_a_missing_run_is_refused(self):
        self.s.summary_of = lambda profile, repetition: self.tmp / "none.json"
        with self.assertRaises(SystemExit) as stop:
            self.s.read_real()
        self.assertIn("--run", str(stop.exception))


class GoingOnAfterAStop(unittest.TestCase):
    """The job script (thesis_gridunesp.sbatch) with a small program in the place of the binary: it saves two folds as
    FoldCheckpoint does, hangs until it is stopped, and on the second attempt ends if the two folds came back to it."""

    PROGRAM = """#!/bin/bash
tag=e05_tiny_rep1; res=results/thesis/pfae; folds="$THESIS_FOLD_CHECKPOINT/$tag"
[[ "$THESIS_FOLD_CHECKPOINT_REVISION" == "abc/0123456789ab threads=1" ]] || exit 9
if [[ -f "$folds/fold_1.json" ]]; then
  [[ "$(<"$res/models/$tag/fold_1.bin")" == model1 ]] || exit 8
  for kind in summary.json paraconsistent.csv selection_extractors.csv selection_grid.csv; do echo x > "$res/e05_${tag}_$kind"; done
  rm -r "$folds"; exit 0
fi
mkdir -p "$folds" "$res/models/$tag"
for i in 0 1; do echo "model$i" > "$res/models/$tag/fold_$i.bin"; echo "{}" > "$folds/fold_$i.json"; done
touch "$READY"; sleep 60
"""

    def setUp(self):
        self.tree = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tree, ignore_errors=True)
        nn = pathlib.Path(__file__).resolve().parents[2]
        shutil.copytree(nn / "scripts/pipeline", self.tree / "scripts/pipeline",
                        ignore=shutil.ignore_patterns("__pycache__", ".env"))
        shutil.copy(nn / "scripts/pipeline/cluster/local.env", self.tree / "CLUSTER.env")
        build = self.tree / "out/build/max-performance"
        binary = build / "src/experiments/thesis/thesis"
        binary.parent.mkdir(parents=True)
        binary.write_text(self.PROGRAM)
        binary.chmod(0o755)
        for name in (self.tree / "SOURCE_REVISION", build / "SOURCE_REVISION.thesis.built"):
            name.write_text("commit=abc\ndirty=no\ntree_sha256=0123456789abcdef\n")
        profiles = self.tree / "src/experiments/thesis/profiles/pfae"
        profiles.mkdir(parents=True)
        (profiles / "tiny.json").write_text(json.dumps({
            "experiment": {"run_tag": "e05_tiny", "repeats": 2}, "dataset": {"results_dir": "results/thesis/pfae"},
            "paraconsistent": {"enabled": False}, "selection": {"enabled": True}}))
        self.results = self.tree / "results/thesis/pfae"
        (self.tree / "results/thesis/feature_cache").mkdir(parents=True)  # what the warm step leaves

    def job(self, number):
        env = dict(os.environ, SLURM_JOB_ID=str(number), SLURM_CPUS_PER_TASK="1", SLURM_ARRAY_TASK_ID="0", SLURM_ARRAY_TASK_MIN="0",
                   SLURM_ARRAY_TASK_MAX="0", SLURM_ARRAY_TASK_COUNT="1", THESIS_PHASE="pfae", THESIS_UNITS="tiny.rep1",
                   READY=str(self.tree / "ready"))
        return subprocess.Popen(["bash", "scripts/pipeline/thesis/thesis_gridunesp.sbatch"], cwd=self.tree, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def test_the_second_attempt_receives_the_folds_of_the_first(self):
        first = self.job(990001)
        for _ in range(300):
            if (self.tree / "ready").exists() or first.poll() is not None:
                break
            time.sleep(0.1)
        first.send_signal(signal.SIGUSR1)  # what Slurm sends 15 minutes before the limit
        said, _ = first.communicate(timeout=60)
        self.assertNotEqual(first.returncode, 0, said)
        self.assertIn("STOPPED before the task finished", said)
        self.assertEqual(sorted(p.name for p in (self.results / ".folds/e05_tiny_rep1").iterdir()), ["fold_0.json", "fold_1.json"], said)
        self.assertFalse((self.results / ".done/tiny.rep1.done").exists())

        second = self.job(990002)
        said, _ = second.communicate(timeout=60)
        self.assertEqual(second.returncode, 0, said)
        self.assertIn("goes on from 2 fold(s)", said)
        self.assertTrue((self.results / ".done/tiny.rep1.done").exists())
        self.assertFalse((self.results / ".folds/e05_tiny_rep1").exists())  # the results hold them now
        self.assertFalse((self.results / ".failed/tiny.rep1.failed").exists())


if __name__ == "__main__":
    unittest.main()
