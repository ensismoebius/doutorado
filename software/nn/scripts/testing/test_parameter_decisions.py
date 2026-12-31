#!/usr/bin/env python3
"""Tests for scripts/pipeline/parameter_decisions.py.

Uses temporary folders for synthetic cases and reads the real committed results read-only
(never writes into software/nn/results/).

Stdlib unittest. Run:  python3 scripts/testing/test_parameter_decisions.py
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parent.parent
sys.path.insert(0, str(NN / "scripts" / "pipeline"))
import parameter_decisions as pd  # noqa: E402


# Experiments that are still on the cluster: their results reach git when they end. Remove a name when it is committed.
ON_THE_CLUSTER = set()
# Experiments whose results here come from the re-run of 2026-12, while others are still those of before it. The two rounds used
# different choices, so these are checked against the recorded choice (ResultsOfTheRerun) and not against the older results. Add a
# name when its new results are committed; when all of them are home, empty this set: every result is then of one round again.
RERUN_HOME = set()


def dependents_here(decision):
    """The dependents with results of the older round in this checkout; one missing without being on the cluster is an error."""
    here = [d for d in decision.dependents if any(NN.glob(d.files))]
    missing = {d.key for d in decision.dependents} - {d.key for d in here}
    if missing - ON_THE_CLUSTER:
        raise AssertionError(f"no results of {sorted(missing - ON_THE_CLUSTER)} in {NN}")
    return [d for d in here if d.key not in RERUN_HOME]


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _make_split(root, rel, dataset, fold, window_size):
    return _write_json(root / rel, {"dataset": dataset, "cv_fold": fold, "source": {"window_size": window_size}})


def _make_row(root, rel, dataset, window_size=None):
    obj = {"dataset": dataset}
    if window_size is not None:
        obj["window_size"] = window_size
    return _write_json(root / rel, obj)


def _make_summary(root, rel, source, signal, text_mode, network, folds, training=None, compared_layer=None):
    selection = {"compared_layer": compared_layer} if compared_layer is not None else {}
    return _write_json(
        root / rel,
        {
            "config": {
                "experiment": {"run_tag": f"e05_{network}_{signal}_dep"},
                "dataset": {"source": source},
                "classifier": {"type": network, "text_mode": text_mode},
                "training": training or {},
                "selection": selection,
            },
            "results": [{"fold_models": [{"fold": f} for f in folds]}],
        },
    )


def _setup_synthetic_window(root):
    _make_split(root, "results/meeting01_prevalidation/a/s_split_manifest.json", "fsdd", 0, 256)
    _make_split(root, "results/meeting01/fsdd_fold0_split_manifest.json", "fsdd", 0, 256)
    _make_split(root, "results/meeting01/fsdd_fold1_split_manifest.json", "fsdd", 1, 256)
    _make_split(root, "results/meeting01_s_calibration/s_split_manifest.json", "fsdd", 0, 256)
    _make_split(root, "results/meeting01_t1/a/s_split_manifest.json", "fsdd", 0, 256)
    _make_row(root, "results/meeting01_design/rows/r1.json", "fsdd")
    _write_json(root / "results/meeting01_budget/rows/r1.json", [{"dataset": "fsdd"}, {"dataset": "fsdd"}])
    inp = root / "window_input.csv"
    inp.write_text("ok\n", encoding="utf-8")
    return inp


class ParameterDecisionsSynthetic(unittest.TestCase):
    def test_open_when_no_choice_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            found = pd.states(root=root, only=("window",))
            self.assertTrue(all(s.state == "open" for s in found))
            pd.require_applied(only=("window",), root=root)  # open does not block

    def test_ok_when_all_dependents_match_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            cells = {
                "fsdd/fold0": {"window_size": 256},
                "fsdd/fold1": {"window_size": 256},
            }
            pd.write_choice("window", "unit test", cells, [inp], root=root)
            found = pd.states(root=root, only=("window",))
            self.assertTrue(all(s.state == "ok" for s in found), found)
            pd.require_applied(only=("window",), root=root)

    def test_single_cell_changed_reports_only_that_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            cells = {
                "fsdd/fold0": {"window_size": 256},
                "fsdd/fold1": {"window_size": 128},
            }
            pd.write_choice("window", "unit test", cells, [inp], root=root)
            by_dep = {s.dependent: s for s in pd.states(root=root, only=("window",))}
            self.assertEqual(by_dep["loso"].state, "rerun")
            self.assertEqual(len(by_dep["loso"].differ), 1)
            self.assertIn("fsdd/fold1: window_size 256, chosen 128", by_dep["loso"].differ[0])
            for key in ("00_meeting01_prevalidate_gridunesp", "06_meeting01_stopping_calibration", "05_meeting01_t1_transformer",
                        "07_meeting01_design_study", "08_meeting01_budget_test"):
                self.assertEqual(by_dep[key].state, "ok", key)
            with self.assertRaises(pd.DecisionError):
                pd.require_applied(only=("window",), root=root)

    def test_missing_cell_is_gap_and_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            pd.write_choice("window", "unit test", {"fsdd/fold0": {"window_size": 256}}, [inp], root=root)
            by_dep = {s.dependent: s for s in pd.states(root=root, only=("window",))}
            self.assertEqual(by_dep["loso"].state, "gap")
            self.assertEqual(by_dep["loso"].missing, ("fsdd/fold1",))
            with self.assertRaises(pd.DecisionError):
                pd.require_applied(only=("window",), root=root)

    def test_changed_input_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            pd.write_choice("window", "unit test", {"fsdd/fold0": {"window_size": 256}}, [inp], root=root)
            inp.write_text("changed\n", encoding="utf-8")
            with self.assertRaises(pd.DecisionError):
                pd.states(root=root, only=("window",))

    def test_a_fold_whose_chosen_window_was_run_by_the_test_itself_is_right(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            pd.write_choice("window", "unit test", {"fsdd/fold0": {"window_size": 256}, "fsdd/fold1": {"window_size": 128}}, [inp], root=root)

            def loso():
                return next(s for s in pd.states(root=root, only=("window",)) if s.dependent == "loso").state
            _make_split(root, "results/meeting01_window/a_split_manifest.json", "fsdd", 1, 64)
            self.assertEqual(loso(), "rerun")  # another length does not help
            _make_split(root, "results/meeting01_window/b_split_manifest.json", "fsdd", 1, 128)
            self.assertEqual(loso(), "ok")

    def test_a_choice_has_to_be_complete_and_say_where_it_came_from(self):
        window, network = (next(d for d in pd.DECISIONS if d.key == k) for k in ("window", "pfneuron"))
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = _setup_synthetic_window(root)
            cells = {"fsdd/fold0": {"window_size": 256}}
            for wrong in (dict(cells={}), dict(inputs=[]), dict(cells={"fsdd/fold0": {"size": 1}}), dict(not_tested={"fsdd/fold9": "why"}),
                          dict(not_tested={"fsdd/fold0": ""})):
                with self.assertRaises(pd.DecisionError):
                    pd.write_choice("window", "unit test", **{"cells": cells, "inputs": [inp], "root": root, **wrong})
            with self.assertRaises(pd.DecisionError):  # a parameter left out would otherwise pass as "ok"
                pd.compare(window, window.dependents[1], {"fsdd/fold0": {}, "fsdd/fold1": {}}, root)
            out = pd.write_choice("window", "unit test", cells, [inp], root=root)
            choice = json.loads(out.read_text(encoding="utf-8"))
            _write_json(out, {**choice, "inputs": []})
            with self.assertRaises(pd.DecisionError):
                pd.read_choice(window, root)
            _make_summary(root, "results/thesis/perfold/x_rep0_summary.json", "coretto2017", "voice", "dependent", "dsnn", [0],
                          {"surrogate": "sigmoid", "snn_time_steps": 8})
            want = {k: pd.NETWORK_BEFORE[k] for k in pd.NETWORK["dsnn"]}
            state = pd.compare(network, network.dependents[0], {"coretto2017/voice/dependent/dsnn/rep0/fold0": want}, root)
            self.assertIn("snn_time_steps 8, chosen 16; surrogate sigmoid, chosen exponential", state.differ[0])

    def test_pfneuron_synthetic_ok_and_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            inp = root / "pf_input.csv"
            inp.write_text("ok\n", encoding="utf-8")
            for phase in ("perfold", "pfbiomex", "pfworld", "pfbxworld"):
                _make_summary(root, f"results/thesis/{phase}/e05_dsnn_voice_dep_rep0_summary.json",
                              "coretto2017", "voice", "dependent", "dsnn", [0])
            cell = "coretto2017/voice/dependent/dsnn/rep0/fold0"
            want = {k: pd.NETWORK_BEFORE[k] for k in ("surrogate", "membrane_reset", "snn_time_steps", "layer")}
            pd.write_choice("pfneuron", "unit test", {cell: want}, [inp], root=root)
            self.assertTrue(all(s.state == "ok" for s in pd.states(root=root, only=("pfneuron",))))
            want["surrogate"] = "fast_sigmoid"
            pd.write_choice("pfneuron", "unit test", {cell: want}, [inp], root=root)
            found = pd.states(root=root, only=("pfneuron",))
            self.assertTrue(all(s.state == "rerun" for s in found))
            self.assertTrue(all(len(s.differ) == 1 for s in found))
            with self.assertRaises(pd.DecisionError):
                pd.require_applied(only=("pfneuron",), root=root)


class AutoencoderChoice(unittest.TestCase):
    """14_thesis_autoencoder_choice.py on the real folds, with made-up scores for the configurations not run yet."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("autoencoder_choice", NN / "scripts/pipeline/thesis/14_thesis_autoencoder_choice.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        cls.files = sorted(p for phase in ("perfold", "pfbiomex") for p in (NN / f"results/thesis/{phase}").glob("*_summary.json"))
        # What the main runs of record scored: every candidate of each fold, and the autoencoders among them.
        cls.present = {}
        for path in (p for p in cls.files if "_cosine_" in p.name):
            cls.present.update(cls.mod.candidates(path))
        cls.offered = {}
        for path in (NN / "src/experiments/thesis/profiles/pfae").glob("*.json"):
            p = json.loads(path.read_text(encoding="utf-8"))
            signal = p["dataset"].get("eeg_condition", "voice").replace("pronounced", "eegpron").replace("imagined", "eegimag")
            kind = "ae" if "ae_" in path.name else "others"
            cls.offered[p["dataset"]["source"], signal, kind] = [pd.in_one_line(c["feature_extraction"]) for c in p["selection"]["extractor_candidates"]]

    def run_with(self, new):
        """Run the choice from the state BEFORE pfae chose: the 12 original autoencoders and others keep their recorded
        scores, and every newer autoencoder (i >= 12) gets new(fold, i). Main runs after pfae may offer extra chosen
        autoencoders (e.g. BIOMEX-DB voice now has 158 extractors = 141 others + 12 original + 5 chosen)."""
        autoencoders, others = {}, {}
        for fold, scores in self.present.items():
            had = dict(scores)
            orig_ae = self.offered[(*fold[:2], "ae")][:12]
            other_list = self.offered[(*fold[:2], "others")]
            self.assertTrue(set(orig_ae) <= set(had))
            self.assertTrue(set(other_list) <= set(had))
            autoencoders[fold] = [(e, had[e] if i < 12 else new(fold, i)) for i, e in enumerate(self.offered[(*fold[:2], "ae")])]
            others[fold] = [(e, had[e]) for e in other_list]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
                self.mod, check_response_time=lambda _: self.files[0], ranked=lambda _: (autoencoders, others, []),
                write_choice=lambda key, rule, cells, inputs, root: self.written.append(cells) or tmp), contextlib.redirect_stdout(io.StringIO()):
            self.written = []
            return self.mod.run(NN), self.written[0]

    def test_a_new_configuration_is_taken_only_where_it_scores_strictly_lower(self):
        # Construct the pre-pfae dependent readings (before the 5 chosen deep AEs entered BIOMEX-DB voice)
        # so pd.compare() tests the exact pre-pfae baseline without weakening any assertion.
        changed, cells = self.run_with(lambda base, i: 2.0)
        self.assertEqual((sum(changed.values()), len(cells)), (0, 2 * 75))
        decision = next(d for d in pd.DECISIONS if d.key == "pfae")
        deps = [d for d in dependents_here(decision) if d.key not in ON_THE_CLUSTER]
        pre_pfae_deps = []
        for dep in deps:
            def _read_pre(path, _dep=dep, _cells=cells):
                found = _dep.read(path)
                return {k: _cells[k] for k in found if k in _cells}
            pre_pfae_deps.append(pd.Dependent(dep.key, dep.files, _read_pre, dep.before, dep.test))
        for dep in pre_pfae_deps:
            self.assertEqual(pd.compare(decision, dep, cells).state, "ok", dep.key)  # nothing changed: nothing runs again
        best = {fold: min(d for e, d in s if e in set(self.offered[(*fold[:2], "ae")][:12]) | set(self.offered[(*fold[:2], "others")]))
                for fold, s in self.present.items()}
        changed, _ = self.run_with(lambda base, i: best[base])  # a tie keeps what the fold had
        self.assertEqual(sum(n for g, n in changed.items() if g.endswith("/all")), 0)
        one = ("coretto2017", "voice", "rep1", "fold3")
        changed, cells = self.run_with(lambda base, i: 0.5 if base == one and i == 20 else 2.0)
        self.assertEqual({g: n for g, n in changed.items() if n}, {"coretto2017/voice/all": 1, "coretto2017/voice/ae": 1})
        states = {d.key: pd.compare(decision, d, cells) for d in pre_pfae_deps}
        expected = {"pfneuron": "rerun", "pfskip": "rerun", "pftdbn": "rerun", "perfold": "rerun", "pfbiomex": "ok", "pfworld": "rerun", "pfbxworld": "ok"}
        self.assertEqual({k: s.state for k, s in states.items()}, {k: v for k, v in expected.items() if k not in RERUN_HOME})
        self.assertEqual(len(states["perfold"].differ), 2)

    def test_no_choice_without_the_time_on_the_device_or_with_a_slow_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / self.mod.RESPONSE_TIME
            with self.assertRaisesRegex(pd.DecisionError, "measure the response time"):
                self.mod.check_response_time(pathlib.Path(tmp))
            path.parent.mkdir(parents=True)
            both = {"limit_ms": 2000.0, "bases": {"coretto2017": {}, "biomex2021": {}}}
            path.write_text(json.dumps({**both, "too_slow": ["coretto2017/voice: x"]}), encoding="utf-8")
            with self.assertRaisesRegex(pd.DecisionError, "over the time limit"):
                self.mod.check_response_time(pathlib.Path(tmp))
            path.write_text(json.dumps({**both, "too_slow": []}), encoding="utf-8")
            self.assertEqual(self.mod.check_response_time(pathlib.Path(tmp)), path)

    def test_a_comparison_with_the_ann_ae_alone_depends_on_the_choice(self):
        path = next(p for p in self.files if "cmp-ae" in p.name)
        d = json.loads(path.read_text(encoding="utf-8"))
        kept = [i for i, c in enumerate(d["config"]["selection"]["extractor_candidates"])
                if c["feature_extraction"]["autoencoder"]["model"] == "ann-ae"]
        d["config"]["selection"]["extractor_candidates"] = [d["config"]["selection"]["extractor_candidates"][i] for i in kept]
        for m in d["results"][0]["fold_models"]:
            m["selection"]["extractor_index"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            copy = pathlib.Path(tmp) / path.name
            copy.write_text(json.dumps(d), encoding="utf-8")
            self.assertEqual(len(pd.extractor_of_summary(copy)), 5)

    def test_the_choice_needs_the_two_lists_of_every_fold(self):
        """ranked() on made-up summaries: complete, one unit short, and one list of the wrong size. The EEG has fewer handcrafted ones."""
        def summary(root, name, signal, count, rep):
            path = root / self.mod.RANKED / f"{name}_rep{rep}_summary.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            kind = "autoencoder" if count == 81 else "pca"
            eeg = signal != "voice"
            dataset = {"source": name, "modality": "eeg" if eeg else "voice", **({"eeg_condition": "pronounced"} if eeg else {})}
            path.write_text(json.dumps({
                "config": {"experiment": {"seed_rule": pd.SEED_RULE}, "dataset": dataset,
                           "selection": {"rank_modality": "eeg" if eeg else "voice",
                                         "extractor_candidates": [{"feature_extraction": {"strategy": kind, kind: {"k": i}}} for i in range(count)]}},
                "results": [{"fold_models": [{"fold": f, "selection": {"extractors": [{"d_penalized": 1.0 + i} for i in range(count)]}} for f in range(5)]}]}),
                encoding="utf-8")
            return path
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = pathlib.Path(tmp)
            for unit in range(5):
                for rep in range(3):
                    signal, classic = ("voice", 141) if unit else ("eegpron", 49)
                    for count in (81, classic):
                        last = summary(root, f"base{unit}_{count}", signal, count, rep)
                        d = json.loads(last.read_text(encoding="utf-8"))
                        d["config"]["dataset"]["source"] = f"base{unit}"
                        last.write_text(json.dumps(d), encoding="utf-8")
            autoencoders, others, files = self.mod.ranked(root)
            self.assertEqual((len(autoencoders), len(others), len(files)), (75, 75, 30))
            text = last.read_text(encoding="utf-8")
            last.unlink()
            with self.assertRaisesRegex(pd.DecisionError, "29 of 30"):
                self.mod.ranked(root)
            d = json.loads(text)
            d["config"]["selection"]["extractor_candidates"].pop()
            for m in d["results"][0]["fold_models"]:
                m["selection"]["extractors"].pop()
            last.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaisesRegex(pd.DecisionError, "140 extractors, expected 141"):
                self.mod.ranked(root)


class ResultsOfAnotherProfile(unittest.TestCase):
    """The names come from the profile and the numbers from the summary: a summary of another profile may not be read."""

    def tree(self, root, change=None, name="p01_cmp-ae_voice_dep"):
        profile = json.loads((NN / f"src/experiments/thesis/profiles/phase01/{name}.json").read_text(encoding="utf-8"))
        run = json.loads(json.dumps(profile))
        run["experiment"].update(run_tag=f"e05_{name}_rep1", seed=43)
        run["training"]["learning_rate"] = 0.0010000000474974513  # as the program records 0.001
        _write_json(root / f"src/experiments/thesis/profiles/phase01/{name}.json", profile)
        if change:
            change(run)
        path = root / f"results/thesis/phase01/e05_e05_{name}_rep1_summary.json"
        _write_json(path, {"config": run})
        return path

    def test_the_same_configuration_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pd.require_same_seed_rule([self.tree(pathlib.Path(tmp))]), pd.SEED_RULE)

    def test_another_extractor_network_or_seed_rule_is_refused(self):
        def layers(run):
            run["feature_extraction"]["autoencoder"]["encoder_layer_spec"] = ["linear:64:leaky", "linear:32:identity"]
        for change, says in ((layers, "encoder_layer_spec"), (lambda r: r["training"].update(learning_rate=0.002), "learning_rate"),
                             (lambda r: r["experiment"].pop("seed_rule"), "seed_rule"), (lambda r: r["classifier"].pop("residual_shortcut"), "residual_shortcut")):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(pd.DecisionError, says):
                    pd.require_same_seed_rule([self.tree(pathlib.Path(tmp), change)])

    def test_a_result_without_a_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = self.tree(pathlib.Path(tmp))
            (pathlib.Path(tmp) / "src/experiments/thesis/profiles/phase01/p01_cmp-ae_voice_dep.json").unlink()
            with self.assertRaisesRegex(pd.DecisionError, "no experiment of today"):
                pd.require_same_seed_rule([path])


class ParameterDecisionsRealResults(unittest.TestCase):
    """Every reader over the committed results, with the values in use as the choice."""

    def in_use(self, decision):
        cells = {}
        for dep in dependents_here(decision):
            for path in NN.glob(dep.files):
                for cell, ran in dep.read(path).items():
                    cells[cell] = {p: dep.before[p] if v is None else v for p, v in ran.items()}
        return cells

    def test_every_dependent_is_ok_and_one_changed_cell_is_the_only_one_reported(self):
        for decision in pd.DECISIONS:
            cells = self.in_use(decision)
            self.assertTrue(cells, decision.key)
            for dep in dependents_here(decision):
                self.assertEqual(pd.compare(decision, dep, cells).state, "ok", dep.key)
                cell = sorted(c for path in NN.glob(dep.files) for c in dep.read(path))[-1]
                parameter = sorted(cells[cell])[0]
                changed = {**cells, cell: {**cells[cell], parameter: "another"}}
                state = pd.compare(decision, dep, changed)
                self.assertEqual((state.state, len(state.differ)), ("rerun", 1), dep.key)
                self.assertTrue(state.differ[0].startswith(f"{cell}: {parameter} "), state.differ)


class ResultsOfTheRerun(unittest.TestCase):
    def test_they_ran_with_the_recorded_choices(self):
        for key in sorted(RERUN_HOME):
            checked = 0
            for decision in pd.DECISIONS:
                chosen = pd.read_choice(decision)
                for dep in (d for d in decision.dependents if d.key == key and chosen is not None):
                    state = pd.compare(decision, dep, chosen)
                    self.assertEqual(state.state, "ok", (decision.key, key, state.differ[:3], state.missing[:3]))
                    checked += state.cells
            self.assertGreater(checked, 0, f"{key}: no recorded choice to check it against")


if __name__ == "__main__":
    unittest.main()
