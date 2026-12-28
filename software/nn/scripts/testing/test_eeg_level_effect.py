"""thesis_eeg_level_effect.py: the mean of the three repetitions, and what it refuses."""
import copy
import csv
import importlib.util
import json
import pathlib

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("eeg_level", NN / "scripts/analysis/thesis_eeg_level_effect.py")
EFFECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EFFECT)


def summary(level, eer, hidden):
    candidates = [{"feature_extraction": {"strategy": "handcrafted", "handcrafted": {"dtwpt_level": level}}},
                  {"feature_extraction": {"strategy": "pca", "pca": {"components": 8}}}]
    folds = [{"fold": f, "selection": {"extractors": [{"d_penalized": level / 10 + f}, {"d_penalized": 0.5 + f / 10}]}} for f in range(5)]
    return {"config": {"experiment": {"seed_rule": "mixed-v2"}, "classifier": {"type": "x"}, "training": {"epochs": 50},
                       "selection": {"extractor_candidates": candidates, "score_hidden_layer": hidden}},
            "results": [{"mean_eer": eer, "fold_models": folds}]}


@pytest.fixture
def results(tmp_path):
    """Every file the script reads; the error of a repetition is 0.20/0.23/0.29 at level 4 and 0.10/0.13/0.19 at the chosen level."""
    for _, p4, now_dir, now, kind, sources in EFFECT.CELL_SPECS:
        for src in sources:
            for text in ("dep", "indep"):
                for rep, extra in enumerate((0.0, 0.03, 0.09)):
                    for folder, stem, content in (("pflvl4", f"{p4}_{kind}", summary(4, 0.20 + extra, False)),
                                                  (now_dir, now, summary(2, 0.10 + extra, now_dir == "pfneuron"))):
                        (tmp_path / folder).mkdir(exist_ok=True)
                        (tmp_path / folder / f"e05_e05_{stem}_{src}_{text}_rep{rep}_summary.json").write_text(json.dumps(content))
    return tmp_path


def run(root):
    EFFECT.main(["--level4-results", str(root / "pflvl4"), "--results", str(root), "--out", str(root / "out.csv")])
    with (root / "out.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def change(root, edit, folder="pflvl4", stem="pfl4_dsnn_eegpron_dep_rep1"):
    path = root / folder / f"e05_e05_{stem}_summary.json"
    data = copy.deepcopy(json.loads(path.read_text()))
    edit(data)
    path.write_text(json.dumps(data))


def test_the_three_repetitions_are_averaged(results):
    rows = run(results)
    assert len(rows) == 18 and len({r["cell"] for r in rows}) == 18
    assert {(r["eer_level4"], r["eer_now"]) for r in rows} == {("0.240000", "0.140000")}


def test_a_missing_repetition_is_refused(results):
    (results / "pflvl4/e05_e05_pfl4_ann_eegimag_indep_rep2_summary.json").unlink()
    with pytest.raises(SystemExit, match="missing summary pair for rep2"):
        run(results)


@pytest.mark.parametrize(("edit", "says"), [
    (lambda d: d["config"]["experiment"].update(seed_rule="additive-v1"), "seed_rule mismatch"),
    (lambda d: d["config"]["training"].update(epochs=60), "training differs"),
    (lambda d: d["config"]["selection"]["extractor_candidates"].pop(), "selection differs"),
    (lambda d: d["results"][0]["fold_models"][3]["selection"]["extractors"][1].update(d_penalized=0.84), "training speakers differ"),
])
def test_anything_but_the_level_is_refused(results, edit, says):
    change(results, edit)
    with pytest.raises(SystemExit, match=says):
        run(results)


def test_the_hidden_layer_may_differ_only_beside_the_network_test(results):
    change(results, lambda d: d["config"]["selection"].update(score_hidden_layer=True), stem="pfl4_cosine_eegpron_dep_rep0")
    with pytest.raises(SystemExit, match="selection differs"):
        run(results)
