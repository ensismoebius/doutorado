"""Unit tests for thesis_pool_units.py (Part 20 Section A)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
MOD_PATH = NN / "scripts/pipeline/thesis/thesis_pool_units.py"
_spec = importlib.util.spec_from_file_location("pool_units", MOD_PATH)
assert _spec and _spec.loader
pu = importlib.util.module_from_spec(_spec)
sys.modules["pool_units"] = pu
_spec.loader.exec_module(pu)


def test_real_phase_unit_counts() -> None:
    expected = {
        ("perfold", True): {"score": 84 + 120, "train": 96},
        ("pfbiomex", True): {"score": 48 + 72, "train": 24},
        ("pfworld", False): {"score": 150},
        ("pfbxworld", True): {"score": 270},
    }
    for (phase, split), want in expected.items():
        rows = pu.list_units(phase, NN / f"src/experiments/thesis/profiles/{phase}", split)
        got: dict[str, int] = {}
        for _, _, _, kind in rows:
            got[kind] = got.get(kind, 0) + 1
        assert got == want, f"{phase}: got {got}, expected {want}"


PFN = NN / "src/experiments/thesis/profiles/pfneuron"
SKIP = NN / "src/experiments/thesis/profiles/pfskip"
PROFILES = NN / "src/experiments/thesis/profiles"


def write_run(root, trained_by, rep, index):
    """A summary with what slice reads: the offered extractors, their ranking, and an inner search of two points."""
    # The program writes back the configuration it read, with its numbers in 32 bits: 0.1 becomes 0.10000000149011612.
    config = pu.as_the_program_keeps_it(json.loads(trained_by.read_text(encoding="utf-8")))
    ranking = [{"label": f"x{i}", "d_penalized": float(i != index)} for i in range(len(config["selection"]["extractor_candidates"]))]
    grid = [{"hidden_width": w, "param_count": 10 * w, "mean_inner_eer": 0.2} for w in (64, 128)]
    folds = [{"fold": f, "selection": {"extractors": ranking, "extractor_index": index, "grid": grid, "grid_index": 0, "hidden_grid_index": 1}}
             for f in range(5)]
    path = root / f"results/{trained_by.stem}_rep{rep}_summary.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"config": config, "results": [{"fold_models": folds}]}))
    return str(path.relative_to(root))


def write_choices(root, base, source, trained_by, index, reps=(0, 1, 2), ranked_by=None, ranked_index=None, layer="output"):
    """A choices file, as 20_thesis_pool_choice.py writes it, whose every fold took one network of the profile `trained_by`."""
    mod = pu._load_pool_mod()
    inputs, choices = {}, {}
    for r in reps:
        summary = write_run(root, trained_by, r, index)
        ranking = write_run(root, ranked_by, r, ranked_index) if ranked_by else summary
        inputs |= {s: mod._sha256_file(root / s) for s in (summary, ranking)}
        for f in range(5):
            model = f"results/{trained_by.stem}_rep{r}_fold{f}.bin"
            (root / model).write_bytes(f"{r}{f}".encode())
            inputs[model] = mod._sha256_file(root / model)
            choices[f"{base}/{source}/dep/dsnn/rep{r}/fold{f}"] = {"summary_path": summary, "ranking_path": ranking, "model_path": model, "layer": layer}
    data = {"seed_rule": "mixed-v2", "inputs": inputs, "inputs_sha256": mod._combined_sha(inputs), "choices": choices}
    path = root / "fold_choices.json"
    path.write_text(json.dumps(data))
    return path


def offered(profile):
    """How many extractors a profile offers: 153, and more where the folds took new autoencoders."""
    return len(json.loads(profile.read_text(encoding="utf-8"))["selection"]["extractor_candidates"])


def cut(root, profile, rep, choices):
    out = root / "unit.json"
    models = pu.slice_choices(PROFILES / profile, rep, choices, out, nn_root=root)
    return models, json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("profile", "base", "source", "trained", "key"), [
    ("perfold/pf01_dysph_voice_test_l50.json", "coretto2017", "voice", "pfn_base_voice_dep", "coretto2017/voice"),
    ("pfworld/pf01w_earlyimag_test_control.json", "coretto2017", "earlyimag", "pfn_base_earlyimag_dep", "coretto2017/fused"),
    ("pfbxworld/pfbx01w_latepron_test_control.json", "biomex", "latepron", "pfbxn_base_latepron_dep", "biomex2021/fused"),
])
def test_a_unit_gets_its_own_choices_under_the_names_the_program_reads(tmp_path, profile, base, source, trained, key):
    models, data = cut(tmp_path, profile, "1", write_choices(tmp_path, base, source, PFN / f"{trained}.json", 3))
    assert sorted(data["choices"]) == [f"{key}/dep/dsnn/rep1/fold{f}" for f in range(5)]
    assert len(models) == 5 and sorted(data["inputs"]) == models  # nothing else has to be on the node
    assert data["inputs_sha256"] == pu._load_pool_mod()._combined_sha(data["inputs"])
    for c in data["choices"].values():
        s = c["selection"]
        assert (s["extractor_index"], s["grid_index"], s["hidden_grid_index"], s["param_count"]) == (3, 0, 1, 640)
        assert len(s["extractors"]) == offered(PFN / f"{trained}.json") and s["grid"][0]["mean_inner_eer_hidden"] is None


def test_a_network_that_compares_by_its_hidden_layer_brings_the_point_that_layer_chose(tmp_path):
    path = write_choices(tmp_path, "coretto2017", "voice", PFN / "pfn_base_voice_dep.json", 3, layer="hidden")
    _, data = cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", path)
    assert {(c["selection"]["grid_index"], c["selection"]["param_count"]) for c in data["choices"].values()} == {(1, 1280)}


def test_a_unit_with_every_repetition_gets_them_all(tmp_path):
    choices = write_choices(tmp_path, "coretto2017", "voice", PFN / "pfn_base_voice_dep.json", 0)
    assert len(cut(tmp_path, "pfworld/pf01w_voice_test_control.json", "-", choices)[0]) == 15


def test_a_network_of_the_residual_test_brings_the_ranking_of_every_extractor(tmp_path):
    """The residual test offers the handcrafted extractors and the other winners only: the ranking comes from the run that offered them all."""
    trained, ranked = SKIP / "pfskip_dsnn_voice_dep_b2_plain.json", PFN / "pfn_base_voice_dep.json"
    lists = [[c["feature_extraction"] for c in json.loads(p.read_text())["selection"]["extractor_candidates"]] for p in (trained, ranked)]
    number = lists[1].index(lists[0][5])
    path = write_choices(tmp_path, "coretto2017", "voice", trained, 5, ranked_by=ranked, ranked_index=number)
    _, data = cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", path)
    assert {(c["selection"]["extractor_index"], len(c["selection"]["extractors"])) for c in data["choices"].values()} == {(number, offered(ranked))}
    other = write_choices(tmp_path, "coretto2017", "voice", trained, 5, ranked_by=ranked, ranked_index=lists[1].index(lists[0][6]))
    with pytest.raises(SystemExit, match="not trained on the vectors of the fold's extractor"):
        cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", other)


def test_a_summary_with_the_numbers_of_the_program_is_the_same_offer_and_another_number_is_not(tmp_path):
    """2026-12-31: every one of the 744 units was refused, for the 0.1 of the profile against the 0.10000000149011612 of the summary."""
    trained = PFN / "pfn_base_voice_dep.json"
    rates = [c["feature_extraction"]["autoencoder"]["firing_rate_min"] for c in json.loads(trained.read_text())["selection"]["extractor_candidates"]
             if "firing_rate_min" in c["feature_extraction"].get("autoencoder", {})]
    assert rates and all(pu.as_the_program_keeps_it(r) != r for r in rates)  # the case is really in the profiles
    path = write_choices(tmp_path, "coretto2017", "voice", trained, 3)
    assert len(cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", path)[0]) == 5
    summary = tmp_path / "results/pfn_base_voice_dep_rep0_summary.json"

    def other_rate(run):
        next(c["feature_extraction"]["autoencoder"] for c in run["config"]["selection"]["extractor_candidates"]
             if "firing_rate_min" in c["feature_extraction"].get("autoencoder", {}))["firing_rate_min"] = 0.1001
    edit(summary, other_rate)
    mod = pu._load_pool_mod()

    def recorded_again(data):
        data["inputs"][str(summary.relative_to(tmp_path))] = mod._sha256_file(summary)
        data["inputs_sha256"] = mod._combined_sha(data["inputs"])
    edit(path, recorded_again)
    with pytest.raises(SystemExit, match="does not offer the extractors"):
        cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", path)


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(("spoil", "says"), [
    (lambda root, path: path.unlink(), "missing choices file"),
    (lambda root, path: edit(path, lambda d: d["choices"].pop("coretto2017/voice/dep/dsnn/rep0/fold2")), "has no choice for"),
    (lambda root, path: edit(path, lambda d: d["inputs"].popitem()), "was changed after it was written"),
    (lambda root, path: edit(path, lambda d: d.update(seed_rule="additive-v1")), "seed rule"),
    (lambda root, path: (root / "results/pfn_base_voice_dep_rep0_fold4.bin").unlink(), "missing or changed model"),
    (lambda root, path: (root / "results/pfn_base_voice_dep_rep0_fold4.bin").write_bytes(b"other"), "missing or changed model"),
    (lambda root, path: (root / "results/pfn_base_voice_dep_rep0_summary.json").write_text("{}"), "is not the one the choice was made from"),
])
def test_what_is_missing_or_changed_is_refused(tmp_path, spoil, says):
    path = write_choices(tmp_path, "coretto2017", "voice", PFN / "pfn_base_voice_dep.json", 0)
    spoil(tmp_path, path)
    with pytest.raises(SystemExit, match=says):
        cut(tmp_path, "perfold/pf01_dysph_voice_test_l50.json", "0", path)


def test_a_unit_that_trains_is_not_given_choices(tmp_path):
    path = write_choices(tmp_path, "coretto2017", "voice", PFN / "pfn_base_voice_dep.json", 0)
    with pytest.raises(SystemExit, match="not a unit that only scores"):
        cut(tmp_path, "perfold/pf01_cosine_voice_dep.json", "0", path)


def test_a_kind_without_a_rule_is_refused():
    with pytest.raises(ValueError, match="no rule"):
        pu.classify_profile("perfold", {"classifier": {"type": "ann"}, "degradation": {"enabled": True}, "selection": {}})


def test_classify_profile_uses_json_not_filename() -> None:
    cmp_hc = {
        "classifier": {"type": "dsnn"},
        "degradation": {"enabled": False},
        "selection": {"extractor_candidates": [{"feature_extraction": {"strategy": "handcrafted"}} for _ in range(138)]},
    }
    assert pu.classify_profile("perfold", cmp_hc) == "train"
    clean_full = {
        "classifier": {"type": "dsnn"},
        "degradation": {"enabled": False},
        "selection": {"extractor_candidates": [
            {"feature_extraction": {"strategy": "handcrafted"}},
            {"feature_extraction": {"strategy": "autoencoder"}},
            {"feature_extraction": {"strategy": "pca"}},
        ]},
    }
    assert pu.classify_profile("perfold", clean_full) == "score"
    deg_dsnn = {
        "classifier": {"type": "dsnn"},
        "degradation": {"enabled": True},
    }
    assert pu.classify_profile("perfold", deg_dsnn) == "score"
    assert pu.classify_profile("pfneuron", deg_dsnn) == "train"
