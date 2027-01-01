"""The stopping threshold recorded in the results against the one of today."""
import json
from types import SimpleNamespace

import pytest

import campaigns
import stopping_rule
from parameter_decisions import DecisionError


def experiment(results, needs=(), track="preliminar"):
    return SimpleNamespace(results=results, needs=needs, track=track)


@pytest.fixture
def program(tmp_path):
    """A program folder: the threshold of today, and a function that leaves the manifest of one training."""
    def put(path, data):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data), encoding="utf-8")
    put(stopping_rule.PROFILE, {"training": {stopping_rule.KEY: 0.1}})
    return tmp_path, lambda folder, fold, value: put(f"results/{folder}/x_fold{fold}_split_manifest.json", {"config": {"training": {stopping_rule.KEY: value}}}), put


def test_the_same_threshold_in_single_precision_is_not_a_change(program):
    nn, trained, _ = program
    trained("a", 0, 0.10000000149011612)
    assert stopping_rule.old_threshold(experiment("results/a"), {}, nn) == ""


def test_one_fold_with_another_threshold_is_enough(program):
    nn, trained, _ = program
    trained("a", 0, 0.1)
    trained("a", 1, 0.05)
    assert stopping_rule.old_threshold(experiment("results/a"), {}, nn) == ("O critério de parada mudou. Hoje ele é 0,1, e os treinos deste experimento usaram 0,05.")


def test_an_experiment_that_reads_old_trainings_is_old_too(program):
    nn, trained, _ = program
    trained("a", 0, 0.05)
    (nn / "results/measure").mkdir()
    known = {"a": experiment("results/a")}
    assert "0,05" in stopping_rule.old_threshold(experiment("results/measure", needs=("a",)), known, nn)


def test_what_is_not_recorded_is_an_error_and_not_a_yes(program):
    nn, _, put = program
    put("results/a/x_fold0_split_manifest.json", {"config": {"training": {}}})
    with pytest.raises(DecisionError, match="Run that fold again"):
        stopping_rule.old_threshold(experiment("results/a"), {}, nn)


def test_the_experiments_of_the_thesis_do_not_use_it(program):
    assert stopping_rule.old_threshold(experiment("results/a", track="dobra"), {}, program[0]) == ""


def test_the_results_of_record_used_the_threshold_of_today():
    known = campaigns.load()
    mine = [c for c in known.values() if c.track == "preliminar"]
    assert mine and [stopping_rule.old_threshold(c, known) for c in mine] == [""] * len(mine)
