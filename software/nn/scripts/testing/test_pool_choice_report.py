"""23_thesis_pool_choice_report.py: the comparison of the network chosen in each fold with the initial one."""
import hashlib
import importlib.util
import pathlib
import sys

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "pipeline"))
sys.path.insert(0, str(SCRIPTS / "pipeline/thesis"))
from parameter_decisions import DecisionError  # noqa: E402

spec = importlib.util.spec_from_file_location("pool_report", SCRIPTS / "pipeline/thesis/23_thesis_pool_choice_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def values(shift=0.0):
    """One EER per (repetition, fold); no two differences are equal."""
    return {(r, f): 0.2 + shift * (1 + 0.1 * f + 0.01 * r) for r, f in report.PAIRS}


def test_the_difference_is_the_new_minus_the_initial():
    row = report.compared(values(-0.05), values())
    assert row["delta"] < 0 and row["left_out"] == 0 and row["p"] < 0.05


def test_a_fold_without_a_hidden_eer_is_left_out_and_counted():
    new = values(0.05)
    new[(1, 3)] = None
    assert report.compared(new, values())["left_out"] == 1


def test_a_comparison_without_a_test_still_counts_in_the_family():
    rows = report.adjust([{"p": 0.03, "delta": -0.1}, {"p": None, "delta": 0.0}])
    assert rows[0]["p_holm"] == pytest.approx(0.06) and rows[0]["verdict"] == "no effect detected"
    assert report.adjust([{"p": 0.03, "delta": -0.1}])[0]["verdict"] == "lower EER"
    assert report.adjust([{"p": 0.03, "delta": 0.1}])[0]["verdict"] == "higher EER"


def test_results_that_changed_since_the_choice_are_refused(tmp_path):
    (tmp_path / "a.csv").write_text("1")
    good = {"a.csv": hashlib.sha256(b"1").hexdigest()}
    report.check_inputs(tmp_path, good)
    (tmp_path / "a.csv").write_text("2")
    with pytest.raises(DecisionError, match="20_thesis_pool_choice"):
        report.check_inputs(tmp_path, good)


def test_the_declared_families_have_the_declared_sizes():
    assert len(report.CELLS) == 22
    sizes = {q: len(arms) * len(report.CELLS) for q, (_, arms) in report.QUESTIONS.items()}
    assert sizes == {"reset": 22, "surrogate": 66, "time_steps": 44, "activation": 44}
