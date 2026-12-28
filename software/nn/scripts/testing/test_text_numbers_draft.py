"""thesis_build_text_numbers.py: results of the old seed rule are refused, and accepted only in a draft."""
import csv
import importlib.util
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(NN / "scripts/pipeline/thesis"), str(NN / "scripts/pipeline")]
SPEC = importlib.util.spec_from_file_location("text_numbers", NN / "scripts/pipeline/thesis/thesis_build_text_numbers.py")
NUMBERS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NUMBERS)
STORED = NN / "results/thesis/ablation_snn_lr_scale/results.csv"


@pytest.fixture
def ablation(tmp_path):
    """write(rule): the stored learning-rate ablation with that seed rule in every row (None: no such column)."""
    def write(rule):
        with STORED.open(newline="", encoding="utf-8") as fh:
            rows = [{k: v for k, v in r.items() if k != "seed_rule"} | ({} if rule is None else {"seed_rule": rule}) for r in csv.DictReader(fh)]
        path = tmp_path / "results.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, rows[0])
            w.writeheader()
            w.writerows(rows)
        return path
    return write


@pytest.mark.parametrize("rule", [None, "additive-v1"])
def test_another_seed_rule_is_refused_outside_a_draft(ablation, rule, capsys):
    with pytest.raises(SystemExit):
        NUMBERS.snn_lr_ablation(NUMBERS.Numbers(), ablation(rule))
    n = NUMBERS.Numbers()
    NUMBERS.snn_lr_ablation(n, ablation(rule), draft=True)
    assert "DRAFT WARNING" in capsys.readouterr().err and "lrs.p.min" in n.values


def test_the_current_seed_rule_is_accepted(ablation):
    n = NUMBERS.Numbers()
    NUMBERS.snn_lr_ablation(n, ablation("mixed-v2"))
    assert "lrs.p.min" in n.values


def test_the_full_rebuild_refuses_a_draft():
    text = (NN / "scripts/pipeline/thesis/thesis_rebuild_from_results.sh").read_text(encoding="utf-8")
    assert "--draft" not in text and "is marked DRAFT" in text
