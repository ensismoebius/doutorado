"""The names of folds and experiments on the screen."""
import pytest

import campaigns
import names_on_screen
import parameter_decisions


@pytest.mark.parametrize("cell, said", [
    ("fsdd/fold1", "dobra 1 do FSDD"),
    ("siena/fold5", "dobra 5 do Siena"),
    ("coretto2017/eegimag/ae/rep0/fold3", "dobra 3 da repetição 0 (base de Coretto, EEG de fala imaginada, só autoencoders)"),
    ("biomex2021/latepron/independent/dsnn/rep2/fold0",
     "dobra 0 da repetição 2 (BIOMEX-DB, fusão tardia da voz com o EEG de fala pronunciada, independente de texto, DSNN)")])
def test_a_fold_in_words(cell, said):
    assert names_on_screen.fold(cell) == said


def test_every_fold_and_experiment_of_the_results_has_a_name_of_its_own():
    """All the results of record: a base or a signal without a name would stop the map on the day it lacks a test."""
    known, cells = campaigns.load(), set()
    for decision in parameter_decisions.DECISIONS:
        for dependent in decision.dependents:
            assert names_on_screen.experiment(dependent.key, known)
            for path in parameter_decisions.NN.glob(dependent.files):
                cells |= set(parameter_decisions._recorded(dependent.read, path, path.stat().st_mtime_ns))
    assert cells and len({names_on_screen.fold(c) for c in cells}) == len(cells)  # two folds never share a name


@pytest.mark.parametrize("cell", ["mystery/fold1", "coretto2017/smell/all/rep0/fold0", "fsdd"])
def test_an_unknown_fold_is_an_error(cell):
    with pytest.raises(ValueError, match="names_on_screen"):
        names_on_screen.fold(cell)


def test_folds_in_a_sentence():
    two, six = ("eegmmidb/fold1", "fsdd/fold1"), tuple(f"fsdd/fold{k}" for k in range(6))
    assert names_on_screen.folds(two, last="nem", prefix="na ") == "na dobra 1 do EEGMMIDB nem na dobra 1 do FSDD"
    assert names_on_screen.folds(two[:1]) == "dobra 1 do EEGMMIDB"
    assert names_on_screen.folds(six, prefix="na ") == "na dobra 0 do FSDD, na dobra 1 do FSDD, na dobra 2 do FSDD e em outras 3 dobras"
    with pytest.raises(ValueError):
        names_on_screen.folds(())


def test_an_experiment_without_a_name_is_an_error():
    assert names_on_screen.experiment("05_meeting01_t1_transformer", {}) == "Teste do Transformer"  # one name for its two commands
    with pytest.raises(ValueError, match="descriptions.toml"):
        names_on_screen.experiment("99_nothing", {})
