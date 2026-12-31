"""The parameters of the thesis in the command centre: the texts, what moves together, and the file. No window. The real file is never written."""
import re

import pytest

import discovery
import parameter_file as pf
from test_descriptions import OPAQUE

SURROGATE, TESTED = "experiment.dsnn.surrogate", "experiment.autoencoder.ablation_surrogates"
EPOCHS = "experiment.autoencoder.epochs"
ROUGH = "experiment.dysphonia.world_rough_targets"


# The texts

def test_every_parameter_is_explained_and_no_text_is_left_over():
    _, fields = pf.texts()
    assert set(fields) == set(pf.read())
    for key, about in fields.items():
        for part in ("label", "what", "does", "why", "how"):
            assert getattr(about, part).strip(), f"{key}: {part}"


def test_the_texts_have_no_word_of_the_workshop():
    sections, fields = pf.texts()
    texts = [(k, f"{f.label} {f.what} {f.does} {f.why} {f.how}") for k, f in fields.items()] + [(k, f"{s.label} {s.about}") for k, s in sections.items()]
    wrong = [f"{k}: {m[0]}" for k, text in texts for m in [OPAQUE.search(text)] if m]
    assert not wrong, "\n".join(wrong)


def test_the_commands_named_after_a_change_exist():
    known = {f"{g}:{t}" for g, group in discovery.groups().items() for t in group.targets}
    named = {name for text in [*pf.AFTER.values(), pf.AT_THE_END] for name in re.findall(r"\{([^}]+)\}", text)}
    assert named <= known, named - known


# Values and what moves together

def test_every_value_survives_being_shown_and_typed_again():
    _, fields = pf.texts()
    for key, value in pf.read().items():
        assert pf.same(pf.parse(pf.shown(value), value, fields[key]), value), key


def test_the_file_as_it_is_has_no_contradiction():
    settled = pf.settle(pf.read(), {})
    assert not settled.moved and not settled.problems


@pytest.mark.parametrize("key, value, moved", [
    ("experiment.dtwpt.level_voice", 7, "experiment.dtwpt.level_sweep"),
    ("experiment.pca.components", [8, 16, 64], "report.short_vectors.sizes"),
    ("experiment.gmm_ubm.frame_samples", 2205, "experiment.gmm_ubm.nfft"),
    ("experiment.dtwpt.hop_samples", 1500, "experiment.dtwpt.frame_samples"),
    ("experiment.autoencoder.firing_rate_min", 0.9, "experiment.autoencoder.firing_rate_max"),
    ("experiment.training.optimizer", "lion", "experiment.training.learning_rate"),
    (SURROGATE, "sigmoid", TESTED),
])
def test_what_depends_on_a_change_follows_it(key, value, moved):
    saved = pf.read()
    settled = pf.settle(saved, {key: value})
    assert pf.same(settled.values[key], value), "what the person wrote wins"
    assert moved in settled.moved and settled.moved[moved][0] and settled.moved[moved][1] == key
    assert not settled.problems
    assert not pf.settle(settled.values, {}).problems, "the result has no contradiction"


@pytest.mark.parametrize("key, value", [("report.short_vectors.sizes", [2, 8, 16]), ("experiment.autoencoder.depths", [3, 9]),
                                        ("experiment.dtwpt.level_sweep", [2, 3, 5, 6]), ("experiment.autoencoder.sizes_tiny", [20, 8])])
def test_without_a_safe_correction_the_field_is_wrong(key, value):
    assert key in pf.settle(pf.read(), {key: value}).problems


@pytest.mark.parametrize("key, value, why", [
    (ROUGH, [[1, 1], [1, 1.5]], "mesma variação do tom"), (ROUGH, [[1.5, 1], [15, 1.5]], "mesma variação do tom"),
    ("experiment.dysphonia.world_break_rates_per_s", [0.5, 1.5, 15], "mesmo nome"), ("experiment.selection.pfskip_blocks", [0, 1, 2, 3, 4, 8], "5 valores"),
    ("experiment.dysphonia.whisper_levels", [0.255], "casas decimais")])
def test_what_the_programs_would_misuse_in_silence_is_refused(key, value, why):
    assert why in pf.settle(pf.read(), {key: value}).problems[key]


def test_whole_levels_are_written_as_the_programs_name_them():
    """1.0 would become "10" in the name of a file."""
    _, fields = pf.texts()
    rates = "experiment.dysphonia.world_break_rates_per_s"
    assert repr(pf.parse("2,0; 1,0; 0,5", pf.read()[rates], fields[rates])) == "[0.5, 1, 2]"
    levels = "experiment.dysphonia.whisper_levels"
    assert repr(pf.parse("1; 0,29", pf.read()[levels], fields[levels])) == "[0.29, 1.0]"


# The file

def test_saving_changes_only_the_values(copy):
    before, seen = copy.read_text(encoding="utf-8"), pf.read()
    pf.save({**seen, EPOCHS: 120}, seen)
    after = copy.read_text(encoding="utf-8")
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines(), strict=True) if a != b]
    assert len(changed) == 1 and "120" in changed[0][1]
    assert pf.read()[EPOCHS] == 120
    pf.save(seen, pf.read())
    assert copy.read_text(encoding="utf-8") == before


def test_saving_refuses_contradictions_and_a_file_changed_meanwhile(copy):
    seen = pf.read()
    with pytest.raises(pf.ParameterError):
        pf.save({**seen, "report.short_vectors.sizes": [2, 8, 16]}, seen)
    pf.save({**seen, EPOCHS: 120}, seen)
    with pytest.raises(pf.ParameterError):
        pf.save({**seen, EPOCHS: 130}, seen)
    assert pf.read()[EPOCHS] == 120


@pytest.mark.parametrize("text", ["1.000", "12.500", "999.999"])
def test_a_point_that_may_separate_thousands_is_asked_about(text):
    with pytest.raises(pf.ParameterError, match="pode ser"):
        pf.number(text, False)
    assert pf.number("0.001", False) == pf.number("0,001", False) == 0.001 and pf.number("1,000", False) == 1


def test_only_the_experiments_of_these_parameters_are_named():
    said = pf.phases_in("rerun  08_meeting01_budget_test: RUN AGAIN, 2 of 2 cells differ from what \"window\" chose (window_size 256, chosen 64)\n"
                        "rerun  experiment.x (a.b): result has 5, TOML has 6 (30 summaries) — rerun phases: pfworld, world\n"
                        "ok     perfold: all 90 cells ran\n")
    assert said == ["pfworld", "world"]
    assert pf.in_words(said).startswith("Precisam rodar de novo (2): ") and pf.in_words([]) == pf.NOTHING


def test_after_several_changes_everything_is_rebuilt_once_and_last():
    said = pf.after_in_words(["ubm", "report", "experiment"], {"thesis:rebuild": "Refazer tudo"})
    assert said.count("Refazer tudo") == 1 and said.rpartition("Rode")[0] and "Nenhum experimento" not in said
    assert said.index("aba do grid") < said.index("refaz a comparação") < said.index("Refazer tudo")
    assert "Nenhum experimento" in pf.after_in_words(["report"], {})
