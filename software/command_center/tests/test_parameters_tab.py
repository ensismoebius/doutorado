"""The parameters of the thesis in the command centre: the texts, what moves together, the file, and the tab. The real file is never written."""
import re
import shutil

import pytest

import discovery
import gui
import parameter_file as pf
from parameters_panel import CHANGED, ParametersPanel, QComboBox, QLabel, QLineEdit, QMessageBox
from test_descriptions import OPAQUE

SURROGATE, TESTED = "experiment.dsnn.surrogate", "experiment.autoencoder.ablation_surrogates"
EPOCHS = "experiment.autoencoder.epochs"


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of the parameter file, in the place of the real one; the version of the repository is what the file has now."""
    path = tmp_path / "thesis_parameters.toml"
    shutil.copy(pf.FILE, path)
    now = pf.read()
    monkeypatch.setattr(pf, "FILE", path)
    monkeypatch.setattr(pf, "committed", lambda: dict(now))
    return path


@pytest.fixture
def panel(copy):
    """The tab alone, shown."""
    gui.QApplication.instance() or gui.application()
    tab = ParametersPanel()
    tab.told = []
    tab.explained.connect(lambda title, html: tab.told.append((title, html)))
    tab.show()
    yield tab
    tab.edits, tab.wrong = {}, {}
    tab.hide()


def answer(monkeypatch, yes):
    """Answer the next questions; return the texts that were asked."""
    asked = []
    button = QMessageBox.StandardButton
    monkeypatch.setattr(QMessageBox, "question", lambda _, title, text: (asked.append(text), button.Yes if yes else button.No)[1])
    return asked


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


# The tab

def test_a_card_that_did_not_change_is_whole_when_it_is_chosen(panel):
    """Chosen and unchanged, a row once vanished from the screen."""
    card = panel.cards[EPOCHS]
    panel.go(EPOCHS)
    before = [part.isVisible() for part in (card.name, card.field)]
    panel.choose(EPOCHS)
    assert before == [True, True] and card.name.isVisible() and card.field.text() == "100"
    assert card.look == ("", "", "", True) and "Épocas de treino" in card.name.text()
    dark = card.grab().toImage()
    assert len({dark.pixel(x, y) for x in range(0, dark.width(), 2) for y in range(0, dark.height(), 2)}) > 5, "something is drawn"


@pytest.mark.parametrize("width", [700, 1100])
def test_no_text_is_cut(panel, width):
    panel.resize(width, 700)
    panel.typed(SURROGATE, "sigmoid")
    panel.typed("experiment.training.optimizer", "lion")
    for row in range(panel.subjects.count()):
        panel.subjects.setCurrentRow(row)
        for _ in range(5):
            gui.QApplication.processEvents()
        for label in panel.findChildren(QLabel):
            if label.isVisible() and label.wordWrap():
                assert label.height() >= label.heightForWidth(label.width()), label.text()


def test_what_changed_and_what_moved_are_marked_until_saved(panel, monkeypatch):
    panel.typed(SURROGATE, "sigmoid")
    mine, moved = panel.cards[SURROGATE], panel.cards[TESTED]
    assert mine.look[:2] == ("✎", gui.BLUE) and moved.look[:2] == ("⇄", gui.ORANGE)
    assert "Gradiente substituto" in moved.said.text() and "No arquivo: exponential." in mine.said.text()
    assert panel.notice.isVisible() and "mudou sozinho" in panel.notice.text()
    assert panel.subjects.item(0).text() == "Só o que mudou (2)" and panel.subjects.item(0).font().bold()
    assert not moved.boxes["sigmoid"].isChecked() and moved.boxes["exponential"].isChecked()
    asked = answer(monkeypatch, yes=True)
    panel.save()
    assert "você mudou" in asked[0] and "mudou junto" in asked[0]
    assert mine.look[:2] == moved.look[:2] == ("", "")
    assert "No repositório ainda está exponential" in mine.said.text()
    assert pf.read()[SURROGATE] == "sigmoid" and "exponential" in pf.read()[TESTED]


def test_undoing_a_change_undoes_what_moved_with_it(panel):
    panel.typed(SURROGATE, "sigmoid")
    panel.cards[TESTED].undo.click()  # undone from the one that moved
    assert not panel.changed() and not panel.notice.isVisible() and not panel.save_button.isEnabled()
    assert panel.cards[SURROGATE].text() == "exponential"


def test_writing_the_old_value_again_is_no_change(panel):
    panel.typed(EPOCHS, "120")
    panel.typed(EPOCHS, "100")
    assert not panel.changed() and not panel.edits


def test_what_is_typed_counts_after_a_pause_or_enter_and_undo_cleans_the_field(panel):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    panel.go(EPOCHS)
    card = panel.cards[EPOCHS]
    card.field.setFocus()
    card.field.selectAll()
    QTest.keyClicks(card.field, "120")
    assert card.timer.isActive() and not panel.changed()
    QTest.keyClick(card.field, Qt.Key.Key_Return)
    assert panel.edits == {EPOCHS: 120} and panel.save_button.isEnabled()
    card.field.selectAll()
    QTest.keyClicks(card.field, "7")
    QTest.qWait(800)
    assert panel.edits == {EPOCHS: 7}
    card.undo.click()
    assert card.field.text() == "100" and not panel.changed()


def test_a_wrong_value_stays_on_the_screen_in_red_and_blocks_the_saving(panel, copy):
    before = copy.read_text(encoding="utf-8")
    panel.typed(EPOCHS, "cem")
    assert panel.cards[EPOCHS].text() == "cem" and panel.cards[EPOCHS].look[:2] == ("✗", gui.RED)
    assert not panel.save_button.isEnabled() and not panel.effect_button.isEnabled()
    assert copy.read_text(encoding="utf-8") == before


def test_nothing_is_saved_without_a_yes_or_while_a_command_runs(panel, copy, monkeypatch):
    before = copy.read_text(encoding="utf-8")
    panel.typed(EPOCHS, "120")
    answer(monkeypatch, yes=False)
    panel.save()
    assert not panel.may_close()
    answer(monkeypatch, yes=True)
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: told.append(a[2]))
    panel.busy = lambda: True
    panel.save()
    assert told and copy.read_text(encoding="utf-8") == before


def test_a_click_on_a_card_explains_the_parameter(panel):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    panel.go(EPOCHS)
    panel.told.clear()
    QTest.mouseClick(panel.cards[EPOCHS].name, Qt.MouseButton.LeftButton)
    title, html = panel.told[-1]
    assert title == "Épocas de treino"
    for part in ("O que é", "O que faz", "Para que serve", "Como usar", "Valores aceitos", "Se você mudar"):
        assert part in html


def test_every_parameter_has_the_field_it_needs(panel):
    for key, about in panel.fields.items():
        card, value = panel.cards[key], panel.saved[key]
        kind = QLabel if about.locked else QComboBox if about.choices and isinstance(value, str) else None if about.choices else QLineEdit
        assert (bool(card.boxes) if kind is None else isinstance(card.field, kind)), key
        assert card.text() == pf.shown(value), key


def test_ticking_an_option_changes_a_list(panel):
    encodings = "experiment.autoencoder.encodings"
    card = panel.cards[encodings]
    card.boxes["poisson"].click()
    assert panel.edits[encodings] == [e for e in panel.saved[encodings] if e != "poisson"]
    card.boxes["poisson"].click()
    assert sorted(panel.state.values[encodings]) == sorted(panel.saved[encodings])


def test_the_search_looks_in_every_subject_and_the_notice_leads_to_the_card(panel):
    panel.filter.setText("épocas")
    assert not panel.cards[EPOCHS].isHidden() and panel.cards[SURROGATE].isHidden()
    panel.filter.clear()
    panel.typed(SURROGATE, "sigmoid")
    panel.go(TESTED)
    assert not panel.cards[TESTED].isHidden() and panel.key == TESTED
    panel.subjects.setCurrentRow(0)
    assert panel.subjects.currentItem().data(gui.ROLE) == CHANGED
    assert [k for k, c in panel.cards.items() if not c.isHidden()] == panel.changed()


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
