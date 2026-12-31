"""The parameters of the thesis in the command centre: the texts, what moves together, the file, and the tab. The real file is never written."""
import re
import shutil

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

import discovery
import gui
import parameter_file as pf
import parameter_fields as fields_of
from parameters_panel import CHANGED, ParametersPanel, QLabel, QMessageBox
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
    tab.activateWindow()  # the field where the person writes has the focus
    QTest.qWaitForWindowActive(tab)
    yield tab
    tab.edits, tab.wrong = {}, {}
    tab.hide()


def answer(monkeypatch, yes):
    """Answer the next questions; return the texts that were asked."""
    asked = []
    button = QMessageBox.StandardButton
    monkeypatch.setattr(QMessageBox, "question", lambda _, title, text: (asked.append(text), button.Yes if yes else button.No)[1])
    return asked


def write(tab, key, text):
    """Put a value in a field as the person does, and let the tab know."""
    field, value = tab.cards[key].field, pf.parse(text, tab.saved[key], tab.fields[key])
    field.put(value, force=True)
    field.told.emit()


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


# The tab

def test_a_card_that_did_not_change_is_whole_when_it_is_chosen(panel):
    """Chosen and unchanged, a row once vanished from the screen."""
    card = panel.cards[EPOCHS]
    panel.go(EPOCHS)
    before = [part.isVisible() for part in (card.name, card.field)]
    panel.choose(EPOCHS)
    assert before == [True, True] and card.name.isVisible() and card.field.read() == 100
    assert card.look == ("", "", "", True) and "Épocas de treino" in card.name.text()
    dark = card.grab().toImage()
    assert len({dark.pixel(x, y) for x in range(0, dark.width(), 2) for y in range(0, dark.height(), 2)}) > 5, "something is drawn"


@pytest.mark.parametrize("width", [700, 1100])
def test_no_text_is_cut(panel, width):
    panel.resize(width, 700)
    write(panel, SURROGATE, "sigmoid")
    write(panel, "experiment.training.optimizer", "lion")
    for row in range(panel.subjects.count()):
        panel.subjects.setCurrentRow(row)
        for _ in range(5):
            gui.QApplication.processEvents()
        for label in panel.findChildren(QLabel):
            if label.isVisible() and label.wordWrap():
                assert label.height() >= label.heightForWidth(label.width()), label.text()


def test_what_changed_and_what_moved_are_marked_until_saved(panel, monkeypatch):
    write(panel, SURROGATE, "sigmoid")
    mine, moved = panel.cards[SURROGATE], panel.cards[TESTED]
    assert mine.look[:2] == ("✎", gui.BLUE) and moved.look[:2] == ("⇄", gui.ORANGE)
    assert "Gradiente substituto" in moved.said.text() and "No arquivo: exponential." in mine.said.text()
    assert panel.notice.isVisible() and "mudou sozinho" in panel.notice.text()
    assert panel.subjects.item(0).text() == "Só o que mudou (2)" and panel.subjects.item(0).font().bold()
    assert not moved.field.boxes["sigmoid"].isChecked() and moved.field.boxes["exponential"].isChecked()
    asked = answer(monkeypatch, yes=True)
    panel.save()
    assert "você mudou" in asked[0] and "mudou junto" in asked[0]
    assert mine.look[:2] == moved.look[:2] == ("", "")
    assert "No repositório ainda está exponential" in mine.said.text()
    assert pf.read()[SURROGATE] == "sigmoid" and "exponential" in pf.read()[TESTED]


def test_undoing_a_change_undoes_what_moved_with_it(panel):
    write(panel, SURROGATE, "sigmoid")
    panel.cards[TESTED].undo.click()  # undone from the one that moved
    assert not panel.changed() and not panel.notice.isVisible() and not panel.save_button.isEnabled()
    assert panel.cards[SURROGATE].field.read() == "exponential"


def test_writing_the_old_value_again_is_no_change(panel):
    write(panel, EPOCHS, "120")
    write(panel, EPOCHS, "100")
    assert not panel.changed() and not panel.edits


def test_what_is_typed_counts_after_a_pause_or_enter_and_undo_cleans_the_field(panel):
    panel.go(EPOCHS)
    card = panel.cards[EPOCHS]
    line = card.field.box.lineEdit()
    card.field.box.setFocus()
    line.selectAll()
    QTest.keyClicks(line, "120")
    assert card.field.timer.isActive() and not panel.changed()
    QTest.keyClick(card.field.box, Qt.Key.Key_Return)
    assert panel.edits == {EPOCHS: 120} and panel.save_button.isEnabled()
    line.selectAll()
    QTest.keyClicks(line, "7")
    QTest.qWait(800)
    assert panel.edits == {EPOCHS: 7}
    card.undo.click()
    assert card.field.read() == 100 and not panel.changed()


def test_what_is_still_being_typed_is_not_lost_by_a_click_on_save(panel, monkeypatch):
    panel.go(EPOCHS)
    write(panel, EPOCHS, "120")
    line = panel.cards[EPOCHS].field.box.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, "130")
    asked = answer(monkeypatch, yes=True)
    panel.save()
    assert "130" in asked[0] and pf.read()[EPOCHS] == 130


def test_letters_cannot_be_typed_and_an_empty_field_blocks_the_saving(panel, copy):
    before = copy.read_text(encoding="utf-8")
    panel.go(EPOCHS)
    line = panel.cards[EPOCHS].field.box.lineEdit()
    line.selectAll()
    QTest.keyClicks(line, "1x2-y0")
    assert line.text() == "120"
    line.selectAll()
    QTest.keyClick(line, Qt.Key.Key_Delete)
    panel.flush()
    assert panel.cards[EPOCHS].look[:2] == ("✗", gui.RED) and "Falta o valor" in panel.cards[EPOCHS].said.text()
    assert not panel.save_button.isEnabled() and not panel.effect_button.isEnabled()
    assert copy.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("text", ["1.000", "12.500", "999.999"])
def test_a_point_that_may_separate_thousands_is_asked_about(text):
    with pytest.raises(pf.ParameterError, match="pode ser"):
        pf.number(text, False)
    assert pf.number("0.001", False) == pf.number("0,001", False) == 0.001 and pf.number("1,000", False) == 1


def test_a_list_of_pairs_is_a_table_with_named_columns(panel):
    panel.go(ROUGH)
    card = panel.cards[ROUGH]
    field = card.field
    shown = [label.text() for label in field.findChildren(QLabel) if label.isVisible()]
    assert "Variação do tom (%)" in shown and "Variação do volume (dB)" in shown and "Grau 5" in shown
    field.add()
    assert "Grau 6, variação do tom: falta o valor" in card.said.text() and not panel.save_button.isEnabled()
    for line, text in zip(field.lines[-1], ("0,5", "0,5"), strict=True):
        line.setText(text)
    field.told.emit()
    assert "já está na lista" in card.said.text() and all(fields_of.WRONG in line.styleSheet() for line in field.lines[-1])
    field.lines[-1][0].setText("9")
    field.told.emit()
    assert panel.edits[ROUGH][-1] == [9, 0.5] and panel.save_button.isEnabled() and "9% e 0,5 dB" in panel.summary()
    field.out[-1].click()
    assert not panel.changed()


def test_an_ordered_list_waits_until_the_person_leaves_to_sort(panel):
    sizes = "report.short_vectors.sizes"
    panel.go(sizes)
    field = panel.cards[sizes].field
    field.add()
    last = field.lines[-1][0]
    last.setFocus()
    QTest.keyClicks(last, "5")
    panel.flush()
    assert panel.edits[sizes] == sorted([*panel.saved[sizes], 5]) and field.lines[-1][0] is last and last.text() == "5"
    panel.filter.setFocus()
    QTest.qWait(50)
    assert [boxes[0].text() for boxes in field.lines] == [str(n) for n in panel.edits[sizes]]


def test_what_would_break_a_rule_cannot_be_clicked_and_says_why(panel):
    level = "experiment.dtwpt.level_sweep"
    panel.go(level)
    boxes = panel.cards[level].field.boxes
    assert not boxes[4].isEnabled() and "nível usado na voz" in boxes[4].toolTip() and boxes[6].isEnabled() and not boxes[6].toolTip()
    blocks = "experiment.selection.pfskip_blocks"
    panel.go(blocks)
    field = panel.cards[blocks].field
    assert not field.more.isVisible() and not any(out.isVisible() for out in field.out), "its length cannot change"


def test_no_offered_click_leads_to_a_contradiction(panel):
    """Every × and every tick that is enabled, in every parameter, gives values that the rules accept."""
    for key, card in panel.cards.items():
        for value, _ in card.field.choices_left():
            if not panel.forbidden(key, value):
                assert not pf.settle(panel.saved, {key: value}).problems, (key, value)


def test_of_the_two_layers_only_the_vector_is_chosen(panel):
    tiny = "experiment.autoencoder.sizes_tiny"
    panel.cards[tiny].field.box.setValue(12)
    assert panel.edits[tiny] == [24, 12] and panel.cards[tiny].field.note.text() == "camada do meio: 24"


def test_a_much_larger_value_is_pointed_out_but_accepted(panel):
    write(panel, "experiment.training.learning_rate", "0,01")
    assert "10 vezes maior" in panel.cards["experiment.training.learning_rate"].said.text() and panel.save_button.isEnabled()


@pytest.mark.parametrize("width", [815, 1300])
def test_the_page_never_needs_to_be_moved_sideways(panel, width):
    panel.resize(width, 700)
    for row in range(panel.subjects.count()):
        panel.subjects.setCurrentRow(row)
        gui.QApplication.processEvents()
        assert panel.page.minimumSizeHint().width() <= panel.scroll.viewport().width()


def test_nothing_is_saved_without_a_yes_or_while_a_command_runs(panel, copy, monkeypatch):
    before = copy.read_text(encoding="utf-8")
    write(panel, EPOCHS, "120")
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
    panel.go(EPOCHS)
    panel.told.clear()
    QTest.mouseClick(panel.cards[EPOCHS].name, Qt.MouseButton.LeftButton)
    title, html = panel.told[-1]
    assert title == "Épocas de treino"
    for part in ("O que é", "O que faz", "Para que serve", "Como usar", "Valores aceitos", "Se você mudar"):
        assert part in html


def test_every_field_gives_back_the_value_it_shows_and_none_is_free_text(panel):
    for key in panel.fields:
        field = panel.cards[key].field
        assert pf.same(field.read(), panel.saved[key]), key
        assert type(field) in (fields_of.Fixed, fields_of.One, fields_of.Several, fields_of.Whole, fields_of.DecimalNumber, fields_of.Numbers), key


def test_ticking_an_option_changes_a_list(panel):
    encodings = "experiment.autoencoder.encodings"
    boxes = panel.cards[encodings].field.boxes
    boxes["poisson"].click()
    assert panel.edits[encodings] == [e for e in panel.saved[encodings] if e != "poisson"]
    boxes["poisson"].click()
    assert sorted(panel.state.values[encodings]) == sorted(panel.saved[encodings])


def test_the_search_looks_in_every_subject_and_the_notice_leads_to_the_card(panel):
    panel.filter.setText("épocas")
    assert not panel.cards[EPOCHS].isHidden() and panel.cards[SURROGATE].isHidden()
    panel.filter.clear()
    write(panel, SURROGATE, "sigmoid")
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
