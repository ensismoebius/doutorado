"""Every command of the window has a text the author can read before running it."""
import re

import pytest

import descriptions
import discovery
import menu

COMMANDS = {f"{g}:{t}": target for g, group in discovery.groups().items() for t, target in group.targets.items()}
TEXTS = descriptions.load()
# Words the author asked not to read: names of the code and of the workshop, or English where Portuguese exists.
OPAQUE = re.compile(r"\b(?:grade|células?|fumaça|smoke|ghosts?|perfis de|folds?|spikes?|datasets?|scores?|notas? paraconsistentes?|JSON)\b", re.I)

NOT_COMMANDS = {"Os autoencoders comparados entre si"}  # a section of the thesis


def test_every_command_has_a_description_and_every_description_a_command():
    assert not set(COMMANDS) - set(TEXTS), "write these in software/command_center/descriptions.toml"
    assert not set(TEXTS) - set(COMMANDS), "no command has these names any more: rename or delete them in descriptions.toml"


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_a_description_is_more_than_a_title(name):
    entry = TEXTS[name]
    texts = {part: text for part, text in entry.items() if part not in ("label", "confirm")}
    assert set(texts) == set(descriptions.LABELS)
    for part, text in texts.items():
        assert text.endswith((".", "?")) and text[0].isupper() and "\n" not in text, f"{part}: whole sentences"
        assert not OPAQUE.search(text), f"{part}: {OPAQUE.search(text)[0]!r} says nothing to the reader"
    assert len(entry["what"].split()) >= 9, "a title is not a description"
    longest = max(len(s.split()) for text in texts.values() for s in re.split(r"(?<=[.?!:;])\s+", text))
    assert longest <= 34, f"a sentence of {longest} words"


def test_every_command_is_in_exactly_one_category():
    placed = [name for c in menu.load() for name in c.commands]
    assert not set(COMMANDS) - set(placed), "put these in a category of software/command_center/categories.toml"
    assert not set(placed) - set(COMMANDS), "no command has these names any more"
    assert not {n for n in placed if placed.count(n) > 1}
    assert all(1 < len(c.commands) <= 15 and c.about.endswith(".") for c in menu.load()), "a list that long is not read"


def test_a_new_command_is_shown_before_somebody_places_it(monkeypatch):
    monkeypatch.setattr(menu, "load", lambda: [menu.Category("Uma", "Só uma.", ("tables:ranking", "tables:gone"))])
    first, new = menu.categories(discovery.groups())
    assert first.commands == ("tables:ranking",) and len(new.commands) == len(COMMANDS) - 1


def test_no_script_is_listed_by_its_file_name():
    found = {name: t for name, t in COMMANDS.items() if t.source}  # what discovery.py finds; the catalogue names its own
    named = {name for name in found if "label" in TEXTS[name] or "label" in discovery.described(discovery.REPO / found[name].source)}
    assert not set(found) - named, "give these a label in descriptions.toml"
    labels = [t.label for t in COMMANDS.values()]
    assert not {x for x in labels if labels.count(x) > 1}, "two commands with one name"
    assert not [x for x in labels if len(x) > 55], "too long for the list"


def test_no_warning_is_guessed_from_the_words_of_a_header():
    """The guess once said that an inventory takes days: its header told of recordings made on two days."""
    assert not [name for name, t in COMMANDS.items() if t.confirm == discovery.UNREAD], "give these a confirm in descriptions.toml"
    for name, entry in TEXTS.items():
        text = entry.get("confirm", "")
        assert not text or text.endswith(".") and not OPAQUE.search(text), name
    assert not COMMANDS["other_data:biomex_inventory"].confirm and "meses" in COMMANDS["other_pipeline_meeting01:01_meeting01_run_loso"].confirm


def test_a_text_that_names_another_command_uses_its_name():
    known = {t.label for t in COMMANDS.values()} | {c.label for c in menu.load()}
    quoted = {q for entry in TEXTS.values() for text in entry.values() for q in re.findall(r'"([^"?]+)"', text)}
    assert not quoted - known - NOT_COMMANDS


def test_the_commands_carry_the_text_and_the_window_shows_its_parts():
    target = COMMANDS["tables:ranking"]
    assert target.help.startswith("O que faz: ") and "\nQuando usar: " in target.help
    assert descriptions.html("O que faz: a < b\nQuando usar: já: sim") == "<b>O que faz:</b> a &lt; b<br><b>Quando usar:</b> já: sim"


def test_a_command_without_a_text_says_so(monkeypatch):
    monkeypatch.setattr(descriptions, "load", dict)
    group = descriptions.describe("tables", discovery.groups()["tables"])
    assert group.targets["ranking"].help == descriptions.MISSING
