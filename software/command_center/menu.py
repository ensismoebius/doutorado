"""The window's list: every command under what it is for, not under the folder its file is in.

categories.toml says it all: the categories, one sentence about each, and their commands, in the order shown. A command
keeps its name (`run.sh <group>:<command>`) wherever it is shown, so its history and its values do not depend on this.
A command nobody placed yet goes to a category of its own at the end, and tests/test_descriptions.py fails until it is placed.
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

FILE = Path(__file__).resolve().parent / "categories.toml"


@dataclass(frozen=True)
class Category:
    """A row of the list: its name, one sentence about it, and the names of its commands."""

    label: str
    about: str
    commands: tuple


def load():
    """The categories as they are written."""
    return [Category(c["label"], c["about"], tuple(c["commands"])) for c in tomllib.loads(FILE.read_text(encoding="utf-8")).values()]


def categories(groups):
    """The categories with the commands there are now (groups is discovery.groups())."""
    there = [f"{g}:{t}" for g, group in groups.items() for t in group.targets]
    shown = [Category(c.label, c.about, tuple(name for name in c.commands if name in there)) for c in load()]
    placed = {name for c in shown for name in c.commands}
    new = tuple(name for name in there if name not in placed)
    if new:
        shown.append(Category("Novos, ainda sem categoria", "Comandos que apareceram no repositório e ainda não foram postos em uma categoria "
                              "(software/command_center/categories.toml).", new))
    return shown
