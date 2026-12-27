"""What each command of the window is, in plain Portuguese, for the author to read before running it.

The texts are in descriptions.toml, one table per command, named as `run.sh <group>:<command>` names it:

    ["tables:ranking"]
    what  = what it does, in terms of the thesis and not of the code
    when  = in which situation the author runs it, or that another command already does
    gives = what is there when it ends: a file, a line in the output, something changed or sent
    label = its name in the list, for what discovery.py finds: a file name tells the author nothing. Not for the commands of
            catalogue.py, nor for a script with label="..." in its own "command-center:" line: those have a name already
    confirm = what the author must know before it runs (long, or it changes something); empty when it is safe to just run.
            For a script whose header speaks of days or of another computer: discovery.py cannot tell a warning from a story

Scripts explain themselves in English and to whoever edits them; this file is for whoever runs them. A command without
a text says so in the window, and tests/test_descriptions.py fails until it has one.
"""
import tomllib
from dataclasses import replace
from pathlib import Path

FILE = Path(__file__).resolve().parent / "descriptions.toml"
LABELS = {"what": "O que faz", "when": "Quando usar", "gives": "O que você recebe"}
MISSING = "Este comando ainda não tem descrição. Ela é escrita em software/command_center/descriptions.toml."


def load():
    """{command: {"what", "when", "gives"} and maybe "label" and "confirm"}."""
    return tomllib.loads(FILE.read_text(encoding="utf-8"))


def describe(key, group):
    """The group with the text, and the name when there is one, of each of its commands."""
    texts = load()
    targets = {}
    for name, target in group.targets.items():
        entry = texts.get(f"{key}:{name}")
        own = {part: entry[part] for part in ("label", "confirm") if part in entry} if entry else {}
        text = "\n".join(f"{label}: {entry[part]}" for part, label in LABELS.items()) if entry else MISSING
        targets[name] = replace(target, help=text, **own)
    return replace(group, targets=targets)


def html(text):
    """A command's help for the window: one paragraph per part, its label in bold."""
    lines = []
    for line in text.replace("&", "&amp;").replace("<", "&lt;").split("\n"):
        label, colon, rest = line.partition(": ")
        lines.append(f"<b>{label}:</b> {rest}" if colon and label in LABELS.values() else line)
    return "<br>".join(lines)
