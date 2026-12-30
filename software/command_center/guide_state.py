"""What the guide remembers between one day and the next (out/guide.json, not in git).

    way       "stored" or "scratch" (guide.toml), or "" before the choice
    page      the step that was open
    answers   what the person typed ({field: text})
    said      {step: when the person said it is done}
    skipped   {step: when it was left out}
    kept      {step: when the author's stored result was chosen instead of running it}
    last      {step: what the grid said of it, for when it cannot be asked}
    running   the command that was running, {step, command, at}: still there after a power cut, so the guide can say so

Only what cannot be read elsewhere is kept: whether a command ended is in out/history.json, and whether a base is here
is seen in the folder. Written whole to another name and renamed, so a power cut never leaves half a file.
"""
from __future__ import annotations

import json
import threading
import time

from catalogue import OUT

FILE = OUT / "guide.json"
EMPTY = {"way": "", "page": "", "answers": {}, "said": {}, "skipped": {}, "kept": {}, "last": {}, "running": None}
CHANGING = threading.Lock()  # the window changes the state from more than one thread


class StateError(RuntimeError):
    """The file cannot be read; the message says what to do."""


def load():
    """What is remembered; what was never written comes empty."""
    try:
        stored = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
        if not isinstance(stored, dict) or set(stored) - set(EMPTY):
            raise ValueError("não é um estado do guia")
    except ValueError as problem:
        raise StateError(f"Não consegui ler onde o guia parou ({FILE}: {problem}). Apague esse arquivo para o guia começar de novo: os resultados e as "
                         "bases não são apagados, e os passos prontos são reconhecidos.") from problem
    return {**{k: type(v)() if v is not None else None for k, v in EMPTY.items()}, **stored}


def save(state):
    """Keep everything."""
    FILE.parent.mkdir(exist_ok=True)
    temporary = FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    temporary.replace(FILE)


def change(**values):
    """Change some of it; a dictionary is merged, and a key whose value is None goes."""
    with CHANGING:
        state = load()
        for name, value in values.items():
            if name not in EMPTY:
                raise KeyError(name)
            state[name] = {k: v for k, v in {**state[name], **value}.items() if v is not None} if isinstance(EMPTY[name], dict) else value
        save(state)
    return state


def now():
    """The moment to write down."""
    return int(time.time())


def trusted(committed):
    """Of the experiments whose results came with the repository, those that count as done.

    All of them, unless the person chose to run everything again: then only those they decided to keep.
    """
    state = load()
    return committed if state["way"] != "scratch" else frozenset(k for k in committed if f"exp:{k}" in state["kept"])
