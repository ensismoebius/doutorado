"""The last settings each command worked with.

    run.sh --params figures:sparsity_figure        also says where they differ from the values of now
    run.sh figures:sparsity_figure --last-valid    runs with them

out/valid_values.json holds, for each command, EVERY value of its last run that ended well (options, constants,
environment variables, answers), not only what was changed for it. So it also tells when the script itself
changed since: a constant that was 129 then and is 130 now. engine.py writes it, whether the window or a
terminal started the run. A run that failed changes nothing, and neither does a program that is only opened
(terminal and app commands), because nobody sees here how it ended.

A command with no record yet gets one from the values it has now (seed): "from" says which of the two it is.
A command that cannot run without a value nobody has given stays without a record.
"""
from __future__ import annotations

import json
import time

import parameters
from catalogue import OUT

FILE = OUT / "valid_values.json"


def load(file=None):
    """{command: {"at", "from": "run" or "now", "steps": [[[kind, name, text or None], ...] of each step], "answers", "trial"}}."""
    file = file or FILE
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def _save(records, file):
    file.parent.mkdir(exist_ok=True)
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    temporary.replace(file)


def _suggested(target):
    return next((a.example for a in target.asks if a.name == "args"), "")


def values_of(target, changes=None, suggested=None):
    """Every value of every step: the command's own, with changes ({step number: [[kind, name, text], ...]}) over them."""
    steps = []
    for number, step in enumerate(target.steps):
        new = {(k, n): t for k, n, t in (changes or {}).get(str(number), [])}
        found = parameters.read(step, _suggested(target) if suggested is None else suggested)
        steps.append([[p.kind, p.name, new.get((p.kind, p.name), p.value)] for p in found])
    return steps


def record(name, target, given, changes, trial):
    """Remember the values of a run that ended well."""
    file = FILE
    records = load(file)
    records[name] = {"at": int(time.time()), "from": "run", "steps": values_of(target, changes, given.get("args", "")),
                     "answers": {a.name: given[a.name] for a in target.asks if a.name != "args"}, "trial": trial}
    _save(records, file)


def seed(groups):
    """Give every command without a record one from the values it has now; return {command: why it got none}."""
    file = FILE  # one file from the reading to the writing: the window does this in a thread, and a test changes FILE meanwhile
    records, left = load(file), {}
    before = len(records)
    for key, group in groups.items():
        for short, target in group.targets.items():
            name = f"{key}:{short}"
            if name in records:
                continue
            try:
                problems = [f"{p.name} {problem}" for step in target.steps for p in parameters.read(step, _suggested(target))
                            if (problem := parameters.check(p, p.value))]
                problems += [f"{a.label} não tem valor" for a in target.asks if a.name != "args" and not a.example]
                if not problems:
                    records[name] = {"at": int(time.time()), "from": "now", "steps": values_of(target),
                                     "answers": {a.name: a.example for a in target.asks if a.name != "args"}, "trial": False}
            except (SyntaxError, ValueError, OSError) as error:
                problems = [f"não consegui ler o script: {error}"]
            if problems:
                left[name] = "; ".join(problems)
    if len(records) != before:
        _save(records, file)
    return left


def differences(target, entry):
    """[(name, value of the record, value of now, or None when the parameter is gone)] where they are not the same."""
    found = []
    for number, then in enumerate(entry["steps"]):
        now = {(k, n): t for k, n, t in values_of(target)[number]} if number < len(target.steps) else {}
        for kind, name, text in then:
            if (kind, name) not in now:
                found.append((name, text or "", None))
            elif (text or "") != (now[(kind, name)] or ""):
                found.append((name, text or "", now[(kind, name)] or ""))
    examples = {a.name: a for a in target.asks}
    found += [(examples[n].label, text, examples[n].example) for n, text in entry["answers"].items() if n in examples and text != examples[n].example]
    return found


def changes_to(target, entry):
    """The record as changes to the values of now; refuses a record with a parameter that is gone."""
    gone = [name for name, _, now in differences(target, entry) if now is None]
    if gone:
        raise ValueError(f"{', '.join(gone)}: não existe mais neste comando desde a última vez que ele funcionou")
    changes = {}
    for number, (then, now) in enumerate(zip(entry["steps"], values_of(target), strict=True)):
        known = {(k, n): t for k, n, t in now}
        new = [[k, n, t] for k, n, t in then if (t or "") != (known[(k, n)] or "")]
        if new:
            changes[str(number)] = new
    return changes
