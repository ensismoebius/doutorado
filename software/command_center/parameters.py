"""Reads the parameters of a script from the script itself, and applies new values to one run.

Nobody lists parameters by hand. For a step of a target this finds:

    option       every add_argument() of a Python script: name, type, choices, default, help
    constant     every top-level NAME = <number, text, true/false, or a short list of them> of a Python
                 script, with the comment beside it (SEED = 129  # first seed that ...)
    environment  every ${NAME:-default} of a shell script
    words        everything else (cmake, latexmk, a script without argparse): the arguments as one line

The source is parsed, never run, so opening the form has no effect. A changed constant holds for that
run only: with_constants.py runs the script with the new value and the file on disk stays as it is.
"""
from __future__ import annotations

import ast
import json
import re
import shlex
from dataclasses import dataclass, replace
from pathlib import Path

from catalogue import HERE, PY

WRAPPER = str(HERE / "with_constants.py")


@dataclass(frozen=True)
class Parameter:
    """One value that can be changed.

    value     what this run uses unless changed, as text; None when the step does not give it
    default   what the script uses when it is not given, as text ("" when unknown)
    type      "bool", "int", "float", "text", "literal" (a Python list or tuple) or "words"
    """

    kind: str
    name: str
    type: str
    value: str | None
    default: str = ""
    help: str = ""
    choices: tuple = ()
    required: bool = False
    positional: bool = False


def script_of(step):
    """(path of the script a step runs, index of the first argument after it), or (None, 1)."""
    for index, word in enumerate(step.argv[:2]):
        if word.endswith((".py", ".sh")) and (step.cwd / word).is_file():
            return (step.cwd / word).resolve(), index + 1
    return None, 1


def _literal(node):
    """The value of a constant expression, or None when it is computed."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None


def _options(tree):
    """The add_argument() calls of a script, as {dest or flag: description}."""
    found, looped = {}, {}
    for node in ast.walk(tree):  # for name in ("--a", "--b"): parser.add_argument(name, ...)
        if isinstance(node, (ast.For, ast.comprehension)):
            values = _literal(node.iter)
            targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
            for position, target in enumerate(targets):
                if isinstance(target, ast.Name) and isinstance(values, (list, tuple)):
                    looped[target.id] = [v[position] if isinstance(node.target, ast.Tuple) else v for v in values]
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        names = [_literal(a) for a in node.args if isinstance(_literal(a), str)]
        first = node.args[0] if node.args else None
        if not names and isinstance(first, ast.Name):
            several = [n for n in looped.get(first.id, []) if isinstance(n, str)]
        else:
            several = [next((n for n in names if n.startswith("--")), names[0])] if names else []
        if not several:
            continue
        given = {k.arg: k.value for k in node.keywords}
        action = _literal(given["action"]) if "action" in given else None
        kind = {"int": "int", "float": "float"}.get(ast.unparse(given["type"]) if "type" in given else "", "text")
        if action in ("store_true", "store_false"):
            kind = "bool"
        elif "nargs" in given:
            kind = "words"
        choices = _literal(given["choices"]) if "choices" in given else None
        default = ast.unparse(given["default"]) if "default" in given else ""
        if "default" in given and isinstance(_literal(given["default"]), str):
            default = _literal(given["default"])
        text = _literal(given["help"]) if "help" in given else ""
        for flag in several:
            found[flag] = Parameter("option", flag, kind, None, "" if default == "None" else default, " ".join(str(text or "").split()),
                                    tuple(map(str, choices or ())), "required" in given and bool(_literal(given["required"])),
                                    not flag.startswith("-"))
    return found


def _constants(source, tree):
    """The simple top-level constants of a script."""
    lines, found = source.splitlines(), []
    names = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name, value = node.targets[0].id, _literal(node.value)
        simple = isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= 120)
        short = isinstance(value, (list, tuple)) and 0 < len(value) <= 12 and all(isinstance(v, (bool, int, float, str)) for v in value)
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or names.count(name) > 1 or not (simple or short):
            continue
        kind = "literal" if short else {bool: "bool", int: "int", float: "float", str: "text"}[type(value)]
        shown = value if isinstance(value, str) else ast.unparse(node.value)
        beside = re.search(r"\s#\s*(.+)$", lines[node.end_lineno - 1][node.end_col_offset:] or "")
        above = lines[node.lineno - 2].strip() if node.lineno > 1 else ""
        note = beside.group(1) if beside else above.lstrip("#: ") if above.startswith("#") else ""
        found.append(Parameter("constant", name, kind, str(shown), str(shown), note))
    return found


def _split(words, options):
    """Sort the words after a script into {flag: text} and the leftover positional words."""
    values, rest, index = {}, [], 0
    while index < len(words):
        flag, equals, attached = words[index].partition("=")
        if flag not in options or not flag.startswith("-"):
            rest.append(words[index])
            index += 1
            continue
        index += 1
        if options[flag].type == "bool":
            values[flag] = "true"
        elif equals:
            values[flag] = attached
        elif options[flag].type == "words":
            taken = []
            while index < len(words) and not words[index].startswith("--"):
                taken.append(words[index])
                index += 1
            values[flag] = shlex.join(taken)
        else:
            values[flag] = words[index] if index < len(words) else ""
            index += 1
    return values, rest


def read(step, suggested=""):
    """The parameters of a step, with the values this run would use.

    suggested fills the "{args}" of a script that was found on disk (a usage line of its header).
    """
    script, after = script_of(step)
    words = [w for a in step.argv[after:] for w in (shlex.split(suggested) if a == "{args}" else [a])]
    found = []
    if script is not None and script.suffix == ".py":
        source = script.read_text(encoding="utf-8")
        tree = ast.parse(source)
        # With subcommands ("list ...", "slice ...") each one has its own arguments: the line is kept as written.
        options = {} if ".add_subparsers(" in source else _options(tree)
        if options:
            values, rest = _split(words, options)
            for flag, option in options.items():
                if option.positional:
                    many = option.type == "words"
                    taken, rest = (rest, []) if many else (rest[:1], rest[1:])
                    values[flag] = (shlex.join(taken) if many else taken[0]) if taken else None
                value = values.get(flag, "false" if option.type == "bool" else None)
                found.append(replace(option, value=value))
            if rest:  # an option built in a way _options() cannot follow: keep it as written
                found.append(Parameter("words", "outros argumentos", "words", shlex.join(rest)))
        else:
            found.append(Parameter("words", "argumentos", "words", shlex.join(words)))
        found += _constants(source, tree)
        return found
    found.append(Parameter("words", "argumentos", "words", shlex.join(words)))
    if script is not None:
        seen = {}
        for name, default in re.findall(r"\$\{([A-Z][A-Z0-9_]*):-([^}]*)\}", script.read_text(encoding="utf-8")):
            if name not in seen and not name.startswith(("SLURM", "BASH")):
                seen[name] = Parameter("environment", name, "text", step.env.get(name), default, "variável de ambiente do script")
        found += seen.values()
    return found


def check(parameter, text):
    """Return what is wrong with a new value, or "" when it can be used."""
    if text is None or text == "":
        return "é obrigatório" if parameter.required else ""
    if parameter.choices and text not in parameter.choices:
        return "precisa ser " + ", ".join(parameter.choices)
    try:
        if parameter.type == "int":
            int(text)
        elif parameter.type == "float":
            float(text)
        elif parameter.type == "literal":
            if not isinstance(ast.literal_eval(text), (list, tuple)):
                return "precisa ser uma lista, como " + parameter.default
        elif parameter.type == "words":
            shlex.split(text)
        elif parameter.type == "bool" and text not in ("true", "false", "True", "False"):
            return "precisa ser true ou false"
    except (ValueError, SyntaxError):
        return {"int": "precisa ser um número inteiro", "float": "precisa ser um número"}.get(parameter.type, "está mal escrito")
    return ""


def apply(step, parameters, changes):
    """The step with new values: changes is {(kind, name): text, or None to leave the option out}."""
    script, after = script_of(step)
    known = {(p.kind, p.name): p for p in parameters}
    for key, text in changes.items():
        if key not in known:
            raise ValueError(f"{step.argv[after - 1]} não tem o parâmetro {key[1]}")
        problem = check(known[key], text)
        if problem:
            raise ValueError(f"{key[1]} {problem} (veio {text!r})")
    final = {key: changes.get(key, p.value) for key, p in known.items()}
    words, positional = [], []
    for (kind, name), text in final.items():
        parameter = known[kind, name]
        if kind == "words":
            words += shlex.split(text or "")
        elif kind == "option" and text not in (None, "") and parameter.positional:
            positional += shlex.split(text) if parameter.type == "words" else [text]
        elif kind == "option" and parameter.type == "bool":
            words += [name] if text in ("true", "True") else []
        elif kind == "option" and text not in (None, ""):
            words += [name, *shlex.split(text)] if parameter.type == "words" else [name, text]
    words = [str(Path(w).expanduser()) if w.startswith("~/") else w for w in words]
    constants = {}
    for (kind, name), text in changes.items():
        if kind == "constant" and text != known[kind, name].value:
            constants[name] = _typed(known[kind, name], text)
    environment = {**step.env, **{n: t for (k, n), t in changes.items() if k == "environment" and t not in (None, "")}}
    argv = (*step.argv[:after], *positional, *words)
    if constants:
        argv = (PY, WRAPPER, json.dumps(constants), str(script), *argv[after:])
    return replace(step, argv=argv, env=environment)


def _typed(parameter, text):
    """The Python value of a constant's new text."""
    if parameter.type == "text":
        return text
    if parameter.type == "bool":
        return text in ("true", "True")
    return {"int": int, "float": float, "literal": ast.literal_eval}[parameter.type](text)
