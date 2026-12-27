"""Finds what can be run in the repository, so a new script shows up without editing catalogue.py.

catalogue.py describes the commands used every day: a good label, the exact arguments, the files
they write. Everything else is found here, each time the list is read:

    a program        any *.py that runs on its own, any *.sh         -> group other_<folder>
                     (generate_*.py in the thesis's images/ goes to the figures)
    a document       a root .tex (it has \\begin{document})           -> group documents
    an experiment    src/experiments/<name> with add_executable      -> group code
    a notebook       *.ipynb                                         -> group notebooks
    a cluster script *.sbatch                                        -> the grid tab (campaigns.py)

Its arguments come from the script's own header: the usage lines the repository's scripts carry
("~/.venv/bin/python scripts/x.py --db D --out O"). They are offered, already filled in, and the
author confirms or edits them before anything runs: nothing found here runs unseen. What each one
is, in Portuguese, is written in descriptions.toml, and where the window shows it in categories.toml.

A script can also describe itself, on one comment line near its top, and is then shown like a
catalogue entry:

    # command-center: label="Erro por dobra" args="--out-dir ." makes="documentation/x/y.pdf" cost="1 min"

after="pfneuron" makes it a command of that experiment's "Tabelas" step in the grid tab. A cluster
script takes label, about (what it is, for its box) and results (the folder it writes).
"""
from __future__ import annotations

import ast
import functools
import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

import catalogue
from catalogue import IMAGES, NN, PY, REPO, Ask, Group, Need, Step, Target
from descriptions import describe

SKIP_FOLDERS = {".claude", "tests", "src", "debug", "review", "listings", "results", "command_center", "lib", "build"}
RISKY = re.compile(r"EXPERIMENT_CONFIRMED|\bsbatch\b|\bssh\b|\brsync\b|\brm -rf\b|\b(?:hours?|days?|weeks?|months?)\b", re.I)
UNREAD = ("Este comando é novo aqui e ninguém escreveu ainda um aviso para ele. O início do arquivo fala em demora, em outro computador "
          "ou em apagar algo. Leia-o antes de rodar.")  # until descriptions.toml says what is true
# They create a Python environment of their own; "Programas" starts the same windows from ~/.venv.
ELSEWHERE = {catalogue.MICROSCOPE / "run.sh", catalogue.LAB / "run.sh"}
PLACEHOLDER = re.compile(r"[<>\[\]{}|…$]|\.\.\.|^[A-Z][A-Z_]*$")
OWN_LINE = re.compile(r"^\s*(?:#|%)\s*command-center:\s*(.+)$", re.M)  # how a script describes itself
RUNNER = r"(?:(?:\S*/)?python3?\s+(?:-u\s+)?|bash\s+|\$PY\s+|\"\$PY\"\s+)?"


def listed(*patterns):
    """The repository's files of these kinds, committed or new, without the ignored ones."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "--", *patterns], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout
    return [p for p in (REPO / name for name in dict.fromkeys(out.split("\0")) if name) if p.is_file()]


def head(path):
    """The part of a script that documents it."""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[:150])


def is_program(path):
    """Whether a file is meant to be run, not imported, sourced or collected by pytest."""
    if set(path.relative_to(REPO).parts[:-1]) & SKIP_FOLDERS or path.name.startswith(("_", "test_", "conftest")):
        return False
    if path in ELSEWHERE:
        return False
    return path.suffix == ".sh" or bool(OWN_LINE.search(head(path))) or "__main__" in path.read_text(encoding="utf-8", errors="replace") or bool(usages(path))


def usages(path):
    """The ways to call a script that its header shows: [(folder to run in, arguments, environment)]."""
    # A call over several lines (each ending in \\) becomes one; its spaces only align it, they do not end the call.
    text = re.sub(r"(?:[^\n]*\\\n)+[^\n]*", lambda m: re.sub(r"\s*\\+\n[\s#]*|(?<=\S) {2,}", " ", m[0]), head(path))
    found = []
    for line in text.splitlines():
        match = re.match(rf"^[\s#$]*(?:[Uu]sage:\s*)?((?:[A-Z_][A-Z0-9_]*=\S+\s+)*){RUNNER}((?:[~\w./-]*/)?{re.escape(path.name)})"
                         r"(?=\s|$)(.*)$", line)
        if not match:
            continue
        environment, called, rest = match.groups()
        rest = re.sub(r"\s*\[[^\]]*\]", "", rest)  # optional parts are left out of the suggestion
        if re.match(r"\s*(?:--|—|–|-|:)\s", rest):  # "name.sh — what it does" is the title of the header, not a call
            continue
        # What follows the call on its line is a comment; an unquoted "(" cannot be an argument in a shell.
        rest = re.split(r"(?:^|\s+)[#(]|\s{2,}|\s+(?:->|→|--\s|—)", rest.strip())[0]
        folder = next((d for d in path.parents if (d / called.removeprefix("./")) == path and REPO in (d, *d.parents)), None)
        try:
            shlex.split(rest)
        except ValueError:
            continue
        found.append((folder or default_folder(path), rest, dict(e.split("=", 1) for e in environment.split())))
    return list({(str(folder), rest): (folder, rest, env) for folder, rest, env in found}.values())


def default_folder(path):
    """Where a script runs when its header does not say: software/nn for its scripts, else its own folder."""
    return NN if NN in path.parents else path.parent


def certain(arguments):
    """Whether a usage line can be run as it is: it has words, and none is a stand-in such as <file> or DIR."""
    return bool(arguments) and not any(PLACEHOLDER.search(word) for word in shlex.split(arguments))


def described(path):
    """The fields of the script's "command-center:" line, or {}."""
    match = OWN_LINE.search(head(path))
    if not match:
        return {}
    fields = dict(item.split("=", 1) for item in shlex.split(match.group(1)))
    unknown = set(fields) - {"label", "args", "makes", "cost", "confirm", "folder", "after", "about", "results"}
    if unknown:
        raise ValueError(f"{path.relative_to(REPO)}: command-center não conhece {', '.join(sorted(unknown))}")
    return fields


def summary(path):
    """The first sentence of a script's header, to show beside its name."""
    text = head(path)
    if path.suffix == ".py":
        try:
            text = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        except SyntaxError as error:
            return f"o arquivo tem um erro de sintaxe: {error}"
    else:
        text = "\n".join(re.sub(r"^#+!?\s?", "", line) for line in text.splitlines()[1:] if line.startswith("#"))
    paragraph = " ".join(text.strip().split("\n\n")[0].split())
    paragraph = re.sub(rf"^{re.escape(path.name)}\s*(?:--|—|-|:)\s*", "", paragraph)
    return paragraph[:300]


def packages(path):
    """A Need for the Python packages a script imports and this environment lacks, or None."""
    if path.suffix != ".py":
        return None
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return None
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    beside = {p.stem for folder in {path.parent, *NN.glob("scripts/*")} if folder.is_dir() for p in folder.glob("*.py")}
    missing = sorted(n for n in names - set(sys.stdlib_module_names) - beside if importlib.util.find_spec(n) is None)
    if not missing:
        return None
    return Need("Pacotes Python", lambda: (False, "falta: " + ", ".join(missing)), "~/.venv/bin/pip install " + " ".join(missing))


def title(path):
    """A readable name from a file name: 07_thesis_identity_margin.py -> "07 thesis identity margin"."""
    return re.sub(r"[_-]+", " ", path.stem.removeprefix("generate_"))


def script_target(path):
    """The Target of a script the catalogue does not describe."""
    fields = described(path)
    runner = [PY] if path.suffix == ".py" else ["bash"]
    need = packages(path)
    common = {"needs": (need,) if need else (), "source": catalogue.rel(path), "manual": True,
              "cost": fields.get("cost", ""), "makes": tuple(fields.get("makes", "").split()),
              "follows": tuple(fields.get("after", "").split())}
    if "args" in fields:
        folder = REPO / fields["folder"] if "folder" in fields else default_folder(path)
        argv = (*runner, str(path), *(str(Path(a).expanduser()) if a.startswith("~") else a for a in shlex.split(fields["args"])))
        return Target(fields.get("label", title(path)), (Step(argv, folder),), confirm=fields.get("confirm", ""), **common)
    shown = usages(path)
    folder, _, environment = shown[0] if shown else (default_folder(path), "", {})
    warning = fields.get("confirm", UNREAD if RISKY.search(head(path)) else "")
    choices = tuple(rest for where, rest, _ in shown if where == folder)
    sure = len(choices) == 1 and certain(choices[0])
    ask = Ask("args", "Argumentos" + ("" if sure else " (o cabeçalho do script explica cada um)"), choices[0] if choices else "",
              r".*", choices, optional=True)
    return Target(fields.get("label", title(path)), (Step((*runner, str(path), "{args}"), folder, environment),), asks=(ask,),
                  confirm=warning, **common)


def _used(groups):
    """The files the catalogue's own steps already run or compile."""
    used = set()
    for group in groups.values():
        for target in group.targets.values():
            for step in target.steps:
                used |= {(step.cwd / a).resolve() for a in step.argv if a.endswith((".py", ".sh", ".tex")) and "{" not in a}
    return used


def _documents(used):
    roots = [p for p in listed("*.tex") if r"\begin{document}" in p.read_text(encoding="utf-8", errors="replace")]
    texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in roots}
    found = {}
    for path in roots:
        part = any(re.search(rf"\\(?:input|include)\{{{re.escape(path.stem)}(?:\.tex)?\}}", text)
                   for other, text in texts.items() if other != path)
        if path.resolve() not in used and not part:
            found[path.stem.lower()] = Target(f"{path.stem} (PDF)", catalogue.latex(path.parent, path.stem), ("latex",),
                                              (catalogue.rel(path.with_suffix(".pdf")),), source=catalogue.rel(path), manual=True)
    return found


def _experiments(known):
    found = {}
    for lists in sorted((NN / "src/experiments").glob("*/CMakeLists.txt")):
        for name in re.findall(r"^\s*add_executable\(\s*(\w+)", lists.read_text(encoding="utf-8"), re.M):
            if name not in known:
                found[name] = Target(f"Compilar {name}", (catalogue.build(name),), ("cpp",), (), source=catalogue.rel(lists), manual=True)
    return found


@functools.lru_cache(maxsize=1)
def groups():
    """Every group: the catalogue's, plus what is on disk and it does not describe. Cached until forget()."""
    result = {key: Group(g.label, dict(g.targets)) for key, g in catalogue.GROUPS.items()}
    used = _used(result)
    for path in sorted(p for p in listed("*.py", "*.sh") if p.resolve() not in used and is_program(p)):
        if path.parent == IMAGES:
            result["figures"].targets[path.stem.removeprefix("generate_")] = script_target(path)
            continue
        folder = path.parent.relative_to(NN / "scripts") if NN / "scripts" in path.parents else path.parent.relative_to(REPO)
        key = "other_" + re.sub(r"\W+", "_", str(folder))
        group = result.setdefault(key, Group(f"Outros scripts: {folder}", {}))
        group.targets[path.stem if path.stem not in group.targets else path.name] = script_target(path)
    result["documents"].targets.update(_documents(used))
    result["code"].targets.update(_experiments(set(result["code"].targets)))
    notebooks = {p.stem: Target(title(p), (Step((PY, "-m", "jupyter", "lab", str(p)), p.parent),), ("jupyter",), (),
                                source=catalogue.rel(p), mode="app", manual=True) for p in listed("*.ipynb")}
    if notebooks:
        result["notebooks"] = Group("Cadernos (Jupyter)", notebooks)
    for key, group in result.items():
        found = {name: t for name, t in group.targets.items() if t.source}
        group.targets.update(describe(key, Group(group.label, found)).targets)
    return result


def forget():
    """Look at the disk again the next time groups() is asked."""
    groups.cache_clear()


def gone(target):
    """The script files a target runs that are no longer on disk (renamed or deleted)."""
    return sorted({a for step in target.steps for a in step.argv
                   if a.endswith((".py", ".sh", ".tex")) and "{" not in a and "/" in a + "/" and not (step.cwd / a).is_file()
                   and not a.startswith("-") and step.argv.index(a) < 2})
