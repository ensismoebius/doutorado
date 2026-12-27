"""Runs the catalogue's targets, from the command line or for the window.

    run.sh --list                       every target, what it writes and how long it takes
    run.sh --check                      what is installed and what is missing
    run.sh thesis:pdf figures:tikz      run targets, in the order given
    run.sh figures                      every target of a group, except the manual ones
    run.sh code:test_one --set filter=LifBPTT
    run.sh thesis:rebuild_all --confirm (the long ones ask first; --confirm answers yes)

    run.sh --params figures:sparsity_figure                 what can be changed, and the current values
    run.sh figures:sparsity_figure --with T=40 --trial      other values, for this run only
    run.sh figures:sparsity_figure --last-valid             the values of the last run that ended well (valid.py)

--with takes an option (--with level=5), a constant of the script (--with SEED=7) or an environment
variable of a shell script. --trial puts what the command wrote in out/trials/ and gives the thesis's own
files back. --change is the same as --with, as JSON per step (the window uses it).

Each step's output goes through as it comes. The first step that fails stops the run with its exit
code; nothing is skipped. out/history.json keeps when each target last ran and how it ended, and
out/logs/<group>.<target>.log its last output.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import catalogue
import discovery
import menu
import parameters
import settings
import valid
from catalogue import NEEDS, OUT, REPO, Need, written

HISTORY = OUT / "history.json"


def find(name):
    """The Target a "group:target" names; exits when there is none."""
    group, _, key = name.partition(":")
    groups = discovery.groups()
    if group not in groups or key not in groups[group].targets:
        sys.exit(f"não existe o comando {name!r}; veja --list")
    return groups[group].targets[key]


def expand(words):
    """Turn group names and "group:target" names into target names, in order, without repeats."""
    names = []
    for word in words:
        if word in discovery.groups():
            names += [f"{word}:{key}" for key, target in discovery.groups()[word].targets.items() if not target.manual]
        else:
            find(word)
            names.append(word)
    return list(dict.fromkeys(names))


def answers_for(target, given):
    """Check the values a target asks for; exits when one is missing or malformed."""
    values = {}
    for ask in target.asks:
        value = given.get(ask.name, "").strip()
        if not value and not (ask.optional and ask.name in given):
            sys.exit(f"falta dizer {ask.label.lower()}: --set {ask.name}={shlex.quote(ask.example)}")
        if not re.fullmatch(ask.pattern, value):
            sys.exit(f"{ask.label}: {value!r} não serve; exemplo: {ask.example}")
        values[ask.name] = value
    return values


def fill(step, values):
    """Put the asked values into a step; return (argv, environment additions).

    An argument that is exactly "{args}" becomes as many arguments as the answer has words.
    """
    def put(text):
        for name, value in values.items():
            text = text.replace("{" + name + "}", value)
        return text
    argv = []
    for a in step.argv:
        argv += [os.path.expanduser(w) for w in shlex.split(values["args"])] if a == "{args}" else [put(a)]
    return argv, {k: put(v) for k, v in step.env.items()}


def missing_needs(target):
    """The needs of a target that are not met, as [(Need, what was found)]."""
    needs = [need if isinstance(need, Need) else NEEDS[need] for need in target.needs]
    results = [(need, *need.check()) for need in needs]
    results += [(Need("Arquivo", None, "o script mudou de nome ou foi apagado; corrija catalogue.py"), False, a)
                for a in discovery.gone(target)]
    return [(need, found) for need, ok, found in results if not ok]


def touched(target, since):
    """The files a run wrote: the declared ones, or, for a script found on disk, whatever changed meanwhile."""
    if target.makes or any(target is known for group in catalogue.GROUPS.values() for known in group.targets.values()):
        return written(target)  # the catalogue says what its commands write: an install, for one, writes nothing here
    names = subprocess.run(["git", "ls-files", "-mo", "--exclude-standard", "-z"], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.split("\0")
    near = [p for step in target.steps for p in step.cwd.iterdir()]  # pictures are ignored by git
    return sorted({p for p in [*(REPO / n for n in names if n), *near] if p.is_file() and p.stat().st_mtime >= since})


def record(name, ok, seconds, files):
    """Remember how a target ended and what it wrote."""
    history = read_history()
    history[name] = {"ok": ok, "seconds": round(seconds, 1), "at": int(time.time()),
                     "files": [str(p.relative_to(REPO)) for p in files[:500]]}
    OUT.mkdir(exist_ok=True)
    temporary = HISTORY.with_suffix(".tmp")
    temporary.write_text(json.dumps(history, indent=1, sort_keys=True))
    temporary.replace(HISTORY)


def read_history():
    """{target name: {ok, seconds, at}} of the last run of each target."""
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else {}


PDF_DATE = re.compile(rb"/(?:CreationDate|ModDate) \([^)]*\)")


def same_result(path, committed):
    """Whether a rebuilt file says what the committed one says: a PDF but for its date, a JSON but for the last digit.

    The JSON rule is the one of thesis_rebuild_from_results.sh (numbers within a relative 1e-12: the order of a sum).
    """
    if path.suffix == ".pdf":
        return PDF_DATE.sub(b"", committed) == PDF_DATE.sub(b"", path.read_bytes())
    if path.suffix != ".json":
        return False
    with tempfile.NamedTemporaryFile(suffix=".json") as old:
        old.write(committed)
        old.flush()
        script = catalogue.NN / catalogue.T / "thesis_compare_rebuild.py"
        return subprocess.run([catalogue.PY, str(script), "--rel-tol", "1e-12", old.name, str(path)], capture_output=True,
                              check=False).returncode == 0


def undo_empty_changes(files, since):
    """Give back the committed file when the rebuilt one carries the same result, so that git shows only real changes."""
    for path in files:
        if path.suffix not in (".pdf", ".json") or path.stat().st_mtime < since:
            continue
        committed = subprocess.run(["git", "show", f"HEAD:{path.relative_to(REPO)}"], cwd=REPO, capture_output=True, check=False)
        if committed.returncode == 0 and committed.stdout != path.read_bytes() and same_result(path, committed.stdout):
            path.write_bytes(committed.stdout)
            print(f"   {path.name}: igual ao registrado no git", flush=True)


def changed_steps(target, given, changes):
    """The target's steps with new values. changes is {step number: [[kind, name, text or None], ...]}."""
    suggested = given.get("args", "")
    steps = []
    for number, step in enumerate(target.steps):
        wanted = {(kind, name): text for kind, name, text in changes.get(str(number), [])}
        steps.append(parameters.apply(step, parameters.read(step, suggested), wanted) if wanted else step)
    return tuple(steps)


def locate(target, given, pairs):
    """Turn --with NAME=VALUE into changes: the name may be an option, a constant or an environment variable."""
    changes = {}
    for pair in pairs:
        name, equals, text = pair.partition("=")
        places = [(str(n), p) for n, step in enumerate(target.steps) for p in parameters.read(step, given.get("args", ""))
                  if p.name.lstrip("-") == name.lstrip("-")]
        if not equals or not places:
            sys.exit(f"--with {pair}: " + ("falta o =valor" if not equals else "nenhum passo tem esse parâmetro; veja --params"))
        for number, parameter in places:
            changes.setdefault(number, []).append([parameter.kind, parameter.name, text])
    return changes


def show_parameters(name):
    """Print the parameters of every step of a target."""
    target = find(name)
    print(target.help + "\n")
    suggested = next((a.example for a in target.asks if a.name == "args"), "")
    for step in target.steps:
        print(f"$ {shlex.join(step.argv)}")
        for p in parameters.read(step, suggested):
            now = "(não usado)" if p.value is None else p.value
            extra = [f"opções: {', '.join(p.choices)}"] if p.choices else []
            extra += [f"padrão: {p.default}"] if p.default and p.default != p.value else []
            print(f"   {p.name:28} {now:32} {'; '.join([p.help, *extra]).strip('; ')}")
    entry = valid.load().get(name)
    if entry and entry["from"] == "run":
        print(f"última configuração que funcionou: {time.strftime('%d/%m/%Y %H:%M', time.localtime(entry['at']))}")
        for changed, then, now in valid.differences(target, entry):
            print(f"   {changed:28} era {then or '(não usado)'}; " + ("não existe mais" if now is None else f"agora {now or '(não usado)'}"))


def in_terminal(argv):
    """The command that runs argv in a terminal window that stays open afterwards."""
    program = catalogue.terminal()
    if program is None:
        sys.exit("nenhum terminal conhecido está instalado; defina TERMINAL ou instale o kitty")
    script = f'{shlex.join(argv)}; echo; read -rp "Terminou (código $?). Enter para fechar. "'
    separator = ["--"] if program == "gnome-terminal" else [] if program == "kitty" else ["-e"]
    return [program, *separator, "bash", "-c", script]


def run_step(argv, cwd, env, mode, log):
    """Run one step; return its exit code. Terminal and app steps are started and left running."""
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", **env}
    if mode != "run":
        command = in_terminal(argv) if mode == "terminal" else argv
        process = subprocess.Popen(command, cwd=cwd, env=environment, start_new_session=True,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:  # a program that cannot start ends at once: say so instead of "ok"
            code = process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            return 0
        if code:
            print(open(log.name, encoding="utf-8", errors="replace").read(), flush=True)
        return code
    with subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
    return process.returncode


def set_aside(name, target, kept, since):
    """End a trial: move what it wrote to out/trials/ and put the files that were there back."""
    folder = OUT / "trials" / f"{name.replace(':', '.')}-{time.strftime('%Y%m%d-%H%M%S')}"
    moved = []
    for path in written(target):
        if path.stat().st_mtime < since:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        moved.append(folder / path.name)
        shutil.move(path, moved[-1])
    for path, (content, stat) in kept.items():
        if not path.exists():
            path.write_bytes(content)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    print(f"experiência: {len(moved)} arquivos em {folder.relative_to(REPO)}; os da tese ficaram como estavam", flush=True)
    return moved


def run_target(name, given, confirmed, mode=None, changes=None, trial=False):
    """Run every step of a target; return True when all of them succeeded."""
    target = find(name)
    given = {**{a.name: a.example for a in target.asks if a.name == "args" and discovery.certain(a.example)}, **given}
    values = answers_for(target, given)
    try:
        steps = changed_steps(target, values, changes or {})
    except ValueError as error:
        print(f"FALHOU {name}: {error}", flush=True)
        return False
    if trial and not target.makes:
        print(f"FALHOU {name}: não sei quais arquivos este comando escreve, então não posso protegê-los no modo de "
              "experiência. Rode sem ele, ou declare makes no catálogo.", flush=True)
        return False
    missing = missing_needs(target)
    if missing:
        for need, found in missing:
            print(f"FALHOU {name}: {need.label}: {found}\n  como resolver: {need.fix}", flush=True)
        return False
    if target.confirm and not confirmed:
        if not sys.stdin.isatty():
            print(f"FALHOU {name}: {target.confirm} Confirme com --confirm.", flush=True)
            return False
        if input(f"{target.label}: {target.confirm} Rodar? [s/N] ").strip().lower() not in ("s", "sim"):
            print(f"{name}: não rodou, a pedido.")
            return False
    mode = mode or target.mode
    print(f">> {name} | {target.label}", flush=True)
    started, since = time.monotonic(), time.time() - 1
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    code = 0
    kept = {p: (p.read_bytes(), p.stat()) for p in written(target)} if trial else {}
    with (logs / f"{name.replace(':', '.')}.log").open("w", encoding="utf-8") as log:
        for step in steps:
            argv, env = fill(step, values)
            shown = shlex.join([*(f"{k}={v}" for k, v in env.items()), *argv])
            where = step.cwd.relative_to(REPO) if step.cwd != REPO else "."
            print(f"$ ({where}) {shown}", flush=True)
            code = run_step(argv, step.cwd, env, mode, log)
            if code:
                break
    seconds = time.monotonic() - started
    files = set_aside(name, target, kept, since) if trial else touched(target, since)
    if not trial:
        undo_empty_changes(files, since)
    record(f"{name} (experiência)" if trial else name, code == 0, seconds, files)
    if code:
        print(f"FALHOU {name} (código {code}) em {seconds:.0f} s", flush=True)
        return False
    if mode == "run":
        try:
            valid.record(name, target, values, changes or {}, trial)
        except (SyntaxError, ValueError) as error:  # it did run: only its values cannot be told
            print(f"não guardei os valores desta execução: {error}", flush=True)
    print(f"ok {name} em {seconds:.0f} s" if mode == "run" else f"ok {name}: aberto", flush=True)
    for path in files[:20]:
        print(f"   {path.relative_to(REPO)}")
    return True


def show_list():
    """Print every target, by category, with its time and what it asks for."""
    for category in menu.categories(discovery.groups()):
        print(f"\n{category.label}\n{category.about}")
        for name in category.commands:
            target = find(name)
            extra = [target.cost] if target.cost else []
            extra += ["pede confirmação"] if target.confirm else []
            extra += [f"--set {a.name}=…" for a in target.asks]
            print(f"  {name:42} {target.label}" + (f"  ({'; '.join(extra)})" if extra else ""))


def show_needs():
    """Print what is installed; return True when nothing is missing."""
    good = True
    for need in NEEDS.values():
        ok, found = need.check()
        good &= ok
        print(f"{'ok   ' if ok else 'FALTA'} {need.label:32} {found}" + ("" if ok else f"\n        resolver: {need.fix}"))
    return good


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", metavar="comando", help="grupo ou grupo:comando")
    parser.add_argument("--list", action="store_true", help="lista os comandos")
    parser.add_argument("--check", action="store_true", help="mostra o que está instalado")
    parser.add_argument("--confirm", action="store_true", help="responde sim aos comandos que pedem confirmação")
    parser.add_argument("--set", action="append", default=[], metavar="nome=valor", help="valor que um comando pede")
    parser.add_argument("--terminal", action="store_true", help="abre num terminal (programas que redesenham a tela)")
    parser.add_argument("--with", dest="new", action="append", default=[], metavar="nome=valor", help="outro valor para um parâmetro")
    parser.add_argument("--change", default="{}", metavar="JSON", help="o mesmo, por passo (usado pela janela)")
    parser.add_argument("--trial", action="store_true", help="grava numa pasta à parte, sem tocar nos arquivos da tese")
    parser.add_argument("--last-valid", action="store_true", help="usa os valores da última vez que o comando funcionou")
    parser.add_argument("--params", action="store_true", help="mostra os parâmetros dos comandos em vez de rodá-los")
    arguments = parser.parse_args()
    settings.apply()
    if not (arguments.targets or arguments.list or arguments.check):
        parser.error("diga o que rodar, ou use --list")
    if arguments.list:
        show_list()
    if arguments.check and not show_needs():
        sys.exit(1)
    bad = [s for s in arguments.set if "=" not in s]
    if bad:
        sys.exit(f"--set espera nome=valor, e não {bad[0]!r}")
    given = dict(s.split("=", 1) for s in arguments.set)
    names = expand(arguments.targets)
    known = {a.name for name in names for a in find(name).asks}
    if given.keys() - known:
        sys.exit(f"--set: nenhum destes comandos pede {', '.join(sorted(given.keys() - known))}"
                 + (f"; eles pedem {', '.join(sorted(known))}" if known else "; para mudar um parâmetro use --with (veja --params)"))
    if arguments.params:
        for name in names:
            show_parameters(name)
        return
    if (arguments.new or arguments.change != "{}") and (len(names) != 1 or arguments.last_valid):
        sys.exit("--with e --change valem para um comando de cada vez, e não junto com --last-valid")
    for name in names:
        changes = json.loads(arguments.change)
        if arguments.new:
            changes = locate(find(name), given, arguments.new)
        values, trial = given, arguments.trial
        if arguments.last_valid:
            entry = valid.load().get(name)
            if entry is None:
                sys.exit(f"{name} ainda não tem uma execução que funcionou guardada")
            try:
                changes, values, trial = valid.changes_to(find(name), entry), {**entry["answers"], **given}, trial or entry["trial"]
            except ValueError as error:
                sys.exit(f"{name}: {error}")
        if not run_target(name, values, arguments.confirm, "terminal" if arguments.terminal else None, changes, trial):
            sys.exit(1)


if __name__ == "__main__":
    main()
