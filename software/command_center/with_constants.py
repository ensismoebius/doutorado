"""Runs a Python script with other values for some of its top-level constants; the file is not changed.

    with_constants.py '{"SEED": 7}' <script.py> [its arguments]

Used by the command centre (parameters.py). The assignment itself is replaced before the script runs, so
whatever the script computes from the constant follows. A name it does not assign exactly once is refused.
"""
import ast
import json
import sys
import types
from pathlib import Path


def patched(source, name, constants):
    """The script compiled with the new values."""
    tree = ast.parse(source, name)
    for constant, value in constants.items():
        nodes = [n for n in tree.body if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == [constant]]
        if len(nodes) != 1:
            sys.exit(f"with_constants.py: {name} assigns {constant} {len(nodes)} times at the top level, not once")
        old = ast.literal_eval(nodes[0].value)
        new = tuple(value) if isinstance(old, tuple) else value
        nodes[0].value = ast.copy_location(ast.parse(repr(new), mode="eval").body, nodes[0].value)
        ast.fix_missing_locations(nodes[0])
        print(f"{constant} = {new!r} (no arquivo: {old!r})", flush=True)
    return compile(tree, name, "exec")


def main():
    """Read the constants and the script from the command line, and run it as if it were called directly."""
    if len(sys.argv) < 3:
        sys.exit("usage: with_constants.py '<json of constants>' <script.py> [arguments]")
    constants, script = json.loads(sys.argv[1]), Path(sys.argv[2]).resolve()
    code = patched(script.read_text(encoding="utf-8"), str(script), constants)
    sys.argv = [str(script), *sys.argv[3:]]
    sys.path[0] = str(script.parent)
    module = types.ModuleType("__main__")
    module.__file__ = str(script)
    sys.modules["__main__"] = module
    exec(code, vars(module))  # noqa: S102 -- running the author's own script is the point


if __name__ == "__main__":
    main()
