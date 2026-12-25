"""Summarises a LaTeX log: pages, undefined references and citations, and text past the margin.

    latex_report.py <file.log>

Exits 1 when a reference or a citation is undefined (the PDF prints "??" there), 0 otherwise.
"""
import re
import sys
from pathlib import Path

OVERFULL_PT = 5.0  # smaller overflows are not visible on paper


def report(text):
    """Return (lines to print, number of undefined references and citations)."""
    joined = re.sub(r"(?<=.{79})\n", "", text)  # LaTeX breaks its log lines at 79 characters
    undefined = sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)'[^\n]*undefined", joined)))
    pages = re.search(r"Output written on .*?\((\d+) pages?", joined, re.S)
    wide = [(float(points), where) for points, where in
            re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)([^\n]*)", joined) if float(points) > OVERFULL_PT]
    lines = [f"páginas: {pages.group(1) if pages else 'o log não diz'}",
             f"referências ou citações sem destino: {len(undefined)}" + "".join(f"\n   {u}" for u in undefined),
             f"linhas que passam da margem em mais de {OVERFULL_PT:g} pt: {len(wide)}"]
    lines += [f"   {points:.1f} pt{where}" for points, where in sorted(wide, reverse=True)[:10]]
    return lines, len(undefined)


def main():
    """Read the log named on the command line."""
    if len(sys.argv) != 2:
        sys.exit("usage: latex_report.py <file.log>")
    lines, undefined = report(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))
    print("\n".join(lines))
    sys.exit(1 if undefined else 0)


if __name__ == "__main__":
    main()
