"""Compiles the thesis's TikZ figures on their own, to look at: images/<name>.tex -> out/tikz/<name>.pdf.

    tikz_previews.py --all
    tikz_previews.py lifPassoFlow gruposEscala

Each figure is compiled with the thesis's own preamble, so colours, fonts and macros are the real
ones, and cropped to its size. References read monografia.aux, so compile the thesis first to see
their numbers. Nothing inside the thesis folder is written.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from catalogue import IMAGES, MONO, TIKZ_OUT

NOT_A_FIGURE = {"bandLabels"}  # only defines the labels other figures use
# A switch the chapter defines before \input: bpttLif draws the backward pass when it is on.
WRAPPER = r"""\input{chapters/preamble.tex}
\usepackage{xr-hyper}
\externaldocument{monografia}
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{6pt}
\newif\ifbpttback\bpttbacktrue
\begin{document}
\begin{preview}\input{images/NAME.tex}\end{preview}
\end{document}
"""


def compile_one(name):
    """Compile one figure; return (name, None) or (name, the error)."""
    source = TIKZ_OUT / f"{name}.tex"
    source.write_text(WRAPPER.replace("NAME", name), encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={TIKZ_OUT}", str(source)],
                            cwd=MONO, capture_output=True, text=True, errors="replace", check=False)
    if result.returncode == 0:
        return name, None
    at = result.stdout.find("\n!")
    return name, result.stdout[at:at + 400].strip() if at >= 0 else result.stdout[-400:]


def main():
    """Compile the named figures, several at a time."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--all", action="store_true")
    arguments = parser.parse_args()
    known = sorted(p.stem for p in IMAGES.glob("*.tex") if p.stem not in NOT_A_FIGURE)
    names = known if arguments.all else arguments.names
    unknown = sorted(set(names) - set(known))
    if unknown or not names:
        sys.exit(f"not a TikZ figure of the thesis: {', '.join(unknown)}" if unknown else "name a figure, or --all")
    TIKZ_OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for done, (name, error) in enumerate(pool.map(compile_one, names), 1):
            failed += error is not None
            print(f"[{done}/{len(names)}] {name}: {'ok' if error is None else 'FALHOU' + chr(10) + error}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
