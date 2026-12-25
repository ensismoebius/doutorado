"""
Gera ``haarWaveletExamples.pdf`` (apendice ``sec:aplicaWavelet``, fig:haarWaveletExamples).

Um sinal de 16 amostras decomposto em quatro niveis com o par de Haar didatico: passa-baixas
h = {1/2, 1/2} (a media de cada par de amostras) e passa-altas g = {1/2, -1/2} (a semidiferenca).
(a) A transformada wavelet regular decompoe, a cada nivel, so a saida do passa-baixas; os
coeficientes do passa-altas passam inalterados para o nivel seguinte (em cinza).
(b) A transformada wavelet-packet decompoe as duas saidas. Os filhos de cada no ficam na ordem de
frequencia: os de um no que veio do passa-altas aparecem invertidos (g antes de h), o que da a
sequencia h g g h por nivel.

Com --tables-dir, escreve tambem as tres tabelas do cap. 2 com os mesmos valores:
``regularWaveletExample.tex`` (tab:regularWaveletExample, a transformada regular) e
``packetWaveletExample.tex`` (tab:packetWaveletExampleLF e tab:packetWaveletExampleHF, as metades
da wavelet-packet que descendem da saida do passa-baixas e da do passa-altas do nivel 1).

Os valores sao fracoes exatas, escritas com virgula decimal e sem arredondamento.

Uso (de dentro de images/):
    ~/.venv/bin/python generate_haar_wavelet_figure.py --out-dir . --tables-dir ../tables
"""

from __future__ import annotations

import argparse
import sys
import os
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)
thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

SIGNAL = [32, 10, 20, 38, 37, 28, 38, 34, 18, 24, 24, 9, 23, 24, 28, 34]
LEVELS = 4


def tint(color, amount):
    return tuple(1.0 - amount * (1.0 - c) for c in color)


def fmt(x: Fraction) -> str:
    if x.denominator == 1:
        s = str(x.numerator)
    else:
        s = f"{float(x):.4f}".rstrip("0")
        assert Fraction(s) == x, f"{x} needs more than 4 decimals"
    return s.replace(".", ",").replace("-", "\u2212")


def split(node):
    lo = [Fraction(node[i] + node[i + 1], 2) for i in range(0, len(node), 2)]
    hi = [Fraction(node[i] - node[i + 1], 2) for i in range(0, len(node), 2)]
    return lo, hi


def packet():
    """Por nivel, a lista de nos (valores, rotulo 'h'/'g'), em ordem de frequencia."""
    levels = []
    nodes = [([Fraction(v) for v in SIGNAL], False)]           # (valores, veio do passa-altas)
    for _ in range(LEVELS):
        row, nxt = [], []
        for values, flipped in nodes:
            lo, hi = split(values)
            children = [(lo, "h"), (hi, "g")]
            if flipped:
                children.reverse()
            for k, (v, lab) in enumerate(children):
                row.append((v, lab))
                nxt.append((v, k == 1))
        levels.append(row)
        nodes = nxt
    return levels


def regular():
    """Por nivel, a lista de nos (valores, rotulo 'h'/'g'/'' para o que so foi copiado)."""
    levels = []
    approx = [Fraction(v) for v in SIGNAL]
    kept = []
    for _ in range(LEVELS):
        lo, hi = split(approx)
        kept = [(hi, "g")] + [(v, "") for v, _ in kept]
        levels.append([(lo, "h")] + kept)
        approx = lo
    return levels


def check(pk, rg):
    flat = lambda row: [x for v, _ in row for x in v]  # noqa: E731
    assert [lab for _, lab in pk[3]] == list("hgghhgghhgghhggh")
    assert [lab for _, lab in pk[1]] == list("hggh")
    assert flat(pk[0]) == [21, 29, Fraction(65, 2), 36, 21, Fraction(33, 2), Fraction(47, 2), 31,
                           11, -9, Fraction(9, 2), 2, -3, Fraction(15, 2), Fraction(-1, 2), -3]
    assert [fmt(x) for x in flat(pk[3])] == [
        "26,3125", "3,3125", "\u22120,1875", "\u22124,4375", "0,9375", "\u22122,0625",
        "\u22121,0625", "\u22121,8125", "1,8125", "3,8125", "3,8125", "0,5625", "0,4375",
        "\u22121,5625", "0,9375", "1,1875"]
    assert fmt(flat(pk[2])[0]) == "29,625"
    assert [fmt(x) for x in flat(rg[3])][:4] == ["26,3125", "3,3125", "\u22124,625", "\u22124,25"]
    assert flat(rg[3])[8:] == flat(pk[0])[8:], "the level-1 detail is carried down unchanged"
    for row in pk + rg:
        assert len(flat(row)) == len(SIGNAL)


def draw_panel(ax, title, levels, carried_grey):
    w, h = 1.3, 0.62
    n = len(SIGNAL)
    rows = [("sinal", [([Fraction(v) for v in SIGNAL], "s")])] + \
           [(f"nível {k + 1}", lv) for k, lv in enumerate(levels)]
    ax.text(n * w / 2, 0.9, title, ha="center", va="bottom", fontsize=13.5, fontweight="bold")
    for r, (name, row) in enumerate(rows):
        y = -r * (h + 0.42)
        ax.text(-0.2, y + h / 2, name, ha="right", va="center", fontsize=12)
        x = 0.0
        for values, lab in row:
            fill = {"s": "white", "h": tint(CB_BLUE, 0.35), "g": tint(CB_ORANGE, 0.45),
                    "": tint(CB_GREY, 0.25) if carried_grey else "white"}[lab]
            for v in values:
                ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="black", lw=0.5))
                ax.text(x + w / 2, y + h / 2, fmt(v), ha="center", va="center", fontsize=10.5)
                x += w
            width = len(values) * w
            ax.add_patch(Rectangle((x - width, y), width, h, fc="none", ec="black", lw=1.4))
            if lab in ("h", "g"):
                ax.text(x - width / 2, y + h + 0.05, lab, ha="center", va="bottom", fontsize=11,
                        style="italic", color=CB_BLUE if lab == "h" else (0.6, 0.35, 0.0))
    ax.set_xlim(-1.6, n * w + 0.2)
    bottom = -LEVELS * (h + 0.42) - 0.1
    ax.set_ylim(bottom, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")


def figure(out_dir: str) -> None:
    pk, rg = packet(), regular()
    check(pk, rg)
    fig, (a, b) = plt.subplots(2, 1, figsize=(15.5, 8.6))
    draw_panel(a, "(a) transformada wavelet regular", rg, carried_grey=True)
    draw_panel(b, "(b) transformada wavelet-packet", pk, carried_grey=False)
    handles = [Rectangle((0, 0), 1, 1, fc=tint(CB_BLUE, 0.35), ec="black", lw=0.5),
               Rectangle((0, 0), 1, 1, fc=tint(CB_ORANGE, 0.45), ec="black", lw=0.5),
               Rectangle((0, 0), 1, 1, fc=tint(CB_GREY, 0.25), ec="black", lw=0.5)]
    fig.legend(handles, ["$h$: saída do passa-baixas {1/2, 1/2} (média do par)",
                         "$g$: saída do passa-altas {1/2, \u22121/2} (semidiferença do par)",
                         "coeficiente copiado do nível anterior, sem nova decomposição"],
               loc="lower center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out_dir, "haarWaveletExamples.pdf"), bbox_inches="tight")
    plt.close(fig)


TABLE_HEAD = "% GENERATED by images/generate_haar_wavelet_figure.py; do not edit.\n"


def _cell(color: str, text: str, align: str, bar: bool, bold: bool = False) -> str:
    body = f"\\textbf{{{text}}}" if bold else text
    return f"\\mc{{1}}{{>{{\\columncolor{{{color}}}}}{align}{'|' if bar else ''}}}{{{body}}}"


def _tex(x: Fraction) -> str:
    return fmt(x).replace("\u2212", "-")


def _row(label, cells, align="c"):
    return " & ".join([_cell("tcA", label, align, True)] + cells) + "\\\\"


def _preamble():
    return ["\t\\newcommand{\\mc}[3]{\\multicolumn{#1}{#2}{#3}}",
            "\t\\colorlet{tcA}{tableSignalLabelColor}",
            "\t\\colorlet{tcC}{tableApproxBandColor}",
            "\t\\colorlet{tcD}{tableDetailBandColor}",
            "\t\\colorlet{tcB}{tableSignalValuesColor}"]


def regular_table(rg) -> str:
    n = len(SIGNAL)
    lines = [TABLE_HEAD + "\\begin{table}[h]", "\t\\fontsize{9}{\\baselineskip} \\selectfont"]
    lines += _preamble() + ["\t\\setlength{\\tabcolsep}{3.5pt}", "\t\\begin{center}",
        "\t\t\\caption[Exemplo numérico da transformação \\textit{wavelet}]{Exemplo numérico da "
        "transformação \\textit{wavelet} aplicada a um vetor. Exemplo completo no "
        "\\autoref{sec:aplicaWavelet}.}",
        "\t\t\\begin{tabular}{c|" + "c" * n + "}"]
    lines.append("\t\t\t" + _row("Sinal", [_cell("tcB", str(v), "c", False, bold=True)
                                            for v in SIGNAL]) + "\n\t\t\t\\hline")
    for k, level in enumerate(rg):
        cells = []
        for values, lab in level:
            color = "tcC" if lab == "h" else "tcD"
            cells += [_cell(color, _tex(v), "c", False) for v in values]
        lines.append("\t\t\t" + _row(f"Nível {k + 1:02d}", cells) +
                     ("\n\t\t\t\\hline" if k < len(rg) - 1 else ""))
    lines += ["\t\t\\end{tabular}", "\t\t\\label{tab:regularWaveletExample}",
              "\t\t\\fontsize{12}{\\baselineskip} \\selectfont",
              "\t\t\\\\Fonte: Elaborado pelo autor, 2026 (\\texttt{images/generate\\_haar\\_wavelet\\_figure.py}).", "\t\\end{center}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def packet_half(pk, half: int, label: str, which: str) -> str:
    lo, hi = half * 8, half * 8 + 8
    lines = ["\\begin{table}[ht]"] + _preamble() + ["\t\\begin{center}",
        f"\t\t\\caption[Exemplo numérico de \\textit{{wavelet-packet}} - porção das {which} "
        f"frequências]{{Exemplo numérico de \\textit{{wavelet-packet}} Haar aplicada ao vetor da "
        f"Tabela \\ref{{tab:regularWaveletExample}} (porção das {which} frequências: a saída do "
        f"{'passa-baixa' if half == 0 else 'passa-alta'} do nível 1 e tudo o que dela deriva). "
        f"Exemplo completo no \\autoref{{sec:aplicaWavelet}}.}}",
        "\t\t\\begin{tabular}{c|cccccccc|}"]
    for k, level in enumerate(pk):
        cells, pos = [], 0
        for values, lab in level:
            for j, v in enumerate(values):
                if lo <= pos < hi:
                    end = j == len(values) - 1
                    cells.append(_cell("tcC" if lab == "h" else "tcD", _tex(v), "c", end))
                pos += 1
        assert len(cells) == 8
        lines.append("\t\t\t" + _row(f"Nível {k + 1:02d}", cells) +
                     ("\n\t\t\t\\hline" if k < len(pk) - 1 else ""))
    lines += ["\t\t\\end{tabular}", f"\t\t\\label{{{label}}}",
              "\t\t\\\\Fonte: Elaborado pelo autor, 2026 (\\texttt{images/generate\\_haar\\_wavelet\\_figure.py}).", "\t\\end{center}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def write_tables(tables_dir: str, pk, rg) -> None:
    with open(os.path.join(tables_dir, "regularWaveletExample.tex"), "w", encoding="utf-8") as fh:
        fh.write(regular_table(rg))
    with open(os.path.join(tables_dir, "packetWaveletExample.tex"), "w", encoding="utf-8") as fh:
        fh.write(TABLE_HEAD + packet_half(pk, 0, "tab:packetWaveletExampleLF", "baixas") + "\n"
                 + packet_half(pk, 1, "tab:packetWaveletExampleHF", "altas"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tables-dir", help="also write the ch. 2 tables here")
    args = parser.parse_args()
    figure(args.out_dir)
    if args.tables_dir:
        pk, rg = packet(), regular()
        check(pk, rg)
        write_tables(args.tables_dir, pk, rg)


if __name__ == "__main__":
    main()
