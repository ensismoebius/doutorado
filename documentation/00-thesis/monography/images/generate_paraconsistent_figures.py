"""
Gera as tres figuras da secao ``sec:analiseParaconsistente`` do cap. 2.

``calculoAlpha.pdf``: as amplitudes de cada classe (maior menos menor valor de cada posicao) e a
maior amplitude media, com valores inteiros sem normalizacao (fig:calculoalpha).
``betaCalculation.pdf``: o fluxo do calculo de beta (fig:betacalculation): os vetores, os maiores e
menores de cada coluna, a comparacao do vetor 1 de C_1 com as faixas [menor, maior] de C_2 e de C_3,
a soma R sobre todos os vetores, F = N(N-1)XT e beta = R/F.
``paraconsistentPlane.pdf``: o plano paraconsistente com o ponto (G1, G2) do exemplo numerico da
secao, alpha = 0,92 e beta = 0,075 (fig:paraconsistentplane).

Todos os numeros desenhados sao calculados aqui e conferidos por assert antes do desenho.

Uso (de dentro de images/):
    ~/.venv/bin/python generate_paraconsistent_figures.py --out-dir .
"""

from __future__ import annotations

import argparse
import sys
import itertools
import os
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)
thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_GREEN = (0 / 255, 158 / 255, 115 / 255)
CB_YELLOW = (240 / 255, 228 / 255, 66 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)


def tint(color, amount):
    return tuple(1.0 - amount * (1.0 - c) for c in color)


# Tres classes, tres vetores de quatro caracteristicas cada (valores inteiros, sem normalizacao).
CLASSES = {
    "C_1": np.array([[-4, -9, -7, -2], [2, -4, 9, -1], [-10, -3, 5, 1]]),
    "C_2": np.array([[-5, 0, 7, 10], [-3, 0, 6, 3], [2, 8, 3, 4]]),
    "C_3": np.array([[5, 6, -2, 4], [9, -8, -3, 5], [-7, 5, 3, -2]]),
}
N_CLASSES = len(CLASSES)
X_VECTORS, T_FEATURES = CLASSES["C_1"].shape

# Exemplo numerico do texto, logo depois da figura do plano.
ALPHA_TEXT, BETA_TEXT = 0.92, 0.075


def comma(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "\u2212")


def num(v: int) -> str:
    return str(int(v)).replace("-", "\u2212")


def cell_row(ax, x0, y, values, fills=None, edges=None, w=1.0, h=0.8, fs=10, bold=False):
    for i, v in enumerate(values):
        fc = "white" if fills is None else fills[i]
        ec = "black" if edges is None else edges[i]
        ax.add_patch(Rectangle((x0 + i * w, y), w, h, fc=fc, ec=ec, lw=0.8))
        ax.text(x0 + i * w + w / 2, y + h / 2, v if isinstance(v, str) else num(v), ha="center",
                va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def stats():
    out = {}
    for name, vecs in CLASSES.items():
        hi, lo = vecs.max(axis=0), vecs.min(axis=0)
        amp = hi - lo
        out[name] = {"hi": hi, "lo": lo, "amp": amp, "mean": Fraction(int(amp.sum()), amp.size)}
    return out


def overlaps():
    """hits[(i, j)]: matriz X x T, 1 onde o valor de i esta em [menor, maior] de j (inclusive)."""
    s = stats()
    hits = {}
    for i, j in itertools.permutations(CLASSES, 2):
        hits[(i, j)] = (CLASSES[i] >= s[j]["lo"]) & (CLASSES[i] <= s[j]["hi"])
    return hits


def check_numbers():
    s = stats()
    assert [list(s[c]["amp"]) for c in CLASSES] == [[12, 6, 16, 3], [7, 8, 4, 7], [16, 14, 6, 7]]
    assert [s[c]["mean"] for c in CLASSES] == [Fraction(37, 4), Fraction(13, 2), Fraction(43, 4)]
    assert max(CLASSES, key=lambda c: s[c]["mean"]) == "C_3"
    hits = overlaps()
    r = sum(int(h.sum()) for h in hits.values())
    f = N_CLASSES * (N_CLASSES - 1) * X_VECTORS * T_FEATURES
    assert sum(h.size for h in hits.values()) == f == 72, "one cell per possible overlap"
    assert [int(hits[k].sum()) for k in hits] == [3, 7, 6, 8, 6, 5] and r == 35
    assert comma(r / f, 4) == "0,4861"
    g1, g2 = ALPHA_TEXT - BETA_TEXT, ALPHA_TEXT + BETA_TEXT - 1.0
    assert comma(g1, 3) == "0,845" and comma(g2, 3) == "\u22120,005"
    return r, f


def figure_alpha(out_dir: str) -> None:
    s = stats()
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    gap, w = 5.6, 1.0
    rows = {"v1": 6.6, "v2": 5.7, "v3": 4.8, "hi": 3.4, "lo": 2.5, "amp": 1.1}
    labels = {"v1": "vetor 1", "v2": "vetor 2", "v3": "vetor 3", "hi": "maiores",
              "lo": "menores", "amp": "amplitudes"}
    for key, y in rows.items():
        ax.text(-0.25, y + 0.4, labels[key], ha="right", va="center", fontsize=10)
    best = max(CLASSES, key=lambda c: s[c]["mean"])
    for k, (name, vecs) in enumerate(CLASSES.items()):
        x0 = k * gap
        ax.text(x0 + 2 * w, 7.75, f"classe ${name}$", ha="center", va="center", fontsize=11,
                fontweight="bold")
        for r, key in enumerate(("v1", "v2", "v3")):
            fills = []
            for t in range(T_FEATURES):
                v = vecs[r, t]
                fills.append(tint(CB_BLUE, 0.35) if v == s[name]["hi"][t]
                             else tint(CB_VERMILLION, 0.35) if v == s[name]["lo"][t] else "white")
            cell_row(ax, x0, rows[key], vecs[r], fills)
        cell_row(ax, x0, rows["hi"], s[name]["hi"], [tint(CB_BLUE, 0.35)] * T_FEATURES)
        cell_row(ax, x0, rows["lo"], s[name]["lo"], [tint(CB_VERMILLION, 0.35)] * T_FEATURES)
        ax.text(x0 + 2 * w, 2.15, "\u2212", ha="center", va="center", fontsize=12)
        ax.plot([x0, x0 + 4 * w], [2.05, 2.05], color="black", lw=1.0)
        cell_row(ax, x0, rows["amp"], s[name]["amp"], [tint(CB_ORANGE, 0.45)] * T_FEATURES,
                 bold=True)
        mean = s[name]["mean"]
        is_best = name == best
        ax.add_patch(FancyBboxPatch((x0 + 0.35, -0.55), 3.3, 0.85, boxstyle="round,pad=0.05",
                                    fc=tint(CB_YELLOW, 0.6) if is_best else "white",
                                    ec="black", lw=1.6 if is_best else 0.8))
        ax.text(x0 + 2 * w, -0.12, f"média: {comma(float(mean), 2)}", ha="center", va="center",
                fontsize=11, fontweight="bold" if is_best else "normal")
    ax.text(N_CLASSES * gap / 2 - 0.8, -1.25,
            f"maior amplitude média: {comma(float(s[best]['mean']), 2)}, da classe ${best}$",
            ha="center", va="center", fontsize=11)
    for color, text, x in ((CB_BLUE, "maior valor da coluna", 0.0),
                           (CB_VERMILLION, "menor valor da coluna", 6.0)):
        ax.add_patch(Rectangle((x, -2.25), 0.6, 0.45, fc=tint(color, 0.35), ec="black", lw=0.8))
        ax.text(x + 0.8, -2.03, text, ha="left", va="center", fontsize=9.5)
    ax.set_xlim(-2.0, N_CLASSES * gap - 1.2)
    ax.set_ylim(-2.5, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(out_dir, "calculoAlpha.pdf"), bbox_inches="tight")
    plt.close(fig)


def figure_beta(out_dir: str, r: int, f: int) -> None:
    """O fluxo da figura original: vetores, maiores e menores, a comparacao de um vetor, R, F e beta."""
    s = stats()
    hits = overlaps()
    names = list(CLASSES)
    probe_class, probe_row = names[0], 0
    probe = CLASSES[probe_class][probe_row]
    probe_hits = {o: hits[(probe_class, o)][probe_row] for o in names[1:]}
    assert [int(v.sum()) for v in probe_hits.values()] == [1, 2]
    w, gap = 1.0, 1.7
    col_x = {name: k * (T_FEATURES * w + gap) for k, name in enumerate(names)}
    right = col_x[names[-1]] + T_FEATURES * w
    mid = right / 2
    fig, ax = plt.subplots(figsize=(8.4, 11.0))

    # 1. os vetores de cada classe
    ax.add_patch(Rectangle((-0.5, 13.05), right + 1.0, 3.75, fc="none", ec="black", lw=1.2))
    for name in names:
        x0 = col_x[name]
        ax.text(x0 + 2 * w, 16.3, f"vetores de ${name}$", ha="center", va="center", fontsize=11,
                fontweight="bold")
        for r_i, y in enumerate((15.15, 14.25, 13.35)):
            cell_row(ax, x0, y, CLASSES[name][r_i])
        for t in range(T_FEATURES):
            ax.annotate("", (x0 + t * w + 0.5, 12.15), (x0 + t * w + 0.5, 13.05),
                        arrowprops=dict(arrowstyle="->", lw=0.7, ls="--", color=CB_GREY))

    # 2. selecao do maior e do menor de cada coluna
    ax.add_patch(FancyBboxPatch((-0.3, 11.45), right + 0.6, 0.65, boxstyle="round,pad=0.05",
                                fc="white", ec="black", lw=0.8, ls="--"))
    ax.text(mid, 11.77, "seleção do maior e do menor valor de cada coluna, em cada classe",
            ha="center", va="center", fontsize=10)
    ax.text(-0.25, 10.65, "maiores", ha="right", va="center", fontsize=10, color=CB_BLUE)
    ax.text(-0.25, 9.75, "menores", ha="right", va="center", fontsize=10, color=CB_VERMILLION)
    for name in names:
        x0 = col_x[name]
        cell_row(ax, x0, 10.25, s[name]["hi"], [tint(CB_BLUE, 0.35)] * T_FEATURES)
        cell_row(ax, x0, 9.35, s[name]["lo"], [tint(CB_VERMILLION, 0.35)] * T_FEATURES)

    # 3. calcular R: o vetor 1 de C_1 contra as faixas das outras classes
    ax.add_patch(FancyBboxPatch((-0.6, 1.45), right + 4.2, 7.25, boxstyle="round,pad=0.1",
                                fc=tint(CB_GREY, 0.18), ec="black", lw=1.2))
    ax.text(mid + 0.6, 8.25, "calcular $R$: cada valor de cada vetor contra a faixa", ha="center",
            va="center", fontsize=11, fontweight="bold")
    ax.text(mid + 0.6, 7.75, "[menor, maior] da mesma posição nas outras classes", ha="center",
            va="center", fontsize=11, fontweight="bold")
    px = col_x[probe_class]
    ax.text(px + 2 * w, 6.5, f"vetor 1 de ${probe_class}$", ha="center", va="center",
            fontsize=10)
    cell_row(ax, px, 5.55, probe, ["white"] * T_FEATURES)
    for other in names[1:]:
        x0 = col_x[other]
        ax.text(x0 + 2 * w, 6.95, f"faixa de ${other}$", ha="center", va="center", fontsize=10)
        cell_row(ax, x0, 6.1, s[other]["hi"], [tint(CB_BLUE, 0.35)] * T_FEATURES, h=0.7)
        m = probe_hits[other]
        cell_row(ax, x0, 5.25, probe, [tint(CB_GREEN, 0.55) if m[t] else "white"
                                       for t in range(T_FEATURES)], h=0.7, bold=True)
        cell_row(ax, x0, 4.4, s[other]["lo"], [tint(CB_VERMILLION, 0.35)] * T_FEATURES, h=0.7)
        ax.text(x0 + 2 * w, 3.95, f"{int(m.sum())} de {T_FEATURES} na faixa", ha="center",
                va="center", fontsize=10, color=CB_GREEN, fontweight="bold")
    ax.annotate("", (col_x[names[1]] - 0.08, 5.6), (px + T_FEATURES * w + 0.08, 5.95),
                arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.text(right + 0.15, 6.45, "maior", ha="left", va="center", fontsize=9.5, color=CB_BLUE)
    ax.text(right + 0.15, 5.6, f"vetor 1 de ${probe_class}$", ha="left", va="center",
            fontsize=9.5, color=CB_GREEN)
    ax.text(right + 0.15, 4.75, "menor", ha="left", va="center", fontsize=9.5,
            color=CB_VERMILLION)
    total_probe = sum(int(v.sum()) for v in probe_hits.values())
    ax.text(mid + 0.6, 3.2, f"$R$ = $R$ + 1 quando menor \u2264 valor \u2264 maior:"
            f"  vetor 1 de ${probe_class}$ soma {total_probe}", ha="center", va="center",
            fontsize=10.5)
    ax.text(mid + 0.6, 2.45, f"repetindo para os {X_VECTORS} vetores de cada uma das "
            f"{N_CLASSES} classes:", ha="center", va="center", fontsize=10.5)
    ax.text(mid + 0.6, 1.9, f"$R$ = {r}", ha="center", va="center", fontsize=11.5,
            fontweight="bold")

    # 4. F e beta
    ax.annotate("", (mid + 0.6, 0.95), (mid + 0.6, 1.35), arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.add_patch(FancyBboxPatch((mid - 4.2, -0.85), 9.6, 1.7, boxstyle="round,pad=0.1",
                                fc=tint(CB_YELLOW, 0.6), ec="black", lw=1.2))
    ax.text(mid + 0.6, 0.45, f"$F$ = $N(N-1)XT$ = {N_CLASSES} \u00d7 {N_CLASSES - 1} \u00d7 "
            f"{X_VECTORS} \u00d7 {T_FEATURES} = {f}", ha="center", va="center", fontsize=11)
    ax.text(mid + 0.6, -0.35, f"$\\beta$ = $R/F$ = {r}/{f} \u2248 {comma(r / f, 4)}",
            ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.set_xlim(-1.9, right + 3.9)
    ax.set_ylim(-1.1, 17.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(out_dir, "betaCalculation.pdf"), bbox_inches="tight")
    plt.close(fig)


def figure_plane(out_dir: str) -> None:
    g1, g2 = ALPHA_TEXT - BETA_TEXT, ALPHA_TEXT + BETA_TEXT - 1.0
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.add_patch(Polygon([[1, 0], [0, 1], [-1, 0], [0, -1]], closed=True, fc="none", ec="black",
                         lw=1.6))
    ax.annotate("", (1.32, 0), (-1.32, 0), arrowprops=dict(arrowstyle="->", color=CB_GREY, lw=0.8))
    ax.annotate("", (0, 1.3), (0, -1.3), arrowprops=dict(arrowstyle="->", color=CB_GREY, lw=0.8))
    ax.text(1.36, -0.02, "$G_1$", ha="left", va="center", fontsize=12)
    ax.text(0.04, 1.32, "$G_2$", ha="left", va="bottom", fontsize=12)
    spec = (("Verdade", (1, 0), "(1, 0)", "left", "bottom", (0.06, 0.06)),
            ("Falsidade", (-1, 0), "(\u22121, 0)", "right", "bottom", (-0.06, 0.06)),
            ("Ambiguidade", (0, 1), "(0, 1)", "right", "bottom", (-0.07, 0.03)),
            ("Indefinição", (0, -1), "(0, \u22121)", "right", "top", (-0.07, -0.03)))
    for name, (x, y), coords, ha, va, (dx, dy) in spec:
        ax.plot(x, y, "s", color="black", ms=4)
        ax.text(x + dx, y + dy, f"{name}\n{coords}", ha=ha, va=va, fontsize=10, style="italic",
                linespacing=1.15)
    ax.plot(g1, g2, "o", color=CB_VERMILLION, mec="black", ms=7, zorder=5)
    ax.annotate(f"$P$: $G_1$ = {comma(g1, 3)}, $G_2$ = {comma(g2, 3)}", (g1, g2), (1.12, -0.85),
                fontsize=9.5, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.6))
    ax.set_xlim(-1.75, 1.9)
    ax.set_ylim(-1.35, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(out_dir, "paraconsistentPlane.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    r, f = check_numbers()
    figure_alpha(args.out_dir)
    figure_beta(args.out_dir, r, f)
    figure_plane(args.out_dir)


if __name__ == "__main__":
    main()
