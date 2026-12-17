"""
Gera as duas figuras da secao 2.1.5.1 (``sec:dPenalizado``) do cap. 2.

``alfaBetaPlano.pdf``: como o par (alfa, beta) vira o ponto (G1, G2) do plano paraconsistente,
com G1 = alfa - beta e G2 = alfa + beta - 1 (eq:g1def, eq:g2reuse). O quadrado de (alfa, beta)
vira o losango cujos vertices sao Verdade, Falsidade, Ambiguidade e Indefinicao; as retas de alfa
constante e de beta constante viram diagonais. O extrator constante (alfa = beta = 1) cai em
Ambiguidade.

``dPenalizadoLambda.pdf``: o plano colorido por D_penalizado = D_{1,0} + lambda |G2|
(eq:dpenalizado) para tres pesos: lambda = 0 (e o proprio D_{1,0}), lambda = 2 - sqrt(2) (o
adotado, eq:lambdaPenalizado) e lambda = 1 (grande demais). Os numeros nos vertices e nos dois
pontos sao calculados aqui com a mesma formula; o ponto marcado e o exemplo 2 do texto
(alpha = 0,20, beta = 0,70), um valor ficticio, nao um resultado da tese.

Uso (de dentro de images/):
    ~/.venv/bin/python generate_dpenalizado_figures.py --out-dir .
"""

from __future__ import annotations

import argparse
import sys
import os

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)
thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_YELLOW = (240 / 255, 228 / 255, 66 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

LAMBDA_ADOPTED = 2.0 - np.sqrt(2.0)
DIAMOND = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
VERTEX = {"Verdade": (1, 0), "Ambiguidade": (0, 1), "Falsidade": (-1, 0), "Indefinição": (0, -1)}


def comma(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def to_plane(alpha: float, beta: float) -> tuple[float, float]:
    return alpha - beta, alpha + beta - 1.0


def d10(g1, g2):
    return np.hypot(1.0 - g1, g2)


def diamond_axes(ax, pad=(1.62, 1.32)):
    ax.set_xlim(-pad[0], pad[0])
    ax.set_ylim(-pad[1], pad[1])
    ax.set_aspect("equal")
    ax.axis("off")


def vertex_labels(ax, values=None, fs=9):
    spec = {"Verdade": ((1, 0), "left", "center", (0.08, 0)),
            "Falsidade": ((-1, 0), "right", "center", (-0.08, 0)),
            "Ambiguidade": ((0, 1), "center", "bottom", (0, 0.08)),
            "Indefinição": ((0, -1), "center", "top", (0, -0.08))}
    for name, ((x, y), ha, va, (dx, dy)) in spec.items():
        label = name if values is None else f"{name}\n{values[name]}"
        ax.text(x + dx, y + dy, label, ha=ha, va=va, fontsize=fs,
                style="italic" if values is None else "normal", linespacing=1.15)


def figure_alpha_beta(out_dir: str) -> None:
    fig, (sq, dm) = plt.subplots(1, 2, figsize=(8.2, 4.2),
                                 gridspec_kw={"width_ratios": [1.0, 1.15]})
    steps = (0.25, 0.5, 0.75)

    # (a) o quadrado de (alfa, beta)
    sq.add_patch(Polygon([[0, 0], [1, 0], [1, 1], [0, 1]], closed=True, fc="none", ec="black", lw=1.6))
    for a in steps:
        sq.plot([a, a], [0, 1], color=CB_BLUE, lw=1.1)
        sq.text(a, -0.04, comma(a, 2), color=CB_BLUE, ha="center", va="top", fontsize=9)
        sq.plot([0, 1], [a, a], color=CB_VERMILLION, lw=1.1)
        sq.text(-0.03, a, comma(a, 2), color=CB_VERMILLION, ha="right", va="center", fontsize=9)
    sq.text(0.5, -0.17, r"$\alpha$ (similaridade)", color=CB_BLUE, ha="center",
            va="top", fontsize=10)
    sq.text(-0.2, 0.5, r"$\beta$ (sobreposição)", color=CB_VERMILLION,
            ha="right", va="center", rotation=90, fontsize=10)
    for name, (g1, g2) in VERTEX.items():
        a, b = (g1 + g2 + 1) / 2, (g2 + 1 - g1) / 2           # inversa de G1 = a - b, G2 = a + b - 1
        sq.plot(a, b, "s", color="black", ms=4)
        ha = "left" if a == 1 else "right"
        sq.text(a + (0.04 if a == 1 else -0.04), b + (0.04 if b == 1 else -0.04), name,
                ha=ha, va="bottom" if b == 1 else "top", fontsize=9, style="italic")
    sq.plot(1, 1, "o", color="black", ms=8, zorder=5)
    sq.annotate("extrator constante\n$(\\alpha, \\beta) = (1, 1)$", (1, 1), (0.52, 0.86),
                fontsize=9, ha="center", va="center", arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.6))
    sq.set_xlim(-0.5, 1.38)
    sq.set_ylim(-0.3, 1.2)
    sq.set_aspect("equal")
    sq.axis("off")
    sq.set_title("(a) o par $(\\alpha, \\beta)$", fontsize=11)

    # (b) o plano paraconsistente (G1, G2)
    clip = Polygon(DIAMOND, closed=True, fc="none", ec="black", lw=1.6)
    dm.add_patch(clip)
    g = np.linspace(-1.2, 1.2, 3)
    for a in steps:                                           # alfa = a:  G2 = 2a - 1 - G1
        line, = dm.plot(g, 2 * a - 1 - g, color=CB_BLUE, lw=1.1)
        line.set_clip_path(clip)
        dm.text(a - 1 - 0.05, a + 0.03, f"$\\alpha = {comma(a, 2)}$", color=CB_BLUE, ha="right",
                va="bottom", fontsize=9)
    for b in steps:                                           # beta = b:  G2 = 2b - 1 + G1
        line, = dm.plot(g, 2 * b - 1 + g, color=CB_VERMILLION, lw=1.1)
        line.set_clip_path(clip)
        dm.text(1 - b + 0.05, b + 0.03, f"$\\beta = {comma(b, 2)}$", color=CB_VERMILLION, ha="left",
                va="bottom", fontsize=9)
    dm.axhline(0, color=CB_GREY, lw=0.6, zorder=0)
    dm.axvline(0, color=CB_GREY, lw=0.6, zorder=0)
    vertex_labels(dm)
    g1, g2 = to_plane(1.0, 1.0)
    dm.plot(g1, g2, "o", color="black", ms=8, zorder=5)
    dm.annotate("extrator constante\n$(G_1, G_2) = (0, 1)$", (g1, g2), (0.78, 0.86), fontsize=9,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.6))
    dm.text(0, -1.58, "$G_1 = \\alpha - \\beta$,  $G_2 = \\alpha + \\beta - 1$", ha="center", va="top",
            fontsize=10)
    diamond_axes(dm, pad=(1.62, 1.45))
    dm.set_title("(b) o ponto $(G_1, G_2)$ no plano paraconsistente", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "alfaBetaPlano.pdf"), bbox_inches="tight")
    plt.close(fig)


def label_spot(v: float, lam: float, avoid: tuple[float, float]) -> tuple[float, float]:
    # matplotlib's automatic label spots fall on the diamond's edge. On the line G2 = c the curve
    # D_pen = v passes at G1 = 1 - sqrt((v - lam|c|)^2 - c^2); take the point farthest from the edge
    # (smallest |G1| + |G2|) that keeps clear of the marked example.
    best = None
    for c in np.linspace(-0.6, 0.6, 241):
        r2 = (v - lam * abs(c)) ** 2 - c ** 2
        if r2 < 0:
            continue
        g1 = 1.0 - np.sqrt(r2)
        if np.hypot(g1 - avoid[0], c - avoid[1]) < 0.3:
            continue
        if best is None or abs(g1) + abs(c) < best[0]:
            best = (abs(g1) + abs(c), (g1, c))
    if best is None:
        raise SystemExit(f"no label spot for D_pen = {v} at lambda = {lam}")
    return best[1]


def figure_lambda(out_dir: str) -> None:
    # Exemplo 2 do texto (sec:dPenalizado): alpha = 0,20, beta = 0,70.
    alpha_example, beta_example = 0.20, 0.70
    g1_example, g2_example = to_plane(alpha_example, beta_example)
    cmap = LinearSegmentedColormap.from_list("bom_ruim", [CB_BLUE, CB_YELLOW, CB_VERMILLION])
    n = 500
    xs = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(xs, xs)
    base = d10(gx, gy)
    inside = np.abs(gx) + np.abs(gy) <= 1.0
    vmax = 2.5
    panels = ((0.0, "(a) $\\lambda = 0$: o próprio $D_{1,0}$"),
              (LAMBDA_ADOPTED, "(b) $\\lambda = 2 - \\sqrt{2} \\approx 0{,}586$ (adotado)"),
              (1.0, "(c) $\\lambda = 1$: grande demais"))
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 4.0), gridspec_kw={"wspace": 0.5})
    for ax, (lam, title) in zip(axes, panels):
        z = np.where(inside, base + lam * np.abs(gy), np.nan)
        im = ax.imshow(z, extent=(-1, 1, -1, 1), origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                       interpolation="bilinear")
        clip = Polygon(DIAMOND, closed=True, fc="none", ec="black", lw=1.6)
        ax.add_patch(clip)
        im.set_clip_path(clip)
        cs = ax.contour(xs, xs, z, levels=[0.5, 1.0, 1.5, 2.0], colors="white", linewidths=0.8)
        for c in cs.collections if hasattr(cs, "collections") else []:
            c.set_clip_path(clip)
        spots = [label_spot(v, lam, (g1_example, g2_example)) for v in (0.5, 1.0, 1.5)]
        ax.clabel(cs, levels=[0.5, 1.0, 1.5], fmt=lambda v: comma(v, 1), fontsize=7, inline=True, manual=spots)
        vals = {name: comma(float(d10(*xy) + lam * abs(xy[1])), 3)
                for name, xy in VERTEX.items()}
        vertex_labels(ax, vals, fs=9)
        # exemplo 2 e extrator constante (no vertice Ambiguidade)
        ax.plot(g1_example, g2_example, "o", color="white", mec="black", mew=1.2, ms=7, zorder=5)
        d_example = float(d10(g1_example, g2_example) + lam * abs(g2_example))
        ax.plot(0, 1, "o", color="black", ms=6, zorder=5)
        diamond_axes(ax, pad=(1.5, 1.55))
        # the example's value goes under the title: no free room for a callout beside the diamond
        ax.set_title(f"{title}\nexemplo 2 (círculo branco): {comma(d_example, 3)}", fontsize=10.5)
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.02, aspect=45)
    cbar.set_label(r"$D_{\mathrm{penalizado}} = D_{1,0} + \lambda\,|G_2|$ (azul: melhor; vermelho: pior)",
                   fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: comma(v, 1)))
    fig.savefig(os.path.join(out_dir, "dPenalizadoLambda.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    figure_alpha_beta(args.out_dir)
    figure_lambda(args.out_dir)
    print(f"alfaBetaPlano.pdf e dPenalizadoLambda.pdf em {args.out_dir} (com valores fictícios didáticos)")


if __name__ == "__main__":
    main()
