"""
Gera ``sparsity.pdf``: a codificacao por taxa em tres neuronios de entrada (cap. 2).

Cada neuronio recebe um valor v entre 0 e 1 (0,05, 0,25 e 0,50). Em cada um dos T = 20 passos de
tempo, ele emite um pulso com probabilidade v (um sorteio de Bernoulli por passo, a codificacao
``poisson`` da tese). Em 20 passos espera-se 20 v pulsos: 1, 5 e 10.

A semente (SEED) foi escolhida, por busca nas sementes 0, 1, 2, ..., como a primeira cujo sorteio
da exatamente as contagens esperadas, para que a coluna da direita devolva o valor de entrada; o
script recusa outra contagem. O texto da tese diz que, em outra execucao, a contagem varia em torno
do valor esperado.

Linhas: o valor a esquerda; no meio, um traco azul por pulso (1) e um ponto cinza por zero; a
direita, contagem / 20.

Uso:
    python3 generate_sparsity_figure.py --out-dir .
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

# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

V = np.array([0.05, 0.25, 0.50])
T = 20
SEED = 129
EXPECTED = [1, 5, 10]


def comma(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if [round(T * v) for v in V] != EXPECTED:
        raise SystemExit("EXPECTED must be T * V")
    spikes = np.random.default_rng(SEED).random((len(V), T)) < V[:, None]
    counts = spikes.sum(axis=1).tolist()
    if counts != EXPECTED:
        raise SystemExit(f"seed {SEED} gives counts {counts}, not {EXPECTED}: pick the seed again")

    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    rows = len(V)
    for r, (v, train) in enumerate(zip(V, spikes)):
        y = rows - 1 - r
        steps = np.arange(1, T + 1)
        ax.plot(steps[~train], np.full((~train).sum(), y), linestyle="none", marker="o",
                markersize=2.4, color=CB_GREY, alpha=0.6)
        ax.vlines(steps[train], y - 0.32, y + 0.32, color=CB_BLUE, linewidth=2.6)
        ax.text(-2.6, y, f"v = {comma(v, 2)}", ha="right", va="center", fontsize=8)
        ax.annotate("", xy=(0.2, y), xytext=(-2.2, y),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=0.8))
        ax.text(T + 1.4, y, f"{counts[r]} / {T} = {comma(counts[r] / T, 2)}",
                ha="left", va="center", fontsize=8)
    headers = [
        ax.text(-2.6, rows - 0.35, "valor", ha="right", va="bottom", fontsize=8, weight="bold"),
        ax.text((T + 1) / 2, rows - 0.35, "pulsos", ha="center", va="bottom", fontsize=8,
                weight="bold"),
        ax.text(T + 1.4, rows - 0.35, "contagem / passos", ha="left", va="bottom", fontsize=8,
                weight="bold"),
    ]
    ax.set_xlim(-7.5, T + 6.5)
    ax.set_ylim(-0.6, rows - 0.1)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_bounds(1, T)
    ax.set_xlabel("passo de tempo", fontsize=7.5)
    ax.tick_params(labelsize=7)

    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise SystemExit(f"labels overlap: {ax.texts[i].get_text()!r} / {ax.texts[j].get_text()!r}")
    del headers
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "sparsity.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    print(f"wrote {path}: counts {counts}, total {sum(counts)} of {spikes.size}")


if __name__ == "__main__":
    main()
