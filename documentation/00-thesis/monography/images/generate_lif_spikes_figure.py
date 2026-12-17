"""
Gera ``neuronSpikes.pdf``: um neuronio LIF simulado recebendo uma corrente ruidosa.

O neuronio segue a equacao da membrana passiva do capitulo 2 (eq:memLinear),

    R C dV/dt = R I(t) - V(t),

integrada pelo metodo de Euler com passo de 0,1 ms. Quando V atinge o limiar, o neuronio emite
um pulso e V volta a zero. O modelo LIF nao produz a forma do potencial de acao: o pulso e um
evento, desenhado como um traco vertical sobre V.

A corrente e nula ate 50 ms e depois vale uma media constante, levemente acima da que leva V ao
limiar (R I = 1,15 V_lim), mais um ruido de Ornstein-Uhlenbeck (constante de tempo 2 ms). Por
isso o primeiro pulso so aparece depois que a membrana acumula carga.

Paineis: (a) a corrente de entrada; (b) o potencial de membrana, com o limiar; (c) o trem de
pulsos, os instantes t_1, t_2, ..., t_n.

Uso:
    python3 generate_lif_spikes_figure.py --out-dir images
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
from matplotlib.ticker import FuncFormatter  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

DT_MS = 0.1
DURATION_MS = 400.0
TAU_MS = 10.0          # R C
V_TH = 1.0
ONSET_MS = 50.0
DRIVE = 1.15           # R I medio, em unidades do limiar
NOISE_SD = 0.5         # desvio-padrao do ruido de R I
NOISE_TAU_MS = 2.0
SEED = 9


def simulate():
    rng = np.random.default_rng(SEED)
    t = np.arange(0.0, DURATION_MS, DT_MS)
    noise = np.zeros_like(t)
    a = np.exp(-DT_MS / NOISE_TAU_MS)
    for i in range(1, len(t)):
        noise[i] = a * noise[i - 1] + NOISE_SD * np.sqrt(1 - a * a) * rng.standard_normal()
    ri = np.where(t >= ONSET_MS, DRIVE + noise, 0.0)
    v = np.zeros_like(t)
    spikes = []
    for i in range(1, len(t)):
        v[i] = v[i - 1] + DT_MS / TAU_MS * (ri[i - 1] - v[i - 1])
        if v[i] >= V_TH:
            spikes.append(t[i])
            v[i] = 0.0
    return t, ri, v, np.array(spikes)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t, ri, v, spikes = simulate()
    if len(spikes) < 3:
        raise SystemExit(f"only {len(spikes)} spikes; the figure needs a spike train")

    fig, axes = plt.subplots(3, 1, figsize=(6.3, 4.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.4, 0.55], "hspace": 0.35})

    ax = axes[0]
    ax.plot(t, ri, color=CB_ORANGE, linewidth=0.7)
    ax.set_ylabel("R·I(t)\n(× limiar)", fontsize=7.5)
    ax.set_title("(a) corrente de entrada: nula até 50 ms, depois média 1,15 mais ruído",
                 fontsize=8)

    ax = axes[1]
    ax.plot(t, v, color=CB_BLUE, linewidth=0.9)
    ax.vlines(spikes, V_TH, 1.6 * V_TH, color=CB_BLUE, linewidth=0.9)
    ax.axhline(V_TH, color=CB_VERMILLION, linewidth=0.9, linestyle="--")
    ax.text(3, V_TH + 0.04, "limiar", color=CB_VERMILLION, fontsize=7,
            ha="left", va="bottom")
    ax.set_ylim(-0.1, 1.75)
    ax.set_ylabel("V(t)\n(× limiar)", fontsize=7.5)
    ax.set_title("(b) potencial de membrana: ao atingir o limiar, pulso e volta a zero",
                 fontsize=8)

    ax = axes[2]
    ax.vlines(spikes, 0, 1, color=(0.1, 0.1, 0.1), linewidth=1.0)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    ax.set_title("(c) trem de pulsos", fontsize=8)
    for k, idx in ((1, 0), (2, 1), (3, 2)):
        ax.text(spikes[idx] - 1.5, 0.45, f"$t_{k}$", ha="right", fontsize=7.5)
    ax.text(spikes[-1] - 1.5, 0.45, "$t_n$", ha="right", fontsize=7.5)
    ax.set_xlabel("tempo (ms)", fontsize=7.5, labelpad=4)

    for ax in axes:
        ax.set_xlim(0, DURATION_MS)
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_formatter(COMMA)
        ax.xaxis.set_major_formatter(COMMA)
        ax.grid(True, axis="x", color=(0.88, 0.88, 0.88), linewidth=0.6)
        for x in spikes:
            if ax is not axes[0]:
                ax.axvline(x, color=CB_GREY, linewidth=0.3, linestyle=":", zorder=0)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "neuronSpikes.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    print(f"wrote {path}: {len(spikes)} spikes, first at {spikes[0]:.1f} ms")


if __name__ == "__main__":
    main()
