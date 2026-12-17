"""
Gera as duas figuras de graficos da subsecao "O neuronio LIF usado nesta tese" (cap. 2,
sec:lifImplementado), com os valores do texto: tau = 5, dt = 1, V_th = 1, I = 0,45.

- lifLeakSteps.pdf: o vazamento sem entrada, de V(0) = 1. A curva continua e^(-t/tau); os passos
  exatos beta^k (beta = e^(-1/5) ~ 0,8187) caem sobre ela; os passos de Euler 0,8^k ficam abaixo.
- lifStepExample.pdf: o exemplo do texto em 9 passos. (a) a corrente 0,45; (b) o potencial depois
  da soma, com o limiar 1; (c) os pulsos, nos passos 3, 6 e 9.

O script confere os numeros impressos no texto (0,45; 0,8184; 1,1200; pulsos a cada 3 passos) e
recusa a figura se dois rotulos de texto se sobrepuserem.

Uso:
    python3 generate_lif_implemented_figures.py --out-dir .
"""

from __future__ import annotations

import argparse
import sys
import math
import os

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)
thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

TAU, DT, V_TH, I_IN = 5.0, 1.0, 1.0, 0.45
BETA = math.exp(-DT / TAU)
STEPS = 9


def comma(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def no_overlap(fig, axes):
    fig.canvas.draw()
    texts = [t for ax in axes for t in ax.texts]
    boxes = [t.get_window_extent() for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise SystemExit(f"labels overlap: {texts[i].get_text()!r} / {texts[j].get_text()!r}")


def simulate():
    v, after_sum, spikes = 0.0, [], []
    for _ in range(STEPS):
        v = BETA * v + I_IN
        after_sum.append(v)
        s = v > V_TH
        spikes.append(s)
        if s:
            v = 0.0
    return np.array(after_sum), np.array(spikes)


def figure_leak(out_dir):
    k = np.arange(0, 11)
    t = np.linspace(0, 10, 400)
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.plot(t, np.exp(-t / TAU), color=CB_GREY, linewidth=1.2, label=r"curva contínua $e^{-t/\tau}$")
    ax.plot(k, BETA ** k, "o", color=CB_BLUE, markersize=5,
            label=rf"passos com $\beta \approx {comma(BETA, 4).replace(',', '{,}')}$ (código)")
    ax.plot(k, (1 - DT / TAU) ** k, "s", color=CB_VERMILLION, markersize=4, fillstyle="none",
            label="passos de Euler, fator 0,8")
    ax.set_xlabel("passo de tempo", fontsize=8)
    ax.set_ylabel(r"$V_{\mathrm{mem}}$", fontsize=8)
    ax.set_xticks(k)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(COMMA)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(True, color=(0.9, 0.9, 0.9), linewidth=0.6)
    no_overlap(fig, [ax])
    path = os.path.join(out_dir, "lifLeakSteps.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def figure_example(out_dir, after_sum, spikes):
    steps = np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(3, 1, figsize=(5.0, 4.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2.2, 1]})
    a, b, c = axes
    a.bar(steps, np.full(STEPS, I_IN), width=0.5, color=CB_GREY)
    a.set_ylim(0, 0.8)
    a.set_yticks([0, I_IN])
    a.yaxis.set_major_formatter(COMMA)
    a.set_title(r"(a) corrente de entrada $I_{\mathrm{in}}$", fontsize=8, loc="left")

    b.axhline(V_TH, color=CB_VERMILLION, linestyle="--", linewidth=1.0)
    b.text(STEPS + 0.45, V_TH + 0.04, r"limiar $V_{th} = 1$", color=CB_VERMILLION, fontsize=7,
           va="bottom", ha="left")
    b.vlines(steps, 0, after_sum, color=CB_BLUE, linewidth=1.0)
    b.plot(steps, after_sum, "o", color=CB_BLUE, markersize=4.5)
    for s, v in zip(steps[:3], after_sum[:3]):
        b.text(s, v + 0.06, comma(v, 2), ha="center", va="bottom", fontsize=6.5)
    b.set_ylim(0, 1.45)
    b.set_yticks([0, 0.5, 1])
    b.yaxis.set_major_formatter(COMMA)
    b.set_title(r"(b) potencial depois da soma, $V_{\mathrm{mem}}$", fontsize=8, loc="left")

    c.vlines(steps[spikes], 0, 1, color=CB_BLUE, linewidth=2.6)
    c.plot(steps[~spikes], np.zeros((~spikes).sum()), "o", color=CB_GREY, markersize=2.6)
    c.set_ylim(-0.15, 1.2)
    c.set_yticks([0, 1])
    c.set_title("(c) saída: pulsos", fontsize=8, loc="left")
    c.set_xlabel("passo de tempo", fontsize=8)
    c.set_xticks(steps)
    c.set_xlim(0.4, STEPS + 2.2)
    for ax in axes:
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(h_pad=0.6)
    no_overlap(fig, axes)
    path = os.path.join(out_dir, "lifStepExample.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    after_sum, spikes = simulate()
    printed = [round(x, 4) for x in after_sum[:3]]
    if printed != [0.45, 0.8184, 1.1201] or round(BETA, 4) != 0.8187:
        raise SystemExit(f"the example no longer matches the text: {printed}, beta {BETA}")
    if np.nonzero(spikes)[0].tolist() != [2, 5, 8]:
        raise SystemExit(f"spikes expected at steps 3, 6, 9: {np.nonzero(spikes)[0] + 1}")
    os.makedirs(args.out_dir, exist_ok=True)
    print("wrote", figure_leak(args.out_dir), figure_example(args.out_dir, after_sum, spikes))


if __name__ == "__main__":
    main()
