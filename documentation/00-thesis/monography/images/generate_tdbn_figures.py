"""
Gera a figura da subsecao "Normalizacao em Lote Dependente do Limiar (tdBN)" (cap. 2, sec:tdbn):
o neuronio LIF da sec:lifImplementado (tau = 5, dt = 1, V_th = 1) com tres correntes constantes.

- tdbnScaleProblem.pdf: (a) I = 0,02: o potencial sobe ate perto de I/(1 - beta) ~ 0,1103 e nunca
  chega ao limiar; (b) I = 0,45: um pulso a cada 3 passos; (c) I = 3: um pulso em todo passo.

O script confere os numeros impressos no texto (0,1103; pulsos nos passos 3, 6, 9, 12 em (b); em
todos os passos em (c); nenhum em (a)) e recusa a figura se dois rotulos de texto se sobrepuserem.

Uso:
    python3 generate_tdbn_figures.py --out-dir .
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

TAU, DT, V_TH = 5.0, 1.0, 1.0
BETA = math.exp(-DT / TAU)
STEPS = 12
CURRENTS = (0.02, 0.45, 3.0)


def comma(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def no_overlap(fig, axes):
    fig.canvas.draw()
    texts = [t for ax in axes for t in ax.texts] + [ax.title for ax in axes]
    boxes = [t.get_window_extent() for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise SystemExit(f"labels overlap: {texts[i].get_text()!r} / {texts[j].get_text()!r}")


def simulate(current, steps=STEPS):
    v, after_sum, spikes = 0.0, [], []
    for _ in range(steps):
        v = BETA * v + current
        after_sum.append(v)
        s = v > V_TH
        spikes.append(s)
        if s:
            v = 0.0
    return np.array(after_sum), np.array(spikes)


def check_text_numbers():
    v_star = CURRENTS[0] / (1 - BETA)
    if round(v_star, 4) != 0.1103:
        raise SystemExit(f"fixed point no longer 0,1103: {v_star}")
    silent, silent_spikes = simulate(CURRENTS[0], 200)
    if silent_spikes.any() or silent.max() >= v_star:
        raise SystemExit("I = 0,02 must never fire and stay below I/(1 - beta)")
    if (np.nonzero(simulate(CURRENTS[1])[1])[0] + 1).tolist() != [3, 6, 9, 12]:
        raise SystemExit("I = 0,45 must fire at steps 3, 6, 9, 12")
    if not simulate(CURRENTS[2])[1].all():
        raise SystemExit("I = 3 must fire at every step")
    return v_star


def figure_scale_problem(out_dir, v_star):
    steps = np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(3, 1, figsize=(5.0, 5.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1.3, 1.6]})
    titles = (
        r"(a) $I_{\mathrm{in}} = 0{,}02$: nenhum pulso",
        r"(b) $I_{\mathrm{in}} = 0{,}45$: um pulso a cada 3 passos",
        r"(c) $I_{\mathrm{in}} = 3$: um pulso em todos os passos",
    )
    tops = (1.35, 1.35, 3.6)
    for ax, current, title, top in zip(axes, CURRENTS, titles, tops):
        after_sum, spikes = simulate(current)
        ax.hlines(V_TH, 0.4, STEPS + 0.4, color=CB_VERMILLION, linestyle="--", linewidth=1.0)
        ax.vlines(steps, 0, after_sum, color=CB_BLUE, linewidth=1.0)
        ax.plot(steps[~spikes], after_sum[~spikes], "o", color=CB_BLUE, markersize=4.0)
        ax.plot(steps[spikes], after_sum[spikes], "^", color=CB_VERMILLION, markersize=6.0)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=8, loc="left")
        ax.yaxis.set_major_formatter(COMMA)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(STEPS + 0.6, V_TH, r"limiar $V_{th} = 1$", color=CB_VERMILLION, fontsize=7,
                va="center", ha="left")
    a, b, c = axes
    a.hlines(v_star, 0.4, STEPS + 0.4, color=CB_GREY, linestyle=":", linewidth=1.0)
    a.text(STEPS + 0.6, v_star, rf"$I_{{\mathrm{{in}}}}/(1-\beta) \approx {comma(v_star, 4).replace(',', '{,}')}$",
           color=CB_GREY, fontsize=7, va="center", ha="left")
    a.set_yticks([0, 0.5, 1])
    b.set_yticks([0, 0.5, 1])
    c.set_yticks([0, 1, 2, 3])
    b.set_ylabel(r"potencial depois da soma, $V_{\mathrm{mem}}$", fontsize=8)
    c.set_xlabel("passo de tempo", fontsize=8)
    c.set_xticks(steps)
    c.set_xlim(0.4, STEPS + 4.2)
    fig.tight_layout(h_pad=0.8)
    no_overlap(fig, axes)
    path = os.path.join(out_dir, "tdbnScaleProblem.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    v_star = check_text_numbers()
    os.makedirs(args.out_dir, exist_ok=True)
    print("wrote", figure_scale_problem(args.out_dir, v_star))


if __name__ == "__main__":
    main()
