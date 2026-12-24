"""
Gera as tres figuras do potencial de membrana do LIF (cap. 2):

``membranePotentialDecay.pdf`` (fig:membranepotentialdecay): I_in = 0 a partir de V_mem(0) = 1.
``membranePotentialIncrease.pdf`` (fig:membranepotentialincrease): I_in = 1 a partir de V_mem(0) = 0.
``membranePotentialFull.pdf`` (fig:membranepotentialfull): I_in = 0,5 nos instantes 51 a 70, limiar
2 e reinicio em zero.

Os pontos seguem o passo exato dos codigos C++ impressos ao lado das figuras
(lst:membranepotentialdecay, lst:membranepotentialincrease, lst:membranepotentialfull), com R = 5,
C = 1 e dt = 1 e a corrente constante durante o passo:

    V_mem = I_in * R + (V_mem - I_in * R) * exp(-dt / tau),  tau = R * C

e, no codigo completo, V_mem = 0 quando V_mem > V_thresh. As duas primeiras figuras trazem tambem a
solucao continua (eq:expmembrane e eq:actionpotincrease0), sobre a qual os passos caem. Os valores
citados no texto (e o passo de Euler do exemplo de eq:membraneDerivative) sao conferidos por assert.

Uso (de dentro de images/):
    ~/.venv/bin/python generate_membrane_figures.py --out-dir .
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

CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

R, C, DT = 5.0, 1.0, 1.0
TAU = R * C
V_THRESH = 2.0
FULL_ON = (51, 70)
FULL_CURRENT = 0.5


def exact_step(v: float, i_in: float) -> float:
    return i_in * R + (v - i_in * R) * math.exp(-DT / TAU)


def euler(v: float, i_in: float, dt: float, n: int) -> float:
    for _ in range(n):
        v = v + (dt / TAU) * (-v + i_in * R)
    return v


def simulate(v0: float, currents, threshold: float | None = None):
    v, out, spikes = v0, [v0], []
    for t, i_in in enumerate(currents, start=1):
        v = exact_step(v, i_in)
        if threshold is not None and v > threshold:
            v = 0.0
            spikes.append(t)
        out.append(v)
    return out, spikes


def comma(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def style(ax, ylabel: str):
    ax.set_ylabel(ylabel, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=(0.88, 0.88, 0.88), lw=0.6)
    ax.tick_params(labelsize=9)


def fig_decay(out_dir: str) -> None:
    steps = 30
    pts, _ = simulate(1.0, [0.0] * steps)
    exact = [math.exp(-t / TAU) for t in range(steps + 1)]
    assert all(abs(p - e) < 1e-12 for p, e in zip(pts, exact)) and comma(exact[1], 4) == "0,8187"
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.plot(range(steps + 1), exact, "--", color=CB_VERMILLION, lw=1.4,
            label=r"solução exata $V_{mem}(0)\,e^{-t/\tau}$")
    ax.plot(range(steps + 1), pts, "o", color=CB_BLUE, ms=3.5,
            label="passos do código ($dt = 1$)")
    ax.set_xlabel("tempo $t$ (passos)", fontsize=11)
    ax.set_xlim(-0.5, steps + 0.5)
    ax.set_ylim(0, 1.05)
    style(ax, r"potencial $V_{mem}$")
    ax.legend(fontsize=9.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "membranePotentialDecay.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_increase(out_dir: str) -> None:
    steps, i_in = 30, 1.0
    pts, _ = simulate(0.0, [i_in] * steps)
    exact = [i_in * R * (1 - math.exp(-t / TAU)) for t in range(steps + 1)]
    assert all(abs(p - e) < 1e-12 for p, e in zip(pts, exact)) and comma(exact[1], 4) == "0,9063"
    # The Euler example of eq:membraneDerivative and its convergence, quoted in the text.
    assert euler(0.0, i_in, 1.0, 1) == 1.0
    assert comma(euler(0.0, i_in, 0.1, 10), 4) == "0,9146" and comma(euler(0.0, i_in, 0.01, 100), 4) == "0,9072"
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.axhline(i_in * R, color=CB_GREY, lw=0.9, ls=":")
    ax.text(steps + 0.3, i_in * R, r"$R\,I_{in} = 5$", va="center", ha="left", fontsize=9.5,
            color=CB_GREY)
    ax.plot(range(steps + 1), exact, "--", color=CB_VERMILLION, lw=1.4,
            label=r"solução exata $R\,I_{in}\,(1 - e^{-t/\tau})$")
    ax.plot(range(steps + 1), pts, "o", color=CB_BLUE, ms=3.5,
            label="passos do código ($dt = 1$)")
    ax.set_xlabel("tempo $t$ (passos)", fontsize=11)
    ax.set_xlim(-0.5, steps + 0.5)
    ax.set_ylim(0, 5.6)
    style(ax, r"potencial $V_{mem}$")
    ax.legend(fontsize=9.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "membranePotentialIncrease.pdf"), bbox_inches="tight")
    plt.close(fig)


def full_run():
    t_end = 120
    currents = [FULL_CURRENT if FULL_ON[0] <= t <= FULL_ON[1] else 0.0 for t in range(1, t_end + 1)]
    v, spikes = simulate(0.0, currents, threshold=V_THRESH)
    return [0.0] + currents, v, spikes


def fig_full(out_dir: str) -> None:
    i, v, spikes = full_run()
    assert spikes == [59, 68], spikes
    t = range(len(v))
    fig, (axv, axi) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 4.4),
                                   gridspec_kw={"height_ratios": [1.6, 1.0]})
    axv.axhline(V_THRESH, color=CB_VERMILLION, lw=0.9, ls="--")
    axv.text(1, V_THRESH + 0.06, r"limiar $V_{thresh} = 2$", fontsize=9.5, color=CB_VERMILLION,
             va="bottom")
    axv.plot(t, v, color=CB_BLUE, lw=1.3)
    for s, x_text in zip(spikes, (34, 88)):
        axv.annotate(f"disparo e reinício em $t = {s}$", (s, 2.02), (x_text, 2.32), fontsize=9,
                     ha="center", va="center", arrowprops=dict(arrowstyle="->", lw=0.7))
    axv.set_ylim(0, 2.55)
    style(axv, r"potencial $V_{mem}$")
    axi.step(t, i, where="mid", color=CB_ORANGE, lw=1.4)
    axi.set_ylim(0, 0.65)
    axi.set_xlabel("tempo $t$ (passos)", fontsize=11)
    style(axi, "corrente $I_{in}$ (mA)")
    fig.align_ylabels((axv, axi))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "membranePotentialFull.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    out = parser.parse_args().out_dir
    fig_decay(out)
    fig_increase(out)
    fig_full(out)


if __name__ == "__main__":
    main()
