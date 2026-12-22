"""
Gera ``bpttSpikeSequence.pdf`` (fig:bpttPulsosSequencia, sec:bptt do cap. 2): a BPTT no neuronio
COM limiar do exemplo "Com pulsos" do texto, em nove quadros, na ordem em que o algoritmo opera.

Exemplo: T = 4, beta = 0,5, w = 1, V(0) = 0, x = (0,8; 0,8; 0,6; 0,6), V_th = 1, reinicio para zero,
alvo de pulsos s^ = (0, 1, 0, 1), perda L = (1/2) sum_t (S(t) - s^(t))^2, gradiente substituto
exponencial dS~/dV = kappa exp(-kappa |V - V_th|) com kappa = 5 (sec:gradienteSubstituto; no codigo,
ExponentialSurrogate com sharpness = 1/kappa), recorrencia da eq:bpttPulsos (LifBPTT.hpp,
compute_grad_step, reset_zero):

    g(t) = dL/dS(t) * dS~/dV(V(t)) + beta * (1 - S(t)) * g(t + 1),   g(T + 1) = 0
    dL/dw = sum_t g(t) x(t),   w <- w - eta dL/dw,   eta = 0,05

    (a) propagacao direta: V(t) antes do reinicio, o limiar e o pulso do passo 2
    (b) pulsos S(t), alvo s^(t) e dL/dS(t)
    (c) o gradiente substituto nos quatro potenciais
    (d)-(g) retropropagacao de g(4) a g(1); no passo 2 o fator 1 - S(2) = 0 corta o caminho
            (barras tracejadas: o que g(2) e g(1) valeriam sem o corte)
    (h) contribuicoes g(t) x(t) e a soma dL/dw
    (i) o potencial com o peso atualizado (w = 1,1365): o neuronio passa a disparar no passo 4

Os numeros sao conferidos contra os que o texto imprime. Uso (de dentro de images/):
    ~/.venv/bin/python generate_bptt_spike_sequence_figure.py --out bpttSpikeSequence.pdf
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)

thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
C = thesis_plot_style.OKABE
BETA, W, V_TH, KAPPA, ETA = 0.5, 1.0, 1.0, 5.0, 0.05
X = (0.8, 0.8, 0.6, 0.6)
TARGET = (0, 1, 0, 1)
T = len(X)
W_NEW_PRINTED = 1.1365  # the value the text prints and panel (i) uses


def surrogate(v: float) -> float:
    return KAPPA * math.exp(-KAPPA * abs(v - V_TH))


def forward(w: float):
    v, pots, spikes = 0.0, [], []
    for x in X:
        v = BETA * v + w * x
        pots.append(v)
        s = 1 if v > V_TH else 0
        spikes.append(s)
        if s:
            v = 0.0
    return pots, spikes


def compute():
    pots, spikes = forward(W)
    dlds = [s - y for s, y in zip(spikes, TARGET)]
    loss = 0.5 * sum(d * d for d in dlds)
    sur = [surrogate(v) for v in pots]
    g, g_nocut = [0.0] * (T + 1), [0.0] * (T + 1)
    for t in range(T - 1, -1, -1):
        g[t] = dlds[t] * sur[t] + BETA * (1 - spikes[t]) * g[t + 1]
        g_nocut[t] = dlds[t] * sur[t] + BETA * g_nocut[t + 1]
    g, g_nocut = g[:T], g_nocut[:T]
    gx = [gt * x for gt, x in zip(g, X)]
    grad = sum(gx)
    w_new = W - ETA * grad
    pots_new, spikes_new = forward(W_NEW_PRINTED)
    loss_new = 0.5 * sum((s - y) ** 2 for s, y in zip(spikes_new, TARGET))
    return dict(pots=pots, spikes=spikes, dlds=dlds, loss=loss, sur=sur, g=g, g_nocut=g_nocut,
                gx=gx, grad=grad, w_new=w_new, pots_new=pots_new, spikes_new=spikes_new,
                loss_new=loss_new)


def check(r) -> None:
    """The numbers the text of sec:bptt ("Com pulsos") prints."""
    def r4(v):
        return round(v, 4)
    assert [r4(v) for v in r["pots"]] == [0.8, 1.2, 0.6, 0.9]
    assert r["spikes"] == [0, 1, 0, 0] and r["loss"] == 0.5
    assert [r4(s) for s in r["sur"]] == [1.8394, 1.8394, 0.6767, 3.0327]
    assert round(r["sur"][3], 5) == 3.03265
    assert [r4(v) for v in r["g"]] == [0.0, 0.0, -1.5163, -3.0327]
    assert [r4(v) for v in r["g_nocut"][:2]] == [-0.3791, -0.7582]
    assert [r4(v) for v in r["gx"][2:]] == [-0.9098, -1.8196] and r4(r["grad"]) == -2.7294
    assert r4(r["w_new"]) == W_NEW_PRINTED
    assert [r4(v) for v in r["pots_new"]] == [0.9092, 1.3638, 0.6819, 1.0229]
    assert r["spikes_new"] == list(TARGET) and r["loss_new"] == 0
    # eta = 0,1 overshoots: the neuron would also fire at step 1 (the text says so)
    assert forward(W - 0.1 * r["grad"])[1][0] == 1


def fmt(x: float, places: int = 4) -> str:
    s = f"{x:.{places}f}".rstrip("0").rstrip(".")
    return ("0" if s in ("-0", "") else s).replace(".", ",")


def mfmt(x: float, places: int = 4) -> str:
    return fmt(x, places).replace(",", "{,}")


def axis(ax, ylim, ylabel):
    ax.set_xlim(0.4, T + 0.6)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(1, T + 1))
    ax.set_xticklabels([f"${t}$" for t in range(1, T + 1)])
    ax.set_xlabel("$t$", labelpad=1)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(COMMA)
    ax.axhline(0, color="black", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def label(ax, t, y, text, color="black", up=None, size=7.5):
    up = (y >= 0) if up is None else up
    ax.text(t, y + (0.1 if up else -0.1), text, ha="center", va="bottom" if up else "top",
            fontsize=size, color=color)


def arrow(ax, t0, y0, t1, y1, color, text):
    ax.annotate("", xy=(t1, y1), xytext=(t0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=2, shrinkB=2))
    ax.text((t0 + t1) / 2, (y0 + y1) / 2, text, ha="center", va="bottom", fontsize=7.5,
            color=color, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))


def draw(r, out: str) -> None:
    blue, light, red, orange = C["blue"], C["skyblue"], C["vermillion"], C["orange"]
    green, purple, grey = C["green"], C["purple"], C["grey"]
    fig, axes = plt.subplots(3, 3, figsize=(6.6, 6.9))
    ax_ = axes.ravel()
    ts = range(1, T + 1)

    # (a) forward: potentials before the reset, threshold, the spike at step 2
    ax = ax_[0]
    axis(ax, (-0.1, 1.75), "$V(t)$")
    for t, v, s in zip(ts, r["pots"], r["spikes"]):
        ax.bar(t, v, width=0.5, color=blue if s else light, edgecolor=blue, lw=0.8)
        ax.text(t, v + 0.03, fmt(v), ha="center", va="bottom", fontsize=7.5,
                color=blue if s else "black",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax.axhline(V_TH, color=red, ls="--", lw=0.9)
    ax.text(0.42, V_TH + 0.04, "$V_{th}$", fontsize=7.5, color=red, va="bottom", ha="left")
    ax.annotate("", xy=(2.32, 0.02), xytext=(2.32, 1.18),
                arrowprops=dict(arrowstyle="-|>", color=red, lw=0.9, ls=":"))
    ax.text(2.36, 0.45, "reinício", fontsize=7, color=red, rotation=90, va="center",
            ha="left")
    ax.set_title("(a) direta: $V(t)$ e limiar", fontsize=8.5, loc="left")

    # (b) spikes, target and dL/dS
    ax = ax_[1]
    axis(ax, (-1.45, 1.6), "")
    for t, s, y, d in zip(ts, r["spikes"], TARGET, r["dlds"]):
        ax.bar(t - 0.13, s, width=0.24, color=blue, label="$S(t)$" if t == 1 else None)
        ax.bar(t + 0.13, y, width=0.24, color="white", edgecolor=green, hatch="///", lw=0.8,
               label=r"alvo $\hat{s}(t)$" if t == 1 else None)
        if d:
            ax.plot([t], [d], marker="v", color=red, ms=6)
            ax.text(t, d - 0.12, r"$\partial\mathcal{L}/\partial S=-1$", fontsize=7,
                    color=red, ha="right", va="top")
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=2, handlelength=1.2,
              columnspacing=0.8)
    ax.set_title(f"(b) pulsos e alvo: $\\mathcal{{L}}={mfmt(r['loss'])}$", fontsize=8.5,
                 loc="left")

    # (c) surrogate gradient at the four potentials
    ax = ax_[2]
    vv = np.linspace(0.0, 1.8, 400)
    ax.plot(vv, KAPPA * np.exp(-KAPPA * np.abs(vv - V_TH)), color=grey, lw=1.2)
    ax.axvline(V_TH, color=red, ls="--", lw=0.8)
    pts = sorted(set((round(v, 4), round(s, 4)) for v, s in zip(r["pots"], r["sur"])))
    for v, s in pts:
        ax.plot([v], [s], "o", color=purple, ms=4.5)
        steps = [str(t) for t, pv in zip(ts, r["pots"]) if round(pv, 4) == v]
        if v < 0.7:  # far left: centred above the point
            xy, ha = (v, s + 0.15), "center"
        elif v < V_TH:
            xy, ha = (v - 0.04, s + 0.12), "right"
        else:
            xy, ha = (v + 0.04, s + 0.12), "left"
        ax.text(*xy, f"$t={','.join(steps)}$: {fmt(s)}", fontsize=6.5, color=purple, ha=ha,
                va="bottom")
    ax.set_xlim(0.0, 1.8)
    ax.set_ylim(0, 5.6)
    ax.set_xlabel("$V$", labelpad=1)
    ax.set_ylabel(r"$\partial\tilde{S}/\partial V$")
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(r"(c) substituto, $\kappa=5$", fontsize=8.5, loc="left")

    # (d)-(g) backward, one step per panel
    g_lim = (-3.7, 0.55)
    for k, t_now in enumerate(range(T, 0, -1)):
        ax = ax_[3 + k]
        axis(ax, g_lim, "$g(t)$")
        i = t_now - 1
        for t in range(t_now, T + 1):
            gv = r["g"][t - 1]
            now = t == t_now
            if gv != 0:
                ax.bar(t, gv, width=0.5, color=red if now else orange, edgecolor=red, lw=0.8,
                       alpha=1.0 if now else 0.55)
            label(ax, t, gv, fmt(gv), color=red if now else "black", up=gv >= 0)
        for t in range(1, t_now):
            ax.text(t, 0.08, "?", ha="center", va="bottom", fontsize=9, color=grey)
        if t_now <= 2:  # the cut: what g would be without 1 - S(2)
            for t in range(t_now, 3):
                ax.bar(t, r["g_nocut"][t - 1], width=0.5, color="none", edgecolor=grey,
                       ls="--", lw=0.8)
                label(ax, t, r["g_nocut"][t - 1], fmt(r["g_nocut"][t - 1]), color=grey,
                      up=False, size=6.5)
        if t_now == T:
            title = (f"(d) volta, $t=4$: $g(4)=(-1)\\times{mfmt(r['sur'][3])}$")
        elif t_now == 3:
            arrow(ax, 3.73, -0.75, 3.27, -0.75, red, r"$\times\beta$")
            title = f"(e) volta, $t=3$: $g(3)={mfmt(BETA)}\\,g(4)$"
        elif t_now == 2:
            ax.plot([2.42, 2.58], [-0.62, -0.22], color=red, lw=1.6)
            ax.plot([2.42, 2.58], [-0.22, -0.62], color=red, lw=1.6)
            ax.text(2.45, -2.15, "$1-S(2)=0$", fontsize=7, color=red, ha="center", va="top")
            title = "(f) volta, $t=2$: pulso, caminho cortado"
        else:
            title = "(g) volta, $t=1$: $g(1)=0$"
        ax.set_title(title, fontsize=8.5, loc="left")
        del i

    # (h) contributions and the sum
    ax = ax_[7]
    axis(ax, (-2.2, 0.45), r"$g(t)\,x(t)$")
    for t, c, x in zip(ts, r["gx"], X):
        if c:
            ax.bar(t, c, width=0.5, color=purple, edgecolor=purple, lw=0.8)
            label(ax, t, c, fmt(c), up=False)
        ax.text(t, 0.06, f"$x={mfmt(x)}$", ha="center", va="bottom", fontsize=6.5, color=grey)
    ax.set_title(f"(h) soma: $\\partial\\mathcal{{L}}/\\partial w={mfmt(r['grad'])}$",
                 fontsize=8.5, loc="left")

    # (i) the updated weight
    ax = ax_[8]
    axis(ax, (-0.1, 1.75), "$V(t)$")
    for t, v, s in zip(ts, r["pots_new"], r["spikes_new"]):
        ax.bar(t, v, width=0.66, color=blue if s else light, edgecolor=blue, lw=0.8)
        ax.text(t, v + 0.03, fmt(v), ha="center", va="bottom", fontsize=7,
                color=blue if s else "black",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax.axhline(V_TH, color=red, ls="--", lw=0.9)
    ax.set_title(f"(i) $w={mfmt(W_NEW_PRINTED)}$: pulsos em 2 e 4", fontsize=8.5, loc="left")

    fig.tight_layout(h_pad=1.4, w_pad=0.9)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax in ax_:
        boxes = [(t.get_text(), t.get_window_extent(rend)) for t in ax.texts if t.get_text()]
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                if boxes[a][1].overlaps(boxes[b][1]):
                    raise SystemExit(f"REFUSED: overlapping labels in {ax.get_title()!r}: "
                                     f"{boxes[a][0]!r} / {boxes[b][0]!r}")
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    print(f"WROTE {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = compute()
    check(r)
    draw(r, args.out)


if __name__ == "__main__":
    main()
