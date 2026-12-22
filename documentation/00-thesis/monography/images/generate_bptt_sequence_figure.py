"""
Gera ``bpttSequence.pdf`` (fig:bpttSequencia, sec:bptt do cap. 2): o exemplo do texto em oito
quadros, um por operacao, na ordem em que a BPTT as executa. Mesmo neuronio sem limiar de
``generate_bptt_figure.py``: T = 3, beta = 0,5, w = 2, x = (1, 0, 1), V(0) = 0, alvo y = 4.

    (a)-(c) propagacao direta: V(t) = beta V(t - 1) + w x(t), um passo por quadro; os
            potenciais ja calculados ficam guardados (barras claras);
    (d)-(f) retropropagacao: g(3) = V(3) - y, depois g(t) = beta g(t + 1), do ultimo passo ao
            primeiro;
    (g)     contribuicoes g(t) x(t) de cada passo e a sua soma, dL/dw;
    (h)     o potencial com o peso antigo (w = 2) e com o atualizado (w = 2,1875, eta = 0,1).

Todos os numeros sao calculados aqui com fracoes exatas e conferidos contra os valores que o
texto imprime (2; 1; 2,5; 1,125; -1,5; -0,75; -0,375; -1,875; 2,1875; 2,734375; 0,8009).

Uso (de dentro de images/):
    ~/.venv/bin/python generate_bptt_sequence_figure.py --out bpttSequence.pdf
"""

from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)

thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

C = thesis_plot_style.OKABE
BETA = Fraction(1, 2)
W = Fraction(2)
X = (1, 0, 1)
Y = Fraction(4)
ETA = Fraction(1, 10)
T = len(X)


def forward(w: Fraction) -> list[Fraction]:
    v = [Fraction(0)]
    for x in X:
        v.append(BETA * v[-1] + w * x)
    return v  # v[0] = V(0), v[t] = V(t)


def compute():
    v = forward(W)
    loss = (v[T] - Y) ** 2 / 2
    g = {T: v[T] - Y}
    for t in range(T - 1, 0, -1):
        g[t] = BETA * g[t + 1]
    gx = {t: g[t] * X[t - 1] for t in range(1, T + 1)}
    grad = sum(gx.values())
    w_new = W - ETA * grad
    v_new = forward(w_new)
    loss_new = (v_new[T] - Y) ** 2 / 2
    return v, loss, g, gx, grad, w_new, v_new, loss_new


def check(v, loss, g, gx, grad, w_new, v_new, loss_new) -> None:
    """The numbers the text of sec:bptt prints; a change in the example breaks the figure."""
    assert v[1:] == [2, 1, Fraction(5, 2)]
    assert loss == Fraction(9, 8)
    assert [g[t] for t in (1, 2, 3)] == [Fraction(-3, 8), Fraction(-3, 4), Fraction(-3, 2)]
    assert grad == Fraction(-15, 8)
    assert w_new == Fraction(35, 16)  # 2,1875
    assert v_new[T] == Fraction(175, 64)  # 2,734375
    assert round(float(loss_new), 4) == 0.8009


def fmt(x: Fraction | float, places: int = 4) -> str:
    s = f"{float(x):.{places}f}".rstrip("0").rstrip(".")
    return ("0" if s in ("-0", "") else s).replace(".", ",")


def mfmt(x: Fraction | float, places: int = 4) -> str:
    """The same number inside $...$: {,} keeps mathtext from spacing the decimal comma."""
    return fmt(x, places).replace(",", "{,}")


def axis(ax, ylim, ylabel):
    ax.set_xlim(0.4, T + 0.6)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(1, T + 1))
    ax.set_xticklabels([f"$t={t}$" for t in range(1, T + 1)])
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(COMMA)
    ax.axhline(0, color="black", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def bar_label(ax, t, value, color="black", inside=False):
    y = float(value)
    off = 0.12 if y >= 0 else -0.12
    va = "bottom" if y >= 0 else "top"
    ax.text(t, y + off, fmt(value), ha="center", va=va, fontsize=8, color=color)


def arrow(ax, t0, y0, t1, y1, color, label):
    ax.annotate("", xy=(t1, y1), xytext=(t0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=2, shrinkB=2))
    ax.text((t0 + t1) / 2, (y0 + y1) / 2, label, ha="center", va="bottom", fontsize=8,
            color=color, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))


def draw(v, loss, g, gx, grad, w_new, v_new, loss_new, out: str) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(6.3, 8.4))
    axes = axes.ravel()
    blue, light, red, green = C["blue"], C["skyblue"], C["vermillion"], C["green"]
    v_lim, g_lim = (-0.2, 4.6), (-1.95, 0.35)

    # (a)-(c): forward, one step per panel
    for k in range(T):
        ax = axes[k]
        t_now = k + 1
        axis(ax, v_lim, "$V(t)$")
        for t in range(1, t_now):
            ax.bar(t, float(v[t]), width=0.5, color=light, edgecolor=blue, lw=0.8)
            bar_label(ax, t, v[t])
        leak, inp = BETA * v[t_now - 1], W * X[k]
        assert leak + inp == v[t_now]
        ax.bar(t_now, float(leak), width=0.5, color=green, edgecolor=green, lw=0.8,
               label=r"$\beta\,V(t-1)$")
        ax.bar(t_now, float(inp), bottom=float(leak), width=0.5, color=blue, edgecolor=blue,
               lw=0.8, label=r"$w\,x(t)$")
        bar_label(ax, t_now, v[t_now], color=blue)
        if k == 0:
            ax.legend(loc="upper right", fontsize=7.5, frameon=False)
        for t in range(t_now + 1, T + 1):
            ax.bar(t, 0.0, width=0.5, color="none")
            ax.text(t, 0.2, "?", ha="center", va="bottom", fontsize=9, color=C["grey"])
        if t_now > 1:
            arrow(ax, t_now - 1 + 0.25, float(v[t_now - 1]), t_now - 0.25,
                  float(BETA * v[t_now - 1]), green, r"$\times\beta$")
        title = (f"({'abc'[k]}) direta, $t={t_now}$: "
                 f"$V({t_now})={mfmt(BETA)}\\times{mfmt(v[t_now - 1])}+{mfmt(W)}\\times{X[k]}$")
        if t_now == T:
            ax.axhline(float(Y), color=red, ls="--", lw=1.0)
            ax.text(0.45, float(Y) + 0.08, f"alvo $y={mfmt(Y)}$", fontsize=8, color=red,
                    va="bottom")
            ax.text(T + 0.55, 3.35, f"$\\mathcal{{L}}={mfmt(loss)}$", fontsize=8.5, ha="right",
                    color=red)
        ax.set_title(title, fontsize=8.5, loc="left")

    # (d)-(f): backward, from the last step to the first
    for k in range(T):
        ax = axes[T + k]
        t_now = T - k
        axis(ax, g_lim, "$g(t)$")
        for t in range(t_now, T + 1):
            now = t == t_now
            ax.bar(t, float(g[t]), width=0.5, color=red if now else C["orange"],
                   edgecolor=red, lw=0.8, alpha=1.0 if now else 0.55)
            bar_label(ax, t, g[t], color=red if now else "black")
        for t in range(1, t_now):
            ax.text(t, 0.05, "?", ha="center", va="bottom", fontsize=9, color=C["grey"])
        if t_now < T:
            arrow(ax, t_now + 1 - 0.25, float(g[t_now + 1]), t_now + 0.25,
                  float(g[t_now]), red, r"$\times\beta$")
            title = (f"({'def'[k]}) volta, $t={t_now}$: "
                     f"$g({t_now})={mfmt(BETA)}\\times({mfmt(g[t_now + 1])})$")
        else:
            title = f"({'def'[k]}) volta, $t={T}$: $g({T})=V({T})-y={mfmt(v[T])}-{mfmt(Y)}$"
        ax.set_title(title, fontsize=8.5, loc="left")

    # (g): contributions g(t) x(t) and their sum
    ax = axes[6]
    axis(ax, g_lim, r"$g(t)\,x(t)$")
    for t in range(1, T + 1):
        ax.bar(t, float(gx[t]), width=0.5, color=C["purple"], edgecolor=C["purple"], lw=0.8)
        ax.text(t, 0.07, f"$x={X[t - 1]}$", ha="center", va="bottom", fontsize=7.5,
                color=C["grey"])
        if gx[t] != 0:
            bar_label(ax, t, gx[t])
    ax.set_title(f"(g) soma: $\\partial\\mathcal{{L}}/\\partial w={mfmt(grad)}$", fontsize=8.5,
                 loc="left")

    # (h): the potential before and after the update
    ax = axes[7]
    axis(ax, (v_lim[0], 5.6), "$V(t)$")
    for t in range(1, T + 1):
        ax.bar(t - 0.14, float(v[t]), width=0.28, color="white", edgecolor=blue, lw=0.9,
               hatch="///", label=f"$w={mfmt(W)}$" if t == 1 else None)
        ax.bar(t + 0.14, float(v_new[t]), width=0.28, color=blue, edgecolor=blue, lw=0.8,
               label=f"$w={mfmt(w_new)}$" if t == 1 else None)
    ax.text(T + 0.14, float(v_new[T]) + 0.1, fmt(v_new[T], 6), ha="center", va="bottom",
            fontsize=7.5, color=blue)
    ax.axhline(float(Y), color=red, ls="--", lw=1.0)
    ax.text(T + 0.55, float(Y) + 0.08, "alvo", fontsize=8, color=red, ha="right", va="bottom")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title(f"(h) novo peso: $\\mathcal{{L}}$ de {fmt(loss)} para {fmt(loss_new)}",
                 fontsize=8.5, loc="left")

    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:  # refuse overlapping labels inside a panel
        boxes = [t.get_window_extent(renderer) for t in ax.texts if t.get_text()]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i].overlaps(boxes[j]):
                    raise SystemExit(f"REFUSED: overlapping labels in {ax.get_title()!r}: "
                                     f"{ax.texts[i].get_text()!r} / {ax.texts[j].get_text()!r}")
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    print(f"WROTE {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    values = compute()
    check(*values)
    draw(*values, args.out)


if __name__ == "__main__":
    main()
