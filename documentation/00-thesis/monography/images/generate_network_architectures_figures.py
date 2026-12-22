"""Generate two standalone vector figures illustrating the neural network
architectures tested in the thesis (Chapter 3, Section 3.4.1).

Outputs:
    images/autoencoderArchitectures.pdf  -- ANN-AE and SNN-AE
    images/classifierArchitectures.pdf   -- DSNN and twin ANN

Run from ``documentation/00-thesis/monography``:
    ~/.venv/bin/python images/generate_network_architectures_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


def light(color_tuple, alpha=0.22):
    return tuple(alpha * c + (1.0 - alpha) * 1.0 for c in color_tuple)


def new_canvas(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.978, bottom=0.022)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.005, 0.010),
            0.990,
            0.980,
            boxstyle="round,pad=0.003,rounding_size=0.018",
            facecolor="#fbfbfb",
            edgecolor="#d0d0d0",
            linewidth=0.9,
            zorder=0,
        )
    )
    return fig, ax


def draw_panel_frame(ax, x, y, w, h, title, color, facecolor="#ffffff", lw=1.15, ls="-", title_size=8.6):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.015",
            facecolor=facecolor,
            edgecolor=color,
            linewidth=lw,
            linestyle=ls,
            zorder=1,
        )
    )
    ax.text(
        x + 0.014,
        y + h - 0.028,
        title,
        ha="left",
        va="center",
        fontsize=title_size,
        color=color,
        fontweight="bold",
        zorder=4,
    )


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    text,
    fc,
    ec="#222222",
    tc="#111111",
    lw=1.05,
    ls="-",
    fontsize=7.0,
    pad=0.004,
    radius=0.013,
    fontweight="normal",
    linespacing=1.22,
    zorder=3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=tc,
        fontweight=fontweight,
        linespacing=linespacing,
        zorder=zorder + 1,
    )


def draw_arrow(ax, p0, p1, color="#333333", lw=1.15, ls="-", head_len=4.6, head_w=2.8, zorder=4):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        linewidth=lw,
        linestyle=ls,
        color=color,
        mutation_scale=1.0,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_group_label(ax, x0, x1, y, text, color="#444444", fontsize=6.9):
    ax.plot([x0, x1], [y, y], color=color, lw=0.85, zorder=2)
    ax.plot([x0, x0], [y - 0.010, y], color=color, lw=0.85, zorder=2)
    ax.plot([x1, x1], [y - 0.010, y], color=color, lw=0.85, zorder=2)
    ax.text((x0 + x1) / 2, y + 0.017, text, ha="center", va="center", fontsize=fontsize, color=color, zorder=4)


def draw_plus_node(ax, cx, cy, r_x, r_y, ec="#222222", fc="#ffffff", lw=1.2):
    e = Ellipse((cx, cy), width=2 * r_x, height=2 * r_y, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=5)
    ax.add_patch(e)
    ax.text(cx, cy - 0.001, "+", ha="center", va="center", fontsize=9.6, fontweight="bold", color=ec, zorder=6)


def build_autoencoders(C):
    fig, ax = new_canvas((10.0, 5.8))

    # ── Panel (a): ANN-AE ──────────────────────────────────────────────────
    draw_panel_frame(
        ax,
        0.020,
        0.605,
        0.960,
        0.362,
        "(a) ANN-AE — autoencoder convencional (3 perfis por sinal, inicialização Xavier)",
        C["blue"],
        facecolor=light(C["blue"], 0.04),
    )

    y_a = 0.706
    h_a = 0.132
    draw_box(
        ax, 0.036, y_a, 0.122, h_a,
        "Espectro de\npotência\n256 valores\nem [0, 1]",
        light(C["grey"], 0.22), "#555555", fontsize=6.7, pad=0.004,
    )
    draw_box(
        ax, 0.186, y_a, 0.138, h_a,
        "Camada linear\n256 $\\rightarrow$ $H$ neurônios\n+ LeakyReLU\n($\\alpha = 0{,}01$)",
        light(C["blue"], 0.22), C["blue"], fontsize=6.35, pad=0.004,
    )
    draw_box(
        ax, 0.352, y_a, 0.134, h_a,
        "Camada de código\nLinear $H \\rightarrow C$ valores\n(sem ativação)",
        light(C["green"], 0.28), C["green"], lw=1.35, fontsize=6.3, pad=0.004,
    )
    draw_box(
        ax, 0.344, 0.625, 0.150, 0.046,
        "Vetor de características ($C$)",
        light(C["green"], 0.18), C["green"], lw=1.0, fontsize=6.25, pad=0.003,
    )
    draw_arrow(ax, (0.419, y_a - 0.005), (0.419, 0.675), color=C["green"], lw=1.15)

    draw_box(
        ax, 0.518, y_a, 0.136, h_a,
        "Camada linear\n$C \\rightarrow H$ neurônios\n+ LeakyReLU\n($\\alpha = 0{,}01$)",
        light(C["skyblue"], 0.26), C["blue"], fontsize=6.35, pad=0.004,
    )
    draw_box(
        ax, 0.680, y_a, 0.122, h_a,
        "Camada linear\n$H \\rightarrow 256$ valores\n(sem ativação)",
        light(C["skyblue"], 0.20), C["blue"], fontsize=6.35, pad=0.004,
    )
    draw_box(
        ax, 0.828, y_a, 0.136, h_a,
        "Reconstrução\n(256 valores)\n\nPerda: EQM\n(só no treino)",
        light(C["purple"], 0.18), C["purple"], fontsize=6.35, pad=0.004,
    )

    draw_arrow(ax, (0.163, y_a + h_a / 2), (0.181, y_a + h_a / 2))
    draw_arrow(ax, (0.329, y_a + h_a / 2), (0.347, y_a + h_a / 2))
    draw_arrow(ax, (0.491, y_a + h_a / 2), (0.513, y_a + h_a / 2), color="#555555", ls="--")
    draw_arrow(ax, (0.659, y_a + h_a / 2), (0.675, y_a + h_a / 2))
    draw_arrow(ax, (0.807, y_a + h_a / 2), (0.823, y_a + h_a / 2))

    draw_group_label(ax, 0.184, 0.488, 0.870, "Codificador", color=C["blue"])
    draw_group_label(ax, 0.516, 0.804, 0.870, "Decodificador (usado só no treino)", color="#444444")

    ax.text(
        0.097, 0.650,
        "apresentação direta\n($T = 1$, sem pulsos)",
        ha="center", va="center", fontsize=6.1, color="#555555",
    )

    # ── Panel (b): SNN-AE ──────────────────────────────────────────────────
    draw_panel_frame(
        ax,
        0.020,
        0.168,
        0.960,
        0.412,
        "(b) SNN-AE — autoencoder de pulsos com BPTT (9 perfis por sinal, inicialização He/Kaiming)",
        C["orange"],
        facecolor=light(C["orange"], 0.04),
    )

    y_b = 0.292
    h_b = 0.136

    draw_box(
        ax, 0.032, y_b, 0.086, h_b,
        "Espectro\nde potência\n256 valores\nem [0, 1]",
        light(C["grey"], 0.22), "#555555", fontsize=6.25, pad=0.004,
    )

    # Temporal coding group (3 stacked chips)
    ax.add_patch(
        FancyBboxPatch(
            (0.134, 0.244), 0.180, 0.232,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=light(C["yellow"], 0.22), edgecolor=C["orange"], linewidth=1.05, zorder=2,
        )
    )
    ax.text(0.224, 0.456, "Codificação temporal", ha="center", va="center", fontsize=6.35, color="#8a5a00", fontweight="bold", zorder=4)
    draw_box(ax, 0.142, 0.388, 0.164, 0.044, "poisson: 16 passos, $V_{th}=0{,}2$", "#ffffff", C["orange"], lw=0.85, fontsize=5.75, pad=0.003)
    draw_box(ax, 0.142, 0.328, 0.164, 0.044, "latency: 16 passos, $V_{th}=0{,}2$", "#ffffff", C["orange"], lw=0.85, fontsize=5.75, pad=0.003)
    draw_box(ax, 0.142, 0.268, 0.164, 0.044, "direct: 1 passo, $V_{th}=1{,}0$", "#ffffff", "#777777", lw=0.85, fontsize=5.75, pad=0.003)

    # Encoder hidden: Linear -> LIF (BPTT)
    draw_box(
        ax, 0.334, y_b, 0.120, h_b,
        "Camada linear\n256 $\\rightarrow$ $H$ neurônios\n+ neurônios LIF\n(BPTT)",
        light(C["orange"], 0.22), C["orange"], fontsize=6.15, pad=0.004,
    )
    draw_box(
        ax, 0.322, 0.188, 0.138, 0.056,
        "Reg. taxa de disparo\n$\\lambda = 0{,}5$, faixa $[0{,}10;\\,0{,}80]$",
        light(C["vermillion"], 0.16), C["vermillion"], lw=0.9, fontsize=5.65, pad=0.003,
    )
    draw_arrow(ax, (0.391, 0.248), (0.391, y_b - 0.005), color=C["vermillion"], lw=1.0, ls="--", head_len=4.0, head_w=2.4)

    # Encoder code + mean over T
    draw_box(
        ax, 0.474, y_b, 0.122, h_b,
        "Camada de código\nLinear $H \\rightarrow C$ valores\n(sem ativação)\n+ média nos $T$ passos",
        light(C["green"], 0.28), C["green"], lw=1.35, fontsize=6.05, pad=0.004,
    )
    draw_box(
        ax, 0.468, 0.192, 0.136, 0.046,
        "Vetor de características ($C$)",
        light(C["green"], 0.18), C["green"], lw=1.0, fontsize=5.85, pad=0.003,
    )
    draw_arrow(ax, (0.535, y_b - 0.005), (0.535, 0.243), color=C["green"], lw=1.15)

    # Decoder hidden: Linear -> LIF (BPTT)
    draw_box(
        ax, 0.620, y_b, 0.114, h_b,
        "Camada linear\n$C \\rightarrow H$ neurônios\n+ neurônios LIF\n(BPTT)",
        light(C["orange"], 0.14), C["orange"], fontsize=6.15, pad=0.004,
    )
    draw_box(
        ax, 0.752, y_b, 0.100, h_b,
        "Camada linear\n$H \\rightarrow 256$ valores\n(sem ativação)",
        light(C["orange"], 0.09), C["orange"], fontsize=6.1, pad=0.004,
    )
    draw_box(
        ax, 0.870, y_b, 0.096, h_b,
        "Reconstrução\n(256 valores)\n\nPerda: EQM",
        light(C["purple"], 0.18), C["purple"], fontsize=6.15, pad=0.004,
    )

    draw_arrow(ax, (0.122, y_b + h_b / 2), (0.132, y_b + h_b / 2))
    draw_arrow(ax, (0.317, y_b + h_b / 2), (0.329, y_b + h_b / 2))
    draw_arrow(ax, (0.459, y_b + h_b / 2), (0.469, y_b + h_b / 2))
    draw_arrow(ax, (0.601, y_b + h_b / 2), (0.615, y_b + h_b / 2), color="#555555", ls="--")
    draw_arrow(ax, (0.739, y_b + h_b / 2), (0.747, y_b + h_b / 2))
    draw_arrow(ax, (0.857, y_b + h_b / 2), (0.865, y_b + h_b / 2))

    draw_group_label(ax, 0.332, 0.598, 0.494, "Codificador pulsante", color="#9c6500")
    draw_group_label(ax, 0.618, 0.854, 0.494, "Decodificador (só no treino)", color="#444444")

    ax.text(
        0.790, 0.214,
        "LIF inicial: resistência $R = 1$, capacitância $C_{\\mathrm{mem}} = 1$, passo $\\Delta t = 1$;\nestado de membrana reiniciado 1 vez por amostra.",
        ha="center", va="center", fontsize=5.85, color="#555555", linespacing=1.22,
    )

    # ── Bottom strip: profile size variations & quick glossary ─────────────
    ax.text(
        0.028, 0.118,
        "Tamanhos testados\n(razão $H : C = 2 : 1$):",
        ha="left", va="center", fontsize=6.7, color="#222222", fontweight="bold",
    )
    draw_box(ax, 0.206, 0.094, 0.194, 0.048, "tiny: $H=16,\\ C=8$", light(C["skyblue"], 0.26), C["blue"], fontsize=6.8, pad=0.004)
    draw_box(ax, 0.422, 0.094, 0.194, 0.048, "small: $H=32,\\ C=16$", light(C["blue"], 0.20), C["blue"], fontsize=6.8, pad=0.004)
    draw_box(ax, 0.638, 0.094, 0.194, 0.048, "base: $H=64,\\ C=32$", light(C["purple"], 0.22), C["purple"], fontsize=6.8, pad=0.004)
    draw_box(ax, 0.854, 0.094, 0.122, 0.048, "Adam $10^{-3}$,\n100 épocas, lote 32", light(C["grey"], 0.16), "#666666", fontsize=5.85, pad=0.003)

    ax.text(
        0.50,
        0.056,
        "$H$ = número de neurônios na camada oculta; $C$ = dimensão da camada de código (vetor extraído); $T$ = número de passos de tempo.",
        ha="center",
        va="center",
        fontsize=6.4,
        color="#333333",
    )
    ax.text(
        0.50,
        0.027,
        "$V_{th}$ = limiar de disparo do neurônio LIF; EQM = erro quadrático médio; $\\alpha = 0{,}01$ = inclinação negativa da LeakyReLU; $\\lambda = 0{,}5$ = peso da regularização de disparo.",
        ha="center",
        va="center",
        fontsize=6.25,
        color="#555555",
    )

    out = HERE / "autoencoderArchitectures.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")


def build_classifiers(C):
    fig, ax = new_canvas((10.2, 6.7))

    # Shared horizontal layout for perfect alignment between (a) and (b)
    x_in, w_in = 0.028, 0.112
    x_st, w_st = 0.158, 0.214
    x_rb, w_rb = 0.398, 0.284
    x_ou, w_ou = 0.702, 0.140
    x_rd, w_rd = 0.858, 0.114

    # ── Panel (a): DSNN ────────────────────────────────────────────────────
    draw_panel_frame(
        ax,
        0.018,
        0.556,
        0.964,
        0.412,
        "(a) DSNN — rede residual de pulsos (proposta; pesos iniciais He/Kaiming com a semente do experimento)",
        C["blue"],
        facecolor=light(C["blue"], 0.04),
    )

    y_a = 0.654
    h_a = 0.138
    py_a = y_a + h_a / 2

    # Input
    draw_box(
        ax, x_in, y_a, w_in, h_a,
        "Entrada\n$d$ características\n(ex.: 96 na voz)\n\nrepetida em\n$T = 16$ passos",
        light(C["grey"], 0.22), "#555555", fontsize=6.15, pad=0.004,
    )

    # Input stage
    ax.add_patch(
        FancyBboxPatch(
            (x_st, 0.626), w_st, 0.198,
            boxstyle="round,pad=0.003,rounding_size=0.013",
            facecolor=light(C["blue"], 0.09), edgecolor=C["blue"], linewidth=1.0, zorder=2,
        )
    )
    ax.text(x_st + w_st / 2, 0.842, "Estágio de entrada", ha="center", va="center", fontsize=6.7, color=C["blue"], fontweight="bold")
    draw_box(ax, x_st + 0.008, y_a + 0.012, 0.068, h_a - 0.024, "Linear\n$d \\rightarrow H$\nneurônios", "#ffffff", C["blue"], fontsize=6.05, pad=0.003)
    draw_box(ax, x_st + 0.084, y_a + 0.012, 0.058, h_a - 0.024, "TDBN*\nescala\n$\\alpha = 1$", light(C["orange"], 0.20), C["orange"], ls="--", lw=1.05, fontsize=5.8, pad=0.003)
    draw_box(ax, x_st + 0.150, y_a + 0.012, 0.056, h_a - 0.024, "LIF\nlimiar\n$V_{th} = 1$", light(C["orange"], 0.30), C["vermillion"], fontsize=5.8, pad=0.003)
    draw_arrow(ax, (x_st + 0.078, py_a), (x_st + 0.082, py_a), head_len=3.0, head_w=2.0)
    draw_arrow(ax, (x_st + 0.144, py_a), (x_st + 0.148, py_a), head_len=3.0, head_w=2.0)

    # Residual block frame (B in {0, 1, 2})
    by_a, bh_a = 0.614, 0.268
    ax.add_patch(
        FancyBboxPatch(
            (x_rb, by_a), w_rb, bh_a,
            boxstyle="round,pad=0.003,rounding_size=0.015",
            facecolor=light(C["green"], 0.09), edgecolor=C["green"], linewidth=1.25, zorder=2,
        )
    )
    ax.text(
        x_rb + w_rb / 2, by_a + bh_a + 0.020,
        "Bloco residual — repetido $B \\in \\{0, 1, 2\\}$ vezes",
        ha="center", va="center", fontsize=6.65, color=C["green"], fontweight="bold",
    )
    draw_box(ax, x_rb + 0.014, y_a + 0.012, 0.078, h_a - 0.024, "Linear\nmantém\n$H$ neurônios", "#ffffff", C["green"], fontsize=5.95, pad=0.003)
    draw_box(ax, x_rb + 0.100, y_a + 0.012, 0.060, h_a - 0.024, "TDBN*\nescala\n$\\alpha = 1$", light(C["orange"], 0.20), C["orange"], ls="--", lw=1.05, fontsize=5.8, pad=0.003)
    draw_box(ax, x_rb + 0.168, y_a + 0.012, 0.058, h_a - 0.024, "LIF\nlimiar\n$V_{th} = 1$", light(C["orange"], 0.30), C["vermillion"], fontsize=5.8, pad=0.003)
    draw_arrow(ax, (x_rb + 0.094, py_a), (x_rb + 0.098, py_a), head_len=3.0, head_w=2.0)
    draw_arrow(ax, (x_rb + 0.162, py_a), (x_rb + 0.166, py_a), head_len=3.0, head_w=2.0)

    # Plus node and identity skip arc above
    px = x_rb + 0.256
    tap_x = x_rb - 0.012
    draw_plus_node(ax, px, py_a, 0.015, 0.024, ec=C["green"], fc="#ffffff", lw=1.25)
    draw_arrow(ax, (x_rb + 0.228, py_a), (px - 0.017, py_a), color=C["green"], head_len=3.4, head_w=2.2)

    skip_y_a = 0.834
    ax.plot([tap_x, tap_x, px, px], [py_a, skip_y_a, skip_y_a, py_a + 0.030], color=C["green"], lw=1.35, zorder=4)
    ax.scatter([tap_x], [py_a], s=14, color=C["green"], zorder=5)
    draw_arrow(ax, (px, py_a + 0.042), (px, py_a + 0.025), color=C["green"], lw=1.35, head_len=3.8, head_w=2.5)
    ax.text((tap_x + px) / 2, skip_y_a + 0.020, "atalho identidade: soma entrada e saída do bloco", ha="center", va="center", fontsize=6.0, color=C["green"])

    # Output stage
    ax.add_patch(
        FancyBboxPatch(
            (x_ou, 0.626), w_ou, 0.198,
            boxstyle="round,pad=0.003,rounding_size=0.013",
            facecolor=light(C["purple"], 0.10), edgecolor=C["purple"], linewidth=1.0, zorder=2,
        )
    )
    ax.text(x_ou + w_ou / 2, 0.842, "Estágio de saída", ha="center", va="center", fontsize=6.7, color=C["purple"], fontweight="bold")
    draw_box(ax, x_ou + 0.008, y_a + 0.012, 0.062, h_a - 0.024, "Linear\n$H \\rightarrow N$\nlocutores", "#ffffff", C["purple"], fontsize=5.95, pad=0.003)
    draw_box(ax, x_ou + 0.078, y_a + 0.012, 0.054, h_a - 0.024, "Média\nnos 16\npassos", light(C["purple"], 0.24), C["purple"], fontsize=5.8, pad=0.003)
    draw_arrow(ax, (x_ou + 0.072, py_a), (x_ou + 0.076, py_a), head_len=3.0, head_w=2.0)

    # Verification readout
    draw_box(
        ax, x_rd, y_a, w_rd, h_a,
        "Vetor final\n($N$ valores)\n\ncomparado ao\ncadastro pelo\ncosseno",
        light(C["purple"], 0.22), C["purple"], fontsize=6.05, pad=0.004,
    )

    draw_arrow(ax, (x_in + w_in + 0.004, py_a), (x_st - 0.002, py_a))
    draw_arrow(ax, (x_st + w_st + 0.002, py_a), (x_rb + 0.012, py_a))
    draw_arrow(ax, (px + 0.016, py_a), (x_ou - 0.002, py_a))
    draw_arrow(ax, (x_ou + w_ou + 0.002, py_a), (x_rd - 0.004, py_a))

    ax.text(
        0.50, 0.586,
        "*TDBN (borda tracejada laranja): desligada na grade principal; ligada apenas na ablação pftdbn.",
        ha="center", va="center", fontsize=6.25, color="#8a5a00",
    )

    # ── Panel (b): Twin ANN ────────────────────────────────────────────────
    draw_panel_frame(
        ax,
        0.018,
        0.168,
        0.964,
        0.364,
        "(b) ANN gêmea — controle não pulsante (mesmo grafo e mesmos pesos iniciais da DSNN)",
        "#4d4d4d",
        facecolor="#f7f7f7",
    )

    y_b = 0.236
    h_b = 0.132
    py_b = y_b + h_b / 2

    # Input
    draw_box(
        ax, x_in, y_b, w_in, h_b,
        "Entrada\n$d$ características\n(ex.: 96 na voz)\n\npassagem única",
        light(C["grey"], 0.22), "#555555", fontsize=6.15, pad=0.004,
    )

    # Input stage (same outer width as DSNN)
    ax.add_patch(
        FancyBboxPatch(
            (x_st, 0.208), w_st, 0.192,
            boxstyle="round,pad=0.003,rounding_size=0.013",
            facecolor=light(C["skyblue"], 0.16), edgecolor=C["blue"], linewidth=1.0, zorder=2,
        )
    )
    ax.text(x_st + w_st / 2, 0.418, "Estágio de entrada", ha="center", va="center", fontsize=6.7, color=C["blue"], fontweight="bold")
    draw_box(ax, x_st + 0.010, y_b + 0.012, 0.094, h_b - 0.024, "Camada linear\n$d \\rightarrow H$ neurônios", "#ffffff", C["blue"], fontsize=6.05, pad=0.003)
    draw_box(ax, x_st + 0.114, y_b + 0.012, 0.090, h_b - 0.024, "Ativação ReLU\n(sem pulsos)", light(C["skyblue"], 0.30), C["blue"], fontsize=6.05, pad=0.003)
    draw_arrow(ax, (x_st + 0.106, py_b), (x_st + 0.112, py_b), head_len=3.2, head_w=2.1)

    # Residual block
    by_b, bh_b = 0.200, 0.244
    ax.add_patch(
        FancyBboxPatch(
            (x_rb, by_b), w_rb, bh_b,
            boxstyle="round,pad=0.003,rounding_size=0.015",
            facecolor=light(C["green"], 0.08), edgecolor=C["green"], linewidth=1.2, zorder=2,
        )
    )
    ax.text(
        x_rb + w_rb / 2, by_b + bh_b + 0.019,
        "Bloco residual — repetido $B \\in \\{0, 1, 2\\}$ vezes",
        ha="center", va="center", fontsize=6.6, color=C["green"], fontweight="bold",
    )
    draw_box(ax, x_rb + 0.014, y_b + 0.012, 0.114, h_b - 0.024, "Camada linear\nmantém $H$ neurônios", "#ffffff", C["green"], fontsize=6.0, pad=0.003)
    draw_box(ax, x_rb + 0.138, y_b + 0.012, 0.088, h_b - 0.024, "Ativação ReLU\n(sem pulsos)", light(C["skyblue"], 0.30), C["blue"], fontsize=6.0, pad=0.003)
    draw_arrow(ax, (x_rb + 0.130, py_b), (x_rb + 0.136, py_b), head_len=3.2, head_w=2.1)

    draw_plus_node(ax, px, py_b, 0.015, 0.024, ec=C["green"], fc="#ffffff", lw=1.25)
    draw_arrow(ax, (x_rb + 0.228, py_b), (px - 0.017, py_b), color=C["green"], head_len=3.4, head_w=2.2)

    skip_y_b = 0.402
    ax.plot([tap_x, tap_x, px, px], [py_b, skip_y_b, skip_y_b, py_b + 0.030], color=C["green"], lw=1.35, zorder=4)
    ax.scatter([tap_x], [py_b], s=14, color=C["green"], zorder=5)
    draw_arrow(ax, (px, py_b + 0.042), (px, py_b + 0.025), color=C["green"], lw=1.35, head_len=3.8, head_w=2.5)
    ax.text((tap_x + px) / 2, skip_y_b + 0.019, "atalho identidade: soma entrada e saída do bloco", ha="center", va="center", fontsize=6.0, color=C["green"])

    # Output stage
    ax.add_patch(
        FancyBboxPatch(
            (x_ou, 0.208), w_ou, 0.192,
            boxstyle="round,pad=0.003,rounding_size=0.013",
            facecolor=light(C["purple"], 0.10), edgecolor=C["purple"], linewidth=1.0, zorder=2,
        )
    )
    ax.text(x_ou + w_ou / 2, 0.418, "Estágio de saída", ha="center", va="center", fontsize=6.7, color=C["purple"], fontweight="bold")
    draw_box(ax, x_ou + 0.010, y_b + 0.012, 0.120, h_b - 0.024, "Camada linear\n$H \\rightarrow N$ locutores\n(saída única)", "#ffffff", C["purple"], fontsize=6.05, pad=0.003)

    # Verification readout
    draw_box(
        ax, x_rd, y_b, w_rd, h_b,
        "Vetor final\n($N$ valores)\n\ncomparado ao\ncadastro pelo\ncosseno",
        light(C["purple"], 0.22), C["purple"], fontsize=6.05, pad=0.004,
    )

    draw_arrow(ax, (x_in + w_in + 0.004, py_b), (x_st - 0.002, py_b))
    draw_arrow(ax, (x_st + w_st + 0.002, py_b), (x_rb + 0.012, py_b))
    draw_arrow(ax, (px + 0.016, py_b), (x_ou - 0.002, py_b))
    draw_arrow(ax, (x_ou + w_ou + 0.002, py_b), (x_rd - 0.004, py_b))

    # ── Bottom strip: profile variations + symbol glossary ─────────────────
    draw_box(ax, 0.020, 0.094, 0.228, 0.050, "Entrada $d$: 96 (voz), 24 ou 48 (EEG)", light(C["grey"], 0.20), "#555555", fontsize=6.25, pad=0.003)
    draw_box(ax, 0.262, 0.094, 0.232, 0.050, "Largura $H \\in \\{64, 128, 256\\}$ neurônios", light(C["blue"], 0.20), C["blue"], fontsize=6.25, pad=0.003)
    draw_box(ax, 0.508, 0.094, 0.238, 0.050, "Blocos $B \\in \\{0, 1, 2\\}$ (fixa: $H=128, B=1$)", light(C["green"], 0.22), C["green"], fontsize=6.2, pad=0.003)
    draw_box(ax, 0.760, 0.094, 0.220, 0.050, "Saída $N$: 15 (Pressel Coretto) ou 45 (BIOMEX)", light(C["purple"], 0.20), C["purple"], fontsize=6.15, pad=0.003)

    ax.text(
        0.50,
        0.056,
        "*TDBN (normalização dependente do limiar, fator de escala $\\alpha = 1$): desligada na grade principal; ligada apenas na ablação pftdbn.",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#333333",
    )
    ax.text(
        0.50,
        0.027,
        "$V_{th} = 1$: limiar de disparo do neurônio LIF. A DSNN e a ANN gêmea usam as mesmas camadas lineares e os mesmos pesos iniciais.",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#555555",
    )

    out = HERE / "classifierArchitectures.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")


def main():
    tps.apply()
    C = tps.OKABE
    build_autoencoders(C)
    build_classifiers(C)


if __name__ == "__main__":
    main()
