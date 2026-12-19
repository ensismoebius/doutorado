"""Generate four standalone figures for Section 1.4 (Questoes de pesquisa).

Outputs ``images/researchQuestion1.pdf`` .. ``images/researchQuestion4.pdf``.
Run from ``documentation/00-thesis/monography``:
    ~/.venv/bin/python images/generate_research_questions_figure.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


def mel(f: float) -> float:
    return 2595.0 * math.log10(1.0 + f / 700.0)


def bark(f: float) -> float:
    return 13.0 * math.atan(0.00076 * f) + 3.5 * math.atan((f / 7500.0) ** 2)


def group_subbands(scale_fn, n_bins: int, n_sub: int = 16, f_nyq: float = 22050.0):
    df = f_nyq / n_sub
    s_nyq = scale_fn(f_nyq)
    groups: dict[int, list[int]] = {}
    for k in range(1, n_sub + 1):
        fk = (k - 0.5) * df
        b = int(math.floor(scale_fn(fk) / s_nyq * n_bins)) + 1
        groups.setdefault(b, []).append(k)
    return [groups[b] for b in sorted(groups)]


def light(color_tuple, alpha=0.22):
    return tuple(alpha * c + (1.0 - alpha) * 1.0 for c in color_tuple)


def new_canvas(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.97, bottom=0.03)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.006, 0.018),
            0.988,
            0.964,
            boxstyle="round,pad=0.004,rounding_size=0.025",
            facecolor="#fbfbfb",
            edgecolor="#d0d0d0",
            linewidth=0.9,
            zorder=0,
        )
    )
    return fig, ax


def draw_box(ax, x, y, w, h, text, fc, ec="#222222", tc="#111111", lw=1.1, fontsize=8.4, pad=0.010):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.022",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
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
        linespacing=1.22,
    )


def draw_arrow(ax, p0, p1, color="#333333", lw=1.25):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linewidth=lw,
        color=color,
        mutation_scale=1.0,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)


def build_rq1(C):
    lin_groups = [[k] for k in range(1, 17)]
    mel_groups = group_subbands(mel, n_bins=20)
    bark_groups = group_subbands(bark, n_bins=24)

    assert len(lin_groups) == 16, f"Expected 16 linear groups, got {len(lin_groups)}"
    assert len(mel_groups) == 11, f"Expected 11 Mel groups, got {len(mel_groups)}"
    assert len(bark_groups) == 9, f"Expected 9 Bark groups, got {len(bark_groups)}"

    fig, ax = new_canvas((8.6, 2.95))
    grp_palette = [C["blue"], C["skyblue"], C["orange"], C["green"]]
    rows = [
        ("Linear\n(16 grupos)", lin_groups, 0.67),
        ("Mel\n(11 grupos)", mel_groups, 0.43),
        ("Bark\n(9 grupos)", bark_groups, 0.19),
    ]
    x0, total_w, bh = 0.16, 0.80, 0.15
    unit = total_w / 16.0

    for label, groups, y in rows:
        ax.text(x0 - 0.02, y + bh / 2, label, ha="right", va="center", fontsize=8.8, color="#111111")
        for g_idx, g in enumerate(groups):
            gx = x0 + (g[0] - 1) * unit
            gw = len(g) * unit
            fc = grp_palette[g_idx % len(grp_palette)]
            rect = FancyBboxPatch(
                (gx + 0.002, y),
                gw - 0.004,
                bh,
                boxstyle="round,pad=0.0,rounding_size=0.01",
                facecolor=light(fc, 0.34),
                edgecolor=fc,
                linewidth=1.1,
            )
            ax.add_patch(rect)
            txt = str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}"
            ax.text(gx + gw / 2, y + bh / 2, txt, ha="center", va="center", fontsize=7.8, color="#111111")

    ax.plot([x0, x0 + total_w], [0.125, 0.125], color="#333333", lw=1.0)
    for k, lbl in [(0, "0 kHz"), (4, "5,5 kHz"), (8, "11,0 kHz"), (12, "16,5 kHz"), (16, "22,05 kHz")]:
        tx = x0 + k * unit
        ax.plot([tx, tx], [0.108, 0.125], color="#333333", lw=1.0)
        ax.text(tx, 0.065, lbl, ha="center", va="center", fontsize=7.8, color="#333333")

    ax.text(
        x0 + total_w / 2,
        0.905,
        "16 sub-bandas DTWPT de igual largura (1378,1 Hz cada; cores alternam entre grupos)",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#444444",
    )

    out = HERE / "researchQuestion1.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")
    print(f"  Mel groups ({len(mel_groups)}): {mel_groups}")
    print(f"  Bark groups ({len(bark_groups)}): {bark_groups}")


def build_rq2(C):
    fig, ax = new_canvas((8.6, 2.85))

    # Top row: Categoria 1
    ax.text(0.04, 0.85, "Categoria 1 (energias diretas)", ha="left", va="center", fontsize=9.0, color=C["blue"])
    draw_box(ax, 0.04, 0.60, 0.24, 0.16, "Energias dos\ngrupos", light(C["blue"], 0.25), C["blue"], fontsize=8.4, pad=0.008)
    draw_box(ax, 0.34, 0.60, 0.36, 0.16, "Outros 5 descritores\n(ZCR, entropia, Teager, jitter, shimmer)", light(C["grey"], 0.20), "#666666", fontsize=7.9, pad=0.008)
    draw_box(ax, 0.76, 0.60, 0.20, 0.16, "Vetor de\ncaracterísticas", light(C["green"], 0.22), C["green"], fontsize=8.2, pad=0.008)
    draw_arrow(ax, (0.292, 0.68), (0.328, 0.68))
    draw_arrow(ax, (0.712, 0.68), (0.748, 0.68))
    ax.text(0.31, 0.735, "+", ha="center", va="center", fontsize=10.0, color="#333333")

    # Bottom row: Categoria 2
    ax.text(0.04, 0.45, "Categoria 2 (etapa cepstral: LFCC, MFCC ou BFCC)", ha="left", va="center", fontsize=9.0, color=C["orange"])
    draw_box(ax, 0.04, 0.19, 0.15, 0.16, "Energias\ndos grupos", light(C["blue"], 0.25), C["blue"], fontsize=7.9, pad=0.006)
    draw_box(ax, 0.23, 0.19, 0.12, 0.16, "log\n+ DCT", light(C["orange"], 0.32), C["orange"], fontsize=8.2, pad=0.006)
    draw_box(ax, 0.39, 0.19, 0.17, 0.16, "Coeficientes\ncepstrais", light(C["orange"], 0.20), C["orange"], fontsize=7.9, pad=0.006)
    draw_box(ax, 0.61, 0.19, 0.16, 0.16, "Mesmos 5\ndescritores", light(C["grey"], 0.20), "#666666", fontsize=7.8, pad=0.006)
    draw_box(ax, 0.81, 0.19, 0.15, 0.16, "Vetor\nCat. 2", light(C["green"], 0.22), C["green"], fontsize=8.0, pad=0.006)
    draw_arrow(ax, (0.198, 0.27), (0.222, 0.27))
    draw_arrow(ax, (0.358, 0.27), (0.382, 0.27))
    draw_arrow(ax, (0.568, 0.27), (0.602, 0.27))
    draw_arrow(ax, (0.778, 0.27), (0.802, 0.27))
    ax.text(0.585, 0.325, "+", ha="center", va="center", fontsize=10.0, color="#333333")

    ax.text(
        0.50,
        0.08,
        "Em cada par, apenas as energias mudam; os outros 5 descritores permanecem iguais.",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#444444",
    )

    out = HERE / "researchQuestion2.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")


def build_rq3(C):
    fig, ax = new_canvas((8.6, 2.85))
    draw_box(ax, 0.04, 0.70, 0.34, 0.18, "Manual (Cat. 1 e Cat. 2)\nDTWPT + descritores", light(C["blue"], 0.24), C["blue"], fontsize=8.4)
    draw_box(ax, 0.04, 0.43, 0.34, 0.18, "Autoencoders (Cat. 3)\nSNN-AE e ANN-AE (espectro)", light(C["orange"], 0.24), C["orange"], fontsize=8.2)
    draw_box(ax, 0.04, 0.16, 0.34, 0.18, "Referência linear\nPCA (espectro)", light(C["purple"], 0.24), C["purple"], fontsize=8.4)

    draw_box(ax, 0.47, 0.38, 0.21, 0.28, "Fase 00\n\nOrdenação por\n$D_{\\mathrm{penalizado}}$", light(C["skyblue"], 0.26), C["blue"], fontsize=8.4)
    draw_box(ax, 0.75, 0.38, 0.21, 0.28, "Fase 01\n\nClassificador\n(EER)", light(C["green"], 0.24), C["green"], fontsize=8.4)

    draw_arrow(ax, (0.394, 0.79), (0.456, 0.57))
    draw_arrow(ax, (0.394, 0.52), (0.456, 0.52))
    draw_arrow(ax, (0.394, 0.25), (0.456, 0.47))
    draw_arrow(ax, (0.694, 0.52), (0.736, 0.52))

    ax.text(
        0.50,
        0.075,
        "Na Fase 01, o melhor extrator de cada família vai ao mesmo classificador.",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#444444",
    )

    out = HERE / "researchQuestion3.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")


def build_rq4(C):
    fig, ax = new_canvas((9.4, 3.85))

    def draw_chip_grid(x0, y_top, words, fc, ec):
        # 2 rows: top 3 short/vowel chips, bottom 2 command chips (or auto-balanced widths)
        row1 = words[:3]
        row2 = words[3:]
        ch = 0.090
        gap_x = 0.012
        # row 1
        w1 = [0.063 if len(w) <= 3 else 0.086 for w in row1]
        total1 = sum(w1) + gap_x * (len(row1) - 1)
        cx = x0 - total1 / 2
        for w, lbl in zip(w1, row1):
            draw_box(ax, cx, y_top, w, ch, lbl, light(fc, 0.34), ec, fontsize=7.0, lw=0.95, pad=0.002)
            cx += w + gap_x
        # row 2
        w2 = [0.096 if len(w) <= 7 else 0.106 for w in row2]
        total2 = sum(w2) + gap_x * (len(row2) - 1)
        cx = x0 - total2 / 2
        for w, lbl in zip(w2, row2):
            draw_box(ax, cx, y_top - 0.112, w, ch, lbl, light(fc, 0.34), ec, fontsize=7.0, lw=0.95, pad=0.002)
            cx += w + gap_x

    # 1. Treino (fixo) — left
    tx, ty, tw, th = 0.025, 0.30, 0.255, 0.44
    ax.add_patch(
        FancyBboxPatch(
            (tx, ty), tw, th,
            boxstyle="round,pad=0.006,rounding_size=0.024",
            facecolor=light(C["blue"], 0.12), edgecolor=C["blue"], linewidth=1.25,
        )
    )
    ax.text(tx + tw / 2, ty + th - 0.055, "1. Treino (fixo)", ha="center", va="center", fontsize=8.3, color=C["blue"], fontweight="bold")
    ax.text(tx + tw / 2, ty + th - 0.115, "12 locutores de treino", ha="center", va="center", fontsize=7.1, color="#333333")
    draw_chip_grid(tx + tw / 2, ty + 0.165, ["/a/", "/e/", "arriba", "abajo", "derecha"], C["blue"], C["blue"])

    # 2. Mesmo classificador treinado — center
    cx, cy, cw, ch = 0.315, 0.405, 0.128, 0.23
    draw_box(ax, cx, cy, cw, ch, "Mesmo\nclassificador\ntreinado", light(C["purple"], 0.24), C["purple"], fontsize=7.6, lw=1.25, pad=0.006)
    draw_arrow(ax, (tx + tw + 0.008, 0.52), (cx - 0.009, 0.52))

    # 3a. Teste: estímulos vistos — upper middle-right
    sx, sw, sh = 0.480, 0.268, 0.36
    y_top_box = 0.56
    ax.add_patch(
        FancyBboxPatch(
            (sx, y_top_box), sw, sh,
            boxstyle="round,pad=0.005,rounding_size=0.024",
            facecolor=light(C["green"], 0.12), edgecolor=C["green"], linewidth=1.25,
        )
    )
    ax.text(sx + sw / 2, y_top_box + sh - 0.050, "2a. Estímulos vistos", ha="center", va="center", fontsize=8.1, color=C["green"], fontweight="bold")
    ax.text(sx + sw / 2, y_top_box + sh - 0.102, "dep. de texto · locutores novos", ha="center", va="center", fontsize=6.6, color="#333333")
    draw_chip_grid(sx + sw / 2, y_top_box + 0.132, ["/a/", "/e/", "arriba", "abajo", "derecha"], C["green"], C["green"])

    # 3b. Teste: estímulos não vistos — lower middle-right
    y_bot_box = 0.12
    ax.add_patch(
        FancyBboxPatch(
            (sx, y_bot_box), sw, sh,
            boxstyle="round,pad=0.005,rounding_size=0.024",
            facecolor=light(C["orange"], 0.13), edgecolor=C["orange"], linewidth=1.25,
        )
    )
    ax.text(sx + sw / 2, y_bot_box + sh - 0.050, "2b. Estímulos não vistos", ha="center", va="center", fontsize=8.1, color=C["orange"], fontweight="bold")
    ax.text(sx + sw / 2, y_bot_box + sh - 0.102, "indep. de texto · mesmos locutores", ha="center", va="center", fontsize=6.5, color="#333333")
    draw_chip_grid(sx + sw / 2, y_bot_box + 0.132, ["/i/", "/o/", "/u/", "adelante", "atrás"], C["orange"], C["orange"])

    # Arrows from classifier to both test branches
    draw_arrow(ax, (cx + cw + 0.008, 0.565), (sx - 0.009, y_top_box + sh / 2))
    draw_arrow(ax, (cx + cw + 0.008, 0.475), (sx - 0.009, y_bot_box + sh / 2))

    # 4. EER badges + final comparison box — far right
    ex, ew, eh = 0.778, 0.088, 0.14
    draw_box(ax, ex, y_top_box + sh / 2 - eh / 2, ew, eh, "EER\n(vistos)", light(C["green"], 0.28), C["green"], fontsize=7.0, pad=0.004)
    draw_box(ax, ex, y_bot_box + sh / 2 - eh / 2, ew, eh, "EER\n(não vistos)", light(C["orange"], 0.28), C["orange"], fontsize=6.7, pad=0.004)
    draw_arrow(ax, (sx + sw + 0.007, y_top_box + sh / 2), (ex - 0.006, y_top_box + sh / 2))
    draw_arrow(ax, (sx + sw + 0.007, y_bot_box + sh / 2), (ex - 0.006, y_bot_box + sh / 2))

    dx, dy, dw, dh = 0.892, 0.39, 0.086, 0.26
    draw_box(ax, dx, dy, dw, dh, "Diferença\nde EER\n\n(efeito do\nestímulo)", light(C["vermillion"], 0.24), C["vermillion"], fontsize=6.5, lw=1.2, pad=0.004)
    draw_arrow(ax, (ex + ew + 0.006, y_top_box + sh / 2), (dx - 0.005, dy + dh * 0.70))
    draw_arrow(ax, (ex + ew + 0.006, y_bot_box + sh / 2), (dx - 0.005, dy + dh * 0.30))

    # Footer strip
    ax.text(
        0.50,
        0.055,
        "Treino e locutores de teste são idênticos nos dois cenários; muda apenas se a palavra de teste apareceu no treino (7 fontes de sinal).",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#444444",
    )

    out = HERE / "researchQuestion4.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"WROTE {out}")


def main():
    tps.apply()
    C = tps.OKABE
    build_rq1(C)
    build_rq2(C)
    build_rq3(C)
    build_rq4(C)


if __name__ == "__main__":
    main()
