"""Generate the comparative diagram for early vs. late fusion in Chapter 3.

Outputs ``images/fusionComparison.pdf``. Run from ``documentation/00-thesis/monography``:
    ~/.venv/bin/python images/generate_fusion_comparison_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


def light(color_tuple, alpha=0.22):
    return tuple(alpha * c + (1.0 - alpha) * 1.0 for c in color_tuple)


def draw_box(ax, x, y, w, h, text, fc, ec, fontsize=8.0, lw=1.15, pad=0.008):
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
        color="#111111",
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


def main():
    tps.apply()
    C = tps.OKABE

    # Verify exact EEG sample fractions stated in the thesis
    frac_coretto = 24576 / (176400 + 24576)
    frac_biomex = 28672 / (44100 + 28672)
    assert abs(frac_coretto - 0.122283) < 1e-4, f"Unexpected Coretto fraction: {frac_coretto}"
    assert abs(frac_biomex - 0.394) < 1e-3, f"Unexpected BIOMEX fraction: {frac_biomex}"

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 5.7))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.09, hspace=0.28)

    titles = [
        (axes[0], "(a) Fusão precoce (nível de sinal bruto, antes da extração)"),
        (axes[1], "(b) Fusão tardia (nível de características, após a extração)"),
    ]
    for ax, title in titles:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5, pad=6, color="#111111", loc="left")
        ax.add_patch(
            FancyBboxPatch(
                (0.005, 0.03),
                0.990,
                0.93,
                boxstyle="round,pad=0.004,rounding_size=0.025",
                facecolor="#fbfbfb",
                edgecolor="#d0d0d0",
                linewidth=0.9,
                zorder=0,
            )
        )

    # ── Panel (a): Fusao precoce ───────────────────────────────────────────
    ax = axes[0]
    # Inputs
    draw_box(ax, 0.03, 0.60, 0.17, 0.24, "Voz\n(sinal bruto, 44,1 kHz)", light(C["blue"], 0.26), C["blue"], fontsize=7.9)
    draw_box(ax, 0.03, 0.20, 0.17, 0.24, "EEG\n(sinal bruto, 1024 Hz)", light(C["orange"], 0.26), C["orange"], fontsize=7.9)

    # Concatenation of raw signals
    draw_box(
        ax,
        0.255,
        0.37,
        0.185,
        0.30,
        "Concatenação\ndos sinais brutos",
        light(C["vermillion"], 0.24),
        C["vermillion"],
        fontsize=8.0,
    )
    ax.text(
        0.3475,
        0.19,
        f"sem reamostragem;\nEEG = {frac_coretto*100:.1f}% (Pressel Coretto) ou\n{frac_biomex*100:.1f}% (BIOMEX-DB)".replace(".", ","),
        ha="center",
        va="center",
        fontsize=6.9,
        color="#444444",
        linespacing=1.22,
    )

    # Single extractor
    draw_box(
        ax,
        0.495,
        0.37,
        0.135,
        0.30,
        "Extrator\núnico",
        light(C["skyblue"], 0.30),
        C["blue"],
        fontsize=8.0,
    )
    ax.text(
        0.5625,
        0.22,
        "taxa nominal\nde 44,1 kHz",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#444444",
        linespacing=1.22,
    )

    # Combined vector
    draw_box(
        ax,
        0.68,
        0.37,
        0.135,
        0.30,
        "Vetor conjunto\nde características",
        light(C["green"], 0.24),
        C["green"],
        fontsize=7.6,
    )

    # Classifier
    draw_box(
        ax,
        0.865,
        0.37,
        0.11,
        0.30,
        "Classificador\n(DSNN / controle)",
        light(C["purple"], 0.24),
        C["purple"],
        fontsize=7.3,
    )

    draw_arrow(ax, (0.212, 0.72), (0.244, 0.56))
    draw_arrow(ax, (0.212, 0.32), (0.244, 0.48))
    draw_arrow(ax, (0.451, 0.52), (0.484, 0.52))
    draw_arrow(ax, (0.641, 0.52), (0.669, 0.52))
    draw_arrow(ax, (0.826, 0.52), (0.854, 0.52))

    # ── Panel (b): Fusao tardia ────────────────────────────────────────────
    ax = axes[1]
    # Voice branch
    draw_box(ax, 0.03, 0.60, 0.17, 0.24, "Voz\n(sinal bruto, 44,1 kHz)", light(C["blue"], 0.26), C["blue"], fontsize=7.9)
    draw_box(ax, 0.255, 0.60, 0.16, 0.24, "Extrator\n(taxa nativa: 44,1 kHz)", light(C["skyblue"], 0.30), C["blue"], fontsize=7.5)
    draw_box(ax, 0.465, 0.60, 0.135, 0.24, "Vetor de\ncaracterísticas\nda voz", light(C["green"], 0.24), C["green"], fontsize=7.4)

    # EEG branch
    draw_box(ax, 0.03, 0.20, 0.17, 0.24, "EEG\n(sinal bruto, 1024 Hz)", light(C["orange"], 0.26), C["orange"], fontsize=7.9)
    draw_box(ax, 0.255, 0.20, 0.16, 0.24, "Extrator\n(taxa nativa: 1024 Hz)", light(C["skyblue"], 0.30), C["blue"], fontsize=7.5)
    draw_box(ax, 0.465, 0.20, 0.135, 0.24, "Vetor de\ncaracterísticas\ndo EEG", light(C["green"], 0.24), C["green"], fontsize=7.4)

    # Concatenation of feature vectors
    draw_box(
        ax,
        0.655,
        0.37,
        0.16,
        0.30,
        "Concatenação\ndos vetores",
        light(C["vermillion"], 0.24),
        C["vermillion"],
        fontsize=8.0,
    )
    ax.text(
        0.735,
        0.21,
        "preserva taxas nativas;\nmesmo extrator escolhido\npara a voz na dobra",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#444444",
        linespacing=1.22,
    )

    # Classifier
    draw_box(
        ax,
        0.865,
        0.37,
        0.11,
        0.30,
        "Classificador\n(DSNN / controle)",
        light(C["purple"], 0.24),
        C["purple"],
        fontsize=7.3,
    )

    draw_arrow(ax, (0.212, 0.72), (0.244, 0.72))
    draw_arrow(ax, (0.426, 0.72), (0.454, 0.72))
    draw_arrow(ax, (0.611, 0.72), (0.644, 0.56))

    draw_arrow(ax, (0.212, 0.32), (0.244, 0.32))
    draw_arrow(ax, (0.426, 0.32), (0.454, 0.32))
    draw_arrow(ax, (0.611, 0.32), (0.644, 0.48))

    draw_arrow(ax, (0.826, 0.52), (0.854, 0.52))

    # Footer note spanning full figure
    fig.text(
        0.5,
        0.025,
        "Nos dois casos, a fusão ocorre antes do classificador (não há fusão no nível de pontuações ou de decisões).",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#333333",
    )

    out_path = HERE / "fusionComparison.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"WROTE {out_path}")
    print(f"  Coretto EEG fraction: {frac_coretto:.6f} ({frac_coretto*100:.1f}%)")
    print(f"  BIOMEX  EEG fraction: {frac_biomex:.6f} ({frac_biomex*100:.1f}%)")


if __name__ == "__main__":
    main()
