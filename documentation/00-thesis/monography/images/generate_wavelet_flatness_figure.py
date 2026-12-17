"""
Gera ``daubechies.pdf`` e ``noMaximallyFlat.pdf``: a resposta em frequencia de dois filtros
passa-baixas de wavelet com o mesmo numero de coeficientes (62), um da familia de Daubechies
(db31) e um que nao e (o Meyer discreto, ``dmey``).

O filtro de Daubechies e maximamente plano: o modulo da resposta, |H(w)|, tem o maior numero
possivel de derivadas nulas em w = 0 e em w = pi para o seu comprimento (Daubechies, 1992, cap. 6),
entao os dois platos nao ondulam. O Meyer discreto e uma aproximacao FIR de 62 coeficientes de
um filtro definido em frequencia; o truncamento deixa ondulacoes nos dois platos.

Cada figura tem tres paineis com os mesmos eixos, para que as duas se comparem:
(a) |H(w)| em escala linear, de 0 a pi;
(b) o plato de passagem ampliado: |H(w)| - 1, em milesimos, de 0 a 0,4 pi;
(c) o plato de rejeicao em decibeis, de 0,6 pi a pi.
O ganho e normalizado para |H(0)| = 1.

Os coeficientes vem do PyWavelets (``pywt.Wavelet(name).dec_lo``).

Uso:
    python3 generate_wavelet_flatness_figure.py --out-dir images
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
import pywt  # noqa: E402
from matplotlib.ticker import FuncFormatter, FixedLocator  # noqa: E402
from scipy.signal import freqz  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
PI_TICKS = FuncFormatter(lambda v, _: {0.0: "0", 1.0: "π"}.get(round(v, 6),
                                                                f"{v:g}".replace(".", ",") + "π"))
# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

FIGURES = (
    # (arquivo, wavelet, rotulo, cor)
    ("daubechies.pdf", "db31", "Daubechies, 62 coeficientes (db31)", CB_BLUE),
    ("noMaximallyFlat.pdf", "dmey", "Meyer discreto, 62 coeficientes (dmey)", CB_VERMILLION),
)
PASS_EDGE, STOP_EDGE = 0.4, 0.6     # em unidades de pi


def response(name):
    h = np.asarray(pywt.Wavelet(name).dec_lo, dtype=float)
    w, H = freqz(h, worN=8192)
    mag = np.abs(H)
    return w / np.pi, mag / mag[0], len(h)


def style(ax, xlo, xhi):
    ax.set_xlim(xlo, xhi)
    ax.xaxis.set_major_formatter(PI_TICKS)
    ax.yaxis.set_major_formatter(COMMA)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("frequência (rad/amostra)", fontsize=7.5)
    ax.grid(True, color=(0.88, 0.88, 0.88), linewidth=0.6)


def draw(path, name, label, color):
    f, mag, n = response(name)
    if n != 62:
        raise SystemExit(f"{name}: {n} coefficients, the figures compare 62-coefficient filters")

    fig = plt.figure(figsize=(6.3, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(f, mag, color=color, linewidth=1.5)
    ax.axvspan(0, PASS_EDGE, color=CB_GREY, alpha=0.10, linewidth=0)
    ax.axvspan(STOP_EDGE, 1.0, color=CB_GREY, alpha=0.10, linewidth=0)
    ax.text(PASS_EDGE / 2, 0.5, "platô de\npassagem\n(b)", ha="center", va="center", fontsize=6.5)
    ax.text((STOP_EDGE + 1) / 2, 0.5, "platô de\nrejeição\n(c)", ha="center", va="center",
            fontsize=6.5)
    style(ax, 0, 1)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.set_ylim(-0.05, 1.1)
    ax.set_ylabel("|H(ω)|", fontsize=7.5)
    ax.set_title("(a) resposta inteira", fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    keep = f <= PASS_EDGE
    ax.plot(f[keep], (mag[keep] - 1) * 1e3, color=color, linewidth=1.3)
    style(ax, 0, PASS_EDGE)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4]))
    ax.set_ylim(-3, 3)
    ax.set_ylabel("|H(ω)| − 1 (milésimos)", fontsize=7.5)
    ax.set_title("(b) platô de passagem", fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    keep = f >= STOP_EDGE
    ax.plot(f[keep], 20 * np.log10(mag[keep] + 1e-12), color=color, linewidth=1.3)
    style(ax, STOP_EDGE, 1)
    ax.xaxis.set_major_locator(FixedLocator([0.6, 0.8, 1.0]))
    ax.set_ylim(-160, 0)
    ax.set_ylabel("|H(ω)| (dB)", fontsize=7.5)
    ax.set_title("(c) platô de rejeição", fontsize=8)

    fig.suptitle(label, fontsize=8.5, y=1.04)
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for fname, name, label, color in FIGURES:
        draw(os.path.join(args.out_dir, fname), name, label, color)


if __name__ == "__main__":
    main()
