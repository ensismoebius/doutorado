"""
Gera ``escalasEegVoz.pdf``: as escalas Bark e Mel na faixa de frequencias de cada sinal da tese.

Cada painel desenha uma escala, S(f), dividida pelo seu valor na frequencia de Nyquist do sinal,
contra a frequencia dividida pela frequencia de Nyquist: 22050 Hz na voz e 512 Hz no EEG. E a
mesma normalizacao de group_by_scale() (ThesisHandcraftedFeatures.cpp) e da eq:binEscala do
cap. 2. As linhas horizontais separam os B intervalos (24 na Bark, 20 na Mel); a reta tracejada e
uma escala linear. Os pontos sao os centros das 16 sub-bandas do nivel 4, (k - 1/2) f_Nyq / 16:
na voz, os de cima caem no mesmo intervalo; no EEG, cada um cai num intervalo diferente.

As duas expressoes sao as do codigo (hz_to_bark, hz_to_mel) e das eq:bark e eq:mel do cap. 2.

Uso (de dentro de images/):
    ~/.venv/bin/python generate_scale_eeg_figure.py --out-dir .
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

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[4] / "software/nn/scripts/lib"))
import thesis_parameters as _tp  # noqa: E402
from signal_facts import NYQUIST_HZ as _NYQ  # noqa: E402

NYQUIST_HZ = {"voz": _NYQ["voice"], "EEG": _NYQ["eegpron"]}   # metade de 44100 e de 1024 amostras por segundo
COLOR = {"voz": CB_VERMILLION, "EEG": CB_BLUE}
LEVEL = _tp.load().get("experiment.selection.pflvl4_dtwpt_level")   # 2^4 = 16 sub-bandas


def bark(f):
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


SCALES = (("Bark", bark, 24), ("Mel", mel, 20))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out-dir", required=True, help="pasta onde escrever escalasEegVoz.pdf")
    args = ap.parse_args()

    n_sub = 2 ** LEVEL
    centres = (np.arange(1, n_sub + 1) - 0.5) / n_sub     # f_k / f_Nyq
    x = np.linspace(0.0, 1.0, 600)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.5), sharey=True)
    for ax, (name, scale, n_bins), tag in zip(axes, SCALES, "ab"):
        for j in range(1, n_bins):
            ax.axhline(j / n_bins, color=CB_GREY, lw=0.4, alpha=0.45, zorder=0)
        ax.plot([0, 1], [0, 1], ls="--", color=CB_GREY, lw=1.1, label="escala linear", zorder=1)
        for signal in ("voz", "EEG"):
            f_nyq = NYQUIST_HZ[signal]
            top = scale(f_nyq)
            ax.plot(x, scale(x * f_nyq) / top, color=COLOR[signal], lw=1.8, zorder=2,
                    label=f"{signal} (0 a {f_nyq:g} Hz)")
            ax.plot(centres, scale(centres * f_nyq) / top, "o", color=COLOR[signal], ms=4.2,
                    zorder=3)
        ax.set_title(f"({tag}) {name}: {n_bins} intervalos", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"$f \,/\, f_{Nyq}$", fontsize=11)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].set_ylabel(r"$\mathcal{S}(f) \,/\, \mathcal{S}(f_{Nyq})$", fontsize=11)
    axes[1].legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()

    out = os.path.join(args.out_dir, "escalasEegVoz.pdf")
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
