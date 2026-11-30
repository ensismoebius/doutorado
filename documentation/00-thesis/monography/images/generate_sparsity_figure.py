"""
Gera ``sparsity.pdf``: a atividade de pulsos na camada de entrada do SNN-AE da tese, para uma
gravacao real.

A entrada e a mesma que o SNN-AE le (cap. 3, "O que os autoencoders e a PCA leem"): o espectro
de potencia de Welch da voz com pre-enfase (quadros de 512 amostras, janela de Hann, metade de
sobreposicao), sem a componente continua, 256 bandas, log10 e min-max para [0, 1]. Esse e o
``log_power_spectrum`` de ThesisFeatureExtractionInternal.hpp, cuja paridade com
scipy.signal.welch e testada em thesis_spectrum_parity_gtest. A codificacao e a ``poisson`` com
T = 16 quadros: em cada quadro, o neuronio de entrada k dispara com probabilidade v_k (um sorteio
de Bernoulli por quadro).

Paineis: (a) o raster, um ponto por pulso; (b) v_k, a probabilidade de disparo de cada neuronio.
A fracao de pulsos sobre todos os 256 x 16 lugares e escrita no titulo.

O sinal e uma vogal /a/ pronunciada do locutor S01 da base de Coretto (a mesma de
generate_preemphasis_figure.py); o sorteio usa uma semente fixa.

Uso:
    python3 generate_sparsity_figure.py --db ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite --out-dir images
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import signal  # noqa: E402

from generate_preemphasis_figure import FS, SUBJECT, preemphasis, vowel  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

FRAME = 512                 # kSpectrumFrame
HOP = 256                   # kSpectrumHop
T = 16                      # quadros de pulso (padrao do SNN-AE)
SEED = 1


def spectral_input(x):
    _, p = signal.welch(x, fs=FS, window="hann", nperseg=FRAME, noverlap=FRAME - HOP,
                        detrend=False)
    band = p[1:]
    if np.any(band <= 0):
        raise SystemExit("a frequency band has zero power, which has no logarithm")
    v = np.log10(band)
    return (v - v.min()) / (v.max() - v.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="a base de Coretto (database.sqlite)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    v = spectral_input(preemphasis(vowel(os.path.expanduser(args.db))))
    if len(v) != 256:
        raise SystemExit(f"{len(v)} bands, the SNN-AE reads 256")
    rng = np.random.default_rng(SEED)
    spikes = rng.random((T, len(v))) < v          # (quadro, neuronio)
    share = spikes.mean()

    fig = plt.figure(figsize=(5.4, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.08)

    ax = fig.add_subplot(gs[0, 0])
    frame, neuron = np.nonzero(spikes)
    # Um retangulo por pulso (vetorial; imshow embutiria uma imagem raster no PDF).
    ax.add_collection(PolyCollection(
        [[(f - 0.4, n - 0.5), (f + 0.4, n - 0.5), (f + 0.4, n + 0.5), (f - 0.4, n + 0.5)]
         for f, n in zip(frame, neuron)], facecolors=[CB_BLUE], edgecolors="none"))
    ax.set_xlim(-0.7, T - 0.3)
    ax.set_ylim(-2, len(v) + 1)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("quadro (passo de tempo)", fontsize=7.5)
    ax.set_ylabel("neurônio de entrada (banda do espectro)", fontsize=7.5)
    ax.set_title(f"(a) pulsos: {share * 100:.1f}% dos lugares".replace(".", ","), fontsize=8)
    ax.tick_params(labelsize=7)

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    ax2.plot(v, np.arange(len(v)), color=CB_GREY, linewidth=0.9)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("probabilidade de disparo $v_k$", fontsize=7.5)
    ax2.set_title("(b) entrada normalizada", fontsize=8)
    ax2.xaxis.set_major_formatter(COMMA)
    ax2.tick_params(labelsize=7, labelleft=False)
    ax2.grid(True, color=(0.88, 0.88, 0.88), linewidth=0.6)

    fig.suptitle(f"vogal /a/ do locutor {SUBJECT}, codificação poisson, T = {T}", fontsize=8.5,
                 y=0.99)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "sparsity.pdf")
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    print(f"wrote {path}: {spikes.sum()} spikes of {spikes.size} ({share:.4f}); "
          f"mean v = {v.mean():.4f}")


if __name__ == "__main__":
    main()
