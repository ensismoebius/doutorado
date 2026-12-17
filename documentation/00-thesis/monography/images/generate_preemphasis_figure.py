"""
Gera ``preemphasis.pdf``: por que a voz perde energia nos agudos e como a pre-enfase compensa.

(a) As inclinacoes do modelo fonte-filtro, por oitava: a fonte glotal cai cerca de -12 dB por
    oitava (Klatt e Klatt, 1990), a radiacao pelos labios devolve cerca de +6 dB por oitava
    (Smith, 2010), e a voz gravada fica com cerca de -6 dB por oitava (Dautrich, Rabiner e
    Martin, 1983). Sao retas de referencia, nao medidas.
(b) O ganho exato do filtro de pre-enfase da tese, y[n] = x[n] - 0,97 x[n-1] a 44100 Hz (o mesmo
    coeficiente de ``kPreEmphasisAlpha`` em ThesisFeatureExtractionInternal.hpp), e a soma da
    reta de -6 dB por oitava com esse ganho: a inclinacao que sobra depois do filtro.
(c) O espectro medio (metodo de Welch) de uma vogal /a/ pronunciada da base de Coretto, antes
    e depois da pre-enfase, cada um relativo ao proprio maximo.

O filtro e o de ``apply_preemphasis`` (ThesisHandcraftedFeatures.cpp): a primeira amostra fica
igual, e cada uma das outras recebe x[n] - alfa x[n-1]. Por ser uma linha, e reescrito aqui.

Uso:
    python3 generate_preemphasis_figure.py --db ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite --out-dir images
"""

from __future__ import annotations

import argparse
import sys
import os
import sqlite3

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_plot_style  # noqa: E402  (one style for every thesis plot)
thesis_plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator  # noqa: E402
from scipy import signal  # noqa: E402

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
KHZ = FuncFormatter(lambda v, _: (f"{v / 1000:g}".replace(".", ",") + " k") if v >= 1000
                    else f"{v:g}")
# Paleta Okabe-Ito, a mesma de chapters/data/visualStyle.tex.
CB_BLUE = (0 / 255, 114 / 255, 178 / 255)
CB_VERMILLION = (213 / 255, 94 / 255, 0 / 255)
CB_GREEN = (0 / 255, 158 / 255, 115 / 255)
CB_ORANGE = (230 / 255, 159 / 255, 0 / 255)
CB_GREY = (120 / 255, 120 / 255, 120 / 255)

FS = 44100.0
ALPHA = 0.97                       # kPreEmphasisAlpha
F_REF = 125.0                      # Hz: o 0 dB das retas, perto da F0 de uma voz grave
OCTAVES = [125, 250, 500, 1000, 2000, 4000, 8000]
SUBJECT, STIMULUS = "S01", "A"     # uma vogal sustentada, pronunciada


def octaves_from_ref(f):
    return np.log2(f / F_REF)


def preemphasis_gain_db(f):
    w = 2 * np.pi * f / FS
    return 20 * np.log10(np.sqrt(1 + ALPHA ** 2 - 2 * ALPHA * np.cos(w)))


def vowel(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT a.samples FROM trial t JOIN subject s ON s.id = t.subject_id "
        "JOIN stimulus st ON st.id = t.stimulus_id JOIN modalities m ON m.id = t.modality_id "
        "JOIN audio_samples a ON a.trial_id = t.id "
        "WHERE s.subject_name = ? AND st.name = ? AND m.name = 'Pronounced' "
        "ORDER BY t.original_row LIMIT 1", (SUBJECT, STIMULUS)).fetchall()
    con.close()
    if not rows:
        raise SystemExit(f"{db}: no pronounced {STIMULUS} of {SUBJECT}")
    return np.frombuffer(rows[0][0], dtype=np.float32).astype(float)


def preemphasis(x):
    y = x.copy()
    y[1:] = x[1:] - ALPHA * x[:-1]
    return y


def style_freq_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([f for f in OCTAVES if lo <= f <= hi]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(KHZ)
    ax.set_xlabel("frequência (Hz)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.yaxis.set_major_formatter(COMMA)
    ax.grid(True, which="major", color=(0.88, 0.88, 0.88), linewidth=0.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="a base de Coretto (database.sqlite)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    f = np.geomspace(F_REF, 8000.0, 400)
    oct_ = octaves_from_ref(f)

    fig = plt.figure(figsize=(6.3, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.75, wspace=0.28)

    # (a) as retas do modelo fonte-filtro
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(f, -12 * oct_, color=CB_VERMILLION, linewidth=1.3, label="fonte glotal: −12 dB/oitava")
    ax.plot(f, 6 * oct_, color=CB_GREEN, linewidth=1.3, label="radiação pelos lábios: +6 dB/oitava")
    ax.plot(f, -6 * oct_, color=CB_BLUE, linewidth=2.0, label="voz gravada (soma): −6 dB/oitava")
    style_freq_axis(ax, F_REF, 8000)
    ax.set_ylabel("nível relativo (dB)", fontsize=7.5)
    ax.set_title("(a) a inclinação do espectro da voz", fontsize=8.5)
    ax.legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    # (b) o ganho do filtro e o que sobra
    ax = fig.add_subplot(gs[0, 1])
    gain = preemphasis_gain_db(f)
    ax.plot(f, gain, color=CB_ORANGE, linewidth=1.6, label="ganho da pré-ênfase (α = 0,97)")
    ax.plot(f, -6 * oct_, color=CB_BLUE, linewidth=1.0, linestyle="--",
            label="voz gravada: −6 dB/oitava")
    ax.plot(f, -6 * oct_ + gain, color=(0.1, 0.1, 0.1), linewidth=1.6,
            label="voz depois da pré-ênfase (soma)")
    style_freq_axis(ax, F_REF, 8000)
    ax.set_title("(b) o que a pré-ênfase faz", fontsize=8.5)
    ax.legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    # (c) uma vogal real
    ax = fig.add_subplot(gs[1, :])
    x = vowel(os.path.expanduser(args.db))
    for sig, lab, sty in ((x, "vogal /a/ gravada", dict(color=CB_BLUE, linewidth=1.0)),
                          (preemphasis(x), "a mesma vogal depois da pré-ênfase",
                           dict(color=CB_ORANGE, linewidth=1.0))):
        fw, p = signal.welch(sig, fs=FS, window="hann", nperseg=4096, noverlap=2048)
        keep = (fw >= 80) & (fw <= 10000)
        pdb = 10 * np.log10(p[keep] + 1e-20)
        ax.plot(fw[keep], pdb - pdb.max(), label=lab, **sty)
    g = np.geomspace(250, 8000, 50)
    ax.plot(g, -6 * np.log2(g / 250) - 10, color=CB_GREY, linewidth=1.0, linestyle="--",
            label="guia: −6 dB/oitava")
    style_freq_axis(ax, 80, 10000)
    ax.xaxis.set_major_locator(FixedLocator(OCTAVES))
    ax.set_ylim(-90, 5)
    ax.set_ylabel("potência relativa ao máximo (dB)", fontsize=7.5)
    ax.set_title(f"(c) espectro médio de uma vogal /a/ da base (locutor {SUBJECT})", fontsize=8.5)
    ax.legend(fontsize=6.8, frameon=False, loc="lower left")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "preemphasis.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=200,
                metadata={"CreationDate": None, "ModDate": None})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
