#!/usr/bin/env python3
"""generate_extractor_whisper_figure.py -- the figure of ch. 4, sec:resExtratorSussurro.

extractorWhisperEer.pdf   mean test EER of the voice with the clean voice and with the full whisper, one line per family of extractor,
                          one panel per base and per part of the test voice that is whispered

Reads tables/extractor_fragility.csv, written by software/nn/scripts/pipeline/thesis/24_thesis_extractor_fragility_report.py.

Usage, from documentation/00-thesis/monography: ~/.venv/bin/python images/generate_extractor_whisper_figure.py
"""
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import thesis_plot_style as style

HERE = pathlib.Path(__file__).resolve().parent
BASES = (("Pressel Coretto", "Base de Pressel Coretto"), ("BIOMEX-DB", "BIOMEX-DB"))
SCOPES = (("probes", "só as sondas sussurradas"), ("test", "cadastro e sondas sussurrados"))
FAMILIES = (("Manual", "extrator manual", "blue", "-o"), ("Autoencoder", "autoencoder", "vermillion", "--s"), ("PCA", "PCA", "green", ":^"))


def comma(x, digits):
    return f"{x:.{digits}f}".replace(".", ",")


def read():
    """(base, scope, family) -> (EER with clean voice, EER with full whisper); the handcrafted family is the reference of every row."""
    eer = {}
    with open(HERE.parent / "tables/extractor_fragility.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for family, side in ((r["family"], "family"), (r["reference"], "ref")):
                pair = (float(r[f"clean_{side}"]), float(r[f"whisper_{side}"]))
                if eer.setdefault((r["base"], r["scope"], family), pair) != pair:
                    raise SystemExit(f"two values for {r['base']}, {r['scope']}, {family}")
    return eer


def apart(values, gap):
    """The heights of the labels: the order of the values, at least `gap` between neighbours."""
    order = sorted(values, key=values.get)
    at = {k: values[k] for k in order}
    for _ in range(200):
        for low, high in zip(order, order[1:]):
            lack = gap - (at[high] - at[low])
            if lack > 1e-9:
                at[low] -= lack / 2
                at[high] += lack / 2
    return at


def main():
    style.apply()
    eer = read()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), sharex=True, sharey=True)
    for line, (base, base_title) in zip(axes, BASES):
        for ax, (scope, scope_title) in zip(line, SCOPES):
            pairs = {family: eer[base, scope, family] for family, *_ in FAMILIES}
            for family, label, color, mark in FAMILIES:
                ax.plot((0, 1), pairs[family], mark, color=style.OKABE[color], lw=2, ms=7, label=label)
            for x, side in ((0, "right"), (1, "left")):
                heights = apart({f: pairs[f][x] for f in pairs}, 0.0115)
                for family, _, color, _ in FAMILIES:
                    ax.text(x + (-0.06 if x == 0 else 0.06), heights[family], comma(pairs[family][x], 4), ha=side, va="center",
                            fontsize=8.5, color=style.OKABE[color], fontweight="bold")
            ax.set_title(f"{base_title}:\n{scope_title}", fontsize=10)
            ax.set_xticks((0, 1), ("voz limpa", "sussurro puro"))
            ax.set_xlim(-0.42, 1.42)
            ax.set_ylim(0.235, 0.435)
            ax.yaxis.set_major_formatter(lambda v, _: comma(v, 2))
            ax.grid(axis="y", alpha=0.3)
    low, high = axes[0][0].get_ylim()
    if not all(low < v < high for pair in eer.values() for v in pair):
        raise SystemExit("an EER is outside the axis: change set_ylim")
    for ax in axes[:, 0]:
        ax.set_ylabel("EER médio de teste")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "extractorWhisperEer.pdf")


if __name__ == "__main__":
    main()
