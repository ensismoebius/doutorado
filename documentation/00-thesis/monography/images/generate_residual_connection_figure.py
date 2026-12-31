#!/usr/bin/env python3
"""generate_residual_connection_figure.py -- the figure of ch. 4, sec:resConexaoResidual.

residualConnectionEer.pdf   mean test EER of the networks with and without the residual connection, by number of blocks, one
                            panel per base and network, with the p_Holm of each pair

Reads tables/skip_test.csv and tables/skip_depth.csv, written by software/nn/scripts/pipeline/thesis/17_thesis_skip_report.py.

Usage, from documentation/00-thesis/monography: ~/.venv/bin/python images/generate_residual_connection_figure.py
"""
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import thesis_plot_style as style

HERE = pathlib.Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
NETWORKS = (("Rede de pulsos (DSNN)", "DSNN"), ("Rede sem pulsos (ANN)", "Rede gêmea"))
BASES = (("Pressel Coretto", "Base de Pressel Coretto"), ("BIOMEX-DB", "BIOMEX-DB"))
BLOCKS = (1, 2, 4, 8)


def comma(x, digits):
    return f"{x:.{digits}f}".replace(".", ",")


def rows(name, base, network):
    with open(TABLES / name, encoding="utf-8", newline="") as f:
        return {int(r["blocks"]): r for r in csv.DictReader(f) if (r["base"], r["network"]) == (base, network)}


def main():
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), sharex=True, sharey=True)
    at = range(1, len(BLOCKS) + 1)
    for line, (base, base_title) in zip(axes, BASES):
        for ax, (network, network_title) in zip(line, NETWORKS):
            pairs = rows("skip_test.csv", base, network)
            none = float(rows("skip_depth.csv", base, network)[0]["eer_b"])
            ax.plot([0, *at], [none] + [float(pairs[b]["eer_skip"]) for b in BLOCKS], "-o", color=style.OKABE["blue"], lw=1.8, ms=6,
                    label="com a conexão residual", zorder=3)
            ax.plot(at, [float(pairs[b]["eer_plain"]) for b in BLOCKS], "--s", color=style.OKABE["vermillion"], lw=1.8, ms=6,
                    label="sem a conexão residual", zorder=3)
            ax.plot([0], [none], "o", ms=7, mfc="white", mec="black", mew=1.4, zorder=4, label="0 blocos (não há conexão residual)")
            for x, b in zip(at, BLOCKS):
                p = float(pairs[b]["p_holm"])
                ax.text(x, 0.2655, r"$p_{\mathrm{Holm}}$ = " + comma(p, 3 if p < 0.9995 else 0), ha="center", va="bottom", fontsize=7)
            ax.set_title(f"{base_title}: {network_title}", fontsize=10)
            ax.set_xticks([0, *at], ["0", *map(str, BLOCKS)])
            ax.set_xlim(-0.35, 4.75)
            ax.set_ylim(0.263, 0.357)
            ax.yaxis.set_major_formatter(lambda v, _: comma(v, 2))
            ax.grid(axis="y", alpha=0.3)
    # A point outside the axis would vanish without a word.
    low, high = axes[0][0].get_ylim()
    drawn = [y for ax in axes.flat for curve in ax.get_lines() for y in curve.get_ydata()]
    if not (low + 0.008 < min(drawn) and max(drawn) < high):
        raise SystemExit(f"an EER is outside the axis ({min(drawn):.3f} to {max(drawn):.3f}): change set_ylim")
    for ax in axes[1]:
        ax.set_xlabel("Número de blocos da rede")
    for ax in axes[:, 0]:
        ax.set_ylabel("EER médio de teste")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "residualConnectionEer.pdf")


if __name__ == "__main__":
    main()
