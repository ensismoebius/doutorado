#!/usr/bin/env python3
"""generate_short_vectors_figures.py -- the two figures of ch. 4, sec:vetoresCurtos.

shortVectorsExample.pdf   the example made by hand: eight recordings of two speakers, seen with one feature and with two
shortVectorsSizes.pdf     PCA with 2 to 32 values on the five signals: mean D_penalized above, mean EER below

The recordings come from by_hand() of software/nn/scripts/pipeline/thesis/22_thesis_short_vectors.py and the curves from
tables/short_vectors_real.csv, which the same program writes.

Usage, from documentation/00-thesis/monography: ~/.venv/bin/python images/generate_short_vectors_figures.py
"""
import csv
import importlib.util
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import thesis_plot_style as style

HERE = pathlib.Path(__file__).resolve().parent
PROGRAM = HERE.parents[3] / "software/nn/scripts/pipeline/thesis/22_thesis_short_vectors.py"
BLUE, ORANGE, RED, GREY = (style.OKABE[c] for c in ("blue", "orange", "vermillion", "grey"))


def program():
    spec = importlib.util.spec_from_file_location("short_vectors", PROGRAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def comma(x, digits):
    return f"{x:.{digits}f}".replace(".", ",")


def example(found):
    speakers = (("Locutor A", found["A"], BLUE, "o", 1), ("Locutor B", found["B"], ORANGE, "s", 0))
    fig, (one, two) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    for name, points, colour, marker, height in speakers:
        x = [p[0] for p in points]
        one.plot([min(x), max(x)], [height] * 2, color=colour, lw=9, alpha=0.25, solid_capstyle="butt")
        one.scatter(x, [height] * len(x), color=colour, marker=marker, s=46, zorder=3)
        two.scatter(x, [p[1] for p in points], color=colour, marker=marker, s=46, zorder=3, label=name)
    one.axvline(0.5, color=RED, ls="--", lw=1.2)
    one.text(0.5, 0.5, "0,5 nos dois\nlocutores", color=RED, ha="center", va="center", fontsize=8, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    one.set(yticks=[1, 0], yticklabels=["Locutor A", "Locutor B"], ylim=(-0.6, 1.6), xlabel="Característica 1")
    one.set_title(f"(a) Só a característica 1: $D_{{\\mathrm{{penalizado}}}}$ = {comma(found['one'][2], 4)}", fontsize=9)
    two.plot([0.55 + 0.02, 0.55 - 0.12], [-0.2, 1.2], color=GREY, ls="--", lw=1.4)
    two.annotate("reta que separa\nos locutores", (0.505, 0.45), (0.03, 0.42), fontsize=8, va="center", arrowprops={"arrowstyle": "-", "color": GREY})
    two.set(xlabel="Característica 1", ylabel="Característica 2", yticks=[0, 1], ylim=(-0.2, 1.2))
    two.set_title(f"(b) Características 1 e 2: $D_{{\\mathrm{{penalizado}}}}$ = {comma(found['two'][2], 4)}", fontsize=9)
    two.legend(fontsize=7.5, loc="center right", frameon=True)
    for ax in (one, two):
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks([0, 0.2, 0.5, 0.8, 1], ["0", "0,2", "0,5", "0,8", "1"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "shortVectorsExample.pdf")


def sizes():
    with (HERE.parent / "tables/short_vectors_real.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    signals = list(dict.fromkeys((r["base"], r["signal"]) for r in rows))
    k = [int(c[1:]) for c in rows[0] if c.startswith("k")]
    value = {(r["base"], r["signal"], r["measure"]): [float(r[f"k{i}"]) for i in k] for r in rows}
    fig, axes = plt.subplots(2, len(signals), figsize=(7.4, 3.7), sharex=True, sharey="row")
    at = range(len(k))
    for column, (base, signal) in zip(axes.T, signals, strict=True):
        for ax, measure, colour in zip(column, ("D", "EER"), (ORANGE, BLUE)):
            y = value[base, signal, measure]
            low = y.index(min(y))
            ax.axvspan(-0.4, k.index(8) - 0.5, color=GREY, alpha=0.22, lw=0)
            ax.plot(at, y, color=colour, marker="o", ms=3, lw=1.3)
            ax.plot(low, y[low], marker="o", ms=8, mfc="none", mec=RED, mew=1.5)
            ax.annotate(f"$k$ = {k[low]}", (low, y[low]), (0, -14), textcoords="offset points", ha="center", fontsize=7.5, color=RED)
            ax.set_xticks(at, k, fontsize=6.5)
            ax.tick_params(axis="y", labelsize=7)
            ax.yaxis.set_major_formatter(lambda v, _: comma(v, 1))
            ax.spines[["top", "right"]].set_visible(False)
        column[0].set_title(f"{base}\n{signal.replace('EEG (fala ', 'EEG (').replace('Voz', 'voz')}", fontsize=7.5)
        column[1].set_xlabel("$k$", fontsize=8)
    axes[0, 0].set_ylabel(r"$\bar{D}_{\mathrm{penalizado}}$", fontsize=9)
    axes[1, 0].set_ylabel("EER", fontsize=9)
    axes[0, 0].set_ylim(1.38, 1.85)
    axes[1, 0].set_ylim(0.15, 0.46)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(HERE / "shortVectorsSizes.pdf")


if __name__ == "__main__":
    style.apply()
    example(program().by_hand())
    sizes()
