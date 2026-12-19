"""Generate the 4-pulse Wavelet-Packet mirroring waveform demonstration for Chapter 2.

Inspired by the sequential-pulse visualization in Jensen & la Cour-Harbo (2001):
a train of 4 sequential windowed cosine bursts with increasing frequencies
(12.5, 37.5, 62.5, 87.5 Hz at fs = 200 Hz) is decomposed with a real
Level-2 Wavelet-Packet (``pywt.WaveletPacket``, ``dmey``).

  (1)  Input signal: pulses 1, 2, 3, 4 in time and frequency order.
  (2a) Without filter inversion on the high-pass branch (``order="natural"``):
       sub-bands come out containing pulses [1, 2, 4, 3] (mirror swap).
  (2b) With filter inversion on the high-pass branch (``order="freq"``):
       sub-bands come out containing pulses [1, 2, 3, 4] (ascending order).

Outputs ``images/waveletMirroring.pdf`` (pure vector PDF, zero raster images).
Run from ``documentation/00-thesis/monography``:
    ~/.venv/bin/python images/generate_wavelet_mirroring_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pywt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


def quarter_peak_and_share(c: np.ndarray) -> tuple[int, float]:
    qc = len(c) // 4
    energies = [float(np.sum(c[j * qc : (j + 1) * qc] ** 2)) for j in range(4)]
    tot = sum(energies)
    idx = int(np.argmax(energies))
    return idx + 1, 100.0 * energies[idx] / tot


def main():
    tps.apply()
    C = tps.OKABE

    fs = 200.0
    N = 512
    t = np.arange(N) / fs
    q = N // 4
    win = np.hanning(q)

    freqs = [12.5, 37.5, 62.5, 87.5]
    pulse_colors = [C["blue"], C["green"], C["purple"], C["orange"]]

    x = np.zeros(N)
    for i, f in enumerate(freqs):
        sl = slice(i * q, (i + 1) * q)
        x[sl] = win * np.cos(2.0 * np.pi * f * t[sl])

    wp = pywt.WaveletPacket(data=x, wavelet="dmey", mode="periodization", maxlevel=2)
    nodes_nat = wp.get_level(2, order="natural")  # aa, ad, da, dd
    nodes_frq = wp.get_level(2, order="freq")     # aa, ad, dd, da

    nat_info = [(n.path, *quarter_peak_and_share(n.data)) for n in nodes_nat]
    frq_info = [(n.path, *quarter_peak_and_share(n.data)) for n in nodes_frq]
    print("Without inversion (natural):", nat_info)
    print("With inversion    (freq):   ", frq_info)

    assert [p for _, p, _ in nat_info] == [1, 2, 4, 3], f"Unexpected natural order: {nat_info}"
    assert [p for _, p, _ in frq_info] == [1, 2, 3, 4], f"Unexpected freq order: {frq_info}"
    assert all(sh > 99.0 for _, _, sh in nat_info + frq_info)

    path_label = {
        "aa": "baixa → baixa",
        "ad": "baixa → alta",
        "da": "alta → baixa",
        "dd": "alta → alta",
    }

    fig = plt.figure(figsize=(10.6, 5.95))
    gs_top = GridSpec(1, 1, left=0.09, right=0.985, top=0.93, bottom=0.71)
    gs_bot = GridSpec(4, 2, left=0.09, right=0.985, top=0.57, bottom=0.105, hspace=0.34, wspace=0.27)

    # ── Row 0: Input 4-pulse train spanning both columns ────────────────────
    ax_in = fig.add_subplot(gs_top[0, 0])
    ax_in.set_title(
        "1. Sinal de entrada: trem de 4 pulsos com frequência crescente ($f_s = 200$ Hz, $f_{Nyq} = 100$ Hz)",
        fontsize=9.6, pad=10, color="#111111", loc="left", fontweight="bold",
    )
    for i, (f, col) in enumerate(zip(freqs, pulse_colors)):
        sl = slice(i * q, (i + 1) * q)
        ax_in.plot(t[sl], x[sl], color=col, lw=1.15)
        if i > 0:
            ax_in.axvline(t[i * q], color="#cccccc", lw=0.9, linestyle=":")
        f_txt = f"{f:.1f}".replace(".", ",")
        cx = 0.5 * (t[i * q] + t[(i + 1) * q - 1])
        ax_in.text(
            cx, 1.24, f"Pulso {i+1}: {f_txt} Hz",
            ha="center", va="center", fontsize=7.9, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, lw=0.8, alpha=0.92),
        )
    ax_in.set_xlim(t[0], t[-1])
    ax_in.set_ylim(-1.18, 1.50)
    ax_in.set_yticks([-1, 0, 1])
    ax_in.set_ylabel("Amplitude", fontsize=8.0)
    ax_in.set_xlabel("Tempo (s)", fontsize=7.8, labelpad=2)
    ax_in.tick_params(labelsize=7.5)
    ax_in.grid(True, axis="y", alpha=0.22, linestyle=":")

    # ── Bottom panels: 2a (without inversion) vs 2b (with inversion) ────────
    col_specs = [
        (0, nodes_nat, nat_info, "2a. Sem inverter filtros no ramo passa-alta (ordem: 1, 2, 4, 3)", True),
        (1, nodes_frq, frq_info, "2b. Com inversão no ramo passa-alta (ordem: 1, 2, 3, 4)", False),
    ]

    for col_idx, nodes, info, header, mark_swap in col_specs:
        ymax = max(float(np.max(np.abs(n.data))) for n in nodes) * 1.18
        for row_idx, (node, (path, pulse_num, _)) in enumerate(zip(nodes, info)):
            ax = fig.add_subplot(gs_bot[row_idx, col_idx])
            c = node.data
            tc = np.linspace(t[0], t[-1], len(c))
            p_color = pulse_colors[pulse_num - 1]
            ax.plot(tc, c, color=p_color, lw=1.2)
            for k in (1, 2, 3):
                ax.axvline(t[k * q], color="#d0d0d0", lw=0.8, linestyle=":")

            # Highlight swapped sub-bands in 2a with vermillion border
            is_swapped = mark_swap and (pulse_num != row_idx + 1)
            if is_swapped:
                for spine in ax.spines.values():
                    spine.set_edgecolor(C["vermillion"])
                    spine.set_linewidth(1.5)
                ax.set_facecolor((0.99, 0.95, 0.92))

            if row_idx == 0:
                ax.set_title(
                    header,
                    fontsize=8.6, pad=10, loc="left", fontweight="bold",
                    color=C["vermillion"] if mark_swap else C["blue"],
                )

            f_txt = f"{freqs[pulse_num - 1]:.1f}".replace(".", ",")
            badge = f"Pulso {pulse_num} ({f_txt} Hz)"
            if is_swapped:
                badge += "  ← invertido!"
            # Place badge on the empty side away from the pulse
            bx = 0.02 if pulse_num >= 3 else 0.98
            bha = "left" if pulse_num >= 3 else "right"
            ax.text(
                bx, 0.72, badge,
                transform=ax.transAxes, ha=bha, va="center",
                fontsize=6.9, fontweight="bold",
                color=C["vermillion"] if is_swapped else p_color,
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="white",
                    edgecolor=C["vermillion"] if is_swapped else p_color,
                    lw=0.75, alpha=0.92,
                ),
            )

            ax.set_xlim(t[0], t[-1])
            ax.set_ylim(-ymax, ymax)
            ax.set_yticks([])
            ax.set_ylabel(
                f"Sub {row_idx+1}\n({path_label[path]})",
                fontsize=6.5, rotation=0, ha="right", va="center", labelpad=5, color="#333333",
            )
            if row_idx < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Tempo (s)", fontsize=7.6, labelpad=2)
                ax.tick_params(labelsize=7.3)

    # Bottom 1-line takeaway
    fig.text(
        0.52,
        0.025,
        "Sem inverter os filtros no ramo passa-alta, os pulsos de 62,5 Hz e 87,5 Hz trocam de lugar (1, 2, 4, 3); a inversão restaura a ordem crescente (1, 2, 3, 4).",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#333333",
    )

    out_path = HERE / "waveletMirroring.pdf"
    fig.savefig(out_path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
