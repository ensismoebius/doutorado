"""Generate the side-by-side Wavelet-Packet mirroring demonstration for Chapter 2.

Inspired by the sequential-pulse visualization in Jensen & la Cour-Harbo (2001),
arranged as concatenated vectors laid out side by side (matching the format of
Tables 3-4 and ``haarWaveletExamples.pdf``):

A train of 4 sequential windowed cosine bursts with increasing frequencies
(12.5, 37.5, 62.5, 87.5 Hz at fs = 200 Hz, N = 2048) is decomposed with a real
Level-2 Wavelet-Packet (``pywt.WaveletPacket``, ``dmey``):

  (1)  Input signal (2048 samples): pulses 1, 2, 3, 4 in ascending frequency.
  (2)  Level 1 side by side (h | g, 1024 coeffs each): ``h`` keeps pulses 1->2
       slow->fast, while downsampling after ``g`` mirrors pulses 3->4 into
       fast->slow.
  (3a) Level 2 WITHOUT filter inversion (h | g | h | g): final 2048-coeff vector
       comes out with pulses [1, 2, 4, 3] (mirror distortion in sub-bands 3 & 4).
  (3b) Level 2 WITH filter inversion on the high-pass branch (h | g | g | h):
       final 2048-coeff vector restores ascending order [1, 2, 3, 4].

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
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


FS = 200.0
N = 2048
FREQS = (12.5, 37.5, 62.5, 87.5)
WAVELET = "dmey"


def quarter_peak_and_share(c: np.ndarray) -> tuple[int, float]:
    qc = len(c) // 4
    energies = [float(np.sum(c[j * qc : (j + 1) * qc] ** 2)) for j in range(4)]
    tot = sum(energies)
    idx = int(np.argmax(energies))
    return idx + 1, 100.0 * energies[idx] / tot


def zcr(v: np.ndarray) -> int:
    return int(np.sum(np.diff(np.signbit(v))))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    tps.apply()
    C = tps.OKABE

    fs = FS
    half = N // 2   # 1024
    q = N // 4      # 512 samples per pulse (also Level-2 sub-band length)
    t = np.arange(N) / fs
    win = np.hanning(q)

    freqs = list(FREQS)
    pulse_colors = [C["blue"], C["green"], C["purple"], C["orange"]]

    x = np.zeros(N)
    for i, f in enumerate(freqs):
        sl = slice(i * q, (i + 1) * q)
        x[sl] = win * np.cos(2.0 * np.pi * f * t[sl])

    wp = pywt.WaveletPacket(data=x, wavelet=WAVELET, mode="periodization", maxlevel=2)
    a1 = wp["a"].data
    d1 = wp["d"].data
    assert len(a1) == half and len(d1) == half
    q1 = len(a1) // 4  # 256 coefficients per pulse inside Level-1 half

    zcr_a1_p1, zcr_a1_p2 = zcr(a1[0:q1]), zcr(a1[q1 : 2 * q1])
    zcr_d1_p3, zcr_d1_p4 = zcr(d1[2 * q1 : 3 * q1]), zcr(d1[3 * q1 : 4 * q1])
    print(f"Level-1 ZCR: h(P1)={zcr_a1_p1} -> h(P2)={zcr_a1_p2} | g(P3)={zcr_d1_p3} -> g(P4)={zcr_d1_p4}")
    assert zcr_a1_p1 < zcr_a1_p2, f"Expected slow->fast in h: {zcr_a1_p1}, {zcr_a1_p2}"
    assert zcr_d1_p3 > zcr_d1_p4, f"Expected fast->slow (mirroring) in g: {zcr_d1_p3}, {zcr_d1_p4}"

    nodes_nat = wp.get_level(2, order="natural")  # aa, ad, da, dd
    nodes_frq = wp.get_level(2, order="freq")     # aa, ad, dd, da

    nat_info = [(n.path, *quarter_peak_and_share(n.data)) for n in nodes_nat]
    frq_info = [(n.path, *quarter_peak_and_share(n.data)) for n in nodes_frq]
    print("Without inversion (natural):", nat_info)
    print("With inversion    (freq):   ", frq_info)

    assert [p for _, p, _ in nat_info] == [1, 2, 4, 3], f"Unexpected natural order: {nat_info}"
    assert [p for _, p, _ in frq_info] == [1, 2, 3, 4], f"Unexpected freq order: {frq_info}"
    assert all(sh > 99.0 for _, _, sh in nat_info + frq_info)

    idx_all = np.arange(N)
    warm_tint = (0.99, 0.94, 0.91)
    sky_tint = (0.93, 0.97, 1.0)
    quiet_gray = "#999999"

    fig, axes = plt.subplots(
        4, 1, figsize=(10.6, 7.20), sharex=True,
        gridspec_kw=dict(left=0.075, right=0.985, top=0.945, bottom=0.118, hspace=0.46),
    )

    # ── Row 1: Input signal (N samples) ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_title(
        f"1. Sinal de entrada ({N} amostras): 4 pulsos com frequência crescente ($f_s = 200$ Hz, $f_{{Nyq}} = 100$ Hz)",
        fontsize=9.3, pad=6, loc="left", fontweight="bold", color="#111111",
    )
    for i, (f, col) in enumerate(zip(freqs, pulse_colors)):
        sl = slice(i * q, (i + 1) * q)
        ax1.plot(idx_all[sl], x[sl], color=col, lw=0.72)
        if i > 0:
            ax1.axvline(i * q, color="#c8c8c8", lw=0.9, linestyle=":")
        f_txt = f"{f:.1f}".replace(".", ",")
        cx = i * q + q / 2 - 0.5
        ax1.text(
            cx, 1.33, f"Pulso {i + 1}: {f_txt} Hz",
            ha="center", va="center", fontsize=7.6, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, lw=0.8, alpha=0.95),
        )
    ax1.set_ylim(-1.18, 1.68)
    ax1.set_yticks([-1, 0, 1])
    ax1.set_ylabel("Amplitude", fontsize=8.0)
    ax1.tick_params(labelsize=7.5)
    ax1.grid(True, axis="y", alpha=0.20, linestyle=":")

    # ── Row 2: Level 1 side by side (h | g, N/2 coeffs each) ────────────────
    ax2 = axes[1]
    ax2.set_title(
        f"2. Nível 1 — sub-bandas lado a lado (h | g, {half} coef. cada)",
        fontsize=9.3, pad=6, loc="left", fontweight="bold", color="#111111",
    )
    lvl1 = np.concatenate([a1, d1])
    y2max = float(np.max(np.abs(lvl1))) * 1.18
    y2top = y2max * 1.50
    y2bot = -y2max * 1.16

    # Tinted background for mirrored right half (g: indices half..N-1)
    ax2.add_patch(
        Rectangle(
            (half, y2bot), (N - 1) - half, y2top - y2bot,
            facecolor=warm_tint, edgecolor=C["vermillion"], lw=1.4, zorder=0,
        )
    )
    ax2.axvline(half, color=C["vermillion"], lw=1.5, zorder=2)

    # Quiet background traces
    ax2.plot(idx_all[2 * q1 : half], a1[2 * q1 : half], color=quiet_gray, lw=0.65, zorder=1)
    ax2.plot(idx_all[half : half + 2 * q1], d1[0 : 2 * q1], color=quiet_gray, lw=0.65, zorder=1)
    # Active colored pulses inside Level 1
    ax2.plot(idx_all[0:q1], a1[0:q1], color=pulse_colors[0], lw=0.72, zorder=3)
    ax2.plot(idx_all[q1 : 2 * q1], a1[q1 : 2 * q1], color=pulse_colors[1], lw=0.72, zorder=3)
    ax2.plot(idx_all[half + 2 * q1 : half + 3 * q1], d1[2 * q1 : 3 * q1], color=pulse_colors[2], lw=0.72, zorder=3)
    ax2.plot(idx_all[half + 3 * q1 : N], d1[3 * q1 : half], color=pulse_colors[3], lw=0.72, zorder=3)

    # Subtle quarter guides inside each half
    for pos in (q1, 2 * q1, 3 * q1, half + q1, half + 2 * q1, half + 3 * q1):
        ax2.axvline(pos, color="#d6d6d6", lw=0.65, linestyle=":", zorder=1)

    badge_y2 = y2max * 1.19
    ax2.text(
        half / 2, badge_y2,
        "passa-baixa (h): 0–50 Hz — Pulso 1 lento → Pulso 2 rápido",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=C["blue"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C["blue"], lw=0.75, alpha=0.95),
        zorder=4,
    )
    ax2.text(
        half + (half - 1) / 2, badge_y2,
        "passa-alta (g): 50–100 Hz — Pulso 3 rápido → Pulso 4 lento (espelhado!)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["vermillion"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C["vermillion"], lw=0.8, alpha=0.95),
        zorder=4,
    )
    # Small pulse markers right below the active pulses to guide the eye
    for cx, txt, col in [
        (0.5 * q1, "P1 (lento)", pulse_colors[0]),
        (1.5 * q1, "P2 (rápido)", pulse_colors[1]),
        (half + 2.5 * q1, "P3 (rápido)", pulse_colors[2]),
        (half + 3.5 * q1, "P4 (lento)", pulse_colors[3]),
    ]:
        ax2.text(cx, -y2max * 0.96, txt, ha="center", va="center", fontsize=6.4, color=col, fontweight="bold", zorder=4)

    ax2.set_ylim(y2bot, y2top)
    ax2.set_yticks([])
    ax2.set_ylabel("Coef.", fontsize=8.0)

    # ── Rows 3a & 3b: Level 2 side by side (natural vs freq) ────────────────
    lvl2_specs = [
        (
            axes[2],
            nodes_nat,
            nat_info,
            "3a. Nível 2 SEM inversão — onda final lado a lado (h | g | h | g) → ordem distorcida: 1, 2, 4, 3",
            C["vermillion"],
            [
                "Sub 1 (h→h): 0–25 Hz [P1]",
                "Sub 2 (h→g): 25–50 Hz [P2]",
                "Sub 3 (g→h): 75–100 Hz [P4] ⇄",
                "Sub 4 (g→g): 50–75 Hz [P3] ⇄",
            ],
            True,
        ),
        (
            axes[3],
            nodes_frq,
            frq_info,
            "3b. Nível 2 COM inversão no ramo passa-alta — onda final lado a lado (h | g | g | h) → ordem 1, 2, 3, 4",
            C["blue"],
            [
                "Sub 1 (h→h): 0–25 Hz [P1]",
                "Sub 2 (h→g): 25–50 Hz [P2]",
                "Sub 3 (g→g): 50–75 Hz [P3]",
                "Sub 4 (g→h): 75–100 Hz [P4]",
            ],
            False,
        ),
    ]

    for ax, nodes, info, title, title_col, sub_labels, is_distorted in lvl2_specs:
        ax.set_title(title, fontsize=9.1, pad=6, loc="left", fontweight="bold", color=title_col)
        vec = np.concatenate([n.data for n in nodes])
        ymax = float(np.max(np.abs(vec))) * 1.18
        ytop = ymax * 1.48
        ybot = -ymax

        if is_distorted:
            ax.add_patch(
                Rectangle(
                    (half, ybot), (N - 1) - half, ytop - ybot,
                    facecolor=warm_tint, edgecolor=C["vermillion"], lw=1.45, zorder=0,
                )
            )
        else:
            ax.add_patch(
                Rectangle(
                    (half, ybot), (N - 1) - half, ytop - ybot,
                    facecolor=sky_tint, edgecolor=C["blue"], lw=1.1, zorder=0,
                )
            )

        for k, (node, (_, pulse_num, _), lbl) in enumerate(zip(nodes, info, sub_labels)):
            x0, x1 = k * q, (k + 1) * q
            seg_x = idx_all[x0:x1]
            p_col = pulse_colors[pulse_num - 1]
            ax.plot(seg_x, node.data, color=p_col, lw=0.80, zorder=3)
            if k > 0:
                div_col = C["vermillion"] if (is_distorted and k == 2) else (C["blue"] if (not is_distorted and k == 2) else "#888888")
                div_lw = 1.45 if k == 2 else 1.0
                ax.axvline(x0, color=div_col, lw=div_lw, zorder=2)

            swapped = is_distorted and (pulse_num != k + 1)
            ec = C["vermillion"] if swapped else p_col
            fc_col = C["vermillion"] if swapped else p_col
            cx = x0 + q / 2 - (0.5 if k == 3 else 0.0)
            ax.text(
                cx, ymax * 1.19, lbl,
                ha="center", va="center", fontsize=6.9, fontweight="bold", color=fc_col,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=ec, lw=0.75, alpha=0.95),
                zorder=4,
            )

        ax.set_ylim(ybot, ytop)
        ax.set_yticks([])
        ax.set_ylabel("Coef.", fontsize=8.0)

    axes[3].set_xlim(0, N - 1)
    axes[3].set_xticks([0, q, half, 3 * q, N - 1])
    axes[3].set_xlabel(
        f"Posição no vetor de amostras/coeficientes (0 a {N - 1}) — dentro de cada bloco, o eixo percorre o tempo",
        fontsize=8.1, labelpad=4,
    )
    axes[3].tick_params(labelsize=7.7)

    # Bottom takeaway (2 compact lines so it never clips at figure margins)
    fig.text(
        0.53, 0.028,
        "No nível 1, o downsampling espelha a saída passa-alta (g): o pulso 4 passa a oscilar mais devagar que o 3.\n"
        "Sem inverter os filtros no nível 2, a onda final sai trocada (1, 2, 4, 3); com a inversão (h, g, g, h), a ordem crescente é restaurada.",
        ha="center", va="center", fontsize=7.6, color="#333333", linespacing=1.35,
    )

    out_path = args.out_dir / "waveletMirroring.pdf"
    fig.savefig(out_path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
