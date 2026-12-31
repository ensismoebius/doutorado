"""Generate the 2x3 wavelet phase-response figure for Chapter 2.

Row 1 shows two narrowband Gaussian wave-packets (0.08*pi and 0.40*pi) that enter
each filter aligned at t = 0: linear phase keeps them aligned, while nonlinear
phase visibly separates them in time.
Row 2 shows the group-delay deviation on one shared vertical scale.

Outputs ``images/waveletPhaseResponse.pdf`` (pure vector PDF, zero raster images).
Run from ``documentation/00-thesis/monography``:
    ~/.venv/bin/python images/generate_wavelet_phase_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pywt
import scipy.signal as sig

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_plot_style as tps


F_LO = 0.08
F_HI = 0.40
N_LO, N_HI = -80, 81
ENV_SIGMA = 5.0
FILTER_NAMES = ("haar", "sym8", "db20")


def compute_phase_results():
    """Compute time-domain wave-packet shifts and group-delay spans for FILTER_NAMES."""
    n = np.arange(N_LO, N_HI, dtype=float)
    env_in = np.exp(-0.5 * (n / ENV_SIGMA) ** 2)
    s_lo = env_in * np.cos(F_LO * np.pi * n)
    s_hi = env_in * np.cos(F_HI * np.pi * n)
    w = np.linspace(0.01, F_HI * np.pi, 400)
    out = {}
    for name in FILTER_NAMES:
        h = np.asarray(pywt.Wavelet(name).dec_lo, dtype=float)
        h = h / np.sum(h)
        y_lo = np.convolve(s_lo, h, mode="same")
        y_hi = np.convolve(s_hi, h, mode="same")
        e_lo = np.abs(sig.hilbert(y_lo))
        e_hi = np.abs(sig.hilbert(y_hi))
        t_lo = float(np.sum(n * e_lo**2) / np.sum(e_lo**2))
        t_hi = float(np.sum(n * e_hi**2) / np.sum(e_hi**2))
        shift = t_hi - t_lo
        _, gd = sig.group_delay((h, [1.0]), w=w)
        gd_dev = gd - float(np.mean(gd))
        gd_span = float(np.max(gd) - np.min(gd))
        out[name] = {
            "len": len(h),
            "t_lo": t_lo,
            "t_hi": t_hi,
            "t_aligned": n - t_lo,
            "e_lo": e_lo / np.max(e_lo),
            "e_hi": e_hi / np.max(e_hi),
            "shift": shift,
            "gd_dev": gd_dev,
            "gd_span": gd_span,
        }
    return w, out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    tps.apply()
    C = tps.OKABE

    specs = [
        ("haar", "Fase linear\nHaar (2 coef.)", C["blue"]),
        ("sym8", "Fase quase linear\nSymlet (sym8, 16 coef.)", C["green"]),
        ("db20", "Fase não linear\nDaubechies (db20, 40 coef.)", C["orange"]),
    ]
    w, computed = compute_phase_results()
    results = {}
    for name, title, color in specs:
        r = dict(computed[name])
        r["title"] = title
        r["color"] = color
        results[name] = r
        print(
            f"{name:6s}: len={r['len']:2d} | t_lo={r['t_lo']:+6.2f}, t_hi={r['t_hi']:+6.2f}, "
            f"shift={r['shift']:+6.2f} samp | gd_span={r['gd_span']:.3f} samp"
        )

    assert abs(results["haar"]["shift"]) < 1e-6 and results["haar"]["gd_span"] < 1e-9
    assert 0.3 < abs(results["sym8"]["shift"]) < 0.8
    assert abs(results["db20"]["shift"]) > 2.5
    assert results["haar"]["gd_span"] < results["sym8"]["gd_span"] < results["db20"]["gd_span"]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.165, wspace=0.20, hspace=0.38)

    xticks_w = [0.0, 0.1 * np.pi, 0.2 * np.pi, 0.3 * np.pi, 0.4 * np.pi]
    xlabels_w = ["0", r"$0{,}1\pi$", r"$0{,}2\pi$", r"$0{,}3\pi$", r"$0{,}4\pi$"]

    for col, (name, _, _) in enumerate(specs):
        r = results[name]
        # Row 0: time-domain alignment of the two wave-packets
        ax = axes[0, col]
        ta = r["t_aligned"]
        mask = (ta >= -13.0) & (ta <= 13.0)
        ax.fill_between(ta[mask], 0.0, r["e_lo"][mask], color=C["blue"], alpha=0.18)
        ax.plot(ta[mask], r["e_lo"][mask], color=C["blue"], lw=1.9, label=r"Baixa freq. ($0{,}08\pi$)")
        ax.plot(ta[mask], r["e_hi"][mask], color=C["orange"], lw=2.0, linestyle="--", label=r"Alta freq. ($0{,}40\pi$)")
        ax.axvline(0.0, color=C["blue"], lw=1.0, linestyle=":", alpha=0.8)
        ax.axvline(r["shift"], color=C["orange"], lw=1.0, linestyle=":", alpha=0.9)

        if abs(r["shift"]) > 1.0:
            ax.annotate(
                "",
                xy=(r["shift"], 1.04),
                xytext=(0.0, 1.04),
                arrowprops=dict(arrowstyle="<->", color=C["vermillion"], lw=1.4),
            )

        ax.set_title(r["title"], fontsize=9.6, pad=9, color="#111111")
        ax.set_xlim(-12.5, 12.5)
        ax.set_ylim(0.0, 1.28)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("Tempo relativo ao pico grave (amostras)", fontsize=7.6)
        ax.grid(True, alpha=0.22, linestyle=":")

        delta_str = f"{abs(r['shift']):.2f}".replace(".", ",")
        bx = 0.96 if col == 2 else 0.04
        bha = "right" if col == 2 else "left"
        ax.text(
            bx,
            0.85,
            f"$\\Delta = {delta_str}$ amostras",
            transform=ax.transAxes,
            ha=bha,
            fontsize=7.6,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=r["color"], alpha=0.92, lw=0.85),
        )
        if col == 0:
            ax.set_ylabel("Envoltória\nnormalizada", fontsize=8.4)
            ax.legend(loc="lower right", fontsize=6.4, frameon=True, borderpad=0.3)
        ax.tick_params(labelsize=7.6)

        # Row 1: group delay deviation (shared vertical scale)
        ax = axes[1, col]
        ax.axhline(0.0, linestyle="--", color="#666666", lw=1.0)
        ax.plot(w, r["gd_dev"], color=r["color"], lw=2.1)
        ax.set_ylim(-2.6, 1.9)
        ax.set_xlim(0.0, 0.4 * np.pi)
        ax.set_xticks(xticks_w)
        ax.set_xticklabels(xlabels_w, fontsize=7.6)
        ax.set_xlabel("Frequência (rad/amostra)", fontsize=8.0)
        ax.grid(True, alpha=0.25, linestyle=":")
        span_str = f"{r['gd_span']:.2f}".replace(".", ",")
        ax.text(
            0.04,
            0.82,
            f"variação total: {span_str} amostras",
            transform=ax.transAxes,
            fontsize=7.4,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=r["color"], alpha=0.92, lw=0.85),
        )
        if col == 0:
            ax.set_ylabel("Desvio de atraso\n$\\tau_g(\\omega) - \\bar{\\tau}_g$ (amostras)", fontsize=8.2)
        ax.tick_params(labelsize=7.6)

    fig.text(
        0.5,
        0.025,
        "Os dois pulsos entram juntos no filtro: na fase linear saem alinhados; na não linear, frequências distintas se separam no tempo.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#333333",
    )

    out_path = args.out_dir / "waveletPhaseResponse.pdf"
    fig.savefig(out_path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
