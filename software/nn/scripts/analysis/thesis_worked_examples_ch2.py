#!/usr/bin/env python3
"""Worked examples of chapter 2 (07-bibliographicRevision.tex, lines 1-733).

Imported by `thesis_worked_examples.py`, which writes every key into
`tables/thesis_worked_examples.tex`. Every design value (pre-emphasis alpha,
LFCC log-energy floor, voice DTWPT level, base facts, descriptor count, scale
bins, figure constants/calculations) is read from its real source. All checks
use `sys.exit("[worked-examples] ...")` so `python -O` cannot strip them.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[1]
REPO = NN.parents[1]
PIPELINE = NN / "scripts/pipeline/thesis"
IMAGES = REPO / "documentation/00-thesis/monography/images"

for p in (str(HERE), str(PIPELINE), str(IMAGES)):
    if p not in sys.path:
        sys.path.insert(0, p)

from thesis_worked_examples import (  # noqa: E402
    Example,
    base_facts as _base_facts,
    cpp_const as _cpp_const,
    fail as _fail,
    voice_level as _voice_level,
)
import thesis_build_text_numbers as TBN  # noqa: E402

GROUP_COEFFS = (0.0, 0.6, -0.2, 0.4, -0.1, -0.3, 0.7, 0.0)


def _checked_voice_rate_and_dur(facts: dict[str, str]) -> tuple[int, int]:
    samples = int(facts["base.coretto.voice.window.samples"])
    rate = int(facts["base.biomex.voice.sample.rate"])
    expected_rate = 2 * int(TBN.NYQUIST_HZ["voice"])
    if rate != expected_rate:
        _fail(f"base.biomex.voice.sample.rate={rate} != 2 * NYQUIST_HZ['voice']={expected_rate}")
    if samples % rate:
        _fail(f"voice window {samples} is not an integer multiple of {rate}")
    return rate, samples // rate


def dmey_flatness() -> Example:
    """Ch. 2, fig:nomaximallyflat (07:70): filtro dmey via generate_wavelet_flatness_figure.py."""
    import numpy as np
    import generate_wavelet_flatness_figure as g_flat
    f, mag, n_len = g_flat.response("dmey")
    overshoot = float(np.max(mag[f <= g_flat.PASS_EDGE]) - 1.0) * 1e3
    if not (2.5 < overshoot < 3.5):
        _fail(f"dmey: 07:70 says 'cerca de 3 milésimos acima de 1', got {overshoot:.3f}")
    e = Example("dmey")
    e.put("len", n_len)
    e.put("overshoot", round(overshoot))
    return e


def phase_response_ex() -> Example:
    """Ch. 2, fig:respostaFase (07:88): deslocamentos de grupo de haar, sym8, db20."""
    import generate_wavelet_phase_figure as g_phase
    _, computed = g_phase.compute_phase_results()
    e = Example("phase")
    e.put("flo", g_phase.F_LO, 2)
    e.put("fhi", g_phase.F_HI, 2)
    for name in g_phase.FILTER_NAMES:
        e.put(f"{name}.d", abs(computed[name]["shift"]), 2)
    return e


def mirroring_ex() -> Example:
    """Ch. 2, fig:espelhamentoWavelet (07:193, 197): parâmetros importados do script da figura."""
    import generate_wavelet_mirroring_figure as g_mir
    e = Example("mirror")
    e.put("n", g_mir.N)
    e.put("fs", g_mir.FS)
    e.put("nyq", g_mir.FS / 2)
    for i, f in enumerate(g_mir.FREQS, 1):
        e.put(f"f{i}", f, 1)
    return e


def nyquist_example() -> Example:
    """Ch. 2, Sinais digitais e subamostragem (07:25-29)."""
    e = Example("nyq")
    for sig, name in (("voice", "voice"), ("eegpron", "eeg")):
        nyq = TBN.NYQUIST_HZ[sig]
        fs = 2 * nyq
        e.put(f"{name}.fs", fs)
        e.put(f"{name}.nyq", fs / 2)
    return e


def decibel_example() -> Example:
    """Ch. 2, Filtros digitais wavelet: ganho em dB (07:47-56)."""
    e = Example("db")
    r_half, r_thou = 0.5, 0.001
    e.put("half.r", r_half, 1)
    lg_half = e.put("half.log", math.log10(r_half), 3)
    e.put("half.db", 20 * lg_half, 0, exact=20 * math.log10(r_half))
    e.put("thou.r", r_thou, 3)
    lg_thou = e.put("thou.log", math.log10(r_thou), 0)
    e.put("thou.db", 20 * lg_thou, 0, exact=20 * math.log10(r_thou))
    p_ratio = e.put("half.pr", r_half ** 2, 2)
    e.put("half.pdb", 10 * math.log10(p_ratio), 0, exact=10 * math.log10(r_half ** 2))
    return e


def mallat_haar() -> Example:
    """Ch. 2, Algoritmo de Mallat para Haar (07:112-169): convolução + decimação reais."""
    signal = (1, 2, 3, 4)
    h = (1.0, 1.0)
    g = (1.0, -1.0)
    approx = [int(h[0] * signal[i] + h[1] * signal[i + 1]) for i in range(0, len(signal), 2)]
    detail = [int(g[0] * signal[i] + g[1] * signal[i + 1]) for i in range(0, len(signal), 2)]
    interleaved = [val for pair in zip(approx, detail) for val in pair]
    separated = approx + detail
    e = Example("haar")
    for i, x in enumerate(signal, 1):
        e.put(f"s{i}", x)
    for i, x in enumerate(interleaved, 1):
        e.put(f"m{i}", x)
    for i, x in enumerate(separated, 1):
        e.put(f"r{i}", x)
    return e


def subband_width(level: int) -> Example:
    """Ch. 2, Largura das sub-bandas DTWPT no nível escolhido da voz (07:207-212)."""
    n_bands = 2 ** level
    v_nyq = TBN.NYQUIST_HZ["voice"]
    e_nyq = TBN.NYQUIST_HZ["eegpron"]
    v_df = v_nyq / n_bands
    e_df = e_nyq / n_bands
    e = Example("dtwpt4")
    e.put("bands", n_bands)
    e.put("voice.nyq", v_nyq)
    e.put("voice.df", v_df, 3)
    e.put("voice.b2.hi", 2 * v_df, 2)
    e.put("voice.b16.lo", (n_bands - 1) * v_df, 3)
    e.put("eeg.nyq", e_nyq)
    e.put("eeg.df", e_df)
    return e


def preemphasis() -> Example:
    """Ch. 2, Pré-ênfase do sinal de voz (07:265-268). Alpha lido de ThesisFeatureExtractionInternal.hpp:56."""
    alpha = _cpp_const("src/experiments/thesis/lib/src/ThesisFeatureExtractionInternal.hpp", "kPreEmphasisAlpha")
    x = (1.0, 0.9, 0.6)
    e = Example("preemph")
    a = e.put("alpha", alpha, 2)
    x0, x1, x2 = e.put("x0", x[0], 1), e.put("x1", x[1], 1), e.put("x2", x[2], 1)
    e.put("y1", x1 - a * x0, 2, exact=x[1] - alpha * x[0])
    p2 = e.put("p2", a * x1, 3, exact=alpha * x[1])
    e.put("y2", x2 - p2, 3, exact=x[2] - alpha * x[1])
    return e


def preemph_octaves_and_vowel(db: pathlib.Path | None) -> Example:
    """Ch. 2, pré-ênfase (07:249-255, 272, 276): oitavas, ganhos e (se db!=None) vogal /a/ de Coretto."""
    import numpy as np
    from scipy import signal as sig
    import generate_preemphasis_figure as g_pre
    alpha_cpp = _cpp_const("src/experiments/thesis/lib/src/ThesisFeatureExtractionInternal.hpp", "kPreEmphasisAlpha")
    if g_pre.ALPHA != alpha_cpp:
        _fail(f"generate_preemphasis_figure.ALPHA={g_pre.ALPHA} != C++ {alpha_cpp}")
    f_lo, f_hi = 125, 4000
    ratio = f_hi // f_lo
    octs = int(round(math.log2(ratio)))
    slope = -6
    loss_db = octs * slope
    e = Example("pre_ex")
    e.put("flo", f_lo)
    e.put("fhi", f_hi)
    e.put("fhi.khz", f_hi // 1000)
    e.put("slope", slope)
    e.put("slope.abs", abs(slope))
    e.put("ratio", ratio)
    e.put("octs", octs)
    e.put("loss", loss_db)
    e.put("loss.abs", abs(loss_db))
    e.put("powexp", loss_db // 10)
    e.put("powden", int(round(10 ** (abs(loss_db) / 10))))
    e.put("g125", float(g_pre.preemphasis_gain_db(125.0)), 0)
    e.put("g1k", float(g_pre.preemphasis_gain_db(1000.0)), 0)
    e.put("g4k", float(g_pre.preemphasis_gain_db(4000.0)), 0)
    if db is not None:
        if not db.exists():
            _fail(f"missing Coretto DB: {db}")
        band_hz = (2000, 8000)  # where the text compares the two spectra
        e.put("band.lo.khz", band_hz[0] // 1000)
        e.put("band.hi.khz", band_hz[1] // 1000)
        x = g_pre.vowel(str(db))
        for tag, s in (("bef", x), ("aft", g_pre.preemphasis(x))):
            fw, p = sig.welch(s, fs=g_pre.FS, window="hann", nperseg=4096, noverlap=2048)
            keep = (fw >= 80) & (fw <= 10000)
            pdb = 10 * np.log10(p[keep] + 1e-20)
            pdb_rel = pdb - pdb.max()
            band = (fw[keep] >= band_hz[0]) & (fw[keep] <= band_hz[1])
            e.put(f"{tag}.lo", -float(np.max(pdb_rel[band])), 0)
            e.put(f"{tag}.hi", -float(np.min(pdb_rel[band])), 0)
    return e


def desc_energy() -> Example:
    """Ch. 2, Descritor 1: Energia (07:328, 335-338)."""
    e = Example("d_energy")
    for i, c in enumerate(GROUP_COEFFS):
        e.put(f"c{i}", c, 1 if c != 0 else 0)
    sqs = [e.put(f"sq{i}", c * c, 2 if c != 0 else 0) for i, c in enumerate(GROUP_COEFFS)]
    e.put("sum", sum(sqs), 2, exact=sum(c * c for c in GROUP_COEFFS))
    return e


def desc_zcr() -> Example:
    """Ch. 2, Descritor 2: Taxa de cruzamentos por zero (07:347-349)."""
    e = Example("d_zcr")
    signs = [1 if c >= 0 else -1 for c in GROUP_COEFFS]
    flips = sum(signs[i] != signs[i - 1] for i in range(1, len(signs)))
    denom = len(signs) - 1
    e.put("flips", flips)
    e.put("m", len(signs))
    e.put("denom", denom)
    e.put("z", flips / denom, 3, exact=flips / denom)
    return e


def desc_entropy() -> Example:
    """Ch. 2, Descritor 3: Entropia de Shannon (07:375-380)."""
    e = Example("d_ent")
    abs_c = [abs(c) for c in GROUP_COEFFS]
    for i, a in enumerate(abs_c):
        e.put(f"a{i}", a, 1 if a != 0 else 0)
    amp = e.put("amp", sum(abs_c), 1)
    terms = []
    idx = 0
    for a in abs_c:
        if a == 0:
            continue
        idx += 1
        p = e.put(f"p{idx}", a / amp, 4)
        terms.append(e.put(f"t{idx}", -p * math.log2(p), 3, exact=-(a / sum(abs_c)) * math.log2(a / sum(abs_c))))
    h_exact = sum(-(a / sum(abs_c)) * math.log2(a / sum(abs_c)) for a in abs_c if a > 0)
    e.put("h", sum(terms), 3, exact=h_exact)
    return e


def entropy_and_teager_tables() -> Example:
    """Ch. 2, extremos da entropia (07:362-368) e tabela lento/rápido de Teager (07:388-394)."""
    import numpy as np
    m = len(GROUP_COEFFS)
    e = Example("d_tab")
    e.put("ent.m", m)
    e.put("ent.max", math.log2(m))
    n_osc = 64  # chosen for the example
    e.put("teag.n", n_osc)
    for tag, w in (("slow", 0.1), ("fast", math.pi / 2)):
        c = np.cos(w * np.arange(n_osc))
        e.put(f"teag.{tag}.e", float(np.sum(c ** 2)), 1)
        e.put(f"teag.{tag}.psi", float(np.mean(c[1:-1] ** 2 - c[:-2] * c[2:])), 3)
    e.put("teag.slow.w", 0.1, 1)
    return e


def desc_teager() -> Example:
    """Ch. 2, Descritor 4: Energia de Teager (07:400-407)."""
    e = Example("d_teager")
    psis = []
    for i in range(1, len(GROUP_COEFFS) - 1):
        c_prev, c_cur, c_next = GROUP_COEFFS[i - 1], GROUP_COEFFS[i], GROUP_COEFFS[i + 1]
        prod = c_prev * c_next
        if prod > 0:
            e.put(f"sq{i}", c_cur * c_cur, 2)
            e.put(f"prod{i}", prod, 2)
        elif prod < 0:
            e.put(f"sq{i}", c_cur * c_cur, 2)
            p_neg = e.put(f"negprod{i}", -prod, 2)
            if p_neg <= 0:
                _fail(f"d_teager: expected positive negprod{i}, got {p_neg}")
        psi_val = e.put(f"psi{i}", c_cur * c_cur - prod, 2)
        if i == 2:
            if psi_val >= 0:
                _fail(f"d_teager: 07:407 omits '+' before psi2 assuming psi2 < 0, got {psi_val}")
        elif psi_val <= 0:
            _fail(f"d_teager: 07:407 writes '+' before psi{i} assuming psi{i} > 0, got {psi_val}")
        psis.append(psi_val)
    s = e.put("sum", sum(psis), 2)
    n_inner = e.put("n", len(psis))
    e.put("mean", s / n_inner, 2, exact=sum(psis) / len(psis))
    return e


def desc_jitter_shimmer() -> Example:
    """Ch. 2, Descritores 5 e 6: Jitter e shimmer (07:426-435)."""
    positions = (1, 3, 6)
    heights = (0.6, 0.4, 0.7)
    e = Example("d_js")
    k = e.put("k", len(positions))
    for i, (pos, h) in enumerate(zip(positions, heights), 1):
        e.put(f"n{i}", pos)
        e.put(f"a{i}", h, 1)
    t1 = e.put("t1", positions[1] - positions[0])
    t2 = e.put("t2", positions[2] - positions[1])
    t_mean = e.put("tmean", (t1 + t2) / 2, 1)
    t_diff = e.put("tdiff", abs(t2 - t1))
    e.put("jitter", t_diff / t_mean, 1, exact=(abs(t2 - t1) / ((t1 + t2) / 2)))
    e.put("jitter.pct", 100 * (abs(t2 - t1) / ((t1 + t2) / 2)), 0)
    a_sum = e.put("asum", sum(heights), 1)
    a_mean = e.put("amean", a_sum / k, 3, exact=sum(heights) / len(heights))
    d1 = e.put("ad1", abs(heights[1] - heights[0]), 1)
    d2 = e.put("ad2", abs(heights[2] - heights[1]), 1)
    d_mean = e.put("admean", 0.5 * (d1 + d2), 2)
    e.put("shimmer", d_mean / a_mean, 3, exact=(0.5 * (d1 + d2) / (sum(heights) / len(heights))))
    return e


def bark_formula_ex() -> Example:
    """Ch. 2, exemplo da fórmula Bark (07:495-499): usa TBN.hz_to_scale para o total."""
    f = 1000.0
    t1 = 13.0 * math.atan(0.00076 * f)
    t2 = 3.5 * math.atan((f / 7500.0) ** 2)
    z1k = TBN.hz_to_scale("bark", f)
    if abs((t1 + t2) - z1k) > 1e-12:
        _fail(f"bark_f: parts ({t1} + {t2} = {t1 + t2}) do not match hz_to_scale('bark', 1000)={z1k}")
    z10k = TBN.hz_to_scale("bark", 10000.0)
    z11k = TBN.hz_to_scale("bark", 11000.0)
    e = Example("bark_f")
    e.put("arg2", (f / 7500.0) ** 2, 4)
    e.put("t1", t1, 3)
    e.put("t2", t2, 3)
    e.put("z1k", z1k, 2)
    e.put("z10k", z10k, 3)
    e.put("z11k", z11k, 3)
    e.put("diff", z11k - z10k, 2)
    return e


def mel_formula_ex() -> Example:
    """Ch. 2, exemplo da fórmula Mel (07:463-471): usa TBN.hz_to_scale."""
    f = 1000.0
    ratio = 1.0 + f / 700.0
    log_r = math.log10(ratio)
    m1k = TBN.hz_to_scale("mel", f)
    if abs(2595.0 * log_r - m1k) > 1e-9:
        _fail(f"mel_f: formula ({2595.0 * log_r}) does not match hz_to_scale('mel', 1000)={m1k}")
    m10k = TBN.hz_to_scale("mel", 10000.0)
    m11k = TBN.hz_to_scale("mel", 11000.0)
    e = Example("mel_f")
    e.put("ratio", ratio, 4)
    e.put("log", log_r, 4)
    e.put("m1k", m1k, 0)
    e.put("m10k", m10k, 1)
    e.put("m11k", m11k, 1)
    e.put("diff", m11k - m10k, 1)
    return e


def bark_grouping(level: int) -> Example:
    """Ch. 2, Agrupamento das sub-bandas pelas escalas Mel e Bark (07:542-548)."""
    nyq = TBN.NYQUIST_HZ["voice"]
    n_bands = 2 ** level
    n_bins = TBN.SCALE_BINS["bark"]
    df = nyq / n_bands
    e = Example("bark_ex")
    e.put("bins", n_bins)
    e.put("nyq", nyq)
    z_nyq = e.put("znyq", TBN.hz_to_scale("bark", nyq), 2)
    for b in (1, n_bands):
        fc_exact = (b - 0.5) * df
        fc = e.put(f"f{b}", fc_exact, 2)
        zb = e.put(f"z{b}", TBN.hz_to_scale("bark", fc), 3, exact=TBN.hz_to_scale("bark", fc_exact))
        ratio = e.put(f"r{b}", (zb / z_nyq) * n_bins, 2,
                      exact=(TBN.hz_to_scale("bark", fc_exact) / TBN.hz_to_scale("bark", nyq)) * n_bins)
        e.put(f"bin{b}", math.floor(ratio) + 1)
    return e


def grupos_escala_rows(level: int) -> Example:
    """Ch. 2, tab:gruposEscala (07:567-578): 12 linhas agrupadas dinamicamente."""
    nyq = TBN.NYQUIST_HZ["voice"]
    df = nyq / (2 ** level)
    bark = TBN.scale_bins(level, "voice")["bark"]
    mel = TBN.scale_bins(level, "voice")["mel"]
    if not (bark[0] == 7 and bark[1] == 13):
        _fail(f"07:702 says voice Bark sub-bands 1->7 and 2->13, got {bark[0]}, {bark[1]}")
    if not (bark[6] == bark[7] == 22):
        _fail(f"07:702 says voice Bark sub-bands 7,8->22, got {bark[6]}, {bark[7]}")
    if not all(bark[i] == 24 for i in range(10, 16)):
        _fail(f"07:702 says voice Bark sub-bands 11..16->24, got {bark[10:16]}")
    if not (len(set(bark)) == 9 and len(set(mel)) == 11):
        _fail(f"07:702 says 9 Bark / 11 Mel voice groups, got {len(set(bark))} / {len(set(mel))}")
    for sc in ("bark", "mel"):
        eb = TBN.scale_bins(level, "eegpron")[sc]
        if not (len(set(eb)) == len(eb) == 16):
            _fail(f"07:702 says 16 distinct EEG {sc} groups, got {len(set(eb))}/{len(eb)}")
        if sc == "bark" and not (eb[0] == 1 and eb[1] == 3 and eb[-1] == 24):
            _fail(f"07:702 says EEG Bark 1->1, 2->3, 16->24, got {eb[0]}, {eb[1]}, {eb[-1]}")
    groups: list[list[int]] = []
    for k in range(1, 2 ** level + 1):
        b, m = bark[k - 1], mel[k - 1]
        if groups and groups[-1][2] == b and groups[-1][3] == m:
            groups[-1][1] = k
        else:
            groups.append([k, k, b, m])
    if len(groups) != 12:
        _fail(f"expected 12 grouped rows in tab:gruposEscala, got {len(groups)}")

    def _fmt_hz_tab(v: float) -> str:
        if v == 0:
            return "0"
        if v >= 10000:
            return f"{v:,.1f}".replace(",", r"\,").replace(".", ",")
        return f"{v:.1f}".replace(".", ",")

    e = Example("gr_row")
    for idx, (k0, k1, b, m) in enumerate(groups, 1):
        lbl = str(k0) if k0 == k1 else (f"{k0} e {k1}" if k1 == k0 + 1 else f"{k0} a {k1}")
        lo = _fmt_hz_tab((k0 - 1) * df)
        hi = _fmt_hz_tab(k1 * df)
        e.put_text(f"r{idx}.row", f"{lbl} & {lo} -- {hi} & {b} & {m}")
    return e


def lfcc_filters() -> Example:
    """Ch. 2, Coeficientes LFCC: centros dos filtros (07:598-603)."""
    f_min, f_max, k = 300, 3400, 4
    e = Example("lfcc_f")
    e.put("fmin", f_min)
    e.put("fmax", f_max)
    e.put("k", k)
    span = e.put("span", f_max - f_min)
    denom = e.put("denom", k + 1)
    step = e.put("step", span / denom)
    for i in range(1, k + 1):
        e.put(f"f{i}", f_min + i * step)
    return e


def lfcc_dct() -> Example:
    """Ch. 2, Coeficientes LFCC: DCT com K=4 e N=2 (07:608-615)."""
    log_e = (1.0, 2.0, 0.5, 0.0)
    k = len(log_e)
    e = Example("lfcc_dct")
    for i, le in enumerate(log_e, 1):
        e.put(f"e{i}", le)
    e.put("c0", sum(log_e), 1)
    cos_vals = []
    for i in range(1, k + 1):
        exact = math.cos(math.pi * (2 * i - 1) / (2 * k))
        cos_vals.append(e.put(f"cos{i}", exact, 4))
    prods = [e.put(f"p{i + 1}", log_e[i] * cos_vals[i], 4) for i in range(3)]
    if not (prods[0] > 0 and prods[1] > 0 and prods[2] < 0):
        _fail(f"lfcc_dct: 07:613 prints p1 + p2 p3 assuming p1,p2>0 and p3<0, got {prods}")
    c1_exact = sum(log_e[i] * math.cos(math.pi * (2 * (i + 1) - 1) / (2 * k)) for i in range(k))
    e.put("c1", sum(prods), 4, exact=c1_exact)
    return e


def lfcc_floor() -> Example:
    """Ch. 2, Coeficientes LFCC: piso logarítmico (ThesisHandcraftedFeatures.cpp:194)."""
    eps = _cpp_const("src/experiments/thesis/lib/src/ThesisHandcraftedFeatures.cpp", "kLogEnergyFloor")
    exp = int(round(math.log10(eps)))
    e = Example("lfcc_eps")
    e.put("exp", exp)
    ln10 = e.put("ln10", math.log(10), 4)
    e.put("out", exp * ln10, 2, exact=math.log(eps))
    return e


def mfcc_classic_vs_thesis(level: int, facts: dict[str, str]) -> Example:
    """Ch. 2, tab:mfccClassicoTese (07:642-648). Duração lida de base_facts.csv."""
    fs, dur_s = _checked_voice_rate_and_dur(facts)
    win_ms, hop_ms, n_mfcc = 25, 10, 13  # cited classic speech MFCC practice
    win_samples = math.floor(fs * win_ms / 1000)
    hop_samples = math.floor(fs * hop_ms / 1000)
    n_frames = (dur_s * fs - win_samples) // hop_samples + 1
    dims_frame = 3 * n_mfcc
    mel_groups = len(set(TBN.scale_bins(level, "voice")["mel"]))
    n_desc = len(TBN.PROFILES.DESCRIPTORS)
    e = Example("mfcc_cmp")
    e.put("dur", dur_s)
    e.put("win.ms", win_ms)
    e.put("hop.ms", hop_ms)
    e.put("coefs", n_mfcc)
    e.put("win.samples", win_samples)
    e.put("frames", n_frames)
    e.put("perframe", dims_frame)
    ct = int(round(n_frames * dims_frame))
    if ct != n_frames * dims_frame:
        _fail(f"mfcc_cmp: non-integer classic total {n_frames * dims_frame}")
    e.put_text("classic.total.fmt", f"{ct:,}".replace(",", r"\,"))
    e.put("thesis.groups", mel_groups)
    e.put("thesis.others", n_desc - 1)
    e.put("thesis.total", mel_groups + mel_groups * (n_desc - 1))
    return e


def base_and_vec_facts(facts: dict[str, str]) -> Example:
    """Ch. 2, fatos de base_facts.csv e tamanho de vetor (07:633, 652, 722, 730)."""
    v_samples = int(facts["base.coretto.voice.window.samples"])
    v_rate, dur_s = _checked_voice_rate_and_dur(facts)
    e_rate = int(facts["base.biomex.eeg.sample.rate"])
    n_subjects = int(facts["base.coretto.subjects"])
    n_desc = len(TBN.PROFILES.DESCRIPTORS)
    e_samples = dur_s * e_rate
    e = Example("bf")
    e.put_text("v.samples.fmt", f"{v_samples:,}".replace(",", r"\,"))
    e.put("v.khz", v_rate / 1000, 1)
    e.put("e.samples", e_samples)
    e.put("e.hz", e_rate)
    e.put("k3.vec", 3 * n_desc)
    e.put("lvl5.b", 2 ** 5)
    e.put("lvl6.b", 2 ** 6)
    mean_utt = int(facts["base.coretto.trials.pronounced"]) / n_subjects
    if not (125 <= mean_utt <= 135):
        _fail(f"07:652 says 'cerca de 130 locuções', got {mean_utt:.1f} ({facts['base.coretto.trials.pronounced']}/{n_subjects})")
    return e


def linear_scale_spacing(level: int) -> Example:
    """Ch. 2, Aplicabilidade das escalas Bark e Mel ao EEG (07:681-686)."""
    n_bands = 2 ** level
    e = Example("eeg_sp")
    e.put("bands", n_bands)
    e.put("bark.bins", TBN.SCALE_BINS["bark"])
    e.put("bark.step", TBN.SCALE_BINS["bark"] / n_bands, 1)
    e.put("mel.bins", TBN.SCALE_BINS["mel"])
    e.put("mel.step", TBN.SCALE_BINS["mel"] / n_bands, 2)
    return e


def table_scale_bins_rows(level: int) -> Example:
    """Ch. 2, tab:gruposEscala (07:565-580) e tab:intervalosEegVoz (07:711-716)."""
    e = Example("tab_bins")
    for label, sig, scale in (
        ("eeg.bark", "eegpron", "bark"),
        ("eeg.mel", "eegpron", "mel"),
        ("voice.bark", "voice", "bark"),
        ("voice.mel", "voice", "mel"),
    ):
        bins = TBN.scale_bins(level, sig)[scale]
        e.put_text(f"{label}.row", " & ".join(str(b) for b in bins) + f" & {len(set(bins))}")
        if sig == "voice":
            e.put(f"{label}.groups", len(set(bins)))
    return e


def examples(
    db: pathlib.Path | None,
    base_facts: pathlib.Path,
    perfold_profiles: pathlib.Path,
) -> list[Example]:
    """Build all 25 worked examples of chapter 2 (lines 1-733)."""
    level = _voice_level(perfold_profiles)
    facts = _base_facts(base_facts)
    return [
        dmey_flatness(),
        phase_response_ex(),
        mirroring_ex(),
        nyquist_example(),
        decibel_example(),
        mallat_haar(),
        subband_width(level),
        preemphasis(),
        preemph_octaves_and_vowel(db),
        desc_energy(),
        desc_zcr(),
        desc_entropy(),
        entropy_and_teager_tables(),
        desc_teager(),
        desc_jitter_shimmer(),
        mel_formula_ex(),
        bark_formula_ex(),
        bark_grouping(level),
        grupos_escala_rows(level),
        lfcc_filters(),
        lfcc_dct(),
        lfcc_floor(),
        mfcc_classic_vs_thesis(level, facts),
        base_and_vec_facts(facts),
        linear_scale_spacing(level),
        table_scale_bins_rows(level),
    ]
