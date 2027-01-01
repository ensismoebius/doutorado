#!/usr/bin/env python3
"""Worked examples of chapter 2, lines 1997-2534 (TDBN, firing rate, Kaiming, ResNet, t-test/Holm/CI)."""
from __future__ import annotations

import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[1]

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

if str(HERE.parent / "lib") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "lib"))
import thesis_parameters  # noqa: E402
from thesis_worked_examples import Example, fail, fmt_num as n, fmt_paren as np_  # noqa: E402


def tdbn_scale_and_examples(beta_r: float = 0.8187, i_lo: float = 0.02, i_mid: float | None = None, i_hi: float = 3.0, i_vhi: float = 30.0, kappa: float = 5.0, vth: float = 1.0) -> Example:
    """07:2000-2175: problema da escala LIF, TDBN, BNTT, invariância e fusão linear+TDBN."""
    if i_mid is None:
        fail("tdbn: i_mid must be passed from ex.lif.iin")
    e = Example("tdbn")
    e.put("ilo", i_lo, 2)
    e.put("ihi", i_hi)
    e.put("ivhi", i_vhi)
    # Check spike regimes directly with the LIF recurrence V[t] = beta * V[t-1] + I_in
    v_mid = 0.0
    mid_spikes: list[int] = []
    for step in range(1, 10):
        v_mid = beta_r * v_mid + i_mid
        if v_mid > vth:
            mid_spikes.append(step)
            v_mid = 0.0
    if not mid_spikes:
        fail(f"tdbn: expected periodic spike for i_mid={i_mid}")
    e.put("mid.period", mid_spikes[0])
    # Both i_hi and i_vhi must spike at every step (even from V=0)
    if not (i_hi > vth and i_vhi > vth):
        fail(f"tdbn: expected i_hi={i_hi} and i_vhi={i_vhi} to exceed vth={vth} on every step")
    # Surrogate derivative at threshold: kappa * exp(0)
    e.put("sg.at_vth", kappa * math.exp(0.0))
    # Steady state V* = I_in / (1 - beta)
    one_m_b = e.put("omb", 1.0 - beta_r, 4)
    v_star = e.put("vstar", i_lo / one_m_b, 4)
    e.put_text("eq.vstar", f"\\frac{{{n(i_lo, 2)}}}{{1 - {n(beta_r, 4)}}} = \\frac{{{n(i_lo, 2)}}}{{{n(one_m_b, 4)}}} \\approx {n(v_star, 4)}")
    if not (v_star < vth):
        fail(f"tdbn: expected silent neuron V*={v_star} < Vth={vth}")
    # Surrogate at V* and at V=3
    gap_lo = e.put("gap.lo", abs(v_star - vth), 4)
    k_gap_lo = e.put("kgap.lo", kappa * gap_lo, 4)
    exp_lo = e.put("exp.lo", math.exp(-k_gap_lo), 5)
    sg_lo = e.put("sg.lo", kappa * exp_lo, 4, exact=kappa * math.exp(-kappa * abs(v_star - vth)))
    e.put_text("eq.sg.lo1", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times |{n(v_star, 4)} - {n(vth)}|}}")
    e.put_text("eq.sg.lo1b", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times {n(gap_lo, 4)}}}")
    e.put_text("eq.sg.lo2", f"{n(kappa)} \\times e^{{-{n(k_gap_lo, 4)}}}")
    e.put_text("eq.sg.lo3", f"{n(kappa)} \\times {n(exp_lo, 5)} \\approx {n(sg_lo, 4)}")
    gap_hi = abs(i_hi - vth)
    exp_hi = e.put("exp.hi", math.exp(-kappa * gap_hi), 7)
    sg_hi = e.put("sg.hi", kappa * exp_hi, 6, exact=kappa * math.exp(-kappa * gap_hi))
    e.put_text("eq.sg.hi1", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times |{n(i_hi)} - {n(vth)}|}}")
    e.put_text("eq.sg.hi2", f"{n(kappa)} \\times e^{{-{n(round(kappa * gap_hi, 10))}}}")
    e.put_text("eq.sg.hi3", f"{n(kappa)} \\times {n(exp_hi, 7)} \\approx {n(sg_hi, 6)}")
    e.put_text("eq.sg.hi", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times |{n(i_hi)} - {n(vth)}|}} = {n(kappa)} \\times e^{{-{n(round(kappa * gap_hi, 10))}}} \\approx {n(kappa)} \\times {n(exp_hi, 7)} \\approx {n(sg_hi, 6)}")
    # TDBN pool example (T=2, B=2, X=[0, 2, 4, 6])
    t_steps, b_size = 2, 2
    xs = (0.0, 2.0, 4.0, 6.0)
    n_tot = t_steps * b_size
    e.put("t", t_steps)
    e.put("b", b_size)
    e.put("n", n_tot)
    for i, x in enumerate(xs, start=1):
        e.put(f"x{i}", x)
    s_x = e.put("sum", sum(xs))
    mu = e.put("mu", s_x / len(xs))
    sq_devs = tuple((x - mu) ** 2 for x in xs)
    var_s = e.put("var.sum", sum(sq_devs))
    var = e.put("var", var_s / len(xs))
    sd = e.put("std", math.sqrt(var), 4)
    xh = [e.put(f"xh{i}", (xs[i - 1] - mu) / sd, 4, exact=(xs[i - 1] - mu) / math.sqrt(var)) for i in range(1, 5)]
    e.put_text(
        "eq.mu",
        f"\\frac{{{'+'.join(n(x) for x in xs)}}}{{{n(n_tot)}}} = \\frac{{{n(s_x)}}}{{{n(n_tot)}}} = {n(mu)}",
    )
    e.put_text(
        "eq.var",
        f"\\frac{{{'+'.join(f'({n(x)}-{n(mu)})^2' for x in xs)}}}{{{n(n_tot)}}} = "
        f"\\frac{{{'+'.join(n(d) for d in sq_devs)}}}{{{n(n_tot)}}} = "
        f"\\frac{{{n(var_s)}}}{{{n(n_tot)}}} = {n(var)}",
    )
    e.put_text(
        "eq.xh1",
        f"\\frac{{{n(xs[0])}-{n(mu)}}}{{\\sqrt{{{n(var)}}}}} = "
        f"\\frac{{{n(xs[0] - mu)}}}{{\\sqrt{{{n(var)}}}}} \\approx "
        f"\\frac{{{n(xs[0] - mu)}}}{{{n(sd, 4)}}} \\approx {n(xh[0], 4)}",
    )
    # BNTT per-step mean/var
    s1_vals, s2_vals = xs[:2], xs[2:]
    s1_mu = e.put("bntt.s1.mu", sum(s1_vals) / len(s1_vals))
    s1_var = e.put("bntt.s1.var", sum((x - s1_mu) ** 2 for x in s1_vals) / len(s1_vals))
    s2_mu = e.put("bntt.s2.mu", sum(s2_vals) / len(s2_vals))
    s2_var = e.put("bntt.s2.var", sum((x - s2_mu) ** 2 for x in s2_vals) / len(s2_vals))
    e.put("bntt.xh1", (s1_vals[0] - s1_mu) / math.sqrt(s1_var))
    e.put("bntt.xh2", (s1_vals[1] - s1_mu) / math.sqrt(s1_var))
    e.put("bntt.xh3", (s2_vals[0] - s2_mu) / math.sqrt(s2_var))
    e.put("bntt.xh4", (s2_vals[1] - s2_mu) / math.sqrt(s2_var))
    e.put_text("eq.bntt.s1.mu", f"\\frac{{{n(s1_vals[0])}+{n(s1_vals[1])}}}{{{n(b_size)}}} = {n(s1_mu)}")
    e.put_text("eq.bntt.s1.var", f"\\frac{{({n(s1_vals[0])}-{n(s1_mu)})^2+({n(s1_vals[1])}-{n(s1_mu)})^2}}{{{n(b_size)}}} = {n(s1_var)}")
    e.put_text("eq.bntt.s2.mu", f"\\frac{{{n(s2_vals[0])}+{n(s2_vals[1])}}}{{{n(b_size)}}} = {n(s2_mu)}")
    e.put_text("eq.bntt.s2.var", f"\\frac{{({n(s2_vals[0])}-{n(s2_mu)})^2+({n(s2_vals[1])}-{n(s2_mu)})^2}}{{{n(b_size)}}} = {n(s2_var)}")
    # Vth = 2 scaled values
    vth2 = 2.0
    e.put("vth1", vth)
    e.put("vth2", vth2)
    y2 = [e.put(f"y2.{i}", vth2 * (xs[i - 1] - mu) / math.sqrt(var), 4) for i in range(1, 5)]
    for i in range(1, 5):
        diff = xs[i - 1] - mu
        e.put_text(f"eq.tab.xh{i}", f"{n(diff)}/\\sqrt{{{n(var)}}} \\approx {n(xh[i - 1], 4)}")
        e.put_text(f"eq.y2.{i}", f"{n(vth2 * diff)}/\\sqrt{{{n(var)}}} \\approx {n(y2[i - 1], 4)}")
    # Scaled 10x invariance
    scale = 10.0
    xs10 = tuple(scale * x for x in xs)
    e.put("s10.scale", scale)
    for i, x10 in enumerate(xs10, start=1):
        e.put(f"s10.x{i}", x10)
    s10_sum = e.put("s10.sum", sum(xs10))
    mu10 = e.put("s10.mu", s10_sum / len(xs10))
    sq10 = tuple((x - mu10) ** 2 for x in xs10)
    v10s = e.put("s10.varsum", sum(sq10))
    v10 = e.put("s10.var", v10s / len(xs10))
    sd10 = e.put("s10.std", math.sqrt(v10), 4)
    xh1_10 = e.put("s10.xh1", (xs10[0] - mu10) / math.sqrt(v10), 4)
    e.put_text(
        "eq.s10.mu",
        f"\\frac{{{'+'.join(n(x) for x in xs10)}}}{{{n(n_tot)}}} = \\frac{{{n(s10_sum)}}}{{{n(n_tot)}}} = {n(mu10)}",
    )
    e.put_text(
        "eq.s10.var1",
        f"\\frac{{{'+'.join(f'({n(x)}-{n(mu10)})^2' for x in xs10)}}}{{{n(n_tot)}}}",
    )
    e.put_text(
        "eq.s10.var2",
        f"\\frac{{{'+'.join(n(d) for d in sq10)}}}{{{n(n_tot)}}} = \\frac{{{n(v10s)}}}{{{n(n_tot)}}} = {n(v10)}",
    )
    e.put_text(
        "eq.s10.xh1",
        f"\\frac{{{n(xs10[0])}-{n(mu10)}}}{{\\sqrt{{{n(v10)}}}}} \\approx "
        f"\\frac{{{n(xs10[0] - mu10)}}}{{{n(sd10, 4)}}} \\approx {n(xh1_10, 4)}",
    )
    # Fused Linear + TDBN (w=2, b=0, u=1)
    w_lin, b_lin, u_lin = 2.0, 0.0, 1.0
    e.put("w", w_lin)
    e.put("b_lin", b_lin)
    e.put("u", u_lin)
    w_p = e.put("wp", w_lin / math.sqrt(var), 4)
    b_p = e.put("bp", (b_lin - mu) / math.sqrt(var), 4)
    fused_y = e.put("fused.y", w_p * u_lin + b_p, 4, exact=(w_lin * u_lin + b_lin - mu) / math.sqrt(var))
    e.put_text(
        "eq.fused.seq",
        f"Y = \\frac{{{n(w_lin)} \\times {n(u_lin)} + {n(b_lin)} - {n(mu)}}}{{\\sqrt{{{n(var)}}}}} = "
        f"\\frac{{{n(w_lin * u_lin + b_lin - mu)}}}{{\\sqrt{{{n(var)}}}}} \\approx {n(fused_y, 4)}",
    )
    e.put_text(
        "eq.fused.wp",
        f"w' = \\frac{{{n(w_lin)}}}{{\\sqrt{{{n(var)}}}}} \\approx {n(w_p, 4)}",
    )
    e.put_text(
        "eq.fused.bp",
        f"b' = \\frac{{{n(b_lin)}-{n(mu)}}}{{\\sqrt{{{n(var)}}}}} \\approx {n(b_p, 4)}",
    )
    e.put_text(
        "eq.fused.lin",
        f"Y = {n(w_p, 4)} \\times {n(u_lin)} - {n(abs(b_p), 4)} = {n(fused_y, 4)}",
    )
    return e


def firing_rate_example(lam: float = 0.1, r_min: float = 0.05, r_max: float = 0.80, n_l: int = 1024, r_l: float = 0.02) -> Example:
    """07:2204-2214: gradiente da regularização da taxa de disparo."""
    e = Example("fr2")
    e.put("lam", lam, 1)
    e.put("rmin", r_min, 2)
    e.put("rmax", r_max, 2)
    e.put("n", n_l)
    e.put("r", r_l, 2)
    gap = e.put("gap", r_l - r_min, 2)
    num = e.put("num", 2.0 * lam * gap, 3)
    grad_e6 = e.put("grad", num / n_l * 1e6, 2, exact=(2.0 * lam * (r_l - r_min) / n_l) * 1e6)
    e.put_text("eq.grad1", f"\\frac{{2\\times{n(lam, 1)}\\times({n(r_l, 2)}-{n(r_min, 2)})}}{{{n(n_l)}}} = \\frac{{2\\times{n(lam, 1)}\\times{np_(gap, 2)}}}{{{n(n_l)}}}")
    e.put_text("eq.grad2", f"\\frac{{{n(num, 3)}}}{{{n(n_l)}}} \\approx {n(grad_e6, 2)}\\times10^{{-6}}")
    return e


def kaiming_example(n_in: int = 64) -> Example:
    """07:2250-2260: inicialização He/Kaiming com n_in = 64."""
    e = Example("he")
    e.put("nin", n_in)
    frac = e.put("frac", 6.0 / n_in, 5)
    ell = e.put("ell", math.sqrt(frac), 3)
    e.put("dens", 1.0 / (2.0 * math.sqrt(6.0 / n_in)), 3)
    e.put_text("eq.ell", f"\\sqrt{{\\frac{{6}}{{{n(n_in)}}}}} = \\sqrt{{{n(frac, 5)}}} \\approx {n(ell, 3)}")
    return e


def residual_example(x: tuple[float, float] = (0.80, 0.50), h: tuple[float, float] = (0.85, 0.40)) -> Example:
    """07:2434-2439: exemplo numérico de aprendizado residual."""
    r = (h[0] - x[0], h[1] - x[1])
    e = Example("res")
    e.put("x1", x[0], 2)
    e.put("x2", x[1], 2)
    e.put("h1", h[0], 2)
    e.put("h2", h[1], 2)
    e.put("r1", r[0], 2)
    e.put("r2", r[1], 2)
    e.put_text("eq.r", f"[{n(h[0], 2)}-{n(x[0], 2)},\\ {n(h[1], 2)}-{n(x[1], 2)}] = [{n(r[0], 2)},\\ {n(r[1], 2)}]")
    e.put_text("eq.h", f"[{n(r[0], 2)}+{n(x[0], 2)},\\ {n(r[1], 2)}+{n(x[1], 2)}] = [{n(r[0] + x[0], 2)},\\ {n(r[1] + x[1], 2)}]")
    return e


def statistics_examples(
    reg: tuple[float, ...] = (8.0, 5.0, 7.0, 4.0, 6.0),
    irr: tuple[float, ...] = (14.0, -2.0, 11.0, -3.0, 10.0),
) -> Example:
    """07:2470-2534: teste t corrigido (Nadeau-Bengio), Holm-3 e IC de 95%."""
    from scipy import stats as st
    n_k = len(reg)
    factor = 1.0 / n_k + 1.0 / (n_k - 1)
    e = Example("stat")
    e.put("n", n_k)
    e.put("df", n_k - 1)
    p_ex = e.put("p_ex", 0.02, 2)
    p_ex_den = e.put("p_ex.den", 100)
    p_ex_num = e.put("p_ex.num", round(p_ex * p_ex_den))
    if not math.isclose(p_ex_num / p_ex_den, p_ex, rel_tol=1e-9):
        fail("stat: p_ex fraction mismatch")
    alpha = e.put("alpha", thesis_parameters.load().get("report.statistics.alpha"), 2)  # the level the thesis adopts
    e.put("alpha.pct", 100 * alpha)
    e.put("ci.pct", 100 * (1.0 - alpha))
    _PT_WORDS = {1: "uma", 2: "duas", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 9: "nove", 10: "dez"}
    n_train = e.put("n_train_folds", n_k - 1)
    if (n_k - 1) not in _PT_WORDS:
        fail(f"stat: no Portuguese word for n_train_folds={n_k - 1}")
    e.put_text("n_train_folds.word", _PT_WORDS[n_k - 1])
    t_crit = e.put("tcrit", float(st.t.ppf(1 - alpha / 2, n_k - 1)), 2)
    for tag, vals in (("reg", reg), ("irr", irr)):
        for i, v in enumerate(vals, 1):
            e.put(f"{tag}.d{i}", v)
        mean = e.put(f"{tag}.mean", sum(vals) / n_k)
        ss = e.put(f"{tag}.ss", sum((v - mean) ** 2 for v in vals))
        var = e.put(f"{tag}.var", ss / (n_k - 1), 1)
        denom_sq = e.put(f"{tag}.dsq", factor * var, 3)
        denom = e.put(f"{tag}.se", math.sqrt(denom_sq), 2)
        t_val = e.put(f"{tag}.t", mean / denom, 2, exact=mean / math.sqrt(factor * (sum((v - mean) ** 2 for v in vals) / (n_k - 1))))
        p_val = float(2.0 * st.t.sf(abs(t_val), n_k - 1))
        p_str = e.put(f"{tag}.p", p_val, 3 if tag == "reg" else 2)
        p_den = 1000 if tag == "reg" else 100
        e.put(f"{tag}.p.num", round(p_str * p_den))
        e.put(f"{tag}.p.den", p_den)
        margin = e.put(f"{tag}.m", t_crit * denom, 1)
        e.put(f"{tag}.lo", mean - margin, 1)
        e.put(f"{tag}.hi", mean + margin, 1)
        terms = " + ".join(f"({n(v)}-{n(mean)})^2" for v in vals)
        e.put_text(f"eq.{tag}.var", f"\\frac{{{terms}}}{{{n(n_k)} - 1}} = \\frac{{{n(ss)}}}{{{n(n_k - 1)}}} = {n(var, 1)}")
        e.put_text(f"eq.{tag}.t", f"\\frac{{{n(mean)}}}{{\\sqrt{{\\left(\\frac{{1}}{{{n(n_k)}}} + \\frac{{1}}{{{n(n_k - 1)}}}\\right) \\times {n(var, 1)}}}}} = \\frac{{{n(mean)}}}{{\\sqrt{{{n(denom_sq, 3)}}}}} \\approx \\frac{{{n(mean)}}}{{{n(denom, 2)}}} \\approx {n(t_val, 2)}")
    if reg == (8.0, 5.0, 7.0, 4.0, 6.0) and irr == (14.0, -2.0, 11.0, -3.0, 10.0):
        if not (float(e.keys["ex.stat.reg.lo"]) > 0 and float(e.keys["ex.stat.irr.lo"]) < 0 < float(e.keys["ex.stat.irr.hi"])):
            fail("stat: 07:2531 requires regular CI > 0 and irregular CI straddling 0")
    # Holm-3 example (07:2505-2510)
    ps = (0.0064, 0.0229, 0.2546)
    for i, (m, p) in enumerate(zip((3, 2, 1), ps), 1):
        e.put(f"holm.p{i}", p, 4)
        e.put(f"holm.h{i}", min(1.0, m * p), 4)
    return e


def latency_coding_example(v: float = 0.71) -> Example:
    """08, temporal codes: the mean of the frames of one value in the latency code, with the T of the SNN autoencoder."""
    t_steps = thesis_parameters.load().get("experiment.autoencoder.snn_time_steps")
    e = Example("lat")
    e.put("v", v, 2)
    t_fire = e.put("tfire", round((1.0 - v) * (t_steps - 1)))
    e.put("mean", (t_steps - t_fire) / t_steps, 2)
    return e


def poisson_coding_example(p: float = 0.5) -> Example:
    """08, temporal codes: the largest variance of one Bernoulli frame, p (1 - p), reached at p = 0.5."""
    e = Example("poisson")
    e.put("pvar", p * (1.0 - p), 2)
    return e


def tdbn_cpp_eps() -> Example:
    """07:2049, 2086 — eps, gamma and delta defaults read from ThresholdDependentBatchNorm.hpp."""
    import math, pathlib, re
    hdr = pathlib.Path(__file__).resolve().parents[2] / "include/layers/spiking/ThresholdDependentBatchNorm.hpp"
    txt = hdr.read_text(encoding="utf-8")
    m = re.search(r"float\s+eps\s*=\s*([0-9eE.+\-]+)[fF]?\s*;", txt)
    if not m:
        raise RuntimeError(f"eps not found in {hdr}")
    val = float(m.group(1))
    exp = round(math.log10(val))
    if not math.isclose(10.0 ** exp, val, rel_tol=1e-9):
        raise RuntimeError(f"TDBN eps={val} is not a power of 10")
    m_g = re.search(r"gamma\(Tensor::(ones|zeros)\(", txt)
    m_b = re.search(r"beta\(Tensor::(ones|zeros)\(", txt)
    if not (m_g and m_b):
        raise RuntimeError(f"gamma/beta defaults not found in {hdr}")
    e = Example("tdbncpp")
    e.put_text("eps", f"10^{{{exp}}}")
    e.put("gamma", 1 if m_g.group(1) == "ones" else 0)
    e.put("delta", 1 if m_b.group(1) == "ones" else 0)
    return e


def flatness_figure_facts() -> Example:
    """07:62, 88 — PASS_EDGE and db31 filter length/name read from generate_wavelet_flatness_figure.py."""
    import pathlib, re
    img_dir = pathlib.Path(__file__).resolve().parents[4] / "documentation/00-thesis/monography/images"
    script = img_dir / "generate_wavelet_flatness_figure.py"
    txt = script.read_text(encoding="utf-8")
    m = re.search(r"^PASS_EDGE,\s*STOP_EDGE\s*=\s*([0-9.]+),\s*([0-9.]+)", txt, re.MULTILINE)
    if not m:
        raise RuntimeError(f"PASS_EDGE not found in {script}")
    if str(img_dir) not in sys.path:
        sys.path.insert(0, str(img_dir))
    import generate_wavelet_flatness_figure as g_flat
    db_name = g_flat.FIGURES[0][1]
    _, _, db_len = g_flat.response(db_name)
    e = Example("flatfig")
    e.put("pass_edge", float(m.group(1)), 1)
    e.put_text("db.name", db_name)
    e.put("db.len", db_len)
    return e


def examples(beta_r: float = 0.8187, i_mid: float | None = None) -> list[Example]:
    return [
        tdbn_scale_and_examples(beta_r, i_mid=i_mid),
        tdbn_cpp_eps(),
        flatness_figure_facts(),
        firing_rate_example(),
        kaiming_example(),
        residual_example(),
        latency_coding_example(),
        poisson_coding_example(),
        statistics_examples(),
    ]
