#!/usr/bin/env python3
"""Worked examples of chapter 2, lines 1317-1996 (LIF, BPTT, R/C/Vth training, surrogate gradient)."""
from __future__ import annotations

import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NN = HERE.parents[1]
REPO = NN.parents[1]
IMAGES = REPO / "documentation/00-thesis/monography/images"

for p in (str(HERE), str(IMAGES)):
    if p not in sys.path:
        sys.path.insert(0, p)

from thesis_worked_examples import Example, fail, fmt_num as n, fmt_paren as np_  # noqa: E402


def _cpp_min_positive_exp() -> int:
    """Read exponent of `kMinPositiveParam = 1e-6F` from LifIntegrator.hpp."""
    path = NN / "include/layers/spiking/LifIntegrator.hpp"
    if not path.exists():
        fail(f"missing C++ source: {path}")
    m = re.search(r"constexpr\s+float\s+kMinPositiveParam\s*=\s*1e(-?\d+)F\s*;", path.read_text(encoding="utf-8"))
    if not m:
        fail("LifIntegrator.hpp: kMinPositiveParam not found")
    return int(m.group(1))


def _cpp_snn_lr_scale() -> float:
    """Read `snn_lr_scale` default from src/core/training/TrainerConfig.hpp."""
    path = NN / "src/core/training/TrainerConfig.hpp"
    if not path.exists():
        fail(f"missing C++ source: {path}")
    m = re.search(r"float\s+snn_lr_scale\s*=\s*([0-9.eE+\-]+)[fF]?\s*;", path.read_text(encoding="utf-8"))
    if not m:
        fail("TrainerConfig.hpp: snn_lr_scale not found")
    return float(m.group(1))


def _cpp_surrogate_kappa() -> float:
    """Read exponential surrogate sharpness from ThesisSurrogate.hpp and invert to kappa."""
    path = NN / "src/experiments/thesis/lib/include/ThesisSurrogate.hpp"
    if not path.exists():
        fail(f"missing C++ source: {path}")
    m = re.search(r'if\s*\(name\s*==\s*"exponential"\)\s*return\s+std::make_shared<ExponentialSurrogate>\(([0-9.]+)F?\);',
                  path.read_text(encoding="utf-8"))
    if not m:
        fail("ThesisSurrogate.hpp: exponential surrogate sharpness not found")
    return 1.0 / float(m.group(1))


def rate_coding_sparsity() -> Example:
    """07:1365-1385: codificação por taxa importada de generate_sparsity_figure.py."""
    import generate_sparsity_figure as gs
    e = Example("spars")
    t = int(e.put("t", gs.T))
    counts = []
    for i, v in enumerate(gs.V, 1):
        vf = float(v)
        e.put(f"v{i}", vf, 2)
        c = int(e.put(f"c{i}", t * vf))
        if c != gs.EXPECTED[i - 1]:
            fail(f"spars: expected count {gs.EXPECTED[i - 1]} for v={vf}, got {c}")
        counts.append(c)
    s_c = int(e.put("sum", sum(counts)))
    steps = int(e.put("steps", len(counts) * t))
    zeros = int(e.put("zeros", steps - s_c))
    if not (zeros > s_c):
        fail(f"spars: 07:1379 says 'a maior parte da sequência é feita de zeros', got zeros={zeros}, spikes={s_c}")
    return e


def lif_passive_and_implemented() -> tuple[Example, float, float]:
    """07:1456-1670: circuito RC, decaimento, subida e recorrência LIF (LifIntegrator.hpp)."""
    import generate_membrane_figures as gm
    r_val, c_val, dt, i_in, v_th = gm.R, gm.C, gm.DT, 0.45, 1.0
    e = Example("lif")
    r_ = e.put("r", r_val)
    c_ = e.put("c", c_val)
    e.put("dt", dt)
    tau = e.put("tau", r_ * c_)
    e.put("dttau", dt / tau, 1)
    decay = e.put("beta", math.exp(-dt / tau), 4)
    e.put("factor", math.exp(dt / tau), 4)
    # Charging with I_in = 1
    d1 = e.put("dec6", math.exp(-dt / tau), 6)
    om = e.put("om6", 1.0 - d1, 6)
    e.put("inc1", r_val * om, 4, exact=r_val * (1.0 - math.exp(-dt / tau)))
    # Full LIF simulation from generate_membrane_figures.py (07:1616)
    on_lo, on_hi = gm.FULL_ON
    currents = [gm.FULL_CURRENT if on_lo <= t <= on_hi else 0.0 for t in range(1, on_hi + 1)]
    _, full_spikes = gm.simulate(0.0, currents, threshold=gm.V_THRESH)
    if len(full_spikes) != 2:
        fail(f"lif: expected 2 spikes in fig:membranepotentialfull, got {full_spikes}")
    e.put("full.i", gm.FULL_CURRENT, 1)
    e.put("full.on", on_lo)
    e.put("full.off", on_hi)
    e.put("full.vth", gm.V_THRESH)
    e.put("full.s1", full_spikes[0])
    e.put("full.s2", full_spikes[1])
    # Implemented LIF recurrence (V[t] = beta * V[t-1] + I_in, LifIntegrator.hpp:91)
    v = 0.0
    i_ = e.put("iin", i_in, 2)
    e.put("vth", v_th)
    for step in range(1, 4):
        leaked = decay * v
        if step >= 2:
            leaked = e.put(f"l{step}", leaked, 4)
        v = e.put(f"v{step}", leaked + i_, 4 if step >= 2 else 2)
    if not (e.keys["ex.lif.v1"] == "0.45" and float(e.keys["ex.lif.v2"]) < v_th < float(e.keys["ex.lif.v3"])):
        fail("lif: 07:1657 expects spike only at step 3")
    # First 3 spike steps over the 9-step plot (07:1673)
    v_sim, spikes9 = 0.0, []
    for step in range(1, 10):
        v_sim = decay * v_sim + i_
        if v_sim > v_th:
            spikes9.append(step)
            v_sim = 0.0
    if len(spikes9) != 3:
        fail(f"lif: expected 3 spikes in 9 steps, got {spikes9}")
    for k, s in enumerate(spikes9, 1):
        e.put(f"spike.{k}", s)
    return e, decay, i_


def bptt_without_spikes(
    beta: float = 0.5, w: float = 2.0, y: float = 4.0, eta: float = 0.1,
    xs: tuple[float, float, float] = (1.0, 0.0, 1.0),
) -> tuple[Example, dict[str, float]]:
    """07:1712-1812: BPTT sem limiar (T=3, beta=0.5, w=2, x=(1,0,1), y=4, eta=0.1)."""
    e = Example("bptt")
    e.put("t", len(xs))
    b = e.put("beta", beta, 1)
    w_ = e.put("w", w)
    y_ = e.put("y", y)
    eta_ = e.put("eta", eta, 1)
    vs = []
    v = 0.0
    for t, x in enumerate(xs, 1):
        vp = v
        v = e.put(f"v{t}", b * v + w_ * x, 1 if t == 3 else 0)
        vs.append(v)
        e.put_text(f"eq.v{t}", f"{n(b, 1)} \\times {n(vp)} + {n(w_)} \\times {n(x)} = {n(v)}")
    diff = vs[-1] - y_
    diff_sq = e.put("diff.sq", diff ** 2, 2)
    loss_val = e.put("loss", 0.5 * diff_sq, 3)
    e.put_text("eq.loss1", f"\\frac{{1}}{{2}}\\,({n(vs[-1])} - {n(y_)})^2")
    e.put_text("eq.loss2", f"\\frac{{1}}{{2}} \\times {n(diff_sq, 2)} = {n(loss_val, 3)}")
    e.put_text("eq.loss", f"\\frac{{1}}{{2}}\\,({n(vs[-1])} - {n(y_)})^2 = \\frac{{1}}{{2}} \\times {n(diff_sq, 2)} = {n(loss_val, 3)}")
    # Backward pass
    g3 = e.put("g3", vs[-1] - y_, 1)
    e.put_text("eq.g3", f"{n(vs[-1])} - {n(y_)} = {n(g3, 1)}")
    g2 = e.put("g2", b * g3, 2)
    e.put_text("eq.g2", f"{n(b, 1)} \\times {np_(g3, 1)} = {n(g2, 2)}")
    g1 = e.put("g1", b * g2, 3)
    e.put_text("eq.g1", f"{n(b, 1)} \\times {np_(g2, 2)} = {n(g1, 3)}")
    gs = (g1, g2, g3)
    gw = e.put("gw", sum(g * x for g, x in zip(gs, xs)), 3)
    t1, t2, t3 = g1 * xs[0], g2 * xs[1], g3 * xs[2]
    e.put_text("eq.gw1", f"{np_(g1, 3)} \\times {n(xs[0])} + {np_(g2, 2)} \\times {n(xs[1])} + {np_(g3, 1)} \\times {n(xs[2])}")
    e.put_text("eq.gw2", f"{n(t1, 3)} + {n(t2)} - {n(abs(t3), 1)} = {n(gw, 3)}" if t3 < 0 else f"{n(t1, 3)} + {n(t2)} + {n(t3, 1)} = {n(gw, 3)}")
    # dL/dbeta = sum(g(t) * V(t-1)), passed to bptt_biophysical (no repeated literal -3.0)
    v_prev = (0.0, vs[0], vs[1])
    dl_dbeta = sum(g * vp for g, vp in zip(gs, v_prev))
    # Direct verification
    coef = e.put("coef", b ** 2 * xs[0] + b * xs[1] + xs[2], 2)
    gw_direct = coef * (coef * w_ - y_)
    e.put_text("eq.gw.direct", f"{n(coef, 2)} \\times ({n(vs[-1])} - {n(y_)}) = {n(coef, 2)} \\times {np_(diff, 1)} = {n(gw_direct, 3)}")
    if abs(gw - gw_direct) > 1e-12:
        fail(f"bptt: BPTT grad {gw} != direct grad {gw_direct}")
    # Weight update
    dw = e.put("dw", abs(eta_ * gw), 4)
    w_new = e.put("w.new", w_ - eta_ * gw, 4)
    v3_new = e.put("v3.new", coef * w_new, 6)
    dnew_sq = e.put("dnew.sq", (v3_new - y_) ** 2, 4)
    l_new = e.put("loss.new", 0.5 * dnew_sq, 4, exact=0.5 * (coef * w_new - y_) ** 2)
    if not (l_new < loss_val):
        fail(f"bptt: updated loss {l_new} must be below initial {loss_val}")
    # Vanishing gradient (T=16, beta=0.5)
    e.put("b2", b ** 2, 2)
    e.put("b15", b ** 15, 5)
    return e, {"beta": b, "w": w_, "y": y_, "eta": eta_, "loss": loss_val, "dl_dbeta": dl_dbeta, "x1": xs[0], "x2": xs[1], "x3": xs[2]}


def bptt_with_spikes(
    beta: float = 0.5, w: float = 1.0, vth: float = 1.0, kappa: float = 5.0, eta: float = 0.05,
    xs: tuple[float, float, float, float] = (0.8, 0.8, 0.6, 0.6),
    target: tuple[int, int, int, int] = (0, 1, 0, 1),
    check_spikes: bool = True,
) -> Example:
    """07:1815-1865: BPTT com pulsos (T=4, beta=0.5, w=1, Vth=1, kappa=5, eta=0.05)."""
    e = Example("bs")
    e.put("beta", beta, 1)
    e.put("w", w)
    e.put("x1", xs[0], 1)
    e.put("x3", xs[2], 1)
    e.put("eta", eta, 2)
    e.put("gap1", abs(xs[0] - vth), 1)
    e.put("gap3", abs(xs[2] - vth), 1)
    e.put("gap4", abs(0.9 - vth), 1)
    v = 0.0
    vs, spikes = [], []
    for t, x in enumerate(xs, 1):
        vp_prev = v
        v_pre = e.put(f"v{t}", beta * v + w * x, 1)
        s = 1 if v_pre > vth else 0
        vs.append(v_pre)
        spikes.append(s)
        e.put_text(f"eq.v{t}", f"{n(beta, 1)} \\times {n(vp_prev)} + {n(w)} \\times {n(x)} = {n(v_pre)}")
        v = 0.0 if s else v_pre
    if check_spikes and spikes != [0, 1, 0, 0]:
        fail(f"bs: expected initial spikes [0,1,0,0], got {spikes}")
    loss = e.put("loss", 0.5 * sum((s - sh) ** 2 for s, sh in zip(spikes, target)), 1)
    nz_loss = [f"({n(s)} - {n(sh)})^2" for s, sh in zip(spikes, target) if s != sh]
    loss_body = nz_loss[0] if len(nz_loss) == 1 else f"({' + '.join(nz_loss) or '0'})"
    e.put_text("eq.loss", f"\\frac{{1}}{{2}}{loss_body} = {n(loss, 1)}")
    # Surrogate values (ExponentialSurrogate: kappa * exp(-kappa * |V - Vth|))
    gap1 = abs(vs[0] - vth)
    gap3 = abs(vs[2] - vth)
    gap4 = abs(vs[3] - vth)
    sg1 = e.put("sg1", kappa * math.exp(-kappa * gap1), 4)
    sg3 = e.put("sg3", kappa * math.exp(-kappa * gap3), 4)
    sg4 = e.put("sg4", kappa * math.exp(-kappa * gap4), 5)
    e.put_text("eq.sg1", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times {n(gap1, 1)}}} = {n(kappa)} \\times e^{{-{n(round(kappa * gap1, 10))}}} \\approx {n(sg1, 4)}")
    e.put_text("eq.sg3", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times {n(gap3, 1)}}} = {n(kappa)} \\times e^{{-{n(round(kappa * gap3, 10))}}} \\approx {n(sg3, 4)}")
    e.put_text("eq.sg4", f"{n(kappa)} \\times e^{{-{n(kappa)} \\times {n(gap4, 1)}}} = {n(kappa)} \\times e^{{-{n(round(kappa * gap4, 10))}}} \\approx {n(sg4, 5)}")
    # Backward with hard-reset detach (1 - S(t))
    dloss = [s - sh for s, sh in zip(spikes, target)]
    g4 = e.put("g4", dloss[3] * sg4, 5)
    g3 = e.put("g3", dloss[2] * sg3 + beta * (1 - spikes[2]) * g4, 4, exact=beta * dloss[3] * kappa * math.exp(-kappa * gap4))
    g2 = dloss[1] * sg1 + beta * (1 - spikes[1]) * g3
    g1 = dloss[0] * sg1 + beta * (1 - spikes[0]) * g2
    e.put_text("eq.g4", f"{np_(dloss[3])} \\times {n(sg4, 5)} + 0 = {n(g4, 5)}")
    e.put_text("eq.g3", f"{n(dloss[2])} \\times {n(sg3, 4)} + {n(beta, 1)} \\times (1 - {n(spikes[2])}) \\times {np_(g4, 5)} \\approx {n(g3, 4)}")
    e.put_text("eq.g2", f"{n(dloss[1])} \\times {n(sg1, 4)} + {n(beta, 1)} \\times (1 - {n(spikes[1])}) \\times {np_(g3, 4)} = {n(g2)}")
    e.put_text("eq.g1", f"{n(dloss[0])} \\times {n(sg1, 4)} + {n(beta, 1)} \\times (1 - {n(spikes[0])}) \\times {np_(g2)} = {n(g1)}")
    # Cut check vs no-cut counterfactual
    e.put("nocut.g2", beta * g3, 4)
    e.put("nocut.g1", beta * (beta * g3), 4)
    c3 = e.put("c3", g3 * xs[2], 4)
    c4 = e.put("c4", g4 * xs[3], 4)
    gw = e.put("gw", c3 + c4, 4, exact=g3 * xs[2] + g4 * xs[3])
    dw = e.put("dw", abs(eta * gw), 4)
    w_new = e.put("w.new", w - eta * gw, 4)
    e.put_text("eq.gw1", f"{n(g1)} \\times {n(xs[0], 1)} + {n(g2)} \\times {n(xs[1], 1)} + {np_(g3, 4)} \\times {n(xs[2], 1)} + {np_(g4, 5)} \\times {n(xs[3], 1)}")
    e.put_text("eq.gw2", f"0 + 0 - {n(abs(c3), 4)} - {n(abs(c4), 4)} = {n(gw, 4)}" if c3 < 0 and c4 < 0 else f"0 + 0 + {n(c3, 4)} + {n(c4, 4)} = {n(gw, 4)}")
    e.put_text("eq.wnew", f"{n(w)} - {n(eta, 2)} \\times {np_(gw, 4)} \\approx {n(w)} + {n(dw, 4)} = {n(w_new, 4)}")
    # Forward with new weight
    v = 0.0
    v_news = []
    for t, x in enumerate(xs, 1):
        vp = e.put(f"vn{t}", beta * v + w_new * x, 4)
        v_news.append(vp)
        v = 0.0 if vp > vth else vp
    if check_spikes and not (v_news[0] < vth and v_news[1] > vth and v_news[2] < vth and v_news[3] > vth):
        fail(f"bs: updated weights must spike at steps 2 and 4 only, got {v_news}")
    if check_spikes and not (loss == 0.5):
        fail(f"bs: expected initial loss 0.5, got {loss}")
    # "With this larger rate the step would be too large": step 1 would spike too.
    eta_large = e.put("eta.large", 2 * eta, 1)
    if check_spikes and not (w - eta_large * gw) * xs[0] > vth:
        fail(f"bs: with eta={eta_large} the neuron must also spike at step 1")
    return e


def bptt_biophysical(bptt_state: dict[str, float]) -> Example:
    """07:1886-1970: gradientes de R, C, Vth e escala de LR biofísico (recebe estado de bptt_without_spikes)."""
    beta = bptt_state["beta"]
    w = bptt_state["w"]
    y = bptt_state["y"]
    eta = bptt_state["eta"]
    loss_init = bptt_state["loss"]
    dl_dbeta = bptt_state["dl_dbeta"]
    x1, x2, x3 = bptt_state["x1"], bptt_state["x2"], bptt_state["x3"]
    dt, c_val = 1.0, 1.0
    e = Example("bio")
    e.put("dl.db", dl_dbeta)
    # Three products g(t) * V(t-1) in 07:1893 (recomputed from bptt_state)
    v1_ = w * x1
    v2_ = beta * v1_ + w * x2
    v3_ = beta * v2_ + w * x3
    g3_ = v3_ - y
    g2_ = beta * g3_
    g1_ = beta * g2_
    prods = [g1_ * 0.0, g2_ * v1_, g3_ * v2_]
    if abs(sum(prods) - dl_dbeta) > 1e-12:
        fail(f"bio: sum of g(t)*V(t-1) = {sum(prods)} != dl_dbeta = {dl_dbeta}")
    e.put("t1", prods[0])
    e.put("t2", abs(prods[1]), 1)
    e.put("t3", abs(prods[2]), 1)
    r_val = e.put("r", 1.0 / math.log(2.0), 4)
    r_sq = e.put("r.sq", r_val ** 2, 4)
    db_dr = e.put("db.dr", (beta * dt) / (r_sq * c_val), 4)
    dl_dr = e.put("dl.dr", dl_dbeta * db_dr, 4)
    db_dc = e.put("db.dc", (beta * dt) / (r_val * c_val ** 2), 4)
    dl_dc = e.put("dl.dc", dl_dbeta * db_dc, 4)
    step_r = e.put("step.r", abs(eta * dl_dr), 5)
    r_new = e.put("r.new", r_val - eta * dl_dr, 4)
    b_new = e.put("b.new", math.exp(-dt / (r_new * c_val)), 4)
    v3_val = w * (b_new ** 2 * x1 + b_new * x2 + x3)
    v3_new = e.put("v3.new", v3_val, 4)
    l_new = e.put("loss.new", 0.5 * (v3_new - y) ** 2, 4)
    e.put_text("eq.db.dr", f"\\frac{{{n(beta, 1)} \\times {n(dt)}}}{{{n(r_val, 4)}^2 \\times {n(c_val)}}} = \\frac{{{n(beta, 1)}}}{{{n(r_sq, 4)}}} \\approx {n(db_dr, 4)}")
    e.put_text("eq.dl.dr", f"{np_(dl_dbeta)} \\times {n(db_dr, 4)} \\approx {n(dl_dr, 4)}")
    e.put_text("eq.db.dc", f"\\frac{{{n(beta, 1)} \\times {n(dt)}}}{{{n(r_val, 4)} \\times {n(c_val)}^2}} \\approx {n(db_dc, 4)}")
    e.put_text("eq.dl.dc", f"{np_(dl_dbeta)} \\times {n(db_dc, 4)} \\approx {n(dl_dc, 4)}")
    e.put_text("eq.r.upd1", f"{n(r_val, 4)} - {n(eta, 1)} \\times {np_(dl_dr, 4)}")
    e.put_text("eq.r.upd2", f"{n(r_val, 4)} + {n(step_r, 5)} \\approx {n(r_new, 4)}")
    e.put_text("eq.b.new", f"e^{{-{n(dt)}/{n(r_new, 4)}}} \\approx {n(b_new, 4)}")
    e.put_text("eq.v3.new", f"{n(w)} \\times {n(b_new, 4)}^2 + {n(w)} \\approx {n(v3_new, 4)}" if x2 == 0 and x1 == 1 and x3 == 1 else f"{n(w)} \\times ({n(b_new, 4)}^2 \\times {n(x1)} + {n(b_new, 4)} \\times {n(x2)} + {n(x3)}) \\approx {n(v3_new, 4)}")
    e.put_text("eq.loss.new", f"\\frac{{1}}{{2}}\\,({n(v3_new, 4)} - {n(y)})^2 \\approx {n(l_new, 4)}")
    if not (l_new < loss_init):
        fail(f"bio: updated loss {l_new} must be below initial {loss_init}")
    # V_th single-step example (07:1935-1940)
    ds_v, dls_v, vv, gv = 2.0, 0.5, 1.2, -0.4
    e.put("vth.ds", ds_v)
    e.put("vth.dls", dls_v, 1)
    e.put("vth.v", vv, 1)
    e.put("vth.gnext", gv, 1)
    t_s = e.put("vth.t1", ds_v * (-dls_v))
    t_r = e.put("vth.t2", ds_v * (beta * gv * (vv - 0.0)), 2)
    e.put("vth.sum", t_s + t_r, 2)
    scale = e.put("scale", _cpp_snn_lr_scale(), 1)
    _PT_FACTOR = {10: "dez", 100: "cem", 1000: "mil"}
    factor_inv = round(1.0 / scale)
    if not math.isclose(factor_inv * scale, 1.0, rel_tol=1e-9) or factor_inv not in _PT_FACTOR:
        fail(f"bio: unexpected snn_lr_scale={scale} for Portuguese factor word")
    e.put_text("scale.word", _PT_FACTOR[factor_inv])
    eta_glob_exp = -3
    eta_bio_exp = round(eta_glob_exp + math.log10(scale))
    if not math.isclose(10.0 ** eta_bio_exp, scale * (10.0 ** eta_glob_exp), rel_tol=1e-9):
        fail("bio: eta_bio_exp mismatch")
    e.put("eta.glob.exp", eta_glob_exp)
    e.put("eta.bio.exp", eta_bio_exp)
    e.put("min.exp", _cpp_min_positive_exp())
    return e


def surrogate_example(kappa_ex: float = 5.0, vth: float = 1.0, v_off: float = 1.2) -> Example:
    """07:1983-1996: gradiente substituto exponencial (ThesisSurrogate.hpp)."""
    delta = v_off - vth
    e = Example("sg")
    e.put("k", kappa_ex)
    e.put("off", delta, 1)
    e.put("v_off", v_off, 1)
    em1 = e.put("em1", math.exp(-kappa_ex * abs(v_off - vth)), 5)
    at12 = e.put("at12", kappa_ex * math.exp(-kappa_ex * abs(v_off - vth)), 4)
    e.put("k.used", _cpp_surrogate_kappa())
    e.put_text("eq.at.vth", f"{n(kappa_ex)} \\times e^{{-{n(kappa_ex)} \\times |{n(vth, 1)} - {n(vth, 1)}|}} = {n(kappa_ex)} \\times e^{{0}} = {n(kappa_ex, 1)}")
    e.put_text("eq.at.off", f"{n(kappa_ex)} \\times e^{{-{n(kappa_ex)} \\times |{n(v_off, 1)} - {n(vth, 1)}|}} = {n(kappa_ex)} \\times e^{{-{n(round(kappa_ex * abs(v_off - vth), 10))}}} \\approx {n(kappa_ex)} \\times {n(em1, 5)} \\approx {n(at12, 4)}")
    return e


def lif_spikes_figure() -> Example:
    """07:1334 — parameters read from documentation/00-thesis/monography/images/generate_lif_spikes_figure.py."""
    import pathlib, re
    script = pathlib.Path(__file__).resolve().parents[4] / "documentation/00-thesis/monography/images/generate_lif_spikes_figure.py"
    txt = script.read_text(encoding="utf-8")
    def _const(name: str) -> float:
        m = re.search(rf"^{name}\s*=\s*([0-9.]+)", txt, re.MULTILINE)
        if not m:
            raise RuntimeError(f"{name} not found in {script}")
        return float(m.group(1))
    e = Example("liffig")
    e.put("tau_ms", int(_const("TAU_MS")))
    e.put("onset_ms", int(_const("ONSET_MS")))
    e.put("drive_pct", round((_const("DRIVE") - 1.0) * 100.0))
    return e


def examples() -> list[Example]:
    lif_ex, _, _ = lif_passive_and_implemented()
    bptt_ex, bptt_state = bptt_without_spikes()
    return [
        rate_coding_sparsity(),
        lif_ex,
        lif_spikes_figure(),
        bptt_ex,
        bptt_with_spikes(),
        bptt_biophysical(bptt_state),
        surrogate_example(),
    ]
