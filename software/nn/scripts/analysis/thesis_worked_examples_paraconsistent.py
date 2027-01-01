#!/usr/bin/env python3
"""Worked examples of chapter 2, lines 734-1316 (paraconsistent, D(1,0), 10-20, normalization)."""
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

from thesis_worked_examples import Example, fail, load  # noqa: E402


def _norm_const_threshold() -> int:
    """Read the exponent of `sd > 1e-8` from ThesisClassifiersInternal.hpp:746."""
    path = NN / "src/experiments/thesis/lib/src/ThesisClassifiersInternal.hpp"
    if not path.exists():
        fail(f"missing C++ source: {path}")
    text = path.read_text(encoding="utf-8")
    m = re.search(r"\(\s*sd\s*>\s*1e(-?\d+)\s*\)", text)
    if not m:
        fail("ThesisClassifiersInternal.hpp: std threshold (sd > 1e...) not found")
    return int(m.group(1))


def paraconsistent_figures() -> Example:
    """fig:calculoalpha & fig:betacalculation (07:750, 754, 789): importadas do script da figura."""
    import generate_paraconsistent_figures as gp
    s = gp.stats()
    hits = gp.overlaps()
    r = sum(int(h.sum()) for h in hits.values())
    f = gp.N_CLASSES * (gp.N_CLASSES - 1) * gp.X_VECTORS * gp.T_FEATURES
    max_cls = max(gp.CLASSES, key=lambda c: s[c]["mean"])
    if max_cls != "C_3":
        fail(f"para_fig: 07:750 says C_3 has highest mean amplitude, got {max_cls}")
    c1_v1 = sum(int(hits[("C_1", j)][0].sum()) for j in gp.CLASSES if j != "C_1")
    e = Example("pfig")
    e.put("c3.mean", float(s["C_3"]["mean"]), 2)
    e.put("c1v1", c1_v1)
    e.put("r", r)
    e.put("f", f)
    e.put("beta", r / f, 4)
    return e


def paraconsistent_main_example() -> Example:
    """07:779-856: exemplo principal de beta, G1, G2 e as 4 distâncias."""
    import generate_paraconsistent_figures as gp
    n, x, t, r = 4, 10, 5, 45
    alpha = gp.ALPHA_TEXT
    e = Example("pmain")
    e.put("n", n)
    e.put("nm1", n - 1)
    e.put("x", x)
    e.put("t", t)
    e.put("r", r)
    f = e.put("f", n * (n - 1) * x * t)
    beta = e.put("beta", r / f, 3)
    if abs(beta - gp.BETA_TEXT) > 1e-12:
        fail(f"pmain: beta={beta} != generate_paraconsistent_figures.BETA_TEXT={gp.BETA_TEXT}")
    a = e.put("alpha", alpha, 2)
    g1 = e.put("g1", a - beta, 3)
    g2 = e.put("g2", a + beta - 1.0, 3)
    d_m10 = e.put("d_m10", math.sqrt((g1 + 1) ** 2 + g2 ** 2), 4)
    d_10 = e.put("d_10", math.sqrt((g1 - 1) ** 2 + g2 ** 2), 4)
    d_0m1 = e.put("d_0m1", math.sqrt(g1 ** 2 + (g2 + 1) ** 2), 4)
    d_01 = e.put("d_01", math.sqrt(g1 ** 2 + (g2 - 1) ** 2), 4)
    if not (d_10 < min(d_m10, d_0m1, d_01)):
        fail("pmain: 07:858 says D(1,0) is the smallest distance")
    e.put("g1.p1", g1 + 1, 3)
    e.put("g1.m1", g1 - 1, 3)
    e.put("g2.p1", g2 + 1, 3)
    e.put("g2.m1", g2 - 1, 3)
    return e


def d_penalized_section() -> Example:
    """07:868-968: falha de D(1,0), peso lambda = 2 - sqrt(2), e exemplos penalizados."""
    pen = load("22_thesis_short_vectors").PENALTY
    expected_pen = 2.0 - math.sqrt(2.0)
    if abs(pen - expected_pen) > 1e-12:
        fail(f"dpen: PENALTY={pen} != 2 - sqrt(2)={expected_pen}")
    e = Example("dpen")
    sqrt2 = e.put("sqrt2", math.sqrt(2.0), 4)
    e.put("sqrt2.2", math.sqrt(2.0), 2)
    e.put("sqrt2.3", math.sqrt(2.0), 3)
    lam = e.put("lam", pen, 4)
    e.put("lam1.amb", math.sqrt(2.0) + 1.0, 3)
    # Example 1: (0.80, 0.20)
    a1, b1 = e.put("e1.a", 0.80, 2), e.put("e1.b", 0.20, 2)
    g1_1 = e.put("e1.g1", a1 - b1, 2)
    g2_1 = e.put("e1.g2", a1 + b1 - 1.0, 0)
    e.put("e1.d2", (g1_1 - 1.0) ** 2 + g2_1 ** 2, 2)
    d1 = e.put("e1.d", math.sqrt((g1_1 - 1.0) ** 2 + g2_1 ** 2), 2)
    # Example 2: (0.20, 0.70)
    a2, b2 = e.put("e2.a", 0.20, 2), e.put("e2.b", 0.70, 2)
    g1_2 = e.put("e2.g1", a2 - b2, 2)
    g2_2 = e.put("e2.g2", a2 + b2 - 1.0, 2)
    absg2_2 = e.put("e2.absg2", abs(g2_2), 2)
    d2_sq = e.put("e2.d2", (g1_2 - 1.0) ** 2 + g2_2 ** 2, 2)
    d2_2 = e.put("e2.d", math.sqrt(d2_sq), 2)
    d2_3 = e.put("e2.d3", math.sqrt((g1_2 - 1.0) ** 2 + g2_2 ** 2), 3)
    if not (d1 < sqrt2 < d2_3):
        fail("dpen: 07:901-907 requires D(ex1) < sqrt(2) < D(ex2)")
    term2 = e.put("e2.pterm", lam * absg2_2, 4)
    p2_2 = e.put("e2.pen", d2_2 + term2, 2, exact=math.sqrt((g1_2 - 1) ** 2 + g2_2 ** 2) + pen * abs(g2_2))
    p2_3 = e.put("e2.pen3", math.sqrt((g1_2 - 1) ** 2 + g2_2 ** 2) + pen * abs(g2_2), 3)
    if not (p2_3 < 2.0):
        fail("dpen: 07:948 requires D_pen(ex2) < D_pen(const)=2")
    # Main example penalized: derived from generate_paraconsistent_figures ALPHA_TEXT / BETA_TEXT
    import generate_paraconsistent_figures as gp
    g1_m = gp.ALPHA_TEXT - gp.BETA_TEXT
    g2_m = gp.ALPHA_TEXT + gp.BETA_TEXT - 1.0
    d_m = math.sqrt((g1_m - 1) ** 2 + g2_m ** 2)
    d_m_r = e.put("main.d", d_m, 4)
    pt_m = e.put("main.pterm", lam * abs(g2_m), 4)
    e.put("main.pen", d_m_r + pt_m, 4, exact=d_m + pen * abs(g2_m))
    return e


def system_10_20() -> Example:
    """07:1022-1046: posições percentuais no sistema 10-20."""
    e = Example("s1020")
    h1, h2, pos = 36, 30, 18
    e.put("h1", h1)
    e.put("h2", h2)
    e.put("pos", pos)
    frac = e.put("frac", pos / h2, 1)
    e.put("pct", int(round(frac * 100)))
    steps = (10, 20, 20, 20, 20, 10)  # the 10-20 system, from the nasion to the inion (% of the way)
    if sum(steps) != 100:
        raise RuntimeError(f"10-20 system: the steps add up to {sum(steps)}, not 100")
    half = sum(steps[:3]) / 100  # the electrode on top of the head is the third
    e.put("mid.pct", int(round(100 * half)))
    e.put("mid.frac", half, 1)
    e.put("sum.pct", sum(steps))
    e.put("mid1", int(round(half * h1)))
    e.put("mid2", int(round(half * h2)))
    return e


def normalization_examples() -> Example:
    """07:1185-1315: padronização, escala mín-máx, por janela e vazamento de dados."""
    train = (2, 4, 4, 6)
    test = 5
    win = (10, 12, 14, 16)
    shift = 50
    e = Example("norm")
    # Train inputs & stats
    e.put("tr.n", len(train))
    for i, x in enumerate(train, 1):
        e.put(f"tr.x{i}", x)
    e.put("te.x", test)
    s_tr = e.put("tr.sum", sum(train))
    m_tr = e.put("tr.mean", s_tr / len(train))
    e.put("tr.diff1", train[0] - m_tr)
    for i, x in enumerate(train, 1):
        e.put(f"tr.sq{i}", (x - m_tr) ** 2)
    var_tr = e.put("tr.var", sum((x - m_tr) ** 2 for x in train) / len(train))
    e.put("tr.var.sum", sum((x - m_tr) ** 2 for x in train))
    sd_tr = e.put("tr.std", math.sqrt(var_tr), 4)
    e.put("tr.z.lo", (train[0] - m_tr) / sd_tr, 4, exact=(train[0] - m_tr) / math.sqrt(var_tr))
    e.put("tr.z.hi", (train[-1] - m_tr) / sd_tr, 4, exact=(train[-1] - m_tr) / math.sqrt(var_tr))
    e.put("te.z", (test - m_tr) / sd_tr, 4, exact=(test - m_tr) / math.sqrt(var_tr))
    e.put("thr.exp", _norm_const_threshold())
    # Min-max
    span = max(train) - min(train)
    e.put("mm.span", span)
    e.put("mm.mid", (train[1] - min(train)) / span, 1)
    # Window norm (10, 12, 14, 16) and shifted (+50)
    e.put("w.n", len(win))
    for i, x in enumerate(win, 1):
        e.put(f"w.x{i}", x)
    s_w = e.put("w.sum", sum(win))
    m_w = e.put("w.mean", s_w / len(win))
    for i, x in enumerate(win, 1):
        e.put(f"w.sq{i}", (x - m_w) ** 2)
    var_w_sum = e.put("w.var.sum", sum((x - m_w) ** 2 for x in win))
    var_w = e.put("w.var", var_w_sum / len(win))
    sd_w = e.put("w.std", math.sqrt(var_w), 4)
    e.put("w.z1", (win[0] - m_w) / sd_w, 4, exact=(win[0] - m_w) / math.sqrt(var_w))
    e.put("w.z2", (win[1] - m_w) / sd_w, 4, exact=(win[1] - m_w) / math.sqrt(var_w))
    e.put("w.z3", (win[2] - m_w) / sd_w, 4, exact=(win[2] - m_w) / math.sqrt(var_w))
    e.put("w.z4", (win[3] - m_w) / sd_w, 4, exact=(win[3] - m_w) / math.sqrt(var_w))
    e.put("w.shift", shift)
    w_sh = tuple(x + shift for x in win)
    for i, x in enumerate(w_sh, 1):
        e.put(f"ws.x{i}", x)
    e.put("ws.sum", sum(w_sh))
    e.put("ws.mean", sum(w_sh) / len(w_sh))
    # Leakage example (train + test)
    leak = train + (test,)
    e.put("lk.n", len(leak))
    s_lk = e.put("lk.sum", sum(leak))
    m_lk = e.put("lk.mean", s_lk / len(leak), 1)
    var_lk = sum((x - m_lk) ** 2 for x in leak) / len(leak)
    sd_lk = e.put("lk.std", math.sqrt(var_lk), 4)
    e.put("lk.te.z", (test - m_lk) / sd_lk, 4, exact=(test - m_lk) / math.sqrt(var_lk))
    return e


def dpen_contour_levels() -> Example:
    """07:953 — contour levels read from documentation/00-thesis/monography/images/generate_dpenalizado_figures.py."""
    import pathlib, re
    script = pathlib.Path(__file__).resolve().parents[4] / "documentation/00-thesis/monography/images/generate_dpenalizado_figures.py"
    m = re.search(r"levels=\[([^\]]+)\]", script.read_text(encoding="utf-8"))
    if not m:
        raise RuntimeError(f"levels=[...] not found in {script}")
    vals = [float(x.strip()) for x in m.group(1).split(",")]
    e = Example("pfig.contour")
    for i, v in enumerate(vals, 1):
        e.put(str(i), int(v) if v.is_integer() else v, 0 if v.is_integer() else 1)
    return e


def examples() -> list[Example]:
    return [
        paraconsistent_figures(),
        paraconsistent_main_example(),
        d_penalized_section(),
        dpen_contour_levels(),
        system_10_20(),
        normalization_examples(),
    ]
