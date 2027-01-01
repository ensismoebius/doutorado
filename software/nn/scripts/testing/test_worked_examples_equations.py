#!/usr/bin/env python3
"""check_equations: verify every worked-example equation string evaluates consistently.

Evaluates every `ex.*.eq.*` text produced by `thesis_worked_examples_snn.py` and
`thesis_worked_examples_training.py`, checking both:
1. Thesis default inputs.
2. Mutated inputs for every example (catches any wrong variable/key wiring).
3. A negative control ensuring a wrong number makes check_equations fail.
"""
from __future__ import annotations

import math
import pathlib
import re
import sys
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/analysis"))

import thesis_worked_examples_snn as snn  # noqa: E402
import thesis_worked_examples_training as tr  # noqa: E402


def _read_braced(s: str, i: int) -> tuple[str, int]:
    assert s[i] == "{", f"expected '{{' at {i} in {s!r}"
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
    raise ValueError(f"unbalanced braces in {s!r}")


def _latex_to_python(expr: str) -> str:
    s = expr.strip()
    s = s.replace("{,}", ".")
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\,", "").replace(r"\ ", " ")
    s = s.replace(r"\times", "*").replace(r"\cdot", "*")

    # Replace \frac{a}{b} recursively
    while r"\frac" in s:
        idx = s.index(r"\frac")
        num, nxt = _read_braced(s, idx + 5)
        den, end = _read_braced(s, nxt)
        s = s[:idx] + f"(({_latex_to_python(num)})/({_latex_to_python(den)}))" + s[end:]

    # Replace \sqrt{a} recursively
    while r"\sqrt" in s:
        idx = s.index(r"\sqrt")
        arg, end = _read_braced(s, idx + 5)
        s = s[:idx] + f"math.sqrt({_latex_to_python(arg)})" + s[end:]

    # Replace e^{a} recursively
    while "e^{" in s:
        idx = s.index("e^{")
        arg, end = _read_braced(s, idx + 2)
        s = s[:idx] + f"math.exp({_latex_to_python(arg)})" + s[end:]

    # Replace |a|
    s = re.sub(r"\|([^|]+)\|", r"abs(\1)", s)
    # Replace ^{a} with **(a)
    while "^{" in s:
        idx = s.index("^{")
        arg, end = _read_braced(s, idx + 1)
        s = s[:idx] + f"**({_latex_to_python(arg)})" + s[end:]
    # Replace ^ with **
    s = s.replace("^", "**")
    # Implicit multiplication after closing paren or fraction before '('
    s = re.sub(r"\)\s*\(", r")*(", s)
    return s


def _eval_side(expr: str) -> float | tuple[float, ...]:
    expr = expr.strip()
    if expr.startswith("[") and expr.endswith("]"):
        inner = expr[1:-1].replace("{,}", ".")
        parts = inner.split(",")
        return tuple(float(eval(_latex_to_python(p), {"__builtins__": {}, "math": math, "abs": abs})) for p in parts)
    return float(eval(_latex_to_python(expr), {"__builtins__": {}, "math": math, "abs": abs}))


def check_equations(examples: list, tol_abs: float = 1e-3, tol_rel: float = 1e-2) -> list[str]:
    """Check every `*.eq.*` text key across examples; return list of failure messages."""
    errors: list[str] = []
    for ex in examples:
        for key, tex in sorted(ex.keys.items()):
            if ".eq." not in key:
                continue
            if "=" not in tex and r"\approx" not in tex:
                continue  # single-expression continuation line (e.g. eq.gw1)
            tex = re.sub(r"^[A-Za-z]'?\s*=", "", tex)  # "Y = ...", "w' = ...": the name of the result has no value to compare
            sides = re.split(r"\\approx|=", tex)
            vals = []
            for side in sides:
                try:
                    vals.append(_eval_side(side))
                except Exception as exc:
                    errors.append(f"{key}: cannot evaluate {side!r} in {tex!r}: {exc}")
                    break
            else:
                v0 = vals[0]
                for idx, v in enumerate(vals[1:], 1):
                    if isinstance(v0, tuple) and isinstance(v, tuple):
                        for a, b in zip(v0, v):
                            if abs(a - b) > max(tol_abs, tol_rel * max(abs(a), abs(b))):
                                errors.append(f"{key}: vector mismatch {v0} vs {v} in {tex!r}")
                                break
                    elif abs(float(v0) - float(v)) > max(tol_abs, tol_rel * max(abs(float(v0)), abs(float(v)))):
                        errors.append(f"{key}: side 0 ({v0}) != side {idx} ({v}) in {tex!r}")
    return errors


def test_check_equations_thesis_defaults() -> None:
    snn_exs = snn.examples()
    lif_beta = float(snn_exs[1].keys["ex.lif.beta"])
    lif_iin = float(snn_exs[1].keys["ex.lif.iin"])
    exs = snn_exs + tr.examples(beta_r=lif_beta, i_mid=lif_iin)
    errs = check_equations(exs)
    assert errs == [], "Equation mismatches on thesis defaults:\n  " + "\n  ".join(errs)


def test_check_equations_mutated_inputs() -> None:
    _, bptt_st = snn.bptt_without_spikes(beta=0.5, w=4.0, y=6.0, eta=0.1)
    mutated = [
        snn.bptt_without_spikes(beta=0.5, w=4.0, y=6.0, eta=0.1)[0],
        snn.bptt_with_spikes(beta=0.5, w=1.0, kappa=5.0, eta=0.04, check_spikes=False),
        snn.bptt_biophysical(bptt_st),
        snn.surrogate_example(kappa_ex=4.0, vth=1.0, v_off=1.3),
        tr.tdbn_scale_and_examples(beta_r=0.80, i_lo=0.03, i_mid=0.45, i_hi=2.5, kappa=4.0),
        tr.firing_rate_example(lam=0.2, r_min=0.06, r_max=0.80, n_l=512, r_l=0.01),
        tr.kaiming_example(n_in=128),
        tr.residual_example(x=(0.70, 0.40), h=(0.90, 0.35)),
        tr.statistics_examples(reg=(9.0, 6.0, 8.0, 5.0, 7.0), irr=(12.0, -1.0, 10.0, -2.0, 9.0)),
    ]
    errs = check_equations(mutated)
    assert errs == [], "Equation mismatches on mutated inputs:\n  " + "\n  ".join(errs)


def test_check_equations_catches_wrong_number() -> None:
    ex, _ = snn.bptt_without_spikes()
    ex.keys["ex.bptt.eq.v1"] = r"0{,}5 \times 0 + 2 \times 1 = 9{,}0"
    errs = check_equations([ex])
    assert any("ex.bptt.eq.v1" in e for e in errs)
