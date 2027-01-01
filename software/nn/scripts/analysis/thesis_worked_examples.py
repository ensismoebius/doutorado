#!/usr/bin/env python3
"""The worked examples of the thesis: every number of each one, computed (thesis ch. 1, 3, 4 and appendices).

WHY. A number typed in a worked example stays wrong in silence when another term of the same example changes. Here each
example has its inputs once, and everything else, the steps between included, is computed from them.

WHAT. Writes \\tn keys `ex.<example>.<term>`. An input is either chosen for the example (named at the top of its function)
or a value the thesis says it uses, and then it is read from its source: the profiles of Phase 00, or the program of the
classic reference. A step is computed from the ROUNDED values the text prints, because that is what a reader recomputes;
if the exact calculation would print another number, the script stops.

Usage (from software/nn):
    python3 scripts/analysis/thesis_worked_examples.py \\
        --phase00-profiles src/experiments/thesis/profiles/phase00 \\
        --perfold-profiles src/experiments/thesis/profiles/perfold \\
        --base-facts results/thesis/base_facts.csv \\
        --db /path/to/database.sqlite \\
        --out ../../documentation/00-thesis/monography/tables/thesis_worked_examples.tex
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import pathlib
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

NN = pathlib.Path(__file__).resolve().parents[2]
REPO = NN.parents[1]
PIPELINE = NN / "scripts/pipeline/thesis"
IMAGES = REPO / "documentation/00-thesis/monography/images"


def fail(msg: str) -> None:
    sys.exit(f"[worked-examples] {msg}")


def cpp_const(rel_path: str, name: str) -> float:
    path = NN / rel_path
    if not path.exists():
        fail(f"missing C++ source: {path}")
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"constexpr\s+double\s+{re.escape(name)}\s*=\s*([0-9.eE+-]+)\s*;", text)
    if not m:
        fail(f"{rel_path}: constant {name} not found")
    return float(m.group(1))


def base_facts(base_facts_path: pathlib.Path) -> dict[str, str]:
    if not base_facts_path.exists():
        fail(f"missing base facts: {base_facts_path}")
    with base_facts_path.open(encoding="utf-8") as f:
        return {r["key"]: r["value"] for r in csv.DictReader(f)}


def fmt_num(value: float | int, decimals: int | None = None) -> str:
    """Format a number for LaTeX prose/equations with Brazilian decimal comma."""
    if decimals is None:
        if isinstance(value, int) or float(value).is_integer():
            return str(int(round(value)))
        s = f"{Decimal(str(float(value))).normalize():f}"
    else:
        q = Decimal(10) ** (-decimals)
        s = f"{Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP):f}"
        if s == "-0" or s == f"-0.{'0' * decimals}":
            s = s[1:]
    return s.replace(".", "{,}")


def fmt_paren(value: float | int, decimals: int | None = None) -> str:
    """Format a number, wrapping negative values in parentheses."""
    s = fmt_num(value, decimals)
    return f"({s})" if float(value) < 0 else s


def voice_level(perfold_profiles: pathlib.Path) -> int:
    prof_path = perfold_profiles / "pf01_dsnn_voice_dep.json"
    if not prof_path.exists():
        fail(f"missing profile: {prof_path}")
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    levels = {
        int(c["feature_extraction"]["handcrafted"]["dtwpt_level"])
        for c in prof["selection"]["extractor_candidates"]
        if c["feature_extraction"]["strategy"] == "handcrafted"
    }
    if len(levels) != 1:
        fail(f"expected single voice dtwpt_level in {prof_path}, got {sorted(levels)}")
    return levels.pop()


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"worked_{name}", PIPELINE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rounded(value: float, digits: int) -> str:
    """Rounded as people do by hand: a half goes away from zero (0.19135 -> 0.1914). Python would look at the binary value and give 0.1913."""
    shown = Decimal(repr(round(value, 12))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{abs(shown) if shown == 0 else shown:.{digits}f}"


class Example:
    """The terms of one example. `put` prints a value and gives back the printed one, for the next step."""

    def __init__(self, name: str) -> None:
        self.name, self.keys, self.raw_keys = name, {}, set()

    def put(self, term: str, value: float, digits: int | None = None, exact: float | None = None) -> float:
        value = value + 0.0 if isinstance(value, float) else value  # -0.0 (a negative times zero) prints as 0
        text = f"{value:g}" if digits is None else rounded(value, digits)
        if exact is not None and rounded(exact, digits) != text:
            sys.exit(f"[worked-examples] {self.name}.{term}: the printed steps give {text}, the exact calculation {rounded(exact, digits)}")
        self.keys[f"ex.{self.name}.{term}"] = text
        return float(text)

    def put_text(self, term: str, text: str) -> str:
        """Store pre-formatted LaTeX text (e.g. a table row or thin-space integer) verbatim without `.` -> `{,}` conversion."""
        key = f"ex.{self.name}.{term}"
        self.keys[key] = text
        self.raw_keys.add(key)
        return text


def constant_extractor() -> Example:
    """Ch. 1: an extractor that gives the same vector to every recording."""
    e = Example("const")
    alpha, beta = e.put("alpha", 1), e.put("beta", 1)
    g1, g2 = e.put("g1", alpha - beta), e.put("g2", alpha + beta - 1)
    square = e.put("d2", (g1 - 1) ** 2 + g2 ** 2)
    e.put("d10", math.sqrt(square), 2)
    e.put("dpen", round(math.sqrt(square) + load("22_thesis_short_vectors").PENALTY * abs(g2), 9))
    return e


def short_vectors() -> Example:
    """Ch. 4 sec:vetoresCurtos: the eight recordings of 22_thesis_short_vectors.by_hand(); alpha, beta, G and D are the keys sv.hand.*."""
    e, hand = Example("sv"), load("22_thesis_short_vectors").by_hand()
    speakers = {"a": hand["A"], "b": hand["B"]}
    amplitude, inside = {}, {}
    for j in (0, 1):
        column = {s: [r[j] for r in rows] for s, rows in speakers.items()}
        for s, values in column.items():
            for i, x in enumerate(values, 1):
                e.put(f"f{j + 1}.{s}{i}", x)
        spans = {round(max(v) - min(v), 9) for v in column.values()}
        if len(spans) != 1:
            sys.exit(f"[worked-examples] sv: the text gives both speakers one range in feature {j + 1}, they have {sorted(spans)}")
        amplitude[j] = e.put(f"range{j + 1}", spans.pop())
        inside[j] = int(e.put(f"inside{j + 1}", sum(min(o) <= x <= max(o) for v, o in ((column["a"], column["b"]), (column["b"], column["a"])) for x in v)))
        if j == 0:
            for s, values in column.items():
                twice = {x for x in values if values.count(x) == 2}
                if len(twice) != 1:
                    sys.exit(f"[worked-examples] sv: the caption says that speaker {s} has one repeated value, it has {sorted(twice)}")
                e.put(f"twice.{s}", twice.pop())
            shared = set(column["a"]) & set(column["b"])
            if len(shared) != 1:
                sys.exit(f"[worked-examples] sv: the text says that one value is in both speakers, they share {sorted(shared)}")
            e.put("shared", shared.pop())
    if {len(rows) for rows in speakers.values()} != {4}:
        sys.exit("[worked-examples] sv: the text says four recordings of each speaker")
    shared = e.keys["ex.sv.shared"]
    for s, rows in speakers.items():
        e.put(f"second.{s}", next(r[1] for r in rows if f"{r[0]:g}" == shared))
    e.put("speakers", len(speakers))
    e.put("recordings", len(hand["A"]))
    e.put("width1", 1)
    e.put("width2", len(hand["A"][0]))
    return e


def l2_penalty() -> Example:
    """Appendix, weight decay: the penalty of a 2 x 2 matrix."""
    weights, strength = {"w11": 1.0, "w12": 0.5, "w21": -0.3, "w22": 0.8}, 0.1
    e = Example("l2")
    strength = e.put("lam", strength)
    squares = [e.put(f"sq{i}", round(e.put(name, w) ** 2, 9)) for i, (name, w) in enumerate(weights.items(), 1)]
    total = e.put("sum", sum(squares), 2)
    e.put("pen", strength * total, 3, exact=0.1 * sum(w * w for w in weights.values()))
    return e


def weight_decay() -> Example:
    """Appendix, weight decay: what one step multiplies each weight by."""
    rate, strength = 0.01, 0.1
    e = Example("wd")
    share = e.put("frac", e.put("eta", rate) * e.put("lam", strength), 3)
    e.put("mult", 1 - share, 3)
    return e


def sparsity() -> Example:
    """Appendix, sparsity penalty: one hidden unit seen in four training samples."""
    target, activations = 0.2, (0.9, 0.1, 0.8, 0.2)
    e = Example("kl")
    rho, rest = e.put("rho", target), e.put("rest", 1 - target, 1)
    total = e.put("sum", sum(e.put(f"a{i}", x) for i, x in enumerate(activations, 1)), 1)
    mean = e.put("mean", total / e.put("n", len(activations)), 1)
    log1, log2 = e.put("ln1", math.log(rho / mean), 4), e.put("ln2", math.log(rest / (1 - mean)), 4)
    e.put("mean.rest", 1 - mean, 1)
    first, second = e.put("t1", rho * log1, 4), e.put("t2", rest * log2, 4)
    e.put("total", first + second, 4, exact=rho * math.log(rho / mean) + rest * math.log(rest / (1 - mean)))
    return e


def firing_rate(phase00_profiles: pathlib.Path) -> Example:
    """Appendix, firing-rate regularization. The band and its strength are the ones the SNN-AEs of Phase 00 use: read from their profiles."""
    low, fine, neurons, steps = 0.02, 0.40, 4, 5
    used = set()
    for path in sorted(phase00_profiles.glob("*.json")):
        ae = json.loads(path.read_text(encoding="utf-8"))["feature_extraction"].get("autoencoder", {})
        if "firing_rate_reg_lambda" in ae:
            used.add((ae["firing_rate_min"], ae["firing_rate_max"], ae["firing_rate_reg_lambda"]))
    if len(used) != 1:
        sys.exit(f"[worked-examples] fr: the SNN-AE profiles of {phase00_profiles} do not share one band: {sorted(used)}")
    bottom, top, strength = used.pop()
    if not low < bottom < fine < top:
        sys.exit(f"[worked-examples] fr: {low} has to be below the band {bottom} to {top}, and {fine} inside it")
    e = Example("fr")
    bottom, top, strength = e.put("min", bottom, 2), e.put("max", top, 2), e.put("lam", strength)
    low = e.put("low", low, 2)
    e.put("fine", fine, 2)
    square = e.put("sq", (bottom - low) ** 2, 4)
    e.put("omega", strength * square, 4)
    pairs = e.put("pairs", e.put("neurons", neurons) * e.put("steps", steps))
    slope = e.put("coeff", 2 * strength / pairs, 2)
    e.put("grad", slope * e.put("gap", low - bottom, 2), 3, exact=2 * strength / pairs * (low - bottom))
    return e


def score_normalization() -> Example:
    """Ch. 3 sec:normPontuacao: two recordings compared with the same enrolment."""
    enrolment = (0.50, 0.10)
    recordings = {"a": (0.80, 0.76, 0.08, 2), "b": (0.70, 0.40, 0.08, 3)}  # score, mean, spread, decimals of the result
    e = Example("snorm")
    mean_c, spread_c = e.put("muc", enrolment[0], 2), e.put("sdc", enrolment[1], 2)
    for name, (score, mean, spread, digits) in recordings.items():
        score, mean, spread = e.put(f"{name}.s", score, 2), e.put(f"{name}.mut", mean, 2), e.put(f"{name}.sdt", spread, 2)
        side_c = e.put(f"{name}.zc", (score - mean_c) / spread_c, 2)
        side_t = e.put(f"{name}.zt", (score - mean) / spread, 2)
        e.put(f"{name}.out", (side_c + side_t) / 2, digits, exact=((score - mean_c) / spread_c + (score - mean) / spread) / 2)
    return e


def classic_reference() -> Example:
    """Ch. 3 sec:ubmReferencia: the adaptation of one mean, with the relevance factor of 19_thesis_ubm_reference.py, and one score."""
    windows, mean, general, speaker_log, general_log = 16, 3.0, 2.0, -48.2, -49.0
    e = Example("ubm")
    n, factor = e.put("n", windows), e.put("relevance", load("19_thesis_ubm_reference").RELEVANCE_R)
    alpha = e.put("alpha", n / (n + factor), 1, exact=n / (n + factor))
    rest = e.put("rest", 1 - alpha, 1)
    e.put("speaker", alpha * e.put("mean", mean, 1) + rest * e.put("general", general, 1), 1)
    e.put("score", e.put("speaker.log", speaker_log, 1) - e.put("general.log", general_log, 1), 1)
    return e


def main() -> int:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[1] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description="Write the numbers of the worked examples of the thesis.")
    ap.add_argument("--phase00-profiles", type=pathlib.Path, required=True)
    ap.add_argument("--perfold-profiles", type=pathlib.Path, required=True)
    ap.add_argument("--base-facts", type=pathlib.Path, required=True)
    ap.add_argument("--db", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import thesis_worked_examples_ch2 as ch2
    import thesis_worked_examples_paraconsistent as para
    import thesis_worked_examples_snn as snn
    import thesis_worked_examples_training as training
    snn_exs = snn.examples()
    lif_beta = float(snn_exs[1].keys["ex.lif.beta"])
    lif_iin = float(snn_exs[1].keys["ex.lif.iin"])
    examples = ([constant_extractor(), short_vectors(), l2_penalty(), weight_decay(), sparsity(), firing_rate(args.phase00_profiles),
                 score_normalization(), classic_reference()]
                + ch2.examples(args.db, args.base_facts, args.perfold_profiles)
                + para.examples()
                + snn_exs
                + training.examples(beta_r=lif_beta, i_mid=lif_iin))
    lines = ["% GENERATED by software/nn/scripts/analysis/thesis_worked_examples.py. Do not edit: re-run it.",
             "% Every number of the worked examples; read with \\tn{ex.<example>.<term>}."]
    count = 0
    for example in examples:
        for key, text in example.keys.items():
            pt_text = text if key in example.raw_keys else text.replace(".", "{,}")
            lines.append(f"\\expandafter\\def\\csname tn@{key}\\endcsname{{{pt_text}}}%")
            lines.append(f"\\expandafter\\def\\csname tnen@{key}\\endcsname{{{text}}}%")
            count += 1
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _dm.record("worked_examples")
    print(f"[worked-examples] wrote {count} keys of {len(examples)} examples -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
