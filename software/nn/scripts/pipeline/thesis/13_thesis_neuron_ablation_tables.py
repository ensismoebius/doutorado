"""
Writes the two design tables of the neuron and embedding ablations (thesis ch. 3, sec:ablacaoRedes;
Thesis-Per-Fold-Protocol.md section 8):

  tables/ablacaoRedesBracos.tex     what each arm changes, read from the profiles the grid runs:
                                    every arm of pfneuron/ and p00neuron/ against its base arm
  tables/gradienteFormatos.tex      the four surrogate gradients: formula, area, slope, and value
                                    at some distances from the threshold

Nothing in the tables is typed. The slopes come from the C++ the runs use (ThesisSurrogate.hpp);
the areas are integrated and the values evaluated by SymPy from one expression per shape, the same
expression the formula column prints. The script refuses a profile difference it has no words for,
a shape the C++ does not build, and any shape whose height is not 1 or whose area is not 2, since
the text compares the shapes at equal height and area.

Run from software/nn:
    ~/.venv/bin/python scripts/pipeline/thesis/13_thesis_neuron_ablation_tables.py \
        --profiles-root src/experiments/thesis/profiles \
        --surrogates src/experiments/thesis/lib/include/ThesisSurrogate.hpp \
        --tables-dir ../../documentation/00-thesis/monography/tables
"""
import argparse
import collections
import glob
import json
import os
import re

import sympy as sp

X = sp.Symbol("x", real=True)          # V_mem - V_th
K = sp.Symbol("kappa", positive=True)  # the slope
Y = sp.Symbol("y", positive=True)      # |x|, to integrate one side

# name in the profiles -> (C++ class, name in the text, h(x), slope from the constructor argument)
SHAPES = collections.OrderedDict([
    ("exponential", ("ExponentialSurrogate", "Exponencial",
                     K * sp.exp(-K * sp.Abs(X)), lambda a: 1 / a)),
    ("fast_sigmoid", ("FastSigmoidSurrogate", "Sigmoide rápida",
                      1 / (K * sp.Abs(X) + 1) ** 2, lambda a: a)),
    ("sigmoid", ("SigmoidSurrogate", "Sigmoide",
                 4 * sp.exp(-K * sp.Abs(X)) / (1 + sp.exp(-K * sp.Abs(X))) ** 2, lambda a: a)),
    ("piecewise_linear", ("PiecewiseLinearSurrogate", "Linear por partes",
                          sp.Max(0, 1 - K * sp.Abs(X)), lambda a: a)),
])
DISTANCES = [sp.Rational(1, 2), sp.Integer(1), sp.Integer(3)]
HEIGHT, AREA = 1, 2

RESETS = {"zero": "para zero", "subtract": "subtração do limiar"}
NETWORKS = {"dsnn": r"\ac{DSNN}", "ann": r"rede gêmea (\ac{ANN})", "snn-ae": r"\ac{SNN}-AE"}
# key -> (name in the text, words for a value)
ACTIVATIONS = {"relu": "ReLU", "leaky_relu": r"\texttt{LeakyReLU}", "tanh": "tangente hiperbólica"}
CHOICES = collections.OrderedDict([
    ("surrogate", ("Gradiente substituto", lambda v: SHAPES[v][1].lower())),
    ("membrane_reset", ("Reinício do potencial depois do pulso", lambda v: RESETS[v])),
    ("snn_time_steps", ("Passos de tempo", lambda v: f"$T = {int(v)}$")),
    ("activation", ("Função de ativação", lambda v: ACTIVATIONS[v])),
    ("score_hidden_layer", ("Vetor comparado pelo cosseno",
                            lambda v: "última camada oculta" if v else "camada de saída")),
])


def refuse(msg):
    raise SystemExit(f"[neuron-tables] {msg}")


def slopes(header):
    """name -> slope kappa of each shape, from make_surrogate() in the C++ header."""
    src = open(header, encoding="utf-8").read()
    found = re.findall(r'if \(name == "(\w+)"\) return std::make_shared<(\w+)>\(([\d.]+)F\);', src)
    if {n for n, _, _ in found} != set(SHAPES):
        refuse(f"{header} builds {sorted(n for n, _, _ in found)}, the table knows {sorted(SHAPES)}")
    out = {}
    for name, cls, arg in found:
        if cls != SHAPES[name][0]:
            refuse(f"{header} builds \"{name}\" as {cls}, expected {SHAPES[name][0]}")
        out[name] = SHAPES[name][3](sp.Rational(arg))
    return out


def area(expr):
    """Integral of h over the line, in kappa (every shape is even: twice the right side)."""
    right = expr.subs(sp.Abs(X), Y)
    if right.has(sp.Max):  # the triangle is zero beyond 1/kappa
        return sp.simplify(2 * sp.integrate(right.args[1] if right.args[0] == 0 else right.args[0],
                                            (Y, 0, 1 / K)))
    return sp.simplify(2 * sp.integrate(right, (Y, 0, sp.oo)))


def shape_facts(header):
    """name -> {slope, height, area, area_expr, at: {distance: value}}, checked."""
    facts = collections.OrderedDict()
    for name, slope in ((n, slopes(header)[n]) for n in SHAPES):
        expr = SHAPES[name][2]
        a = area(expr)
        h = expr.subs(K, slope)
        fact = {"slope": slope, "height": h.subs(X, 0), "area_expr": a, "area": a.subs(K, slope),
                "at": {d: h.subs(X, d) for d in DISTANCES}}
        numeric = float(sp.Integral(h.subs(sp.Abs(X), Y), (Y, 0, sp.oo)).evalf(8)) * 2
        if fact["height"] != HEIGHT or fact["area"] != AREA or abs(numeric - AREA) > 1e-5:
            refuse(f"{name} with slope {slope}: height {fact['height']}, area {fact['area']} "
                   f"(numeric {numeric}); the text compares shapes of height {HEIGHT}, area {AREA}")
        facts[name] = fact
    return facts


def sigmoid_scale():
    """(peak, factor) of the sigmoid shape: Zenke & Vogels print s(1 - s), s = 1/(1 + exp(-kappa x));
    peak is its value at the threshold, factor what the shape used here multiplies it by."""
    s = 1 / (1 + sp.exp(-K * Y))
    paper = s * (1 - s)
    factor = sp.simplify(SHAPES["sigmoid"][2].subs(sp.Abs(X), Y) / paper)
    if not factor.is_Rational:
        refuse(f"the sigmoid shape is not a multiple of s(1 - s): ratio {factor}")
    return paper.subs(Y, 0), factor


def pt(value, decimals=None):
    """A number with a decimal comma for math mode; exact unless decimals is given."""
    if decimals is None:
        s = str(sp.nsimplify(value)) if sp.Rational(value).q == 1 else f"{float(value):g}"
    else:
        s = "0" if value == 0 else f"{float(value):.{decimals}f}"
    return s.replace(".", "{,}")


def formula(expr):
    tex = sp.latex(expr).replace(r"\left|{x}\right|", "|x|")
    return tex.replace(r"\max\left(0, - \kappa |x| + 1\right)", r"\max(0;\, 1 - \kappa |x|)")


def arms(root):
    """key -> {"base": value, "others": [values], "networks": [..]}, from the profiles alone."""
    def load(phase):
        paths = glob.glob(os.path.join(root, phase, "*.json"))
        if not paths:
            refuse(f"no profiles in {os.path.join(root, phase)}")
        return {os.path.basename(p)[:-5]: json.load(open(p, encoding="utf-8")) for p in paths}

    out = {k: {"base": set(), "others": set(), "networks": set()} for k in CHOICES}
    for phase, pick in (("pfneuron", lambda p: (p["classifier"]["type"], p["training"])),
                        ("p00neuron", lambda p: ("snn-ae", p["feature_extraction"]["autoencoder"]))):
        profiles = load(phase)
        for name, prof in profiles.items():
            prefix, arm, cell = name.split("_", 2)
            net, now = pick(prof)
            initial = "ann" if net == "ann" else "base"
            _, ref = pick(profiles[f"{prefix}_{initial}_{cell}"])
            changed = {k for k in set(now) | set(ref) if now.get(k) != ref.get(k)}
            if not changed <= set(CHOICES) or len(changed) != (arm != initial):
                refuse(f"{phase}/{name} differs from its base arm in {sorted(changed)}")
            for k in changed:
                out[k]["base"].add(ref[k])
                out[k]["others"].add(now[k])
                out[k]["networks"].add(net)
        for prof in profiles.values():  # scored on both layers inside one run, not by an arm
            if "selection" in prof:
                if prof["selection"]["score_hidden_layer"] is not True:
                    refuse(f"{phase}: a profile does not score the hidden layer")
                out["score_hidden_layer"]["base"].add(False)
                out["score_hidden_layer"]["others"].add(True)
                out["score_hidden_layer"]["networks"].add(prof["classifier"]["type"])
    for k, v in out.items():
        if len(v["base"]) != 1 or not v["others"]:
            refuse(f"{k}: base {v['base']}, alternatives {v['others']}")
    return out


def listing(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " e " + words[-1]


SOURCE = (r"\legend{Fonte: Elaborado pelo autor, 2026 (\texttt{13\_\allowbreak thesis\_\allowbreak "
          r"neuron\_\allowbreak ablation\_\allowbreak tables.py}).}")
HEAD = "% GENERATED by software/nn/scripts/pipeline/thesis/13_thesis_neuron_ablation_tables.py; do not edit.\n"


def arms_table(found):
    order = {**{n: i for i, n in enumerate(SHAPES)}, **{n: i for i, n in enumerate(RESETS)},
             **{n: i for i, n in enumerate(ACTIVATIONS)}}
    rows = []
    for key, (label, words) in CHOICES.items():
        others = sorted(found[key]["others"], key=lambda v: order.get(v, v))
        nets = [NETWORKS[n] for n in NETWORKS if n in found[key]["networks"]]
        rows.append(f"\t\t{label} & {words(next(iter(found[key]['base'])))} & "
                    f"{listing([words(v) for v in others])} & {listing(nets)} \\\\")
    return HEAD + "\n".join([
        r"\begin{table}[htb]", "\t\\centering",
        "\t\\caption[Configurações das redes comparadas]{Configurações das redes comparadas. Cada "
        "alternativa muda um único item da configuração inicial}",
        "\t\\label{tab:ablacaoRedesBracos}", "\t\\tableZebraStripe", "\t\\small",
        "\t\\begin{tabular}{@{}Y{0.23\\textwidth}Y{0.19\\textwidth}Y{0.28\\textwidth}Y{0.20\\textwidth}@{}}",
        "\t\t\\tableHeaderRow \\textbf{Item} & \\hd{\\textbf{Configuração inicial}} & "
        "\\hd{\\textbf{Alternativas testadas}} & \\hd{\\textbf{Redes}} \\\\",
        *rows, "\t\t\\bottomrule", "\t\\end{tabular}", "\t" + SOURCE, r"\end{table}", ""])


def shapes_table(facts):
    heads = " & ".join(f"\\hd{{$h({pt(d)})$}}" for d in [sp.Integer(0)] + DISTANCES)
    rows = []
    for name, f in facts.items():
        values = " & ".join([f"${pt(f['height'])}$"] + [f"${pt(v, 2)}$" for v in f["at"].values()])
        rows.append(f"\t\t{SHAPES[name][1]} & ${formula(SHAPES[name][2])}$ & "
                    f"${sp.latex(f['area_expr'])}$ & ${pt(f['slope'])}$ & {values} \\\\")
    return HEAD + "\n".join([
        r"\begin{table}[htb]", "\t\\centering",
        "\t\\caption[Os quatro formatos de gradiente substituto]{Os quatro formatos de gradiente "
        "substituto. ``Área'' é a área sob a curva em função de $\\kappa$, e a coluna $\\kappa$ traz a "
        f"inclinação que deixa essa área igual a {AREA}. As colunas seguintes trazem o valor da função "
        "no limiar e a três distâncias dele, com essa inclinação}",
        "\t\\label{tab:gradienteFormatos}", "\t\\tableZebraStripe", "\t\\small",
        "\t\\renewcommand{\\arraystretch}{1.6}",
        "\t\\begin{tabular}{@{}lccccccc@{}}",
        "\t\t\\tableHeaderRow \\textbf{Formato} & \\hd{$h(x)$} & \\hd{\\textbf{Área}} & "
        f"\\hd{{$\\kappa$}} & {heads} \\\\",
        *rows, "\t\t\\bottomrule", "\t\\end{tabular}", "\t" + SOURCE, r"\end{table}", ""])


def main(argv=None):
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles-root", required=True)
    ap.add_argument("--surrogates", required=True, help="ThesisSurrogate.hpp")
    ap.add_argument("--tables-dir", required=True)
    args = ap.parse_args(argv)
    tables = {"ablacaoRedesBracos.tex": arms_table(arms(args.profiles_root)),
              "gradienteFormatos.tex": shapes_table(shape_facts(args.surrogates))}
    for name, text in tables.items():
        with open(os.path.join(args.tables_dir, name), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[neuron-tables] wrote {os.path.join(args.tables_dir, name)}")
    _dm.record("neuron_ablation_tables")


if __name__ == "__main__":
    main()
