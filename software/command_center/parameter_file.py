"""The parameters of the thesis: what each one is, which values it takes, which ones move together, and how one is changed.

The values live in one file, software/nn/src/experiments/thesis/thesis_parameters.toml, that every program reads. What each
one means is in parameter_texts.toml. The "Parâmetros" tab of the window shows and changes them; a terminal does the same:

    run.sh parameters                        every parameter and its value
    run.sh parameters <name>                 what it is, what it does, what it is for and how to use it
    run.sh parameters <name> <value>         change it (and what depends on it)
    run.sh parameters --effect               which experiments would have to run again with the values of now

Two rules. A file with values that contradict each other is never written: a change that asks for another one makes it
(LINKS, and settle()), and says so; when no safe change exists, nothing is saved. And only the values change in the file:
its comments and its order stay.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache
from pathlib import Path

from catalogue import NN, OUT, REPO

FILE = NN / "src/experiments/thesis/thesis_parameters.toml"
TEXTS = Path(__file__).resolve().parent / "parameter_texts.toml"
OPTIMIZERS = NN / "include/optimizers/OptimizerFactory.hpp"
READERS = (NN / "scripts/pipeline", NN / "scripts/analysis", REPO / "documentation/00-thesis/monography/images")

# What to do after a change, by the "after" of its section. {name} becomes the label of that command.
AFTER = {
    "experiment": ("Rode \"{other_pipeline_thesis:00_thesis_generate_profiles}\". Na aba do grid, instale o programa de novo e rode os experimentos que "
                   "precisam ser refeitos."),
    "calibration": ("Rode \"{experiments:calibration}\" e, em seguida, \"{other_pipeline_thesis:00_thesis_generate_profiles}\". Se a calibração mudar, os "
                    "experimentos com o WORLD precisam rodar de novo no grid."),
    "ubm": "Rode \"{other_pipeline_thesis:19_thesis_ubm_reference.sh}\", que refaz a comparação.",
    "report": "Nenhum experimento roda de novo por causa disso.",
    "raspberry": "Rode \"{raspberry:report}\". Se mudou o número de repetições, rode antes \"{raspberry:all}\", com o aparelho ligado.",
    "short_vectors": "Rode \"{other_pipeline_thesis:22_thesis_short_vectors}\".",
    "firing": "Rode \"{tables:initial_firing_rate}\".",
}
AT_THE_END = "No fim, rode \"{thesis:rebuild}\", que refaz as contas, as tabelas e os números do texto."


class ParameterError(ValueError):
    """Something about a parameter that a person has to know, in plain Portuguese."""


@dataclass(frozen=True)
class Section:
    """A subject: a group of parameters."""

    name: str
    label: str
    about: str
    after: str


@dataclass(frozen=True)
class Field:
    """What a parameter is and which values it takes."""

    key: str
    label: str
    what: str
    does: str
    why: str
    how: str
    unit: str = ""
    min: float | None = None
    max: float | None = None
    above: float | None = None
    choices: tuple = ()
    whole: bool | None = None
    even: bool = False
    power_of_two: bool = False
    ascending: bool = False
    count: int = 0  # of a list whose length cannot change
    double: bool = False  # [2n, n]: only n is chosen
    item: str = ""  # what each value of a list is called
    columns: tuple = ()  # the names of the numbers of each item, when it has more than one
    units: tuple = ()  # one for each column
    care: str = ""
    locked: str = ""

    @property
    def section(self):
        """The name of its section."""
        return self.key.rpartition(".")[0]


@cache
def texts(path=TEXTS):
    """({section: Section}, {key: Field}), in the order of the file."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    return ({name: Section(name, **entry) for name, entry in data["section"].items()},
            {key: Field(key, **{k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}) for key, entry in data["field"].items()})


# ── Reading and writing the file ──────────────────────────────────────────────────────────────


def flat(data, prefix=""):
    """{dotted name: value}."""
    result = {}
    for name, value in data.items():
        if isinstance(value, dict):
            result.update(flat(value, f"{prefix}{name}."))
        else:
            result[prefix + name] = value
    return result


def read(path=None):
    """{key: value} of the file of now."""
    path = path or FILE
    try:
        return flat(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ParameterError(f"Não consegui ler {path.name}: {error}") from error


def committed():
    """{key: value} of the last version in the repository, to compare with and to go back to."""
    name = FILE.relative_to(REPO).as_posix()
    done = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{name}"], capture_output=True, text=True)
    if done.returncode:
        raise ParameterError(f"Não consegui ler a versão de {FILE.name} guardada no repositório: {done.stderr.strip()}")
    return flat(tomllib.loads(done.stdout))


def literal(value):
    """A value as TOML writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(literal(v) for v in value)}]"
    return repr(value)


def _split_comment(text):
    """(value, the spaces and the comment after it) of the right side of a line; a # inside quotes is part of the value."""
    quoted = False
    for i, c in enumerate(text):
        if c == '"' and (i == 0 or text[i - 1] != "\\"):
            quoted = not quoted
        elif c == "#" and not quoted:
            value = text[:i].rstrip()
            return value, text[len(value):]
    return text.rstrip(), ""


def edited(source, changes):
    """The text of the file with other values. Comments, order and alignment stay; a parameter that is not there is an error."""
    lines, left, section = source.split("\n"), dict(changes), ""
    for i, line in enumerate(lines):
        if head := re.fullmatch(r"\s*\[([\w.]+)\]\s*(#.*)?", line):
            section = head[1]
        elif (item := re.fullmatch(r"(\s*)(\w+)(\s*=\s*)(.*)", line)) and f"{section}.{item[2]}" in left:
            old, tail = _split_comment(item[4])
            new = literal(left.pop(f"{section}.{item[2]}"))
            comment = tail.lstrip()
            room = len(old) + len(tail) - len(comment)  # where the comment began
            lines[i] = item[1] + item[2] + item[3] + (new.ljust(max(room, len(new) + 1)) + comment if comment else new)
    if left:
        raise ParameterError(f"{FILE.name} não tem: {', '.join(left)}")
    return "\n".join(lines)


def save(values, seen, path=None):
    """Write the values that differ from the ones in seen (what the person had on the screen). Returns the keys that changed.

    It refuses values that contradict each other, and a file that someone changed meanwhile."""
    path = path or FILE
    now = read(path)
    if now != seen:
        others = [k for k in {*now, *seen} if now.get(k) != seen.get(k)]
        raise ParameterError(f"O arquivo de parâmetros mudou enquanto a tela estava aberta ({', '.join(sorted(others)[:4])}). Leia os valores de novo antes de salvar.")
    if found := problems(values):
        raise ParameterError("; ".join(found.values()))
    changes = {k: v for k, v in values.items() if not same(v, seen[k])}
    text = edited(path.read_text(encoding="utf-8"), changes)
    written = flat(tomllib.loads(text))
    if set(written) != set(values) or not all(same(written[k], values[k]) for k in values):
        raise ParameterError("O arquivo escrito não teria os valores da tela. Nada foi salvo.")
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(temporary, path.stat().st_mode)
    os.replace(temporary, path)
    return sorted(changes)


# ── Values as a person writes them ────────────────────────────────────────────────────────────


def same(a, b):
    """Equal, and of the same kind: 1 and 1.0 are written differently in the profiles of the experiments."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def shown(value):
    """A value as the window shows it: decimal comma, and ; between the items of a list."""
    if isinstance(value, (list, tuple)):
        return "; ".join(" / ".join(shown(x) for x in v) if isinstance(v, (list, tuple)) else shown(v) for v in value)
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, str):
        return value
    text = repr(value)
    return (format(Decimal(text), "f") if "e" in text else text).replace(".", ",")


def phrase(value, about):
    """A value in a sentence: as shown(), and what each number is when there are two of them."""
    if about.columns:
        return "; ".join(" e ".join(with_unit(shown(n), u) for n, u in zip(item, about.units, strict=True)) for item in value)
    if about.double:
        return f"vetor de {shown(value[1])} e camada do meio de {shown(value[0])}"
    return with_unit(shown(value), about.unit)


def with_unit(text, unit):
    """A number and its unit, as they are written in Portuguese: 4%, 80 ms."""
    return text + ("" if unit in ("", "%") else " ") + unit


def suspicious(value, saved):
    """A number much larger or smaller than the one in the file: how many times, in words, or nothing. It does not stop anything."""
    if isinstance(value, (list, str)) or not value or not saved:
        return ""
    times = value / saved
    if not (times >= 10 or times <= 0.1):
        return ""
    return f"Confira: é {shown(round(max(times, 1 / times), 1)).removesuffix(',0')} vezes {'maior' if times > 1 else 'menor'} que o do arquivo."


def number(text, whole):
    """A number as it was typed: with a decimal comma or point it is a decimal one."""
    text = text.strip()
    if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", text):
        raise ParameterError(f"\"{text}\" pode ser {text.replace('.', '')} ou {text.partition('.')[0]}. Escreva sem ponto, ou com vírgula")
    text = text.replace(",", ".")
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        number = float(text)
    except ValueError:
        raise ParameterError(f"\"{text}\" não é um número") from None
    if not math.isfinite(number):
        raise ParameterError(f"\"{text}\" não é um número")
    if whole:
        raise ParameterError("precisa ser um número inteiro")
    return number


def _items(text):
    """The items of a list. With no ; the commas separate, unless they could be decimal ones."""
    if ";" not in text and "," in text:
        if re.search(r"\d,\d", text):
            raise ParameterError("separe os valores com ponto e vírgula")
        text = text.replace(",", ";")
    return [part.strip() for part in text.split(";") if part.strip()]


def only_whole(now, about):
    """Whether a list takes only whole numbers; now: its value in the file."""
    return about.whole if about.whole is not None else all(isinstance(v, int) for v in now)


def arranged(value, now, about):
    """A list as the file writes it: in order when the order says nothing, and 1 or 1.0 as the other values are written.

    The programs name files after the text of a number: 1.0 would become "10", the name of another level."""
    decimals = all(isinstance(n, float) for n in _numbers(now))

    def written(n):
        return float(n) if decimals else int(n) if float(n).is_integer() else n
    result = [[written(n) for n in v] if isinstance(v, list) else written(v) for v in value]
    return sorted(result) if about.ascending else result


def parse(text, now, about):
    """The value that a text means; now: the value in the file, that says of what kind it is."""
    text = text.strip()
    if not text:
        raise ParameterError("não pode ficar vazio")
    if isinstance(now, str):
        return text
    if isinstance(now, list):
        if isinstance(now[0], str):
            return _items(text)
        if isinstance(now[0], list):
            pairs = [[number(x, False) for x in item.split("/")] for item in _items(text)]
            if any(len(p) != len(now[0]) for p in pairs):
                raise ParameterError(f"cada item precisa de {len(now[0])} valores separados por uma barra")
            return arranged(pairs, now, about)
        return arranged([number(item, only_whole(now, about)) for item in _items(text)], now, about)
    typed = number(text, isinstance(now, int))
    return typed if isinstance(now, int) else float(typed)


# ── What a value may be ───────────────────────────────────────────────────────────────────────


def _numbers(value):
    """Every number inside a value."""
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in _numbers(v)]
    return [] if isinstance(value, str) else [value]


def problem_of_number(about, n):
    """What is wrong with one number of a value, or nothing."""
    if about.min is not None and n < about.min:
        return f"{shown(n)} é pequeno demais. O menor valor é {shown(about.min)}"
    if about.above is not None and n <= about.above:
        return f"{shown(n)} não serve. O valor precisa ser maior que {shown(about.above)}"
    if about.max is not None and n > about.max:
        return f"{shown(n)} é grande demais. O maior valor é {shown(about.max)}"
    if about.even and n % 2:
        return f"{shown(n)} é ímpar. O valor precisa ser par"
    if about.power_of_two and n & (n - 1):
        return f"{shown(n)} não é uma potência de 2. Use {shown(1 << (n.bit_length() - 1))} ou {shown(1 << n.bit_length())}"
    return ""


def problem(about, value):
    """What is wrong with one value by itself, or nothing."""
    items = value if isinstance(value, (list, tuple)) else [value]
    if not items:
        return "a lista não pode ficar vazia"
    if about.choices and (unknown := [v for v in items if v not in about.choices]):
        return f"\"{unknown[0]}\" não existe. Use: {', '.join(about.choices)}"
    for n in _numbers(value):
        if said := problem_of_number(about, n):
            return said
    if isinstance(value, (list, tuple)):
        if any(v in items[:i] for i, v in enumerate(items)):
            return "há um valor repetido na lista"
        if about.count and len(items) != about.count:
            return f"a lista precisa ter {about.count} valores, porque o relatório usa a posição de cada um"
        if about.ascending and items != sorted(items):
            return "os valores precisam estar em ordem crescente"
    return ""


# ── Values that depend on each other ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Link:
    """Parameters that only make sense together.

    broken(v): whether they contradict each other. follow: {the one just changed: f(v, before) -> {another: its new value}}; the
    one just changed wins. why: the reason, a whole sentence. When none of the changed ones is in follow, the sentence is the
    problem that stops the saving, shown in the field blamed (the changed one, when it is in the link)."""

    keys: tuple
    broken: object
    why: str
    follow: dict = field(default_factory=dict)


S, D, AE, N, C = "experiment.selection.", "experiment.dtwpt.", "experiment.autoencoder.", "experiment.dsnn.", "experiment.dysphonia_calibration."
DYS, G, SV, T, ANN = "experiment.dysphonia.", "experiment.gmm_ubm.", "report.short_vectors.", "experiment.training.", "experiment.ann."
FOLDS, PCA = "experiment.folds.outer", "experiment.pca.components"
SIZES = tuple(AE + f"sizes_{size}" for size in ("tiny", "small", "base"))
CYCLES = 2  # of the tremor that a piece of voice must have to be measured (05_thesis_dysphonia_calibration.py)


def _whole(number):
    """A whole number without its ,0."""
    return int(number) if float(number).is_integer() else number


def _power_of_two(n):
    """The smallest power of two that is not below n."""
    return 1 << max(int(n) - 1, 1).bit_length() if n > 2 else 2


def _swap(reference, others):
    """The reference is never compared with itself: in the list of the others, the old reference takes the place of the new one."""
    return Link((reference, others), lambda v: v[reference] in v[others],
                "O valor de referência não pode estar também na lista dos que são comparados com ele.",
                {reference: lambda v, before: {others: [before[reference] if x == v[reference] else x for x in v[others]]}})


def _depth_fits(v, depth):
    """Whether some autoencoder with this many encoder layers has a first layer no wider than the input (00_, deeper_autoencoders)."""
    return any(v[s][-1] * 2 ** (depth - 1) <= v[AE + "input_width"] for s in SIZES)


def _inner_limit(v, speakers):
    """The people left to train when one fold is out: no more inner rounds than that."""
    return speakers - math.ceil(speakers / v[FOLDS])


def _same_name(numbers):
    """Whether two numbers give the same name of file: the programs take the comma out, and 1.5 and 15 are both "15"."""
    names = [str(n).replace(".", "") for n in numbers]
    return len(set(names)) < len(names)


def _above_targets(sweep, target):
    """The sweep of a calibration goes beyond the strongest level planned, or the request for it cannot be found."""
    source = DYS + ("world_tremor_depths_pct" if target is None else "world_rough_targets")

    def strongest(v):
        return max(v[source] if target is None else [pair[target] for pair in v[source]])
    return Link((source, C + sweep), lambda v: max(v[C + sweep]) <= strongest(v),
                "Os valores testados na calibração precisam ir além do maior grau planejado.",
                {source: lambda v, _: {C + sweep: [*v[C + sweep], *([strongest(v)] if strongest(v) not in v[C + sweep] else []), _whole(round(1.5 * strongest(v), 3))]}})


def _other_level(key):
    """The level of the comparison goes to the one the EEG just left, unless the other EEG uses it."""
    def follow(v, before):
        used = {v[D + "level_eegpron"], v[D + "level_eegimag"]}
        return {} if before[key] in used else {S + "pflvl4_dtwpt_level": before[key]}
    return follow


def links(speakers):
    """Every dependency; speakers: of the smallest base."""
    lo, hi, step = (D + f"wavelet_daub_{x}" for x in ("min", "max", "step"))
    return (
        Link((AE + "firing_rate_min", AE + "firing_rate_max"), lambda v: v[AE + "firing_rate_min"] > v[AE + "firing_rate_max"],
             "A menor taxa de disparo não pode passar da maior.",
             {AE + "firing_rate_min": lambda v, _: {AE + "firing_rate_max": v[AE + "firing_rate_min"]},
              AE + "firing_rate_max": lambda v, _: {AE + "firing_rate_min": v[AE + "firing_rate_max"]}}),
        Link((lo, hi), lambda v: v[lo] > v[hi], "A menor wavelet não pode ser maior que a maior.",
             {lo: lambda v, _: {hi: v[lo]}, hi: lambda v, _: {lo: v[hi]}}),
        Link((hi, lo, step), lambda v: v[lo] <= v[hi] and (v[hi] - v[lo]) % v[step] != 0,
             "Com esse intervalo, a lista de wavelets não chega à maior.",
             {k: lambda v, _: {hi: v[hi] - (v[hi] - v[lo]) % v[step]} for k in (lo, step)}),
        Link((D + "frame_samples", D + "hop_samples"), lambda v: v[D + "hop_samples"] > v[D + "frame_samples"],
             "O passo não pode ser maior que o quadro, porque uma parte da voz ficaria de fora.",
             {D + "frame_samples": lambda v, _: {D + "hop_samples": v[D + "frame_samples"]},
              D + "hop_samples": lambda v, _: {D + "frame_samples": _power_of_two(v[D + "hop_samples"])}}),
        # The level in use is one that was tested.
        Link((D + "level_voice", D + "level_sweep"), lambda v: v[D + "level_voice"] not in v[D + "level_sweep"],
             "O nível usado na voz precisa estar entre os níveis testados.",
             {D + "level_voice": lambda v, _: {D + "level_sweep": sorted([*v[D + "level_sweep"], v[D + "level_voice"]])}}),
        *(Link((D + eeg, D + "eeg_level_sweep", D + "level_sweep"),
               lambda v, eeg=eeg: v[D + eeg] not in (*v[D + "level_sweep"], *v[D + "eeg_level_sweep"]),
               "O nível usado no EEG precisa estar entre os níveis testados.",
               {D + eeg: lambda v, _, eeg=eeg: {D + "eeg_level_sweep": sorted([*v[D + "eeg_level_sweep"], v[D + eeg]])}})
          for eeg in ("level_eegpron", "level_eegimag")),
        Link((S + "pflvl4_dtwpt_level", D + "level_eegpron", D + "level_eegimag"),
             lambda v: v[S + "pflvl4_dtwpt_level"] in (v[D + "level_eegpron"], v[D + "level_eegimag"]),
             "A comparação de níveis do EEG precisa de um nível diferente dos que já são usados.",
             {k: _other_level(k) for k in (D + "level_eegpron", D + "level_eegimag")}),
        # Autoencoders.
        *(Link((s,), lambda v, s=s: len(v[s]) != 2 or v[s][0] != 2 * v[s][1],
               "O primeiro número precisa ser o dobro do segundo, porque o programa monta a rede assim.") for s in SIZES),
        Link((AE + "depths", *SIZES), lambda v: not all(_depth_fits(v, d) for d in v[AE + "depths"]),
             "Cada camada tem o dobro da seguinte. Com essa profundidade, nenhum autoencoder caberia na entrada.",
             {s: lambda v, _: {AE + "depths": [d for d in v[AE + "depths"] if _depth_fits(v, d)]} for s in SIZES}),
        # What is compared with the reference.
        _swap(N + "membrane_reset", AE + "ablation_resets"),
        _swap(N + "surrogate", AE + "ablation_surrogates"),
        _swap(N + "snn_time_steps", N + "ablation_time_steps"),
        _swap(ANN + "activation", ANN + "ablation_activations"),
        Link((PCA, SV + "sizes"), lambda v: not {*v[PCA]} <= {*v[SV + "sizes"]},
             "O estudo dos vetores curtos precisa ter todos os tamanhos da PCA.",
             {PCA: lambda v, _: {SV + "sizes": sorted({*v[SV + "sizes"], *v[PCA]})}}),
        Link((SV + "sizes",), lambda v: not {8, 16} <= {*v[SV + "sizes"]},
             "O relatório compara os vetores de 8 e de 16 números com os outros. Os dois precisam estar na lista."),
        Link((SV + "enrol", SV + "recordings"), lambda v: v[SV + "enrol"] >= v[SV + "recordings"],
             "O cadastro não pode usar todas as gravações, porque o teste precisa de algumas.",
             {SV + "enrol": lambda v, _: {SV + "recordings": 3 * v[SV + "enrol"]},
              SV + "recordings": lambda v, _: {SV + "enrol": max(1, v[SV + "recordings"] // 3)}}),
        Link((SV + "useful", SV + "sizes"), lambda v: v[SV + "useful"] >= max(v[SV + "sizes"]),
             "As características úteis precisam ser menos que o maior vetor, para sobrar ruído.",
             {SV + "sizes": lambda v, _: {SV + "useful": max(v[SV + "sizes"]) - 1}}),
        # Choice in each fold.
        Link((S + "inner_k", FOLDS), lambda v: v[S + "inner_k"] > _inner_limit(v, speakers),
             "Não pode haver mais rodadas internas do que pessoas no treino.",
             {FOLDS: lambda v, _: {S + "inner_k": _inner_limit(v, speakers)}}),
        Link((S + "pfskip_hidden_width", S + "hidden_widths"), lambda v: v[S + "pfskip_hidden_width"] not in v[S + "hidden_widths"],
             "O teste da conexão residual usa uma das quantidades de neurônios testadas na escolha da rede.",
             {S + "hidden_widths": lambda v, _: {S + "pfskip_hidden_width": min(v[S + "hidden_widths"], key=lambda w: abs(w - v[S + "pfskip_hidden_width"]))}}),
        Link((S + "pfskip_blocks",), lambda v: v[S + "pfskip_blocks"][:2] != [0, 1],
             "O relatório desse teste compara as outras profundidades com 0 e com 1. As duas precisam estar na lista."),
        # Dysphonia.
        Link((DYS + "whisper_levels",), lambda v: any(not math.isclose(100 * x, round(100 * x)) for x in v[DYS + "whisper_levels"]),
             "Use no máximo duas casas decimais, porque o nome dos arquivos leva o grau em %."),
        Link((DYS + "world_rough_targets",), lambda v: _same_name(pair[0] for pair in v[DYS + "world_rough_targets"]),
             "Dois graus não podem ter a mesma variação do tom, porque o nome dos arquivos leva só esse número, sem a vírgula."),
        Link((DYS + "world_break_rates_per_s",), lambda v: _same_name(v[DYS + "world_break_rates_per_s"]),
             "O nome dos arquivos leva o número sem a vírgula, e dois destes valores ficariam com o mesmo nome."),
        Link((C + "min_span_s", DYS + "tremor_rate_hz"), lambda v: v[C + "min_span_s"] * v[DYS + "tremor_rate_hz"] < CYCLES - 1e-9,
             f"O trecho medido precisa ter pelo menos {CYCLES} ciclos do tremor.",
             {DYS + "tremor_rate_hz": lambda v, _: {C + "min_span_s": math.ceil(1000 * CYCLES / v[DYS + "tremor_rate_hz"] - 1e-9) / 1000}}),
        _above_targets("sweep_jitter_pct", 0), _above_targets("sweep_shimmer_db", 1), _above_targets("sweep_f0_depth_pct", None),
        *(Link((C + low, C + "pitch_ceiling_hz"), lambda v, low=low: v[C + low] >= v[C + "pitch_ceiling_hz"],
               "O tom mais grave precisa ser menor que o mais agudo.") for low in ("pitch_floor_hz", "periodicity_floor_hz")),
        Link((C + "periodicity_min_period_s", C + "periodicity_max_period_s"),
             lambda v: v[C + "periodicity_min_period_s"] >= v[C + "periodicity_max_period_s"], "O menor período precisa ser menor que o maior."),
        # GMM-UBM.
        Link((G + "hop_samples", G + "frame_samples"), lambda v: v[G + "hop_samples"] > v[G + "frame_samples"],
             "O passo não pode ser maior que o quadro, porque uma parte da voz ficaria de fora.",
             {G + "frame_samples": lambda v, _: {G + "hop_samples": max(1, v[G + "frame_samples"] // 2)},
              G + "hop_samples": lambda v, _: {G + "frame_samples": v[G + "hop_samples"]}}),
        Link((G + "nfft", G + "frame_samples"), lambda v: v[G + "nfft"] < v[G + "frame_samples"],
             "A transformada de Fourier precisa ter pelo menos o tamanho do quadro.",
             {G + "frame_samples": lambda v, _: {G + "nfft": _power_of_two(v[G + "frame_samples"])},
              G + "nfft": lambda v, _: {G + "frame_samples": v[G + "nfft"]}}),
        Link((G + "mfcc_coeffs", G + "mel_filters"), lambda v: v[G + "mfcc_coeffs"] >= v[G + "mel_filters"],
             "O número de coeficientes precisa ser menor que o de filtros Mel.",
             {G + "mel_filters": lambda v, _: {G + "mfcc_coeffs": v[G + "mel_filters"] - 1},
              G + "mfcc_coeffs": lambda v, _: {G + "mel_filters": v[G + "mfcc_coeffs"] + 1}}),
        Link((G + "f_min_hz", G + "f_max_hz"), lambda v: v[G + "f_min_hz"] >= v[G + "f_max_hz"],
             "A frequência mais baixa precisa ser menor que a mais alta."),
    )


def reference_rates(path=OPTIMIZERS):
    """{optimizer: the learning rate its authors use}, from the program in C++."""
    found = {name: float(rate) for name, rate in re.findall(r'if \(token == "([\w-]+)"[^;]*?\)\s*return ([\d.e-]+)F;', path.read_text(encoding="utf-8"))}
    if missing := [name for name in texts()[1][T + "optimizer"].choices if name not in found]:
        raise ParameterError(f"{path.name} não diz a taxa de aprendizado de referência de: {', '.join(missing)}")
    return found


def with_optimizer(key, values, before):
    """({key: new value}, why) of the learning rates when the optimizer of this section changes."""
    rates = reference_rates()
    new, old = rates[values[key]], rates[before[key]]
    follow = {AE + "optimizer": (AE + "learning_rate",), T + "optimizer": (T + "learning_rate", S + "learning_rates")}[key]

    def scaled(rate):
        return float(f"{rate * new / old:.6g}")
    return ({k: [scaled(x) for x in values[k]] if isinstance(values[k], list) else scaled(values[k]) for k in follow},
            f"A taxa de aprendizado acompanha o otimizador: a referência do {values[key]} é {shown(new)}, e a do {before[key]} é {shown(old)}.")


@dataclass
class Settled:
    """The values after every dependency was followed."""

    values: dict
    moved: dict  # {key: (why, the key that caused it)}: what changed by itself
    problems: dict  # {key: what is wrong}: nothing can be saved while there is one


def _all_links():
    return links(int(texts()[1][FOLDS].max))


def problems(values, asked=()):
    """{key: what is wrong}, each value by itself and all of them together; asked: the changed keys, blamed first."""
    _, fields = texts()
    found = {k: f"{fields[k].label}: {said}" for k, v in values.items() if (said := problem(fields[k], v))}
    for link in _all_links():
        if found.keys() & set(link.keys):
            continue  # a value that is wrong by itself says enough
        if link.broken(values):
            found[next((k for k in reversed(list(asked)) if k in link.keys), link.keys[0])] = link.why
    return found


def settle(saved, edits):
    """Follow the dependencies. edits: {key: value} that the person changed, in order; it always starts from the saved
    values, so undoing a change also undoes what it had moved."""
    _, fields = texts()
    values, moved = dict(saved), {}
    for key, value in edits.items():
        before = dict(values)
        values[key] = value
        moved.pop(key, None)
        if problem(fields[key], value):
            continue
        led = [key]

        def move(changes, why, cause):
            for k, new in changes.items():
                if k != key and not same(values[k], new):
                    values[k] = new
                    moved[k] = (why, cause)
                    led.append(k)

        if key in (AE + "optimizer", T + "optimizer") and before[key] != value:
            move(*with_optimizer(key, values, before), key)
        for _ in range(20):  # a change may ask for another, that asks for another
            size = len(led)
            for link in _all_links():
                if any(problem(fields[k], values[k]) for k in link.keys) or not link.broken(values):
                    continue
                cause = next((k for k in led if k in link.follow), None)
                if cause is not None:
                    move(link.follow[cause](values, before), link.why, cause)
            if len(led) == size:
                break
    moved = {k: said for k, said in moved.items() if not same(values[k], saved[k])}
    return Settled(values, moved, problems(values, tuple(edits)))


# ── What a change means ───────────────────────────────────────────────────────────────────────


@cache
def _reading():
    """{parameter: the programs that name it}."""
    found = {}
    for path in (p for folder in READERS for p in folder.rglob("*.py")):
        for key in {*re.findall(r"[\"']((?:experiment|report)\.[\w.]+)[\"']", path.read_text(encoding="utf-8"))}:
            found.setdefault(key, set()).add(path.name)
    return found


def readers(key):
    """The programs that read a parameter."""
    return sorted(_reading().get(key, ()))


def linked(key, fields):
    """The labels of the parameters that may change, or stop a change, with this one."""
    others = [k for link in _all_links() if key in link.keys for k in link.keys if k != key]
    for optimizer, rates in ((AE + "optimizer", (AE + "learning_rate",)), (T + "optimizer", (T + "learning_rate", S + "learning_rates"))):
        others += rates if key == optimizer else (optimizer,) if key in rates else ()
    return [fields[k].label for k in dict.fromkeys(others)]


def rules(about):
    """The values a field takes, in words."""
    said = [f"Opções: {', '.join(about.choices)}."] if about.choices else []
    low = f"a partir de {shown(about.min)}" if about.min is not None else f"maior que {shown(about.above)}" if about.above is not None else ""
    high = f"até {shown(about.max)}" if about.max is not None else ""
    said += [f"Valor {' e '.join(filter(None, (low, high)))}{f' ({about.unit})' if about.unit else ''}."] if low or high else []
    return " ".join(said)


def after_in_words(after, names):
    """What to do once a change is saved, in order, with the commands by the names of the list.

    after: names of AFTER; names: {command: label}."""
    steps = [AFTER[name] for name in AFTER if name in after] + [AT_THE_END]
    if len(steps) > 2:
        steps = [s for s in steps if s != AFTER["report"]]  # something else runs
    return re.sub(r"\{([^}]+)\}", lambda m: names.get(m[1], m[1]), " ".join(steps))


def explanation(key, value, saved, stored, said="", names=None):
    """The rows (heading, text) that explain a parameter. value: on the screen; saved: in the file; stored: in the repository;
    said: why it changed by itself, or what is wrong with it; names: {command: label}."""
    sections, fields = texts()
    about = fields[key]
    rows = [("Atenção", said)] if said else []
    rows += [("O que é", about.what), ("O que faz", about.does), ("Para que serve", about.why), ("Como usar", about.how)]
    rows += [("Por que está bloqueado", about.locked)] if about.locked else []
    rows += [("Valores aceitos", rules(about))] if rules(about) and not about.locked else []
    rows += [("Cuidado", about.care)] if about.care else []
    rows += [("Muda junto com", "; ".join(linked(key, fields)) + ".")] if linked(key, fields) and not about.locked else []
    now = phrase(value, about)
    rows.append(("Valor", f"{now}." if same(value, saved) else f"{now}, ainda não salvo. No arquivo está {phrase(saved, about)}."))
    rows += [("Na tese guardada no repositório", f"{phrase(stored, about)}.")] if stored is not None and not same(stored, saved) else []
    if not about.locked:
        rows.append(("Se você mudar", ("Antes de salvar, use \"Ver o que precisa rodar de novo\". Depois de salvar: " if sections[about.section].after == "experiment" else "")
                     + after_in_words([sections[about.section].after], names or {})))
    rows.append(("Quem lê", f"{', '.join(readers(key))}. No arquivo, o nome é {key}."))
    return rows


def effect(values):
    """The experiments that have to run again with these values, by the results that are here (their keys). It takes about a minute.

    parameter_decisions.py writes the settings of every experiment with these values and compares them with the ones each
    result was made with. What is not in those settings (the classic reference, the calibration, the reports) is in AFTER."""
    if found := problems(values):
        raise ParameterError("; ".join(found.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    trial = OUT / "parameters_on_trial.toml"
    now = read()
    trial.write_text(edited(FILE.read_text(encoding="utf-8"), {k: v for k, v in values.items() if not same(v, now[k])}), encoding="utf-8")
    done = subprocess.run([sys.executable, str(NN / "scripts/pipeline/parameter_decisions.py"), "--params", str(trial)], capture_output=True, text=True, cwd=NN)
    said = done.stderr.strip() or done.stdout.strip()
    if done.returncode and "stored decision was made with the old value" in said:
        raise ParameterError("Este valor é usado antes da escolha dos autoencoders. A escolha foi feita com o valor antigo e precisa ser refeita, junto com "
                             "todos os experimentos que vêm depois dela no mapa do grid.")
    if done.returncode:
        raise ParameterError(said)
    return phases_in(done.stdout)


def phases_in(text):
    """The experiments that parameter_decisions.py names because of the parameters. It also speaks of the choices of the preliminary study, which
    these parameters do not change."""
    return sorted({phase for line in text.splitlines() if (cut := line.partition("rerun phases: "))[1] for phase in cut[2].split(", ")})


NOTHING = "Nenhum experimento do grid precisa rodar de novo."
NOT_IN_THE_GRID = {"pilot": "Teste piloto da disfonia"}  # results made on this computer


def in_words(phases, nothing=NOTHING):
    """The experiments to run again, by the names they have in the grid's tab."""
    if not phases:
        return nothing
    import campaigns
    names = {**{name: campaign.label for name, campaign in campaigns.load().items()}, **NOT_IN_THE_GRID}
    return f"Precisam rodar de novo ({len(phases)}): " + "; ".join(f"{names[p]} ({p})" if p in names else p for p in phases) + "."


# ── The terminal ──────────────────────────────────────────────────────────────────────────────


def find(name, values):
    """The full name of a parameter; its end is enough when only one ends so."""
    found = [k for k in values if k == name or k.endswith("." + name)]
    if len(found) != 1:
        raise ParameterError(f"\"{name}\" {'pode ser: ' + ', '.join(found) if found else 'não é um parâmetro. Veja a lista com: run.sh parameters'}")
    return found[0]


def main():
    """The command line."""
    ap = argparse.ArgumentParser(prog="run.sh parameters", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="the parameter; the end of its name is enough when only one ends so")
    ap.add_argument("value", nargs="?", help="its new value; decimal comma, and ; between the items of a list")
    ap.add_argument("--effect", action="store_true", help="say which experiments would have to run again; with a value, without saving it")
    args = ap.parse_args()
    try:
        saved = read()
        sections, fields = texts()
        if args.name is None:
            if args.effect:
                print(in_words(effect(saved), "Os resultados guardados combinam com o arquivo de parâmetros."))
                return 0
            for name, section in sections.items():
                print(f"\n{section.label}: {section.about}")
                for key in (k for k in fields if fields[k].section == name):
                    print(f"  {fields[key].label}: {shown(saved[key])}   [{key}]")
            return 0
        key = find(args.name, saved)
        about = fields[key]
        if args.value is None:
            import discovery
            names = {f"{g}:{t}": target.label for g, group in discovery.groups().items() for t, target in group.targets.items()}
            print(f"{about.label} [{key}]")
            print("\n".join(f"  {heading}: {text}" for heading, text in explanation(key, saved[key], saved[key], committed().get(key), names=names)))
            return 0
        if about.locked:
            raise ParameterError(f"{about.label}: {about.locked}")
        state = settle(saved, {key: parse(args.value, saved[key], about)})
        if state.problems:
            raise ParameterError("; ".join(state.problems.values()))
        print(f"{about.label}: {shown(saved[key])} → {shown(state.values[key])}")
        for other, (why, _) in state.moved.items():
            print(f"mudou junto: {fields[other].label}: {shown(saved[other])} → {shown(state.values[other])}. {why}")
        if args.effect:
            print(in_words(effect(state.values), NOTHING))
            print("Nada foi salvo.")
            return 0
        print("salvo." if save(state.values, saved) else "o valor já era esse.")
        return 0
    except ParameterError as error:
        print(f"parameters: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
