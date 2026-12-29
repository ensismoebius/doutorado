"""The Raspberry Pi in the command centre: its login, what was measured on it, and what to do next.

    run.sh raspberry            what is measured, what is being measured, and the next step
    run.sh config --raspberry   write its address, user and password (asked here, never shown)

The measurement itself is software/nn/scripts/pipeline/thesis/15_thesis_response_time.py; raspberry_pi.py, beside it,
keeps the login and talks to the device. This file reads what they leave on this machine, so following a
measurement never connects to the device: a connection takes processor time there and would change the times.
"""
from __future__ import annotations

import datetime
import functools
import importlib.util
import json
import sys
from dataclasses import dataclass

import catalogue
import settings
import workflow
from settings import raspberry_pi

SCRIPT = catalogue.NN / catalogue.RESPONSE_TIME
BASES = {"coretto": "Coretto", "biomex": "BIOMEX-DB"}
WHAT = {  # the end of a table's name: what it holds
    "voice_autoencoders": "voz: todos os autoencoders", "eegpron_autoencoders": "EEG: todos os autoencoders",
    "voice": "voz: vetores de características e redes", "eegpron": "EEG: vetores de características e redes",
    "earlypron": "fusão precoce: vetores e redes", "latepron": "fusão tardia: vetores e redes",
    "dsnn_t32": "rede com pulsos, 32 passos de tempo", "ann": "rede sem pulsos", "dsnn_b8": "rede com pulsos, 8 blocos",
    "ann_b8": "rede sem pulsos, 8 blocos"}
KINDS = {"handcrafted": "extração manual", "pca": "PCA", "ann-ae": "ANN-AE", "snn-ae": "SNN-AE"}
WEAK = "O Raspberry Pi avisou que a fonte de energia ficou fraca em algum momento desde que foi ligado. Use uma de 5 V e 2,5 A."
WORDS = {"done": "medida", "running": "medindo", "queued": "na fila", "old": "desatualizada", "missing": "falta medir"}


@dataclass(frozen=True)
class Row:
    """One table of times: its name, what it is, its state (WORDS), how far it is, its slowest times (ms), and a warning."""

    name: str
    label: str
    state: str
    fact: str = ""
    vector: float = None
    network: float = None
    warning: str = ""


@functools.cache
def measurement():
    """The script that measures, as a module (its name starts with a number, so import cannot say it)."""
    spec = importlib.util.spec_from_file_location("thesis_response_time", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def label_of(name):
    """A table's name in words."""
    base, _, what = name.partition("_")
    return f"{BASES[base]}, {WHAT[what]}"


def kind_in_words(kind):
    """ "snn-ae 4 layers" as "SNN-AE, 4 camadas"."""
    name, _, layers = kind.partition(" ")
    return KINDS[name] + (f", {layers.split()[0]} camadas" if layers else "")


def rows(now=None):
    """Every table; now: what progress() says is being measured."""
    script = measurement()
    states, path = script.states(), script.OUT / "device.json"
    known = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
    order = now["runs"] if now else []
    at = order.index(now["run"]) if now else 0
    found = []
    for name, *_ in script.RUNS:
        if name in order and order.index(name) >= at:
            running = name == now["run"]
            found.append(Row(name, label_of(name), "running" if running else "queued", f"{now['rows']} de {now['of']}" if running else ""))
            continue
        if states[name] == "missing":
            found.append(Row(name, label_of(name), "missing"))
            continue
        times = script.table(name)
        slowest = {s: max((r["max_ms"] for r in times if r["stage"] == s), default=None) for s in ("extractor", "network")}
        slowed = any(raspberry_pi.slowed(known[name][w]["throttled"]) for w in ("before", "after"))
        found.append(Row(name, label_of(name), states[name], datetime.date.fromisoformat(known[name]["date"]).strftime("%d/%m/%Y"),
                         slowest["extractor"], slowest["network"], "a fonte ou o calor deixou o aparelho mais lento" if slowed else ""))
    return found


def weak_supply():
    """Whether the device said, after the last table measured, that its power supply had been too weak since it was turned on (bit 16)."""
    path = measurement().OUT / "device.json"
    known = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
    times = {name: (path.parent / f"{name}.csv").stat().st_mtime for name in known if (path.parent / f"{name}.csv").is_file()}
    return bool(times) and bool(int(known[max(times, key=times.get)]["after"]["throttled"], 16) & 0x10000)


def report():
    """The report of the last complete measurement, or None when there is none newer than the tables."""
    folder = measurement().OUT
    path = folder / "response_time.json"
    if not path.is_file() or any(p.stat().st_mtime > path.stat().st_mtime for p in [*folder.glob("*.csv"), folder / "device.json"]):
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def attempts(found):
    """[(base, source, extractor, vector ms, network and comparison ms, whole attempt ms, part of the limit)], slowest extractor of each source first."""
    names = measurement()
    out = []
    for base, of_base in found["bases"].items():
        after = of_base["network"]["max_ms"] + of_base["cosine"]["max_ms"]
        for source, kinds in of_base["attempts"].items():
            out += [(names.BASE_NAMES[base], names.SOURCE_NAMES[source], kind_in_words(kind), r["extractor_ms"], after, r["attempt_ms"],
                     r["attempt_ms"] / found["limit_ms"]) for kind, r in sorted(kinds.items(), key=lambda item: -item[1]["attempt_ms"])]
    return out


def next_step(tables, now, found):
    """What to do now, as a step of workflow.py; its action is a command of the catalogue, "access", or ""."""
    count = {state: sum(r.state == state for r in tables) for state in WORDS}
    if now:
        order, at = now["runs"], now["runs"].index(now["run"]) + 1
        since = datetime.datetime.fromtimestamp(now["started"]).strftime("%H:%M")
        return workflow.Step("measure", "Medindo no Raspberry Pi", "running", "", (
            f"Tabela {at} de {len(order)}, desde as {since}. Deixe o Raspberry Pi só com isso: não entre nele e não rode mais nada lá, "
            "porque qualquer outro uso aumenta os tempos medidos. Esta tela acompanha sem entrar nele."))
    if raspberry_pi.problem():
        return workflow.Step("access", "Dizer onde está o Raspberry Pi", "ready", "", raspberry_pi.problem() + ".", "access", "Configurar o acesso…")
    if not measurement().PROGRAM.is_file():
        return workflow.Step("build", "Compilar para o Raspberry Pi", "ready", "", "O programa é compilado nesta máquina, porque o Raspberry Pi levaria horas.",
                             "raspberry:build", "Compilar")
    if count["old"] or count["missing"]:
        why = [f"{count[s]} {words}" for s, words in (("missing", "ainda não medidas"), ("old", "medidas com outro programa ou outra lista de extratores")) if count[s]]
        return workflow.Step("measure", "Medir o que falta", "ready", "", f"Das {len(tables)} tabelas de tempo, {' e '.join(why)}.", "raspberry:missing", "Medir o que falta")
    if not found:
        return workflow.Step("report", "Fazer o relatório", "ready", "", "As medidas mudaram depois do último relatório, que é de onde sai a tabela da tese.",
                             "raspberry:report", "Fazer o relatório")
    worst = max(attempts(found), key=lambda a: a[5])
    if found["too_slow"]:
        return workflow.Step("limit", "Há configurações lentas demais", "failed", "", (
            f"{len(found['too_slow'])} passam de {found['limit_ms'] / 1000:.0f} s e não podem ser usadas. A mais lenta: {worst[2]}, {worst[1]}, {worst[0]}."))
    return workflow.Step("done", f"Tudo medido, e tudo abaixo de {found['limit_ms'] / 1000:.0f} s", "done", "", (
        f"A autenticação mais lenta leva {worst[5]:.0f} ms ({worst[0]}, {worst[1]}, {worst[2]}): {100 * worst[6]:.0f} % do limite."))


def look():
    """Everything the tab shows, read from this machine only: (tables, progress, report, next step, weak power supply)."""
    now = measurement().progress()
    tables = rows(now)
    found = None if now or any(r.state != "done" for r in tables) else report()
    return tables, now, found, next_step(tables, now, found), weak_supply()


def try_access():
    """Enter the device once and return what it is; refused during a measurement, which the connection would disturb."""
    if measurement().progress():
        raise raspberry_pi.PiError("há uma medição em andamento, e entrar agora mudaria os tempos: teste quando ela terminar")
    state = raspberry_pi.Pi().state()
    text = f"{state['model']}, {state['temperature'].replace(chr(39), ' °')}"
    if "Raspberry Pi 3 Model B" not in state["model"]:
        raise raspberry_pi.PiError(f"o acesso funciona, mas o aparelho é {text}: a tese mede no Raspberry Pi 3 Model B ou B+")
    if raspberry_pi.slowed(state["throttled"]):
        raise raspberry_pi.PiError(f"o acesso funciona ({text}), mas a fonte ou o calor está deixando o aparelho lento agora: troque a fonte ou espere esfriar")
    return text


def main():
    """Print what the tab shows."""
    tables, now, found, step, weak = look()
    for r in tables:
        times = "; ".join(f"{word} {ms:.1f} ms" for word, ms in (("vetor", r.vector), ("rede", r.network)) if ms is not None)
        print(f"{WORDS[r.state]:14} {r.label:58} {' · '.join(filter(None, (r.fact, times, r.warning)))}")
    for base, source, extractor, vector, after, whole, share in attempts(found) if found else ():
        print(f"{base:16} {source:14} {extractor:20} {vector:7.1f} + {after:4.1f} = {whole:7.1f} ms ({100 * share:.1f} %)")
    if weak:
        print(f"\n{WEAK}")
    print(f"\n{step.title}: {step.help}" + (f"\n  run.sh {step.action}" if ":" in step.action else "\n  run.sh config --raspberry" if step.action else ""))
    return 0 if now or step.state != "failed" else 1


if __name__ == "__main__":
    try:
        settings.apply()
        sys.exit(main())
    except raspberry_pi.PiError as error:
        sys.exit(f"FALHOU: {error}")
