"""The names of folds and experiments as the author reads them.

The programs name a fold by its place in the results ("fsdd/fold1") and an experiment by its script. Neither says anything on the screen.
A name that this file does not know is an error, with what to add: the raw one never reaches the screen.
"""
import re

import descriptions

BASES = {"audiomnist": "AudioMNIST", "eegmmidb": "EEGMMIDB", "fsdd": "FSDD", "siena": "Siena"}  # the preliminary study
THESIS_BASES = {"coretto2017": "base de Coretto", "biomex2021": "BIOMEX-DB"}
SIGNALS = {"voice": "voz",
           "eegpron": "EEG de fala pronunciada", "eegimag": "EEG de fala imaginada",
           "earlypron": "fusão precoce da voz com o EEG de fala pronunciada", "earlyimag": "fusão precoce da voz com o EEG de fala imaginada",
           "latepron": "fusão tardia da voz com o EEG de fala pronunciada", "lateimag": "fusão tardia da voz com o EEG de fala imaginada"}
OFFERED = {"ae": "só autoencoders", "all": "todos os extratores"}  # parameter_decisions.extractor_of_summary
TEXTS = {"dependent": "dependente de texto", "independent": "independente de texto"}
NETWORKS = {"ann": "ANN", "dsnn": "DSNN"}


def fold(cell):
    """A fold of parameter_decisions in words: "fsdd/fold1" becomes "dobra 1 do FSDD"."""
    study = re.fullmatch(r"(\w+)/fold(\d+)", cell)
    thesis = re.fullmatch(r"(\w+)/(\w+)/(\w+)(?:/(\w+))?/rep(\d+)/fold(\d+)", cell)
    try:
        if study:
            return f"dobra {study[2]} do {BASES[study[1]]}"
        if thesis:
            base, signal, third, network, repetition, number = thesis.groups()
            how = f"{TEXTS[third]}, {NETWORKS[network]}" if network else OFFERED[third]
            return f"dobra {number} da repetição {repetition} ({THESIS_BASES[base]}, {SIGNALS[signal]}, {how})"
    except KeyError as unknown:
        raise ValueError(f"\"{cell}\" tem uma parte sem nome para a tela: {unknown}. Acrescente esse nome em names_on_screen.py.") from unknown
    raise ValueError(f"\"{cell}\" não tem a forma de nenhuma dobra conhecida. Ensine names_on_screen.fold() a ler essa forma.")


def folds(cells, last="e", prefix=""):
    """Folds in one sentence, each with the prefix ("na "); last: "e", or "nem" after a denial. Of more than 4, the first three and a count."""
    names = [prefix + fold(c) for c in cells]
    if not names:
        raise ValueError("folds() precisa de pelo menos uma dobra")
    if len(names) > 4:
        names = [*names[:3], f"{'em ' if prefix else ''}outras {len(names) - 3} dobras"]
    return f"{', '.join(names[:-1])} {last} {names[-1]}" if len(names) > 1 else names[0]


def experiment(key, known):
    """An experiment's name: that of its box in the map or, for what runs on this computer, that of its command."""
    if key in known:
        return known[key].label
    labels = {text["label"] for command, text in descriptions.load().items() if "label" in text and command.rpartition(":")[2] in (key, f"{key}.sh")}
    names = {re.sub(r": (relatório|treinar)$", "", label) for label in labels}  # a study has one command that trains and one that reports
    if len(names) != 1:
        raise ValueError(f"\"{key}\" precisa de um só nome em descriptions.toml, e tem {len(names)}: {sorted(names)}. Corrija o campo \"label\" dos comandos dele.")
    return names.pop()
