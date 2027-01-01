#!/usr/bin/env python3
"""unit_results.py -- are the results of a thesis experiment complete on this machine, and which program made them?

ONE place used by thesis_build_text_numbers.py (the appendix prints the code revision of each folder) and by the command centre
(an experiment whose tasks ran from two copies of the program on the grid is complete here and incomplete in each copy).

The job script writes results/thesis/<phase>/.done/<unit>.done after it finds every file of the unit; the marker holds the
revision of the program. The unit is a profile, or one repetition of it ("<profile>.rep<k>").

It has no command line: it is imported.
"""
from __future__ import annotations

import json
import pathlib
import re

import thesis_pool_units

# Phases that hold two declared revisions on purpose, (older, newer):
# - perfold / pfbiomex: trained units from nn_v6, scored units from nn_v7;
# - pfskip: 432 non-BIOMEX-voice units from e41ba42f, 108 BIOMEX-DB voice units from de237b25.
SPLIT_REVISIONS = {
    "perfold": ("de237b25/54bae656f6f9", "d66b98a9+dirty/2ab830a229f0"),
    "pfbiomex": ("de237b25/54bae656f6f9", "d66b98a9+dirty/2ab830a229f0"),
    "pfskip": ("e41ba42f/a7a01f1869c9", "de237b25/54bae656f6f9"),
}


class UnitError(RuntimeError):
    """The markers of a folder do not say what they should; the message says which one."""


def _profile(marker: pathlib.Path, profiles: pathlib.Path) -> dict:
    path = profiles / f"{re.sub(r'[.]rep[0-9]+$', '', marker.name.removesuffix('.done'))}.json"
    if not path.is_file():
        raise UnitError(f"{marker}: profile {path} is missing; cannot verify unit revision")
    return json.loads(path.read_text(encoding="utf-8"))


def kind_of(phase: str, profiles: pathlib.Path, marker: pathlib.Path) -> str:
    """What decides the revision of a unit, from its profile and never from its file name alone."""
    profile = _profile(marker, profiles)
    if phase == "pfskip":
        data = profile.get("dataset", {})
        return "biomex_voice" if data.get("source") == "biomex2021" and data.get("modality") == "voice" else "other"
    return thesis_pool_units.classify_profile(phase, profile)


def revisions(run: pathlib.Path, profiles: pathlib.Path | None) -> tuple[str, str | None]:
    """(revision, older revision or None) of a folder; two are accepted only when declared, each in the units it was declared for."""
    markers = sorted((run / ".done").glob("*.done"))
    label_of = {m: (m.read_text(encoding="utf-8").split() or [""])[0] for m in markers}
    labels = set(label_of.values())
    if len(labels) == 1 and labels != {""}:
        return labels.pop(), None
    if run.name not in SPLIT_REVISIONS or profiles is None or len(labels) < 2:
        raise UnitError(f"{run}: expected one code revision in its markers, found {sorted(labels) or 'none'}")
    older, newer = SPLIT_REVISIONS[run.name]
    if not labels <= {older, newer}:
        raise UnitError(f"{run}: expected only the declared revisions {sorted((older, newer))}, found {sorted(labels)}")
    first, second = ("other", "biomex_voice") if run.name == "pfskip" else ("train", "score")
    seen = set()
    for marker, label in label_of.items():
        kind = kind_of(run.name, profiles, marker)
        expected = newer if kind == second else older
        if label != expected:
            raise UnitError(f"{run}: unit {marker.name.removesuffix('.done')} ({kind}) has revision {label}, expected {expected}")
        seen.add(kind)
    if seen != {first, second}:
        raise UnitError(f"{run}: expected both {first} and {second} units for split revisions, found {sorted(seen)}")
    return newer, older


def results_of(marker: pathlib.Path, profiles: pathlib.Path) -> list[pathlib.Path]:
    """The summaries the unit of this marker leaves: one per repetition it ran."""
    experiment = _profile(marker, profiles)["experiment"]
    one = re.search(r"[.]rep([0-9]+)[.]done$", marker.name)
    repetitions = [int(one[1])] if one else range(experiment.get("repeats", 1))
    return [marker.parents[1] / f"e05_{experiment['run_tag']}_rep{k}_summary.json" for k in repetitions]


def missing(markers: list[pathlib.Path], profiles: pathlib.Path) -> list[pathlib.Path]:
    """The files that should be here and are not: a marker, or a result that a marker promises."""
    absent = [m for m in markers if not m.is_file()]
    return absent or [r for m in markers for r in results_of(m, profiles) if not r.is_file()]
