"""Whether the trainings of the preliminary study used the stopping threshold of today.

A training may stop early only after its error is this much below that of a network that always answers the mean
(`training.early_stop_min_skill`). The calibration (06_meeting01_stopping_calibration.py) chooses the value and the author writes it
in the profiles. Every training uses it, so a new value makes the trainings of before obsolete, and nothing else compared the two:
parameter_decisions compares the window alone.

Each training's split manifest (one per fold, in git) records the value it ran with. This file compares it with the profile of the
main comparison.
"""
import functools
import json

import campaigns  # noqa: F401  (it puts parameter_decisions on the path)
from catalogue import NN
from parameter_decisions import DecisionError

PROFILE = "src/experiments/meeting01/profiles/meeting01-loso.json"
KEY = "early_stop_min_skill"
CHANGED = "O critério de parada mudou."  # how the sentence of old_threshold begins


@functools.lru_cache(maxsize=None)
def _recorded(path, _changed):
    """The threshold in the "training" block of a profile or of a manifest's configuration."""
    data = json.loads(path.read_text(encoding="utf-8"))
    training = data.get("config", data).get("training", {})
    if KEY not in training:
        raise DecisionError(f"{path} does not record training.{KEY}, so nothing says whether its trainings used the threshold of today. "
                         "Run that fold again with the program of today.")
    return float(f"{training[KEY]:.6g}")  # the program records single precision: 0.1 comes out as 0.10000000149


def _read(path):
    return _recorded(path, path.stat().st_mtime_ns)


def _used(folder):
    """{threshold} of the trainings in a results folder; empty when nothing was trained there."""
    return {_read(p) for p in folder.rglob("*_split_manifest.json")}


def old_threshold(campaign, known, nn=NN):
    """Why the results of an experiment of the preliminary study need another run, or "".

    An experiment that trains nothing and reads the trainings of others (`needs`) is obsolete when theirs are."""
    if campaign.track != "preliminar" or not campaign.results:
        return ""
    today = _read(nn / PROFILE)
    used = set().union(*(_used(nn / c.results) for c in (campaign, *(known[k] for k in campaign.needs)) if c.results))
    old = sorted(used - {today})
    if not old:
        return ""
    def said(v):
        return f"{v:g}".replace(".", ",")
    return f"{CHANGED} Hoje ele é {said(today)}, e os treinos deste experimento usaram {' e '.join(map(said, old))}."
