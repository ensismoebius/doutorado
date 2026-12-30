"""How far a running task is, and when it should end.

Two sources, the better one first:

    counted   the task's own output says how many parts it finished, and when (grid_remote.progress). The parts still missing are
              expected to take as long, on average, as those already done in this run
    timed     the output says nothing yet, and tasks that differ only in the fold or in the repetition have ended: the middle
              of their times

Without either there is no forecast, and the window says so: a time taken from a different kind of task would be a guess
(with 1024 samples, a window test takes many times what it takes with 64).
"""
from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass

import grid

TWIN = re.compile(r"(dobra|fold|rep)\d+")
# On the 30 window tests of 2026-12-28 a forecast made with 3 of 30 parts done missed the whole time by up to 89%, and by up to 49% with 8.
EARLY = 0.3


@dataclass(frozen=True)
class Forecast:
    """share: the part already done, 0 to 1. left: seconds to the end, 0 when it is already past the forecast. why: where it comes from."""

    share: float
    left: float
    why: str


def alike(name):
    """The name of a task without its fold and its repetition."""
    return TWIN.sub(r"\1", name)


def of(name, tasks):
    """The Forecast of a running task among the tasks of its experiment; None when there is nothing to base it on."""
    task = tasks[name]
    if task["state"] != "RUNNING" or not task.get("elapsed"):
        return None
    elapsed, parts = grid.seconds(task["elapsed"]), task.get("parts")
    if parts and 0 < parts["done"] <= parts["total"]:
        here = parts["done"] - parts["restored"]  # the others were done before a stop, and took none of this run's time
        if here > 0 and parts["seconds"] > 0:
            left = parts["seconds"] / here * (parts["total"] - parts["done"]) - (elapsed - parts["seconds"])
            return Forecast(parts["done"] / parts["total"], max(0.0, left),
                            f"Esta tarefa já completou {parts['done']} de {parts['total']} {parts['word']}. A previsão foi calculada pelo ritmo desta tarefa.")
    took = [grid.seconds(t["elapsed"]) for n, t in tasks.items() if t["state"] == "COMPLETED" and t.get("elapsed") and alike(n) == alike(name)]
    if took and statistics.median(took) > 0:
        middle = statistics.median(took)
        return Forecast(min(0.99, elapsed / middle), max(0.0, middle - elapsed),
                        ("A previsão foi calculada pelo tempo de 1 tarefa parecida que já terminou." if len(took) == 1 else
                         f"A previsão foi calculada pelo tempo de {len(took)} tarefas parecidas que já terminaram.") + " Só a dobra ou a repetição é diferente.")
    return None


def clock(moment, now):
    """A moment as "14:05", with the day when it is not today's."""
    at, today = time.localtime(moment), time.localtime(now)
    return time.strftime("%H:%M" if at[:3] == today[:3] else "%d/%m às %H:%M", at)


def in_words(found, now):
    """The text on the bar: "47%, fim por volta de 02:10"; "talvez" while too little is done for a firm one."""
    share = f"{int(100 * found.share)}%"
    if found.left <= 0:
        return f"{share}, quase no fim"
    return f"{share}, {'talvez' if found.share < EARLY else 'fim'} por volta de {clock(now + found.left, now)}"


def end_of_all(tasks, now):
    """When the running tasks of an experiment end, in few words, for the line of the bar; "" when none runs. whole says it in full."""
    found = [of(n, tasks) for n, t in tasks.items() if t["state"] == "RUNNING"]
    known = [f for f in found if f]
    if not known:
        return "fim: ainda sem previsão" if found else ""
    longest = max(known, key=lambda f: f.left)
    which = "" if len(known) == len(found) else f" de {len(known)} das {len(found)} rodando"
    return f"fim{which}: {'talvez ' if longest.share < EARLY else ''}{clock(now + longest.left, now)}"


def whole(tasks, now):
    """One sentence about all the running tasks of an experiment; "" when none runs."""
    running = [n for n, t in tasks.items() if t["state"] == "RUNNING"]
    if not running:
        return ""
    found = [of(n, tasks) for n in running]
    known = [f for f in found if f]
    queued = sum(t["state"] in ("PENDING", "WAITING") for t in tasks.values())
    if not known:
        return "Ainda não dá para prever quando as tarefas que estão rodando vão terminar."
    longest = max(known, key=lambda f: f.left)
    last = clock(now + longest.left, now) + (", mas isso ainda pode mudar bastante" if longest.share < EARLY else "")
    said = f"A última das tarefas que estão rodando deve terminar por volta de {last}."
    if len(known) < len(running):
        said = f"{len(known)} das {len(running)} tarefas que estão rodando já {'têm previsão, e a última delas' if len(known) > 1 else 'tem previsão e'} deve terminar por volta de {last}."
    return said + (f" Essa previsão não inclui {'a tarefa que ainda espera' if queued == 1 else f'as {queued} tarefas que ainda esperam'} vaga." if queued else "")
