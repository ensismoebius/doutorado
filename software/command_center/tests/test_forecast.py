"""How far a running task is and when it ends: the counting on the grid, and the arithmetic of the window."""
import time

import pytest

import forecast
import grid_remote

BEGAN = "2026-12-28T00:00:00"
DONES = {"pattern": r"\sDONE\s", "total": 30, "word": "treinos"}


def running(elapsed, **parts):
    """A running task; parts as grid_remote.progress gives them."""
    said = {"state": "RUNNING", "elapsed": elapsed}
    return {**said, "parts": {"restored": 0, "word": "partes", **parts}} if parts else said


def ended(elapsed):
    """A finished task."""
    return {"state": "COMPLETED", "elapsed": elapsed}


def test_the_job_counts_its_own_parts(tmp_path):
    out = tmp_path / "1.out"
    out.write_text("[thesis-grid] start x\n[progress] 2026-12-28 00:10:00 1/5 restored\n[progress] 2026-12-28 00:30:00 2/5\n[progress] 2026-12-28 00:4")
    assert grid_remote.progress([str(out)], BEGAN) == {"done": 2, "total": 5, "restored": 1, "seconds": 1800, "word": "partes"}


def test_a_program_without_the_line_has_its_messages_counted(tmp_path):
    out = tmp_path / "1.out"
    out.write_text("2026-12-28 00:01:00 INFO:  run 1/0  START  ann\n2026-12-28 00:04:00 INFO:  run 1/0  DONE   ann  19 epochs\n"
                   "2026-12-28 00:06:00 INFO:  run 1/0  DONE   snn\nnot a message DONE here\n")
    assert grid_remote.progress([str(out)], BEGAN, DONES) == {"done": 2, "total": 30, "restored": 0, "seconds": 360, "word": "treinos"}
    assert grid_remote.progress([str(out)], BEGAN) is None  # nobody said how to count it
    assert grid_remote.progress([], BEGAN, DONES) is None and grid_remote.progress([str(out)], "Unknown", DONES) is None


@pytest.mark.parametrize("task, share, left", [
    (running("30:00", done=15, total=30, seconds=1500), 0.5, 1500 - 300),  # 100 s each, 5 minutes already spent on the 16th
    (running("30:00", done=3, total=5, restored=2, seconds=1200), 0.6, 2 * 1200 - 600),  # only one part was done in this run
    (running("1:30:00", done=29, total=30, seconds=2900), 29 / 30, 0),  # late: never a time in the past
])
def test_the_rhythm_of_the_task_itself(task, share, left):
    found = forecast.of("a_dobra1", {"a_dobra1": task})
    assert (found.share, found.left) == (pytest.approx(share), pytest.approx(left))


def test_before_the_first_part_only_equal_tasks_serve():
    tasks = {"M1024_fsdd_dobra2": running("10:00"), "M1024_fsdd_dobra3": ended("40:00"), "M1024_fsdd_dobra4": ended("50:00"),
             "M1024_fsdd_dobra5": ended("1:00:00"), "M512_fsdd_dobra2": ended("10:00")}
    found = forecast.of("M1024_fsdd_dobra2", tasks)
    assert (found.share, found.left) == (pytest.approx(0.2), 2400) and "3 tarefas parecidas" in found.why
    assert forecast.of("M64_fsdd_dobra2", {**tasks, "M64_fsdd_dobra2": running("1:00")}) is None  # other lengths say nothing
    assert forecast.alike("pfn_t32_voice_dep.rep0") == forecast.alike("pfn_t32_voice_dep.rep2") != forecast.alike("pfn_t8_voice_dep.rep0")


def test_more_parts_than_the_total_is_no_forecast():
    assert forecast.of("a", {"a": running("30:00", done=31, total=30, seconds=1500)}) is None


def test_the_words():
    now = time.mktime((2026, 12, 28, 23, 0, 0, 0, 0, -1))
    assert forecast.in_words(forecast.Forecast(0.479, 1800, ""), now) == "47%, fim por volta de 23:30"
    assert forecast.in_words(forecast.Forecast(0.5, 7200, ""), now) == "50%, fim por volta de 29/12 às 01:00"
    assert forecast.in_words(forecast.Forecast(0.2, 1800, ""), now) == "20%, talvez por volta de 23:30"
    assert "quase no fim" in forecast.in_words(forecast.Forecast(0.99, 0, ""), now)
    tasks = {"a": running("30:00", done=15, total=30, seconds=1800), "b": running("5:00"), "c": {"state": "PENDING"}}
    assert forecast.whole(tasks, now).startswith("1 das 2 tarefas que estão rodando já tem previsão e deve terminar por volta de 23:30.")
    assert forecast.end_of_all(tasks, now) == "fim de 1 das 2 rodando: 23:30" and forecast.end_of_all({"b": running("5:00")}, now) == "fim: ainda sem previsão"
    assert forecast.end_of_all({"a": running("30:00", done=3, total=30, seconds=600)}, now) == "fim: talvez 29/12 às 00:10"
    assert "ainda pode mudar" in forecast.whole({"a": running("30:00", done=3, total=30, seconds=1800)}, now)
    assert forecast.whole({"c": {"state": "PENDING"}}, now) == ""
