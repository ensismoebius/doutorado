#!/usr/bin/env python3
"""11_meeting01_window_join.py -- joins the repetitions of one fold that ran as separate jobs.

Why. A fold of the window-length test is 5 repetitions, one after the other. At 1024 samples that is
more than a day, so 11_meeting01_window_gridunesp.sbatch gives each repetition a job of its own
(`meeting01 --repeat k`). The next steps read the files of a whole fold; this writes them:

    results/meeting01_window_parts/<fold>/run1/<fold>_*   one folder per repetition, whole or absent
                                   ...   /run5/<fold>_*
    results/meeting01_window/<fold>_*                     what one job doing all 5 would have left

What it does with each file:
    already named after its repetition (_run<k>_)     copied
    the same in every repetition (split, windows)     checked byte by byte, copied once
    rows (_comparative_metrics, _per_window_errors)   put one after the other, in the order of k
    _events.jsonl                                     the same, with one opening and one closing
    _publication_table.csv                            the means, computed again from the values in the event log

It refuses parts that do not belong together: a repetition missing or out of place, another version
of the program, another configuration, other windows. _comparative_metrics.csv goes last, because it
is the mark of a finished fold. Joining twice writes the same bytes, so two jobs may do it at once.

Usage, from software/nn: 11_meeting01_window_join.py <fold> [--if-complete]
                         11_meeting01_window_join.py --self-test
    <fold>          for example meeting01_window1024_fsdd_fold2
    --if-complete   while a repetition is missing, say so and exit 3 (the jobs use it)

Runs on the cluster's own python3 (3.6): only the standard library.
"""
import argparse
import csv
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile

PARTS = "results/meeting01_window_parts"
JOINED = "results/meeting01_window"
MARK = "_comparative_metrics.csv"  # written last: a fold with it is finished
ROWS = {MARK: "run", "_per_window_errors.csv": "run_id"}  # the column that says the repetition
SAME = ("_split_manifest.json", "_summary.json",
        *("_target_{}_windows{}".format(part, end) for part in ("train", "val", "test") for end in (".npy", "_meta.csv")))
EVENTS, TABLE = "_events.jsonl", "_publication_table.csv"
MISSING = 3


class JoinError(RuntimeError):
    """The parts are not the repetitions of one fold."""


def repeats_of(part, fold):
    """How many repetitions the profile of this part asks for."""
    manifest = json.loads((part / (fold + SAME[0])).read_text(encoding="utf-8"))
    return manifest["config"]["experiment"]["repeats"]


def rows_of(path, column, run):
    """(header, lines) of one part's table; every line must be of repetition `run`."""
    header, *lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    at = header.rstrip("\n").split(",").index(column)
    if not lines or any(line.split(",")[at] != str(run) for line in lines):
        raise JoinError("{} should hold the rows of repetition {} and only those".format(path, run))
    return header, lines


def joined_events(parts, fold):
    """The parts' event logs as one: one session_begin and fold_begin, everything between, one fold_end and session_end."""
    logs = [[(json.loads(line), line) for line in (p / (fold + EVENTS)).read_text(encoding="utf-8").splitlines(keepends=True)]
            for p in parts]
    for part, log in zip(parts, logs):
        order = [e["type"] for e, _ in (*log[:2], *log[-2:])]
        if order != ["session_begin", "fold_begin", "fold_end", "session_end"]:
            raise JoinError("{}: its events do not begin and end as a finished run's".format(part))
        for key in ("git_commit", "config_hash"):
            if log[0][0][key] != logs[0][0][0][key]:
                raise JoinError("{} has {} {}, and {} has {}: the repetitions of a fold must come from one program and one "
                                "configuration".format(part, key, log[0][0][key], parts[0], logs[0][0][0][key]))

    def total(place, key):
        return json.dumps(dict(logs[0 if place >= 0 else -1][place][0], **{key: sum(log[place][0][key] for log in logs)}),
                          sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    return [total(0, "total_outer_runs"), logs[0][1][1], *(line for log in logs for _, line in log[2:-2]),
            total(-2, "pw_rows"), total(-1, "n_rows")]


def single(x):
    """x in the 32 bits the program computes with."""
    return struct.unpack("f", struct.pack("f", x))[0]


def table_of(header, lines, events):
    """The publication table as write_publication_table (Meeting01Output.cpp) writes it, digit by digit.

    The table prints means of the exact values, and the rows hold only 6 decimals. The event log has the exact
    ones: one config_end for each row, in the same order (checked against what the row prints).
    """
    names = ("mse", "mae", "r2", "f1", "spike_rate", "arith_energy_nj", "train_ms")
    exact = [e for e in map(json.loads, events) if e["type"] == "config_end"]
    rows = list(csv.DictReader([header, *lines]))
    if len(exact) != len(rows):
        raise JoinError("{} rows but {} finished trainings in the event logs".format(len(rows), len(exact)))
    groups = {}
    for row, event in zip(rows, exact):
        values = {n: float("nan") if event["metrics"][n] is None else event["metrics"][n] for n in names}
        if event["model"] != row["model"] or any("{:.6f}".format(values[n]) != row[n].replace("-nan", "nan") for n in names):
            raise JoinError("the event logs and the rows disagree about {} of repetition {}".format(row["model"], row["run"]))
        groups.setdefault("|".join(row[k] for k in ("model", "encoding", "architecture", "layers")), []).append(dict(row, **values))
    out = ["Model,Codificacao,Camadas,MSE,MAE,R2,F1,SpikeRate,EnergiaAritNj,TempoTreinoMs\n"]
    for _, rows in sorted(groups.items()):
        means = []
        for n in names:
            total = 0.0
            for r in rows:
                total = single(total + r[n])
            means.append(single(total / len(rows)))
        out.append(",".join([rows[0]["model"], rows[0]["encoding"], rows[0]["layers"], *("{:g}".format(m) for m in means)]) + "\n")
    return out


def join(root, fold, if_complete=False):
    """Write the joined fold; returns what was done, in one line, or None when a repetition is missing."""
    source, out = root / PARTS / fold, root / JOINED
    if (out / (fold + MARK)).exists():
        return "{} was already joined".format(fold)
    found = {int(m[1]): p for p in source.glob("run*") for m in [re.match(r"run(\d+)$", p.name)] if m}
    if not found:
        raise JoinError("no repetition in {}".format(source))
    wanted = range(1, repeats_of(found[min(found)], fold) + 1)
    missing = [k for k in wanted if k not in found]
    if missing and if_complete:
        print("{}: still waiting for repetition {}".format(fold, ", ".join(map(str, missing))))
        return None
    if missing or len(found) != len(wanted):
        raise JoinError("{} has repetitions {}, expected {}".format(source, sorted(found), list(wanted)))
    parts = [found[k] for k in wanted]

    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix=".joining-", dir=str(out)))
    try:
        for run, part in zip(wanted, parts):
            for path in part.iterdir():
                if re.search(r"_run{}_".format(run), path.name) and path.name.startswith(fold):
                    shutil.copy2(str(path), str(work / path.name))
                elif path.name not in {fold + end for end in (*ROWS, *SAME, EVENTS, TABLE)}:
                    raise JoinError("{}: a file this script does not know how to join".format(path))
        for end in SAME:
            first = (parts[0] / (fold + end)).read_bytes()
            for part in parts[1:]:
                if (part / (fold + end)).read_bytes() != first:
                    raise JoinError("{} differs between {} and {}: the repetitions did not use the same data and "
                                    "configuration".format(fold + end, parts[0], part))
            (work / (fold + end)).write_bytes(first)
        tables = {}
        for end, column in ROWS.items():
            read = [rows_of(part / (fold + end), column, run) for run, part in zip(wanted, parts)]
            if len({header for header, _ in read}) != 1:
                raise JoinError("{}: the parts have different columns".format(fold + end))
            tables[end] = (read[0][0], [line for _, lines in read for line in lines])
            (work / (fold + end)).write_text("".join([tables[end][0], *tables[end][1]]), encoding="utf-8")
        events = joined_events(parts, fold)
        (work / (fold + EVENTS)).write_text("".join(events), encoding="utf-8")
        (work / (fold + TABLE)).write_text("".join(table_of(*tables[MARK], events)), encoding="utf-8")
        for path in sorted(work.iterdir(), key=lambda p: p.name == fold + MARK):  # the mark last
            os.replace(str(path), str(out / path.name))
    finally:
        shutil.rmtree(str(work))
    return "{}: {} repetitions joined in {}".format(fold, len(parts), out)


def self_test():
    """Join made-up parts, then break them in each way the script must refuse."""
    fold, repeats = "meeting01_window1024_fsdd_fold2", 3

    def write(root, run, **change):
        part = root / PARTS / fold / "run{}".format(run)
        part.mkdir(parents=True)
        row = change.get("row", run)
        names = ("mse", "mae", "r2", "f1", "spike_rate", "arith_energy_nj", "train_ms")
        snn, ann = [run / 10, 1, 1, 1, 0.5, 1, 1], [0.5, 1, 1, 1, None, 1, 1]
        ends = [{"type": "config_end", "model": m, "metrics": dict(zip(names, v))} for m, v in (("snn-ae", snn), ("ann-ae", ann))]
        ends[0]["metrics"]["mse"] += change.get("off", 0)
        lines = ["{},direct,{},2,{},{}\n".format(m, a, row, ",".join("nan" if x is None else "{:.6f}".format(x) for x in v))
                 for m, a, v in (("snn-ae", "dense", snn), ("ann-ae", "ann", ann))]
        files = {MARK: "model,encoding,architecture,layers,run," + ",".join(names) + "\n" + "".join(lines),
                 "_per_window_errors.csv": "model,run_id,mse\nsnn-ae,{0},1\nann-ae,{0},2\n".format(row),
                 "_direct_run{}_model_selection_manifest.json".format(run): "{}",
                 TABLE: "", EVENTS: "".join(json.dumps(e) + "\n" for e in (
                     {"type": "session_begin", "git_commit": change.get("commit", "a"), "config_hash": 1, "total_outer_runs": 48},
                     {"type": "fold_begin"}, {"type": "epoch", "run": run}, *ends, {"type": "fold_end", "pw_rows": 2}, {"type": "session_end", "n_rows": 2}))}
        files.update({end: change.get("same", "x") for end in SAME})
        files["_split_manifest.json"] = json.dumps({"config": {"experiment": {"repeats": repeats}}})
        files.update(change.get("more", {}))
        for end, text in files.items():
            (part / (fold + end)).write_text(text, encoding="utf-8")

    def attempt(*changes, **options):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for run, change in enumerate(changes, 1):
                if change is not None:
                    write(root, run, **change)
            try:
                said = join(root, fold, **options)
            except JoinError as error:
                assert not list((root / JOINED).glob("*")) if (root / JOINED).exists() else True, "a refusal left files"
                return str(error), {}
            out = root / JOINED
            again = join(root, fold) if said else ""
            assert not said or "already" in again
            return said, {p.name[len(fold):]: p.read_text(encoding="utf-8") for p in out.glob("*")} if out.exists() else {}

    said, files = attempt({}, {}, {})
    assert "3 repetitions joined" in said and len(files) == 5 + len(SAME) + 2, files.keys()
    assert [line.split(",")[4] for line in files[MARK].splitlines()[1:]] == ["1", "1", "2", "2", "3", "3"]
    assert files[TABLE].splitlines()[1:] == ["ann-ae,direct,2,0.5,1,1,1,nan,1,1", "snn-ae,direct,2,0.2,1,1,1,0.5,1,1"], files[TABLE]
    events = [json.loads(line) for line in files[EVENTS].splitlines()]
    assert [e["type"] for e in events] == ["session_begin", "fold_begin", *["epoch", "config_end", "config_end"] * 3, "fold_end", "session_end"]
    assert (events[0]["total_outer_runs"], events[-2]["pw_rows"], events[-1]["n_rows"]) == (144, 6, 6)
    assert attempt({}, None, {}, if_complete=True) == (None, {})
    for changes, word in ((({}, None, {}), "expected"), (({}, {}, {}, {}), "expected"), (({}, {"commit": "b"}, {}), "git_commit"),
                          (({}, {"same": "y"}, {}), "differs"), (({}, {"row": 3}, {}), "only those"),
                          (({}, {"off": 0.01}, {}), "disagree"),
                          (({}, {}, {"more": {"_new_kind.txt": ""}}), "does not know")):
        said, files = attempt(*changes)
        assert word in said and not files, (word, said)
    print("self-test OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fold", nargs="?")
    parser.add_argument("--if-complete", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    options = parser.parse_args()
    if options.self_test:
        self_test()
        sys.exit()
    if not options.fold:
        parser.error("say which fold, for example meeting01_window1024_fsdd_fold2")
    try:
        done = join(pathlib.Path.cwd(), options.fold, options.if_complete)
    except (JoinError, OSError, ValueError, KeyError) as error:
        sys.exit("REFUSED: {}: {}".format(type(error).__name__, error))
    if done is None:
        sys.exit(MISSING)
    print(done)
