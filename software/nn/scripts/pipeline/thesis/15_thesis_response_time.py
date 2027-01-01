#!/usr/bin/env python3
"""15_thesis_response_time.py -- does one authentication take at most 2 seconds on a Raspberry Pi 3?

The problem. The models have to run on a Raspberry Pi 3 Model B or B+ and answer within 2 s, from the
end of the recording to the decision (author's requirement, 2026-12-26). A configuration that takes
longer cannot be used, whatever its score. A count of operations does not settle it, so the time is
measured on the device.

What is timed. The program thesis_response_time runs the code of the experiments, one attempt at a
time, on synthetic signals as long as a recording (no volunteer's data leaves this computer):

    signal -> feature vector (every candidate) -> network (every size of the grid) -> cosine

What an attempt costs is the sum of its stages. Every source is timed as it runs: the voice, the EEG,
the early fusion (one extractor on the two signals joined) and the late fusion (the extractor on each
signal). The deeper autoencoders were ranked on the voice and on the EEG only; their fusion costs both. The largest time of the repetitions is used, not the median:
the limit holds for every attempt. One processor core is used.

Nobody connects to the device during a measurement: a connection takes processor time, and the largest time would
be that of the interruption. The program says how far it is through the connection that started it, and this script
writes that to PROGRESS, which the command centre reads.

Steps:
  build    compile the program for the device in a Debian container (docker; the compile flags are
           those of the max-performance build, with the device's processor in place of this one)
  measure  copy it with its profiles over ssh, run it, bring the tables back
  report   (always last) add the stages, compare with the limit, and write the table of the thesis

Usage, from software/nn (the address, user and password are in the settings of the command centre, raspberry_pi.py):
    ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --build --measure      # everything
    ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --measure --missing    # what is not measured yet
    ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py                        # report again
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import raspberry_pi  # noqa: E402  (beside this file)

NN = pathlib.Path(__file__).resolve().parents[3]
BUILD = NN / "out/build/max-performance"
CROSS = NN / "out/build/raspberry-pi3"
PROGRAM = CROSS / "thesis_response_time"
PROGRESS = CROSS / "progress.json"  # what is being measured now
OUT = NN / "results/thesis/response_time"
PROFILES = NN / "src/experiments/thesis/profiles"
TABLES = NN.parents[1] / "documentation/00-thesis/monography/tables"
sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
LIMIT_MS = _PARAMS.get("report.response_time.limit_ms")
REPEATS = _PARAMS.get("report.response_time.repeats")
IMAGE = "nn-raspberry-pi3-build"
PROCESSOR = "cortex-a53"
# The compiler and the libraries of the device's own system (Raspberry Pi OS, Debian 13).
DOCKERFILE = """FROM debian:trixie
RUN dpkg --add-architecture arm64 && apt-get update && apt-get install -y --no-install-recommends \\
    make crossbuild-essential-arm64 libeigen3-dev libopenblas-dev:arm64 libsqlite3-dev:arm64 zlib1g-dev:arm64 \\
    libfftw3-dev:arm64
"""
BASES = {"coretto2017": "coretto", "biomex2021": "biomex"}  # the name in base_facts.csv and in the tables
VOICE_HZ, EEG_HZ = 44100, 1024  # both bases are stored at these rates (ThesisDataset.cpp refuses others)
SOURCES = ("voice", "eegpron", "earlypron", "latepron")
# (name of the table, base, profile, the table whose vector size its networks read, when only networks are timed)
RUNS = tuple(
    run for base, short, folder, prefix in (("coretto2017", "coretto", "perfold", "pf01"), ("biomex2021", "biomex", "pfbiomex", "pfbx01"))
    for run in (
        *((f"{short}_{s}_autoencoders", base, f"pfae/{'pfae' if short == 'coretto' else 'pfbxae'}_{s}_dep", None) for s in ("voice", "eegpron")),
        *((f"{short}_{s}", base, f"{folder}/{prefix}_dsnn_{s}_dep", None) for s in SOURCES),
        (f"{short}_dsnn_t32", base, f"pfneuron/{'pfn' if short == 'coretto' else 'pfbxn'}_t32_latepron_dep", f"{short}_latepron"),
        (f"{short}_ann", base, f"{folder}/{prefix}_ann_latepron_dep", f"{short}_latepron"),
        # The deepest networks of the shortcut test: they compete in the pool of each fold (20_), on one signal only.
        *((f"{short}_{net}_b8", base, f"pfskip/{'pfskip' if short == 'coretto' else 'pfbxskip'}_{net}_voice_dep_b8_skip", f"{short}_voice")
          for net in ("dsnn", "ann"))))


def fail(message):
    sys.exit(f"[response-time] ERROR: {message}")


def call(command, **kw):
    done = subprocess.run(command, text=True, capture_output=True, check=False, **kw)
    if done.returncode:
        fail(f"{shlex.join(map(str, command))[:300]}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    return done.stdout


# ── build ─────────────────────────────────────────────────────────────────────────────────────


def cross_commands():
    """(object file, command) for every source the program can need, and the program's own."""
    path = BUILD / "compile_commands.json"
    if not path.is_file():
        fail(f"{path} is missing: configure the max-performance build first (cmake --preset=max-performance).")
    wanted = ("src/core/", "src/experiments/meeting01/lib/", "src/experiments/thesis/lib/",
              "src/experiments/thesis/tools/thesis_response_time.cpp", "_deps/world-src/", "_deps/cnpy-src/")
    commands = {}
    for entry in json.loads(path.read_text(encoding="utf-8")):
        source = entry["file"]
        if not any(w in source for w in wanted) or "/tests/" in source or "/benchmarks/" in source:
            continue
        out = f"{len(commands):03d}_{pathlib.Path(source).stem}.o"
        words, kept, skip = shlex.split(entry["command"])[1:], [], False
        for word, following in zip(words, words[1:] + [""], strict=True):
            if skip:
                skip = False
            elif word in ("-o", "-c", "-include") and (word != "-include" or "cmake_pch" in following):
                skip = True
            elif not word.startswith(("-march=", "-flto", "-fno-fat-lto", "-Winvalid-pch")):
                kept.append(word)
        # A section per function: the linker drops what the program does not reach (the readers of the
        # bases), and with it the need for their libraries.
        commands.setdefault(source, (out, ["aarch64-linux-gnu-g++" if source.endswith(".cpp") else "aarch64-linux-gnu-gcc",
                                           *kept, f"-mcpu={PROCESSOR}", "-ffunction-sections", "-fdata-sections", "-w", "-Wno-psabi",
                                           "-o", str(CROSS / "obj" / out), "-c", source]))
    if not any(s.endswith("tools/thesis_response_time.cpp") for s in commands):
        fail("the max-performance build does not know thesis_response_time: configure it again.")
    return commands


def build(jobs):
    CROSS.joinpath("obj").mkdir(parents=True, exist_ok=True)
    call(["docker", "build", "--network", "host", "-t", IMAGE, "-"], input=DOCKERFILE)
    commands = cross_commands()
    program = next(o for s, (o, _) in commands.items() if s.endswith("tools/thesis_response_time.cpp"))
    library = [o for o, _ in commands.values() if o != program]
    lines = ["all: thesis_response_time", ""]
    for source, (out, command) in commands.items():
        lines += [f"obj/{out}: {source}", "\t@" + shlex.join(command).replace("$", "$$"), ""]
    lines += ["obj/liball.a: " + " ".join(f"obj/{o}" for o in library), "\t@rm -f $@ && aarch64-linux-gnu-ar rcs $@ $^", "",
              f"thesis_response_time: obj/{program} obj/liball.a",
              "\taarch64-linux-gnu-g++ -O3 -fopenmp -Wl,--gc-sections -o $@ $^ "
              "-Wl,-Bstatic -lopenblas -lsqlite3 -lfftw3f -lfftw3 -lz -static-libstdc++ -static-libgcc -Wl,-Bdynamic -lm -ldl -lpthread",
              ""]
    CROSS.joinpath("Makefile").write_text("\n".join(lines), encoding="utf-8")
    print(f"[response-time] compiling {len(commands)} files for {PROCESSOR}", flush=True)
    call(["docker", "run", "--rm", "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{NN}:{NN}", "-w", str(CROSS), IMAGE,
          "nice", "-n", "15", "make", f"-j{jobs}"])


# ── measure ───────────────────────────────────────────────────────────────────────────────────


def recording_of(base):
    """The arguments that describe a recording of the base: its real sizes, from results/thesis/base_facts.csv."""
    with open(NN / "results/thesis/base_facts.csv", encoding="utf-8") as f:
        facts = {r["key"]: r["value"] for r in csv.DictReader(f)}
    k = f"base.{BASES[base]}."
    speakers = facts[k + ("subjects" if base == "coretto2017" else "kept")]
    return (f"--voice {facts[k + 'voice.window.samples']}@{VOICE_HZ} "
            f"--eeg {facts[k + 'eeg.channels']}x{facts[k + 'eeg.channel.samples']}@{EEG_HZ} --speakers {speakers}")


def longest_vector(name):
    """The size of the longest vector the networks of a run read, as the program printed it."""
    with open(OUT / f"{name}.csv", encoding="utf-8") as f:
        return next(r["dims"] for r in csv.DictReader(f) if r["stage"] == "network")


def expected_rows(name):
    """How many rows the table of a run has when it is complete."""
    _, _, profile, sized_by = next(r for r in RUNS if r[0] == name)
    config = json.loads((PROFILES / f"{profile}.json").read_text(encoding="utf-8"))
    selection = config["selection"]
    networks = len(selection.get("hidden_widths", ())) * len(selection.get("residual_blocks", ()))
    return (0 if sized_by else len(selection["extractor_candidates"])) + networks + 1


def states():
    """{run: "done", "old" (measured with another program or another list of candidates) or "missing"}."""
    path = OUT / "device.json"
    known = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
    current = hashlib.sha256(PROGRAM.read_bytes()).hexdigest() if PROGRAM.is_file() else None
    found = {}
    for name, *_ in RUNS:
        table_there = (OUT / f"{name}.csv").is_file() and name in known
        fresh = table_there and len(table(name)) == expected_rows(name) and current in (None, known[name]["program_sha256"])
        found[name] = "done" if fresh else "old" if table_there else "missing"
    return found


def progress():
    """What is being measured now: {"run", "rows", "of", "runs", "started"}, or None when nothing is."""
    if not PROGRESS.is_file():
        return None
    now = json.loads(PROGRESS.read_text(encoding="utf-8"))
    try:
        os.kill(now["pid"], 0)
    except ProcessLookupError:  # it ended without saying so
        return None
    return now


def measure(device, names):
    """Copy the program and the profiles, run them one after the other, and bring each table back as it ends."""
    if not PROGRAM.is_file():
        fail(f"{PROGRAM} is missing: add --build.")
    if progress():
        fail("another measurement is running; two at once would disturb each other.")
    runs = [r for r in RUNS if r[0] in names]
    pi = raspberry_pi.Pi(device)
    model = pi.state()["model"]
    if "Raspberry Pi 3 Model B" not in model:
        fail(f"{pi.address} is a \"{model}\"; the limit is stated for a Raspberry Pi 3 Model B or B+.")
    folder = "thesis_response_time"
    # A measurement that was stopped may have left its program running there, and it would disturb this one. The system
    # keeps the first 15 letters of a program's name.
    pi.run(f"pkill -x {PROGRAM.name[:15]}; mkdir -p {folder}")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("[response-time] stopped"))  # so that "finally" below runs
    pi.send([PROGRAM, *(PROFILES / f"{r[2]}.json" for r in runs)], folder)
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(PROGRAM.read_bytes()).hexdigest()
    now = {"pid": os.getpid(), "runs": [r[0] for r in runs], "started": time.time()}
    path = OUT / "device.json"
    try:
        for name, base, profile, sized_by in runs:
            dims = f" --dims {longest_vector(sized_by)}" if sized_by else ""
            before = pi.state()

            def follow(line, name=name):
                counted = re.fullmatch(r"(\d+) (\d+)", line.rpartition("\r")[2])
                if counted:
                    replace_json(PROGRESS, {**now, "run": name, "rows": int(counted[1]), "of": int(counted[2])})

            replace_json(PROGRESS, {**now, "run": name, "rows": 0, "of": expected_rows(name)})
            pi.follow(f"cd {folder} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./thesis_response_time "
                      f"--config {pathlib.Path(profile).name}.json {recording_of(base)} --repeats {REPEATS}{dims} --out {name}.csv", follow)
            pi.fetch(f"{folder}/{name}.csv", OUT / f"{name}.csv")
            after = pi.state()
            known = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
            known[name] = {"program_sha256": sha, "date": datetime.date.today().isoformat(),
                           **{w: {k: v for k, v in state.items() if k != "model"} for w, state in (("before", before), ("after", after))}}
            replace_json(path, {"model": model, "cores_used": 1, "repeats": REPEATS, "runs": known})
            warning = "  WARNING: slowed down by the power supply or by heat" if any(raspberry_pi.slowed(s["throttled"]) for s in (before, after)) else ""
            print(f"[response-time] {name}: {len(table(name))} times, {after['temperature']}{warning}", flush=True)
    finally:
        PROGRESS.unlink(missing_ok=True)


def replace_json(path, value):
    """Replace a file in one step: the command centre, which reads it during a measurement, never finds half of it."""
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


# ── report ────────────────────────────────────────────────────────────────────────────────────


def table(name):
    path = OUT / f"{name}.csv"
    if not path.is_file():
        fail(f"{path} is missing: measure on the device first (--device).")
    with open(path, encoding="utf-8") as f:
        return [{**r, "max_ms": float(r["max_ms"]), "median_ms": float(r["median_ms"])} for r in csv.DictReader(f)]


def kind_of(row):
    """handcrafted, pca, or the autoencoder with its number of encoder layers."""
    kind = row["description"].split()[0]
    return f"{kind} {row['description'].count('linear:')} layers" if kind.endswith("-ae") else kind


def up(ms):
    """Rounded up to 0.1 ms: a printed time is never below the measured one, and the printed stages add up to the printed sum."""
    return math.ceil(ms * 10 - 1e-9) / 10


BASE_NAMES = {"coretto2017": "Pressel Coretto", "biomex2021": "BIOMEX-DB"}
SOURCE_NAMES = {"voice": "Voz", "eegpron": "EEG", "earlypron": "Fusão precoce", "latepron": "Fusão tardia"}
# The extractors the chapters describe; the deeper autoencoders enter the text with the test that chooses among them.
IN_THE_TEXT = {"hc": "handcrafted", "pca": "pca", "ann": "ann-ae 2 layers", "snn": "snn-ae 2 layers"}


def write_table(result):
    """tables/response_time.csv: the slowest vector of each kind of extractor, the slowest network, and their sum."""
    path = TABLES / "response_time.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["base", "source", *(f"{k}_ms" for k in IN_THE_TEXT), "network_ms", "comparison_ms", "attempt_ms", "percent_of_limit"])
        for base, found in result["bases"].items():
            network, cosine = up(found["network"]["max_ms"]), up(found["cosine"]["max_ms"])
            for source, attempts in found["attempts"].items():
                vectors = [up(attempts[kind]["extractor_ms"]) for kind in IN_THE_TEXT.values()]
                total = max(vectors) + network + cosine
                out.writerow([BASE_NAMES[base], SOURCE_NAMES[source], *(f"{v:.1f}" for v in vectors), f"{network:.1f}", f"{cosine:.1f}",
                              f"{total:.1f}", f"{up(100 * total / LIMIT_MS):.1f}"])
    print(path)


def counted_in_the_tables():
    """How many candidate extractors of each signal and how many networks were measured. Both bases must have the same number.

    The table of the autoencoders holds every one of them, a row each; the other table holds the handcrafted ones, the PCAs and
    some of the same autoencoders. Counting descriptions would be wrong: SNN-AEs that differ in surrogate or reset share one."""
    def described(name, stage):
        return [r["description"] for r in table(name) if r["stage"] == stage]

    def extractors(name):
        others, autoencoders = described(name, "extractor"), described(f"{name}_autoencoders", "extractor")
        unknown = {d for d in others if "-ae " in d} - set(autoencoders)
        if unknown:
            fail(f"{name}_autoencoders does not have {sorted(unknown)}, which {name} has; measure it again.")
        return sum("-ae " not in d for d in others) + len(autoencoders)

    counts = {base: {**{s: extractors(f"{short}_{s}") for s in ("voice", "eegpron")},
                     "networks": sum(len(described(f"{short}_{t}", "network")) for t in ("latepron", "dsnn_t32", "ann", "dsnn_b8", "ann_b8"))}
              for base, short in BASES.items()}
    first, *others = counts.values()
    if any(o != first for o in others):
        fail(f"the bases do not have the same number of extractors or networks: {counts}")
    return first


def report():
    """The slowest attempt of each source and kind of extractor, against the limit."""
    result = {"limit_ms": LIMIT_MS, "bases": {}, "too_slow": []}
    for base, short in BASES.items():
        tables = {name: table(name) for name, b, *_ in RUNS if b == base}
        rows = [r for t in tables.values() for r in t]
        network = max((r for r in rows if r["stage"] == "network"), key=lambda r: r["max_ms"])
        cosine = max((r for r in rows if r["stage"] == "cosine"), key=lambda r: r["max_ms"])
        after = network["max_ms"] + cosine["max_ms"]  # what follows the vector, at its slowest
        extractors = {s: [r for name in (f"{short}_{s}", f"{short}_{s}_autoencoders") for r in tables.get(name, ()) if r["stage"] == "extractor"]
                      for s in SOURCES}
        # Neither fusion was offered the deeper autoencoders: the voice and the EEG together, an upper value for both.
        joined = [{**v, "max_ms": v["max_ms"] + e["max_ms"], "median_ms": v["median_ms"] + e["median_ms"]}
                  for v, e in zip(*(tables[f"{short}_{s}_autoencoders"][:-1] for s in ("voice", "eegpron")), strict=True)
                  if v["description"].count("linear:") > 2]
        if any(v["description"] != e["description"] for v, e in
               zip(*(tables[f"{short}_{s}_autoencoders"][:-1] for s in ("voice", "eegpron")), strict=True)):
            fail(f"the voice and the EEG of {base} list different autoencoders; measure them again.")
        for s in ("earlypron", "latepron"):
            extractors[s] += joined
        found = {"network": network, "cosine": cosine, "attempts": {}}
        print(f"\n{base}: slowest network {network['description']} {network['max_ms']:.1f} ms; comparison {cosine['max_ms']:.3f} ms")
        for source, candidates in extractors.items():
            slowest = {}
            for r in candidates:
                r = {"extractor": r["description"], "extractor_ms": r["max_ms"], "attempt_ms": r["max_ms"] + after, "kind": kind_of(r)}
                slowest[r["kind"]] = max(slowest.get(r["kind"], r), r, key=lambda x: x["attempt_ms"])
                if r["attempt_ms"] > LIMIT_MS:
                    result["too_slow"].append(f"{base}/{source}: {r['extractor']}")
            found["attempts"][source] = slowest
            for kind in sorted(slowest):
                r = slowest[kind]
                print(f"  {source:9} {kind:16} whole attempt {r['attempt_ms']:7.1f} ms (extractor {r['extractor_ms']:.1f}: {r['extractor']})")
        result["bases"][base] = found
    device = json.loads((OUT / "device.json").read_text(encoding="utf-8"))
    missing = {r[0] for r in RUNS} - set(device["runs"])
    if missing:
        fail(f"device.json has no record of {', '.join(sorted(missing))}; measure them (--device).")
    outdated = [name for name, state in states().items() if state == "old"]
    if outdated:
        fail(f"{', '.join(outdated)}: measured with another program or another list of candidates; measure again (--measure --missing).")
    slowed = sorted(n for n, s in device["runs"].items() if any(raspberry_pi.slowed(s[w]["throttled"]) for w in ("before", "after")))
    result["device"] = device["model"]
    result["slowed_down_by_the_power_supply_or_heat"] = slowed
    path = OUT / "response_time.json"
    result["repeats"], result["cores_used"] = device["repeats"], device["cores_used"]
    result["counted"] = counted_in_the_tables()
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_table(result)
    print(f"\nconfigurations over the limit: {len(result['too_slow'])}")
    if slowed:
        print(f"WARNING: the device was slowed down (low voltage or heat) in {len(slowed)} of {len(RUNS)} runs: these times are upper values.")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the response time of the thesis models on a Raspberry Pi 3 and compare it with 2 s.")
    parser.add_argument("--build", action="store_true", help="compile the program for the device first (docker)")
    parser.add_argument("--jobs", type=int, default=2, help="files compiled at the same time (default 2)")
    parser.add_argument("--measure", action="store_true", help="measure on the Raspberry Pi of the settings")
    parser.add_argument("--device", help="<user>@<address> of another Raspberry Pi, reached with this account's ssh key")
    parser.add_argument("--missing", action="store_true", help="measure only the tables that are missing or out of date")
    parser.add_argument("--only", nargs="*", choices=[r[0] for r in RUNS], help="measure only these tables")
    a = parser.parse_args()
    try:
        if a.build:
            build(a.jobs)
        if a.measure or a.device:
            wanted = {n for n, state in states().items() if state != "done"} if a.missing else set(a.only or [r[0] for r in RUNS])
            measure(a.device, wanted)
    except raspberry_pi.PiError as error:
        fail(error)
    if not a.build or a.measure or a.device:
        import derived_manifest as _dm
        _dm.track()
        report()
        _dm.record("response_time", command="cd software/nn && ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py")
