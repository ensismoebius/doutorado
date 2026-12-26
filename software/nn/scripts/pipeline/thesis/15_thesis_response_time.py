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

Steps:
  build    compile the program for the device in a Debian container (docker; the compile flags are
           those of the max-performance build, with the device's processor in place of this one)
  measure  copy it with its profiles over ssh, run it, bring the tables back
  report   (always last) add the stages and compare with the limit

# command-center: label="Medir o tempo de resposta no Raspberry Pi" makes="software/nn/results/thesis/response_time/response_time.json" cost="minutos"

Usage, from software/nn:
    ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --build --device <user>@<address>
    ~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py          # report again
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
BUILD = NN / "out/build/max-performance"
CROSS = NN / "out/build/raspberry-pi3"
PROGRAM = CROSS / "thesis_response_time"
OUT = NN / "results/thesis/response_time"
PROFILES = NN / "src/experiments/thesis/profiles"
LIMIT_MS = 2000.0
REPEATS = 20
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
        (f"{short}_ann", base, f"{folder}/{prefix}_ann_latepron_dep", f"{short}_latepron")))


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


def state_of(remote):
    """Clock, temperature and the power warning of the device (0x0: none)."""
    out = remote("vcgencmd get_throttled; vcgencmd measure_temp; vcgencmd measure_clock arm; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    throttled, temperature, clock, governor = out.split()
    return {"throttled": throttled.split("=")[1], "temperature": temperature.split("=")[1],
            "clock_hz": int(clock.split("=")[1]), "governor": governor}


def longest_vector(name):
    """The size of the longest vector the networks of a run read, as the program printed it."""
    with open(OUT / f"{name}.csv", encoding="utf-8") as f:
        return next(r["dims"] for r in csv.DictReader(f) if r["stage"] == "network")


def measure(device, only):
    if not PROGRAM.is_file():
        fail(f"{PROGRAM} is missing: add --build.")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", device]

    def remote(command):
        return call([*ssh, command])

    folder = "thesis_response_time"
    remote(f"mkdir -p {folder}")
    runs = [r for r in RUNS if not only or r[0] in only]
    call(["scp", "-q", "-o", "BatchMode=yes", PROGRAM, *(PROFILES / f"{r[2]}.json" for r in runs), f"{device}:{folder}/"])
    OUT.mkdir(parents=True, exist_ok=True)
    model = remote("tr -d '\\0' </proc/device-tree/model").strip()
    if "Raspberry Pi 3 Model B" not in model:
        fail(f"{device} is a \"{model}\"; the limit is stated for a Raspberry Pi 3 Model B or B+.")
    states = {}
    for name, base, profile, sized_by in runs:
        dims = f" --dims {longest_vector(sized_by)}" if sized_by else ""
        before = state_of(remote)
        remote(f"cd {folder} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./thesis_response_time --config {pathlib.Path(profile).name}.json "
               f"{recording_of(base)} --repeats {REPEATS}{dims} --out {name}.csv")
        call(["scp", "-q", "-o", "BatchMode=yes", f"{device}:{folder}/{name}.csv", OUT / f"{name}.csv"])
        states[name] = {"before": before, "after": state_of(remote)}
        print(f"[response-time] {name}: {states[name]['after']}", flush=True)
    path = OUT / "device.json"
    known = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
    path.write_text(json.dumps({
        "model": model, "system": remote("uname -srm").strip(), "date": datetime.date.today().isoformat(), "cores_used": 1,
        "repeats": REPEATS, "program_sha256": hashlib.sha256(PROGRAM.read_bytes()).hexdigest(), "runs": {**known, **states}},
        indent=2) + "\n", encoding="utf-8")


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
        # Neither fusion was offered the new autoencoders: the voice and the EEG together, an upper value for both.
        joined = [{**v, "max_ms": v["max_ms"] + e["max_ms"], "median_ms": v["median_ms"] + e["median_ms"]}
                  for v, e in zip(*(tables[f"{short}_{s}_autoencoders"][:-1] for s in ("voice", "eegpron")), strict=True)]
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
    # Bits 0-3 of the warning: low voltage, clock capped, slowed down, too hot, at that moment.
    slowed = sorted(n for n, s in device["runs"].items() if any(int(s[w]["throttled"], 16) & 0xF for w in s))
    result["device"] = device["model"]
    result["slowed_down_by_the_power_supply_or_heat"] = slowed
    path = OUT / "response_time.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nconfigurations over the limit: {len(result['too_slow'])}")
    if slowed:
        print(f"WARNING: the device was slowed down (low voltage or heat) in {len(slowed)} of {len(RUNS)} runs: these times are upper values.")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the response time of the thesis models on a Raspberry Pi 3 and compare it with 2 s.")
    parser.add_argument("--build", action="store_true", help="compile the program for the device first (docker)")
    parser.add_argument("--jobs", type=int, default=2, help="files compiled at the same time (default 2)")
    parser.add_argument("--device", help="<user>@<address> of the Raspberry Pi, reached by ssh with a key")
    parser.add_argument("--only", nargs="*", choices=[r[0] for r in RUNS], help="measure only these tables")
    a = parser.parse_args()
    if a.build:
        build(a.jobs)
    if a.device:
        measure(a.device, a.only)
    if not a.build or a.device:
        report()
