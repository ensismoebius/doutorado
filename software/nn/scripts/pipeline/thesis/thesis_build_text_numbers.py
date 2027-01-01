#!/usr/bin/env python3
"""thesis_build_text_numbers.py — every number the thesis PROSE quotes, as LaTeX data.

The problem. The tables of the results chapter are typeset from CSVs, so they follow a
re-run. The sentences around them did not: 58 numbers were typed by hand into chapter 9
and 11 into the conclusions, and after two re-runs most of them described experiments that
no longer existed (an EER of 0.4534 from July sat in the abstract next to tables that said
0.22). A hand-typed number fails silently: the PDF compiles, and nothing says it is stale.

What this writes. One file, `tables/thesis_numbers.tex`, that defines a value per KEY:

    \\tn{p01.grid.lateimag.dep.flat.std.eer}     ->  0{,}2205     (decimal comma, for the text)
    \\tnen{p01.grid.lateimag.dep.flat.std.eer}   ->  0.2205       (decimal point, the abstract in English)

and the prose quotes the key. A key that does not exist is a LaTeX ERROR (the \\tn macro in
chapters/data/visualStyle.tex refuses it), so a sentence cannot outlive the result it quotes.

The keys (printed with --list):

    p00.<signal>.<family>.<rank>.<col>      a cell of a Phase 00 table; signal voice|eegpron|
                                            eegimag, family hc|ae|pca, col label|dpen|sd|loso|
                                            wins|d|alpha|beta
    p00.<signal>.winner.<col>               the signal's winner (rank 1 over the three families)
    p00.<signal>.runnerup.<col>, .margin    the second of the signal and its distance
    p00.<signal>.best.<family>.<col>        the best of one family
    p00.<signal>.stab.<kind>.wins|n|worst   in how many speaker subsets the winner is rank 1
                                            (kind fold|loso), of how many, and its worst rank
    p00.<signal>.stab.<kind>.alt            how many other extractors win some subset
    p00.<signal>.c1.*, .c2.*                non-cepstral vs cepstral handcrafted: n, mean, best,
                                            worst
    p00.voice.scale.<linear|mel|bark>.best  best non-cepstral voice extractor per scale
    p00.<signal>.ae.beta.min|max, .pca.beta.min|max
    p00.<signal>.enc.<direct|latency|poisson>.mean|best
    p00.n.<signal>, p00.n.total             profile counts
    frm.*                                   the frame test (profiles/p00frm): the 138 handcrafted
                                            voice configurations as the whole window, as frames
                                            and as frames + deltas (best, median, paired counts,
                                            family bests, speaker subsets)
    p00.gapratio.min|max                    (best automated dpen - winner dpen) / winner sigma_loc
    p01.grid.<source>.<text>.<cv>.<std>.<m> the DSNN grid; m eer|eersd|auc|aucsd|rank
    p01.ann.<source>.<text>.<m>, p01.cosine.<source>.<text>.<m>
    p01.dysph.<source>.<scope>.<level>.eer  whisper level 25|50|75|100 (level 0 = the grid cell)
    p01.cmp.<signal>.<text>.<family>.<m>    the extractor families through the same DSNN
    p01.energy.<source>.<quantity>          nJ per test sample, and the DSNN/ANN ratios
    memp.*                                  the price of a memory access: sizes measured, two example
                                            layers, the largest memory accepted (Meeting01Energy.hpp)
    p01.best.*, p01.text.*, p01.std.*, p01.cv.*, p01.energy.ratio.*   summaries over the grid
    p01.n.<set>, p01.n.total                profile counts
    sig.<file stem>.<condition>.<col>       a row of a significance CSV: delta|d|p|pholm
    aeinput.<signal>.<old|new>.<clf>        speaker identification from the autoencoders' input
                                            (scripts/analysis/thesis_ae_input_reference.py):
                                            old = block-averaged waveform, new = power spectrum;
                                            clf pca8|pca32|all; aeinput.chance, aeinput.trials
    bx.<kind>.<source>.<text>.<m>           the BIOMEX-DB replication (kind dsnn|ann|cosine|dysph),
    bx.vs.coretto.*, bx.best.*, bx.energy.*  its comparison with the same Coretto cell
    bxsig.*, bxsiggroup.*                   its significance (04_thesis_biomex_significance.sh)
    base.biomex.*, base.coretto.*           the two bases: volunteers kept and excluded, pairs,
                                            verification counts, power below 2 Hz
                                            (scripts/analysis/thesis_base_facts.py, read from the
                                            bases and the verifiers' stamps)
    cal.*                                   the WORLD dysphonia calibration measured with Praat
                                            (05_thesis_dysphonia_calibration.py): versions, voices,
                                            raw and control measures per speaker, read-back ratios,
                                            the shimmer ceiling, the calibrated levels
    pilot.*                                 the identity pilot verdict (06_thesis_identity_pilot.py):
                                            per classifier and scope, mean dEER, interval, verdict
    pf01.<as p01, without the cv/std axes>  the PER-FOLD protocol on Coretto (profiles/perfold, the
                                            primary result): pf01.grid.<source>.<text>.<m>,
                                            pf01.ann|cosine|dysph|cmp|energy|text|ctrl.*
    pf01.sel.<voice|eeg>.*, pf01.sel.grid.* how stable the folds' choices are (extractors and grid
                                            points chosen over the 15 folds of a cell)
    pf01.vsfixed.<clf>.<source>.<text>.diff per-fold minus fixed EER (the fixed cell it mirrors),
                                            and per-group summaries (voice, eeg, fusion)
    pfsig.*, pfsiggroup.*                   its declared tests (10_thesis_perfold_significance.sh)
    pfbx.*, pfbxsig.*, pfbxsiggroup.*       BIOMEX-DB under the per-fold protocol (profiles/pfbiomex),
                                            compared with the Coretto per-fold cells
                                            (11_thesis_pfbiomex_significance.sh)
    world.pf.<co|bx>.eer.*                  WORLD Part B (EER) under the per-fold protocol
                                            (world_eer_perfold.csv); Part A has no per-fold version

    lrs.*                                   the learning-rate-scale ablation of R, C and V_th
                                            (results/thesis/ablation_snn_lr_scale)
    tdbn.*                                  the tdBN ablation (results/thesis/pftdbn_report)
    rt.*                                    the response time on a Raspberry Pi 3 (15_thesis_response_time.py):
                                            rt.<co|bx>.<voice|eegpron|earlypron|latepron>.<hc|pca|ann|snn|
                                            attempt|percent> in ms, rounded up; rt.worst.*, the slowest attempt
    layout.*                                what each directory of results/thesis/ holds
    prelim.*                                the preliminary study (meeting01 grid and its sequence-AE
                                            pre-validation), appendix apend:estudoPreliminar

The sentences, not only the numbers. A number that follows the data is not enough: "the
same extractor wins on the three signals" has no number in it, and a re-run can make it
false while every \\tn in the paragraph still compiles. So each qualitative statement the
prose makes is written in CLAIMS below as a condition on the keys, next to the sentence it
protects, and a re-run that breaks one stops this script with the list of broken
sentences. The chapter is then rewritten on purpose, not left wrong by accident.

Nothing is guessed or skipped: every argument is required, an incomplete result set is
refused (the collectors of the two table scripts do that), and a duplicate key is an error.

Usage (thesis_check_text_numbers.sh runs this):
    python3 scripts/pipeline/thesis/thesis_build_text_numbers.py \\
        --phase00-profiles src/experiments/thesis/profiles/phase00 \\
        --phase00-results  results/thesis/phase00 \\
        --phase01-profiles src/experiments/thesis/profiles/phase01 \\
        --phase01-results  results/thesis/phase01 \\
        --ae-input-reference results/thesis/ae_input_reference.csv \\
        --base-facts results/thesis/base_facts.csv \\
        --biomex-profiles src/experiments/thesis/profiles/biomex \\
        --biomex-results results/thesis/biomex \\
        --perfold-profiles src/experiments/thesis/profiles/perfold \\
        --perfold-results results/thesis/perfold \\
        --pfbiomex-profiles src/experiments/thesis/profiles/pfbiomex \\
        --pfbiomex-results results/thesis/pfbiomex \\
        --dysphonia-calibration results/thesis/dysphonia_calibration/calibration.json \\
        --identity-pilot results/thesis/pilot/pilot_verdict.json \\
        --identity-margin results/thesis/identity_margin/identity_margin_verdict.json \\
        --world-analysis results/thesis/world_analysis \\
        --profiles-manifest src/experiments/thesis/profiles/profiles.manifest \\
        --eeg-band-power results/thesis/eeg_band_power.csv \\
        --level-profiles src/experiments/thesis/profiles \\
        --level-results results/thesis \\
        --eeg-level-effect results/thesis/eeg_level_effect.csv \\
        --snn-lr-ablation results/thesis/ablation_snn_lr_scale/results.csv \\
        --tdbn-report results/thesis/pftdbn_report \\
        --surrogates src/experiments/thesis/lib/include/ThesisSurrogate.hpp \\
        --response-time results/thesis/response_time/response_time.json \\
        --prelim-summary results/meeting01_prevalidation/prevalidation_summary.csv \\
        --prelim-profile src/experiments/meeting01/profiles/meeting01-prevalidation.json \\
        --prelim-significance ../../documentation/07-articlesProduced/meeting01/data/meeting01_loso_significance.json \\
        --prelim-overview ../../documentation/07-articlesProduced/meeting01/data/paper_loso_overview.csv \\
        --prelim-config ../../documentation/07-articlesProduced/meeting01/data/paper_config.tex \\
        --out ../../documentation/00-thesis/monography/tables/thesis_numbers.tex [--list]
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import importlib.util
import itertools
import json
import math
import pathlib
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import unit_results  # noqa: E402
from parameter_decisions import DecisionError, require_applied, require_current_parameters, require_current_profiles  # noqa: E402
from derived_manifest import require_fresh as require_fresh_derived  # noqa: E402
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
_ALPHA = _PARAMS.get("report.statistics.alpha")

HERE = pathlib.Path(__file__).resolve().parent
THESIS_TABLES = HERE.parents[4] / "documentation/00-thesis/monography/tables"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P00 = load("thesis_build_phase00_paraconsistent_tables")
P01 = load("thesis_build_phase01_auth_tables")
BX = load("thesis_build_biomex_tables")

SIGNALS = ("voice", "eegpron", "eegimag")
FAMILIES = ("hc", "ae", "pca")


def fail(msg: str) -> None:
    sys.exit(f"[text-numbers] ERROR: {msg}")


def next_pow2(n: int) -> int:
    """The length the DTWPT zero-pads a signal of n samples to (extract_handcrafted)."""
    return 1 << (int(n) - 1).bit_length()


def dsnn_spike_slots(profile: dict) -> int:
    """Spike slots of one DSNN test sample: every LIF neuron at every time step.

    The DSNN fires in its input stage (Linear(d->W) + LIF) and in each residual block
    (Linear(W->W) + LIF); 'residual:D' declares depth D = the input stage + D-1 blocks, and
    the readout (fc_out) has no LIF. So the slots are D x W x T. T is the profile's
    training.snn_time_steps (a constant of the C++ with the same value, 16, until 2026-12-24).
    """
    spec = profile["classifier"]["layer_spec"]
    first = re.fullmatch(r"linear:(\d+):\w+", spec[0]) if len(spec) == 3 else None
    depth = re.fullmatch(r"residual:(\d+)", spec[1]) if first else None
    if not (first and depth and spec[2].startswith("linear:N_speakers:")):
        fail(f"DSNN layer_spec {spec} is not [linear:W:act, residual:D, linear:N_speakers:act]; "
             "teach dsnn_spike_slots the new shape before quoting a firing share")
    return int(depth.group(1)) * int(first.group(1)) * profile["training"]["snn_time_steps"]


class Numbers:
    """key -> (text for Portuguese prose, text for English prose)."""

    def __init__(self) -> None:
        self.values: dict[str, tuple[str, str]] = {}

    def put(self, key: str, pt: str, en: str | None = None) -> None:
        if not re.fullmatch(r"[a-z0-9_.\-]+", key):
            fail(f"key {key!r} has characters a LaTeX \\csname cannot be trusted with")
        if key in self.values:
            fail(f"duplicate key {key}")
        self.values[key] = (pt, pt if en is None else en)

    def num(self, key: str, value: float, digits: int = 4) -> None:
        en = f"{value:.{digits}f}"
        if float(en) == 0:
            en = en.lstrip("-")          # a value that rounds to 0 prints as 0, never -0
        self.put(key, en.replace(".", "{,}"), en)

    def pvalue(self, key: str, value: float, digits: int = 3) -> None:
        """A p-value: below the printed resolution it reads "< 0,001", not "0,000"."""
        floor = 10 ** -digits
        if value < floor:
            self.put(key, f"$<${floor:.{digits}f}".replace(".", "{,}"), f"$<${floor:.{digits}f}")
        else:
            self.num(key, value, digits)

    def count(self, key: str, value: int) -> None:
        self.put(key, str(value))

    def text(self, key: str, value: str) -> None:
        self.put(key, value)


RANK = load("01_thesis_phase00_rank")
NEURON_TABLES = load("13_thesis_neuron_ablation_tables")
PROFILES = load("00_thesis_generate_profiles")
from signal_facts import (  # noqa: E402
    CORETTO_EEG_CHANNELS,
    CORETTO_EEG_SAMPLES_PER_CHANNEL,
    CORETTO_WINDOW_SECONDS,
    NYQUIST_HZ,
    SCALE_BINS,
)


def hz_to_scale(scale: str, f: float) -> float:
    if scale == "bark":
        return 13.0 * math.atan(0.00076 * f) + 3.5 * math.atan((f / 7500.0) ** 2)
    return 2595.0 * math.log10(1.0 + f / 700.0)


def scale_bins(level: int, signal: str = "voice") -> dict[str, list[int]]:
    """1-based bin of every sub-band, per scale, for `signal` at `level`."""
    nyq, parts = NYQUIST_HZ[signal], 2 ** level
    out = {}
    for scale, n_bins in SCALE_BINS.items():
        top = hz_to_scale(scale, nyq)
        out[scale] = [min(max(int(hz_to_scale(scale, (p + 0.5) * nyq / parts) / top * n_bins), 0),
                          n_bins - 1) + 1 for p in range(parts)]
    return out


def scale_groups(n: Numbers) -> None:
    level = int(n.values["lvl.voice.chosen"][1])
    bins = scale_bins(level)
    width = NYQUIST_HZ["voice"] / 2 ** level
    for scale, b in bins.items():
        n.count(f"scale.voice.{scale}.groups", len(set(b)))
        n.count(f"scale.bins.{scale}", SCALE_BINS[scale])
        n.count(f"scale.voice.{scale}.dropped", SCALE_BINS[scale] - len(set(b)))
        n.count(f"scale.voice.{scale}.size", len(set(b)) * len(PROFILES.DESCRIPTORS))
    bark = bins["bark"]
    z1 = hz_to_scale("bark", width)  # the first sub-band runs from Bark 0 to z1
    n.num("scale.voice.sub1.zbark", z1, 1)
    n.count("scale.voice.sub1.full", math.floor(z1))      # critical bands it holds whole
    n.count("scale.voice.sub1.touched", math.ceil(z1))    # ... whole or in part
    n.count("scale.voice.bark.first", bark[0])
    n.count("scale.voice.bark.last", SCALE_BINS["bark"])
    top = [p for p, g in enumerate(bark) if g == SCALE_BINS["bark"]]
    n.count("scale.voice.bark.topn", len(top))
    n.put("scale.voice.bark.top.hz", f"{top[0] * width:,.0f}".replace(",", "\\,"),
          f"{top[0] * width:,.0f}")
    n.num("scale.voice.sub1.hz", width, 0)
    # On the EEG, Bark and Mel make the same groups as the linear scale up to this level: no two sub-bands share a bin.
    equal = [lv for lv in range(1, 7)
             if all(len(set(b)) == 2 ** lv for s in ("eegpron", "eegimag") for b in scale_bins(lv, s).values())]
    if not equal or equal != list(range(1, len(equal) + 1)):
        fail(f"Bark and Mel equal the linear scale on the EEG at levels {equal}, not from level 1 on")
    n.count("scale.eeg.equal.max", equal[-1])
    n.count("scale.eeg.equal.below", equal[-1] - 1)
    n.count("scale.eeg.equal.next", equal[-1] + 1)
    # The map sub-band -> bin that ch. 2 reads aloud (Bark, level of the voice, both signals: tab:intervalosEegVoz).
    eeg = scale_bins(level, "eegpron")["bark"]
    for name, b in (("voice", bark), ("eeg", eeg)):
        for band in (1, 2, len(b)):
            n.count(f"scale.map.{name}.{band}", b[band - 1])
    if len(set(eeg)) != len(eeg) or not {y - x for x, y in zip(eeg, eeg[1:])} <= {1, 2}:
        fail(f"the Bark bins of the EEG no longer rise by one or two at every sub-band: {eeg}")
    shared = [[i for i, x in enumerate(bark, 1) if x == value] for value in sorted(set(bark))]
    shared = [group for group in shared if len(group) > 1]
    if len(shared) < 2 or len(shared[0]) != 2:
        fail(f"the shared Bark bins of the voice changed: {shared}")
    n.text("scale.map.voice.shared1.bands", f"{shared[0][0]} e {shared[0][1]}")
    n.count("scale.map.voice.shared1.bin", bark[shared[0][0] - 1])
    n.text("scale.map.voice.last.bands", ", ".join(map(str, shared[-1])))


def levels(n: Numbers, profiles_root: pathlib.Path, results_root: pathlib.Path,
           phase00_profiles: pathlib.Path) -> None:
    """The DTWPT level the handcrafted extractors use, and why (ch. 2 and ch. 8, tab:niveisDtwpt).

    Three runs measured it with the Phase 00 criterion (mean D_penalized over 3 repetitions):
    p00lvl (every handcrafted Phase 00 configuration at levels 3-6), p00lvle (the EEG at 1-3,
    because its minimum was at the edge of the first sweep) and p00probe (haar/lfcc/c1 from
    level 6 up to the level the descriptors refuse). Keys lvl.*; the level Phase 00 uses is read
    from its profiles, and a claim checks it is the minimum, bracketed on both sides."""
    sweeps = {"p00lvl": "p00l", "p00lvle": "p00l"}
    best: dict[str, dict[int, tuple[float, str]]] = {s: {} for s in SIGNALS}
    subsets: dict[str, dict[tuple[int, str], dict[str, float]]] = {s: {} for s in SIGNALS}
    counts = {}
    for phase, prefix in sweeps.items():
        files = sorted((profiles_root / phase).glob("*.json"))
        if not files:
            fail(f"no profiles in {profiles_root / phase}")
        counts[phase] = len(files)
        for path in files:
            m = re.fullmatch(prefix + r"(\d+)_hc_(\w+?)_(bark|mel|lfcc)_(c[12])_(voice|eegpron|eegimag)",
                             path.stem)
            if not m:
                fail(f"{path}: not a level-sweep profile name")
            level, label, sig = int(m[1]), f"{m[2]}/{m[3]}/{m[4]}", m[5]
            tag = f"e05_{path.stem}"
            d = [RANK.load_scores(results_root / phase / f"e05_{tag}_rep{k}_paraconsistent.csv")[1]
                 for k in range(3)]
            sub = [RANK.load_subset_scores(
                results_root / phase / f"e05_{tag}_rep{k}_paraconsistent_subsets.csv") for k in range(3)]
            mean = sum(d) / 3
            key = (level, label)
            if key in subsets[sig]:  # level 3 of the EEG is in both sweeps: the bridge
                continue
            subsets[sig][key] = {k: sum(x[k] for x in sub) / 3 for k in sub[0]}
            if level not in best[sig] or mean < best[sig][level][0]:
                best[sig][level] = (mean, label)
    n.count("lvl.n.sweep", counts["p00lvl"])
    n.count("lvl.n.sweepeeg", counts["p00lvle"])
    chosen = {}
    for sig in SIGNALS:
        lv = {json_level(p) for p in phase00_profiles.glob(f"p00_hc_*_{sig}.json")}
        if len(lv) != 1:
            fail(f"Phase 00 handcrafted profiles of {sig} use levels {sorted(lv)}, not one")
        chosen[sig] = lv.pop()
        L = chosen[sig]
        n.count(f"lvl.{sig}.chosen", L)
        n.count(f"lvl.{sig}.chosen.bands", 2 ** L)
        width = NYQUIST_HZ[sig] / 2 ** L
        if width == int(width):  # 128 Hz, not "128,0 Hz"
            n.count(f"lvl.{sig}.chosen.width", int(width))
        else:
            n.num(f"lvl.{sig}.chosen.width", width, 1)
        n.count(f"lvl.{sig}.chosen.values", 2 ** L * 6)
        if sig == "voice":  # late fusion: one vector per signal, both with the extractor of the voice
            n.count("fig.late.values", 2 * 2 ** L * 6)
        n.count(f"lvl.{sig}.min", min(best[sig]))
        n.count(f"lvl.{sig}.max", max(best[sig]))
        for level, (d, label) in sorted(best[sig].items()):
            n.num(f"lvl.{sig}.{level}.best", d)
            n.text(f"lvl.{sig}.{level}.label", label)
        names = sorted(next(iter(subsets[sig].values())))
        if len(names) != 30:
            fail(f"{sig}: {len(names)} speaker subsets in the level sweep, expected 30")
        wins = sum(1 for k in names if min(subsets[sig], key=lambda c: subsets[sig][c][k])[0] == L)
        n.count(f"lvl.{sig}.subsets.wins", wins)
        n.count(f"lvl.{sig}.subsets.n", len(names))
    # The probe beyond level 6: one configuration, the winner of every signal.
    probe = results_root / "p00probe"
    status = sorted((probe / "probe_status").glob("*.status"))
    if len(status) != 21:
        fail(f"{probe}/probe_status holds {len(status)} status files, expected 21")
    n.count("lvl.n.probe", len(status))
    ok: dict[str, list[int]] = {s: [] for s in SIGNALS}
    bad: dict[str, list[tuple[int, str]]] = {s: [] for s in SIGNALS}
    for st in status:
        m = re.fullmatch(r"p00h(\d+)_hc_haar_lfcc_c1_(voice|eegpron|eegimag)", st.stem)
        if not m:
            fail(f"{st}: not a probe unit")
        level, sig = int(m[1]), m[2]
        rc = re.search(r"\brc=(\d+)", st.read_text())
        if not rc:
            fail(f"{st}: no rc=")
        # /usr/bin/time -f "%e %M": seconds and peak KB on the last line (a failed command
        # adds a "Command exited with non-zero status" line before it).
        secs = float((probe / "probe_status" / f"{st.stem}.time").read_text().splitlines()[-1].split()[0])
        if rc[1] == "0":
            tag = f"e05_{st.stem}"
            d = [RANK.load_scores(probe / f"e05_{tag}_rep{k}_paraconsistent.csv")[1] for k in range(3)]
            n.num(f"lvl.probe.{sig}.{level}", sum(d) / 3)
            n.count(f"lvl.probe.{sig}.{level}.seconds", int(round(secs)))
            ok[sig].append(level)
        else:
            log = (probe / "probe_logs" / f"{st.stem}.log").read_text()
            why = re.search(r"ThesisHandcraftedFeatures: (\w+) is undefined", log)
            if not why:
                fail(f"{st}: rc={rc[1]} without an undefined-descriptor message in its log")
            bad[sig].append((level, why[1]))
    for sig in SIGNALS:
        top, refused = max(ok[sig]), sorted(bad[sig])
        if not refused or refused[0][0] != top + 1:
            fail(f"probe {sig}: the levels that run ({sorted(ok[sig])}) and those refused "
                 f"({refused}) do not meet at one limit")
        n.count(f"lvl.probe.{sig}.maxok", top)
        n.count(f"lvl.probe.{sig}.firstfail", refused[0][0])
        n.text(f"lvl.probe.{sig}.firstfail.why", refused[0][1])
        n.count(f"lvl.probe.{sig}.lastfail", refused[-1][0])
        n.text(f"lvl.probe.{sig}.lastfail.why", refused[-1][1])
    n.count("lvl.probe.voice.from", min(ok["voice"]))
    # Why the voice is refused, level by level (tab:niveisDtwpt): a range of levels for the jitter, then one level per descriptor.
    refused = sorted(bad["voice"])
    by_jitter = [level for level, why in refused if why == "jitter"]
    after = refused[len(by_jitter):]
    if by_jitter != list(range(by_jitter[0], by_jitter[-1] + 1)) or [why for _, why in after] != ["teager", "zcr"]:
        fail(f"voice probe: refused levels {refused}, expected a range for the jitter, then the teager, then the zcr")
    n.count("lvl.probe.voice.jitter.to", by_jitter[-1])
    n.count("lvl.probe.voice.teager.at", after[0][0])


FRAME_ARMS = {"p00w": "window", "p00f": "frames", "p00fd": "delta"}
VOICE_RATE_HZ = 2 * NYQUIST_HZ["voice"]
WINDOW_SECONDS = CORETTO_WINDOW_SECONDS  # every Coretto voice window: 1974 blobs of 176400 float32 = 4 s at 44.1 kHz


def frames(n: Numbers, profiles_root: pathlib.Path, results_root: pathlib.Path) -> None:
    """The frame test (ch. 2, MFCC and its derivatives; profiles/p00frm).

    The 138 handcrafted voice configurations of Phase 00, each in three arms: the whole window
    (the thesis's extractor), frames ([mean, std] over short frames of the short-term
    descriptors, plus jitter and shimmer of the whole window) and frames + deltas (+ std of
    delta and delta-delta). Same criterion as Phase 00: mean D_penalized over 3 repetitions,
    lower is better. Keys frm.*."""
    files = sorted((profiles_root / "p00frm").glob("*.json"))
    if not files:
        fail(f"no profiles in {profiles_root / 'p00frm'}")
    score: dict[str, dict[str, float]] = {a: {} for a in FRAME_ARMS.values()}
    subs: dict[str, dict[str, dict[str, float]]] = {a: {} for a in FRAME_ARMS.values()}
    frame = set()
    levels_seen: set[int] = set()
    desc_seen: set[tuple[str, ...]] = set()
    for path in files:
        m = re.fullmatch(r"(p00w|p00f|p00fd)_hc_(\w+?)_(bark|mel|lfcc)_(c[12])_voice", path.stem)
        if not m:
            fail(f"{path}: not a frame-test profile name")
        arm, label = FRAME_ARMS[m[1]], f"{m[2]}/{m[3]}/{m[4]}"
        hc = json.loads(path.read_text(encoding="utf-8"))["feature_extraction"]["handcrafted"]
        if arm != "window":
            frame.add((hc["frame_samples"], hc["hop_samples"]))
        levels_seen.add(hc["dtwpt_level"])
        if not hc["cepstral"]:  # Category 2 replaces the energy by the cepstral coefficients
            desc_seen.add(tuple(hc["descriptors"]))
        tag = f"e05_{path.stem}"
        d = [RANK.load_scores(results_root / "p00frm" / f"e05_{tag}_rep{k}_paraconsistent.csv")[1]
             for k in range(3)]
        sub = [RANK.load_subset_scores(
            results_root / "p00frm" / f"e05_{tag}_rep{k}_paraconsistent_subsets.csv") for k in range(3)]
        score[arm][label] = sum(d) / 3
        subs[arm][label] = {k: sum(x[k] for x in sub) / 3 for k in sub[0]}
    configs = sorted(score["window"])
    if any(sorted(score[a]) != configs for a in score):
        fail("the three frame-test arms do not hold the same configurations")
    if len(frame) != 1:
        fail(f"the frame arms use {len(frame)} frame/hop pairs, expected one")
    (fs, hop), = frame
    # Values in the vector of a linear-scale Category 1 configuration (every sub-band kept): the
    # window reads the six descriptors once; the frames read the short-term ones per frame and
    # keep [mean, std] (+ std of delta and delta-delta), and read jitter/shimmer once.
    if len(levels_seen) != 1 or len(desc_seen) != 1:
        fail(f"the frame test uses levels {levels_seen} and Category 1 descriptor lists {desc_seen}, "
             "expected one each")
    level = levels_seen.pop()
    bands = 2 ** level
    n.count("frm.level", level)
    n.count("frm.bands", bands)
    desc = desc_seen.pop()
    n_long = sum(d in ("jitter", "shimmer") for d in desc)
    n_short = len(desc) - n_long
    n.count("frm.values.window", len(desc) * bands)
    n.count("frm.values.frames", (2 * n_short + n_long) * bands)
    n.count("frm.values.delta", (4 * n_short + n_long) * bands)
    n.count("frm.n.frames", (int(WINDOW_SECONDS * VOICE_RATE_HZ) - fs) // hop + 1)
    # jitter needs consecutive cycles: fewer than 3 periods fit in a frame below this F0.
    n.num("frm.jitter.f0min", 3 * VOICE_RATE_HZ / fs, 0)
    n.count("frm.n.configs", len(configs))
    n.count("frm.n.profiles", len(files))
    n.count("frm.frame.samples", fs)
    n.count("frm.hop.samples", hop)
    n.num("frm.frame.ms", 1000 * fs / VOICE_RATE_HZ, 1)
    n.count("frm.hop.ms", round(1000 * hop / VOICE_RATE_HZ))
    for arm, s in score.items():
        label = min(s, key=s.get)
        n.num(f"frm.{arm}.best", s[label])
        n.text(f"frm.{arm}.best.label", label)
        n.num(f"frm.{arm}.median", statistics.median(s.values()))
    for arm in ("frames", "delta"):
        n.num(f"frm.{arm}.gap", min(score[arm].values()) - min(score["window"].values()))
    pairs = (("frames", "window"), ("delta", "window"), ("delta", "frames"))
    for a, b in pairs:
        diff = [score[a][c] - score[b][c] for c in configs]
        n.count(f"frm.{a}.beats.{b}", sum(x < 0 for x in diff))
        n.count(f"frm.{a}.loses.{b}", sum(x > 0 for x in diff))
        n.num(f"frm.{a}.vs.{b}.median", statistics.median(diff))
    # The best of each family (scale x category) per arm: which arm holds it.
    fam_wins = {a: 0 for a in score}
    fams = sorted({c.split("/", 1)[1] for c in configs})
    for fam in fams:
        best = {a: min(v for c, v in s.items() if c.endswith("/" + fam)) for a, s in score.items()}
        fam_wins[min(best, key=best.get)] += 1
    n.count("frm.fam.n", len(fams))
    for arm, w in fam_wins.items():
        n.count(f"frm.fam.{arm}.wins", w)
    # Speaker subsets: which arm the rank-1 configuration of each subset belongs to.
    names = sorted(next(iter(subs["window"].values())))
    if len(names) != 30:
        fail(f"{len(names)} speaker subsets in the frame test, expected 30")
    every = {(a, c): subs[a][c] for a in subs for c in configs}
    overall = min(every, key=lambda k: score[k[0]][k[1]])
    wins = {a: 0 for a in score}
    for k in names:
        wins[min(every, key=lambda x: every[x][k])[0]] += 1
    n.count("frm.subsets.n", len(names))
    n.count("frm.subsets.overall", sum(1 for k in names if min(every, key=lambda x: every[x][k]) == overall))
    for arm, w in wins.items():
        n.count(f"frm.subsets.{arm}.wins", w)


def eeg_level_effect(n: Numbers, path: pathlib.Path) -> None:
    """The EER of each EEG cell at level 4 and at the per-signal level (ch. 9; written by
    scripts/analysis/thesis_eeg_level_effect.py from the level-4 commit and the current results).
    Keys lvl.eer.<phase>.{n,worse,better,mean,min,max} (EER now minus EER at level 4, over the
    grid and control cells), and lvl.eer.<phase>.<cell>.{old,new} for the cells the text names."""
    if not path.is_file():
        fail(f"{path} is missing; run scripts/analysis/thesis_eeg_level_effect.py --ref <level-4 "
             f"commit> --results results/thesis --out {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or set(rows[0]) != {"phase", "cell", "eer_level4", "eer_now"}:
        fail(f"{path}: expected the columns phase,cell,eer_level4,eer_now")
    short = {"perfold": "pf01", "pfbiomex": "pfbx"}
    if len(rows) != 18:
        fail(f"{path}: expected 18 per-fold EEG rows, got {len(rows)}")
    for phase, key in short.items():
        mine = [r for r in rows if r["phase"] == phase]
        if not mine:
            fail(f"{path}: no {phase} rows")
        d = [float(r["eer_now"]) - float(r["eer_level4"]) for r in mine]
        n.count(f"lvl.eer.{key}.n", len(d))
        n.count(f"lvl.eer.{key}.worse", sum(x > 0 for x in d))
        n.count(f"lvl.eer.{key}.better", sum(x < 0 for x in d))
        # Differences at 3 decimals: the text prints the cells' EER at 4, and a difference at 4
        # could disagree in the last digit with the one a reader computes from them.
        n.num(f"lvl.eer.{key}.mean", statistics.mean(d), 3)
        n.num(f"lvl.eer.{key}.min", min(d), 3)
        n.num(f"lvl.eer.{key}.max", max(d), 3)
        for r in mine:
            m = re.match(r"e05_[a-z0-9]+_(dsnn|ann|cosine)_(eegpron|eegimag)_(dep|indep)", r["cell"])
            if not m:
                fail(f"{path}: cell {r['cell']} is not a grid or control EEG cell")
            cell = f"{m[1]}.{m[2]}.{m[3]}"
            old_, new_ = round(float(r["eer_level4"]), 4), round(float(r["eer_now"]), 4)
            n.num(f"lvl.eer.{key}.{cell}.old", old_)
            n.num(f"lvl.eer.{key}.{cell}.new", new_)
            # From the two printed (rounded) values, so it is the subtraction a reader does.
            n.num(f"lvl.eer.{key}.{cell}.diff", new_ - old_)
            n.num(f"lvl.eer.{key}.{cell}.diff3", float(r["eer_now"]) - float(r["eer_level4"]), 3)
    every = [float(r[c]) for r in rows for c in ("eer_level4", "eer_now")]
    n.num("lvl.eer.all.min", min(every), 2)
    n.num("lvl.eer.all.max", max(every), 2)
    n.num("lvl.eer.all.maxabs", max(abs(float(r["eer_now"]) - float(r["eer_level4"])) for r in rows), 3)
    n.num("lvl.eer.pfbx.nets.maxabs", max(abs(float(r["eer_now"]) - float(r["eer_level4"]))
                                          for r in rows if r["phase"] == "pfbiomex" and "_cosine_" not in r["cell"]), 3)


def json_level(path: pathlib.Path) -> int:
    import json
    with path.open(encoding="utf-8") as fh:
        return int(json.load(fh)["feature_extraction"]["handcrafted"]["dtwpt_level"])


def phase00(n: Numbers, profiles: pathlib.Path, results: pathlib.Path) -> None:
    # The configurations of Phase 00 itself; the deeper autoencoders and the other neurons are compared in autoencoder_quality().
    tables = P00.collect([profiles], [results])
    cols = (("dpen", "mean_d_penalized"), ("d", "mean_d_truth"), ("alpha", "mean_alpha"),
            ("beta", "mean_beta"), ("loso", "loso_sd"))

    def cells(prefix: str, row: dict) -> None:
        n.text(f"{prefix}.label", row["label"])
        for short, col in cols:
            n.num(f"{prefix}.{short}", row[col])
        # The certainty and contradiction degrees (eq:g1def, eq:g2reuse): ch. 2 (sec:dPenalizado)
        # computes them from the printed alpha and beta, and a claim checks the arithmetic.
        n.num(f"{prefix}.g1", row["mean_alpha"] - row["mean_beta"])
        n.num(f"{prefix}.g2", row["mean_alpha"] + row["mean_beta"] - 1.0)
        if row["std_d_penalized"] is not None:
            n.num(f"{prefix}.sd", row["std_d_penalized"])
        n.count(f"{prefix}.wins", row["fold_wins"])

    total = 0
    gap_ratios = []
    for s in SIGNALS:
        every = []
        for fam in FAMILIES:
            rows = tables.get(f"{fam}_{s}")
            if not rows:
                fail(f"no Phase 00 rows for {fam}_{s}")
            every.extend(rows)
            for rank, row in enumerate(rows, start=1):
                cells(f"p00.{s}.{fam}.{rank}", row)
            cells(f"p00.{s}.best.{fam}", rows[0])
            n.count(f"p00.n.{s}.{fam}", len(rows))
        n.count(f"p00.n.{s}", len(every))
        total += len(every)
        ranked = sorted(every, key=lambda r: r["mean_d_penalized"])
        cells(f"p00.{s}.winner", ranked[0])
        cells(f"p00.{s}.runnerup", ranked[1])
        n.num(f"p00.{s}.margin", ranked[1]["mean_d_penalized"] - ranked[0]["mean_d_penalized"])
        # The extractor with the smallest UNPENALIZED distance: it differs from the winner
        # when the penalty on contradiction decides the selection.
        cells(f"p00.{s}.mind", min(every, key=lambda r: r["mean_d_truth"]))
        # The gap from the winner to the best automated extractor (AE or PCA), in units of the
        # winner's sigma_loc: ch9 quotes its range over the three signals.
        auto = min((tables[f"{fam}_{s}"][0] for fam in ("ae", "pca")),
                   key=lambda r: r["mean_d_penalized"])
        gap_ratios.append((auto["mean_d_penalized"] - ranked[0]["mean_d_penalized"])
                          / ranked[0]["loso_sd"])

        # Winner stability over the speaker subsets (the subsets every profile scored).
        handcrafted_first = 0
        for kind in ("fold", "loso"):
            keys = sorted(k for k in ranked[0]["subsets"] if k.startswith(f"{kind}:"))
            wins, worst, alt = 0, 1, set()
            for k in keys:
                order = sorted(every, key=lambda r: r["subsets"][k])
                handcrafted_first += any(order[0] is r for r in tables[f"hc_{s}"])
                rank = 1 + sum(1 for r in every
                               if r["subsets"][k] < ranked[0]["subsets"][k] - 1e-5)
                wins += rank == 1
                worst = max(worst, rank)
                if rank != 1:
                    alt.add(order[0]["label"])
            n.count(f"p00.{s}.stab.{kind}.wins", wins)
            n.count(f"p00.{s}.stab.{kind}.n", len(keys))
            n.count(f"p00.{s}.stab.{kind}.losses", len(keys) - wins)
            n.count(f"p00.{s}.stab.{kind}.worst", worst)
            n.count(f"p00.{s}.stab.{kind}.alt", len(alt))
            if kind == "fold":
                # The band that holds every position the winner fell to: from the first to the worst one.
                n.num(f"p00.{s}.spread.worst", ranked[worst - 1]["mean_d_penalized"] - ranked[0]["mean_d_penalized"])
                # What the subset winners share, read off their labels ("Wavelet + Scale (cN)").
                n.count(f"p00.{s}.stab.fold.alt.c1", sum(1 for a in alt if a.endswith("(c1)")))
                n.count(f"p00.{s}.stab.fold.alt.linear",
                        sum(1 for a in alt if "+ Linear " in a))

        n.count(f"p00.{s}.stab.handcrafted_first", handcrafted_first)
        n.count(f"p00.{s}.stab.n", sum(int(n.values[f"p00.{s}.stab.{kind}.n"][1]) for kind in ("fold", "loso")))

        # Cepstral (c2) against non-cepstral (c1) handcrafted extractors.
        hc = tables[f"hc_{s}"]
        for cat in ("c1", "c2"):
            ds = [r["mean_d_penalized"] for r in hc if r["label"].endswith(f"({cat})")]
            if not ds:
                fail(f"no {cat} handcrafted rows for {s}")
            n.count(f"p00.{s}.{cat}.n", len(ds))
            n.num(f"p00.{s}.{cat}.mean", statistics.mean(ds))
            n.num(f"p00.{s}.{cat}.best", min(ds))
            n.num(f"p00.{s}.{cat}.worst", max(ds))
        c1 = [r["mean_d_penalized"] for r in hc if r["label"].endswith("(c1)")]
        c2 = [r["mean_d_penalized"] for r in hc if r["label"].endswith("(c2)")]
        n.count(f"p00.{s}.c2.better_than_worst_c1", sum(1 for d in c2 if d < max(c1)))

        for fam in ("ae", "pca"):
            betas = [r["mean_beta"] for r in tables[f"{fam}_{s}"]]
            n.num(f"p00.{s}.{fam}.beta.min", min(betas))
            n.num(f"p00.{s}.{fam}.beta.max", max(betas))
        for enc in ("direct", "latency", "poisson"):
            ds = [r["mean_d_penalized"] for r in tables[f"ae_{s}"]
                  if r["label"].startswith(f"SNN-AE {enc} ")]
            if not ds:
                fail(f"no SNN-AE {enc} rows for {s}")
            n.num(f"p00.{s}.enc.{enc}.mean", statistics.mean(ds))
            n.num(f"p00.{s}.enc.{enc}.best", min(ds))
        ann = [r["mean_d_penalized"] for r in tables[f"ae_{s}"] if r["label"].startswith("ANN-AE")]
        n.num(f"p00.{s}.enc.ann.mean", statistics.mean(ann))
        # PCA against the best autoencoder of the same latent size (k = 8, 16, 32).
        sizes = {"tiny": 8, "small": 16, "base": 32}
        pca_wins = 0
        for size, k in sizes.items():
            best_ae = min(r["mean_d_penalized"] for r in tables[f"ae_{s}"]
                          if r["label"].endswith(f"({size})"))
            pca = next(r["mean_d_penalized"] for r in tables[f"pca_{s}"]
                       if r["label"] == f"PCA (k = {k})")
            n.num(f"p00.{s}.size.{k}.ae", best_ae)
            n.num(f"p00.{s}.size.{k}.pca", pca)
            pca_wins += pca < best_ae
        n.count(f"p00.{s}.size.pca_wins", pca_wins)

    for scale in ("Linear", "Mel", "Bark"):
        ds = [r["mean_d_penalized"] for r in tables["hc_voice"]
              if f"+ {scale} (c1)" in r["label"]]
        if not ds:
            fail(f"no non-cepstral voice rows for scale {scale}")
        n.num(f"p00.voice.scale.{scale.lower()}.best", min(ds))
        n.num(f"p00.voice.scale.{scale.lower()}.mean", statistics.mean(ds))
    bests = [float(n.values[f"p00.voice.scale.{x}.best"][1]) for x in ("linear", "mel", "bark")]
    n.num("p00.voice.scale.spread", max(bests) - min(bests))
    n.count("p00.n.total", total)
    n.num("p00.gapratio.min", min(gap_ratios), digits=1)
    n.num("p00.gapratio.max", max(gap_ratios), digits=1)


def phase01(n: Numbers, profiles: pathlib.Path, results: pathlib.Path) -> None:
    sets = P01.collect(profiles, results, "fixed")

    def metrics(prefix: str, run: dict) -> None:
        n.num(f"{prefix}.eer", run["mean_eer"])
        n.num(f"{prefix}.auc", run["mean_auc"])
        if run["std_eer"] is not None:
            n.num(f"{prefix}.eersd", run["std_eer"])
            n.num(f"{prefix}.aucsd", run["std_auc"])

    grid = sets["grid"]
    order = sorted(grid, key=lambda k: grid[k]["mean_eer"])
    for rank, key in enumerate(order, start=1):
        prefix = "p01.grid." + ".".join(key)
        metrics(prefix, grid[key])
        n.count(f"{prefix}.rank", rank)
    for kind in ("ann", "cosine"):
        for key, run in sets[kind].items():
            metrics(f"p01.{kind}." + ".".join(key), run)
    for (src, scope, level), run in sets["dysph"].items():
        metrics(f"p01.dysph.{src}.{scope}.{level}", run)
    for (src, text, fam), run in sets["cmp"].items():
        metrics(f"p01.cmp.{src}.{text}.{fam}", run)
        n.text(f"p01.cmp.{src}.{text}.{fam}.label",
               P01.extractor_label(run["profile"]["feature_extraction"]))
    for kind, runs in sets.items():
        n.count(f"p01.n.{kind}", len(runs))
    n.num("p01.min.eer", min(r["mean_eer"] for runs in sets.values() for r in runs.values()))
    n.count("p01.n.total", sum(len(r) for r in sets.values()))
    n.count("p01.n.units", sum(r["n_reps"] for runs in sets.values() for r in runs.values()))

    sources = P01.SOURCE_ORDER
    best = order[0]
    n.text("p01.best.label", f"{P01.SOURCE_LABELS[best[0]]}, {P01.TEXT_LABELS[best[1]]}, "
                             f"{P01.CV_LABELS[best[2]]}, {P01.STD_LABELS[best[3]]}")
    metrics("p01.best", grid[best])
    voice = [k for k in order if k[0] == "voice"]
    n.count("p01.voice.first_rank", order.index(voice[0]) + 1)
    metrics("p01.voice.best", grid[voice[0]])

    def mean_eer(keys) -> float:
        return statistics.mean(grid[k]["mean_eer"] for k in keys)

    # Standardization: std against raw over the 28 (source, text, cv) pairs.
    pairs = [(s, t, c) for s in sources for t in ("dep", "indep") for c in ("flat", "nested")]
    n.count("p01.std.pairs", len(pairs))
    n.count("p01.std.better", sum(1 for p in pairs
                                  if grid[p + ("std",)]["mean_eer"] < grid[p + ("raw",)]["mean_eer"]))
    n.num("p01.std.mean.std", mean_eer(p + ("std",) for p in pairs))
    n.num("p01.std.mean.raw", mean_eer(p + ("raw",) for p in pairs))
    for group, members in (("voice", ["voice"]), ("eegfusion", [s for s in sources if s != "voice"])):
        sub = [p for p in pairs if p[0] in members]
        n.num(f"p01.std.{group}.std", mean_eer(p + ("std",) for p in sub))
        n.num(f"p01.std.{group}.raw", mean_eer(p + ("raw",) for p in sub))
        raws = [grid[p + ("raw",)]["mean_eer"] for p in sub]
        n.num(f"p01.std.{group}.raw.min", min(raws))
        n.num(f"p01.std.{group}.raw.max", max(raws))

    # Flat against nested CV, standardized, over the 14 (source, text) pairs.
    cells = [(s, t) for s in sources for t in ("dep", "indep")]
    n.count("p01.cv.pairs", len(cells))
    n.count("p01.cv.flat_better", sum(1 for c in cells if grid[c + ("flat", "std")]["mean_eer"]
                                      < grid[c + ("nested", "std")]["mean_eer"]))
    n.num("p01.cv.mean.flat", mean_eer(c + ("flat", "std") for c in cells))
    n.num("p01.cv.mean.nested", mean_eer(c + ("nested", "std") for c in cells))

    # Seen against unseen phrases, flat CV, standardized, per source.
    n.count("p01.text.sources", len(sources))
    seen_better = [s for s in sources if grid[(s, "dep", "flat", "std")]["mean_eer"]
                   < grid[(s, "indep", "flat", "std")]["mean_eer"]]
    n.count("p01.text.seen_better", len(seen_better))
    n.num("p01.text.mean.seen", mean_eer((s, "dep", "flat", "std") for s in sources))
    n.num("p01.text.mean.unseen", mean_eer((s, "indep", "flat", "std") for s in sources))
    deltas = [grid[(s, "indep", "flat", "std")]["mean_eer"] - grid[(s, "dep", "flat", "std")]["mean_eer"]
              for s in sources]
    n.num("p01.text.delta.min", min(deltas))
    n.num("p01.text.delta.max", max(deltas))

    # Controls: the DSNN against its twin and against no network, flat, standardized.
    n.count("p01.ctrl.cells", len(cells))
    n.count("p01.ctrl.dsnn_better_ann", sum(1 for c in cells if grid[c + ("flat", "std")]["mean_eer"]
                                            < sets["ann"][c]["mean_eer"]))
    n.count("p01.ctrl.dsnn_better_cosine", sum(1 for c in cells if grid[c + ("flat", "std")]["mean_eer"]
                                               < sets["cosine"][c]["mean_eer"]))
    diffs = [grid[c + ("flat", "std")]["mean_eer"] - sets["ann"][c]["mean_eer"] for c in cells]
    n.num("p01.ctrl.dsnn_minus_ann.min", min(diffs))
    n.num("p01.ctrl.dsnn_minus_ann.max", max(diffs))
    n.num("p01.ctrl.dsnn_minus_ann.mean", statistics.mean(diffs))
    n.num("p01.ctrl.mean.dsnn", mean_eer(c + ("flat", "std") for c in cells))
    n.num("p01.ctrl.mean.ann", statistics.mean(sets["ann"][c]["mean_eer"] for c in cells))
    n.num("p01.ctrl.mean.cosine", statistics.mean(sets["cosine"][c]["mean_eer"] for c in cells))

    # Energy: nJ per test sample of the classifier, and the DSNN/ANN ratio under every check.
    ratios: dict[str, list[float]] = {k: [] for k, _ in P01.ENERGY_CHECKS}
    slots_seen: set[int] = set()
    for s in sources:
        d = grid[(s, "dep", "flat", "std")]["energy"]
        a = sets["ann"][(s, "dep")]["energy"]
        n.num(f"p01.energy.{s}.dsnn.nj", d["nj"], 0)
        n.num(f"p01.energy.{s}.ann.nj", a["nj"], 0)
        n.num(f"p01.energy.{s}.spikes", d["spikes"], 0)
        slots = dsnn_spike_slots(grid[(s, "dep", "flat", "std")]["profile"])
        slots_seen.add(slots)
        n.num(f"p01.energy.{s}.spike.share", 100 * d["spikes"] / slots, 0)
        u = grid[(s, "indep", "flat", "std")]["energy"]
        b = sets["ann"][(s, "indep")]["energy"]
        for k, _ in P01.ENERGY_CHECKS:
            ratios[k] += [d[k] / a[k], u[k] / b[k]]  # the ranges cover both text modes
            n.num(f"p01.energy.{s}.ratio.{k}", d[k] / a[k], 2)
    if len(slots_seen) != 1:
        fail(f"the DSNN cells have different spike capacities {sorted(slots_seen)}; "
             "the thesis quotes one denominator")
    n.count("p01.dsnn.spike.slots", slots_seen.pop())
    for k, vals in ratios.items():
        n.num(f"p01.energy.ratio.{k}.min", min(vals), 2)
        n.num(f"p01.energy.ratio.{k}.max", max(vals), 2)
    every = [r for vals in ratios.values() for r in vals]
    n.num("p01.energy.ratio.all.min", min(every), 2)
    n.num("p01.energy.ratio.all.max", max(every), 2)
    n.count("p01.energy.dsnn_cheaper", sum(1 for r in every if r < 1))

    # Dysphonia: the rise of the EER from the clean cell to the full whisper.
    for (src, scope) in sorted({(k[0], k[1]) for k in sets["dysph"]}):
        clean = grid[(src, "dep", "flat", "std")]["mean_eer"]
        full = sets["dysph"][(src, scope, 100)]["mean_eer"]
        n.num(f"p01.dysph.{src}.{scope}.rise", full - clean)

    # Extractor families through the same classifier (Question 3).
    cmp_cells = sorted({(k[0], k[1]) for k in sets["cmp"]})
    n.count("p01.cmp.cells", len(cmp_cells))
    for fam in ("ae", "pca"):
        n.count(f"p01.cmp.hc_better_{fam}",
                sum(1 for c in cmp_cells
                    if sets["cmp"][c + ("hc",)]["mean_eer"] < sets["cmp"][c + (fam,)]["mean_eer"]))
        diffs = [sets["cmp"][c + (fam,)]["mean_eer"] - sets["cmp"][c + ("hc",)]["mean_eer"]
                 for c in cmp_cells]
        n.num(f"p01.cmp.{fam}_minus_hc.min", min(diffs))
        n.num(f"p01.cmp.{fam}_minus_hc.max", max(diffs))
    for fam in FAMILIES:
        vals = [sets["cmp"][c + (fam,)]["mean_eer"] for c in cmp_cells]
        n.num(f"p01.cmp.{fam}.min", min(vals))
        n.num(f"p01.cmp.{fam}.max", max(vals))
    n.count("p01.cmp.pca_better_ae",
            sum(1 for c in cmp_cells
                if sets["cmp"][c + ("pca",)]["mean_eer"] < sets["cmp"][c + ("ae",)]["mean_eer"]))


def significance(n: Numbers, results: pathlib.Path, sig: str = "sig", group_key: str = "siggroup",
                 tag: str = "p01", splits: tuple = (("ctrl", ("ann", "cosine")),
                                                     ("cmp", ("cmp-ae", "cmp-pca"))),
                 script: str = "03_thesis_phase01_significance.sh") -> None:
    """Keys of every significance_*.csv in `results`: <sig>.<file stem>.<condition>.<col> and
    <group_key>.<family>.*. Coretto: sig / siggroup / p01; BIOMEX-DB: bxsig / bxsiggroup / bx01."""
    files = sorted(results.glob("significance_*.csv"))
    if not files:
        fail(f"no significance_*.csv in {results}; run {script} first")
    groups: dict[str, list[dict]] = {}
    for path in files:
        stem = path.stem[len("significance_"):]
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            fail(f"{path} has no comparison rows")
        # The family is the stem up to its first "_" (03_thesis_phase01_significance.sh).
        groups.setdefault(stem.split("_")[0], []).extend(rows)
        for r in rows:
            cond = r["condition"].replace(f"e05_{tag}_", "")
            prefix = f"{sig}.{stem}.{cond}"
            n.num(f"{prefix}.delta", float(r["delta_mean"]))
            n.num(f"{prefix}.d", float(r["cohens_d"]), 2)
            n.num(f"{prefix}.p", float(r["p_value"]), 3)
            n.num(f"{prefix}.pholm", float(r["p_holm"]), 3)
        n.count(f"{sig}.{stem}.n", len(rows))
        n.count(f"{sig}.{stem}.significant", sum(1 for r in rows if float(r["p_holm"]) < _ALPHA))
        n.num(f"{sig}.{stem}.pholm.min", min(float(r["p_holm"]) for r in rows), 3)
        n.num(f"{sig}.{stem}.p.min", min(float(r["p_value"]) for r in rows), 3)
        n.num(f"{sig}.{stem}.d.min", min(float(r["cohens_d"]) for r in rows), 2)
        n.num(f"{sig}.{stem}.d.max", max(float(r["cohens_d"]) for r in rows), 2)

    def summary(prefix: str, rows: list[dict]) -> None:
        n.count(f"{prefix}.n", len(rows))
        n.count(f"{prefix}.significant", sum(1 for r in rows if float(r["p_holm"]) < _ALPHA))
        n.count(f"{prefix}.nominal", sum(1 for r in rows if float(r["p_value"]) < _ALPHA))
        n.num(f"{prefix}.pholm.min", min(float(r["p_holm"]) for r in rows), 3)
        n.num(f"{prefix}.p.min", min(float(r["p_value"]) for r in rows), 3)
        n.num(f"{prefix}.p.max", max(float(r["p_value"]) for r in rows), 3)

    for group, rows in groups.items():
        summary(f"{group_key}.{group}", rows)
    # Within the controls and the extractor comparison, the two kinds of contrast apart.
    for group, kinds in splits:
        if group not in groups:
            fail(f"no significance family {group!r}")
        for kind in kinds:
            rows = [r for r in groups[group] if f"_{tag}_{kind}_" in r["condition"]]
            if not rows:
                fail(f"no {kind} rows in the {group} significance family")
            summary(f"{group_key}.{group}.{kind.replace('cmp-', '')}", rows)
            # Which way the significant ones go: a positive delta is the condition's EER
            # above the reference's (the reference better).
            n.count(f"{group_key}.{group}.{kind.replace('cmp-', '')}.significant_ref_better",
                    sum(1 for r in rows if float(r["p_holm"]) < _ALPHA
                        and float(r["delta_mean"]) > 0))


def biomex(n: Numbers, profiles: pathlib.Path, results: pathlib.Path,
           co_profiles: pathlib.Path, co_results: pathlib.Path) -> None:
    """The BIOMEX-DB replication: bx.<kind>.<source>.<text>.<m>, its comparison with the same
    Coretto cell (bx.vs.*), and its significance families (bxsig.*, bxsiggroup.*)."""
    sets = BX.collect(profiles, results, "fixed")
    co = P01.collect(co_profiles, co_results, "fixed")

    def metrics(prefix: str, run: dict) -> None:
        n.num(f"{prefix}.eer", run["mean_eer"])
        n.num(f"{prefix}.auc", run["mean_auc"])
        n.num(f"{prefix}.eersd", run["std_eer"])

    for kind in ("grid", "ann", "cosine"):
        for (src, text), run in sets[kind].items():
            metrics(f"bx.{'dsnn' if kind == 'grid' else kind}.{src}.{text}", run)
    for (src, scope, level), run in sets["dysph"].items():
        metrics(f"bx.dysph.{src}.{scope}.{level}", run)
    for kind, runs in sets.items():
        n.count(f"bx.n.{kind}", len(runs))
    n.count("bx.n.total", sum(len(r) for r in sets.values()))
    n.count("bx.n.units", sum(r["n_reps"] for runs in sets.values() for r in runs.values()))

    grid = sets["grid"]
    cells = [(s, t) for s in BX.SOURCES for t in ("dep", "indep")]
    n.count("bx.cells", len(cells))
    order = sorted(cells, key=lambda c: grid[c]["mean_eer"])
    n.text("bx.best.label", f"{P01.SOURCE_LABELS[order[0][0]]}, {P01.TEXT_LABELS[order[0][1]]}")
    metrics("bx.best", grid[order[0]])
    n.text("bx.worst.label", f"{P01.SOURCE_LABELS[order[-1][0]]}, {P01.TEXT_LABELS[order[-1][1]]}")
    metrics("bx.worst", grid[order[-1]])
    co_order = sorted(cells, key=lambda c: co["grid"][c + ("flat", "std")]["mean_eer"])
    n.count("bx.same_best_as_coretto", int(order[0] == co_order[0]))
    n.count("bx.same_worst_as_coretto", int(order[-1] == co_order[-1]))
    diffs = [grid[c]["mean_eer"] - co["grid"][c + ("flat", "std")]["mean_eer"] for c in cells]
    n.num("bx.vs.coretto.diff.min", min(diffs))
    n.num("bx.vs.coretto.diff.max", max(diffs))
    n.num("bx.vs.coretto.absdiff.mean", statistics.mean(abs(d) for d in diffs))
    n.count("bx.vs.coretto.lower", sum(1 for d in diffs if d < 0))
    n.num("bx.mean.dsnn", statistics.mean(grid[c]["mean_eer"] for c in cells))
    n.num("bx.coretto.mean.dsnn", statistics.mean(co["grid"][c + ("flat", "std")]["mean_eer"]
                                                  for c in cells))
    n.num("bx.mean.ann", statistics.mean(sets["ann"][c]["mean_eer"] for c in cells))
    n.num("bx.mean.cosine", statistics.mean(sets["cosine"][c]["mean_eer"] for c in cells))
    n.count("bx.ctrl.dsnn_better_cosine",
            sum(1 for c in cells if grid[c]["mean_eer"] < sets["cosine"][c]["mean_eer"]))
    voice = [c for c in order if c[0] == "voice"]
    n.count("bx.voice.first_rank", order.index(voice[0]) + 1)
    ratios = [grid[c]["nj"] / sets["ann"][c]["nj"] for c in cells]
    n.num("bx.energy.ratio.min", min(ratios), 2)
    n.num("bx.energy.ratio.max", max(ratios), 2)
    n.count("bx.energy.dsnn_cheaper", sum(1 for r in ratios if r < 1))
    for (src, scope) in sorted({(k[0], k[1]) for k in sets["dysph"]}):
        n.num(f"bx.dysph.{src}.{scope}.rise",
              sets["dysph"][(src, scope, 100)]["mean_eer"] - grid[(src, "dep")]["mean_eer"])
    significance(n, results, sig="bxsig", group_key="bxsiggroup", tag="bx01",
                 splits=(("ctrl", ("ann", "cosine")),),
                 script="04_thesis_biomex_significance.sh")


VOICE_BASED = ("voice", "earlypron", "earlyimag", "latepron", "lateimag")   # use the voice extractor
EEG_SIGNALS = ("eegpron", "eegimag")


def selection_summary(n: Numbers, prefix: str, sets: dict) -> None:
    """How stable the per-fold choices are (protocol §2: reported, not hidden), over the DSNN,
    ANN and cosine cells: <prefix>.sel.<voice|eeg>.extractors.min|max (distinct extractors the
    15 folds of one cell chose), .mode.label (the most-chosen extractor, when every cell of the
    group agrees on it) and .mode.folds.min|max (how many folds chose it); .sel.voice.c1only
    (1 if every extractor any voice-based fold chose is a non-cepstral handcrafted one);
    .sel.grid.points.min|max (distinct grid points over the 15 folds of a network cell)."""
    cells = [(k, r) for kind in ("grid", "ann", "cosine") for k, r in sets[kind].items()]
    groups = {"voice": [r for k, r in cells if k[0] in VOICE_BASED],
              "eeg": [r for k, r in cells if k[0] in EEG_SIGNALS]}
    for group, runs in groups.items():
        if not runs:
            fail(f"{prefix}: no {group} cell to summarize the per-fold choices of")
        distinct = [len({c["extractor"] for c in r["choices"]}) for r in runs]
        n.count(f"{prefix}.sel.{group}.extractors.min", min(distinct))
        n.count(f"{prefix}.sel.{group}.extractors.max", max(distinct))
        modes, tops = set(), []
        for r in runs:
            counts: dict[str, int] = {}
            for c in r["choices"]:
                counts[c["extractor"]] = counts.get(c["extractor"], 0) + 1
            top = max(counts.values())
            modes |= {e for e, k in counts.items() if k == top}
            tops.append(top)
        if len(modes) == 1:
            n.text(f"{prefix}.sel.{group}.mode.label", modes.pop())
        n.count(f"{prefix}.sel.{group}.mode.folds.min", min(tops))
        n.count(f"{prefix}.sel.{group}.mode.folds.max", max(tops))
        n.count(f"{prefix}.sel.{group}.folds", len(runs[0]["choices"]))
        # Every (cell, fold) choice of the group: how many took the group's mode, and which
        # other extractors were taken (ch. 9 quotes them when the folds do not all agree).
        every = [c["extractor"] for r in runs for c in r["choices"]]
        n.count(f"{prefix}.sel.{group}.choices", len(every))
        if f"{prefix}.sel.{group}.mode.label" in n.values:
            mode = n.values[f"{prefix}.sel.{group}.mode.label"][1]
            n.count(f"{prefix}.sel.{group}.mode.choices", sum(e == mode for e in every))
            others = sorted({e for e in every if e != mode})
            n.count(f"{prefix}.sel.{group}.others.n", len(others))
            n.text(f"{prefix}.sel.{group}.others", ", ".join(others) if others else "---")
    alone = [c["extractor"] for c in sets["grid"][("voice", "dep")]["choices"]]  # the voice alone, seen stimuli, DSNN
    for family, mine in (("ae", lambda e: e.startswith(("ANN-AE", "SNN-AE"))), ("pca", lambda e: e.startswith("PCA"))):
        n.count(f"{prefix}.sel.voicealone.{family}", sum(mine(e) for e in alone))
    n.count(f"{prefix}.sel.voicealone.hc", sum(e.endswith(("(c1)", "(c2)")) for e in alone))
    chosen = {c["extractor"] for r in groups["voice"] for c in r["choices"]}
    n.count(f"{prefix}.sel.voice.distinct", len(chosen))
    n.count(f"{prefix}.sel.voice.c1only", int(all(e.endswith("(c1)") for e in chosen)))
    points = [len({c["grid"] for c in r["choices"]}) for kind in ("grid", "ann")
              for r in sets[kind].values()]
    n.count(f"{prefix}.sel.grid.points.min", min(points))
    n.count(f"{prefix}.sel.grid.points.max", max(points))


def perfold(n: Numbers, profiles: pathlib.Path, results: pathlib.Path,
            fixed_profiles: pathlib.Path, fixed_results: pathlib.Path) -> dict:
    """The per-fold protocol on Coretto (profiles/perfold, the primary result): pf01.* with the
    layout of p01.* minus the CV and standardization axes (one cell per source and text mode),
    the stability of the choices (pf01.sel.*) and the comparison with the fixed configuration
    (pf01.vsfixed.*, against the flat, standardized fixed cell it mirrors). Returns the sets
    (pfbiomex compares with them)."""
    sets = P01.with_protocol(P01.collect(profiles, results, "per-fold"), "per-fold")
    fixed = P01.with_protocol(P01.collect(fixed_profiles, fixed_results, "fixed"), "fixed")
    kinds = [k for k in sets if k != "protocol"]

    def metrics(prefix: str, run: dict) -> None:
        n.num(f"{prefix}.eer", run["mean_eer"])
        n.num(f"{prefix}.auc", run["mean_auc"])
        n.num(f"{prefix}.eersd", run["std_eer"])
        n.num(f"{prefix}.aucsd", run["std_auc"])

    grid = sets["grid"]
    sources = P01.SOURCE_ORDER
    cells = [(s, t) for s in sources for t in ("dep", "indep")]
    if sorted(grid) != sorted(cells):
        fail(f"per-fold grid cells {sorted(grid)} are not the {len(cells)} (source, text) cells")
    order = sorted(cells, key=lambda k: grid[k]["mean_eer"])
    for rank, key in enumerate(order, start=1):
        metrics("pf01.grid." + ".".join(key), grid[key])
        n.count("pf01.grid." + ".".join(key) + ".rank", rank)
    for kind in ("ann", "cosine"):
        for key, run in sets[kind].items():
            metrics(f"pf01.{kind}." + ".".join(key), run)
    for (src, scope, level), run in sets["dysph"].items():
        metrics(f"pf01.dysph.{src}.{scope}.{level}", run)
    for (src, text, fam), run in sets["cmp"].items():
        metrics(f"pf01.cmp.{src}.{text}.{fam}", run)
    for kind in kinds:
        n.count(f"pf01.n.{kind}", len(sets[kind]))
    n.count("pf01.n.total", sum(len(sets[k]) for k in kinds))
    n.count("pf01.n.units", sum(r["n_reps"] for k in kinds for r in sets[k].values()))
    n.count("pf01.cells", len(cells))
    every = [(k, key, r) for k in kinds for key, r in sets[k].items()]
    low = min(every, key=lambda e: e[2]["mean_eer"])
    n.num("pf01.min.eer", low[2]["mean_eer"])

    best = order[0]
    n.text("pf01.best.label", f"{P01.SOURCE_LABELS[best[0]]}, {P01.TEXT_LABELS[best[1]]}")
    metrics("pf01.best", grid[best])
    voice = [k for k in order if k[0] == "voice"]
    n.count("pf01.voice.first_rank", order.index(voice[0]) + 1)

    def mean_eer(table: dict, keys) -> float:
        return statistics.mean(table[k]["mean_eer"] for k in keys)

    # Seen against unseen phrases, per source.
    n.count("pf01.text.sources", len(sources))
    n.count("pf01.text.seen_better", sum(1 for s in sources
                                         if grid[(s, "dep")]["mean_eer"] < grid[(s, "indep")]["mean_eer"]))
    n.num("pf01.text.mean.seen", mean_eer(grid, ((s, "dep") for s in sources)))
    n.num("pf01.text.mean.unseen", mean_eer(grid, ((s, "indep") for s in sources)))
    deltas = [grid[(s, "indep")]["mean_eer"] - grid[(s, "dep")]["mean_eer"] for s in sources]
    n.num("pf01.text.delta.min", min(deltas))
    n.num("pf01.text.delta.max", max(deltas))

    # Controls: the DSNN against its twin (same search) and against no network.
    n.count("pf01.ctrl.dsnn_better_ann", sum(1 for c in cells
                                             if grid[c]["mean_eer"] < sets["ann"][c]["mean_eer"]))
    n.count("pf01.ctrl.dsnn_better_cosine", sum(1 for c in cells
                                                if grid[c]["mean_eer"] < sets["cosine"][c]["mean_eer"]))
    diffs = [grid[c]["mean_eer"] - sets["ann"][c]["mean_eer"] for c in cells]
    n.num("pf01.ctrl.dsnn_minus_ann.min", min(diffs))
    n.num("pf01.ctrl.dsnn_minus_ann.max", max(diffs))
    n.num("pf01.ctrl.dsnn_minus_ann.mean", statistics.mean(diffs))
    for kind, table in (("dsnn", grid), ("ann", sets["ann"]), ("cosine", sets["cosine"])):
        n.num(f"pf01.ctrl.mean.{kind}", mean_eer(table, cells))

    # Energy (nJ per test sample, mean over the folds' chosen networks), DSNN/ANN per check.
    ratios: dict[str, list[float]] = {k: [] for k, _ in P01.ENERGY_CHECKS}
    for s in sources:
        d, a = grid[(s, "dep")]["energy"], sets["ann"][(s, "dep")]["energy"]
        n.num(f"pf01.energy.{s}.dsnn.nj", d["nj"], 0)
        n.num(f"pf01.energy.{s}.ann.nj", a["nj"], 0)
        n.num(f"pf01.energy.{s}.spikes", d["spikes"], 0)
        u, b = grid[(s, "indep")]["energy"], sets["ann"][(s, "indep")]["energy"]
        for k, _ in P01.ENERGY_CHECKS:
            ratios[k] += [d[k] / a[k], u[k] / b[k]]  # the ranges cover both text modes
            n.num(f"pf01.energy.{s}.ratio.{k}", d[k] / a[k], 2)
    for k, vals in ratios.items():
        n.num(f"pf01.energy.ratio.{k}.min", min(vals), 2)
        n.num(f"pf01.energy.ratio.{k}.max", max(vals), 2)
    flat = [r for vals in ratios.values() for r in vals]
    n.num("pf01.energy.ratio.all.min", min(flat), 2)
    n.num("pf01.energy.ratio.all.max", max(flat), 2)
    n.count("pf01.energy.dsnn_cheaper", sum(1 for r in flat if r < 1))
    n.count("pf01.energy.ops_cheaper", sum(1 for r in ratios["ops_nj"] if r < 1))

    # Dysphonia: the rise of the EER from the clean cell to the full whisper.
    for (src, scope) in sorted({(k[0], k[1]) for k in sets["dysph"]}):
        n.num(f"pf01.dysph.{src}.{scope}.rise",
              sets["dysph"][(src, scope, 100)]["mean_eer"] - grid[(src, "dep")]["mean_eer"])

    # Extractor families through the same classifier, each the fold's best of its family.
    cmp_cells = sorted({(k[0], k[1]) for k in sets["cmp"]})
    n.count("pf01.cmp.cells", len(cmp_cells))
    cm = sets["cmp"]
    for fam in ("ae", "pca"):
        n.count(f"pf01.cmp.hc_better_{fam}",
                sum(1 for c in cmp_cells if cm[c + ("hc",)]["mean_eer"] < cm[c + (fam,)]["mean_eer"]))
        d = [cm[c + (fam,)]["mean_eer"] - cm[c + ("hc",)]["mean_eer"] for c in cmp_cells]
        n.num(f"pf01.cmp.{fam}_minus_hc.min", min(d))
        n.num(f"pf01.cmp.{fam}_minus_hc.max", max(d))
    for fam in FAMILIES:
        vals = [cm[c + (fam,)]["mean_eer"] for c in cmp_cells]
        n.num(f"pf01.cmp.{fam}.min", min(vals))
        n.num(f"pf01.cmp.{fam}.max", max(vals))
    n.count("pf01.cmp.pca_better_ae",
            sum(1 for c in cmp_cells if cm[c + ("pca",)]["mean_eer"] < cm[c + ("ae",)]["mean_eer"]))
    n.count("pf01.cmp.ae_better_pca",
            sum(1 for c in cmp_cells if cm[c + ("ae",)]["mean_eer"] < cm[c + ("pca",)]["mean_eer"]))
    # Which autoencoder the folds of the comparison chose: the ANN-AE or the SNN-AE.
    ae_choices = {sig: [c["extractor"] for (s, _t, fam), r in cm.items() if fam == "ae" and s == sig
                        for c in r["choices"]] for sig in SIGNALS}
    n.count("pf01.cmp.ae.folds", sum(len(v) for v in ae_choices.values()))
    n.count("pf01.cmp.ae.snn", sum(e.startswith("SNN-AE") for v in ae_choices.values() for e in v))
    for sig, v in ae_choices.items():
        n.count(f"pf01.cmp.ae.snn.{sig}", sum(e.startswith("SNN-AE") for e in v))
        n.count(f"pf01.cmp.ae.folds.{sig}", len(v))

    selection_summary(n, "pf01", sets)

    # Against the fixed configuration (descriptive: no test is declared for it).
    groups = {"voice": ["voice"], "eeg": list(EEG_SIGNALS),
              "fusion": [s for s in sources if s not in ("voice",) + EEG_SIGNALS]}
    for kind, pf, fx in (("dsnn", grid, None), ("ann", sets["ann"], fixed["ann"]),
                         ("cosine", sets["cosine"], fixed["cosine"])):
        diff = {}
        for c in cells:
            ref = P01.dsnn_cell(fixed, c[0], c[1], "vs fixed") if fx is None \
                else P01.require(fx, c, f"vs fixed ({kind})")
            diff[c] = pf[c]["mean_eer"] - ref["mean_eer"]
            n.num(f"pf01.vsfixed.{kind}.{c[0]}.{c[1]}.diff", diff[c])
            n.num(f"pf01.vsfixed.{kind}.{c[0]}.{c[1]}.size", abs(diff[c]))  # for "caiu 0,0085": the verb carries the sign
        n.num(f"pf01.vsfixed.{kind}.diff.min", min(diff.values()))
        n.num(f"pf01.vsfixed.{kind}.diff.max", max(diff.values()))
        for g, members in groups.items():
            sub = [diff[c] for c in cells if c[0] in members]
            n.count(f"pf01.vsfixed.{kind}.{g}.n", len(sub))
            n.count(f"pf01.vsfixed.{kind}.{g}.up", sum(1 for x in sub if x > 0))
            n.count(f"pf01.vsfixed.{kind}.{g}.down", sum(1 for x in sub if x < 0))
            n.num(f"pf01.vsfixed.{kind}.{g}.mean", statistics.mean(sub))
            n.num(f"pf01.vsfixed.{kind}.{g}.meansize", abs(statistics.mean(sub)))
            n.num(f"pf01.vsfixed.{kind}.{g}.min", min(sub))
            n.num(f"pf01.vsfixed.{kind}.{g}.max", max(sub))
    return sets


def _read_dysph_pholm(results: pathlib.Path) -> list[float]:
    """p_Holm of every comparison of clean voice and full whisper on BIOMEX-DB (11_thesis_pfbiomex_significance.sh)."""
    return [float(r["p_holm"]) for f in sorted(results.glob("significance_dysph_*.csv"))
            for r in csv.DictReader(f.open(newline="", encoding="utf-8"))]


def pfbiomex(n: Numbers, profiles: pathlib.Path, results: pathlib.Path, co: dict) -> None:
    """The BIOMEX-DB replication under the per-fold protocol (profiles/pfbiomex): pfbx.* with the
    layout of bx.*, each cell compared with the Coretto PER-FOLD cell (`co`, from perfold()),
    the stability of the choices (pfbx.sel.*) and its significance (pfbxsig.*, pfbxsiggroup.*)."""
    sets = P01.with_protocol(BX.collect(profiles, results, "per-fold"), "per-fold")

    def metrics(prefix: str, run: dict) -> None:
        n.num(f"{prefix}.eer", run["mean_eer"])
        n.num(f"{prefix}.auc", run["mean_auc"])
        n.num(f"{prefix}.eersd", run["std_eer"])

    kinds = [k for k in sets if k != "protocol"]
    for kind in ("grid", "ann", "cosine"):
        for (src, text), run in sets[kind].items():
            metrics(f"pfbx.{'dsnn' if kind == 'grid' else kind}.{src}.{text}", run)
    for (src, scope, level), run in sets["dysph"].items():
        metrics(f"pfbx.dysph.{src}.{scope}.{level}", run)
    for kind in kinds:
        n.count(f"pfbx.n.{kind}", len(sets[kind]))
    n.count("pfbx.n.total", sum(len(sets[k]) for k in kinds))
    n.count("pfbx.n.units", sum(r["n_reps"] for k in kinds for r in sets[k].values()))

    grid = sets["grid"]
    cells = [(s, t) for s in BX.SOURCES for t in ("dep", "indep")]
    n.count("pfbx.cells", len(cells))
    order = sorted(cells, key=lambda c: grid[c]["mean_eer"])
    n.text("pfbx.best.label", f"{P01.SOURCE_LABELS[order[0][0]]}, {P01.TEXT_LABELS[order[0][1]]}")
    metrics("pfbx.best", grid[order[0]])
    n.text("pfbx.worst.label", f"{P01.SOURCE_LABELS[order[-1][0]]}, {P01.TEXT_LABELS[order[-1][1]]}")
    metrics("pfbx.worst", grid[order[-1]])
    co_order = sorted(cells, key=lambda c: co["grid"][c]["mean_eer"])
    n.text("pfbx.coretto.best.label",
           f"{P01.SOURCE_LABELS[co_order[0][0]]}, {P01.TEXT_LABELS[co_order[0][1]]}")
    n.text("pfbx.coretto.worst.label",
           f"{P01.SOURCE_LABELS[co_order[-1][0]]}, {P01.TEXT_LABELS[co_order[-1][1]]}")
    n.num("pfbx.coretto.best.eer", co["grid"][co_order[0]]["mean_eer"])
    n.num("pfbx.coretto.worst.eer", co["grid"][co_order[-1]]["mean_eer"])
    n.count("pfbx.same_best_as_coretto", int(order[0] == co_order[0]))
    n.count("pfbx.same_worst_as_coretto", int(order[-1] == co_order[-1]))
    diffs = [grid[c]["mean_eer"] - co["grid"][c]["mean_eer"] for c in cells]
    n.num("pfbx.vs.coretto.diff.min", min(diffs))
    n.num("pfbx.vs.coretto.diff.max", max(diffs))
    n.num("pfbx.vs.coretto.absdiff.mean", statistics.mean(abs(d) for d in diffs))
    n.count("pfbx.vs.coretto.lower", sum(1 for d in diffs if d < 0))
    n.num("pfbx.mean.dsnn", statistics.mean(grid[c]["mean_eer"] for c in cells))
    n.num("pfbx.coretto.mean.dsnn", statistics.mean(co["grid"][c]["mean_eer"] for c in cells))
    n.num("pfbx.mean.ann", statistics.mean(sets["ann"][c]["mean_eer"] for c in cells))
    n.num("pfbx.mean.cosine", statistics.mean(sets["cosine"][c]["mean_eer"] for c in cells))
    n.count("pfbx.ctrl.dsnn_better_cosine",
            sum(1 for c in cells if grid[c]["mean_eer"] < sets["cosine"][c]["mean_eer"]))
    voice = [c for c in order if c[0] == "voice"]
    n.count("pfbx.voice.first_rank", order.index(voice[0]) + 1)
    ratios = [grid[c]["nj"] / sets["ann"][c]["nj"] for c in cells]
    n.num("pfbx.energy.ratio.min", min(ratios), 2)
    n.num("pfbx.energy.ratio.max", max(ratios), 2)
    n.count("pfbx.energy.dsnn_cheaper", sum(1 for r in ratios if r < 1))
    for (src, scope) in sorted({(k[0], k[1]) for k in sets["dysph"]}):
        n.num(f"pfbx.dysph.{src}.{scope}.rise",
              sets["dysph"][(src, scope, 100)]["mean_eer"] - grid[(src, "dep")]["mean_eer"])
    worse = [s for s in _read_dysph_pholm(results) if s < _ALPHA]
    n.count("pfbx.dysph.significant", len(worse))
    n.num("pfbx.dysph.pholm.bound", 10.0 ** math.ceil(math.log10(max(worse))), -math.ceil(math.log10(max(worse))))
    n.num("pfbx.dysph.eer.min", min(r["mean_eer"] for (_s, _sc, level), r in sets["dysph"].items() if level == 100))
    selection_summary(n, "pfbx", sets)
    significance(n, results, sig="pfbxsig", group_key="pfbxsiggroup", tag="pfbx01",
                 splits=(("ctrl", ("ann", "cosine")),),
                 script="11_thesis_pfbiomex_significance.sh")


def _holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjusted p (the procedure of thesis_cross_profile_significance)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        out[key] = running
    return out


def _paired_p(results: pathlib.Path, first: str, second: str) -> float:
    """p of the EER of two configurations paired by (repetition, fold), which share the outer folds'
    speakers: Nadeau-Bengio corrected t (n_test/n_train = 1/(k-1)), before Holm."""
    from scipy import stats

    folds = {}
    for tag in (first, second):
        files = sorted(results.glob(f"e05_e05_{tag}_rep*_metrics.csv"))
        if not files:
            fail(f"no metrics of {tag} in {results}")
        vals = {}
        for f in files:
            rep = int(re.search(r"_rep(\d+)_metrics", f.name).group(1))
            with f.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    vals[(rep, int(r["fold"]))] = float(r["eer"])
        folds[tag] = vals
    if set(folds[first]) != set(folds[second]):
        fail(f"{first} and {second} hold different (repetition, fold) sets")
    keys = sorted(folds[first])
    d = [folds[second][k] - folds[first][k] for k in keys]
    k_folds = len({k[1] for k in keys})
    t = statistics.mean(d) / math.sqrt((1.0 / len(d) + 1.0 / (k_folds - 1)) * statistics.variance(d))
    return float(2.0 * stats.t.sf(abs(t), df=len(d) - 1))


def perfold_paired(n: Numbers, results: pathlib.Path) -> None:
    """Tests of the first base outside the declared families (pfsens.*): the text mode paired by fold, beside
    its declared Mann-Whitney, and PCA against the autoencoders."""
    declared = sorted(p.stem[len("significance_text_"):] for p in results.glob("significance_text_*.csv"))
    if not declared:
        fail(f"no significance_text_*.csv in {results}")
    pv = {src: _paired_p(results, f"pf01_dsnn_{src}_dep", f"pf01_dsnn_{src}_indep") for src in declared}
    n.count("pfsens.text.paired.sources", len(pv))
    n.count("pfsens.text.paired.significant", sum(1 for p in _holm(pv).values() if p < _ALPHA))
    n.pvalue("pfsens.text.paired.p.min", min(pv.values()))
    # Question 3 also compares the two automated families, which no declared family of tests does.
    auto = {(s, t): _paired_p(results, f"pf01_cmp-ae_{s}_{t}", f"pf01_cmp-pca_{s}_{t}")
            for s in ("voice", "eegpron", "eegimag") for t in ("dep", "indep")}
    n.count("pfsens.pca_ae.cells", len(auto))
    n.count("pfsens.pca_ae.significant", sum(1 for p in _holm(auto).values() if p < _ALPHA))
    n.pvalue("pfsens.pca_ae.pholm.min", min(_holm(auto).values()))


def pfbiomex_sensitivity(n: Numbers, results: pathlib.Path) -> None:
    """How the two BIOMEX-DB-only differences read under a wider correction (pfbxsens.*).

    The declared families (11_thesis_pfbiomex_significance.sh) apply Holm within each cell: a
    text_<source> family holds ONE comparison, so its p_holm is the raw p, and a ctrl family two.
    This is a sensitivity reading, not a re-declaration: (1) the DSNN-vs-cosine p of the declared
    files, Holm over all cells; (2) the text-mode Mann-Whitney p of the declared files, Holm over
    the sources; (3) the text mode paired by (repetition, fold) -- the two modes share the outer
    folds' speakers and the training set (outer_fold_rows) -- with the Nadeau-Bengio corrected t
    (n_test/n_train = 1/(k-1)), Holm over the sources."""
    cosine = {}
    for path in sorted(results.glob("significance_ctrl_*.csv")):
        with path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if "_cosine_" in r["condition"]:
                    cosine[path.stem] = float(r["p_value"])
    if not cosine:
        fail(f"no DSNN-vs-cosine rows in {results}/significance_ctrl_*.csv")
    adj = _holm(cosine)
    n.count("pfbxsens.cosine.cells", len(cosine))
    n.count("pfbxsens.cosine.significant", sum(1 for p in adj.values() if p < _ALPHA))
    n.pvalue("pfbxsens.cosine.pholm.min", min(adj.values()))

    mw, paired = {}, {}
    for path in sorted(results.glob("significance_text_*.csv")):
        src = path.stem[len("significance_text_"):]
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) != 1:
            fail(f"{path}: {len(rows)} rows; a text family compares seen with unseen phrases once")
        mw[src] = float(rows[0]["p_value"])
        paired[src] = _paired_p(results, f"pfbx01_dsnn_{src}_dep", f"pfbx01_dsnn_{src}_indep")
    for name, pv in (("mw", mw), ("paired", paired)):
        a = _holm(pv)
        n.count(f"pfbxsens.text.{name}.sources", len(pv))
        n.count(f"pfbxsens.text.{name}.significant", sum(1 for p in a.values() if p < _ALPHA))
        n.pvalue(f"pfbxsens.text.{name}.pholm.min", min(a.values()))
        for src, p in a.items():
            n.pvalue(f"pfbxsens.text.{name}.{src}.pholm", p)


def pfbiomex_against_fixed(n: Numbers, fixed: pathlib.Path, per_fold: pathlib.Path) -> None:
    """pfbx.vsfixed.*: the declared comparisons that both BIOMEX-DB protocols have, and how many of each family are significant in
    one of them only. A family is what the file name says: vsvoice, fusion, ctrl, text, dysph."""
    def verdicts(results: pathlib.Path) -> dict:
        found = {}
        for path in sorted(results.glob("significance_*.csv")):
            family = path.stem.removeprefix("significance_")
            with path.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    pair = tuple(re.sub(r"^e05_(pfbx01|bx01)_|_flat_std$", "", r[side]) for side in ("reference", "condition"))
                    found[(family, *pair)] = float(r["p_holm"]) < _ALPHA
        return found
    a, b = verdicts(fixed), verdicts(per_fold)
    if not a or a.keys() != b.keys():
        fail(f"{fixed} and {per_fold} do not have the same comparisons: {sorted(a.keys() ^ b.keys())[:4]}")
    changed = [k for k in a if a[k] != b[k]]
    n.count("pfbx.vsfixed.tests", len(a))
    n.count("pfbx.vsfixed.changed", len(changed))
    for family in ("vsvoice", "fusion", "ctrl", "text", "dysph"):
        for name, only in (("fixedonly", a), ("foldonly", b)):
            n.count(f"pfbx.vsfixed.{family}.{name}", sum(k[0].startswith(family) and only[k] for k in changed))


def world_perfold(n: Numbers, out_dir: pathlib.Path) -> None:
    """Part B of the WORLD analysis (EER, descriptive) under the per-fold protocol
    (world_eer_perfold.csv, 08_ --protocol per-fold): world.pf.<co|bx>.eer.n|sig|absmax|pholm.min
    and world.pf.eer.* over both bases. Part A (the margin) has no per-fold version: it reads one
    extractor per profile, which a per-fold profile does not have."""
    path = out_dir / "world_eer_perfold.csv"
    if not path.is_file():
        fail(f"{path} is missing; run 08_thesis_world_analysis.py --protocol per-fold "
             "--bases coretto2017,biomex2021")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for base, b in WORLD_BASES.items():
        sub = [r for r in rows if r["base"] == base]
        if not sub:
            fail(f"{path} has no {base} rows; run 08_ with --bases coretto2017,biomex2021")
        n.count(f"world.pf.{b}.eer.n", len(sub))
        n.count(f"world.pf.{b}.eer.sig", sum(r["significant"] == "1" for r in sub))
        n.num(f"world.pf.{b}.eer.absmax", max(abs(float(r["delta"])) for r in sub), 3)
        n.num(f"world.pf.{b}.eer.pholm.min", min(float(r["p_holm"]) for r in sub), 3)
    n.count("world.pf.eer.n", len(rows))
    # Holm corrects over the comparisons of one base and source: every level in every scope.
    family = collections.Counter((r["base"], r["source"]) for r in rows)
    n.count("world.pf.eer.family", _only(list(family.values()), "comparisons of each base and source (WORLD)"))
    n.count("world.pf.eer.sig", sum(r["significant"] == "1" for r in rows))
    n.num("world.pf.eer.absmax", max(abs(float(r["delta"])) for r in rows), 3)
    n.num("world.pf.eer.bound", math.ceil(1000 * max(abs(float(r["delta"])) for r in rows)) / 1000, 3)  # "nenhuma passa de": rounds up
    n.num("world.pf.eer.pholm.min", min(float(r["p_holm"]) for r in rows), 3)


def ae_input(n: Numbers, path: pathlib.Path) -> None:
    if not path.is_file():
        fail(f"{path} is missing; run scripts/analysis/thesis_ae_input_reference.py --out {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["signal"] == "chance":
            n.num("aeinput.chance", float(r["accuracy"]), 3)
        elif r["signal"] == "trials":
            n.count("aeinput.trials", int(r["accuracy"]))
        else:
            n.num(f"aeinput.{r['signal']}.{r['input']}.{r['classifier']}", float(r["accuracy"]), 2)


def base_facts(n: Numbers, path: pathlib.Path) -> None:
    if not path.is_file():
        fail(f"{path} is missing; run scripts/analysis/thesis_base_facts.py --out {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] == "count":
                n.count(r["key"], int(r["value"]))
            elif r["kind"] == "num1":
                n.num(r["key"], float(r["value"]), 1)
            elif r["kind"] == "text":
                n.text(r["key"], r["value"])
            else:
                fail(f"{path}: unknown kind {r['kind']!r} for {r['key']}")


EEG_PADDED = next_pow2(CORETTO_EEG_CHANNELS * CORETTO_EEG_SAMPLES_PER_CHANNEL)  # 6 x 4096 samples, next power of two


def eeg_band_power(n: Numbers, path: pathlib.Path) -> None:
    """Where the Coretto EEG power lies (scripts/analysis/thesis_eeg_band_power.py): ch. 2's
    table tab:potenciaEeg and the sentences around it, and the limitation in ch. 5."""
    if not path.is_file():
        fail(f"{path} is missing; run scripts/analysis/thesis_eeg_band_power.py --db <db> --out {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or set(rows[0]) != {"quantity", "at", "value"}:
        fail(f"{path}: expected the columns quantity,at,value (re-run thesis_eeg_band_power.py)")
    for r in rows:
        q, at, v = r["quantity"], r["at"], r["value"]
        if q == "level_db_re_alpha":
            n.num(f"eegpow.level.{at}", float(v), 1)
            n.count(f"eegpow.drop.{at}", int(round(-float(v))))
            n.num(f"eegpow.below.{at}", abs(float(v)), 1)   # "x dB below the alpha band": the same value without the sign
        elif q == "share_pct":
            n.num(f"eegpow.share.{at}", float(v), 1)
        elif q == "trials":
            n.count("eegpow.trials", int(v))
        elif q == "blink_trials":
            n.count("eegpow.blink", int(v))
        elif q == "signal_energy_median":
            if at == "eeg":
                n.num("eegpow.energy.eeg.millions", float(v) / 1e6, 1)
                # Largest entropy a group of the zero-padded EEG can have: log2 of its samples.
                n.count("eegpow.entropy.max", int(math.log2(EEG_PADDED)))
            else:
                n.count(f"eegpow.energy.{at}", int(round(float(v))))
        else:
            fail(f"{path}: unknown quantity {q!r}")


def dysphonia_calibration(n: Numbers, path: pathlib.Path) -> None:
    """The WORLD profiles' calibration (05_thesis_dysphonia_calibration.py)."""
    import json
    if not path.is_file():
        fail(f"{path} is missing; run scripts/pipeline/thesis/05_thesis_dysphonia_calibration.py")
    r = json.loads(path.read_text(encoding="utf-8"))
    n.text("cal.praat", r["praat"])
    n.text("cal.parselmouth", r["parselmouth"])
    n.count("cal.excluded", len(r["excluded"]))
    n.count("cal.tolerance.pct", round(100 * r["tolerance"]))
    total = 0
    for subj, d in r["per_subject"].items():
        k = f"cal.{subj.lower()}"
        total += d["voices"]
        n.count(f"{k}.voices", d["voices"])
        n.num(f"{k}.f0", d["f0_hz_mean"], 0)
        for arm in ("raw", "control"):
            n.num(f"{k}.{arm}.jitter", d[arm]["jitter_pct"], 2)
            n.num(f"{k}.{arm}.shimmer", d[arm]["shimmer_db"], 2)
            n.num(f"{k}.{arm}.hnr", d[arm]["hnr_db"], 1)
        n.num(f"{k}.control.hnrchange", d["control"]["hnr_change_db"], 1)
        n.num(f"{k}.control.rmschange", d["control"]["rms_change_db"], 2)
        n.count(f"{k}.control.rmsok", d["control_within_1dB_rms"])
        n.count(f"{k}.control.hnrok", d["control_within_1_5dB_hnr"])
    n.count("cal.voices", total)
    curves = r["curves"]

    def at(axis, req):
        c = curves[axis]
        return c["mean_measured"][c["request"].index(req)]

    # Read-back ratio: measured / requested in the middle of each sweep.
    n.num("cal.jitter.ratio", at("jitter_pct", 6) / 6, 2)
    n.num("cal.tremor.ratio", at("f0_depth_pct", 6) / 6, 2)
    n.num("cal.shimmer.ceiling", max(curves["shimmer_db"]["mean_measured"]), 2)
    n.num("cal.shimmer.maxreq", max(curves["shimmer_db"]["request"]), 0)
    n.num("cal.diplo.ratio", at("period_alt_pct", 6) / 6, 2)
    # Per speaker, from the rows (calibration.json keeps the mean over both speakers).
    rows_path = path.with_name("measurements.csv")
    if not rows_path.is_file():
        fail(f"{rows_path} is missing; it is written with {path}")
    with rows_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def speaker_ratio(axis, column, subject, request):
        vals = [float(row[column]) for row in rows
                if row["set"] == f"sweep:{axis}" and row["subject"] == subject
                and float(row[f"req_{axis}"]) == request]
        if not vals:
            fail(f"{rows_path}: no {subject} row of the {axis} sweep at request {request}")
        return statistics.mean(vals) / request

    n.num("cal.diplo.s10.ratio", speaker_ratio("period_alt_pct", "alt_period_pct", "S10", 6.0), 2)
    for subj in ("S10", "S03"):
        n.num(f"cal.jitter.{subj.lower()}.ratio",
              speaker_ratio("jitter_pct", "jitter_pct", subj, 6.0), 2)
    for i, lv in enumerate(r["levels"]):
        for axis, target in lv["targets"].items():
            key = f"cal.lv.{lv['profile']}.{axis.replace('_', '')}.{str(target).replace('.', 'p')}"
            if key + ".req" in n.values:
                continue
            n.num(key + ".req", lv["request"][axis], 2)
            within = sum(v["within_tolerance"] for v in lv[axis].values())
            count = sum(v["n"] for v in lv[axis].values())
            n.count(key + ".within", within)
            n.count(key + ".n", count)
    n.count("cal.unreachable", len(r["unreachable_levels"]))
    rates = [b["measured_mean_per_s"] / b["requested_per_s"] for b in r["breaks"]]
    n.num("cal.breaks.ratio.min", min(rates), 2)
    n.num("cal.breaks.ratio.max", max(rates), 2)
    n.num("cal.minutes", r["seconds"] / 60, 0)


def identity_pilot(n: Numbers, path: pathlib.Path) -> None:
    """The identity pilot's verdict (06_thesis_identity_pilot.py)."""
    import json
    if not path.is_file():
        fail(f"{path} is missing; run the pilot profiles, then "
             f"scripts/pipeline/thesis/06_thesis_identity_pilot.py")
    r = json.loads(path.read_text(encoding="utf-8"))
    verdicts = {"transparent": "transparente", "not transparent": "não transparente",
                "inconclusive": "inconclusivo"}
    n.num("pilot.margin", r["margin"], 2)
    n.put("pilot.overall", verdicts[r["overall"]], r["overall"])
    for kind, scopes in r["arms"].items():
        for scope, d in scopes.items():
            k = f"pilot.{kind}.{scope}"
            n.num(f"{k}.raw", d["mean_raw_eer"])
            n.num(f"{k}.control", d["mean_control_eer"])
            n.num(f"{k}.delta", d["mean_delta"])
            n.num(f"{k}.lo", d["ci95"][0])
            n.num(f"{k}.hi", d["ci95"][1])
            n.put(f"{k}.verdict", verdicts[d["verdict"]], d["verdict"])
            n.num(f"{k}.half", (d["ci95"][1] - d["ci95"][0]) / 2)
            n.count(f"{k}.reppos", sum(m > 0 for m in d["per_repeat_mean_delta"]))
            n.count(f"{k}.reps", len(d["per_repeat_mean_delta"]))


def identity_margin(n: Numbers, path: pathlib.Path) -> None:
    """The powered identity test's verdict (07_thesis_identity_margin.py)."""
    import json
    if not path.is_file():
        fail(f"{path} is missing; run tools/thesis_features on the two profiles, then "
             f"scripts/pipeline/thesis/07_thesis_identity_margin.py")
    r = json.loads(path.read_text(encoding="utf-8"))
    verdicts = {"transparent": "transparente", "not transparent": "não transparente",
                "inconclusive": "inconclusivo"}
    n.count("margin.utterances", r["utterances"])
    n.count("margin.speakers", r["speakers"])
    n.num("margin.clean.mean", r["clean_margin_mean"], 3)
    n.num("margin.clean.positive", 100 * r["clean_margin_positive_share"], 1)
    n.num("margin.whisper.mean", r["whisper_l25"]["mean"])
    n.num("margin.whisper.lo", r["whisper_l25"]["ci95"][0])
    n.num("margin.whisper.hi", r["whisper_l25"]["ci95"][1])
    n.num("margin.delta", r["delta"])
    n.num("margin.control.mean", r["control"]["mean"])
    n.num("margin.control.lo", r["control"]["ci95"][0])
    n.num("margin.control.hi", r["control"]["ci95"][1])
    n.count("margin.control.below", r["control"]["speakers_below_zero"])
    n.num("margin.control.times", r["control"]["ratio_to_whisper"], 1)
    n.put("margin.verdict", verdicts[r["verdict"]], r["verdict"])
    x = r["exploratory"]   # after the verdict, not part of the rule
    for name, d in x["mean_signed_shift_in_clean_sd"].items():
        n.num(f"margin.explore.shift.{name}.control", d["control"], 2)
        n.num(f"margin.explore.shift.{name}.whisper", d["whisper_l25"], 2)
    for arm, key in (("control", "control"), ("whisper_l25", "whisper")):
        d = x["without_jitter_shimmer"][arm]
        n.num(f"margin.explore.nojs.{key}.mean", d["mean"])
        n.num(f"margin.explore.nojs.{key}.lo", d["ci95"][0])
        n.num(f"margin.explore.nojs.{key}.hi", d["ci95"][1])


WORLD_BASES = {"coretto2017": "co", "biomex2021": "bx"}
WORLD_LEVELS = (
    [f"rough-j{str(j).replace('.', '')}" for j, _ in _PARAMS.get("experiment.dysphonia.world_rough_targets")]
    + [f"tremor-d{d}" for d in _PARAMS.get("experiment.dysphonia.world_tremor_depths_pct")]
    + [f"{short}-r{str(r).replace('.', '')}" for short in ("jump", "aphonic")
       for r in _PARAMS.get("experiment.dysphonia.world_break_rates_per_s")]
)


def world_analysis(n: Numbers, out_dir: pathlib.Path) -> None:
    """The WORLD grid (08_thesis_world_analysis.py): Part A (margin, confirmatory) per base and
    level, Part B (EER, descriptive) summarized, the exploratory block, and the floor test
    (09_thesis_world_floor.py, world_floor.json)."""
    import json
    margin, eer = out_dir / "world_margin.json", out_dir / "world_eer.csv"
    for f in (margin, eer):
        if not f.is_file():
            fail(f"{f} is missing; run scripts/pipeline/thesis/08_thesis_world_analysis.py")
    floor = out_dir / "world_floor.json"
    if not floor.is_file():
        fail(f"{floor} is missing; run scripts/pipeline/thesis/09_thesis_world_floor.py")
    fl = json.loads(floor.read_text(encoding="utf-8"))
    if fl["biomex2021"]["role"] != "confirmatory" or fl["coretto2017"]["role"] != "descriptive":
        fail(f"{floor}: the roles of the bases are not the rule's")
    for base, b in WORLD_BASES.items():
        d = fl[base]
        n.num(f"world.floor.{b}.r", d["r"], 2)
        n.num(f"world.floor.{b}.r.ab", d["r_room_a_effect_b"], 2)
        n.num(f"world.floor.{b}.r.ba", d["r_room_b_effect_a"], 2)
        n.pvalue(f"world.floor.{b}.p", d["p"])
        n.count(f"world.floor.{b}.speakers", d["speakers"])
    n.count("world.floor.permutations", fl["biomex2021"]["permutations"])
    # the smallest |r| a two-sided 0.05 test detects with 80 % power at this many speakers
    # (Fisher z), stated in 09's rule before the run
    from statistics import NormalDist
    power = 0.80
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(power)
    n.count("world.floor.power", round(100 * power))
    n.num("world.floor.bx.power.r", math.tanh(z / math.sqrt(fl["biomex2021"]["speakers"] - 3)), 2)
    n.count("world.floor.bx.supported", int(fl["biomex2021"]["verdict"] == "supported"))
    n.count("world.floor.bx.contradicted", int(fl["biomex2021"]["verdict"] == "contradicted"))
    r = json.loads(margin.read_text(encoding="utf-8"))
    for base, b in WORLD_BASES.items():
        lv = r[base]["levels"]
        if sorted(lv) != sorted(WORLD_LEVELS):
            fail(f"{margin}: {base} has levels {sorted(lv)}")
        for name in WORLD_LEVELS:
            d, k = lv[name], f"world.{b}.{name}"
            n.num(f"{k}.mean", d["mean"])
            n.num(f"{k}.lo", d["ci95"][0])
            n.num(f"{k}.hi", d["ci95"][1])
            n.pvalue(f"{k}.pholm", d["p_holm"])
            n.num(f"{k}.pholm.value", d["p_holm"], 6)
            n.count(f"{k}.sig", int(d["significant"]))
        n.count(f"world.{b}.speakers", lv[WORLD_LEVELS[0]]["speakers"])
        n.count(f"world.{b}.utterances", r[base]["utterances"])
        n.count(f"world.{b}.sig", sum(lv[x]["significant"] for x in WORLD_LEVELS))
        n.count(f"world.{b}.sig.down", sum(lv[x]["significant"] and lv[x]["mean"] < 0
                                           for x in WORLD_LEVELS))
        n.count(f"world.{b}.sig.up", sum(lv[x]["significant"] and lv[x]["mean"] > 0
                                         for x in WORLD_LEVELS))
        n.num(f"world.{b}.control.margin", r[base]["control_margin_mean"])
        e = r[base]["exploratory"]
        n.num(f"world.{b}.clean.margin", e["clean_margin_mean"])
        c = e["control_minus_clean"]
        n.num(f"world.{b}.controlclean.mean", c["mean"])
        n.num(f"world.{b}.controlclean.lo", c["ci95"][0])
        n.num(f"world.{b}.controlclean.hi", c["ci95"][1])
        n.count(f"world.{b}.controlclean.below", c["speakers_below_zero"])
        n.num(f"world.{b}.control.share.pct",
              100 * r[base]["control_margin_mean"] / e["clean_margin_mean"], 0)
    n.count("world.replicates", sum(r["replicates"].values()))
    n.count("world.levels", len(WORLD_LEVELS))
    with open(eer, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n.count("world.eer.n", len(rows))
    n.count("world.eer.sig", sum(row["significant"] == "1" for row in rows))
    n.num("world.eer.absmax", max(abs(float(row["delta"])) for row in rows), 3)
    n.num("world.eer.bound", math.ceil(1000 * max(abs(float(row["delta"])) for row in rows)) / 1000, 3)  # "nenhuma passa de": rounds up
    n.num("world.eer.pholm.min", min(float(row["p_holm"]) for row in rows), 3)


# Profile sets the prose counts that no results reader above counts: directory in the manifest
# -> key. A set missing from the manifest (or empty) is refused.
MANIFEST_SETS = {"pilot": "pilot.n.total", "world": "world.n.co", "bxworld": "world.n.bx",
                 "pfworld": "world.n.pf.co", "pfbxworld": "world.n.pf.bx"}


def manifest_counts(n: Numbers, manifest: pathlib.Path) -> None:
    """pilot.n.total, world.n.co, world.n.bx, world.n.pf.co, world.n.pf.bx: the profiles
    profiles.manifest lists per set."""
    if not manifest.is_file():
        fail(f"{manifest} is missing; run scripts/pipeline/thesis/00_thesis_generate_profiles.py")
    entries = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    for directory, key in MANIFEST_SETS.items():
        count = sum(e.startswith(directory + "/") for e in entries)
        if count == 0:
            fail(f"{manifest} lists no profile under {directory}/")
        n.count(key, count)


# The run directories of results/thesis/ that the appendix "Organização dos arquivos" lists, with
# where each one's profiles are and where its code revision is recorded:
#   "done"   every unit's .done marker holds "<commit>[+dirty]/<tree hash> threads=N";
#   "probe"  probe_status/*.status lines "... revision=commit=<c> dirty=<yes|no>" (the level probe,
#            run by its own p00probe/probe.sbatch, which writes no .done marker);
#   ("commit", sha)  a local run with no marker: the commit that added its results.
RESULTS_LAYOUT = [
    ("phase00", "profiles/phase00", "done"), ("p00lvl", "profiles/p00lvl", "done"),
    ("p00lvle", "profiles/p00lvle", "done"), ("p00probe", "results/thesis/p00probe/profiles", "probe"),
    ("p00frm", "profiles/p00frm", "done"), ("p00neuron", "profiles/p00neuron", "done"), ("perfold", "profiles/perfold", "done"),
    ("phase01", "profiles/phase01", "done"), ("pfbiomex", "profiles/pfbiomex", "done"),
    ("biomex", "profiles/biomex", "done"), ("pilot", "profiles/pilot", ("commit", "0e2b7998")),
    ("pfworld", "profiles/pfworld", "done"), ("pfbxworld", "profiles/pfbxworld", "done"),
    ("world", "profiles/world", "done"), ("bxworld", "profiles/bxworld", "done"),
    ("pftdbn", "profiles/pftdbn", "done"),
    ("pfneuron", "profiles/pfneuron", "done"),
    ("pfskip", "profiles/pfskip", "done"),
    ("pflvl4", "profiles/pflvl4", "done"),
    ("p00depth", "profiles/p00depth", "done"), ("pfae", "profiles/pfae", "done"), ("pfext", "profiles/pfext", "done"),
]


# Phases with two declared revisions, and what decides the revision of each unit: unit_results.py.
# The tree 2ab830a229f0 of the "+dirty" label is the commit of the label with thesis_pool_units.py of this later commit: the
# fingerprint (source_revision.py) computed from the git history with that one file exchanged is the same (2027-01-01).
RECOVERED_TREE = ("2ab830a229f0", "28473946")
SPLIT_LAYOUT_SECONDARY_PREFIX = {
    "perfold": "trained",
    "pfbiomex": "trained",
    "pfskip": "other",
}


def _distinct_models_used(run: pathlib.Path, results_root: pathlib.Path) -> int:
    """Count distinct model_path files referenced by non-cosine folds; verify each exists in results_root."""
    nn_root = results_root.parent.parent
    used: set[pathlib.Path] = set()
    res_resolved = results_root.resolve()
    for sp in sorted(run.glob("*_summary.json")):
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("config", {}).get("classifier", {}).get("type") == "cosine":
            continue
        for res in data.get("results", ()):
            for fm in res.get("fold_models", ()):
                mp = fm.get("model_path")
                if not mp:
                    fail(f"{sp} fold {fm.get('fold')}: missing model_path on non-cosine fold")
                target = (nn_root / mp).resolve()
                try:
                    target.relative_to(res_resolved)
                except ValueError:
                    fail(f"{sp} fold {fm.get('fold')}: model_path {mp!r} is outside {results_root}")
                if not target.is_file():
                    fail(f"{sp} fold {fm.get('fold')}: model_path {mp!r} does not exist at {target}")
                used.add(target)
    return len(used)


def _layout_revision(run: pathlib.Path, source, pdir: pathlib.Path | None = None) -> tuple[str, str | None]:
    if source == "done":
        try:
            return unit_results.revisions(run, pdir)
        except unit_results.UnitError as error:
            fail(str(error))
    if source != "probe":
        return source[1], None
    labels = set()
    for p in (run / "probe_status").glob("*.status"):
        m = re.search(r"revision=commit=(\S+) dirty=(yes|no)", p.read_text(encoding="utf-8"))
        if not m:
            fail(f"{p} has no 'revision=commit=... dirty=...' field")
        labels.add(m.group(1) + ("+dirty" if m.group(2) == "yes" else ""))
    if len(labels) != 1:
        fail(f"{run}: expected one code revision in its markers, found {sorted(labels) or 'none'}")
    return labels.pop(), None


def results_layout(n: Numbers, results_root: pathlib.Path) -> None:
    """layout.<dir>.{profiles,runs,models,commit,tree} (plus trained.{commit,tree} for split phases) and
    layout.total.{dirs,runs,models,dirty}: what each run directory of results/thesis/ holds, for the
    appendix on the file organisation. A run is one (profile, repetition), i.e. one *_summary.json; a
    model is one saved fold model (*.bin)."""
    nn_root = results_root.parent.parent           # results/thesis -> software/nn
    src_profiles = nn_root / "src/experiments/thesis"
    total_runs = total_models = dirty = 0
    for name, profiles, source in RESULTS_LAYOUT:
        run = results_root / name
        if not run.is_dir():
            fail(f"{run} is missing: the appendix lists it as a run directory")
        pdir = (nn_root / profiles) if profiles.startswith("results/") else (src_profiles / profiles)
        n_prof = len(list(pdir.glob("*.json")))
        n_runs = len(list(run.glob("*_summary.json")))
        n_models = len(list(run.glob("models/**/*.bin")))
        if n_prof == 0 or n_runs == 0:
            fail(f"{name}: {n_prof} profiles in {pdir}, {n_runs} summaries in {run}")
        n.count(f"layout.{name}.profiles", n_prof)
        n.count(f"layout.{name}.runs", n_runs)
        n.count(f"layout.{name}.models", n_models)
        n.count(f"layout.{name}.models_used", _distinct_models_used(run, results_root))
        rev, secondary_rev = _layout_revision(run, source, pdir=pdir)
        commit, _, tree = rev.partition("/")
        n.text(f"layout.{name}.commit", commit)
        if tree:                # the .done markers carry the tree hash; probe and pilot do not
            n.text(f"layout.{name}.tree", tree)
        has_dirty = commit.endswith("+dirty")
        if secondary_rev is not None:
            sec = SPLIT_LAYOUT_SECONDARY_PREFIX[name]
            t_commit, _, t_tree = secondary_rev.partition("/")
            n.text(f"layout.{name}.{sec}.commit", t_commit)
            if t_tree:
                n.text(f"layout.{name}.{sec}.tree", t_tree)
            has_dirty = has_dirty or t_commit.endswith("+dirty")
        dirty += has_dirty
        if source == "probe":   # the probe ends where the descriptors stop being defined
            rcs = [re.search(r"\brc=(\d+)", p.read_text(encoding="utf-8"))
                   for p in (run / "probe_status").glob("*.status")]
            if any(m is None for m in rcs):
                fail(f"{run}/probe_status: a .status file has no rc= field")
            n.count(f"layout.{name}.failed", sum(m.group(1) != "0" for m in rcs))
            if len(rcs) != n_prof:
                fail(f"{name}: {len(rcs)} status files for {n_prof} profiles")
        total_runs += n_runs
        total_models += n_models
    label, tree = unit_results.SPLIT_REVISIONS["perfold"][1].split("/")
    if tree != RECOVERED_TREE[0]:
        fail(f"the appendix says which commits make the tree {RECOVERED_TREE[0]}, and perfold has {tree}")
    n.text("layout.recovered.commit", label.removesuffix("+dirty"))
    n.text("layout.recovered.file.commit", RECOVERED_TREE[1])
    n.count("layout.total.dirs", len(RESULTS_LAYOUT))
    n.count("layout.total.runs", total_runs)
    n.count("layout.total.models", total_models)
    n.count("layout.total.dirty", dirty)


# The learning-rate-scale ablation: the scales it ran (tools/thesis_snn_lr_scale_ablation.cpp) and
# the key each gets. 0.1 is the thesis's value and the reference of the tests.
def _load_lrs_scales(rows: list[dict[str, str]]) -> dict[str, float]:
    """Read the ablation scales directly from results.csv (never duplicate them here)."""
    found: dict[str, float] = {}
    for s in sorted({float(r["scale"]) for r in rows}):
        key = "s" + f"{s:g}".replace(".", "")
        found[key] = s
    return found
LRS_FOLDS = _PARAMS.get("experiment.folds.outer")


def snn_lr_ablation(n: Numbers, path: pathlib.Path, draft: bool = False) -> None:
    """lrs.<voice|eegpron>.<scale>.*: mean and SD of the EER (percent), final training loss, the
    range of tau, V_th and the layer firing rates over layers and folds, and the Nadeau-Bengio
    corrected p against scale 0.1 (Holm over the 8 comparisons); lrs.*: the summaries."""
    sig = load("thesis_cross_profile_significance")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        fail(f"{path}: empty ablation results")
    bad_rules = sorted({(r.get("seed_rule") or "").strip() for r in rows} - {"mixed-v2"})
    if bad_rules:
        msg = (f"{path}: seed_rule must be 'mixed-v2' on every row, got {bad_rules} "
               f"(re-run thesis_snn_lr_scale_ablation)")
        if draft:
            print(f"[text-numbers] DRAFT WARNING: {msg}", file=sys.stderr)
        else:
            fail(msg)
    lrs_scales = _load_lrs_scales(rows)
    if len(lrs_scales) != 5:
        fail(f"{path}: expected 5 scales in results.csv, got {sorted(lrs_scales.values())}")
    for key, s in lrs_scales.items():
        n.put(f"lrs.scale.{key}", f"{s:g}".replace(".", "{,}"), f"{s:g}")
    n.count("lrs.nonfinite", sum(int(r["nonfinite"]) for r in rows))
    n.count("lrs.clamped", sum(int(r["clamped_RC"]) for r in rows))
    tests: list[tuple[str, float]] = []
    for mod in ("voice", "eegpron"):
        by = {k: {(int(r["repeat"]), int(r["fold"])): r for r in rows if r["modality"] == mod
                  and math.isclose(float(r["scale"]), s, rel_tol=1e-6, abs_tol=1e-9)}
              for k, s in lrs_scales.items()}
        folds = sorted(by["s01"])
        if len(folds) != 15 or any(sorted(b) != folds for b in by.values()):
            fail(f"{path}: {mod} does not have the same 15 (repeat, fold) cells at every scale")
        ref = {k: float(r["eer"]) for k, r in by["s01"].items()}
        loss_ref = statistics.fmean(float(r["final_train_loss"]) for r in by["s01"].values())
        for key, cell in by.items():
            col = lambda c, cell=cell: [float(cell[f][c]) for f in folds]
            p = f"lrs.{mod}.{key}"
            n.num(f"{p}.eer", 100 * statistics.fmean(col("eer")), 2)
            n.num(f"{p}.eersd", 100 * statistics.stdev(col("eer")), 2)
            loss = statistics.fmean(col("final_train_loss"))
            n.num(f"{p}.loss", loss, 4)
            n.num(f"{p}.lossratio", loss / loss_ref, 1)
            for name, lo, hi, scale, digits in (("tau", "tau_min", "tau_max", 1, 2),
                                                ("vth", "Vth_min", "Vth_max", 1, 2),
                                                ("fr", "min_layer_fr", "max_layer_fr", 100, 1)):
                n.num(f"{p}.{name}min", scale * min(col(lo)), digits)
                n.num(f"{p}.{name}max", scale * max(col(hi)), digits)
            if key != "s01":
                cur = {f: float(cell[f]["eer"]) for f in folds}
                _, pv, _, note = sig.compare(ref, cur, "corrected", LRS_FOLDS)
                if pv is None:
                    fail(f"{path}: no test for {mod} {key} ({note})")
                n.num(f"{p}.p", pv, 3)
                tests.append((p, pv))
        drift = lambda lo, hi: 100 * max(max(abs(float(r[lo]) - 1), abs(float(r[hi]) - 1))
                                         for r in by["s01"].values())
        n.num(f"lrs.{mod}.s01.rcdrift", max(drift("R_min", "R_max"), drift("C_min", "C_max")), 1)
        n.num(f"lrs.{mod}.s01.taudrift", drift("tau_min", "tau_max"), 1)
        n.num(f"lrs.{mod}.s01.vthdrift", drift("Vth_min", "Vth_max"), 1)
    running = 0.0
    adjusted = []
    for i, (_, pv) in enumerate(sorted(tests, key=lambda t: t[1])):
        running = max(running, min(1.0, (len(tests) - i) * pv))
        adjusted.append(running)
    n.count("lrs.tests", len(tests))
    n.num("lrs.p.min", min(pv for _, pv in tests), 3)
    n.num("lrs.pholm.min", min(adjusted), 3)


PRELIM_DATASETS = ("fsdd", "audiomnist", "eegmmidb", "siena")
PRELIM_PRE_DATASETS = ("fsdd", "eegmmidb")
PRELIM_MODELS = {"snn-ae": "snn", "ann-ae": "ann", "lstm-ae": "lstm", "gru-ae": "gru",
                 "transformer-ae": "tf"}
PRELIM_SEQ = ("lstm", "gru", "tf")


def prelim(n: Numbers, summary: pathlib.Path, profile: pathlib.Path, significance_json: pathlib.Path,
           overview: pathlib.Path, paper_config: pathlib.Path) -> None:
    """prelim.*: the preliminary study of appendix apend:estudoPreliminar (the meeting01 grid).
    prelim.pre.<fsdd|eegmmidb>.<snn|ann|lstm|gru|tf>.{mse,msesd,foldh,wallx,enj}: the sequence-AE
    pre-validation on fold 0 (prevalidation_summary.csv, 00_meeting01_prevalidation_report.py),
    prelim.pre.<ds>.pca its PCA test MSE, prelim.pre.<ds>.<seq>.energyxann the energy-per-window
    ratio to the ANN-AE; prelim.pre.{seeds,epochs,pop,gen,evals,winnerseeds,window}: its budget
    (profile meeting01-prevalidation.json); prelim.main.<ds>.<pca|snn|ann|mean>.mse: the test MSE
    on the headline folds (paper_loso_overview.csv, 02_), prelim.main.<ds>.<snn|ann>.dpca,
    .dpcalo, .dpcahi, .pholm: the group-level difference to PCA, its 95% interval and the
    Holm-corrected p (meeting01_loso_significance.json, 04_); prelim.main.<ds>.{groups,latent}."""
    with summary.open(newline="", encoding="utf-8") as fh:
        rows = {(r["dataset"], r["model"]): r for r in csv.DictReader(fh)}
    for ds in PRELIM_PRE_DATASETS:
        pcas = {float(rows[(ds, m)]["pca_test_mse"]) for m in PRELIM_MODELS if (ds, m) in rows}
        if len(pcas) != 1:
            fail(f"{summary}: {ds} has {len(pcas)} different PCA test errors")
        n.num(f"prelim.pre.{ds}.pca", pcas.pop(), 3)
        seeds = set()
        for model, short in PRELIM_MODELS.items():
            if (ds, model) not in rows:
                fail(f"{summary}: no row for {ds} {model}")
            r = rows[(ds, model)]
            p = f"prelim.pre.{ds}.{short}"
            seeds.add(int(r["n_seeds"]))
            n.num(f"{p}.mse", float(r["test_mse_mean"]), 3)
            n.num(f"{p}.msesd", float(r["test_mse_sd"]), 3)
            n.num(f"{p}.foldh", float(r["fold_wall_h"]), 1)
            n.num(f"{p}.wallx", float(r["fold_wall_ratio_vs_snn"]), 0)
            n.num(f"{p}.enj", float(r["energy_nj_per_window"]), 0)
        ann = float(rows[(ds, "ann-ae")]["energy_nj_per_window"])
        for model, short in PRELIM_MODELS.items():
            if short in PRELIM_SEQ:
                n.num(f"prelim.pre.{ds}.{short}.energyxann",
                      float(rows[(ds, model)]["energy_nj_per_window"]) / ann, 0)
        if len(seeds) != 1:
            fail(f"{summary}: {ds} families ran different seed counts {seeds}")
        n.count(f"prelim.pre.{ds}.seeds", seeds.pop())
    prof = json.loads(profile.read_text(encoding="utf-8"))
    ga = prof["evaluation"]["ga"]
    families = {k: g for k, g in ga.items() if not k.startswith("_")}
    if sorted(families) != ["gru", "lstm", "snn", "transformer"]:
        fail(f"{profile}: search families {sorted(families)}")
    budgets = {(g["population_size"], g["generations"], g["winner_seeds"]) for g in families.values()}
    if len(budgets) != 1:
        fail(f"{profile}: the families do not share one search budget: {budgets}")
    pop, gen, wseeds = budgets.pop()
    n.count("prelim.pre.pop", pop)
    n.count("prelim.pre.gen", gen)
    n.count("prelim.pre.winnerseeds", wseeds)
    n.count("prelim.pre.epochs", prof["training"]["epochs"])
    # How much lower than the mean predictor's the error must be before patience counts; the main study must use the same.
    skill = prof["training"]["early_stop_min_skill"]
    if json.loads(profile.with_name("meeting01-loso.json").read_text(encoding="utf-8"))["training"]["early_stop_min_skill"] != skill:
        fail("the pre-validation and the main preliminary study start counting patience at different errors")
    n.num("prelim.stop.skill.pct", 100 * skill, 0)
    n.count("prelim.pre.window", prof["dataset"]["window_size"])
    if prof["dataset"]["cv_fold"] != 0:
        fail(f"{profile}: pre-validation fold is {prof['dataset']['cv_fold']}, the text says 0")

    cfg = {}
    for m in re.finditer(r"\\newcommand\{\\(cfg\w+)\}\{([^}]*)\}",
                         paper_config.read_text(encoding="utf-8")):
        cfg[m.group(1)] = m.group(2)
    for key in ("cfgFolds", "cfgEpochs", "cfgGaPop", "cfgGaGen", "cfgGaWinnerSeeds", "cfgWindow"):
        if key not in cfg:
            fail(f"{paper_config}: no {key}")
    n.count("prelim.main.folds", int(cfg["cfgFolds"]))
    n.count("prelim.main.epochs", int(cfg["cfgEpochs"]))
    n.count("prelim.main.pop", int(cfg["cfgGaPop"]))
    n.count("prelim.main.gen", int(cfg["cfgGaGen"]))
    n.count("prelim.main.winnerseeds", int(cfg["cfgGaWinnerSeeds"]))
    if int(cfg["cfgWindow"]) != prof["dataset"]["window_size"]:
        fail("main grid and pre-validation windows differ")
    seeds = re.fullmatch(r"(\d+)--(\d+)", cfg.get("cfgSeeds", ""))
    if not seeds:
        fail(f"{paper_config}: cfgSeeds is not a range")
    n.count("prelim.main.seeds", int(seeds.group(2)) - int(seeds.group(1)) + 1)

    with overview.open(newline="", encoding="utf-8") as fh:
        ov = {r["model"]: r for r in csv.DictReader(fh, delimiter=";")}
    names = {"PCA": "pca", "SNN-AE": "snn", "ANN-AE (control)": "ann", "Mean": "mean"}
    if set(ov) != set(names):
        fail(f"{overview}: models {sorted(ov)}")
    sig = json.loads(significance_json.read_text(encoding="utf-8"))
    for ds in PRELIM_DATASETS:
        latent = cfg.get(f"cfgLatent{ds.capitalize()}")
        if latent is None:
            fail(f"{paper_config}: no latent width for {ds}")
        n.count(f"prelim.main.{ds}.latent", int(latent))
        for label, short in names.items():
            m = re.match(r"(?:\\textbf\{)?([0-9.]+)", ov[label][f"{ds}mse"])
            if not m:
                fail(f"{overview}: {label} {ds} has no MSE")
            n.num(f"prelim.main.{ds}.{short}.mse", float(m.group(1)), 3)
        groups = set()
        for model, short in (("snn-ae", "snn"), ("ann-ae", "ann")):
            g = sig[ds]["comparisons"][model]["pca"]["group_level"]
            groups.add(g["n_groups"])
            p = f"prelim.main.{ds}.{short}"
            n.num(f"{p}.dpca", g["mean_d"], 3)
            n.num(f"{p}.dpcalo", g["ci95"][0], 3)
            n.num(f"{p}.dpcahi", g["ci95"][1], 3)
            n.pvalue(f"{p}.pholm", g["t_p_holm"], 3)
            n.text(f"{p}.pholmval", repr(g["t_p_holm"]))
        if len(groups) != 1:
            fail(f"{significance_json}: {ds} group counts differ {groups}")
        n.count(f"prelim.main.{ds}.groups", groups.pop())
        n.count(f"prelim.main.{ds}.nfolds", len(sig[ds]["folds"]))


POOL_EXAMPLE = "coretto2017/voice/dep/dsnn/rep0/fold0"  # the fold drawn in images/escolhaPorDobraFlow.tex


def _only(values, what: str):
    """The single value every profile has; the prose says "each network", so two values stop the build."""
    found = {json.dumps(v) for v in values}
    if len(found) != 1:
        fail(f"{what}: the profiles disagree: {sorted(found)}")
    return json.loads(found.pop())


def _cpp_float(path: pathlib.Path, pattern: str) -> float:
    found = {float(x) for x in re.findall(pattern, path.read_text(encoding="utf-8"))}
    if len(found) != 1:
        fail(f"{path}: expected one value for {pattern!r}, found {sorted(found)}")
    return found.pop()


def _power_of_ten(value: float) -> str:
    """0 -> "0", 0.001 -> "10^{-3}", 0.0003 -> "3 \\times 10^{-4}"."""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:e}".split("e")
    head = "" if float(mantissa) == 1 else f"{float(mantissa):g} \\times ".replace(".", "{,}")
    return f"{head}10^{{{int(exponent)}}}"


def summary_stimuli(results_root: pathlib.Path) -> int:
    """The number of different stimuli of the Coretto base, as the trained units recorded it."""
    return _only([json.loads(p.read_text(encoding="utf-8"))["dataset"]["n_stimuli"]
                  for p in sorted((results_root / "perfold").glob("*_pf01_dsnn_voice_*_summary.json"))], "n_stimuli")


def protocol(n: Numbers, profiles_root: pathlib.Path, results_root: pathlib.Path) -> None:
    """proto.*: the design values the prose quotes (folds, speakers of each part, search grid, training,
    neuron constants, vector sizes), read from the profiles, the C++ code and the trained networks."""
    def read(phase: str) -> dict[str, dict]:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((profiles_root / phase).glob("*.json"))}
    nets, skips, tdbn = read("pfneuron"), read("pfskip"), read("pftdbn")
    searched = {k: p for ph in ("perfold", "pfbiomex") for k, p in read(ph).items() if "inner_k" in p["selection"]}
    searched_or_scored = [p for ph in ("perfold", "pfbiomex") for p in read(ph).values()]
    trained = [*searched.values(), *nets.values()]
    everyone = [*trained, *skips.values()]
    k = _only([p["training"]["k_folds"] for p in everyone], "k_folds")
    inner = _only([p["selection"]["inner_k"] for p in everyone], "inner_k")
    reps = _only([p["experiment"]["repeats"] for p in everyone], "repeats")
    n.count("proto.k", k)
    n.count("proto.k.others", k - 1)
    n.count("proto.inner", inner)
    n.count("proto.reps", reps)
    n.count("proto.measures", k * reps)
    n.count("proto.seed", _only([p["experiment"]["seed"] for p in everyone], "seed"))
    n.count("proto.epochs", _only([p["training"]["epochs"] for p in everyone], "epochs"))
    n.count("proto.batch", _only([p["training"]["samples_per_batch"] for p in everyone], "samples_per_batch"))
    for base, key in (("coretto", "base.coretto.subjects"), ("biomex", "base.biomex.kept")):
        speakers = int(n.values[key][1])
        if speakers % k or (speakers - speakers // k) % inner:
            fail(f"{base}: {speakers} speakers do not split evenly in {k} folds and {inner} rounds")
        train = speakers - speakers // k
        n.count(f"proto.{base}.test", speakers // k)
        n.count(f"proto.{base}.train", train)
        n.count(f"proto.{base}.eval", train // inner)
        n.count(f"proto.{base}.fit", train - train // inner)

    # The search grid of each network, value by value and in number.
    sizes = []
    for name, field, show in (("width", "hidden_widths", str), ("blocks", "residual_blocks", str),
                              ("lr", "learning_rates", _power_of_ten), ("wd", "weight_decays", _power_of_ten)):
        values = _only([p["selection"][field] for p in trained], field)
        sizes.append(len(values))
        n.count(f"proto.{name}.n", len(values))
        for i, x in enumerate(values, 1):
            n.text(f"proto.{name}.{i}", show(x))
    n.count("proto.grid", math.prod(sizes))
    n.count("proto.skip.grid", _only([math.prod(len(p["selection"][f]) for f in (
        "hidden_widths", "residual_blocks", "learning_rates", "weight_decays")) for p in skips.values()], "pfskip grid"))
    blocks = sorted({p["selection"]["residual_blocks"][0] for p in skips.values()})
    both = [b for b in blocks if {p["classifier"]["residual_shortcut"] for p in skips.values()
                                  if p["selection"]["residual_blocks"] == [b]} == {True, False}]
    for b in blocks:
        n.count(f"proto.skip.b{b}", b)
    bases = {p["dataset"]["source"] for p in skips.values()}
    kinds = {p["classifier"]["type"] for p in skips.values()}
    report = json.loads((results_root / "pfskip_report/report.json").read_text(encoding="utf-8"))
    depths = sorted({r["blocks"] for r in report["test2_depth_vs_b1"]})
    if both != [b for b in blocks if b] or depths != [0, 4, 8] or len(bases) * len(kinds) * len(depths) != len(report["test2_depth_vs_b1"]):
        fail("pfskip: the comparisons are not the ones ch3 sec:testeConexaoResidual describes")
    n.count("proto.depth.bases", len(bases))
    n.count("proto.depth.nets", len(kinds))
    n.count("proto.depth.others", len(depths))

    # Half of the stimuli train and the text modes test equal halves (TextSplit.hpp); the odd one is used by neither.
    n.count("proto.stimuli", summary_stimuli(results_root))
    n.count("proto.stimuli.train", summary_stimuli(results_root) // 2)
    n.count("proto.level4", _only([h["dtwpt_level"] for p in read("pflvl4").values() for c in p["selection"]["extractor_candidates"]
                                   if (h := c["feature_extraction"].get("handcrafted"))], "pflvl4 level"))
    fixed = [p["training"] for p in read("phase01").values() if p["classifier"]["type"] != "cosine"]
    n.text("proto.fixed.lr", _power_of_ten(_only([t["learning_rate"] for t in fixed], "fixed learning rate")))
    n.text("proto.fixed.wd", _power_of_ten(_only([t["weight_decay"] for t in fixed], "fixed weight decay")))
    if _only([t["weight_decay"] for t in fixed], "fixed weight decay") != 0:
        fail("ch3 says that the fixed configuration has no weight decay")

    # The fixed DSNN: "residual:D" holds D - 1 blocks (ThesisDsnnClassifier: n_blocks = depth - 1).
    first, residual = _only([p["classifier"]["layer_spec"][:2] for p in read("phase01").values() if p["classifier"]["type"] != "cosine"],
                            "fixed layer_spec")
    n.count("proto.fixed.width", int(first.split(":")[1]))
    n.count("proto.fixed.blocks", int(residual.split(":")[1]) - 1)
    # The levels of the simulated whisper, 0 (clean voice) to 1, as the table headers print them.
    whisper = sorted({p["degradation"]["level"] for p in searched_or_scored if p.get("degradation", {}).get("profile") == "whisper_mix"})
    for i, level in enumerate([0.0, *whisper]):
        n.put(f"proto.whisper.{i}", f"{level:g}".replace(".", "{,}"), f"{level:g}")
        n.count(f"proto.whisper.{i}.pct", round(100 * level))
    n.count("rt.max.taps", max(int(w.removeprefix("daub")) for w in PROFILES.WAVELETS if w.startswith("daub")))

    # The sizes the ranking compares: the PCA, the code layer and the number of encoder layers of the autoencoders.
    ranked = [p["feature_extraction"] for p in read("phase00").values()]
    sizes = sorted({f["pca"]["n_components"] for f in ranked if f["strategy"] == "pca"})
    if sizes != sorted(PROFILES.PCA_K):
        fail(f"phase00 ranks the PCA sizes {sizes}, the generator of profiles says {PROFILES.PCA_K}")
    for i, k in enumerate(sizes, 1):
        n.count(f"proto.pca.{i}", k)
    encoders = [p["feature_extraction"]["autoencoder"]["encoder_layer_spec"] for p in read("p00depth").values()]
    layers = sorted({len(e) for e in encoders} | {_only([len(f["autoencoder"]["encoder_layer_spec"]) for f in ranked
                                                       if f["strategy"] == "autoencoder"], "phase00 encoder layers")})
    if layers != list(range(layers[0], layers[0] + 5)):
        fail(f"tab:aeCamadas has five columns of consecutive numbers of layers, the profiles have {layers}")
    for i, k in enumerate(layers, 1):
        n.count(f"proto.ae.layers.{i}", k)
    every_depth = set.intersection(*({int(e[-1].split(":")[1]) for e in encoders if len(e) == k} for k in layers[1:]))
    n.count("proto.ae.code", _only(every_depth, "code size tested with every number of layers"))
    # The memories of the energy estimate, from the names of the fields that hold it (nj_sram<size><unit>).
    energy = json.loads((results_root / "perfold/e05_e05_pf01_dsnn_voice_dep_rep0_summary.json").read_text(encoding="utf-8"))["results"][0]["fold_models"][0]["energy"]
    memories = [m.groups() for k in energy if (m := re.fullmatch(r"nj_sram(\d+)([km])", k))]
    for i, (size, unit) in enumerate(sorted(memories, key=lambda m: ("km".index(m[1]), int(m[0]))), 1):
        n.text(f"proto.sram.{i}", f"{size}\\,{unit.upper()}B")
    for base, b in (("coretto", "co"), ("biomex", "bx")):  # both voices are used at the same rate
        samples, rate = int(n.values[f"base.{base}.voice.window.samples"][1]), int(n.values["base.biomex.voice.sample.rate"][1])
        if samples % rate:
            fail(f"{base}: {samples} samples are not a whole number of seconds")
        n.count(f"rt.{b}.voice.s", samples // rate)
    # EEG at its native rate: the band it holds, and the width of its sub-bands at the level the future work proposes.
    native = int(n.values["base.biomex.eeg.native.rate"][1])
    n.count("proto.eeg.native.nyquist", native // 2)
    n.count("proto.eeg.native.width", native // 2 // 2 ** int(n.values["proto.level4"][1]))
    # The levels of the WORLD editions, as the calibration aimed at them; each profile holds what had to be asked to get there.
    calibration = json.loads((results_root / "dysphonia_calibration/calibration.json").read_text(encoding="utf-8"))["levels"]
    for name, p in read("pfworld").items():
        if not name.startswith("pf01w_voice_probes_") or name.endswith("_control"):
            continue
        level, d = name.removeprefix("pf01w_voice_probes_"), p["degradation"]
        if "breaks_per_second" in d:
            aims = {"rate": d["breaks_per_second"]}
        else:
            aims = _only([c["targets"] for c in calibration if c["profile"] == d["profile"] and all(d[k] == v for k, v in c["request"].items())], name)
        for k, v in aims.items():
            n.put(f"world.level.{level}.{k.split('_')[0]}", f"{v:g}".replace(".", "{,}"), f"{v:g}")

    # The initial configuration and the numbers of time steps that compete with it.
    def spiking(profiles):
        return [p["training"] for p in profiles if p["classifier"]["type"] == "dsnn"]
    initial = _only([t["snn_time_steps"] for t in spiking([p for a, p in nets.items() if "_base_" in a])], "initial T")
    steps = sorted({t["snn_time_steps"] for t in spiking(nets.values())})
    if len(steps) != 3 or steps[1] != initial or {t["snn_time_steps"] for t in spiking(searched.values())} != {initial}:
        fail(f"time steps: initial {initial}, competing {steps}; ch3 names one shorter and one longer")
    n.count("proto.steps", initial)
    n.count("proto.steps.min", steps[0])
    n.count("proto.steps.max", steps[2])
    n.num("proto.tdbn.alpha", _only([p["training"]["tdbn_alpha"] for p in tdbn.values()
                                     if p["training"]["batch_normalization"] != "none"], "tdbn_alpha"), 1)
    code = HERE.parents[2] / "src"
    for key, name, digits in (("vth", "vth", 1), ("r", "resistance", 0), ("c", "capacitance", 0), ("dt", "delta_t", 0)):
        n.num(f"proto.lif.{key}", _PARAMS.get(f"experiment.dsnn.{name}"), digits)
    n.num("proto.lrscale", _cpp_float(code / "core/training/TrainerConfig.hpp", r"float snn_lr_scale\s*=\s*([0-9.]+)[fF]"), 1)

    # The size of the input vector: sub-bands x descriptors, checked against the parameters of a trained network.
    for signal in ("voice", "eegpron", "eegimag"):
        candidates = [c["feature_extraction"]["handcrafted"] for c in searched[f"pf01_dsnn_{signal}_dep"]["selection"]["extractor_candidates"]
                      if c["feature_extraction"]["strategy"] == "handcrafted"]
        size = _only([2 ** h["dtwpt_level"] * len(h["descriptors"]) for h in candidates
                      if h["scale"] == "lfcc" and not h["cepstral"]], f"linear vector of {signal}")
        n.count(f"proto.d.{signal}", size)
        summary = json.loads((results_root / f"perfold/e05_e05_pf01_dsnn_{signal}_dep_rep0_summary.json").read_text(encoding="utf-8"))
        checked = 0
        for fold in summary["results"][0]["fold_models"]:
            sel = fold.get("selection") or {}
            if sel.get("extractor_label") != "handcrafted-lfcc" or "param_count" not in sel:
                continue
            row, out = sel["grid"][sel["grid_index"]], summary["dataset"]["n_subjects"]
            h, b = row["hidden_width"], row["residual_blocks"]
            want = (size + 1) * h + b * h * (h + 1) + (h + 1) * out + 3 * (b + 1)  # R, C and V_th of each LIF layer
            checked += 1
            if want != sel["param_count"]:
                fail(f"{signal}: a network with {size} inputs has {want} parameters, the trained one has {sel['param_count']}")
        if not checked:
            fail(f"{signal}: no trained network used the linear scale, so its vector size is not confirmed")

    limits = {load(s).ALPHA for s in ("12_thesis_tdbn_ablation_report", "17_thesis_skip_report", "18_thesis_snorm_report")}
    if len(limits) != 1:
        fail(f"the reports use different significance limits: {sorted(limits)}")
    limit = limits.pop()
    n.num("proto.alpha", limit, 2)
    n.count("proto.confidence", round(100 * (1 - limit)))


def pool_choice(n: Numbers, results_root: pathlib.Path) -> None:
    """pool.*: the network configuration each fold chooses (ch3 sec:ablacaoRedes), from 20_thesis_pool_choice.py.
    pool.ex.*: the example fold, initial and chosen configuration: the EER of the four inner rounds, their mean,
    and the EER of the test speakers. The mean a reader computes from the printed rounds must be the printed mean."""
    folder = results_root / "pool_choice"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    choices = json.loads((folder / "fold_choices.json").read_text(encoding="utf-8"))["choices"]
    for net in ("dsnn", "ann"):
        rows = report["primary"][net]
        d = [r["delta"] for r in rows]
        n.count(f"pool.{net}.cells", len(rows))
        n.count(f"pool.{net}.better", sum(x < 0 for x in d))
        n.count(f"pool.{net}.worse", sum(x > 0 for x in d))
        n.num(f"pool.{net}.mean", statistics.fmean(d), 3)
        n.count(f"pool.{net}.significant", sum(r["p_holm"] < _ALPHA for r in rows))
        picked = report["chosen"][net]
        n.count(f"pool.{net}.folds", sum(picked.values()))
        n.count(f"pool.{net}.skip", sum(v for k, v in picked.items() if k.startswith("pfskip:")))
    picked = report["chosen"]["dsnn"]
    n.text("pool.dsnn.top.name", max(picked, key=picked.get))
    n.count("pool.dsnn.top", max(picked.values()))
    n.count("pool.dsnn.initial", picked["pfneuron:base:output"])
    twin = report["descriptive"]["dsnn_vs_twin_initial"]
    n.count("pool.twin.cells", len(twin))
    n.num("pool.twin.mean", statistics.fmean(r["delta"] for r in twin), 3)
    n.count("pool.twin.significant", sum(r["p_holm"] < _ALPHA for r in twin))

    choice = choices[POOL_EXAMPLE]
    if (choice["surrogate"], pathlib.Path(choice["summary_path"]).name) != (
            "sigmoid", "e05_e05_pfn_sigmoid_voice_dep_rep0_summary.json"):
        fail(f"{POOL_EXAMPLE} no longer chooses the sigmoid network: redraw images/escolhaPorDobraFlow.tex")
    for name, arm in (("initial", "base"), ("chosen", "sigmoid")):
        path = results_root / "pfneuron" / f"e05_e05_pfn_{arm}_voice_dep_rep0_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        fold = summary["results"][0]["fold_models"][0]
        if fold["fold"] != 0:
            fail(f"{path}: the first fold is {fold['fold']}, not 0")
        sel = fold["selection"]
        grid = sel["grid"]
        if name == "initial":
            rounds, mean = grid[sel["grid_index"]]["inner_eer"], grid[sel["grid_index"]]["mean_inner_eer"]
            with path.with_name(path.name.replace("_summary.json", "_metrics.csv")).open(newline="", encoding="utf-8") as fh:
                test = next(float(r["eer"]) for r in csv.DictReader(fh) if r["fold"] == "0")
            speakers, k = summary["dataset"]["n_subjects"], summary["config"]["training"]["k_folds"]
            n.count("pool.ex.speakers", speakers)
            n.count("pool.ex.test", speakers // k)
            n.count("pool.ex.train", speakers - speakers // k)
            n.count("pool.ex.rounds", len(rounds))
            n.count("pool.ex.fit", (speakers - speakers // k) * (len(rounds) - 1) // len(rounds))
            n.count("pool.ex.grid", len(grid))
        else:
            row = grid[sel["hidden_grid_index"]]
            rounds, mean, test = row["inner_eer_hidden"], row["mean_inner_eer_hidden"], fold["hidden_layer"]["eer"]
        if f"{statistics.fmean(round(x, 3) for x in rounds):.3f}" != f"{mean:.3f}":
            fail(f"{path}: the mean of the printed rounds is not the printed mean")
        for i, x in enumerate(rounds, 1):
            n.num(f"pool.ex.{name}.r{i}", x, 3)
        n.num(f"pool.ex.{name}.mean", mean, 3)
        n.num(f"pool.ex.{name}.test", test, 3)


def residual_connection(n: Numbers, results_root: pathlib.Path) -> None:
    """skip.*: the networks with and without the residual connection (ch4 sec:resConexaoResidual), from
    17_thesis_skip_report.py: skip.<co|bx>.<dsnn|ann>.b<B>.{with,without,delta,pholm}, the depth test
    skip.depth.*, and the final training loss skip.loss.<dsnn|ann>.b<B>.{with,without}."""
    report = json.loads((results_root / "pfskip_report/report.json").read_text(encoding="utf-8"))
    short = {"coretto": "co", "biomex": "bx"}
    pairs, depth = report["test1_shortcut"], report["test2_depth_vs_b1"]
    for r in pairs:
        key = f"skip.{short[r['base']]}.{r['network']}.b{r['blocks']}"
        n.num(f"{key}.with", r["mean_skip"], 3)
        n.num(f"{key}.without", r["mean_plain"], 3)
        n.num(f"{key}.delta", r["delta"], 3)
        n.num(f"{key}.pholm", r["p_holm"], 3)
    n.count("skip.tests", len(pairs))
    n.count("skip.significant", sum(r["p_holm"] < _ALPHA for r in pairs))
    n.num("skip.pholm.min", min(r["p_holm"] for r in pairs), 3)
    # "no difference passes X": the bound rounds UP, or the sentence would be false in the last digit.
    n.num("skip.ann.bound", math.ceil(1000 * max(abs(r["delta"]) for r in pairs if r["network"] == "ann")) / 1000, 3)
    for r in depth:
        key = f"skip.depth.{short[r['base']]}.{r['network']}.b{r['blocks']}"
        n.num(f"{key}.eer", r["mean_b"], 3)
        n.num(f"{key}.ref", r["mean_b1"], 3)
        n.num(f"{key}.pholm", r["p_holm"], 3)
    n.count("skip.depth.tests", len(depth))
    n.count("skip.depth.significant", sum(r["p_holm"] < _ALPHA for r in depth))
    n.num("skip.depth.pholm.min", min(r["p_holm"] for r in depth), 3)
    for r in report["described"]:
        arm = {"skip": "with", "plain": "without"}[r["arm"]]
        n.num(f"skip.loss.{r['network']}.b{r['blocks']}.{arm}", r["mean_final_train_loss"], 3)


def training_time(n: Numbers, results_root: pathlib.Path) -> None:
    """traintime.*: seconds to train one network in the fixed configuration (phase01), where the DSNN and its twin have the same
    architecture, data, folds and number of epochs, so that only the neuron differs: each ANN training is paired with the DSNN one."""
    dsnn, ann, epochs = [], [], set()
    for twin in sorted((results_root / "phase01").glob("*_ann_*_summary.json")):
        spiking = twin.with_name(twin.name.replace("_ann_", "_dsnn_"))
        a, d = (json.loads(f.read_text(encoding="utf-8"))["results"][0]["fold_models"] for f in (twin, spiking))
        if [m["fold"] for m in a] != [m["fold"] for m in d]:
            fail(f"training time: {twin.name} and {spiking.name} have other folds")
        ann += [m["train_ms"] / 1000 for m in a]
        dsnn += [m["train_ms"] / 1000 for m in d]
        epochs |= {m["epochs_run"] for m in a + d}
    if len(epochs) != 1 or not min(ann) > 0 or not min(dsnn) > 0:
        fail(f"training time: epochs {epochs}, shortest {min(ann)} and {min(dsnn)} s: the two networks are not comparable")
    ratio = [d / a for d, a in zip(dsnn, ann)]
    n.count("traintime.pairs", len(ratio))
    n.count("traintime.epochs", epochs.pop())
    n.num("traintime.dsnn.mean", statistics.fmean(dsnn), 1)
    n.num("traintime.ann.mean", statistics.fmean(ann), 1)
    n.count("traintime.ratio.median", round(statistics.median(ratio)))
    n.count("traintime.ratio.min", math.floor(min(ratio)))
    n.count("traintime.ratio.max", math.ceil(max(ratio)))


def log_floor(n: Numbers, results_root: pathlib.Path) -> None:
    """logfloor.rel.pct: the largest change that the constant inside the logarithm makes in a cepstral coefficient, in percent of the
    largest coefficient of the same vector, over both bases, every signal, wavelet and scale (thesis_log_floor_effect.py). The text
    says "at most", so the value is rounded up."""
    path = results_root / "log_floor_effect.csv"
    if not path.is_file():
        fail(f"{path} is missing; run scripts/analysis/thesis_log_floor_effect.py")
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    if {(r["base"], r["modality"]) for r in rows} != {("coretto", "voice"), ("coretto", "eegpron"), ("coretto", "eegimag"),
                                                      ("biomex", "voice"), ("biomex", "eegpron")}:
        fail(f"{path} does not cover the signals of both bases")
    if any(int(r["n_zero_groups"]) for r in rows):
        fail(f"{path}: groups of zero energy, for which the effect is not defined: say so in chapter 2")
    n.num("logfloor.rel.pct", math.ceil(max(float(r["max_rel_to_max_coeff"]) for r in rows) * 1e4) / 100, 2)


def extractor_fragility(n: Numbers, results_root: pathlib.Path) -> None:
    """pfext.*: how much the full whisper raises the EER of the voice with each family of extractor (ch4 sec:resExtratorSussurro), from
    24_thesis_extractor_fragility_report.py: pfext.<co|bx>.<hc|ae|pca>.{clean,probes.eer,probes.rise,test.eer,test.rise} and
    pfext.<co|bx>.<ae|pca>.<probes|test>.{delta,lo,hi,pholm}. Each rise and each delta is the difference of the rounded numbers the text
    prints next to it, so the reader's own subtraction gives the printed result; the interval and the p come from the unrounded ones."""
    report = json.loads((results_root / "pfext_report/extractor_fragility_report.json").read_text(encoding="utf-8"))
    short = {"coretto2017": "co", "biomex2021": "bx"}
    r4 = lambda x: round(x, 4)
    rises: dict[str, float] = {}
    for name, d in report["described"].items():
        base, family = name.split(":")
        key = f"pfext.{short[base]}.{family}"
        n.num(f"{key}.clean", d["mean_clean_eer"])
        for scope in ("probes", "test"):
            n.num(f"{key}.{scope}.eer", d[f"mean_whisper_{scope}"])
            rises[f"{key}.{scope}"] = r4(r4(d[f"mean_whisper_{scope}"]) - r4(d["mean_clean_eer"]))
            n.num(f"{key}.{scope}.rise", rises[f"{key}.{scope}"])
    tests, deltas, highs = report["tests"], {"co": [], "bx": []}, {"co": [], "bx": []}
    for t in tests:
        b = short[t["base"]]
        key = f"pfext.{b}.{t['family']}.{t['scope']}"
        delta = r4(rises[key] - rises[f"pfext.{b}.{t['reference']}.{t['scope']}"])
        if abs(delta - t["delta"]) > 2e-4:
            fail(f"{key}: the delta of the rounded EERs is {delta}, the tested one is {t['delta']:.6f}")
        n.num(f"{key}.delta", delta)
        n.num(f"{key}.lo", t["ci_low"])
        n.num(f"{key}.hi", t["ci_high"])
        n.num(f"{key}.pholm", t["p_holm"], 4 if t["p_holm"] < 0.001 else 3)
        deltas[b].append(delta)
        highs[b].append(t["ci_high"])
    n.count("pfext.tests", len(tests))
    for b in deltas:
        mine = [t for t in tests if short[t["base"]] == b]
        n.count(f"pfext.{b}.tests", len(mine))
        n.count(f"pfext.{b}.significant", sum(t["p_holm"] < _ALPHA for t in mine))
        n.num(f"pfext.{b}.delta.min", min(deltas[b]))
        n.num(f"pfext.{b}.hi.max", max(highs[b]))
    n.count("pfext.families", len({t["family"] for t in tests}))
    n.count("pfext.bases", len(deltas))
    n.count("pfext.scopes", len({t["scope"] for t in tests}))
    for base, b in short.items():  # the handcrafted extractor each fold chose: the two bases do not choose the same one
        chosen = list(report["described"][f"{base}:hc"]["extractors"].values())
        for scale in ("lfcc", "mel", "bark"):
            n.count(f"pfext.{b}.hc.{scale}", sum(c == f"handcrafted-{scale}" for c in chosen))


def score_normalization(n: Numbers, results_root: pathlib.Path) -> None:
    """snorm.*: the EER with and without the score normalization (ch4 sec:resNormPontuacao), from
    18_thesis_snorm_report.py. Changes are S-norm minus raw; fall/rise are their sizes."""
    report = json.loads((results_root / "snorm_report/snorm_report.json").read_text(encoding="utf-8"))
    families = {"clean": report["family_a_clean"], "whisper": report["family_b_whisper"]}
    for name, rows in families.items():
        # From the rounded columns, as snorm_test.csv prints them: the text and the table show the same number.
        change = [round(r["mean_snorm"], 4) - round(r["mean_raw"], 4) for r in rows]
        n.count(f"snorm.{name}.n", len(rows))
        n.count(f"snorm.{name}.fell", sum(c < 0 for c in change))
        n.count(f"snorm.{name}.rose", sum(c > 0 for c in change))
        n.num(f"snorm.{name}.fall.max", max(-c for c in change), 4)
        if max(change) < 0:
            n.num(f"snorm.{name}.fall.min", min(-c for c in change), 4)
        if max(change) > 0:
            n.num(f"snorm.{name}.rise.max", max(change), 4)
        n.count(f"snorm.{name}.significant", sum(r["p_holm"] < _ALPHA for r in rows))
    n.count("snorm.tests", sum(map(len, families.values())))
    # The factors of the two families, as the text multiplies them.
    for name, factors in (("clean", ("base", "classifier")), ("whisper", ("base", "source", "scope"))):
        sizes = [len({r[f] for r in families[name]}) for f in factors]
        if math.prod(sizes) != len(families[name]):
            fail(f"snorm_report, {name}: {sizes} do not multiply to {len(families[name])} comparisons")
        for factor, size in zip(factors, sizes):
            n.count(f"snorm.{name}.n.{factor}", size)
    first = families["clean"][0]
    if (first["base"], first["classifier"]) != ("coretto", "dsnn"):
        fail(f"snorm_report: the first row is {first['base']}/{first['classifier']}, and the text explains the DSNN on Coretto")
    raw, normalized = round(first["mean_raw"], 4), round(first["mean_snorm"], 4)
    n.num("snorm.ex.raw", raw)
    n.num("snorm.ex.snorm", normalized)
    n.num("snorm.ex.change", normalized - raw)
    n.num("snorm.ex.pholm", first["p_holm"], 3)
    inner = report["described"]
    n.count("snorm.inner.folds", inner["inner_eer_output_folds"])
    n.num("snorm.inner.rise", -inner["mean_inner_eer_minus_snorm_output_only"])


def classic_reference(n: Numbers, results_root: pathlib.Path) -> None:
    """ubm.*: the classic voice reference (ch4 sec:resUbmReferencia), from 19_thesis_ubm_reference.py --compare. The changes
    are the differences of the rounded EERs of tables/ubm_reference.csv, UBM minus the classifier. ubm.x.*: exploratory."""
    report = json.loads((results_root / "ubm_reference/ubm_reference_report.json").read_text(encoding="utf-8"))
    tests, extra = report["tests"], report["exploratory"]
    short = {"coretto": "co", "biomex": "bx"}
    r4 = lambda x: round(x, 4)
    n.count("ubm.tests", len(tests))
    n.count("ubm.significant", sum(t["p_holm"] < _ALPHA for t in tests))
    n.count("ubm.cells", len({(t["base"], t["text"]) for t in tests}))
    sizes = [len({t[f] for t in tests}) for f in ("baseline", "base", "text")]
    if math.prod(sizes) != len(tests):
        fail(f"ubm_reference_report: {sizes} do not multiply to {len(tests)} comparisons")
    for factor, size in zip(("classifiers", "bases", "texts"), sizes):
        n.count(f"ubm.n.{factor}", size)
    for clf in ("dsnn", "ann", "cosine"):
        n.count(f"ubm.higher.{clf}", sum(r4(t["ubm_mean"]) > r4(t["baseline_mean"]) for t in tests if t["baseline"] == clf))
        n.count(f"ubm.x.lower.{clf}", sum(r4(t["ubm_mean"]) < r4(t["baseline_mean"]) for t in extra["nocms_tests"] if t["baseline"] == clf))
    for t, x in zip(tests, extra["nocms_tests"], strict=True):
        if t["key"] != x["key"]:
            fail("ubm_reference_report.json: the two families are not in the same order")
        key = f"ubm.{short[t['base']]}.{t['text']}"
        if t["baseline"] == "dsnn":
            n.num(f"{key}.eer", t["ubm_mean"])
            n.num(f"{key}.x.eer", x["ubm_mean"])
        n.num(f"{key}.{t['baseline']}.eer", t["baseline_mean"])
        n.num(f"{key}.{t['baseline']}.change", r4(t["ubm_mean"]) - r4(t["baseline_mean"]))
        n.num(f"{key}.{t['baseline']}.pholm", t["p_holm"], 3)
        n.num(f"{key}.x.{t['baseline']}.change", r4(x["ubm_mean"]) - r4(x["baseline_mean"]))
        n.num(f"{key}.x.{t['baseline']}.pholm", x["p_holm"], 3)
    n.count("ubm.x.fell", sum(r4(x["ubm_mean"]) < r4(t["ubm_mean"]) for t, x in zip(tests, extra["nocms_tests"]) if t["baseline"] == "dsnn"))
    n.num("ubm.x.dsnn.pholm.min", min(x["p_holm"] for x in extra["nocms_tests"] if x["baseline"] == "dsnn"), 3)
    n.count("ubm.x.significant", sum(x["p_holm"] < _ALPHA for x in extra["nocms_tests"]))
    quiet = extra["quiet_nocms_vs_chance"]
    n.num("ubm.quiet.min", min(q["mean"] for q in quiet))
    n.num("ubm.quiet.max", max(q["mean"] for q in quiet))
    for q in quiet:
        n.num(f"ubm.quiet.{short[q['base']]}.{q['text']}.pholm", q["p_holm"], 3)
    program = load("19_thesis_ubm_reference")
    n.count("ubm.quiet.pct", round(100 * program.QUIET_FRACTION))
    n.num("ubm.chance", program.CHANCE, 1)
    features, _, _ = program.extract_mfcc_vad_quiet(np.random.default_rng(0).normal(size=program.FS))
    n.count("ubm.coefficients", features.shape[1] // 2)  # the other half is how each one changes over time


def encoder_activity(n: Numbers, results_root: pathlib.Path) -> None:
    """fire.*: how much the first encoder layer of the SNN-AE fires before training (ch2 sec:snnAeFrReg), from
    thesis_initial_firing_rate.py; collapse.*: the SNN-AE runs that ended with alpha = beta = 1."""
    with (results_root / "initial_firing_rate.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        n.num(f"fire.{r['signal']}.x{r['scale']}", 100 * float(r["mean"]), 1)
        if r["scale"] == "1":
            n.num(f"fire.{r['signal']}.below", 100 * float(r["share_below_rmin"]), 1)
    sys.path.insert(0, str(HERE.parents[1] / "analysis"))
    import thesis_initial_firing_rate as program
    n.count("fire.draws", program.DRAWS)
    n.count("fire.batch", program.BATCH)
    n.count("fire.neurons", program.FAN_OUT)
    for i, scale in enumerate(program.SCALES, 1):
        n.count(f"fire.scale.{i}", int(scale))
    collapsed = []
    for phase, key in (("phase00", "two"), ("p00depth", "deep")):
        runs = sorted((results_root / phase).glob("e05_*_ae_snn_*_summary.json"))
        if not runs:
            fail(f"{results_root / phase}: no SNN-AE run to count the collapses in")
        done = [json.loads(p.read_text(encoding="utf-8")) for p in runs]
        gone = [d for d in done if d["best_alpha"] == d["best_beta"] == 1.0]
        n.count(f"collapse.{key}.runs", len(done))
        n.count(f"collapse.{key}.n", len(gone))
        collapsed += gone
    encoders = [d["config"]["feature_extraction"]["autoencoder"] for d in collapsed]
    layers = [len(a["encoder_layer_spec"]) for a in encoders]
    n.count("collapse.layers.min", min(layers))
    n.count("collapse.layers.max", max(layers))
    n.count("collapse.voice", sum(d["modality"] != "eeg" for d in collapsed))
    n.count("collapse.not.direct", sum(a["encoding"] != "direct" for a in encoders))
    n.count("collapse.unregularized", sum(not a["firing_rate_reg_lambda"] > 0 for a in encoders))
    n.num("collapse.d10", max(d["best_d_truth"] for d in collapsed))
    n.num("ae.reg.lambda", _PARAMS.get("experiment.autoencoder.firing_rate_reg_lambda"), 1)
    n.num("ae.reg.rmin", _PARAMS.get("experiment.autoencoder.firing_rate_min"), 2)
    n.num("ae.reg.rmax", _PARAMS.get("experiment.autoencoder.firing_rate_max"), 2)


def literature_search_counts(n: Numbers, results_root: pathlib.Path) -> None:
    """lit.search.<key>: result counts from the 2026-11-12 literature update CSV (ch2 sec:atualizacaoBusca)."""
    path = results_root / "literature_search_counts.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        fail(f"{path}: no rows in literature_search_counts.csv")
    for r in rows:
        n.count(f"lit.search.{r['key']}", int(r["count"]))
    dates = {r["date"] for r in rows}
    if len(dates) != 1:
        fail(f"{path}: the update was made on one day, and the file has {sorted(dates)}")
    day = lambda iso: "/".join(reversed(iso.split("-")))  # 2026-11-12 -> 12/11/2026
    updated = dates.pop()
    n.text("lit.update.date", day(updated))
    # The period of the original search, as it was typed in the three search engines.
    period = list(csv.DictReader((results_root / "literature_search_period.csv").open(encoding="utf-8")))
    if [r["search"] for r in period] != ["original"]:
        fail("literature_search_period.csv: expected one row, the original search")
    for end in ("from", "to"):
        n.text(f"lit.original.{end}", day(period[0][end]))
        n.text(f"lit.original.{end}.iso", period[0][end])
        n.text(f"lit.original.{end}.year", period[0][end][:4])
    days = (datetime.date.fromisoformat(updated) - datetime.date.fromisoformat(period[0]["to"])).days
    n.count("lit.update.gap_months", round(days / (365.25 / 12)))


def historical_facts(n: Numbers, results_root: pathlib.Path) -> None:
    """hist.*: facts measured from git history by thesis_historical_facts.py (results/thesis/historical_facts.csv)."""
    path = results_root / "historical_facts.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        fail(f"{path}: no rows in historical_facts.csv")
    for r in rows:
        k, val = r["key"], r["value"]
        if k in {"hist.eeg_scales.files", "hist.eeg_scales.pairs", "hist.eeg_scales.pairs_equal",
                 "hist.eeg_scales.pairs_differ", "hist.block_mean.files", "hist.block_mean.configs"}:
            n.count(k, int(val))
        elif k == "hist.eeg_scales.diff_wavelets":
            n.text(k, val)
        elif k in {"hist.eeg_scales.diff_min", "hist.eeg_scales.diff_max"}:
            fv = float(val)
            n.num(f"{k}.mantissa1", fv * 1e6, 1)
            n.num(f"{k}.mantissa2", fv * 1e6, 2)
        else:
            n.num(k, float(val), 4)
            if k in {"hist.block_mean.all.eer_min", "hist.block_mean.all.eer_max"}:
                n.num(f"{k}.2", float(val), 2)


def ch3_facts(n: Numbers, base_facts_path: pathlib.Path) -> None:
    """Facts read from importer/converter/C++/figure sources for chapter 3 (08-proposedApproach.tex)."""
    # 0. Coretto sample rates from importer (cross-checked against ThesisDataset.cpp)
    co_imp = (HERE.parents[1] / "data/import_mat_dataset_to_sqlite.py").read_text(encoding="utf-8")
    m_co_eeg = re.search(r"^EEG_SR\s*=\s*(\d+)", co_imp, re.M)
    m_co_aud = re.search(r"^AUDIO_SR\s*=\s*(\d+)", co_imp, re.M)
    if not (m_co_eeg and m_co_aud):
        fail("import_mat_dataset_to_sqlite.py: EEG_SR or AUDIO_SR not found")
    co_eeg_sr, co_aud_sr = int(m_co_eeg.group(1)), int(m_co_aud.group(1))
    ds_cpp = (HERE.parents[2] / "src/experiments/thesis/lib/src/ThesisDataset.cpp").read_text(encoding="utf-8")
    m_cpp_e = re.search(r"kCorettoEegRateHz\s*=\s*([0-9.]+)", ds_cpp)
    m_cpp_v = re.search(r"kCorettoVoiceRateHz\s*=\s*([0-9.]+)", ds_cpp)
    if not (m_cpp_e and m_cpp_v) or int(float(m_cpp_e.group(1))) != co_eeg_sr or int(float(m_cpp_v.group(1))) != co_aud_sr:
        fail("Coretto sample rates disagree between import_mat_dataset_to_sqlite.py and ThesisDataset.cpp")
    n.count("base.coretto.eeg.sample.rate", co_eeg_sr)
    n.count("base.coretto.voice.sample.rate", co_aud_sr)
    # 1. BIOMEX filter edge margin from biomex_to_sqlite.py
    bx_src = (HERE.parents[1] / "data/biomex_to_sqlite.py").read_text(encoding="utf-8")
    m_lp = re.search(r"^CORETTO_LP_ORDER\s*=\s*(\d+)", bx_src, re.M)
    m_hp = re.search(r"^CORETTO_HP_ORDER\s*=\s*(\d+)", bx_src, re.M)
    if not (m_lp and m_hp):
        fail("biomex_to_sqlite.py: CORETTO_LP_ORDER or CORETTO_HP_ORDER not found")
    lp_ord, hp_ord = int(m_lp.group(1)), int(m_hp.group(1))
    n.count("base.biomex.filter.lp_order", lp_ord)
    n.count("base.biomex.filter.hp_order", hp_ord)
    n.count("base.biomex.filter.edge", (lp_ord + hp_ord) // 2)
    m_band = re.search(r"^BAND_HZ\s*=\s*\(([0-9.]+),\s*([0-9.]+)\)", bx_src, re.M)
    if not m_band:
        fail("biomex_to_sqlite.py: BAND_HZ not found")
    n.num("base.biomex.filter.lo_hz", float(m_band.group(1)), 0)
    n.num("base.biomex.filter.hi_hz", float(m_band.group(2)), 0)
    # The band is the one the authors of the Coretto base applied to their own EEG; the converter repeats it on BIOMEX-DB.
    n.num("base.coretto.eeg.filter.lo_hz", float(m_band.group(1)), 0)
    n.num("base.coretto.eeg.filter.hi_hz", float(m_band.group(2)), 0)
    m_folds = re.search(r"^FOLDS, SEED = (\d+), (\d+)", (HERE.parents[1] / "analysis/thesis_ae_input_reference.py").read_text(encoding="utf-8"), re.M)
    if not m_folds:
        fail("thesis_ae_input_reference.py: FOLDS, SEED not found")
    n.count("aeinput.folds", int(m_folds.group(1)))
    n.count("aeinput.seed", int(m_folds.group(2)))
    # 2. LeakyReLU default negative slope from C++ header
    leaky_src = (HERE.parents[2] / "include/layers/activations/LeakyReLU.hpp").read_text(encoding="utf-8")
    m_sl = re.search(r"LeakyReLUImpl\s*\(\s*float\s+alpha_\s*=\s*([0-9.eE+-]+)[fF]?\s*\)", leaky_src)
    if not m_sl:
        fail("LeakyReLU.hpp: default alpha_ not found")
    n.num("cpp.leaky_relu.slope", float(m_sl.group(1)), 2)
    # 3. Minimum peaks for jitter/shimmer from ThesisHandcraftedFeatures.cpp
    hc_src = (HERE.parents[2] / "src/experiments/thesis/lib/src/ThesisHandcraftedFeatures.cpp").read_text(encoding="utf-8")
    m_pk = re.search(r"if\s*\(\s*peaks\.size\(\)\s*<\s*(\d+)\s*\)", hc_src)
    if not m_pk:
        fail("ThesisHandcraftedFeatures.cpp: peaks.size() < N threshold not found")
    n.count("cpp.descriptor.min_peaks", int(m_pk.group(1)))
    # 4. Extra LIF parameters in SNN-AE (params declared in LifBPTT.hpp x 2 LIF layers)
    lif_src = (HERE.parents[2] / "include/layers/spiking/LifBPTT.hpp").read_text(encoding="utf-8")
    m_lif = re.search(r"std::array<Tensor\*,\s*(\d+)>\s*param_ptrs_", lif_src)
    if not m_lif:
        fail("LifBPTT.hpp: param_ptrs_ array size not found")
    n_lif_params = int(m_lif.group(1))
    n_lif_layers = 2  # encoder LIF + decoder LIF (SNN-AE)
    n.count("snn.ae.extra_params", n_lif_params * n_lif_layers)
    # 5. Numbered steps in images/processoPesquisa*.tex (\fttl{N[a-z]?.) — fail on any hole
    img_dir = THESIS_TABLES.parent / "images"
    steps: set[int] = set()
    for tex in sorted(img_dir.glob("processoPesquisa*.tex")):
        for m in re.finditer(r"\\fttl\{(\d+)[a-z]?\.", tex.read_text(encoding="utf-8")):
            steps.add(int(m.group(1)))
    if not steps:
        fail(f"{img_dir}: no numbered \\fttl steps found in processoPesquisa*.tex")
    expected_steps = set(range(1, max(steps) + 1))
    if steps != expected_steps:
        missing = sorted(expected_steps - steps)
        fail(f"{img_dir}: processoPesquisa*.tex step numbering has hole(s): missing {missing}")
    n.count("fig.process.steps", len(steps))
    # 6. Early-fusion EEG sample shares & discarded block-mean bin sizes from base_facts.csv
    with base_facts_path.open(encoding="utf-8") as fh:
        bf = {r["key"]: r["value"] for r in csv.DictReader(fh)}
    co_v = int(bf["base.coretto.voice.window.samples"])
    co_e = int(bf["base.coretto.eeg.channels"]) * int(bf["base.coretto.eeg.channel.samples"])
    bx_v = int(bf["base.biomex.voice.window.samples"])
    bx_e = int(bf["base.biomex.eeg.channels"]) * int(bf["base.biomex.eeg.channel.samples"])
    n.num("ae.early.eeg_share.coretto", 100.0 * co_e / (co_v + co_e), 1)
    n.num("ae.early.eeg_share.biomex", 100.0 * bx_e / (bx_v + bx_e), 1)
    n.count("ae.block.voice.samples", co_v // 256)
    n.num("ae.block.voice.ms", 1000.0 * (co_v // 256) / co_aud_sr, 1)
    n.count("ae.block.eeg.samples", co_e // 256)
    n.num("ae.welch.voice.hz", (co_aud_sr / 2.0) / 256.0, 2)
    n.count("ae.welch.eeg.hz", int((co_eeg_sr / 2.0) / 256.0))
    # 7. Remaining Chapter 3 derived/TOML/C++ facts (part-102 B)
    co_pron = int(bf["base.coretto.trials.pronounced"])
    co_subj = int(bf["base.coretto.subjects"])
    n.num("co.pron.per_speaker", co_pron / co_subj, 1)
    n.count("base.coretto.df", co_subj - 1)
    # Zero-padding sizes
    def _next_pow2(x: int) -> int:
        return 1 << (x - 1).bit_length()
    n.count("base.coretto.eeg.total_samples", co_e)
    n.count("base.biomex.eeg.total_samples", bx_e)
    n.count("base.coretto.eeg.padded", _next_pow2(co_e))
    n.count("base.biomex.eeg.padded", _next_pow2(bx_e))
    n.count("base.coretto.voice.padded", _next_pow2(co_v))
    n.count("base.biomex.voice.padded", _next_pow2(bx_v))
    # Phase 00 combinatorics imported from 00_thesis_generate_profiles.py (zero typed counts)
    import importlib.util as _ilu
    _gen_spec = _ilu.spec_from_file_location("thesis_gen_profiles", HERE / "00_thesis_generate_profiles.py")
    _gen = _ilu.module_from_spec(_gen_spec)
    _gen_spec.loader.exec_module(_gen)
    n_wav = len(_gen.WAVELETS)
    n_desc = len(_PARAMS.get("experiment.dtwpt.descriptors"))
    n_sizes = len(_gen.SIZES)
    n_enc = len(_gen.ENCODINGS)
    _p00_dir = HERE.parents[2] / "src/experiments/thesis/profiles/phase00"
    _voice_hc = sorted(_p00_dir.glob("p00_hc_*_voice.json"))
    _eeg_hc = sorted(_p00_dir.glob("p00_hc_*_eegpron.json"))
    n.count("p00.n.wavelets", n_wav)
    n.count("p00.n.descriptors", n_desc)
    n.count("p00.n.hc.voice", len(_voice_hc))
    n.count("p00.n.hc.eeg", len(_eeg_hc))
    n.count("p00.n.hc.eeg_repeated", len(_voice_hc) - len(_eeg_hc))
    n.count("p00.n.ae", n_sizes * n_enc + n_sizes)
    n.count("p00.n.pca", len(_gen.PCA_K))
    # SNN-AE temporal encoding noise & thresholds
    ae_t = _PARAMS.get("experiment.autoencoder.snn_time_steps")
    n.count("ae.snn.t", ae_t)
    n.num("ae.snn.vth.direct", _PARAMS.get("experiment.autoencoder.vth_direct"), 1)
    n.num("ae.snn.vth.temporal", _PARAMS.get("experiment.autoencoder.vth_temporal"), 1)
    n.num("ae.enc.poisson.sigma", math.sqrt(0.25 / ae_t), 3)
    n.num("ae.enc.poisson.sigma.pct", 100.0 * math.sqrt(0.25 / ae_t), 1)
    n.num("ae.enc.latency.half_step", 0.5 / (ae_t - 1), 3)
    n.num("ae.enc.latency.offset0", 1.0 / ae_t, 4)
    # Bark/Mel vector sizes
    n.count("scale.voice.bark.values", int(n.values["scale.voice.bark.groups"][1]) * n_desc)
    n.count("scale.voice.mel.values", int(n.values["scale.voice.mel.groups"][1]) * n_desc)
    # Whisper LPC synthesis parameters from VoiceDegradation.cpp
    vd_src = (HERE.parents[2] / "src/experiments/thesis/lib/src/VoiceDegradation.cpp").read_text(encoding="utf-8")
    m_fr = re.search(r"std::lround\(([0-9.]+)\s*\*\s*sample_rate_hz\s*/\s*2\.0\)\)\s*\*\s*2", vd_src)
    m_or = re.search(r"(\d+)\s*\+\s*std::lround\(sample_rate_hz\s*/\s*([0-9.]+)\)", vd_src)
    if not (m_fr and m_or):
        fail("VoiceDegradation.cpp: frame or LPC order formula not found")
    wh_frame = round(float(m_fr.group(1)) * co_aud_sr / 2.0) * 2
    wh_order = int(m_or.group(1)) + round(co_aud_sr / float(m_or.group(2)))
    n.count("whisper.lpc.frame_samples", wh_frame)
    n.count("whisper.lpc.hop_samples", wh_frame // 2)
    n.count("whisper.lpc.order", wh_order)
    # Praat shimmer amplitude factor passed by 05_thesis_dysphonia_calibration.py
    cal_src = (HERE / "05_thesis_dysphonia_calibration.py").read_text(encoding="utf-8")
    m_sf = re.search(r"periodicity\(x,\s*span,\s*[0-9.]+,\s*([0-9.]+)\)", cal_src)
    if not m_sf:
        fail("05_thesis_dysphonia_calibration.py: shimmer amplitude factor not found")
    sf = float(m_sf.group(1))
    n.num("cal.praat.shimmer_factor", sf, 1)
    n.num("cal.praat.shimmer_db_cap", 20.0 * math.log10(sf), 1)


def tdbn_ablation(n: Numbers, report: pathlib.Path) -> None:
    """tdbn.*: the tdBN ablation (12_thesis_tdbn_ablation_report.py): how many of the cells have
    the lower EER with tdBN, the delta (tdBN minus none), the p-values, the training loss, and
    the per-layer firing rates of the two arms on each base (tdbn.<co|bx>.<none|tdbn>.fr*)."""
    def rows(name: str) -> list[dict]:
        with (report / name).open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    cells = rows("tdbn_ablation_cells.csv")
    delta = [float(r["delta"]) for r in cells]
    n.count("tdbn.cells", len(cells))
    n.count("tdbn.better", sum(d < 0 for d in delta))
    n.count("tdbn.worse", sum(d > 0 for d in delta))
    n.num("tdbn.delta.mean", statistics.fmean(delta))
    n.num("tdbn.delta.min", min(delta))
    n.num("tdbn.delta.max", max(delta))
    n.num("tdbn.p.min", min(float(r["p_value"]) for r in cells), 3)
    n.num("tdbn.pholm.min", min(float(r["p_holm"]) for r in cells), 3)
    n.count("tdbn.significant", sum(int(r["significant_0.05"]) for r in cells))
    n.count("tdbn.loss.higher",
            sum(float(r["train_loss_tdbn"]) > float(r["train_loss_none"]) for r in cells))
    layers = rows("tdbn_ablation_layers.csv")
    for prefix, base in (("pftd", "co"), ("pfbxtd", "bx")):
        for arm in ("none", "tdbn"):
            mine = [r for r in layers if r["base"] == prefix and r["arm"] == arm]
            if len(mine) != 3:
                fail(f"{report}: {len(mine)} layer rows for {prefix} {arm}, expected 3")
            rate = [100 * float(r["mean_rate"]) for r in mine]
            n.num(f"tdbn.{base}.{arm}.frmin", min(rate), 1)
            n.num(f"tdbn.{base}.{arm}.frmax", max(rate), 1)
    n.num("tdbn.silent.max", 100 * max(float(r["max_silent_share"]) for r in layers), 1)


def response_time(n: Numbers, path: pathlib.Path) -> None:
    """rt.*: the slowest vector of each kind of extractor, the slowest network, the comparison and their sum, per base
    and source. Every time is rounded UP to 0.1 ms, so the printed stages add up to the printed sum."""
    rt = load("15_thesis_response_time")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["slowed_down_by_the_power_supply_or_heat"]:
        fail(f"{path}: the device was slowed down in {d['slowed_down_by_the_power_supply_or_heat']}; measure those tables again.")
    n.count("rt.limit.ms", int(d["limit_ms"]))
    n.count("rt.limit.s", int(d["limit_ms"] / 1000))
    n.count("rt.repeats", d["repeats"])
    n.count("rt.toolong", len(d["too_slow"]))
    n.count("rt.extractors.voice", d["counted"]["voice"])
    n.count("rt.extractors.eeg", d["counted"]["eegpron"])
    n.count("rt.networks", d["counted"]["networks"])
    rows = []
    for base, found in d["bases"].items():
        p = {"coretto2017": "rt.co", "biomex2021": "rt.bx"}[base]
        network, comparison = rt.up(found["network"]["max_ms"]), rt.up(found["cosine"]["max_ms"])
        n.num(f"{p}.network", network, 1)
        n.num(f"{p}.comparison", comparison, 1)
        for source, attempts in found["attempts"].items():
            vectors = {k: rt.up(attempts[kind]["extractor_ms"]) for k, kind in rt.IN_THE_TEXT.items()}
            for k, v in vectors.items():
                n.num(f"{p}.{source}.{k}", v, 1)
            slowest = max(vectors, key=vectors.get)
            total = vectors[slowest] + network + comparison
            n.num(f"{p}.{source}.attempt", total, 1)
            n.num(f"{p}.{source}.percent", rt.up(100 * total / d["limit_ms"]), 1)
            rows.append((total, vectors[slowest], network, comparison, base, source, attempts[rt.IN_THE_TEXT[slowest]]["extractor"], slowest))
    total, vector, network, comparison, base, source, extractor, kind = max(rows)
    for key, v in (("attempt", total), ("vector", vector), ("network", network), ("comparison", comparison),
                   ("percent", rt.up(100 * total / d["limit_ms"]))):
        n.num(f"rt.worst.{key}", v, 1)
    n.text("rt.worst.where", f"{base}/{source}/{kind}")
    taps = re.search(r"daub(\d+)", extractor)
    n.count("rt.worst.taps", int(taps[1]) if taps else 2)  # haar: 2
    n.num("rt.learned.max", max(float(n.values[f"rt.{b}.{s}.{k}"][1]) for b in ("co", "bx") for s in rt.SOURCES for k in ("pca", "ann", "snn")), 1)
    n.num("rt.network.max", max(float(n.values[f"rt.{b}.network"][1]) for b in ("co", "bx")), 1)
    facts = {k: int(n.values[f"base.{k}"][1]) for b in ("coretto", "biomex")
             for k in (f"{b}.voice.window.samples", f"{b}.eeg.channels", f"{b}.eeg.channel.samples")}
    for p, b in (("co", "coretto"), ("bx", "biomex")):  # what the DTWPT filters: the signal padded to a power of two
        voice, eeg = facts[f"{b}.voice.window.samples"], facts[f"{b}.eeg.channels"] * facts[f"{b}.eeg.channel.samples"]
        for key, size in (("voice", voice), ("eeg", eeg), ("early", voice + eeg)):
            n.count(f"rt.{p}.samples.{key}", size)
            n.count(f"rt.{p}.padded.{key}", next_pow2(size))


ENERGY_HEADER = HERE.parents[2] / "src/experiments/meeting01/lib/include/Meeting01Energy.hpp"
# Horowitz 2014, Fig. 1.1.9, pJ per 64-bit access. The model has no DRAM price: it refuses a memory that needs one.
DRAM_PJ = (1300, 2600)


def memory_price(n: Numbers, results_root: pathlib.Path) -> None:
    """memp.*: what one memory access costs in the energy estimate (ch. 3, tab:precoMemoria), read from the C++ that
    prices it: the three sizes Horowitz measured, two layers priced on the line between them, and the largest memory
    accepted. The first layer is the widest residual block of the classifiers (256 -> 256), the second the output layer
    of the widest autoencoder of the preliminary study's window test (512 -> 1024)."""
    text = ENERGY_HEADER.read_text(encoding="utf-8")
    block = re.search(r"kSramPoints\{\s*\{(.*?)\}\s*\};", text, re.S)
    points = [(int(float(a) * float(b or 1)), float(pj)) for a, b, pj in
              re.findall(r"\{\s*([\d.]+) \* ([\d.]+)(?: \* 1024\.0)?, ([\d.]+)\}", block.group(1))] if block else []
    if points != [(8192, 10.0), (32768, 20.0), (1048576, 100.0)]:
        fail(f"{ENERGY_HEADER}: the prices read are {points}; the thesis's table and equation describe three others")
    limit = re.search(r"kMaxSramBytes = ([\d.]+) \* ([\d.]+) \* kWordBytes;", text)
    word = re.search(r"kWordBytes = ([\d.]+);", text)
    if not limit or not word:
        fail(f"{ENERGY_HEADER}: no kMaxSramBytes or kWordBytes to read")
    word_bytes = int(float(word.group(1)))
    largest = int(float(limit.group(1)) * float(limit.group(2)) * word_bytes)
    for (size, pj), name in zip(points, ("small", "middle", "large")):
        n.count(f"memp.{name}.kb", size // 1024)
        n.count(f"memp.{name}.pj", int(pj))
    n.put("memp.dram.min", f"{DRAM_PJ[0]}")
    n.put("memp.dram.max", f"{DRAM_PJ[1]}")
    n.count("memp.dram.ratio", int(DRAM_PJ[0] / points[2][1]))
    n.count("memp.word", word_bytes)
    (_, p1), (b1, p2) = points[1], points[2]
    b0 = points[1][0]
    for key, inputs, outputs in (("block", 256, 256), ("window", 512, 1024)):
        numbers = (inputs + 1) * outputs
        size = numbers * word_bytes
        if size % 1024:
            fail(f"memp.{key}: {size} bytes is not a whole number of KB; the text prints it as one")
        n.count(f"memp.{key}.in", inputs)
        n.count(f"memp.{key}.out", outputs)
        n.put(f"memp.{key}.numbers", f"{numbers // 1000}\\,{numbers % 1000:03d}", f"{numbers:,}")
        n.count(f"memp.{key}.kb", size // 1024)
        n.count(f"memp.{key}.over", (size - b0) // 1024)
        n.num(f"memp.{key}.pj", p1 + (p2 - p1) * (size - b0) / (b1 - b0), 1)
    n.count("memp.line.span", (b1 - b0) // 1024)
    n.count("memp.line.rise", int(p2 - p1))
    if size != largest:
        fail(f"the largest memory accepted is {largest} bytes, and the layer the text gives as the reason has {size}")
    n.count("memp.limit.kb", largest // 1024)
    widest = 0
    for phase in ("perfold", "pfbiomex", "pfworld", "pfbxworld", "pftdbn"):
        grids = sorted((results_root / phase).glob("*_selection_grid.csv"))
        if not grids:
            fail(f"{results_root / phase} has no selection grid")
        for path in grids:
            with path.open(newline="", encoding="utf-8") as fh:
                sizes = [int(row["param_count"]) for row in csv.DictReader(fh)]
            if not sizes and "_cosine_" not in path.name:  # the cosine control has no network to choose
                fail(f"{path} has no network")
            widest = max([widest, *sizes])
    n.count("memp.net.kb", math.ceil(widest * word_bytes / 1024))


PRELIM_WINDOWS = (64, 128, 256, 512, 1024)  # checked against the columns of prelim_window_choice.csv


def prelim_window(n: Numbers, tables: pathlib.Path, paper_config: pathlib.Path) -> None:
    """prelim.window.*: the window length of the preliminary study (appendix, sec:janela), read from the two tables that
    12_meeting01_window_choice.py --tables writes. .folds and .chosen.<M>: folds of the results, and how many took each length;
    .<ds>.<M>.{val,pca,ann,snn,dpca,annwins}: validation error, test errors, ANN-AE minus PCA, groups where the ANN-AE erred less;
    .<voice|eeg>.{first,last}: the shortest and the longest window, in ms (voice) and s (EEG)."""
    shown = {"FSDD": "fsdd", "AudioMNIST": "audiomnist", "EEGMMIDB": "eegmmidb", "Siena": "siena"}
    chosen, folds = collections.Counter(), 0
    with (tables / "prelim_window_choice.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            folds += int(row["folds"])
            for m in PRELIM_WINDOWS:
                if row[f"error{m}"]:
                    n.num(f"prelim.window.{shown[row['base']]}.{m}.val", float(row[f"error{m}"]))
                    chosen[m] += int(row[f"chosen{m}"])
    if sum(chosen.values()) != folds:
        fail(f"prelim_window_choice.csv: {sum(chosen.values())} choices for {folds} folds")
    n.count("prelim.window.folds", folds)
    for m in PRELIM_WINDOWS:
        n.count(f"prelim.window.chosen.{m}", chosen[m])
    groups: dict[str, set[int]] = {}
    with (tables / "prelim_window_test.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = f"prelim.window.{shown[row['base']]}.{row['length']}"
            for column, short in (("pca", "pca"), ("ann", "ann"), ("snn", "snn"), ("ann_minus_pca", "dpca")):
                n.num(f"{key}.{short}", float(row[column]))
            n.count(f"{key}.annwins", int(row["ann_wins"]))
            groups.setdefault(shown[row["base"]], set()).add(int(row["groups"]))
    for ds, sizes in groups.items():
        if len(sizes) != 1:
            fail(f"prelim_window_test.csv: {ds} was tested on {sorted(sizes)} groups, by length; the errors would not compare")
        n.count(f"prelim.window.{ds}.groups", sizes.pop())
    rates = dict(re.findall(r"\\newcommand\{\\cfgRate(\w+)\}\{(\d+)\}", paper_config.read_text(encoding="utf-8")))
    if rates["Fsdd"] != rates["Audiomnist"] or rates["Eegmmidb"] != rates["Siena"]:
        fail(f"{paper_config}: the text gives one sample rate to each kind of signal, the study has {rates}")
    n.count("prelim.window.voice.rate", int(rates["Fsdd"]))
    n.count("prelim.window.eeg.rate", int(rates["Eegmmidb"]))
    for place, m in (("first", PRELIM_WINDOWS[0]), ("last", PRELIM_WINDOWS[-1])):
        n.num(f"prelim.window.voice.{place}", 1000 * m / int(rates["Fsdd"]), 0)
        n.num(f"prelim.window.eeg.{place}", m / int(rates["Eegmmidb"]), 1)
    n.count("prelim.window.pieces", PRELIM_WINDOWS[-1] // PRELIM_WINDOWS[0])
    with (tables / "prelim_window_choice.csv").open(newline="", encoding="utf-8") as fh:
        if [int(c.removeprefix("error")) for c in next(csv.reader(fh)) if c.startswith("error")] != list(PRELIM_WINDOWS):
            fail(f"prelim_window_choice.csv: its lengths are not {PRELIM_WINDOWS}")
    for i, m in enumerate(PRELIM_WINDOWS, 1):
        n.count(f"prelim.window.length.{i}", m)
    # The code layer shrinks every window by the same factor, which each kind of signal has of its own.
    start = int(n.values["prelim.pre.window"][1])
    for kind, sets in (("voice", ("fsdd", "audiomnist")), ("eeg", ("eegmmidb", "siena"))):
        factor = start // _only([int(n.values[f"prelim.main.{ds}.latent"][1]) for ds in sets], f"code size of {kind}")
        n.count(f"prelim.window.{kind}.factor", factor)
        n.count(f"prelim.window.{kind}.code.first", PRELIM_WINDOWS[0] // factor)
        n.count(f"prelim.window.{kind}.code.last", PRELIM_WINDOWS[-1] // factor)
    gap = max(abs(float(n.values[f"prelim.window.{ds}.{PRELIM_WINDOWS[0]}.dpca"][1])) for ds in ("fsdd", "audiomnist"))
    n.num("prelim.window.voice.bound", math.ceil(100 * gap) / 100, 2)  # "smaller than": rounds up


def autoencoder_quality(n: Numbers) -> None:
    """aeq.*: which autoencoder builds the best feature vector (ch. 4, sec:aeQualidade). The values are those of
    16_thesis_autoencoder_quality.py, which writes the four tables: the best of each kind on the whole base, what more encoder
    layers do, the ANN-AE against the SNN-AE inside each fold, and the best autoencoder of each fold against the best
    handcrafted extractor."""
    quality = load("16_thesis_autoencoder_quality")
    n.count("aeq.alternatives", quality.alternatives())
    n.count("aeq.folds", quality.FOLDS)
    for s, best in quality.whole_base().items():
        printed = {kind: round(row["mean"], 4) for kind, row in best.items()}  # differences of the printed values, as a reader does them
        for kind, row in best.items():
            n.num(f"aeq.{s}.{kind}.dpen", row["mean"])
        n.text(f"aeq.{s}.ann.label", quality.configuration(best["ann"]))
        n.num(f"aeq.{s}.ann.sd", best["ann"]["sd"])
        n.num(f"aeq.{s}.gain", printed["snn2"] - printed["other"])  # both with two encoder layers
        n.num(f"aeq.{s}.gain.abs", abs(printed["snn2"] - printed["other"]))
        n.num(f"aeq.{s}.gain.sd", best["other"]["sd"])
        n.num(f"aeq.{s}.gap", printed["snn"] - printed["ann"])
        n.num(f"aeq.{s}.pcagap", printed["pca"] - printed["ann"])
        n.num(f"aeq.{s}.hcgap.sigmas", (best["ann"]["mean"] - best["hc"]["mean"]) / best["hc"]["loso"], 1)
        n.text(f"aeq.{s}.other.neuron", best["other"]["neuron"])
    for kind, signals in quality.by_depth().items():
        for s, layers in signals.items():
            for k, values in layers.items():
                n.num(f"aeq.depth.{kind}.{s}.{k}", statistics.mean(values))
                n.num(f"aeq.depth.{kind}.{s}.{k}.max", max(values))
                n.num(f"aeq.depth.{kind}.{s}.{k}.min", min(values))
            first, last = (round(statistics.mean(layers[k]), 4) for k in (min(layers), max(layers)))
            n.num(f"aeq.depth.{kind}.{s}.drop", first - last)
    others = quality.against_the_others()
    for (b, s), r in others.items():
        for kind in ("hc", "pca", "two", "ae"):
            n.num(f"aeq.{b}.{s}.fold.{kind}", r[kind])
        n.count(f"aeq.{b}.{s}.fold.wins", r["wins"])
        n.count(f"aeq.{b}.{s}.fold.wins.two", r["wins_two"])
        n.count(f"aeq.{b}.{s}.fold.wins.pca", r["wins_pca"])
        for family, k in r["n"].items():
            n.count(f"aeq.{b}.{s}.n.{family}", k)
    n.count("aeq.fold.total", quality.FOLDS * len(others))
    n.count("aeq.fold.kept", sum(quality.FOLDS - r["wins"] for r in others.values()))
    n.count("aeq.bx.voice.layers.min", min(others["bx", "voice"]["layers"]))
    n.count("aeq.bx.voice.layers.max", max(others["bx", "voice"]["layers"]))
    n.text("aeq.bx.voice.kinds", "+".join(others["bx", "voice"]["kinds"]))
    n.count("aeq.fold.pcawins.elsewhere", sum(r["pca_wins"] for key, r in others.items() if key != ("bx", "voice")))
    for b, signals in quality.within_folds().items():
        for s, r in signals.items():
            n.count(f"aeq.{b}.{s}.annwins", r["ann_wins"])
            n.num(f"aeq.{b}.{s}.gap", r["snn"]["mean"] - r["ann"]["mean"])
            for kind in ("ann", "snn"):
                n.text(f"aeq.{b}.{s}.{kind}.label", r[kind]["label"])


def short_vectors(n: Numbers, tables: pathlib.Path) -> None:
    """sv.*: does the paraconsistent score prefer very short vectors? (ch. 4, sec:vetoresCurtos), from 22_thesis_short_vectors.py.
    .hand.<one|two>.*: every step of the example, counted again here from its eight recordings; .sim.<case>.<k>.{d,eer};
    .<co|bx>.<signal>.<k>.{d,eer}; .<co|bx>.<signal>.{short,k,keer,rise,wins,winsall}: folds that take fewer than 8 values, the
    sizes with the lowest mean score and EER, EER of the first minus EER of 8, folds the best autoencoder wins against the PCA."""
    program = load("22_thesis_short_vectors")
    hand = program.by_hand()
    groups = (hand["A"], hand["B"])
    for name, width in (("one", 1), ("two", 2)):
        spans = [[max(r[j] for r in g) - min(r[j] for r in g) for j in range(width)] for g in groups]
        inside = sum(min(r[j] for r in other) <= x[j] <= max(r[j] for r in other)
                     for g, other in (groups, groups[::-1]) for x in g for j in range(width))
        most = len(groups) * (len(groups) - 1) * len(groups[0]) * width
        alpha, beta = 1 - max(sum(s) / width for s in spans), inside / most
        g1, g2 = alpha - beta, alpha + beta - 1
        distance, extra = math.hypot(g1 - 1, g2), program.PENALTY * abs(g2)
        if any(abs(a - b) > 1e-12 for a, b in zip((alpha, beta, distance + extra), hand[name], strict=True)):
            fail(f"short vectors: the example counted here differs from by_hand() ({name})")
        n.count(f"sv.hand.{name}.r", inside)
        n.count(f"sv.hand.{name}.f", most)
        for key, value, digits in (("alpha", alpha, 2), ("beta", beta, 3), ("gone", g1, 3), ("gtwo", g2, 3), ("dist", distance, 4),
                                   ("extra", extra, 4), ("d", distance + extra, 4)):
            n.num(f"sv.hand.{name}.{key}", value, digits)
    for key, value in (("speakers", program.SPEAKERS), ("recordings", program.RECORDINGS), ("enrol", program.ENROL),
                       ("probe", program.RECORDINGS - program.ENROL), ("draws", program.DRAWS)):
        n.count(f"sv.sim.{key}", value)
    n.count("sv.sizes", len(program.SIZES))
    for i, k in enumerate(program.SIZES, 1):
        n.count(f"sv.size.{i}", k)
    n.count("sv.size.last", program.SIZES[-1])
    n.count("sv.sim.useful", program.USEFUL)
    n.num("sv.close", program.CLOSE, 2)
    names = {(base, signal): (key[0][:2].replace("bi", "bx"), key[1]) for key, (base, signal, _, _) in program.SIGNALS.items()}
    for file, where in (("simulation", lambda r: f"sim.{r['case']}"), ("real", lambda r: ".".join(names[r["base"], r["signal"]]))):
        with (tables / f"short_vectors_{file}.csv").open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for k in program.SIZES:
                    n.num(f"sv.{where(row)}.{k}.{row['measure'].lower()}", float(row[f"k{k}"]))
    short = folds = 0
    with (tables / "short_vectors_summary.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = "sv." + ".".join(names[row["base"], row["signal"]])
            for name, column in (("short", "folds_short"), ("k", "k_score"), ("keer", "k_eer"), ("wins", "ae_wins_offered"),
                                 ("winsall", "ae_wins_all"), ("taken", "folds_taken"), ("eight", "folds_offered_8"),
                                 ("worse", "repetitions_worse"), ("sixteen", "repetitions_16_better")):
                n.count(f"{key}.{name}", int(row[column]))
            n.num(f"{key}.rise", float(row["eer_score"]) - float(row["eer_8"]))
            short, folds = short + int(row["folds_short"]), folds + program.REPETITIONS * 5
    n.count("sv.short", short)
    n.count("sv.folds", folds)


def neuron_ablation_design(n: Numbers, profiles_root: pathlib.Path, surrogates: str) -> None:
    """abl.*: the design of the neuron and embedding ablations (ch3 sec:ablacaoRedes), from the
    profiles and the C++ slopes: cells per arm, repetitions, SNN-AE configurations, and the value of
    each surrogate shape at some distances (13_thesis_neuron_ablation_tables.py, same as the table)."""
    def arm_cells(phase: str) -> dict[str, dict[str, dict]]:
        out: dict[str, dict[str, dict]] = {}
        for path in sorted((profiles_root / phase).glob("*.json")):
            prefix, arm, cell = path.stem.split("_", 2)
            out.setdefault(arm, {})[f"{prefix}_{cell}"] = json.loads(path.read_text())
        return out
    nets = arm_cells("pfneuron")
    if any(set(c) != set(nets["base"]) for c in nets.values()):
        fail("pfneuron: the arms do not cover the same cells")
    reps = {p["experiment"]["repeats"] for c in nets.values() for p in c.values()}
    if len(reps) != 1:
        fail(f"pfneuron: repetitions {sorted(reps)}")
    n.count("abl.cells", len(nets["base"]))
    n.count("abl.reps", reps.pop())
    layers = 2  # every network is scored on the output layer and on the last hidden layer
    if any(p["selection"]["score_hidden_layer"] is not True for c in nets.values() for p in c.values()):
        fail("pfneuron: a profile does not score the hidden layer")
    n.count("abl.dsnn.configs", layers * sum(not a.startswith("ann") for a in nets))
    n.count("abl.ann.configs", layers * sum(a.startswith("ann") for a in nets))
    # The options of the residual shortcut join them in the single signals (20_thesis_pool_choice.py): ch3 sec:testeConexaoResidual.
    skips: dict[str, set[str]] = {}
    for path in sorted((profiles_root / "pfskip").glob("*.json")):
        profile = json.loads(path.read_text())
        if profile["selection"]["score_hidden_layer"] is not False:
            fail(f"{path.name}: scores the hidden layer, so it has two options, not one")
        cell, option = path.stem.rsplit("_b", 1)
        skips.setdefault(cell, set()).add(option)
    if len({frozenset(o) for o in skips.values()}) != 1:
        fail("pfskip: the signals do not have the same options")
    options = len(next(iter(skips.values())))
    n.count("abl.skip.options", options)
    n.count("abl.dsnn.pool", layers * sum(not a.startswith("ann") for a in nets) + options)
    n.count("abl.ann.pool", layers * sum(a.startswith("ann") for a in nets) + options)
    aes = arm_cells("p00neuron")
    temporal = {c for c, p in aes["base"].items()
                if p["feature_extraction"]["autoencoder"]["encoding"] != "direct"}
    if set(aes["subtract"]) != temporal or any(
            set(c) != set(aes["base"]) for a, c in aes.items() if a != "subtract"):
        fail("p00neuron: the reset arm must cover the temporal codes, the others every SNN-AE")
    n.count("abl.ae.cells", len(aes["base"]))
    n.count("abl.ae.temporal", len(temporal))
    # The autoencoders phase pfae ranks in each fold: ch3 sec:testeProfundidadeAe.
    offered = [[c["feature_extraction"]["autoencoder"] for c in json.loads(p.read_text())["selection"]["extractor_candidates"]]
               for p in sorted((profiles_root / "pfae").glob("pf*ae_*.json"))]  # pf*cl_*: the other extractors
    if not offered or any(o != offered[0] for o in offered):
        fail("pfae: the signals do not offer the same autoencoders")
    widths = [tuple(int(s.split(":")[1]) for s in a["encoder_layer_spec"]) for a in offered[0]]
    if any(w[i] != 2 * w[i + 1] for w in widths for i in range(len(w) - 1)):
        fail("pfae: a layer is not twice as wide as the next one")
    initial = sum(p.stem.endswith("_voice") and "_ae_" in p.stem for p in (profiles_root / "phase00").glob("*.json"))
    deep = [w for w in widths if len(w) > 2]
    n.count("abl.ae.total", len(widths))
    n.count("abl.ae.initial", initial)
    n.count("abl.ae.new", len(widths) - initial)
    n.count("abl.ae.deep", len(deep))
    n.count("abl.ae.neuron", len(widths) - initial - len(deep))
    per_signal = {len([c for c in aes["base"] if c.endswith("_voice")]), len(aes["base"]) // 3}
    temporal_per_signal = {len([c for c in temporal if c.endswith("_voice")]), len(temporal) // 3}
    if len(per_signal) != 1 or len(temporal_per_signal) != 1:
        fail("p00neuron: the three signals do not have the same SNN-AEs")
    n.count("abl.ae.signal", per_signal.pop())
    n.count("abl.ae.signal.temporal", temporal_per_signal.pop())
    n.count("abl.ae.shapes", len(set(deep)))
    n.count("abl.ae.depth.min", min(map(len, deep)))
    n.count("abl.ae.depth.max", max(map(len, deep)))
    near, _, far = NEURON_TABLES.DISTANCES
    n.num("abl.dist.near", float(near), 1)
    n.count("abl.dist.far", int(far))
    peak, factor = NEURON_TABLES.sigmoid_scale()
    n.put("abl.sigmoid.peak", str(peak))
    n.count("abl.sigmoid.factor", int(factor))
    for name, fact in NEURON_TABLES.shape_facts(surrogates).items():
        key = f"abl.shape.{name.replace('_', '')}"
        n.count(f"{key}.height", int(fact["height"]))
        n.count(f"{key}.area", int(fact["area"]))
        for d, value in fact["at"].items():
            n.num(f"{key}.h{float(d):g}".replace("0.5", "05"), float(value), 2)


# What the prose of chapters 4 (abstract), 8, 9 and 10 states in words. Each entry: the
# sentence (as the thesis says it), and a condition on the keys; v(key) is the value as a
# number, t(key) as text. Keep the two in step: change a sentence, change its claim.
S3 = ("voice", "eegpron", "eegimag")
ABL_SHAPES = ("exponential", "fastsigmoid", "sigmoid", "piecewiselinear")
# The Coretto cells whose EEG and voice features come from the handcrafted extractor and are
# standardized ({} is the signal): the fixed configuration's grid (both CV schemes), its ANN and
# cosine controls, the per-fold grid and controls, and both handcrafted comparison arms.
_HC_STD_CELLS = [f"{p}.{k}.{{}}.{m}.eer" for p in ("p01", "pf01") for k in ("ann", "cosine")
                 for m in ("dep", "indep")]
_HC_STD_CELLS += [f"p01.grid.{{}}.{m}.{cv}.std.eer" for m in ("dep", "indep")
                  for cv in ("flat", "nested")]
_HC_STD_CELLS += [f"pf01.grid.{{}}.{m}.eer" for m in ("dep", "indep")]
_HC_STD_CELLS += [f"{p}.cmp.{{}}.{m}.hc.eer" for p in ("p01", "pf01") for m in ("dep", "indep")]

def _ch2_kaiming_bptt_holds() -> bool:
    """fig:kaimingdist (n_in = 64) and the BPTT example of fig:bpttForward/Backward."""
    ell = math.sqrt(6 / 64)
    if f"{ell:.3f}" != "0.306" or f"{1 / (2 * ell):.3f}" != "1.633":
        return False
    beta, w, xs, y = 0.5, 2.0, (1, 0, 1), 4.0
    vs, v = [], 0.0
    for x in xs:
        v = beta * v + w * x
        vs.append(v)
    g3 = vs[-1] - y
    g = [beta * beta * g3, beta * g3, g3]
    return (vs == [2, 1, 2.5] and g3 ** 2 / 2 == 1.125 and g == [-0.375, -0.75, -1.5]
            and sum(gi * x for gi, x in zip(g, xs)) == -1.875)


def _ch2_bptt_biophysical_holds() -> bool:
    """sec:bpttBiofisicos: the gradients of beta, R, C and V_th in the BPTT example, each step
    recomputed from the rounded value the text prints before it (4 decimals)."""
    def r4(x):
        return round(x + 0.0, 4)
    vs, g, beta, y, w = [2.0, 1.0, 2.5], [-0.375, -0.75, -1.5], 0.5, 4.0, 2.0
    dl_db = g[0] * 0 + g[1] * vs[0] + g[2] * vs[1]
    direct = (vs[2] - y) * (2 * w * beta)  # V(3) = w(beta^2 + 1) = 2 beta^2 + 2
    r = 1 / math.log(2)
    if not (dl_db == -3 and direct == -3 and abs(math.exp(-1 / r) - 0.5) < 1e-12 and r4(r) == 1.4427):
        return False
    r2 = r4(1.4427 ** 2)
    db_dr = r4(0.5 / r2)
    dl_dr = r4(-3 * db_dr)
    db_dc = r4(0.5 / 1.4427)
    dl_dc = r4(-3 * db_dc)
    r_new = r4(1.4427 - 0.1 * dl_dr)
    b_new = r4(math.exp(-1 / r_new))
    v3_new = r4(2 * b_new ** 2 + 2)
    l_new = r4(0.5 * (v3_new - 4) ** 2)
    # V_th example: dS/dV = 2, dL/dS = 0,5, V(t) = 1,2, V_reset = 0, beta = 0,5, g(t+1) = -0,4
    vth = -0.5 * 2 + 0.5 * (-0.4) * 2 * (1.2 - 0)
    return (r2 == 2.0814 and db_dr == 0.2402 and dl_dr == -0.7206 and db_dc == 0.3466
            and dl_dc == -1.0398 and r_new == 1.5148 and b_new == 0.5168 and v3_new == 2.5342
            and l_new == 1.0743 and l_new < 1.125 and r4(vth) == -1.48
            and math.exp(-1e-6 ** -1) == 0.0)


def _ch2_lif_full_spikes() -> list[int]:
    """Spike steps of lst:membranepotentialfull: R = 5, C = 1, dt = 1, V_thresh = 2, reset to 0."""
    v, spikes = 0.0, []
    for step in range(1, 121):
        current = 0.5 if 51 <= step <= 70 else 0.0
        v = current * 5.0 + (v - current * 5.0) * math.exp(-1.0 / 5.0)
        if v > 2.0:
            v, spikes = 0.0, spikes + [step]
    return spikes


def _ch2_tdbn_holds() -> bool:
    """Every number and comparison of ch2 sec:tdbn, from the values the text prints."""
    b = math.exp(-1 / 5)
    v_star = 0.02 / (1 - b)

    def lif(current, steps):
        v, out = 0.0, []
        for _ in range(steps):
            v = b * v + current
            out.append(v > 1)
            v = 0.0 if v > 1 else v
        return out

    x = [0.0, 2.0, 4.0, 6.0]
    mu = sum(x) / 4
    var = sum((xi - mu) ** 2 for xi in x) / 4
    xhat = [(xi - mu) / math.sqrt(var + 1e-5) for xi in x]
    xhat_plain = [(xi - mu) / math.sqrt(var) for xi in x]
    x10 = [10 * xi for xi in x]
    mu10 = sum(x10) / 4
    var10 = sum((xi - mu10) ** 2 for xi in x10) / 4
    return (round(1 - 0.8187, 4) == 0.1813 and round(0.02 / 0.1813, 4) == 0.1103
            and round(v_star, 4) == 0.1103 and 0.1103 < 1
            and not any(lif(0.02, 200)) and all(lif(3.0, 12))
            and [k + 1 for k, s in enumerate(lif(0.45, 12)) if s] == [3, 6, 9, 12]
            and 3 > 1 and round(abs(0.1103 - 1), 4) == 0.8897 and round(5 * 0.8897, 4) == 4.4485
            and round(math.exp(-4.4485), 5) == 0.01170 and round(5 * 0.01170, 4) == 0.0585
            and round(5 * math.exp(-5 * abs(v_star - 1)), 4) == 0.0585
            and 5 * abs(3 - 1) == 10 and round(math.exp(-10), 7) == 0.0000454
            and round(5 * 0.0000454, 6) == 0.000227 and round(5 * math.exp(-10), 6) == 0.000227
            and 5 * math.exp(0) == 5
            and 0 + 2 + 4 + 6 == 12 and 12 / 4 == 3 == mu and 9 + 1 + 1 + 9 == 20 and 20 / 4 == 5 == var
            and round(math.sqrt(5), 4) == 2.2361 and round(-3 / 2.2361, 4) == -1.3416
            and [round(h, 4) for h in xhat] == [round(h, 4) for h in xhat_plain]
            == [-1.3416, -0.4472, 0.4472, 1.3416]
            and [round(2 * h, 4) for h in xhat_plain] == [-2.6833, -0.8944, 0.8944, 2.6833]
            and [h > 1 for h in xhat] == [False, False, False, True]
            and [2 * h > 2 for h in xhat] == [False, False, False, True]
            and (0 + 2) / 2 == 1 and ((0 - 1) ** 2 + (2 - 1) ** 2) / 2 == 1
            and (4 + 6) / 2 == 5 and ((4 - 5) ** 2 + (6 - 5) ** 2) / 2 == 1
            and [round((xi - m) / math.sqrt(1 + 1e-5), 4) for xi, m in zip(x, (1, 1, 5, 5))] == [-1, 1, -1, 1]
            and 0 + 20 + 40 + 60 == 120 and 120 / 4 == 30 == mu10
            and 900 + 100 + 100 + 900 == 2000 and 2000 / 4 == 500 == var10
            and round(math.sqrt(500), 4) == 22.3607 and round(-30 / 22.3607, 4) == -1.3416
            and round((0 - mu10) / math.sqrt(var10 + 1e-5), 4) == -1.3416
            and 2 * 1 + 0 - 3 == -1 and round(-1 / math.sqrt(5), 4) == -0.4472
            and round(2 / math.sqrt(5), 4) == 0.8944 and round((0 - 3) / math.sqrt(5), 4) == -1.3416
            and round(0.8944 * 1 - 1.3416, 4) == -0.4472
            and math.isclose(2 / math.sqrt(5) * 1 - 3 / math.sqrt(5), (2 * 1 + 0 - 3) / math.sqrt(5)))


CLAIMS = [
    ("ch3 (sec:testeProfundidadeAe): 4 + 3 + 2 shapes, each in 1 + 3 types; 3 surrogates on every SNN-AE plus the "
     "reset on the temporal ones; the three groups add up to the list",
     lambda v, t: v("abl.ae.shapes") == 4 + 3 + 2 and v("abl.ae.deep") == v("abl.ae.shapes") * (1 + 3)
     and v("abl.ae.neuron") == 3 * v("abl.ae.signal") + v("abl.ae.signal.temporal")
     and v("abl.ae.total") == v("abl.ae.initial") + v("abl.ae.deep") + v("abl.ae.neuron")
     and v("abl.ae.new") == v("abl.ae.total") - v("abl.ae.initial")
     and v("abl.ae.depth.min") == 3 and v("abl.ae.depth.max") == 6),
    ("ch3 (sec:ablacaoRedes): the four surrogate shapes have height 1 and area 2; at 0,5 from the "
     "threshold the fast sigmoid is the lowest and the sigmoid the highest; at 3 the fast sigmoid is "
     "the highest and the piecewise linear is zero",
     lambda v, t: all(v(f"abl.shape.{s}.height") == 1 and v(f"abl.shape.{s}.area") == 2
                      for s in ABL_SHAPES)
     and min(ABL_SHAPES, key=lambda s: v(f"abl.shape.{s}.h05")) == "fastsigmoid"
     and max(ABL_SHAPES, key=lambda s: v(f"abl.shape.{s}.h05")) == "sigmoid"
     and max(ABL_SHAPES, key=lambda s: v(f"abl.shape.{s}.h3")) == "fastsigmoid"
     and v("abl.shape.piecewiselinear.h3") == 0
     and v("abl.dist.near") == 0.5 and v("abl.dist.far") == 3),
    ("ch3 + appendix apend:estudoPreliminar: none of the three sequence autoencoders (LSTM, GRU, "
     "Transformer) reconstructed better than PCA on either development fold",
     lambda v, t: all(v(f"prelim.pre.{d}.{s}.mse") > v(f"prelim.pre.{d}.pca")
                      for d in PRELIM_PRE_DATASETS for s in PRELIM_SEQ)),
    ("appendix: in every base, the shortest windows had the lowest validation errors and the longest one tested, the highest",
     lambda v, t: all(max(v(f"prelim.window.{d}.{m}.val") for m in (64, 128)) < v(f"prelim.window.{d}.256.val")
                      < v(f"prelim.window.{d}.512.val") for d in PRELIM_DATASETS)
     and all(v(f"prelim.window.{d}.512.val") < v(f"prelim.window.{d}.1024.val") for d in PRELIM_PRE_DATASETS)
     and v("prelim.window.chosen.512") == v("prelim.window.chosen.1024") == 0),
    ("ch4: against PCA, the best autoencoder wins every fold of BIOMEX-DB, most folds of Coretto's imagined EEG and fewer than half "
     "of the folds of its voice and of its pronounced EEG",
     lambda v, t: all(v(f"aeq.bx.{s}.fold.wins.pca") == v("aeq.folds") for s in ("voice", "eegpron"))
     and v("aeq.co.eegimag.fold.wins.pca") > v("aeq.folds") / 2 > max(v(f"aeq.co.{s}.fold.wins.pca") for s in ("voice", "eegpron"))),
    ("appendix: with 64 samples of speech, the ANN-AE and PCA differ by less than 0.01",
     lambda v, t: all(abs(v(f"prelim.window.{d}.64.dpca")) < 0.01 for d in ("fsdd", "audiomnist"))),
    ("appendix: in every base, each longer window widens the lead of PCA over the ANN-AE",
     lambda v, t: all(v(f"prelim.window.{d}.{a}.dpca") < v(f"prelim.window.{d}.{b}.dpca")
                      for d in PRELIM_DATASETS for a, b in itertools.pairwise(PRELIM_WINDOWS[:5 if d in PRELIM_PRE_DATASETS else 4]))),
    ("appendix: PCA erred less than the SNN-AE at every length, and than the ANN-AE at every length but 64 samples of AudioMNIST; "
     "on EEG, than the ANN-AE in every group",
     lambda v, t: all(v(f"prelim.window.{d}.{m}.pca") < v(f"prelim.window.{d}.{m}.snn")
                      and (v(f"prelim.window.{d}.{m}.dpca") > 0) == ((d, m) != ("audiomnist", 64))
                      and (d in ("fsdd", "audiomnist") or v(f"prelim.window.{d}.{m}.annwins") == 0)
                      for d in PRELIM_DATASETS for m in PRELIM_WINDOWS[:5 if d in PRELIM_PRE_DATASETS else 4])),
    ("appendix: with 64 samples on FSDD, the ANN-AE erred less than PCA for half of the speakers",
     lambda v, t: 2 * v("prelim.window.fsdd.64.annwins") == v("prelim.window.fsdd.groups")),
    ("ch3 + appendix: on the four bases PCA erred less than the SNN-AE and the ANN-AE, every "
     "interval above zero and every Holm-corrected p below 0.05",
     lambda v, t: all(v(f"prelim.main.{d}.{m}.dpcalo") > 0
                      and float(t(f"prelim.main.{d}.{m}.pholmval")) < _ALPHA
                      for d in PRELIM_DATASETS for m in ("snn", "ann"))),
    ("appendix: the ANN-AE erred less than the SNN-AE on the four bases (overview means)",
     lambda v, t: all(v(f"prelim.main.{d}.ann.mse") < v(f"prelim.main.{d}.snn.mse")
                      for d in PRELIM_DATASETS)),
    ("ch3 + appendix: the LSTM-AE cost over 100 times the ANN-AE's energy per window and over "
     "10 hours per fold on both development folds, more than any other family",
     lambda v, t: all(v(f"prelim.pre.{d}.lstm.energyxann") > 100 and v(f"prelim.pre.{d}.lstm.foldh") > 10
                      and all(v(f"prelim.pre.{d}.lstm.foldh") >= v(f"prelim.pre.{d}.{s}.foldh")
                              for s in ("snn", "ann", "gru", "tf"))
                      for d in PRELIM_PRE_DATASETS)),
    ("ch3 + appendix: every sequence family took longer per fold than the SNN-AE fold and spent "
     "more energy per window than the ANN-AE; the LSTM-AE had the highest energy of all families",
     lambda v, t: all(v(f"prelim.pre.{d}.{s}.foldh") > v(f"prelim.pre.{d}.snn.foldh")
                      and v(f"prelim.pre.{d}.{s}.energyxann") > 1
                      and v(f"prelim.pre.{d}.lstm.enj") >= max(v(f"prelim.pre.{d}.{m}.enj")
                                                              for m in ("snn", "ann", "gru", "tf"))
                      for d in PRELIM_PRE_DATASETS for s in PRELIM_SEQ)),
    ("ch3 + appendix: on EEGMMIDB the two LSTM-AE seeds disagree (SD above 0.1), on FSDD they "
     "agree (SD below 0.05)",
     lambda v, t: v("prelim.pre.eegmmidb.lstm.msesd") > 0.1 and v("prelim.pre.fsdd.lstm.msesd") < 0.05),
    ("appendix: FSDD and EEGMMIDB report 4 of the 6 folds (folds 0 and 1 served the design), "
     "AudioMNIST and Siena all 6; the pre-validation ran 2 seeds per family on both folds",
     lambda v, t: v("prelim.main.fsdd.nfolds") == v("prelim.main.eegmmidb.nfolds") == 4
     and v("prelim.main.audiomnist.nfolds") == v("prelim.main.siena.nfolds") == v("prelim.main.folds") == 6
     and v("prelim.pre.fsdd.seeds") == v("prelim.pre.eegmmidb.seeds") == 2),
    ("appendix: the pre-validation searched less and trained shorter than the main grid",
     lambda v, t: v("prelim.pre.pop") < v("prelim.main.pop") and v("prelim.pre.gen") < v("prelim.main.gen")
     and v("prelim.pre.epochs") < v("prelim.main.epochs")),
    ("ch4 learning-rate scale (sec:resAblacaoLrBiofisico): no training diverged; no scale differs "
     "from 0.1 after correction, nor before it; the lowest mean EER of both signals is at s = 10",
     lambda v, t: v("lrs.nonfinite") == 0 and v("lrs.clamped") == 0 and v("lrs.p.min") > 0.05
     and all(v(f"lrs.{m}.s10.eer") < min(v(f"lrs.{m}.{s}.eer") for s in ("s0", "s001", "s01", "s1") if s != "s10")
             for m in ("voice", "eegpron"))),
    ("ch4 learning-rate scale: at s = 10 the threshold of some layer ends negative, the training "
     "loss is several times higher and the firing range is the widest; at s <= 0.1 the losses are "
     "practically equal",
     lambda v, t: all(v(f"lrs.{m}.s10.vthmin") < 0 and v(f"lrs.{m}.s10.lossratio") > 3
                      and v(f"lrs.{m}.s10.frmin") < v(f"lrs.{m}.s01.frmin")
                      and v(f"lrs.{m}.s10.frmax") > v(f"lrs.{m}.s01.frmax")
                      and all(abs(v(f"lrs.{m}.{s}.lossratio") - 1) <= 0.05 for s in ("s0", "s001"))
                      for m in ("voice", "eegpron"))),
    ("ch4 learning-rate scale: the largest drifts at s = 0.1 and the extremes quoted at s = 10 are "
     "those of the signal the sentence quotes",
     lambda v, t: all(v(f"lrs.eegpron.s01.{d}") >= v(f"lrs.voice.s01.{d}")
                      for d in ("rcdrift", "taudrift", "vthdrift"))
     and v("lrs.eegpron.s10.taumax") > v("lrs.voice.s10.taumax")
     and v("lrs.voice.s10.vthmin") < v("lrs.eegpron.s10.vthmin")
     and v("lrs.eegpron.s10.frmin") < v("lrs.voice.s10.frmin")
     and v("lrs.eegpron.s10.frmax") > v("lrs.voice.s10.frmax")),
    ("ch4 tdBN ablation (sec:resAblacaoTdbn): no cell is significant; tdBN has the lower EER in "
     "most cells and the higher training loss in most; it lowers the firing range on both bases",
     lambda v, t: v("tdbn.significant") == 0 and v("tdbn.better") > v("tdbn.cells") / 2
     and v("tdbn.loss.higher") > v("tdbn.cells") / 2 and v("tdbn.delta.mean") < 0
     and v("tdbn.better") + v("tdbn.worse") == v("tdbn.cells")
     and all(v(f"tdbn.{b}.tdbn.{e}") < v(f"tdbn.{b}.none.{e}")
             for b in ("co", "bx") for e in ("frmin", "frmax"))),
    ("ch3 frame test (sec:quadrosDtwpt): the three arms crown the same configuration, the whole window ahead of "
     "frames and frames ahead of frames + deltas; the window arm is Phase 00's best handcrafted "
     "voice extractor",
     lambda v, t: t("frm.window.best.label") == t("frm.frames.best.label") == t("frm.delta.best.label")
     and v("frm.window.best") < v("frm.frames.best") < v("frm.delta.best")
     and abs(v("frm.window.best") - v("p00.voice.best.hc.dpen")) < 1e-4
     and v("frm.level") == v("lvl.voice.chosen")),
    ("ch3 frame test (sec:quadrosDtwpt): frames are ahead of the window in most configurations, but by a median of "
     "less than one thousandth (their median is a little lower), and the window keeps the best of most "
     "scale x category families",
     lambda v, t: v("frm.frames.beats.window") > v("frm.n.configs") / 2
     and v("frm.frames.median") < v("frm.window.median")
     and abs(v("frm.frames.vs.window.median")) < 0.001
     and v("frm.fam.window.wins") > v("frm.fam.n") / 2),
    ("ch3 frame test (sec:quadrosDtwpt): the deltas make the frames worse in more than nine configurations in ten",
     lambda v, t: v("frm.delta.loses.frames") > 0.9 * v("frm.n.configs")
     and v("frm.delta.vs.frames.median") > 0),
    ("ch3 frame test (sec:quadrosDtwpt): a whole-window configuration wins most speaker subsets, frames + deltas none",
     lambda v, t: v("frm.subsets.window.wins") > v("frm.subsets.n") / 2
     and v("frm.subsets.delta.wins") == 0),
    ("ch2: tab:gruposEscala and tab:intervalosEegVoz list the Bark and Mel group of every voice "
     "sub-band at the voice's chosen level (the tables are written by hand: this pins them)",
     lambda v, t: (int(v("lvl.voice.chosen")) == 4 and scale_bins(4) == {
         "bark": [7, 13, 16, 18, 20, 21, 22, 22, 23, 23, 24, 24, 24, 24, 24, 24],
         "mel": [4, 8, 11, 12, 14, 15, 16, 16, 17, 18, 18, 19, 19, 20, 20, 20]})),
    ("ch2: tab:intervalosEegVoz lists the Bark and Mel interval of every EEG sub-band at level 4 "
     "(written by hand: this pins it); no two EEG sub-bands share an interval",
     lambda v, t: scale_bins(4, "eegpron") == {
         "bark": [1, 3, 4, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 22, 24],
         "mel": [1, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20]}),
    ("ch2 (sec:escalaEeg) and ch3: in the EEG, Bark and Mel put every sub-band in its own interval "
     "at levels 1 to 4, which hold the levels the EEG uses; at levels 5 and 6 (more sub-bands than "
     "intervals) sub-bands would be joined",
     lambda v, t: all(len(set(b)) == 2 ** L for L in range(1, 5)
                      for b in scale_bins(L, "eegpron").values())
     and all(1 <= v(f"lvl.{s}.chosen") <= 4 for s in ("eegpron", "eegimag"))
     and all(len(set(b)) < 2 ** L for L in (5, 6) for b in scale_bins(L, "eegpron").values())),
    ("ch2 (sec:agrupamentoEscala): the worked Bark example, voice sub-bands 1 and 16 at level 4",
     lambda v, t: round(hz_to_scale("bark", 0.5 * NYQUIST_HZ["voice"] / 16), 3) == 6.301
     and round(hz_to_scale("bark", NYQUIST_HZ["voice"]), 2) == 24.74
     and round(hz_to_scale("bark", 15.5 * NYQUIST_HZ["voice"] / 16), 3) == 24.689),
    ("ch2 (sec:dPenalizado, fig:dPenalizadoPlano): fictitious example 1 (alpha 0,80, beta 0,20) "
     "gives G = (0,60; 0) and D_{1,0} = sqrt(0,16) = 0,40, ahead of the constant extractor; example 2 "
     "(alpha 0,20, beta 0,70) gives G = (-0,50; -0,10), D_{1,0} = sqrt(2,26) ~ 1,50, behind the "
     "constant (sqrt(2) ~ 1,4142) although its overlap 0,70 is below the constant's 1",
     lambda v, t: (lambda e1, e2: abs(e1[0] - 0.60) < 1e-9 and abs(e1[1]) < 1e-9
                   and abs((e1[0] - 1) ** 2 + e1[1] ** 2 - 0.16) < 1e-9
                   and round(math.hypot(e1[0] - 1, e1[1]), 2) == 0.40
                   and math.hypot(e1[0] - 1, e1[1]) < math.sqrt(2)
                   and abs(e2[0] + 0.50) < 1e-9 and abs(e2[1] + 0.10) < 1e-9
                   and abs((e2[0] - 1) ** 2 + e2[1] ** 2 - 2.26) < 1e-9
                   and round(math.hypot(e2[0] - 1, e2[1]), 2) == 1.50
                   and math.hypot(e2[0] - 1, e2[1]) > math.sqrt(2) and 0.70 < 1
                   and round(math.sqrt(2), 4) == 1.4142)
     ((0.80 - 0.20, 0.80 + 0.20 - 1), (0.20 - 0.70, 0.20 + 0.70 - 1))),
    ("ch2 (sec:lifImplementado): with tau = 5 and dt = 1, beta = e^-0,2 ~ 0,8187; "
     "with V_th = 1, V(0) = 0 and I = 0,45 the recurrence V = beta V + I gives 0,45, then 0,8187 x 0,45 "
     "~ 0,3684, + 0,45 = 0,8184, then 0,8187 x 0,8184 ~ 0,6700, + 0,45 = 1,1200 > 1 (spike, reset to 0), so the "
     "neuron fires every 3 steps",
     lambda v, t: (lambda b: round(b, 4) == 0.8187
                   and round(0.8187 * 0.45, 4) == 0.3684 and round(0.3684 + 0.45, 4) == 0.8184
                   and round(0.8187 * 0.8184, 4) == 0.6700 and round(0.6700 + 0.45, 4) == 1.1200
                   and 0.45 < 1 and 0.8184 < 1 and 1.1200 > 1
                   and round(b * 0.45 + 0.45, 4) == 0.8184
                   and b * (b * 0.45 + 0.45) + 0.45 > 1)(math.exp(-1 / 5))),
    ("ch2 (fig:lifStepExample): with beta = e^-0,2, I = 0,45 and V_th = 1 the neuron fires at steps 3, 6 and 9 "
     "of the first nine, each spike resetting the potential to 0",
     lambda v, t: (lambda b: (lambda run: run(b) == [3, 6, 9])(
         lambda bb: (lambda st: [k for k, s in st if s])(
             (lambda acc: acc)(__import__("functools").reduce(
                 lambda state, k: (lambda vv: (0.0 if vv > 1 else vv,
                                               state[1] + [(k, vv > 1)]))(bb * state[0] + 0.45),
                 range(1, 10), (0.0, []))[1]))))(math.exp(-1 / 5))),
    ("ch2 (sec:bptt, fig:bptt, fig:bpttBackward, lst:bptt): with beta = 0,5, w = 2, x = (1, 0, 1) and y = 4 the "
     "forward pass gives V = 2, 1, 2,5 and L = 1/2 (2,5 - 4)^2 = 1/2 x 2,25 = 1,125; backward g(3) = -1,5, "
     "g(2) = -0,75, g(1) = -0,375; raising V(2) by 0,1 gives L = 1/2 x 2,1025 = 1,05125, a change of -0,07375 near "
     "g(2) x 0,1 = -0,075; dL/dw = -0,375 + 0 - 1,5 = -1,875 = 1,25 x (2,5 - 4) (V(3) = 1,25 w); with eta = 0,1 "
     "w = 2 + 0,1875 = 2,1875, V(3) = 2,734375 and L ~ 1/2 x 1,6018 ~ 0,8009 < 1,125; beta^2 = 0,25 and "
     "0,5^15 ~ 0,00003",
     lambda v, t: (lambda b, w, x, y: (lambda V: V == [2.0, 1.0, 2.5]
         and 0.5 * (V[2] - y) ** 2 == 1.125 and (2.5 - 4) ** 2 == 2.25
         and [b * b * (V[2] - y), b * (V[2] - y), V[2] - y] == [-0.375, -0.75, -1.5]
         and round((2.55 - 4) ** 2, 6) == 2.1025 and round(0.5 * 2.1025, 6) == 1.05125
         and round(1.05125 - 1.125, 6) == -0.07375 and round(-0.75 * 0.1, 6) == -0.075
         and abs(abs(1.05125 - 1.125 - (-0.075)) - 0.00125) < 1e-9
         and sum(g * xi for g, xi in zip([-0.375, -0.75, -1.5], x)) == -1.875
         and b * b * x[0] + b * x[1] + x[2] == 1.25 and 1.25 * (1.25 * w - y) == -1.875
         and w - 0.1 * (-1.875) == 2.1875 and 1.25 * 2.1875 == 2.734375
         and round((2.734375 - 4) ** 2, 4) == 1.6018 and round(0.5 * 1.6018, 4) == 0.8009 and 0.8009 < 1.125
         and b ** 2 == 0.25 and round(b ** 15, 5) == 0.00003)(
             __import__("itertools").accumulate(x, lambda acc, xi: b * acc + w * xi, initial=0.0)
             and list(__import__("itertools").accumulate(x, lambda acc, xi: b * acc + w * xi, initial=0.0))[1:]))(
         0.5, 2.0, [1, 0, 1], 4.0)),
    ("ch2 (sec:tdbn, fig:tdbnEscala, tab:tdbnExemplo): the LIF of sec:lifImplementado with I = 0,02 approaches "
     "V* = 0,02/(1 - 0,8187) = 0,02/0,1813 ~ 0,1103 < 1 and never fires, I = 0,45 fires every 3 steps, I = 3 every "
     "step; surrogate 5 e^(-5 x 0,8897) = 5 e^-4,4485 ~ 5 x 0,01170 ~ 0,0585 and 5 e^-10 ~ 5 x 0,0000454 ~ 0,000227; "
     "tdBN example 0, 2, 4, 6: mu = 12/4 = 3, sigma^2 = 20/4 = 5, x-hat = -3/sqrt5 ~ -3/2,2361 ~ -1,3416 (eps does not "
     "change 4 decimals), only the 4th value exceeds V_th for V_th = 1 and 2 (6/sqrt5 ~ 2,6833); per step mu = 1 and "
     "5, sigma^2 = 1, x-hat = -1, 1; currents x10: mu = 120/4 = 30, sigma^2 = 2000/4 = 500, -30/22,3607 ~ -1,3416; "
     "folding with w = 2, b = 0, u = 1: -1/sqrt5 ~ -0,4472 = 0,8944 x 1 - 1,3416",
     lambda v, t: _ch2_tdbn_holds()),
    ("ch2 (fig:kaimingdist): n_in = 64 gives l = sqrt(6/64) ~ 0,306 and 1/(2l) ~ 1,633; "
     "fig:bpttForward/Backward: V = 2, 1, 2,5, L = 1,125, g = -0,375, -0,75, -1,5, dL/dw = -1,875 "
     "(generate_kaiming_figure.py and generate_bptt_figure.py assert the drawn values)",
     lambda v, t: _ch2_kaiming_bptt_holds()),
    ("ch2 (sec:bpttBiofisicos): dL/dbeta = -0,75 x 2 - 1,5 x 1 = -3 (= (V(3) - y) x 4 beta); R = 1/ln 2 ~ 1,4427 "
     "gives beta = 0,5; dbeta/dR = 0,5/2,0814 ~ 0,2402, dL/dR ~ -0,7206; dbeta/dC ~ 0,3466, dL/dC ~ -1,0398; "
     "R <- 1,5148, beta ~ 0,5168, V(3) ~ 2,5342, L ~ 1,0743 < 1,125; V_th example -1 - 0,48 = -1,48; "
     "R = 1e-6 gives beta = 0",
     lambda v, t: _ch2_bptt_biophysical_holds()),
    ("ch2 (fig:membranepotentialfull): the LIF of lst:membranepotentialfull (R = 5, C = 1, dt = 1, "
     "V_thresh = 2, reset to 0) with 0,5 mA at steps 51 to 70 crosses the threshold at steps 59 and 68 "
     "(generate_membrane_figures.py asserts it)",
     lambda v, t: _ch2_lif_full_spikes() == [59, 68]),
    ("ch2 (fig:calculoalpha, fig:betacalculation, fig:paraconsistentplane): amplitudes of C_3 are 16, 14, 6, 7, "
     "mean 43/4 = 10,75, the largest of 9,25 / 6,5 / 10,75; vector 1 of C_1 lies in 1 of 4 ranges of C_2 and 2 of 4 "
     "of C_3, sum 3; R = 35, F = 3 x 2 x 3 x 4 = 72, beta = 35/72 ~ 0,4861; P: G_1 = 0,92 - 0,075 = 0,845, "
     "G_2 = 0,92 + 0,075 - 1 = -0,005 (generate_paraconsistent_figures.py asserts the drawn values)",
     lambda v, t: (lambda C: (lambda amp, inr: amp[2] == [16, 14, 6, 7]
         and [sum(a) / 4 for a in amp] == [9.25, 6.5, 10.75] and max(sum(a) for a in amp) / 4 == 10.75
         and [sum(inr(C[0][0], C[j])) for j in (1, 2)] == [1, 2]
         and sum(sum(inr(x, C[j])) for i in range(3) for j in range(3) if i != j for x in C[i]) == 35
         and 3 * 2 * 3 * 4 == 72 and f"{35 / 72:.4f}" == "0.4861"
         and f"{0.92 - 0.075:.3f}" == "0.845" and f"{0.92 + 0.075 - 1:.3f}" == "-0.005")(
             [[max(c) - min(c) for c in zip(*k)] for k in C],
             lambda x, k: [min(c) <= xi <= max(c) for xi, c in zip(x, zip(*k))]))(
         [[[-4, -9, -7, -2], [2, -4, 9, -1], [-10, -3, 5, 1]],
          [[-5, 0, 7, 10], [-3, 0, 6, 3], [2, 8, 3, 4]],
          [[5, 6, -2, 4], [9, -8, -3, 5], [-7, 5, 3, -2]]])),
    ("ch2 (fig:sparsity): rate coding of the values 0,05, 0,25 and 0,50 over T = 20 steps expects "
     "20 x v = 1, 5 and 10 spikes; 1 + 5 + 10 = 16 spikes in 3 x 20 = 60 steps, 60 - 16 = 44 zeros "
     "(more than half); count / 20 gives the value back (generate_sparsity_figure.py asserts the drawn counts)",
     lambda v, t: [round(20 * x, 10) for x in (0.05, 0.25, 0.50)] == [1, 5, 10]
     and 1 + 5 + 10 == 16 and 3 * 20 == 60 and 60 - 16 == 44 and 44 > 60 / 2
     and [round(c / 20, 10) for c in (1, 5, 10)] == [0.05, 0.25, 0.50]),
    ("ch2 (fig:dPenalizadoLambda, Exemplos): with lambda = 0, 2 - sqrt(2) and 1 example 2 scores "
     "1,503, 1,562 and 1,603 and the Ambiguidade/Indefinicao vertices (the constant extractor) "
     "1,414, 2 and 2,414; example 2 is behind the constant at lambda = 0 and ahead at 2 - sqrt(2); "
     "from the printed numbers 1,50 + 0,5858 x 0,10 = 1,50 + 0,0586 ~ 1,56; the section example "
     "0,1551 + 0,5858 x 0,005 = 0,1551 + 0,0029 ~ 0,1580; lambda printed as 0,5858",
     lambda v, t: (lambda d2, g2: [round(d2 + lam * g2, 3) for lam in (0.0, 2 - math.sqrt(2), 1.0)]
                   == [1.503, 1.562, 1.603]
                   and [round(math.sqrt(2) + lam, 3) for lam in (0.0, 2 - math.sqrt(2), 1.0)]
                   == [1.414, 2.0, 2.414]
                   and d2 > math.sqrt(2) and d2 + (2 - math.sqrt(2)) * g2 < 2.0
                   and round(d2 + (2 - math.sqrt(2)) * g2, 2) == 1.56)
     (math.hypot(-0.50 - 1, -0.10), 0.10)
     and round(0.5858 * 0.10, 4) == 0.0586 and round(1.50 + 0.0586, 2) == 1.56
     and round(0.5858 * 0.005, 4) == 0.0029 and round(0.1551 + 0.0029, 4) == 0.1580
     and round(2 - math.sqrt(2), 4) == 0.5858),
    ("ch3: below each signal's chosen level the best D_penalized only increases, level after "
     "level, through the sweep and the probe",
     lambda v, t: all(
         (v(f"lvl.{s}.{L + 1}.best") if L + 1 <= 6 else v(f"lvl.probe.{s}.{L + 1}"))
         > (v(f"lvl.{s}.{L}.best") if L <= 6 else v(f"lvl.probe.{s}.{L}"))
         for s in S3 for L in range(int(v(f"lvl.{s}.chosen")), int(v(f"lvl.probe.{s}.maxok"))))),
    ("ch4 EEG level: on Coretto the EER fell in most cells; the largest fall is the cosine on imagined seen and the largest "
     "rise the cosine on pronounced seen",
     lambda v, t: v("lvl.eer.pf01.better") > v("lvl.eer.pf01.n") / 2 and v("lvl.eer.pf01.mean") < 0
     and v("lvl.eer.pf01.better") + v("lvl.eer.pf01.worse") == v("lvl.eer.pf01.n")
     and v("lvl.eer.pf01.cosine.eegimag.dep.diff3") == v("lvl.eer.pf01.min")
     and v("lvl.eer.pf01.cosine.eegpron.dep.diff3") == v("lvl.eer.pf01.max")),
    ("ch4 EEG level: on BIOMEX-DB the EER fell too, most with the cosine; the largest difference of all is Coretto's largest fall",
     lambda v, t: v("lvl.eer.pfbx.mean") < 0 and v("lvl.eer.pfbx.better") > v("lvl.eer.pfbx.n") / 2
     and v("lvl.eer.pfbx.cosine.eegpron.dep.diff3") == v("lvl.eer.pfbx.min")
     and v("lvl.eer.pfbx.cosine.eegpron.indep.diff3") < -v("lvl.eer.pfbx.nets.maxabs")
     and v("lvl.eer.all.maxabs") == -v("lvl.eer.pf01.min")),
    ("ch3 network choice: the example fold has 15 speakers, 12 to train and 3 to test, 9 train in each of 4 rounds, 36 combinations; "
     "the chosen configuration has the lower mean of the rounds and the lower test EER",
     lambda v, t: [v(f"pool.ex.{k}") for k in ("speakers", "train", "test", "fit", "rounds", "grid")] == [15, 12, 3, 9, 4, 36]
     and v("pool.ex.chosen.mean") < v("pool.ex.initial.mean") and v("pool.ex.chosen.test") < v("pool.ex.initial.test")),
    ("ch3 SNN-AE: prose word 'seis parâmetros' matches LifBPTT.hpp params x 2 LIF layers (6)",
     lambda v, t: v("snn.ae.extra_params") == 6),
    ("ch3 descriptors: prose word 'três picos' matches ThesisHandcraftedFeatures.cpp peaks.size() < 3",
     lambda v, t: v("cpp.descriptor.min_peaks") == 3),
    ("ch3 framing caveat: 'cerca de 130' utterances/speaker matches 1974/15 = 131.6 within 5",
     lambda v, t: abs(v("co.pron.per_speaker") - 130) < 5),
    ("ch3 test-speaker words: 'três' test speakers and '12' training speakers partition the 15 speakers",
     lambda v, t: v("proto.coretto.test") == 3 and v("proto.coretto.train") + v("proto.coretto.test") == v("base.coretto.subjects")),
    ("ch3 repetition prose: 'três vezes' matches proto.reps",
     lambda v, t: v("proto.reps") == 3),
    ("ch3 outer folds prose: '15' outer folds = proto.k * proto.reps",
     lambda v, t: v("proto.k") * v("proto.reps") == v("proto.measures") == 15),
    ("ch3 network choice: 22 combinations and 330 choices per network, no effect detected in either, nor between the two "
     "initial networks; the piecewise linear network with the output layer is chosen most",
     lambda v, t: all(v(f"pool.{k}.cells") == 22 and v(f"pool.{k}.significant") == 0 for k in ("dsnn", "ann", "twin"))
     and all(v(f"pool.{k}.folds") == 22 * 15 and v(f"pool.{k}.mean") > 0
             and v(f"pool.{k}.better") + v(f"pool.{k}.worse") == 22 for k in ("dsnn", "ann"))
     and v("pool.twin.mean") > 0 and t("pool.dsnn.top.name") == "pfneuron:linear:output"),
    ("ch3/ch4 the counts the prose writes in words: four rounds, three of the four groups fit and one evaluates, four training groups "
     "in each fold, three repetitions, zero to two blocks (four or eight in some networks), one block, eight comparisons per network",
     lambda v, t: (v("proto.inner"), v("proto.k.others"), v("proto.reps")) == (4, 4, 3)
     and [v(f"proto.blocks.{i}") for i in range(1, int(v("proto.blocks.n")) + 1)] == [0, 1, 2]
     and [v(f"proto.skip.b{b}") for b in (0, 1, 2, 4, 8)] == [0, 1, 2, 4, 8]
     and v("proto.depth.bases") * v("proto.depth.nets") * v("proto.depth.others") == v("skip.depth.tests")
     and v("proto.grid") == v("pool.ex.grid") and v("proto.coretto.fit") == v("pool.ex.fit")
     and v("proto.measures") == v("proto.k") * v("proto.reps")),
    ("ch3/ch4 the four whisper levels", lambda v, t: [v(f"proto.whisper.{i}") for i in range(5)] == [0, 0.25, 0.5, 0.75, 1]),
    ("ch4 the eight sizes of the short-vector test, and the ones the thesis offers",
     lambda v, t: [v(f"sv.size.{i}") for i in range(1, 9)] == [2, 3, 4, 6, 8, 12, 16, 32] and v("sv.sizes") == 8
     and [v(f"proto.pca.{i}") for i in (1, 2, 3)] == [8, 16, 32] and v("proto.ae.code") == v("proto.pca.1")),
    ("ch5 no network configuration searches more combinations than the main grid",
     lambda v, t: v("proto.skip.grid") <= v("proto.grid")),
    ("ch4 classic reference: no difference in the 12 tests; exploratory, the variant without mean subtraction erred less in the 4 "
     "cells, differs only from the cosine on BIOMEX-DB, its largest gap to the DSNN is there with unseen stimuli, and its quiet "
     "windows differ from chance on BIOMEX-DB",
     lambda v, t: v("ubm.tests") == 12 and v("ubm.significant") == 0 and v("ubm.cells") == v("ubm.x.fell") == 4
     and v("ubm.co.dep.dsnn.change") > 0 and v("ubm.x.significant") == 2
     and v("ubm.bx.dep.x.cosine.pholm") < _ALPHA and v("ubm.bx.indep.x.cosine.pholm") < _ALPHA and v("ubm.x.dsnn.pholm.min") >= _ALPHA
     and v("ubm.bx.indep.x.dsnn.change") == min(v(f"ubm.{b}.{m}.x.dsnn.change") for b in ("co", "bx") for m in ("dep", "indep"))
     and v("ubm.quiet.bx.dep.pholm") < _ALPHA and v("ubm.quiet.bx.indep.pholm") < _ALPHA and v("ubm.quiet.max") < v("ubm.chance")
     and v("ubm.quiet.co.dep.pholm") >= 0.05 and v("ubm.quiet.co.indep.pholm") >= 0.05),
    ("ch2 the encoder of the SNN-AE hardly fires before training: below r_min in every draw of the EEG signals and in nearly all "
     "of the voice; the runs that collapsed were all EEG, direct encoding, 5 or 6 layers and regularized, none with two layers; "
     "D(1,0) puts a collapsed model ahead of the best handcrafted extractor of the pronounced EEG, and the penalized distance behind",
     lambda v, t: max(v(f"fire.{s}.x1") for s in SIGNALS) < 3 and v("fire.voice.below") > 99
     and v("fire.eegpron.below") == v("fire.eegimag.below") == 100
     and v("collapse.two.n") == v("collapse.voice") == v("collapse.not.direct") == v("collapse.unregularized") == 0
     and (v("collapse.layers.min"), v("collapse.layers.max")) == (5, 6)
     and v("collapse.d10") < v("p00.eegpron.best.hc.d") and v("p00.eegpron.best.hc.dpen") < 2),
    ("ch4 score normalization: no effect in the 6 comparisons with clean voice nor in the 12 with whisper; the EER fell in the 6, "
     "fell in some and rose in the others of the 12, and rose on average in the inner rounds",
     lambda v, t: (v("snorm.clean.n"), v("snorm.whisper.n")) == (6, 12) and v("snorm.clean.significant") == v("snorm.whisper.significant") == 0
     and v("snorm.clean.fell") == 6 and v("snorm.whisper.fell") + v("snorm.whisper.rose") == 12 and v("snorm.whisper.rose") > 0
     and v("snorm.ex.change") < 0 and v("snorm.inner.rise") > 0),
    ("ch4 residual connections: no effect in 16 comparisons nor of the number of blocks in 12; the smallest p is the DSNN of 8 "
     "blocks on BIOMEX-DB, and the twin of 8 blocks there for the depth, which errs more than the one of 1 block",
     lambda v, t: v("skip.tests") == 16 and v("skip.depth.tests") == 12 and v("skip.significant") == v("skip.depth.significant") == 0
     and v("skip.bx.dsnn.b8.pholm") == v("skip.pholm.min") and v("skip.depth.bx.ann.b8.pholm") == v("skip.depth.pholm.min")
     and v("skip.depth.bx.ann.b8.eer") > v("skip.depth.bx.ann.b8.ref")
     and round(v("skip.bx.dsnn.b8.without") - v("skip.bx.dsnn.b8.with"), 3) == v("skip.bx.dsnn.b8.delta")),
    ("ch4 residual connections: the DSNN errs more without the connection on both bases at every number of blocks, and the "
     "difference grows with the blocks; every difference of the twin is small",
     lambda v, t: all(v(f"skip.{b}.dsnn.b{k}.without") > v(f"skip.{b}.dsnn.b{k}.with") or v(f"skip.{b}.dsnn.b{k}.delta") >= 0
                      for b in ("co", "bx") for k in (1, 2, 4, 8))
     and all(v(f"skip.{b}.dsnn.b{i}.delta") < v(f"skip.{b}.dsnn.b{j}.delta") for b in ("co", "bx") for i, j in ((1, 2), (2, 4), (4, 8)))
     and v("skip.ann.bound") < min(v("skip.co.dsnn.b4.delta"), v("skip.bx.dsnn.b8.delta"))),
    ("ch8: each signal uses the DTWPT level whose best configuration has the smallest "
     "D_penalized in the sweeps, and both neighbouring levels were measured and are worse",
     lambda v, t: all(
         v(f"lvl.{s}.{int(v(f'lvl.{s}.chosen'))}.best") == min(
             v(f"lvl.{s}.{L}.best") for L in range(int(v(f"lvl.{s}.min")), int(v(f"lvl.{s}.max")) + 1))
         and v(f"lvl.{s}.min") < v(f"lvl.{s}.chosen") < v(f"lvl.{s}.max")
         and v(f"lvl.{s}.{int(v(f'lvl.{s}.chosen')) - 1}.best") > v(f"lvl.{s}.{int(v(f'lvl.{s}.chosen'))}.best")
         and v(f"lvl.{s}.{int(v(f'lvl.{s}.chosen')) + 1}.best") > v(f"lvl.{s}.{int(v(f'lvl.{s}.chosen'))}.best")
         for s in S3)),
    ("ch8: the voice keeps level 4, the pronounced EEG takes 2 and the imagined EEG 3",
     lambda v, t: (v("lvl.voice.chosen"), v("lvl.eegpron.chosen"), v("lvl.eegimag.chosen")) == (4, 2, 3)),
    ("ch8: at the chosen level the best configuration is haar/lfcc/c1, the Phase 00 winner",
     lambda v, t: all(t(f"lvl.{s}.{int(v(f'lvl.{s}.chosen'))}.label") == "haar/lfcc/c1" for s in S3)),
    ("ch8: beyond level 6 the probe only gets worse, level after level, up to the limit",
     lambda v, t: all(v(f"lvl.probe.{s}.{L + 1}") > v(f"lvl.probe.{s}.{L}")
                      for s in S3 for L in range(6, int(v(f"lvl.probe.{s}.maxok"))))),
    ("ch8: the probe's level 6 is the sweep's level 6 (same number), and the limit is the jitter",
     lambda v, t: all(v(f"lvl.probe.{s}.6") == v(f"lvl.{s}.6.best")
                      and t(f"lvl.probe.{s}.firstfail.why") == "jitter" for s in S3)),
    ("ch2/ch8: at the EEG's new levels all of its power (> 99.9 %) is in sub-band 0",
     lambda v, t: v("eegpow.share.0-64") > 99.9 and v("eegpow.share.0-128") > 99.9),
    ("ch9 without standardisation: the EEG energies are orders of magnitude above the entropy and the voice energies",
     lambda v, t: v("eegpow.energy.eeg.millions") * 1e6 > 1000 * max(v("eegpow.entropy.max"), v("eegpow.energy.voice"))),
    ("ch4: the DSNN fires in about a third of its spike slots, which the text calls not sparse",
     lambda v, t: 25 <= v("p01.energy.voice.spike.share") <= 45),
    ("ch2/ch5: almost all EEG power (> 95 %) lies in sub-band 0 (0-32 Hz), and practically none "
     "(< 0.1 %) above 64 Hz",
     lambda v, t: v("eegpow.share.0-32") > 95 and v("eegpow.share.64-512") < 0.1),
    ("ch2: the power falls from the alpha band to 30 Hz, 46 Hz and 50 Hz, in that order",
     lambda v, t: 0 > v("eegpow.level.30") > v("eegpow.level.46") > v("eegpow.level.50")),
    ("ch9: the same extractor wins on the three signals",
     lambda v, t: len({t(f"p00.{s}.winner.label") for s in S3}) == 1),
    ("ch9: the winner is handcrafted (it carries the dagger in the hc tables only)",
     lambda v, t: all(t(f"p00.{s}.winner.label") == t(f"p00.{s}.best.hc.label") for s in S3)),
    ("ch9: for voice the smallest unpenalized d is not the winner",
     lambda v, t: t("p00.voice.mind.label") != t("p00.voice.winner.label")),
    ("ch9: on EEG the winner is rank 1 in every fold and leave-one-speaker-out subset",
     lambda v, t: all(v(f"p00.{s}.stab.{k}.losses") == 0
                      for s in ("eegpron", "eegimag") for k in ("fold", "loso"))),
    ("ch9: for voice the margin to the runner-up is below the winner's sigma_loc, and the "
     "winner loses some folds",
     lambda v, t: v("p00.voice.margin") < v("p00.voice.winner.loso")
     and v("p00.voice.stab.fold.losses") > 0),
    ("ch9: every extractor that wins a voice fold instead of the winner is Category 1",
     lambda v, t: v("p00.voice.stab.fold.alt.c1") == v("p00.voice.stab.fold.alt")),
    ("ch4: the best PCA is k = 8 and beats the best autoencoder of two layers on the three signals",
     lambda v, t: all(t(f"p00.{s}.best.pca.label") == "PCA (k = 8)"
                      and v(f"p00.{s}.best.pca.dpen") < v(f"p00.{s}.best.ae.dpen") for s in S3)),
    ("ch9: the handcrafted winner is ahead of the best automated extractor on the three signals",
     lambda v, t: all(v(f"p00.{s}.winner.dpen") < v(f"p00.{s}.best.pca.dpen") for s in S3)),
    ("ch9: that gap is several (at least 5) times the winner's sigma_loc, the larger sigma_loc "
     "of the two",
     lambda v, t: 5 <= v("p00.gapratio.min")
     and all(v(f"p00.{s}.winner.loso") >= max(v(f"p00.{s}.best.ae.loso"),
                                              v(f"p00.{s}.best.pca.loso")) for s in S3)),
    ("ch9 EEG caveat: with the handcrafted extractor and standardized features, both EEG "
     "conditions beat the voice in every Coretto cell (fixed and per-fold protocols)",
     lambda v, t: all(v(c.format(e)) < v(c.format("voice"))
                      for c in _HC_STD_CELLS for e in ("eegpron", "eegimag"))),
    ("ch9 EEG caveat: without standardization the voice beats both EEG conditions in every cell",
     lambda v, t: all(v(f"p01.grid.voice.{m}.{cv}.raw.eer") < v(f"p01.grid.{e}.{m}.{cv}.raw.eer")
                      for m in ("dep", "indep") for cv in ("flat", "nested")
                      for e in ("eegpron", "eegimag"))),
    ("ch9 EEG caveat: with an autoencoder or PCA and seen phrases the voice beats pronounced EEG",
     lambda v, t: all(v(f"{p}.cmp.voice.dep.{fam}.eer") < v(f"{p}.cmp.eegpron.dep.{fam}.eer")
                      for p in ("p01", "pf01") for fam in ("ae", "pca"))),
    ("ch4: with two layers the three ANN-AE are the first three autoencoders on both EEG signals; on the voice they are the first two "
     "and the smallest comes after two latency SNN-AE",
     lambda v, t: all(t(f"p00.{s}.ae.{r}.label").startswith("ANN-AE") for s in ("eegpron", "eegimag") for r in (1, 2, 3))
     and [t(f"p00.voice.ae.{r}.label").split(" (")[0] for r in range(1, 6)] == ["ANN-AE"] * 2 + ["SNN-AE latency"] * 2 + ["ANN-AE"]
     and t("p00.voice.ae.5.label") == "ANN-AE (tiny)"),
    ("ch4: the smallest direct SNN-AE has the lowest alpha on the three signals and, on the EEG, the highest beta",
     lambda v, t: all(min(range(1, 13), key=lambda r: v(f"p00.{s}.ae.{r}.alpha")) == next(r for r in range(1, 13) if t(f"p00.{s}.ae.{r}.label") == "SNN-AE direct (tiny)") for s in S3)
     and all(max(range(1, 13), key=lambda r: v(f"p00.{s}.ae.{r}.beta")) == next(r for r in range(1, 13) if t(f"p00.{s}.ae.{r}.label") == "SNN-AE direct (tiny)")
             for s in ("eegpron", "eegimag"))),
    ("ch8/ch9: SNN-AE encodings rank latency < poisson < direct (mean d_pen) on the three signals",
     lambda v, t: all(v(f"p00.{s}.enc.latency.mean") < v(f"p00.{s}.enc.poisson.mean")
                      < v(f"p00.{s}.enc.direct.mean") for s in S3)),
    ("ch9 Q1: the scales rank linear < Mel < Bark for voice",
     lambda v, t: v("p00.voice.scale.linear.best") < v("p00.voice.scale.mel.best")
     < v("p00.voice.scale.bark.best")),
    ("ch9 Q2: for voice no cepstral extractor beats the worst non-cepstral one",
     lambda v, t: v("p00.voice.c2.better_than_worst_c1") == 0),
    ("ch9 Q2: on EEG the non-cepstral category wins in the best and in the mean, but the two "
     "overlap (some cepstral configurations beat the worst non-cepstral one)",
     lambda v, t: all(v(f"p00.{s}.c1.best") < v(f"p00.{s}.c2.best")
                      and v(f"p00.{s}.c1.mean") < v(f"p00.{s}.c2.mean")
                      and v(f"p00.{s}.c2.better_than_worst_c1") > 0
                      for s in ("eegpron", "eegimag"))),
    ("ch9: standardization lowers the EER in all cells or all but one, and by far more on EEG and fusions than on voice",
     lambda v, t: v("p01.std.better") >= v("p01.std.pairs") - 1
     and v("p01.std.eegfusion.raw") - v("p01.std.eegfusion.std") > 5 * (v("p01.std.voice.raw") - v("p01.std.voice.std")) > 0),
    ("ch9: flat CV gives the lower EER in most cells",
     lambda v, t: v("p01.cv.flat_better") >= 0.75 * v("p01.cv.pairs")),
    ("ch9 Q3: the autoencoder Phase 00 picked is the ANN-AE on the three signals",
     lambda v, t: all(t(f"p00.{s}.best.ae.label").startswith("ANN-AE") for s in S3)),
    ("ch8: every Coretto trial equals the Zenodo copy",
     lambda v, t: v("base.coretto.mirror.equal") == v("base.coretto.trials")),
    ("ch8: the base holds one S01 pronounced /o/ trial more than the paper's Table 4",
     lambda v, t: v("base.coretto.s01o.base") == v("base.coretto.s01o.paper") + 1),
    ("ch8: with the same digital filter, BIOMEX-DB holds less power below 2 Hz than Coretto",
     lambda v, t: v("base.biomex.below2hz.pct") < v("base.coretto.below2hz.pct")),
    ("ch8: the pairs left out are exactly the edge ones, the unlabelled ones and the "
     "WORLD-unanalysable ones (a hum-only window and two very short 'seis', two volunteers)",
     lambda v, t: v("base.biomex.pairs.dropped")
     == v("base.biomex.pairs.edge") + v("base.biomex.pairs.unlabelled")
     + v("base.biomex.pairs.unanalysable")
     and v("base.biomex.pairs.unanalysable") == 3
     and t("base.biomex.pairs.unanalysable.list") == "M006, M014"),
    ("ch8: BIOMEX-DB is upsampled to the Coretto rates (written at 44.1 kHz / 1024 Hz)",
     lambda v, t: v("base.biomex.voice.sample.rate") == 44100
     and v("base.biomex.eeg.sample.rate") == 1024),
    ("ch3 sec:entradaDtwpt: the EEG enters as all channels in sequence, 6 x 4096 (4 s) on "
     "Coretto and 14 x 2048 (2 s) on BIOMEX-DB; the voice window is 176400 (4 s) and 44100 (1 s)",
     lambda v, t: (v("base.coretto.eeg.channels"), v("base.coretto.eeg.channel.samples"),
                   v("base.coretto.voice.window.samples")) == (6, 4096, 176400)
     and (v("base.biomex.eeg.channels"), v("base.biomex.eeg.channel.samples"),
          v("base.biomex.voice.window.samples")) == (14, 2048, 44100)
     and v("base.coretto.eeg.channel.samples") == 4 * v("base.biomex.eeg.sample.rate")
     and v("base.biomex.eeg.channel.samples") == 2 * v("base.biomex.eeg.sample.rate")
     and v("base.coretto.voice.window.samples") == 4 * v("base.biomex.voice.sample.rate")
     and v("base.biomex.voice.window.samples") == v("base.biomex.voice.sample.rate")),
    ("ch3 sec:entradaDtwpt: zero-padding to the next power of two gives EEG 24576 -> 32768 "
     "(Coretto) and 28672 -> 32768 (BIOMEX-DB), voice 176400 -> 262144 and 44100 -> 65536",
     lambda v, t: [(n, next_pow2(n)) for n in (
         v("base.coretto.eeg.channels") * v("base.coretto.eeg.channel.samples"),
         v("base.biomex.eeg.channels") * v("base.biomex.eeg.channel.samples"),
         v("base.coretto.voice.window.samples"), v("base.biomex.voice.window.samples"))]
     == [(24576, 32768), (28672, 32768), (176400, 262144), (44100, 65536)]),
    ("ch3 early fusion: the EEG part of the concatenated signal is 24576 / (176400 + 24576) = "
     "0.122 (12.2%) on Coretto and 28672 / (44100 + 28672) = 0.394 (39.4%) on BIOMEX-DB; the "
     "rate ratio is 44100 / 1024 = 43 on both",
     lambda v, t: [(c * k, vw + c * k, round(c * k / (vw + c * k), 3), round(100 * c * k / (vw + c * k), 1))
                   for c, k, vw in ((v("base.coretto.eeg.channels"), v("base.coretto.eeg.channel.samples"),
                                     v("base.coretto.voice.window.samples")),
                                    (v("base.biomex.eeg.channels"), v("base.biomex.eeg.channel.samples"),
                                     v("base.biomex.voice.window.samples")))]
     == [(24576, 200976, 0.122, 12.2), (28672, 72772, 0.394, 39.4)]
     and round(v("base.biomex.voice.sample.rate") / v("base.biomex.eeg.sample.rate")) == 43),
    ("ch3 sec:entradaDtwpt: the Bark and Mel vectors of the voice have 9 x 6 = 54 and 11 x 6 = 66 "
     "values (the products the text prints, from the group counts of tab:gruposEscala)",
     lambda v, t: (v("scale.voice.bark.groups"), v("scale.voice.mel.groups")) == (9, 11)
     and (6 * v("scale.voice.bark.groups"), 6 * v("scale.voice.mel.groups")) == (54, 66)),
    ("ch9 bx (fixed configuration, as the comparison): late fusion beat voice significantly in "
     "both text modes, EEG alone did not; and no effect of the text mode, of the full whisper or of a fusion against its EEG was",
     lambda v, t: all(v(f"bxsig.vsvoice_{x}.dsnn_latepron_{x}_flat_std.pholm") < _ALPHA
                      and v(f"bxsig.vsvoice_{x}.dsnn_latepron_{x}_flat_std.delta") < 0
                      and v(f"bxsig.vsvoice_{x}.dsnn_eegpron_{x}_flat_std.pholm") >= 0.05
                      for x in ("dep", "indep"))
     and v("bxsiggroup.text.significant") == v("bxsiggroup.dysph.significant") == v("bxsiggroup.fusion.significant") == 0),
    ("ch8 cal: tremor does what is asked",
     lambda v, t: v("cal.tremor.ratio") >= 0.95),
    ("ch8 cal: jitter reads below the request, the same on both speakers",
     lambda v, t: v("cal.jitter.ratio") < 0.9
     and abs(v("cal.jitter.s10.ratio") - v("cal.jitter.s03.ratio")) <= 0.05),
    ("ch8 cal: shimmer saturates near 2 dB although far more is requested",
     lambda v, t: v("cal.shimmer.ceiling") < 2.1
     and v("cal.shimmer.ceiling") < v("cal.shimmer.maxreq") / 2),
    ("ch8 cal: the 1.5 dB shimmer of the strong rough levels is still followed by the "
     "measurement (at least 90 % of the trials within tolerance), and every level is reachable",
     lambda v, t: v("cal.lv.rough.shimmerdb.1p5.within") >= 0.9 * v("cal.lv.rough.shimmerdb.1p5.n")
     and v("cal.unreachable") == 0),
    ("ch8 cal: diplophonia is not validated (the low voice reads well under the request)",
     lambda v, t: v("cal.diplo.s10.ratio") < 0.6),
    ("ch8 cal: the control keeps the energy of every trial (within 1 dB)",
     lambda v, t: all(v(f"cal.{s}.control.rmsok") == v(f"cal.{s}.voices") for s in ("s10", "s03"))),
    ("ch8 cal: the control makes both voices more periodic, few trials within 1.5 dB of HNR",
     lambda v, t: all(v(f"cal.{s}.control.hnrchange") > 1.5
                      and v(f"cal.{s}.control.hnrok") < v(f"cal.{s}.voices") / 2
                      for s in ("s10", "s03"))),
    ("ch8 pilot: inconclusive on the deciding classifier (cosine), both scopes",
     lambda v, t: t("pilot.overall") == "inconclusive"
     and all(t(f"pilot.cosine.{s}.verdict") == "inconclusive" for s in ("probes", "test"))),
    ("ch8 pilot: the cosine interval is at least three times wider than the margin",
     lambda v, t: all(v(f"pilot.cosine.{s}.half") >= 3 * v("pilot.margin")
                      for s in ("probes", "test"))),
    ("ch8 pilot: with the DSNN resynthesis raised the mean EER in both scopes and in every repeat; with the enrolment clean by "
     "more than the full whisper did in the same Phase 01 cell, and with the whole interval above the margin (not transparent); "
     "with the enrolment resynthesized too, inconclusive; the cosine decides and is inconclusive",
     lambda v, t: all(v(f"pilot.dsnn.{s}.delta") > 0 and v(f"pilot.dsnn.{s}.reppos") == v(f"pilot.dsnn.{s}.reps")
                      for s in ("probes", "test"))
     and v("pilot.dsnn.probes.lo") > v("pilot.margin") and v("pilot.dsnn.test.lo") < 0 < v("pilot.dsnn.test.hi")
     and [t(f"pilot.{c}.verdict") for c in ("dsnn.probes", "dsnn.test", "cosine.probes", "cosine.test")]
     == ["not transparent", "inconclusive", "inconclusive", "inconclusive"]
     and v("pilot.dsnn.probes.delta") > v("p01.dysph.voice.probes.100.eer")
     - v("p01.grid.voice.dep.flat.std.eer")),
    ("ch8 margin: the yardstick holds (whisper l25 lowers the margin, interval below 0)",
     lambda v, t: v("margin.whisper.hi") < 0),
    ("ch8 margin: the control is not transparent; it lowers the margin by more than whisper l25, "
     "its whole interval below -delta, in all but at most one speaker",
     lambda v, t: t("margin.verdict") == "not transparent"
     and v("margin.control.hi") < -v("margin.delta")
     and v("margin.control.mean") < v("margin.whisper.mean")
     and v("margin.control.times") > 1
     and v("margin.control.below") >= v("margin.speakers") - 1),
    ("ch8 margin (exploratory): shimmer is the descriptor the control moves most, upward, while "
     "whisper l25 moves it downward",
     lambda v, t: max(("energy", "zcr", "entropy", "teager", "jitter", "shimmer"),
                      key=lambda d: abs(v(f"margin.explore.shift.{d}.control"))) == "shimmer"
     and v("margin.explore.shift.shimmer.control") > 0
     and v("margin.explore.shift.shimmer.whisper") < 0),
    ("ch8 margin (exploratory): without the jitter and shimmer descriptors neither shift is "
     "distinguishable from 0",
     lambda v, t: all(v(f"margin.explore.nojs.{a}.lo") < 0 < v(f"margin.explore.nojs.{a}.hi")
                      for a in ("control", "whisper"))),
    ("ch9 WORLD: on Coretto every rough level and tremor 10 % lower the margin beyond "
     "resynthesis, the three aphonic levels raise it, tremor 2-4 % and pitch jumps do not differ",
     lambda v, t: all(v(f"world.co.{x}.sig") == 1 and v(f"world.co.{x}.mean") < 0
                      for x in ("rough-j05", "rough-j1", "rough-j2", "rough-j4", "rough-j7",
                                "tremor-d10"))
     and all(v(f"world.co.{x}.sig") == 1 and v(f"world.co.{x}.mean") > 0
             for x in ("aphonic-r05", "aphonic-r1", "aphonic-r2"))
     and all(v(f"world.co.{x}.sig") == 0
             for x in ("tremor-d2", "tremor-d4", "jump-r05", "jump-r1", "jump-r2"))),
    ("ch9 WORLD: the rough effect grows from 0.5 % to 2 % jitter and then stays flat, and the "
     "aphonic effect grows with the rate of the gaps",
     lambda v, t: v("world.co.rough-j05.mean") > v("world.co.rough-j1.mean")
     > v("world.co.rough-j2.mean")
     and abs(v("world.co.rough-j7.mean") - v("world.co.rough-j2.mean")) < 0.003
     and v("world.co.aphonic-r05.mean") < v("world.co.aphonic-r1.mean")
     < v("world.co.aphonic-r2.mean")),
    ("ch9 WORLD: even the strongest rough level moves the margin less than the mildest whisper "
     "moves it from the clean voice",
     lambda v, t: min(v(f"world.co.rough-{j}.mean") for j in ("j05", "j1", "j2", "j4", "j7"))
     > v("margin.whisper.mean")),
    ("ch9 WORLD: on BIOMEX-DB no level differs from the control, so none replicates",
     lambda v, t: v("world.bx.sig") == 0 and v("world.replicates") == 0),
    ("ch9 WORLD: no EER comparison is significant, and none moves the EER by 0.02",
     lambda v, t: v("world.eer.sig") == 0 and v("world.eer.absmax") < 0.02),
    ("ch9 WORLD (exploratory): on BIOMEX-DB too the control lowers the margin (interval below "
     "0) and leaves under a fifth of the clean margin, against a quarter or more on Coretto",
     lambda v, t: v("world.bx.controlclean.hi") < 0 and v("world.bx.control.share.pct") < 20
     and v("world.co.control.share.pct") >= 24),
    ("ch9 WORLD floor test: on BIOMEX-DB it does not support a floor (neither verdict), and on "
     "Coretto the descriptive relation has the sign opposite to the floor's (r > 0)",
     lambda v, t: v("world.floor.bx.supported") == 0 and v("world.floor.bx.contradicted") == 0
     and v("world.floor.bx.r") > 0 and v("world.floor.co.r") > 0
     and v("world.floor.bx.r") < v("world.floor.bx.power.r")),
    # --- The per-fold protocol (the primary result since 2026-11-18) ---------------------
    ("pf ch9: on EEG the Phase 00 winner is the most-chosen extractor in every cell, by the same "
     "margin, though not unanimous; on voice the 15 folds chose several, all non-cepstral "
     "handcrafted, the winner the most often",
     lambda v, t: v("pf01.sel.eeg.extractors.min") == v("pf01.sel.eeg.extractors.max")
     and v("pf01.sel.eeg.mode.folds.min") == v("pf01.sel.eeg.mode.folds.max")
     and v("pf01.sel.eeg.mode.folds.max") > v("pf01.sel.eeg.folds") / 2
     and t("pf01.sel.eeg.mode.label") == t("p00.eegpron.winner.label")
     and v("pf01.sel.voice.extractors.min") > 1 and v("pf01.sel.voice.c1only") == 1
     and t("pf01.sel.voice.mode.label") == t("p00.voice.winner.label")),
    ("pf ch9: no grid point is chosen by most folds of any cell",
     lambda v, t: v("pf01.sel.grid.points.min") > 2),
    ("pf ch9/abstract: the best cell is imagined-speech EEG, seen phrases",
     lambda v, t: t("pf01.best.label") == "EEG (fala imaginada), estímulos vistos"),
    ("pf ch9: every EEG/fusion cell ranks before the first voice cell",
     lambda v, t: v("pf01.voice.first_rank") == v("pf01.cells") - 1),
    ("pf ch9: no comparison with voice is significant, not even nominally",
     lambda v, t: v("pfsiggroup.vsvoice.significant") == 0
     and v("pfsiggroup.vsvoice.nominal") == 0),
    ("pf ch9: no fusion differs significantly from its EEG",
     lambda v, t: v("pfsiggroup.fusion.significant") == 0),
    ("pf ch9: the EEG condition makes no significant difference",
     lambda v, t: v("pfsiggroup.cond.significant") == 0),
    ("pf ch9: the DSNN differs significantly from neither control, not even nominally",
     lambda v, t: v("pfsiggroup.ctrl.significant") == 0 and v("pfsiggroup.ctrl.nominal") == 0),
    ("pf ch9: DSNN and ANN tie on average (within 0.005 EER), both ahead of cosine",
     lambda v, t: abs(v("pf01.ctrl.mean.dsnn") - v("pf01.ctrl.mean.ann")) < 0.005
     and max(v("pf01.ctrl.mean.dsnn"), v("pf01.ctrl.mean.ann")) < v("pf01.ctrl.mean.cosine")),
    ("pf ch9/ch10: the DSNN is the costlier network in every cell under every count that includes the memory; on arithmetic "
     "alone it is the cheaper one in some cells, a minority",
     lambda v, t: v("pf01.energy.ratio.nj.min") > 1
     and all(v(f"pf01.energy.ratio.{k}.min") > 1
             for k in ("nj_as_executed", "nj_sram8k", "nj_sram32k", "nj_sram1m"))
     and v("pf01.energy.ratio.ops_nj.min") < 1 and 0 < v("pf01.energy.ops_cheaper") < v("pf01.n.grid") / 2),
    ("pf ch9: under full whisper voice rises more than any fusion, compared within each scope; the largest rise of a fusion is early "
     "(pronounced) with the probes alone and early (imagined) with enrolment and probes; no degradation effect is significant",
     lambda v, t: all(v(f"pf01.dysph.voice.{sc}.rise") > v(f"pf01.dysph.{top}.{sc}.rise")
                      == max(v(f"pf01.dysph.{s}.{sc}.rise") for s in ("earlypron", "earlyimag", "latepron", "lateimag"))
                      for sc, top in (("probes", "earlypron"), ("test", "earlyimag")))
     and v("pfsiggroup.dysph.significant") == 0),
    ("pf ch9/ch10/abstract: through the classifier no automated extractor differs "
     "significantly from the handcrafted one",
     lambda v, t: v("pfsiggroup.cmp.significant") == 0),
    ("pf ch9: on voice and pronounced EEG the handcrafted extractor is ahead of both automated "
     "families in both text modes; on imagined EEG PCA is ahead of it in both",
     lambda v, t: all(v(f"pf01.cmp.{s}.{x}.hc.eer") < v(f"pf01.cmp.{s}.{x}.{f}.eer")
                      for s in ("voice", "eegpron") for x in ("dep", "indep")
                      for f in ("ae", "pca"))
     and all(v(f"pf01.cmp.eegimag.{x}.pca.eer") < v(f"pf01.cmp.eegimag.{x}.hc.eer")
             for x in ("dep", "indep"))),
    ("pf ch9/ch10: PCA on imagined EEG, seen phrases, is the lowest EER of the per-fold experiment; on imagined EEG "
     "PCA errs less than the handcrafted extractor, and that one less than the autoencoder, with seen and unseen phrases",
     lambda v, t: v("pf01.cmp.eegimag.dep.pca.eer") == v("pf01.min.eer") < v("pf01.best.eer")
     and all(v(f"pf01.cmp.eegimag.{x}.pca.eer") < v(f"pf01.cmp.eegimag.{x}.hc.eer") < v(f"pf01.cmp.eegimag.{x}.ae.eer")
             for x in ("dep", "indep"))),
    ("pf ch9 Q4: seen phrases give the lower EER in most sources, none significantly, not even "
     "nominally",
     lambda v, t: v("pf01.text.seen_better") > v("pf01.text.sources") / 2
     and v("pfsiggroup.text.significant") == 0 and v("pfsiggroup.text.nominal") == 0),
    ("pf ch9 vs fixed: choosing inside the fold lowers the voice EER in both text modes and "
     "raises it in most fusion cells (DSNN)",
     lambda v, t: v("pf01.vsfixed.dsnn.voice.up") == 0
     and v("pf01.vsfixed.dsnn.fusion.up") > v("pf01.vsfixed.dsnn.fusion.n") / 2),
    ("pf ch9/ch10 vs fixed: on EEG alone the EER falls in most cells and on average; every fusion rises",
     lambda v, t: v("pf01.vsfixed.dsnn.eeg.mean") < 0 and v("pf01.vsfixed.dsnn.eeg.down") > v("pf01.vsfixed.dsnn.eeg.n") / 2
     and v("pf01.vsfixed.dsnn.fusion.up") == v("pf01.vsfixed.dsnn.fusion.n")),
    ("pf ch9/ch10 vs fixed: one declared test on Coretto is significant with the fixed configuration (handcrafted against "
     "autoencoder, pronounced EEG, unseen stimuli) and none with the per-fold protocol; the difference has the same sign in both",
     lambda v, t: all(v(f"pfsiggroup.{g}.significant") == 0 and v(f"siggroup.{g}.significant") == (g == "cmp")
                      for g in ("vsvoice", "fusion", "cond", "ctrl", "cmp", "dysph", "text"))
     and v("sig.cmp_eegpron_indep.cmp-ae_eegpron_indep.pholm") < _ALPHA <= v("pfsig.cmp_eegpron_indep.cmp-ae_eegpron_indep.pholm")
     and min(v(f"{s}.cmp_eegpron_indep.cmp-ae_eegpron_indep.delta") for s in ("sig", "pfsig")) > 0),
    ("pf ch9 bx: on BIOMEX-DB the EEG folds chose the Phase 00 winner in most cases and only "
     "its cepstral variant otherwise, and voice folds chose several extractors, PCA among them",
     lambda v, t: t("pfbx.sel.eeg.mode.label") == t("p00.eegpron.winner.label")
     and v("pfbx.sel.eeg.mode.choices") > v("pfbx.sel.eeg.choices") / 2
     and v("pfbx.sel.eeg.others.n") <= 1
     and (v("pfbx.sel.eeg.others.n") == 0
          or (t("pfbx.sel.eeg.others").split(" + ")[0] == t("p00.eegpron.winner.label").split(" + ")[0]
              and t("pfbx.sel.eeg.others").endswith("(c2)")))
     and v("pfbx.sel.voice.extractors.min") > 1 and v("pfbx.sel.voice.c1only") == 0),
    ("pf ch9 bx: the worst and the best of the cells both bases have: early fusion unseen and late fusion seen on BIOMEX-DB, "
     "voice unseen and pronounced EEG unseen on Coretto",
     lambda v, t: [t(f"pfbx.{k}.label") for k in ("worst", "best", "coretto.worst", "coretto.best")]
     == ["Fusão precoce (pronunciada), estímulos não vistos", "Fusão tardia (pronunciada), estímulos vistos",
         "Voz, estímulos não vistos", "EEG (fala pronunciada), estímulos não vistos"]),
    ("pf ch9 bx: late fusion is ahead of voice in both text modes, but not significantly",
     lambda v, t: all(v(f"pfbxsig.vsvoice_{x}.dsnn_latepron_{x}.delta") < 0
                      and v(f"pfbxsig.vsvoice_{x}.dsnn_latepron_{x}.pholm") >= 0.05
                      for x in ("dep", "indep"))
     and v("pfbxsiggroup.vsvoice.significant") == 0),
    ("pf ch9 bx: early fusion has a higher EER than its EEG, significantly, in both text modes; late fusion does not differ from it",
     lambda v, t: all(v(f"pfbxsig.fusion_pron_{x}.dsnn_earlypron_{x}.pholm") < _ALPHA
                      and v(f"pfbxsig.fusion_pron_{x}.dsnn_earlypron_{x}.delta") > 0
                      and v(f"pfbxsig.fusion_pron_{x}.dsnn_latepron_{x}.pholm") >= _ALPHA for x in ("dep", "indep"))
     and v("pfbxsiggroup.fusion.significant") == 2 and v("pfsiggroup.fusion.significant") == 0),
    ("pf ch9 bx: every voice-alone fold chose an autoencoder on BIOMEX-DB and a handcrafted extractor on Coretto, and so did every "
     "voice-based cell",
     lambda v, t: v("pfbx.sel.voicealone.ae") == v("pf01.sel.voicealone.hc") == v("proto.measures")
     and v("pf01.sel.voice.c1only") == 1
     and all("-AE (" in x for x in (t("pfbx.sel.voice.mode.label") + ", " + t("pfbx.sel.voice.others")).split(", "))),
    ("pf ch9 bx: the DSNN differs from its ANN twin in no cell, not even nominally",
     lambda v, t: v("pfbxsiggroup.ctrl.ann.significant") == 0
     and v("pfbxsiggroup.ctrl.ann.nominal") == 0),
    ("pf ch9 bx: cosine is behind the DSNN in every cell, significantly in some, all in the "
     "DSNN's favour",
     lambda v, t: v("pfbx.ctrl.dsnn_better_cosine") == v("pfbx.cells")
     and v("pfbxsiggroup.ctrl.cosine.significant") > 0
     and v("pfbxsiggroup.ctrl.cosine.significant")
     == v("pfbxsiggroup.ctrl.cosine.significant_ref_better")),
    ("pf ch9 bx: the DSNN is never the cheaper network",
     lambda v, t: v("pfbx.energy.dsnn_cheaper") == 0),
    ("pf ch9 bx: full whisper raises voice and late fusion, significantly in both scopes; early fusion does not change; most of the rise "
     "is there at the first level; with full whisper every source that holds voice is behind the EEG alone",
     lambda v, t: v("pfbxsig.dysph_voice.significant") == v("pfbxsig.dysph_latepron.significant") == 2
     and v("pfbxsig.dysph_earlypron.significant") == 0 and v("pfbxsiggroup.dysph.significant") == v("pfbx.dysph.significant") == 4
     and max(v("pfbx.dysph.earlypron.probes.rise"), v("pfbx.dysph.earlypron.test.rise")) < 0.01
     and all(v(f"pfbx.dysph.{s}.{sc}.rise") > 0
             and v(f"pfbx.dysph.{s}.{sc}.25.eer") - v(f"pfbx.dsnn.{s}.dep.eer") > v(f"pfbx.dysph.{s}.{sc}.rise") / 2
             for s in ("voice", "latepron") for sc in ("probes", "test"))
     and v("pfbx.dysph.eer.min") > v("pfbx.dsnn.eegpron.dep.eer")),
    ("ch9 sec:resExtratorSussurro/ch10/abstract: on BIOMEX-DB the whisper raises the EER more with the autoencoder and with PCA than with "
     "the handcrafted extractor, in both scopes; on Coretto no difference is significant, and its intervals end below the smallest "
     "difference of BIOMEX-DB; on BIOMEX-DB the handcrafted extractor is the last with clean voice and the first with whisper",
     lambda v, t: v("pfext.bx.significant") == v("pfext.bx.tests") == 4 and v("pfext.co.significant") == 0 and v("pfext.co.tests") == 4
     and v("pfext.tests") == v("pfext.families") * v("pfext.bases") * v("pfext.scopes")
     and v("pfext.bx.delta.min") > max(0, v("pfext.co.hi.max"))
     and v("pfext.bx.hc.clean") > max(v("pfext.bx.ae.clean"), v("pfext.bx.pca.clean"))
     and all(v(f"pfext.bx.hc.{sc}.eer") < min(v(f"pfext.bx.ae.{sc}.eer"), v(f"pfext.bx.pca.{sc}.eer")) for sc in ("probes", "test"))
     and v("pfext.co.hc.lfcc") > v("proto.measures") / 2 and v("pfext.bx.hc.bark") > v("proto.measures") / 2),
    ("pf ch9 bx: unseen phrases give the higher EER in every source, significantly for voice "
     "and late fusion only",
     lambda v, t: all(v(f"pfbxsig.text_{s}.dsnn_{s}_indep.delta") > 0
                      for s in ("voice", "eegpron", "earlypron", "latepron"))
     and v("pfbxsig.text_voice.dsnn_voice_indep.pholm") < _ALPHA
     and v("pfbxsig.text_latepron.dsnn_latepron_indep.pholm") < _ALPHA
     and v("pfbxsiggroup.text.significant") == 2),
    ("pf ch9/ch10/abstract bx: of the Coretto conclusions BIOMEX-DB can test, four repeat (no fusion "
     "beats its EEG, DSNN vs ANN, energy, late fusion vs voice) and exactly three change "
     "(network vs cosine, text mode, full whisper), each from not significant to significant",
     lambda v, t: all([all(v(f"pfbxsig.fusion_pron_{x}.dsnn_{f}pron_{x}.pholm") >= _ALPHA
                           or v(f"pfbxsig.fusion_pron_{x}.dsnn_{f}pron_{x}.delta") > 0 for x in ("dep", "indep") for f in ("early", "late"))
                       and v("pfsiggroup.fusion.significant") == 0,
                       v("pfbxsiggroup.ctrl.ann.significant") == 0
                       and v("pfsiggroup.ctrl.ann.significant") == 0,
                       v("pfbx.energy.ratio.min") > 1 and v("pf01.energy.ratio.nj.min") > 1,
                       v("pfbxsiggroup.vsvoice.significant") == 0
                       and v("pfsiggroup.vsvoice.significant") == 0])
     and v("pfsiggroup.dysph.significant") == 0 and v("pfbxsiggroup.dysph.significant") > 0
     and v("pfsiggroup.ctrl.cosine.significant") == 0
     and v("pfbxsiggroup.ctrl.cosine.significant") > 0
     and v("pfsiggroup.text.significant") == 0 and v("pfbxsiggroup.text.significant") > 0),
    ("pf ch9/ch10/abstract bx sensitivity: with Holm over the sources the text-mode effect stays significant on voice and late "
     "fusion; paired by fold with the corrected t it does on late fusion only; with Holm over the cells, the network beats the "
     "cosine in no cell",
     lambda v, t: v("pfbxsens.text.mw.significant") == 2 and v("pfbxsens.text.paired.significant") == 1
     and all(v(f"pfbxsens.text.mw.{s}.pholm") < _ALPHA for s in ("voice", "latepron"))
     and v("pfbxsens.text.paired.latepron.pholm") < _ALPHA <= v("pfbxsens.text.paired.voice.pholm")
     and v("pfbxsens.cosine.significant") == 0),
    ("pf ch9 question 4: paired by fold with the corrected t, no source of the first base differs between "
     "seen and unseen phrases either, before any Holm",
     lambda v, t: v("pfsens.text.paired.significant") == 0 and v("pfsens.text.paired.p.min") >= 0.05
     and v("pfsens.text.paired.sources") == v("pf01.text.sources")),
    ("pf ch9/ch10 question 3: PCA has the lower EER in most cells, and no difference from the autoencoders is significant",
     lambda v, t: v("pfsens.pca_ae.significant") == 0 and v("pfsens.pca_ae.cells") == v("pf01.cmp.cells")),
    ("pf ch10/abstract BIOMEX-DB dysphonia: late fusion worsens nearly as much as voice (by more than 0.8 of it) "
     "and early fusion hardly changes",
     lambda v, t: all(0.8 < v(f"pfbx.dysph.latepron.{s}.rise") / v(f"pfbx.dysph.voice.{s}.rise") < 1
                      and abs(v(f"pfbx.dysph.earlypron.{s}.rise")) < 0.005 for s in ("probes", "test"))),
    ("pf ch9 WORLD: under the per-fold protocol too no EER comparison is significant on either "
     "base, and none moves the EER by 0.03",
     lambda v, t: v("world.pf.eer.sig") == 0 and v("world.pf.eer.bound") < 0.03),
    ("pf ch9: with unseen phrases pronounced EEG is ahead of its late fusion",
     lambda v, t: v("pf01.grid.eegpron.indep.eer") < v("pf01.grid.latepron.indep.eer")),
    ("pf ch9 Q3/ch10: PCA and the autoencoder each have the lower EER in half of the cells",
     lambda v, t: v("pf01.cmp.pca_better_ae") == v("pf01.cmp.ae_better_pca") == v("pf01.cmp.cells") / 2),
    ("pf ch9 Q3: the SNN-AE won few of the comparison's autoencoder choices, none on imagined EEG",
     lambda v, t: 0 < v("pf01.cmp.ae.snn") < v("pf01.cmp.ae.folds") / 4
     and v("pf01.cmp.ae.snn.eegimag") == 0),
    ("pf ch9 Q4: on Coretto unseen phrases cost less than one percentage point of EER on average",
     lambda v, t: 0 < v("pf01.text.mean.unseen") - v("pf01.text.mean.seen") < 0.01),
    ("pf ch9 bx: unlike Coretto, voice with seen phrases ranks ahead of part of the EEG/fusion cells",
     lambda v, t: v("pfbx.voice.first_rank") < v("pfbx.cells") - 1),
    ("ch4 and ch5 BIOMEX-DB: only the fixed configuration has the three differences to the voice (late fusion twice, early fusion once) "
     "and one of the DSNN to the cosine; only the per-fold protocol has those of the text mode, the whisper and the early fusion to the EEG",
     lambda v, t: (v("pfbx.vsfixed.vsvoice.fixedonly"), v("pfbx.vsfixed.ctrl.fixedonly")) == (3, 1)
     and (v("pfbx.vsfixed.text.foldonly"), v("pfbx.vsfixed.dysph.foldonly"), v("pfbx.vsfixed.fusion.foldonly")) == (2, 4, 2)
     and v("pfbx.vsfixed.changed") == 3 + 1 + 2 + 4 + 2
     and all(v(f"bxsig.vsvoice_{m}.dsnn_latepron_{m}_flat_std.pholm") < 0.05 for m in ("dep", "indep"))
     and v("bxsig.vsvoice_indep.dsnn_earlypron_indep_flat_std.pholm") < 0.05 <= v("bxsig.vsvoice_dep.dsnn_earlypron_dep_flat_std.pholm")
     and v("pfbxsiggroup.vsvoice.significant") == 0),
    ("ch4 Phase 00: in every subset of speakers and for every signal, the first place belongs to a handcrafted extractor",
     lambda v, t: all(v(f"p00.{s}.stab.handcrafted_first") == v(f"p00.{s}.stab.n") == v("p00.stability.subsets") for s in S3)),
    ("ch5: none of the four changes of the network and of the score (learning rate of the neurons, tdBN, score normalization, residual "
     "connections) has a significant comparison",
     lambda v, t: v("lrs.pholm.min") >= 0.05 and v("tdbn.significant") == v("snorm.clean.significant") == v("snorm.whisper.significant") == 0
     and v("skip.significant") == v("skip.depth.significant") == 0),
    ("ch3 response time: every candidate was measured: those of Phase 00 and the autoencoders that only the configuration test has",
     lambda v, t: all(v(f"rt.extractors.{r}") == v(f"p00.n.{s}") + v("abl.ae.total") - v("abl.ae.initial") for r, s in (("voice", "voice"), ("eeg", "eegpron")))),
    ("ch3 response time: the networks are the nine sizes of the search table in three versions (T = 16, T = 32 and the twin) and two "
     "deeper ones; eight blocks are more than any size of the search",
     lambda v, t: v("proto.width.n") * v("proto.blocks.n") == 9 and v("rt.networks") == 3 * 9 + 2
     and v("proto.skip.b8") > max(v(f"proto.blocks.{i}") for i in range(1, int(v("proto.blocks.n")) + 1))),
    ("ch4 response time: every attempt is within the limit; in every row the handcrafted extractor is the slowest, and takes "
     "longer than the network and the comparison together",
     lambda v, t: v("rt.toolong") == 0 and v("rt.worst.percent") < 100
     and all(v(f"rt.{b}.{s}.hc") > max(v(f"rt.{b}.{s}.{k}") for k in ("pca", "ann", "snn"))
             and v(f"rt.{b}.{s}.hc") > v(f"rt.{b}.network") + v(f"rt.{b}.comparison")
             for b in ("co", "bx") for s in ("voice", "eegpron", "earlypron", "latepron"))),
    ("ch4 response time: on BIOMEX-DB the early fusion costs more than the late one, because the joined signal is padded to "
     "twice the length of the voice; the longest filter has 46 taps; the voices last 4 s and 1 s",
     lambda v, t: v("rt.bx.earlypron.hc") > v("rt.bx.latepron.hc") and v("rt.bx.padded.early") == 2 * v("rt.bx.padded.voice")
     and v("rt.bx.padded.early") > v("rt.bx.padded.voice") + v("rt.bx.padded.eeg")
     and max(int(w[4:]) for w in load("00_thesis_generate_profiles").WAVELETS if w.startswith("daub")) == 46
     and v("rt.co.samples.voice") == 4 * 44100 and v("rt.bx.samples.voice") == 44100),
    ("ch4 autoencoders: the ANN-AE is ahead of the SNN-AE and the handcrafted extractor ahead of every autoencoder on the three signals",
     lambda v, t: all(v(f"aeq.{s}.gap") > 0 and v(f"aeq.{s}.hc.dpen") < v(f"aeq.{s}.ann.dpen") for s in S3)),
    ("ch4 autoencoders: with two layers, the best other neuron lowers the SNN-AE's distance on the voice and on pronounced EEG and raises it "
     "on imagined EEG, always by less than the spread of the repetitions",
     lambda v, t: v("aeq.voice.gain") > 0 and v("aeq.eegpron.gain") > 0 > v("aeq.eegimag.gain")
     and all(v(f"aeq.{s}.gain.abs") < v(f"aeq.{s}.gain.sd") for s in S3)),
    ("ch4 autoencoders: the best ANN-AE passes the PCA on imagined EEG only, there by less than the spread of its repetitions, one of which "
     "stays above the PCA",
     lambda v, t: v("aeq.eegimag.pcagap") > 0 and all(v(f"aeq.{s}.pcagap") < 0 for s in ("voice", "eegpron"))
     and v("aeq.eegimag.pcagap") < v("aeq.eegimag.ann.sd") and t("aeq.eegimag.ann.label") == "tiny com 6 camadas"
     and v("aeq.depth.ann.eegimag.6.max") > v("aeq.eegimag.pca.dpen")),
    ("ch4 autoencoders: with 8 values in the code layer the ANN-AE has its lowest mean with 6 layers on the three signals, and not in steady "
     "steps on the voice and on pronounced EEG; the latency SNN-AE with 6 layers is worse than with 2 on the three",
     lambda v, t: all(min(range(2, 7), key=lambda k: v(f"aeq.depth.ann.{s}.{k}")) == 6 for s in S3)
     and all(v(f"aeq.depth.ann.{s}.3") > v(f"aeq.depth.ann.{s}.2") for s in ("voice", "eegpron"))
     and all(v(f"aeq.depth.snn.{s}.drop") < 0 for s in S3)),
    ("ch4 autoencoders: inside the folds the ANN-AE wins 14 or 15 of the 15 on every signal of both bases, and its best configurations "
     "have 4 to 6 layers",
     lambda v, t: all(v(f"aeq.{b}.{s}.annwins") >= 14 for b, ss in (("co", S3), ("bx", S3[:2])) for s in ss)
     and {int(re.search(r"com (\d) camadas", t(f"aeq.{b}.{s}.ann.label"))[1]) for b, ss in (("co", S3), ("bx", S3[:2])) for s in ss} == {4, 5, 6}),
    ("ch4 autoencoders: an ANN-AE beats the best handcrafted extractor in all the BIOMEX-DB voice folds and in no other fold, and no PCA does in the others",
     lambda v, t: v("aeq.bx.voice.fold.wins") == v("aeq.folds") and v("aeq.fold.kept") == v("aeq.fold.total") - v("aeq.folds")
     and t("aeq.bx.voice.kinds") == "ann-ae" and v("aeq.bx.voice.layers.min") >= 3 and v("aeq.fold.pcawins.elsewhere") == 0),
    ("ch4 autoencoders: inside the folds too the best SNN-AE of every signal uses the latency code",
     lambda v, t: all("latency" in t(f"aeq.{b}.{s}.snn.label") for b, ss in (("co", S3), ("bx", S3[:2])) for s in ss)),
]


SV = ("co.voice", "co.eegpron", "co.eegimag", "bx.voice", "bx.eegpron")
SV_K = tuple(_PARAMS.get("report.short_vectors.sizes"))
CLAIMS += [
    ("ch4 short vectors: in both simulated cases the score hardly changes from 2 to 3 values and grows from 3 to 32",
     lambda v, t: all(v(f"sv.sim.{c}.{a}.d") < v(f"sv.sim.{c}.{b}.d") for c in ("weaker", "none") for a, b in zip(SV_K[1:], SV_K[2:]))
     and all(abs(v(f"sv.sim.{c}.3.d") - v(f"sv.sim.{c}.2.d")) < 0.02 for c in ("weaker", "none"))),
    ("ch4 short vectors: the higher EER of the two signals shows in the three repetitions, and 16 values err less than 8 in the three on two",
     lambda v, t: v("sv.bx.voice.worse") == v("sv.co.eegimag.worse") == 3 and [s for s in SV if v(f"sv.{s}.sixteen") == 3] == ["co.eegpron", "bx.voice"]),
    ("ch4 extractors by the classifier, ch5: the score and the EER prefer different sizes of PCA on the five signals",
     lambda v, t: all(v(f"sv.{s}.k") != v(f"sv.{s}.keer") for s in SV)),
    ("ch4 short vectors: the simulated EER is lowest with 16 values when every feature helps, and with 3, growing after, when only 3 help",
     lambda v, t: min(SV_K, key=lambda k: v(f"sv.sim.weaker.{k}.eer")) == 16
     and all(v(f"sv.sim.none.{a}.eer") < v(f"sv.sim.none.{b}.eer") for a, b in zip(SV_K[1:], SV_K[2:]))
     and v("sv.sim.none.3.eer") < v("sv.sim.none.2.eer")),
    ("ch4 short vectors: the mean score prefers fewer than 8 values on every signal but the Coretto voice, where it prefers 8",
     lambda v, t: v("sv.co.voice.k") == 8 and all(v(f"sv.{s}.k") < 8 for s in SV[1:])),
    ("ch4 short vectors: with the size the score prefers, the EER is higher than with 8 values on the BIOMEX-DB voice and on imagined EEG by "
     "more than 0.05, and within 0.013 of it on the two pronounced EEGs, lower on Coretto's and higher on BIOMEX-DB's",
     lambda v, t: v("sv.bx.voice.rise") > 0.05 and v("sv.co.eegimag.rise") > 0.05
     and -0.013 < v("sv.co.eegpron.rise") < 0 < v("sv.bx.eegpron.rise") < 0.013),
    ("ch4 short vectors: among 8, 16 and 32 values the score takes 8 in every fold, while 16 has the lowest EER on every signal but imagined EEG",
     lambda v, t: all(v(f"sv.{s}.eight") == 15 for s in SV)
     and [min((8, 16, 32), key=lambda k: v(f"sv.{s}.{k}.eer")) for s in SV] == [16, 16, 8, 16, 16]),
    ("ch4 short vectors: with all sizes the autoencoders lose folds to the PCA on three signals and none on the other two; no other family "
     "loses a fold to a small PCA outside the BIOMEX-DB voice",
     lambda v, t: all((v(f"sv.{s}.winsall") < v(f"sv.{s}.wins")) == (s in ("co.eegimag", "bx.voice", "bx.eegpron")) for s in SV)
     and all((v(f"sv.{s}.taken") > 0) == (s == "bx.voice") for s in SV)),
    ("ch4 short vectors: the folds the autoencoder wins against the offered PCA are those of the autoencoder comparison",
     lambda v, t: all(v(f"sv.{s}.wins") == v(f"aeq.{s}.fold.wins.pca") for s in SV)),
]
CLAIMS.append(("The whole authentication network, with all of its weights, fits in 1 MB (ch. 3, the price of an access)",
               lambda v, t: v("memp.net.kb") <= v("memp.large.kb")))


def check_claims(n: Numbers, draft: bool = False) -> None:
    def text(key: str) -> str:
        if key not in n.values:
            fail(f"a claim reads the key {key}, which does not exist")
        return n.values[key][1]

    def value(key: str) -> float:
        return float(text(key))

    broken = [sentence for sentence, holds in CLAIMS if not holds(value, text)]
    if broken:
        listed = "\n  - ".join(broken)
        msg = (f"{len(broken)} statement(s) of the thesis prose no longer hold on these results:"
               f"\n  - {listed}\nRewrite those passages (and their entries in CLAIMS), then re-run.")
        if not draft:
            fail(msg)
        print(f"[text-numbers] DRAFT WARNING: {msg}", file=sys.stderr)
    print(f"[text-numbers] {len(CLAIMS)} prose statements checked against the results")


def _fmt_thousands_tex(x: int) -> str:
    return f"{x:,}".replace(",", r"\,")


def ch3_arch_and_levels(n: Numbers, base_facts_path: pathlib.Path) -> None:
    """Chapter 3 items 1-5 (part-103): early fusion, AE TOML, parameter counts, DTWPT level table."""
    with base_facts_path.open(encoding="utf-8") as fh:
        bf = {r["key"]: r["value"] for r in csv.DictReader(fh)}
    co_v = int(bf["base.coretto.voice.window.samples"])
    co_e = int(bf["base.coretto.eeg.channels"]) * int(bf["base.coretto.eeg.channel.samples"])
    bx_v = int(bf["base.biomex.voice.window.samples"])
    bx_e = int(bf["base.biomex.eeg.channels"]) * int(bf["base.biomex.eeg.channel.samples"])
    co_aud_sr = int(n.values["base.coretto.voice.sample.rate"][1])
    co_eeg_sr = int(n.values["base.coretto.eeg.sample.rate"][1])
    co_subj = int(bf["base.coretto.subjects"])
    # 1. Early fusion totals & ratios
    n.count("ef.coretto.total", co_v + co_e)
    n.num("ef.coretto.ratio", co_e / (co_v + co_e), 3)
    n.count("ef.biomex.total", bx_v + bx_e)
    n.num("ef.biomex.ratio", bx_e / (bx_v + bx_e), 3)
    n.count("ef.rate_ratio", round(co_aud_sr / co_eeg_sr))
    # 2. AE TOML parameters
    ae_in = _PARAMS.get("experiment.autoencoder.input_width")
    n.count("ae.input.width", ae_in)
    n.count("ae.epochs", _PARAMS.get("experiment.autoencoder.epochs"))
    n.count("ae.batch", _PARAMS.get("experiment.autoencoder.batch_size"))
    for sz in ("tiny", "small", "base"):
        h, c = _PARAMS.get(f"experiment.autoencoder.sizes_{sz}")
        n.count(f"ae.sizes.{sz}.h", h)
        n.count(f"ae.sizes.{sz}.c", c)
    # 3. Parameter counts (computed from TOML + LifBPTT.hpp param_ptrs_)
    lif_src = (HERE.parents[2] / "include/layers/spiking/LifBPTT.hpp").read_text(encoding="utf-8")
    m_lif = re.search(r"std::array<Tensor\*,\s*(\d+)>\s*param_ptrs_", lif_src)
    if not m_lif:
        fail("LifBPTT.hpp: param_ptrs_ array size not found")
    n_lif = int(m_lif.group(1))
    for sz in ("tiny", "small", "base"):
        h, c = _PARAMS.get(f"experiment.autoencoder.sizes_{sz}")
        ann_p = (ae_in + 1) * h + (h + 1) * c + (c + 1) * h + (h + 1) * ae_in
        snn_p = ann_p + 2 * n_lif
        n.text(f"ae.params.ann.{sz}", _fmt_thousands_tex(ann_p))
        n.text(f"ae.params.snn.{sz}", _fmt_thousands_tex(snn_p))
    d_v = int(n.values["proto.d.voice"][1])
    widths = _PARAMS.get("experiment.selection.hidden_widths")
    blocks = _PARAMS.get("experiment.selection.residual_blocks")
    h_min, h_max = min(widths), max(widths)
    b_min, b_max = min(blocks), max(blocks)
    h_fix, b_fix = (int(n.values[f"proto.fixed.{k}"][1]) for k in ("width", "blocks"))
    def _cls_ann(h: int, b: int) -> int:
        return (d_v + 1) * h + b * (h + 1) * h + (h + 1) * co_subj
    for tag, h, b in (("min", h_min, b_min), ("max", h_max, b_max), ("fixed", h_fix, b_fix)):
        ap = _cls_ann(h, b)
        dp = ap + n_lif * (b + 1)
        tp = dp + 2 * h * (b + 1)
        n.text(f"cls.params.ann.{tag}", _fmt_thousands_tex(ap))
        n.text(f"cls.params.dsnn.{tag}", _fmt_thousands_tex(dp))
        n.text(f"cls.params.tdbn.{tag}", _fmt_thousands_tex(tp))
    n.count("cls.lif.params_per_layer", n_lif)
    # 5. DTWPT level table (L1..L6) from Nyquist rates and descriptor count
    n_desc = len(_PARAMS.get("experiment.dtwpt.descriptors"))
    v_nyq, e_nyq = co_aud_sr / 2.0, co_eeg_sr / 2.0
    n.num("dtwpt.voice.nyquist", v_nyq, 0)
    n.num("dtwpt.eeg.nyquist", e_nyq, 0)
    for lv in range(1, 7):
        bands = 1 << lv
        vw = v_nyq / bands
        ew = e_nyq / bands
        n.count(f"lvltab.{lv}.bands", bands)
        if vw.is_integer():
            n.num(f"lvltab.{lv}.voice_hz", vw, 0)
        else:
            # 22050 / 8 = 2756.25 is an exact tie; round half-up so the table keeps printing 2756,3.
            from decimal import Decimal, ROUND_HALF_UP
            vw_q = Decimal(str(v_nyq)) / Decimal(bands)
            vw_r = vw_q.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            vw_en = str(vw_r)
            n.put(f"lvltab.{lv}.voice_hz", vw_en.replace(".", "{,}"), vw_en)
        n.num(f"lvltab.{lv}.eeg_hz", ew, 0)
        n.count(f"lvltab.{lv}.values", bands * n_desc)
    # Residue counts for level 4 and level 2 (all bands except the first 0..32/128 Hz band)
    for lv in (2, 4):
        b = 1 << lv
        n.count(f"lvl{lv}.res.bands", b - 1)
        n.count(f"lvl{lv}.res.values", (b - 1) * n_desc)


def ch3_part103b(n: Numbers, base_facts_path: pathlib.Path) -> None:
    """Chapter 3 items 6-10 (part-103b): durations, pow2 exponents, whisper LPC ms & power table, memory bits."""
    with base_facts_path.open(encoding="utf-8") as fh:
        bf = {r["key"]: r["value"] for r in csv.DictReader(fh)}
    co_aud_sr = int(n.values["base.coretto.voice.sample.rate"][1])
    co_eeg_sr = int(n.values["base.coretto.eeg.sample.rate"][1])
    bx_aud_sr = int(bf["base.biomex.voice.sample.rate"])
    bx_eeg_sr = int(bf["base.biomex.eeg.sample.rate"])
    # 6. Signal durations (s) and power-of-2 exponents of padded lengths
    def seconds(base: str, samples: str, rate: int) -> int:
        whole, rest = divmod(int(bf[f"base.{base}.{samples}"]), rate)
        if rest:
            fail(f"base.{base}.{samples} is not a whole number of seconds at {rate} Hz")
        return whole
    n.count("base.coretto.eeg.seconds", seconds("coretto", "eeg.channel.samples", co_eeg_sr))
    n.count("base.biomex.eeg.seconds", seconds("biomex", "eeg.channel.samples", bx_eeg_sr))
    n.count("base.coretto.voice.seconds", seconds("coretto", "voice.window.samples", co_aud_sr))
    n.count("base.biomex.voice.seconds", seconds("biomex", "voice.window.samples", bx_aud_sr))
    for key_p, key_e in (
        ("base.coretto.eeg.padded", "pow2.coretto.eeg.exp"),
        ("base.biomex.eeg.padded", "pow2.biomex.eeg.exp"),
        ("base.coretto.voice.padded", "pow2.coretto.voice.exp"),
        ("base.biomex.voice.padded", "pow2.biomex.voice.exp"),
        ("rt.co.padded.early", "pow2.coretto.early.exp"),
        ("rt.bx.padded.early", "pow2.biomex.early.exp"),
    ):
        val = int(n.values[key_p][1].replace(",", ""))
        if val & (val - 1):
            fail(f"{key_p}={val} is not a power of 2")
        n.count(key_e, val.bit_length() - 1)
    # 9. Whisper LPC frame duration (ms) from VoiceDegradation.cpp & power-preserved table
    vd_src = (HERE.parents[2] / "src/experiments/thesis/lib/src/VoiceDegradation.cpp").read_text(encoding="utf-8")
    m_fr = re.search(r"std::lround\(([0-9.]+)\s*\*\s*sample_rate_hz\s*/\s*2\.0\)\)\s*\*\s*2", vd_src)
    if not m_fr:
        fail("VoiceDegradation.cpp: frame duration factor not found")
    n.count("whisper.lpc.frame_ms", round(float(m_fr.group(1)) * 1000.0))
    wh_levels = [0.0, *_PARAMS.get("experiment.dysphonia.whisper_levels")]
    for i, lv in enumerate(wh_levels):
        n.count(f"whisper.pow.{i}", round(100.0 * (1.0 - lv)))
    # 10. Network word width in bits from memp.word (bytes)
    n.count("memp.word.bits", int(n.values["memp.word"][1]) * 8)


def ch3_part104(n: Numbers, profiles_root: pathlib.Path, results_root: pathlib.Path) -> None:
    """Chapter 3 item 7 (part-104): factors and products of counts from profiles and generator constants."""
    import importlib.util as _ilu
    _gen_spec = _ilu.spec_from_file_location("thesis_gen_profiles_104", HERE / "00_thesis_generate_profiles.py")
    _gen = _ilu.module_from_spec(_gen_spec)
    _gen_spec.loader.exec_module(_gen)

    # Phase 00 combinatorics from actual profile JSONs
    p00_dir = profiles_root / "phase00"
    voice_hc = sorted(p00_dir.glob("p00_hc_*_voice.json"))
    eeg_hc = sorted(p00_dir.glob("p00_hc_*_eegpron.json"))
    scales_v = {json.loads(p.read_text(encoding="utf-8"))["feature_extraction"]["handcrafted"]["scale"] for p in voice_hc}
    scales_e = {json.loads(p.read_text(encoding="utf-8"))["feature_extraction"]["handcrafted"]["scale"] for p in eeg_hc}
    cats_v = {json.loads(p.read_text(encoding="utf-8"))["feature_extraction"]["handcrafted"]["cepstral"] for p in voice_hc}
    cats_e = {json.loads(p.read_text(encoding="utf-8"))["feature_extraction"]["handcrafted"]["cepstral"] for p in eeg_hc}
    if cats_v != cats_e:
        fail(f"phase00 voice categories {cats_v} != eeg categories {cats_e}")
    n_wav = len(_gen.WAVELETS)
    n_sizes = len(_gen.SIZES)
    n_enc = len(_gen.ENCODINGS)
    n_sig = len(_gen.SIGNALS)
    if n_wav * len(scales_v) * len(cats_v) != len(voice_hc):
        fail(f"phase00 voice HC product {n_wav}*{len(scales_v)}*{len(cats_v)} != {len(voice_hc)}")
    if n_wav * len(scales_e) * len(cats_e) != len(eeg_hc):
        fail(f"phase00 eeg HC product {n_wav}*{len(scales_e)}*{len(cats_e)} != {len(eeg_hc)}")
    n.count("p00.n.scales.voice", len(scales_v))
    n.count("p00.n.scales.eeg", len(scales_e))
    n.count("p00.n.categories", len(cats_v))
    n.count("p00.n.ae.sizes", n_sizes)
    n.count("p00.n.ae.encodings", n_enc)
    n.count("p00.n.ae.snn", n_sizes * n_enc)
    n.count("p00.n.signals", n_sig)
    # The subsets the ranking was really repeated on; the text says they are one per speaker left out and one per outer fold.
    with (results_root / "phase00/winner_stability.csv").open(encoding="utf-8") as fh:
        kinds = [k for _, k in {(r["subset"], r["kind"]) for r in csv.DictReader(fh)}]
    if sorted(kinds.count(k) for k in set(kinds)) != sorted(int(n.values[k][1]) for k in ("base.coretto.subjects", "proto.measures")):
        fail(f"winner_stability.csv: {len(kinds)} subsets, not one per speaker plus one per outer fold")
    n.count("p00.stability.subsets", len(kinds))
    for i, k in enumerate(_PARAMS.get("experiment.pca.components"), 1):
        n.count(f"pca.k.{i}", k)

    # Phase 01 fixed grid axes from p01_dsnn_*.json
    p01_grid = sorted((profiles_root / "phase01").glob("p01_dsnn_*.json"))
    p01_sources, p01_text, p01_cv, p01_std = set(), set(), set(), set()
    for p in p01_grid:
        d = json.loads(p.read_text(encoding="utf-8"))
        ds = d["dataset"]
        p01_sources.add((ds["source"], ds["modality"], ds.get("fusion_mode"), ds.get("eeg_condition")))
        p01_cv.add(d["training"]["nested_cv"])
        p01_std.add(d["training"]["standardize_features"])
        tag = d["experiment"]["run_tag"]
        p01_text.add("dep" if "_dep_" in tag else "indep" if "_indep_" in tag else tag)
    if len(p01_sources) != len(_gen.SOURCES):
        fail(f"phase01 sources {len(p01_sources)} != generator SOURCES {len(_gen.SOURCES)}")
    if len(p01_sources) * len(p01_text) * len(p01_cv) * len(p01_std) != len(p01_grid):
        fail("phase01 grid product does not match p01_dsnn_*.json count")
    n.count("p01.n.sources", len(p01_sources))
    n.count("p01.n.text_modes", len(p01_text))
    n.count("p01.n.cv_schemes", len(p01_cv))
    n.count("p01.n.std_modes", len(p01_std))

    # AE depth & neuron ablation factors
    n.count("abl.ae.alt_surrogates", len(_gen._ABLATION_SURROGATES))
    ae_in = _PARAMS.get("experiment.autoencoder.input_width")
    d_min = min(_gen.AE_DEPTHS)
    shapes_sum = 0
    for sz, (_, c) in _gen.SIZES.items():
        d_max = max(d for d in _gen.AE_DEPTHS if c * (1 << (d - 1)) <= ae_in)
        n_sh = d_max - d_min + 1
        shapes_sum += n_sh
        n.count(f"abl.ae.depth.{sz}.max", d_max)
        n.count(f"abl.ae.shapes.{sz}", n_sh)
    if shapes_sum != int(n.values["abl.ae.shapes"][1]):
        fail(f"abl.ae shapes sum {shapes_sum} != {n.values['abl.ae.shapes'][1]}")

    # pfskip residual shortcut grid from pfskip/*.json
    pfskip_files = sorted((profiles_root / "pfskip").glob("*.json"))
    skip_sigs, versions, widths = set(), set(), set()
    for p in pfskip_files:
        profile = json.loads(p.read_text(encoding="utf-8"))
        ds = profile["dataset"]
        versions.add(profile["classifier"]["residual_shortcut"])
        widths.update(profile["selection"]["hidden_widths"])
        skip_sigs.add((ds["source"], ds["modality"], ds.get("eeg_condition")))
    n_skip_opts = int(n.values["abl.skip.options"][1])
    n_skip_nets = int(n.values["proto.depth.nets"][1])
    if len(skip_sigs) * len(p01_text) * n_skip_nets * n_skip_opts != len(pfskip_files):
        fail("pfskip product does not match pfskip/*.json count")
    n.count("skip.n.signals", len(skip_sigs))
    n.count("skip.n.configs", len(pfskip_files))
    n.count("skip.n.versions", len(versions))  # with and without the residual connection
    n.count("proto.skip.width", _only(list(widths), "pfskip width"))


def ch3_part109a(n: Numbers) -> None:
    """Chapter 3 remaining keys (part-109a): AE lr/Welch/block cutoffs, UBM TOML, whisper levels, level sweeps."""
    import importlib.util as _ilu
    _gen_spec = _ilu.spec_from_file_location("thesis_gen_profiles_109", HERE / "00_thesis_generate_profiles.py")
    _gen = _ilu.module_from_spec(_gen_spec)
    _gen_spec.loader.exec_module(_gen)

    # AE learning rate formatted as 10^{k}
    ae_lr = float(_PARAMS.get("experiment.autoencoder.learning_rate"))
    exp = round(math.log10(ae_lr))
    if not math.isclose(10.0 ** exp, ae_lr, rel_tol=1e-9):
        fail(f"experiment.autoencoder.learning_rate={ae_lr} is not an exact power of 10")
    n.put("ae.lr", f"10^{{{exp}}}", f"10^{{{exp}}}")

    ae_in = _PARAMS.get("experiment.autoencoder.input_width")
    n.count("ae.welch.nperseg", 2 * ae_in)
    ae_t = _PARAMS.get("experiment.autoencoder.snn_time_steps")
    n.count("ae.enc.latency.denom", 2 * (ae_t - 1))

    co_aud_sr = int(n.values["base.coretto.voice.sample.rate"][1])
    co_eeg_sr = int(n.values["base.coretto.eeg.sample.rate"][1])
    blk_v = int(n.values["ae.block.voice.samples"][1])
    blk_e = int(n.values["ae.block.eeg.samples"][1])
    n.count("ae.block.voice.cutoff_hz", round(co_aud_sr / (2.0 * blk_v)))
    n.count("ae.block.eeg.cutoff_hz", round(co_eeg_sr / (2.0 * blk_e)))

    # UBM reference TOML parameters
    ubm_frame = int(_PARAMS.get("experiment.gmm_ubm.frame_samples"))
    n.count("ubm.frame_ms", round(1000.0 * ubm_frame / co_aud_sr))
    n.count("ubm.mixtures", int(_PARAMS.get("experiment.gmm_ubm.mixtures")))

    # Whisper level values (0 = clean, then TOML levels)
    wh_levels = [0.0, *_PARAMS.get("experiment.dysphonia.whisper_levels")]
    for i, lv in enumerate(wh_levels):
        s_en = f"{lv:g}"
        n.put(f"whisper.lvl.{i}", s_en.replace(".", "{,}"), s_en)
    n.count("whisper.lvl.1.pct", round(100.0 * wh_levels[1]))

    # Level sweep lists from 00_thesis_generate_profiles.py
    for i, lv in enumerate(_gen.LEVEL_SWEEP, 1):
        n.count(f"lvl.sweep.main.{i}", lv)
    for i, lv in enumerate(_gen.EEG_LEVEL_SWEEP, 1):
        n.count(f"lvl.sweep.eeg.{i}", lv)

    # Search-grid product for residual shortcut lr x wd combinations
    n_lr = len(_PARAMS.get("experiment.selection.learning_rates"))
    n_wd = len(_PARAMS.get("experiment.selection.weight_decays"))
    n.count("proto.lr_wd.combos", n_lr * n_wd)


def ch3_review(n: Numbers) -> None:
    """Numbers of ch. 3 that the first review of the typed numbers had taken for citations: settings and results of ours."""
    # tab:potenciaEeg: each range is made of whole sub-bands of level 4.
    width, nyquist = int(n.values["lvltab.4.eeg_hz"][1]), int(NYQUIST_HZ["eegpron"])
    for a, b in ((0, width), (width, 2 * width), (2 * width, nyquist)):
        if f"eegpow.share.{a}-{b}" not in n.values:
            fail(f"thesis_eeg_band_power.py does not measure {a}-{b} Hz, a range of whole sub-bands of level 4")
    n.count("eegpow.sub2.hi_hz", 2 * width)
    # The EEG resampled to 128 Hz (not tested): half of it is the highest frequency, and every level halves the sub-band.
    resampled = 128
    n.count("eegpow.resampled.fs", resampled)
    n.count("eegpow.resampled.nyq", resampled // 2)
    for level in (2, 3, 4):
        n.count(f"eegpow.resampled.width.{level}", resampled // 2 // 2 ** level)
    dysph = "experiment.dysphonia."
    # The levels of simulated dysphonia (WORLD), as the text lists them: the measured targets, not the requested values.
    rough = _PARAMS.get(dysph + "world_rough_targets")
    for name, values in (("rough.jitter", [j for j, _ in rough]), ("rough.shimmer", sorted({s for _, s in rough})),
                         ("tremor.depth", _PARAMS.get(dysph + "world_tremor_depths_pct")),
                         ("breaks.rate", _PARAMS.get(dysph + "world_break_rates_per_s"))):
        for i, value in enumerate(values, 1):
            n.num(f"world.{name}.{i}", value, 0 if float(value).is_integer() else 1)
    n.num("world.breaks.ms", _PARAMS.get(dysph + "break_ms"), 0)
    n.num("world.tremor.hz", _PARAMS.get(dysph + "tremor_rate_hz"), 0)
    n.num("cal.shimmer.ceiling.round", _float(n, "cal.shimmer.ceiling"), 0)
    calibration = (HERE / "05_thesis_dysphonia_calibration.py").read_text(encoding="utf-8")
    hnr = re.search(r'control_within_1_5dB_hnr": int\(sum\(abs\(r\["hnr_change_db"\]\) <= ([0-9.]+)', calibration)
    if not hnr:
        fail("05_thesis_dysphonia_calibration.py: the limit of the HNR change was not found")
    n.num("cal.hnr.limit.db", float(hnr.group(1)), 1)
    # The figure of simulated dysphonia.
    figure = (HERE.parents[4] / "documentation/00-thesis/monography/images/generate_dysphonia_figure.py").read_text(encoding="utf-8")
    shown = {what: re.search(rule, figure, re.M) for what, rule in (
        ("levels", r"^LEVELS = \(([0-9., ]+)\)"), ("fmax", r"^FMAX = ([0-9.]+)"), ("frame", r"^    frame = int\(([0-9.]+) \* fs\)"))}
    if not all(shown.values()):
        fail(f"generate_dysphonia_figure.py: not found: {[what for what, hit in shown.items() if not hit]}")
    for i, level in enumerate((float(v) for v in shown["levels"].group(1).split(",")), 1):
        n.num(f"dysfig.level.{i}", level, 0 if level.is_integer() else 1)
    n.num("dysfig.fmax.khz", float(shown["fmax"].group(1)) / 1000, 0)
    n.num("dysfig.frame.ms", 1000 * float(shown["frame"].group(1)), 0)
    # The figure of the encodings: in this draw of the poisson encoding, two neighbours come out in the wrong order.
    spec = importlib.util.spec_from_file_location("encoding_figure", HERE.parents[4] / "documentation/00-thesis/monography/images/generate_encoding_figure.py")
    encoding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoding)
    means = encoding.poisson(encoding.VALUES, np.random.default_rng(encoding.SEED)).mean(axis=1)
    swapped = [(i, j) for i in range(len(means)) for j in range(i + 1, len(means)) if means[i] < means[j]]
    if len(swapped) != 1:
        fail(f"generate_encoding_figure.py: {len(swapped)} pairs out of order in the poisson draw, and the caption names one")
    for name, row in zip(("high", "low"), swapped[0]):
        n.num(f"encfig.swap.{name}", float(encoding.VALUES[row]), 2)
    # A frame after the DTWPT: every level halves the coefficients of a sub-band.
    coefs, rest = divmod(int(n.values["frm.frame.samples"][1]), 2 ** int(n.values["frm.level"][1]))
    if rest:
        fail("the frame is not a whole number of coefficients per sub-band")
    n.count("frm.subband.coefs", coefs)
    # Spoken trials per speaker, to the nearest ten: the text says "about".
    per_speaker = int(n.values["base.coretto.trials.pronounced"][1]) / int(n.values["base.coretto.subjects"][1])
    n.count("base.coretto.trials.perspk.tens", int(round(per_speaker, -1)))
    # Widths of an encoder with 4 linear layers and the code size of the networks: each layer before has twice the neurons.
    code = int(n.values["proto.ae.code"][1])
    for i in range(4):
        n.count(f"ae.widths.example.{i + 1}", code * 2 ** (3 - i))


def _float(n: Numbers, key: str) -> float:
    return float(n.values[key][1])


def ch3_part110a(n: Numbers) -> None:
    """Fold speaker counts and decimal lr/wd strings for processoPesquisa1..8 (part-110A)."""
    k = int(n.values["proto.k"][1])
    inner = int(n.values["proto.inner"][1])
    co_n = int(n.values["base.coretto.subjects"][1])
    bx_n = int(n.values["base.biomex.kept"][1])
    # Student's t over the outer folds, and the surrogate shapes tried: the exponential and the others.
    n.count("proto.measures.df", int(n.values["proto.measures"][1]) - 1)
    n.count("abl.surrogates", 1 + len(_PARAMS.get("experiment.autoencoder.ablation_surrogates")))
    # Values of the listings: what each program uses.
    pre_val = float(_PARAMS.get("experiment.dtwpt.pre_emphasis"))
    n.num("cpp.preemphasis", pre_val, 2)
    reference = (HERE.parents[1] / "analysis/thesis_ae_input_reference.py").read_text(encoding="utf-8")
    if f"x[1:] - {pre_val} * x[:-1]" not in reference:
        fail("thesis_ae_input_reference.py does not use the pre-emphasis of thesis_parameters.toml")
    n.num("cal.trim.ms", 1000 * _PARAMS.get("experiment.dysphonia_calibration.trim_s"), 0)
    breaks = len(_PARAMS.get("experiment.dysphonia.world_break_rates_per_s"))
    n.count("world.levels.rough", len(_PARAMS.get("experiment.dysphonia.world_rough_targets")))
    n.count("world.levels.tremor", len(_PARAMS.get("experiment.dysphonia.world_tremor_depths_pct")))
    n.count("world.levels.breaks", breaks)
    n.count("lvl.probe.first", int(n.values["lvl.sweep.main.4"][1]) + 1)
    co_test, r1 = divmod(co_n, k)
    bx_test, r2 = divmod(bx_n, k)
    if r1 or r2:
        fail(f"speaker counts ({co_n}, {bx_n}) are not exact multiples of k={k}")
    if (co_n - co_test) % inner:
        fail(f"Coretto train speakers ({co_n - co_test}) not divisible by inner={inner}")
    for i, lr in enumerate(_PARAMS.get("experiment.selection.learning_rates"), 1):
        s = f"{float(lr):f}".rstrip("0").rstrip(".")
        n.put(f"proto.lr.{i}.dec", s.replace(".", "{,}"), s)
    for i, wd in enumerate(_PARAMS.get("experiment.selection.weight_decays"), 1):
        s = f"{float(wd):f}".rstrip("0").rstrip(".")
        n.put(f"proto.wd.{i}.dec", s.replace(".", "{,}"), s)
    co_aud_sr = int(n.values["base.coretto.voice.sample.rate"][1])
    n.num("base.coretto.voice.sample.rate.khz", co_aud_sr / 1000.0, 1)
    n.num("whisper.lpc.hop_ms", int(n.values["whisper.lpc.frame_ms"][1]) / 2.0, 1)


def check_summary_constants(results: pathlib.Path, toml_path: pathlib.Path) -> None:
    """Stop if a run was made by a program built with other constants: the file changed and the program was not built again.
    The runs made before 2027-01-01 do not carry the constants; for them compiled_parameters.json is the record."""
    import generate_thesis_parameters_hpp as _gen

    wanted = dict(line.split("=", 1) for line in _gen.compiled_constants(toml_path).split("\n"))
    for path in sorted(results.rglob("*_summary.json")):
        text = path.read_text(encoding="utf-8")
        if '"compiled_constants"' not in text:  # cheap test first: there are more than ten thousand summaries
            continue
        got = dict(line.split("=", 1) for line in json.loads(text)["compiled_constants"].split("\n"))
        other = [f"{key}: run={got[key]}, file={wanted[key]}" for key in sorted(got.keys() & wanted.keys()) if got[key] != wanted[key]]
        if other:
            fail(f"{path}: the program of this run was built with other constants ({'; '.join(other)}). "
                 "Build it again and repeat the run.")


def check_compiled_parameters(
    toml_path: pathlib.Path | None = None,
    recorded_path: pathlib.Path | None = None,
) -> None:
    """Stop if a constant compiled into the programs differs from the one the stored results were made with. These values are
    in no profile, so nothing else would notice; a constant that the record does not have stops it too."""
    import generate_thesis_parameters_hpp as _gen
    import thesis_parameters as _tp_mod

    rec_file = recorded_path or (HERE.parents[2] / "results/thesis/compiled_parameters.json")
    if not rec_file.exists():
        fail(f"missing compiled parameter record: {rec_file}")
    recorded = json.loads(rec_file.read_text(encoding="utf-8"))
    current = _tp_mod.current_values(toml_path) if toml_path is not None else _tp_mod.current_values()
    expected = {key for key, _, _ in _gen.SCHEMA} | set(_gen.SHARED_CORE_KEYS)
    if expected != set(recorded):
        fail(f"{rec_file.name} must hold exactly the compiled constants; only on one side: {sorted(expected ^ set(recorded))}. "
             "For a new constant, write the value the stored results were made with.")
    diffs: list[str] = []
    for key in sorted(recorded):
        if key not in current:
            diffs.append(f"  {key}: stored={recorded[key]!r}, current=<MISSING>")
        elif recorded[key] != current[key]:
            diffs.append(f"  {key}: stored={recorded[key]!r}, current={current[key]!r}")
    if diffs:
        fail(
            "compiled parameter(s) differ from results/thesis/compiled_parameters.json; "
            "the experiments must run again before building thesis numbers:\n" + "\n".join(diffs)
        )


def main() -> int:
    import thesis_parameters as _tp_file

    check_compiled_parameters()
    check_summary_constants(HERE.parents[2] / "results/thesis", _tp_file.DEFAULT_TOML)
    ap = argparse.ArgumentParser(description="Write the numbers the thesis prose quotes.")
    for arg in ("--phase00-profiles", "--phase00-results", "--phase01-profiles",
                "--phase01-results", "--biomex-profiles", "--biomex-results",
                "--perfold-profiles", "--perfold-results", "--pfbiomex-profiles",
                "--pfbiomex-results",
                "--ae-input-reference", "--base-facts", "--dysphonia-calibration",
                "--identity-pilot", "--identity-margin", "--world-analysis", "--profiles-manifest",
                "--eeg-band-power", "--level-profiles", "--level-results",
                "--eeg-level-effect", "--snn-lr-ablation", "--tdbn-report", "--surrogates", "--response-time",
                "--prelim-summary", "--prelim-profile", "--prelim-significance",
                "--prelim-overview", "--prelim-config", "--out"):
        ap.add_argument(arg, required=True)
    ap.add_argument("--list", action="store_true", help="also print every key and value")
    ap.add_argument("--draft", action="store_true",
                    help="allow stale decisions, legacy seed_rule and prose statements that no longer hold, warn on stderr, and mark line 1 DRAFT")
    args = ap.parse_args()

    root = pathlib.Path(args.level_results).resolve()
    try:
        require_fresh_derived()  # no number from an outdated table: a draft must not have it either, a command puts it right
    except RuntimeError as e:
        fail(str(e))

    def current_profiles() -> None:
        for name, _, source in RESULTS_LAYOUT:
            if source != "probe":  # the probe keeps its own profiles
                require_current_profiles(sorted((root / name).glob("*_summary.json")))

    # Each check runs even if the one before it failed: a draft has to show everything that is out of date.
    for check in (require_applied,  # no number from a run made with a parameter that its test did not choose
                  lambda: require_current_parameters(results_root=root),  # nor after an edit of the parameter file without new runs
                  current_profiles):  # nor from a run made with another profile than today's
        try:
            check()
        except (DecisionError, RuntimeError) as e:
            if not args.draft:
                fail(str(e))
            print(f"[text-numbers] DRAFT WARNING: {e}", file=sys.stderr)
    n = Numbers()
    phase00(n, pathlib.Path(args.phase00_profiles), pathlib.Path(args.phase00_results))
    phase01(n, pathlib.Path(args.phase01_profiles), pathlib.Path(args.phase01_results))
    significance(n, pathlib.Path(args.phase01_results))
    ae_input(n, pathlib.Path(args.ae_input_reference))
    base_facts(n, pathlib.Path(args.base_facts))
    biomex(n, pathlib.Path(args.biomex_profiles), pathlib.Path(args.biomex_results),
           pathlib.Path(args.phase01_profiles), pathlib.Path(args.phase01_results))
    co_perfold = perfold(n, pathlib.Path(args.perfold_profiles), pathlib.Path(args.perfold_results),
                         pathlib.Path(args.phase01_profiles), pathlib.Path(args.phase01_results))
    significance(n, pathlib.Path(args.perfold_results), sig="pfsig", group_key="pfsiggroup",
                 tag="pf01", splits=(("ctrl", ("ann", "cosine")), ("cmp", ("cmp-ae", "cmp-pca"))),
                 script="10_thesis_perfold_significance.sh")
    pfbiomex(n, pathlib.Path(args.pfbiomex_profiles), pathlib.Path(args.pfbiomex_results), co_perfold)
    pfbiomex_sensitivity(n, pathlib.Path(args.pfbiomex_results))
    pfbiomex_against_fixed(n, pathlib.Path(args.biomex_results), pathlib.Path(args.pfbiomex_results))
    perfold_paired(n, pathlib.Path(args.perfold_results))
    dysphonia_calibration(n, pathlib.Path(args.dysphonia_calibration))
    identity_pilot(n, pathlib.Path(args.identity_pilot))
    identity_margin(n, pathlib.Path(args.identity_margin))
    world_analysis(n, pathlib.Path(args.world_analysis))
    world_perfold(n, pathlib.Path(args.world_analysis))
    manifest_counts(n, pathlib.Path(args.profiles_manifest))
    eeg_band_power(n, pathlib.Path(args.eeg_band_power))
    levels(n, pathlib.Path(args.level_profiles), pathlib.Path(args.level_results),
           pathlib.Path(args.phase00_profiles))
    eeg_level_effect(n, pathlib.Path(args.eeg_level_effect))
    frames(n, pathlib.Path(args.level_profiles), pathlib.Path(args.level_results))
    scale_groups(n)
    results_layout(n, pathlib.Path(args.level_results).resolve())
    snn_lr_ablation(n, pathlib.Path(args.snn_lr_ablation), draft=args.draft)
    tdbn_ablation(n, pathlib.Path(args.tdbn_report))
    protocol(n, pathlib.Path(args.level_profiles), pathlib.Path(args.level_results))
    pool_choice(n, pathlib.Path(args.level_results))
    residual_connection(n, pathlib.Path(args.level_results))
    extractor_fragility(n, pathlib.Path(args.level_results))
    training_time(n, pathlib.Path(args.level_results))
    log_floor(n, pathlib.Path(args.level_results))
    score_normalization(n, pathlib.Path(args.level_results))
    classic_reference(n, pathlib.Path(args.level_results))
    encoder_activity(n, pathlib.Path(args.level_results))
    literature_search_counts(n, pathlib.Path(args.level_results))
    historical_facts(n, pathlib.Path(args.level_results))
    ch3_facts(n, pathlib.Path(args.base_facts))
    ch3_arch_and_levels(n, pathlib.Path(args.base_facts))
    autoencoder_quality(n)
    memory_price(n, pathlib.Path(args.level_results))
    neuron_ablation_design(n, pathlib.Path(args.level_profiles), args.surrogates)
    response_time(n, pathlib.Path(args.response_time))
    ch3_part103b(n, pathlib.Path(args.base_facts))
    ch3_part104(n, pathlib.Path(args.level_profiles), pathlib.Path(args.level_results))
    ch3_part109a(n)
    ch3_part110a(n)
    ch3_review(n)
    prelim(n, pathlib.Path(args.prelim_summary), pathlib.Path(args.prelim_profile),
           pathlib.Path(args.prelim_significance), pathlib.Path(args.prelim_overview),
           pathlib.Path(args.prelim_config))
    short_vectors(n, THESIS_TABLES)
    prelim_window(n, THESIS_TABLES, pathlib.Path(args.prelim_config))
    check_claims(n, draft=args.draft)

    header = ["% GENERATED by software/nn/scripts/pipeline/thesis/thesis_build_text_numbers.py."]
    if args.draft:
        header.insert(0, "% DRAFT — stale decisions, legacy seed_rule or false prose statements permitted; do not publish.")
    lines = header + ["% Do not edit: re-run the script. Read with \\tn{key} (decimal comma) and",
                      "% \\tnen{key} (decimal point); both are defined in chapters/data/visualStyle.tex",
                      "% and refuse a key that is not here."]
    for key in sorted(n.values):
        pt, en = n.values[key]
        lines.append(f"\\expandafter\\def\\csname tn@{key}\\endcsname{{{pt}}}%")
        lines.append(f"\\expandafter\\def\\csname tnen@{key}\\endcsname{{{en}}}%")
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[text-numbers] wrote {len(n.values)} keys -> {args.out}")
    if args.list:
        for key in sorted(n.values):
            print(f"{key} = {n.values[key][1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
