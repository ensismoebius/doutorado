#!/usr/bin/env python3
"""00_thesis_generate_profiles.py — write every thesis profile (Phase 00 and Phase 01).

The profiles are the experiment's configuration, and the grid is large (275 + 142), so they
are generated here and nowhere else. A hand edit to a generated profile is undone by the
next run, and `profiles.manifest` (read by thesis_profile_audit_gtest) lists exactly what
this script wrote, so a profile added by hand fails the audit.

Signals. The voice, and the EEG under two conditions (EegPairing.hpp):
  voice     the 1974 pronounced voice trials
  eegpron   the EEG of the same trial, recorded while speaking aloud
  eegimag   an Imagined EEG trial of the same speaker and stimulus

Phase 00 (paraconsistent ranking, no classifier), per signal:
  handcrafted  23 wavelets x scales (voice: bark, mel, lfcc; EEG: lfcc) x category
               (c1 band energies, c2 cepstral)
  autoencoder  ANN-AE x 3 sizes + SNN-AE x 3 encodings x 3 sizes
  pca          k = 8, 16, 32
  Every profile also scores the speaker subsets (leave-one-speaker-out and the training
  speakers of every Phase 01 fold: k = 5, seed 42, 3 repetitions).

Phase 01 (authentication). Sources: voice, eegpron, eegimag, and the two fusions under each
EEG condition (earlypron, earlyimag, latepron, lateimag). The extractor is the Phase 00
winner, read from winners.json (01_thesis_phase00_rank.py) and written here:
    profile                    winner
    p01_cmp-<family>_<signal>  winners[signal].by_family[family]
    voice / eegpron / eegimag  winners[that signal]
    a fusion, condition c      --fused voice -> winners["voice"]; --fused eeg -> winners[eeg of c]
A fused run extracts both signals through one config, so one winner serves both halves; --fused
states which (no default: it is a design choice; the thesis uses voice). There is no
placeholder: before the ranking, --phase00-only writes Phase 00 alone and removes the Phase 01
and BIOMEX-DB profiles, because a profile with an extractor nobody chose would run and give a
plausible number. (Until 2026-11-13 the profiles shipped a placeholder that
02_thesis_apply_winner.py replaced; regenerating without re-applying silently put the PCA
comparison back at k = 32 while the winner is k = 8.)
  p01_dsnn_*    the grid: 7 sources x text (dep, indep) x CV (flat, nested) x (raw, std)
  p01_ann_*     non-spiking twin (the DSNN's graph, ReLU, same init): 7 sources x text,
                flat, std
  p01_cosine_*  no network (cosine on the standardized features): same cells
  p01_dysph_*   simulated dysphonia: sources that read the voice x scope (probes, test) x
                level (0.25, 0.5, 0.75, 1.0); DSNN, dependent, flat, std
  p01_cmp-<family>_*  the three extractor families through the same classifier (Question 3):
                hc / ae / pca x signals (voice, eegpron, eegimag) x text; DSNN, flat, std,
                100 epochs (the autoencoders' Phase 00 budget, so the AE is the one ranked)

BIOMEX-DB replication (confirmatory, decided 2026-11-13; documentation/00-thesis/monography/
issues.md). The Phase 01 cells the thesis concludes on, rerun ONCE on a second base with the
Coretto Phase 00 winners, chosen before any BIOMEX-DB result exists (the same winners.json and
--fused). BIOMEX-DB has no imagined speech, so only the pronounced sources:
  bx01_<kind>_*   dsnn / ann / cosine x (voice, eegpron, earlypron, latepron) x text; flat, std
  bx01_dysph_*    the simulated dysphonia of p01_dysph_*, on the sources that read the voice
Nothing is selected on BIOMEX-DB: no Phase 00, no nested CV, no raw (unstandardized) runs.

Identity pilot (proposal .wiki/Experiments/Thesis-Voice-Degradation-Proposal.md section 4.3,
run once 2026-11-15 with the user's confirmation). Does WORLD's analysis + resynthesis alone
(degradation.profile resynthesis_control) change the speaker-verification EER? Coretto, the
voice, dependent text, flat CV, standardized; its own results_dir (results/thesis/pilot):
  pil_<kind>_voice_raw              no degradation
  pil_<kind>_voice_control_<scope>  resynthesis_control, scope probes or test
  kind: dsnn (the cell of p01_dysph_*) and cosine (no training: the change of the features alone)

WORLD grid (proposal section 4.5; decided 2026-11-16 after the powered identity test found the
control NOT transparent, so every level is read against the control of its own cell): the cell
of p01_dysph_* with the WORLD profiles, on both bases, each in its own phase directory:
  p01w_<src>_<scope>_<level>    world/    Coretto: voice, early/late x pron/imag (5 sources)
  bx01w_<src>_<scope>_<level>   bxworld/  BIOMEX-DB: voice, earlypron, latepron (3 sources)
  scope probes | test; level control | rough-j05 j1 j2 j4 j7 | tremor-d2 d4 d10 |
  jump-r05 r1 r2 | aphonic-r05 r1 r2 (diplophonia is out: not validated, proposal decision 8)
The rough and tremor requests come from --calibration (calibration.json), never typed here.

Per-fold protocol (.wiki/Experiments/Thesis-Per-Fold-Protocol.md; the primary result from
2026-11-18). The extractor and the classifier's hyperparameters are chosen inside each outer
fold, on its training speakers only; the profiles above stay as the fixed-configuration
comparison and declare selection.enabled false. Each per-fold profile lists the Phase 00 set
of the ranked signal (the voice for a fusion, whatever --fused says) in Phase 00 order, and,
for a network, the grid SELECTION_GRID. It reads no winners. The mirror of every flat,
standardized cell above (nested CV is what the selection replaces; raw stays an ablation):
  perfold/    pf01_<kind>_<src>_<text>, pf01_dysph_<src>_<scope>_l<level>,
              pf01_cmp-<family>_<signal>_<text> (that family's members only; 50 epochs, since
              each autoencoder candidate carries its own 100-epoch training block)
  pfbiomex/   pfbx01_<kind>_<src>_<text>, pfbx01_dysph_<src>_<scope>_l<level>
  pfworld/    pf01w_<src>_<scope>_<level>       pfbxworld/  pfbx01w_<src>_<scope>_<level>

tdBN ablation (decided 2026-12-17: tdBN had been off in every thesis run, and the audit could not
tell from the logs whether that hurt the DSNN). Every per-fold DSNN cell without degradation, on
both bases, in two arms that differ ONLY in training.batch_normalization, run by one deploy so
the pairing is clean (the "none" arm is a re-run of pf01_dsnn_* / pfbx01_dsnn_*, with the
per-layer spike statistics the 2026-11-19 runs did not record):
  pftdbn/     pftd_<arm>_<src>_<text>     Coretto, the 7 sources x dep/indep
              pfbxtd_<arm>_<src>_<text>   BIOMEX-DB, its 4 sources x dep/indep
  arm none | tdbn (threshold-dependent, tdbn_alpha TDBN_ALPHA)

Neuron and embedding ablations (decided 2026-12-24, Thesis-Per-Fold-Protocol.md section 8): the
membrane reset, the surrogate gradient, T and the verification layer had been fixed without a
measurement. Every per-fold network cell without degradation, on both bases, one change per arm;
every arm is scored on the output layer AND the last hidden layer (selection.score_hidden_layer):
  pfneuron/   pfn_<arm>_<src>_<text>      Coretto, the 7 sources x dep/indep
              pfbxn_<arm>_<src>_<text>    BIOMEX-DB, its 4 sources x dep/indep
  arm base | subtract | fastsigmoid | sigmoid | linear | t8 | t32 (NEURON_ARMS, the DSNN)
      | ann | annleaky | anntanh (TWIN_ARMS, the non-spiking twin: ReLU, leaky ReLU, tanh)
  p00neuron/  p00n_<arm>_ae_snn_<encoding>_<size>_<signal>: the reset and the surrogate again, on every
              Phase 00 SNN-AE (AE_NEURON_ARMS); no subtract arm for "direct", which runs one step

  p00depth/   p00d_l<layers>_ae_<ann|snn_encoding>_<size>_<signal>: every autoencoder with 3 to 6 encoder layers
              (AE_DEPTHS) on the whole base; 01_ ranks them with phase00 (decided 2026-12-29)

Autoencoder configurations inside each fold (decided 2026-12-26: a parameter test has to reach the
experiments that use the parameter). The per-fold candidates hold 12 autoencoders: 3 ANN-AEs and 9
SNN-AEs, all with 2 encoder layers and, in the SNN-AE, the initial reset and surrogate. This phase
ranks 81 on each outer fold's training rows, one change at a time from those 12:
  12 initial; 33 SNN-AEs with another reset or surrogate (the arms of p00neuron);
  36 with more encoder layers (AE_DEPTHS), each twice as wide as the next and none wider than the
  256 input values: 3 to 6 layers for 8 features, 3 to 5 for 16, 3 or 4 for 32; decoder mirrored.
The ranking depends on the base, the signal, the repetition and the fold alone, so one profile
per base and signal is enough; it runs the cosine, which trains no network. Where a new
configuration beats the fold's winner, the cells that read that winner are run again:
  pfae/       pfae_<signal>_dep           Coretto: voice, eegpron, eegimag
              pfbxae_<signal>_dep         BIOMEX-DB: voice, eegpron
              pfcl_/pfbxcl_<signal>_dep   the same signals with the handcrafted and PCA candidates of
                                          the main runs, so the choice needs no main run before it
14_thesis_autoencoder_choice.py writes the choice to results/decisions/pfae.json. When that file is there, every
new autoencoder some fold took joins the candidates of that base and signal, after the present ones; the program
then ranks them in each fold and reaches the same choice, because an autoencoder's training does not depend on the
place it has in the list. The cmp-ae profiles, which offer autoencoders only, get the ones of that comparison.

Run from software/nn:
    python3 scripts/pipeline/thesis/00_thesis_generate_profiles.py \
        --winners results/thesis/phase00/winners.json --fused voice \
        --calibration results/thesis/dysphonia_calibration/calibration.json
    python3 scripts/pipeline/thesis/00_thesis_generate_profiles.py --phase00-only   # before ranking
then regenerate the smoke mirror (scripts/testing/thesis_make_smoke_profiles.py).
profiles.manifest records the winners file's sha256 and --fused; test_thesis_phase_scripts.py
regenerates the tree from them and refuses any difference from the files on disk.
"""
import argparse
import copy
import functools
import hashlib
import json
import os
import pathlib
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "lib"))
from parameter_decisions import DecisionError, cells_of, in_one_line  # noqa: E402
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
NN = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PROFILES = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src", "experiments",
                                         "thesis", "profiles"))

SEED = _PARAMS.get("experiment.seed.main")
REPEATS = _PARAMS.get("experiment.seed.repeats")
FOLD_K = _PARAMS.get("experiment.folds.outer")
EEG_PAIRING_SEED = _PARAMS.get("experiment.seed.eeg_pairing")  # the imagined-EEG draw; the SAME in both phases
DEGRADATION_SEED = _PARAMS.get("experiment.seed.degradation")

WAVELETS = ["haar"] + [f"daub{n}" for n in range(
    _PARAMS.get("experiment.dtwpt.wavelet_daub_min"),
    _PARAMS.get("experiment.dtwpt.wavelet_daub_max") + 1,
    _PARAMS.get("experiment.dtwpt.wavelet_daub_step"),
)]
DESCRIPTORS = list(_PARAMS.get("experiment.dtwpt.descriptors"))
SIZES = {
    "tiny": tuple(_PARAMS.get("experiment.autoencoder.sizes_tiny")),
    "small": tuple(_PARAMS.get("experiment.autoencoder.sizes_small")),
    "base": tuple(_PARAMS.get("experiment.autoencoder.sizes_base")),
}
AE_INPUT = _PARAMS.get("experiment.autoencoder.input_width")  # values every autoencoder reads (kAeInputFeatures, ThesisFeatureExtractionInternal.hpp)
AE_DEPTHS = tuple(_PARAMS.get("experiment.autoencoder.depths"))  # encoder layers tried besides the 2 of SIZES (phase pfae), up to a first layer of AE_INPUT
ENCODINGS = list(_PARAMS.get("experiment.autoencoder.encodings"))
PCA_K = list(_PARAMS.get("experiment.pca.components"))
AE_TRAINING = {
    "epochs": _PARAMS.get("experiment.autoencoder.epochs"),
    "learning_rate": _PARAMS.get("experiment.autoencoder.learning_rate"),
    "samples_per_batch": _PARAMS.get("experiment.autoencoder.batch_size"),
    "optimizer_type": _PARAMS.get("experiment.autoencoder.optimizer"),
    "gradient_clip_norm": _PARAMS.get("experiment.autoencoder.gradient_clip_norm"),
}

# The LIF neurons of every network of record; the SNN-AE takes its reset and surrogate from here too.
# NEURON_ARMS changes one of these at a time.
TWIN_ACTIVATION = _PARAMS.get("experiment.ann.activation")  # of every "ann" classifier of record; TWIN_ARMS changes it
DSNN_NEURON = {
    "snn_time_steps": _PARAMS.get("experiment.dsnn.snn_time_steps"),
    "membrane_reset": _PARAMS.get("experiment.dsnn.membrane_reset"),
    "surrogate": _PARAMS.get("experiment.dsnn.surrogate"),
}

SIGNALS = {  # name -> dataset keys
    "voice": {"modality": "voice"},
    "eegpron": {"modality": "eeg", "eeg_condition": "pronounced"},
    "eegimag": {"modality": "eeg", "eeg_condition": "imagined",
                "eeg_pairing_seed": EEG_PAIRING_SEED},
}
SOURCES = dict(SIGNALS)
for mode in ("early", "late"):
    for cond, short in (("pronounced", "pron"), ("imagined", "imag")):
        ds = {"modality": "fused", "fusion_mode": mode, "eeg_condition": cond}
        if cond == "imagined":
            ds["eeg_pairing_seed"] = EEG_PAIRING_SEED
        SOURCES[f"{mode}{short}"] = ds

FAMILIES = ("hc", "ae", "pca")  # winners.json by_family keys (01_thesis_phase00_rank.py)
EEG_SIGNAL = {"pronounced": "eegpron", "imagined": "eegimag"}


# Which base each profile reads (ThesisConfig: dataset.source, declared, never inferred).
# The bases live in one directory (the same one scripts/pipeline/meeting01/ensure_datasets.sh
# fills); "~" is expanded on the machine that runs the profile, so the cluster needs the same
# layout under its own home (gridunesp_deploy.sh creates it).
DATABASES = "~/Documentos/academico/UNESP/doutorado/databases"
BASES = {"coretto2017": f"{DATABASES}/database.sqlite", "biomex2021": f"{DATABASES}/biomex.sqlite"}
BIOMEX_SOURCES = ("voice", "eegpron", "earlypron", "latepron")


def experiment(name):
    return {"run_tag": "e05_" + name, "seed": SEED, "seed_rule": "mixed-v2",
            "repeats": REPEATS, "seed_deterministic": False}


def dataset(source, phase, base="coretto2017"):
    return {"source": base, "root": BASES[base], "results_dir": f"results/thesis/{phase}",
            **SOURCES[source], "max_samples": 0}


# ── Phase 00 ─────────────────────────────────────────────────────────────────────
def handcrafted(wavelet, scale, category, level):
    cepstral = category == "c2"
    return {"strategy": "handcrafted",
            "handcrafted": {"transform": "dtwpt", "scale": scale, "wavelet": wavelet,
                            "cepstral": cepstral,
                            "descriptors": [d for d in DESCRIPTORS
                                            if not (cepstral and d == "energy")],
                            "dtwpt_level": level}}


def autoencoder(model, size, encoding=None, layers=2):
    """layers: linear layers of the encoder, each twice as wide as the next; the decoder mirrors it."""
    latent = SIZES[size][1]
    hidden = [f"linear:{latent * 2 ** i}:leaky" for i in range(layers - 1, 0, -1)]
    ae = {"model": model,
          "encoder_layer_spec": [*hidden, f"linear:{latent}:identity"],
          "decoder_layer_spec": [*reversed(hidden), "linear:output:identity"]}
    if model == "snn-ae":
        ae["encoding"] = encoding
        if encoding != "direct":
            ae["time_steps"] = _PARAMS.get("experiment.autoencoder.snn_time_steps")
            ae["membrane_reset"] = DSNN_NEURON["membrane_reset"]
        ae["surrogate"] = DSNN_NEURON["surrogate"]
        ae["voltage_threshold"] = (_PARAMS.get("experiment.autoencoder.vth_direct")
                                   if encoding == "direct"
                                   else _PARAMS.get("experiment.autoencoder.vth_temporal"))
        ae.update({
            "firing_rate_reg_lambda": _PARAMS.get("experiment.autoencoder.firing_rate_reg_lambda"),
            "firing_rate_min": _PARAMS.get("experiment.autoencoder.firing_rate_min"),
            "firing_rate_max": _PARAMS.get("experiment.autoencoder.firing_rate_max"),
        })
    ae["ae_loss_type"] = "mse"
    return {"strategy": "autoencoder", "autoencoder": ae}


def phase00_extractors(signal):
    scales = ["bark", "mel", "lfcc"] if signal == "voice" else ["lfcc"]
    for w in WAVELETS:
        for s in scales:
            for c in ("c1", "c2"):
                yield f"hc_{w}_{s}_{c}", handcrafted(w, s, c, DTWPT_LEVEL[signal])
    for size in SIZES:
        yield f"ae_ann_{size}", autoencoder("ann-ae", size)
    for enc in ENCODINGS:
        for size in SIZES:
            yield f"ae_snn_{enc}_{size}", autoencoder("snn-ae", size, enc)
    for k in PCA_K:
        yield f"pca_k{k}", {"strategy": "pca", "pca": {"n_components": k}}


def phase00():
    for signal in SIGNALS:
        for ext_name, fe in phase00_extractors(signal):
            name = f"p00_{ext_name}_{signal}"
            prof = {"experiment": experiment(name), "dataset": dataset(signal, "phase00"),
                    "feature_extraction": fe,
                    "paraconsistent": {"enabled": True, "speaker_subsets": True,
                                       "fold_k": FOLD_K, "fold_seed": SEED,
                                       "fold_repeats": REPEATS},
                    "classifier": {"enabled": False}}
            if fe["strategy"] == "autoencoder":
                prof["training"] = dict(AE_TRAINING)
            yield f"phase00/{name}.json", prof


# The DTWPT level sweep (decided 2026-12-01, page-by-page review of ch. 2 §2.1.3.4): level 4 was
# a fixed default, never varied. Every handcrafted Phase 00 configuration is repeated at the
# other LEVEL_SWEEP levels, ranked by the same paraconsistent criterion, so the thesis can say
# why level 4 (or not). Level 4 is in the sweep too: the deploy rebuilds the binary, and a CPU
# change moves the fourth decimal (Reproducing-the-Thesis § 6.8), so the four levels must come
# from one binary; p00l4_* is also a reproduction check of the committed Phase 00 handcrafted run.
LEVEL_SWEEP = tuple(_PARAMS.get("experiment.dtwpt.level_sweep"))
# The EEG improved at every step down (L3 < L4 < L5 < L6 on both conditions, 30/30 subsets;
# array 5350215), so its minimum was not bracketed: levels 1 and 2 for the EEG alone, in a phase
# of their own (p00lvle). Level 3 is repeated there as the bridge: byte-identical to p00lvl's
# p00l3_* means the two deploys' binaries are interchangeable.
EEG_LEVEL_SWEEP = tuple(_PARAMS.get("experiment.dtwpt.eeg_level_sweep"))
# The level every other phase uses, per signal: the minimum of the sweeps above (2026-12-02;
# best configuration's D_pen, haar/lfcc/c1 at every level): voice L4 1.48363 (L3 1.48969, L5
# 1.50627), pronounced EEG L2 1.49205 (L1 1.50303, L3 1.50404), imagined EEG L3 1.46582 (L2
# 1.47130, L4 1.51282). Above L6 no signal improves (probe job 5351390, levels up to the jitter
# limit: voice L11, EEG L8). A BIOMEX-DB EEG source is pronounced and takes eegpron's level; a
# fusion extracts both halves with the voice winner, so with the voice level.
DTWPT_LEVEL = {
    "voice": _PARAMS.get("experiment.dtwpt.level_voice"),
    "eegpron": _PARAMS.get("experiment.dtwpt.level_eegpron"),
    "eegimag": _PARAMS.get("experiment.dtwpt.level_eegimag"),
}


def phase00_levels():
    yield from _level_profiles("p00lvl", LEVEL_SWEEP, SIGNALS)
    yield from _level_profiles("p00lvle", EEG_LEVEL_SWEEP, ("eegpron", "eegimag"))


def _level_profiles(phase, levels, signals):
    for level in levels:
        for signal in signals:
            for ext_name, fe in phase00_extractors(signal):
                if fe["strategy"] != "handcrafted":
                    continue
                w, sc = fe["handcrafted"]["wavelet"], fe["handcrafted"]["scale"]
                cat = "c2" if fe["handcrafted"]["cepstral"] else "c1"
                name = f"p00l{level}_{ext_name}_{signal}"
                yield f"{phase}/{name}.json", {
                    "experiment": experiment(name), "dataset": dataset(signal, phase),
                    "feature_extraction": handcrafted(w, sc, cat, level),
                    "paraconsistent": {"enabled": True, "speaker_subsets": True,
                                       "fold_k": FOLD_K, "fold_seed": SEED,
                                       "fold_repeats": REPEATS},
                    "classifier": {"enabled": False}}


# The frame test (decided 2026-12-07, page-by-page review of ch. 2 p. 34): the extractor always
# read the whole 4 s window as one vector, so no delta coefficient was ever defined, and that
# choice had no recorded reason, while the speaker literature adds the frame-to-frame dynamics
# with deltas (Kinnunen & Li 2010, §3.3). Three arms over every handcrafted VOICE configuration of
# Phase 00, ranked by the same paraconsistent criterion:
#   p00w   "dtwpt"              the whole window (the current extractor): same binary as the other
#                               two arms, and a reproduction check of the committed Phase 00;
#   p00f   "dtwpt_frames"       frames, [mean, std] of the per-frame vectors: the effect of framing;
#   p00fd  "dtwpt_frames_delta" frames + std of delta and delta-delta: the effect of the deltas.
# Voice only: at the EEG's 1024 Hz a 25 ms frame holds 25 samples. FRAME_SAMPLES 1024 = 23.2 ms
# at 44.1 kHz (the usual short-time frame; a power of two, so a frame is not zero-padded);
# HOP_SAMPLES 441 = 10 ms. Jitter and shimmer are read from the whole window, not per frame
# (ThesisConfig.hpp, transform): they compare cycles and need 3 peaks in every band, and no frame
# length guarantees that (2026-12-07: at 1024, F0 < 129 Hz leaves fewer than 3 periods; at 2048
# every Daubechies wavelet still failed on 1-5 ordinary frames of 198 utterances, and job 5356384
# failed on it). Decided with the user the same day: the other descriptors per frame, those two
# per window.
FRAME_ARMS = (("p00w", "dtwpt"), ("p00f", "dtwpt_frames"), ("p00fd", "dtwpt_frames_delta"))
FRAME_SAMPLES = _PARAMS.get("experiment.dtwpt.frame_samples")
HOP_SAMPLES = _PARAMS.get("experiment.dtwpt.hop_samples")


def phase00_frames():
    for prefix, transform in FRAME_ARMS:
        for ext_name, fe in phase00_extractors("voice"):
            if fe["strategy"] != "handcrafted":
                continue
            fe = json.loads(json.dumps(fe))
            fe["handcrafted"]["transform"] = transform
            if transform != "dtwpt":
                fe["handcrafted"]["frame_samples"] = FRAME_SAMPLES
                fe["handcrafted"]["hop_samples"] = HOP_SAMPLES
            name = f"{prefix}_{ext_name}_voice"
            yield f"p00frm/{name}.json", {
                "experiment": experiment(name), "dataset": dataset("voice", "p00frm"),
                "feature_extraction": fe,
                "paraconsistent": {"enabled": True, "speaker_subsets": True,
                                   "fold_k": FOLD_K, "fold_seed": SEED,
                                   "fold_repeats": REPEATS},
                "classifier": {"enabled": False}}


# The SNN-AE half of the reset ablation (module docstring, Neuron and embedding ablations).
_ABLATION_RESETS = tuple(_PARAMS.get("experiment.autoencoder.ablation_resets"))
_ABLATION_SURROGATES = tuple(_PARAMS.get("experiment.autoencoder.ablation_surrogates"))
_SURROGATE_SHORT = {"exponential": "exponential", "fast_sigmoid": "fastsigmoid", "sigmoid": "sigmoid", "piecewise_linear": "linear"}
AE_NEURON_ARMS = {
    "base": {},
    **{r: {"membrane_reset": r} for r in _ABLATION_RESETS},
    **{_SURROGATE_SHORT[s]: {"surrogate": s} for s in _ABLATION_SURROGATES},
}


def snn_ae_arms(signal):
    """(arm, extractor name, feature_extraction) of every SNN-AE configuration, the initial ones first."""
    for arm, change in AE_NEURON_ARMS.items():
        for ext_name, fe in phase00_extractors(signal):
            ae = fe.get("autoencoder", {})
            if ae.get("model") != "snn-ae" or not set(change) <= set(ae):
                continue  # not a spiking autoencoder, or one step: no reset to change
            ae.update(change)
            yield arm, ext_name, fe


def deeper_autoencoders(signal):
    """(layers, extractor name, feature_extraction) of every autoencoder with more encoder layers than the 2 of SIZES."""
    del signal  # the same ones for the three signals
    for layers in AE_DEPTHS:
        sizes = [size for size, (_, latent) in SIZES.items() if latent * 2 ** (layers - 1) <= AE_INPUT]
        for size in sizes:
            yield layers, f"ae_ann_{size}", autoencoder("ann-ae", size, layers=layers)
        for enc in ENCODINGS:
            for size in sizes:
                yield layers, f"ae_snn_{enc}_{size}", autoencoder("snn-ae", size, enc, layers=layers)


def autoencoder_arms(signal):
    """The feature_extraction of every autoencoder phase pfae ranks: the 12 every fold has, in their
    order, then the SNN-AEs with another reset or surrogate, then the deeper autoencoders."""
    yield from (fe for name, fe in phase00_extractors(signal) if name.startswith("ae_"))
    yield from (fe for arm, _, fe in snn_ae_arms(signal) if arm != "base")
    yield from (fe for _, _, fe in deeper_autoencoders(signal))


def phase00_depth():
    for signal in SIGNALS:
        for layers, ext_name, fe in deeper_autoencoders(signal):
            name = f"p00d_l{layers}_{ext_name}_{signal}"
            yield f"p00depth/{name}.json", {
                "experiment": experiment(name), "dataset": dataset(signal, "p00depth"),
                "feature_extraction": fe,
                "paraconsistent": {"enabled": True, "speaker_subsets": True,
                                   "fold_k": FOLD_K, "fold_seed": SEED,
                                   "fold_repeats": REPEATS},
                "classifier": {"enabled": False},
                "training": dict(AE_TRAINING)}


def phase00_neuron():
    for arm in AE_NEURON_ARMS:
        for signal in SIGNALS:
            for ext_name, fe in ((n, fe) for a, n, fe in snn_ae_arms(signal) if a == arm):
                name = f"p00n_{arm}_{ext_name}_{signal}"
                yield f"p00neuron/{name}.json", {
                    "experiment": experiment(name), "dataset": dataset(signal, "p00neuron"),
                    "feature_extraction": fe,
                    "paraconsistent": {"enabled": True, "speaker_subsets": True,
                                       "fold_k": FOLD_K, "fold_seed": SEED,
                                       "fold_repeats": REPEATS},
                    "classifier": {"enabled": False},
                    "training": dict(AE_TRAINING)}


# ── Phase 01 ─────────────────────────────────────────────────────────────────────
def classifier(kind, text, selects=False, residual_shortcut=True):
    c = {"type": kind}
    if kind != "cosine":
        c["residual_shortcut"] = residual_shortcut
    if kind != "cosine" and not selects:  # per-fold: the grid chooses the layer_spec
        c["layer_spec"] = ["linear:128:relu", "residual:2", "linear:N_speakers:identity"]
    c.update({"text_mode": "dependent" if text == "dep" else "independent", "enabled": True})
    return c


def training(kind, nested, std, epochs=None, selects=False):
    """The classifier's training block. selects: the per-fold protocol, whose grid owns the
    learning rate and the weight decay and which has no nested_cv of its own."""
    if epochs is None:
        epochs = _PARAMS.get("experiment.training.epochs_fixed")
    t = {"k_folds": FOLD_K, "standardize_features": std}
    if not selects:
        t["nested_cv"] = nested
    if kind == "cosine":
        return t
    t.update({
        "epochs": epochs,
        "samples_per_batch": _PARAMS.get("experiment.training.batch_size"),
        "optimizer_type": _PARAMS.get("experiment.training.optimizer"),
        "gradient_clip_norm": _PARAMS.get("experiment.training.gradient_clip_norm"),
    })
    if not selects:
        t.update({
            "learning_rate": _PARAMS.get("experiment.training.learning_rate"),
            "weight_decay": _PARAMS.get("experiment.training.weight_decay"),
        })
    if nested:
        t["early_stop_patience"] = _PARAMS.get("experiment.training.early_stop_patience")
    if kind == "dsnn":
        t.update({"firing_rate_reg_lambda": 0.0, "batch_normalization": "none", **DSNN_NEURON})
    if kind == "ann":
        t["activation"] = TWIN_ACTIVATION
    return t


def load_winners(path):
    """winners.json, refused unless it names a winner for every signal and family."""
    with open(path, encoding="utf-8") as f:
        winners = json.load(f)
    for sig in SIGNALS:
        w = winners.get(sig)
        if not isinstance(w, dict) or "feature_extraction" not in w or "by_family" not in w:
            raise SystemExit(f"[generate] {path} has no winner for '{sig}' (or no by_family). "
                             f"Re-run 01_thesis_phase00_rank.py after every Phase 00 profile "
                             f"has results; nothing was written.")
        missing = [fam for fam in FAMILIES if fam not in w["by_family"]]
        if missing:
            raise SystemExit(f"[generate] {path}: '{sig}' has no best {missing} extractor; "
                             f"nothing was written.")
    return winners


def winner_for(winners, fused, source, family=None):
    """The Phase 00 winner a Phase 01 profile reads (the table in the module docstring)."""
    if family is not None:
        return winners[source]["by_family"][family]  # source is a signal here
    ds = SOURCES[source]
    if ds["modality"] != "fused":
        return winners[source]
    if fused not in ("voice", "eeg"):
        raise SystemExit(f"[generate] --fused must be voice or eeg, not {fused!r}")
    return winners["voice" if fused == "voice" else EEG_SIGNAL[ds["eeg_condition"]]]


DEFAULT_EPOCHS = _PARAMS.get("experiment.training.epochs_fixed")


def phase01_profile(name, source, kind, text, nested, std, winner, degradation=None,
                    epochs=DEFAULT_EPOCHS, base="coretto2017", phase="phase01"):
    fe = copy.deepcopy(winner["feature_extraction"])
    if fe["strategy"] == "autoencoder" and (kind == "cosine" or epochs != AE_TRAINING["epochs"]):
        # One training block drives both trainings; running the AE under another budget would
        # evaluate an autoencoder Phase 00 never ranked.
        raise SystemExit(f"[generate] {name}: its winner {winner['label']} is an autoencoder "
                         f"ranked at {AE_TRAINING['epochs']} epochs, but this profile trains "
                         f"{'no network' if kind == 'cosine' else f'{epochs} epochs'}; "
                         f"nothing was written.")
    prof = {"experiment": experiment(name), "dataset": dataset(source, phase, base),
            "feature_extraction": fe,
            "paraconsistent": {"enabled": False},
            "classifier": classifier(kind, text),
            "selection": {"enabled": False}}  # the fixed configuration (Phase 00 winner)
    if SOURCES[source]["modality"] != "eeg":
        prof["degradation"] = degradation or {"enabled": False}
    prof["training"] = training(kind, nested, std, epochs)
    return f"{phase}/{name}.json", prof


def phase01(winners, fused):
    def win(src):
        return winner_for(winners, fused, src)

    for src in SOURCES:
        for text in ("dep", "indep"):
            for cv in ("flat", "nested"):
                for norm in ("raw", "std"):
                    yield phase01_profile(f"p01_dsnn_{src}_{text}_{cv}_{norm}", src, "dsnn",
                                          text, cv == "nested", norm == "std", win(src))
            for kind in ("ann", "cosine"):
                yield phase01_profile(f"p01_{kind}_{src}_{text}_flat_std", src, kind, text,
                                      False, True, win(src))
    for src in SOURCES:
        if SOURCES[src]["modality"] == "eeg":
            continue  # the degradation touches the voice only
        for scope in ("probes", "test"):
            for level in WHISPER_LEVELS:
                deg = {"enabled": True, "profile": "whisper_mix", "level": level, "scope": scope,
                       "seed": DEGRADATION_SEED}
                yield phase01_profile(f"p01_dysph_{src}_{scope}_l{round(level * 100)}", src,
                                      "dsnn", "dep", False, True, win(src), degradation=deg)
    for fam in FAMILIES:
        for sig in SIGNALS:
            for text in ("dep", "indep"):
                yield phase01_profile(f"p01_cmp-{fam}_{sig}_{text}", sig, "dsnn", text, False,
                                      True, winner_for(winners, fused, sig, fam),
                                      epochs=AE_TRAINING["epochs"])


def biomex(winners, fused):
    """The confirmatory replication on BIOMEX-DB (see the module docstring)."""
    kw = {"base": "biomex2021", "phase": "biomex"}

    def win(src):
        return winner_for(winners, fused, src)

    for src in BIOMEX_SOURCES:
        assert SOURCES[src].get("eeg_condition", "pronounced") == "pronounced", src
        for text in ("dep", "indep"):
            for kind in ("dsnn", "ann", "cosine"):
                yield phase01_profile(f"bx01_{kind}_{src}_{text}_flat_std", src, kind, text,
                                      False, True, win(src), **kw)
    for src in BIOMEX_SOURCES:
        if SOURCES[src]["modality"] == "eeg":
            continue
        for scope in ("probes", "test"):
            for level in WHISPER_LEVELS:
                deg = {"enabled": True, "profile": "whisper_mix", "level": level, "scope": scope,
                       "seed": DEGRADATION_SEED}
                yield phase01_profile(f"bx01_dysph_{src}_{scope}_l{round(level * 100)}", src,
                                      "dsnn", "dep", False, True, win(src), degradation=deg,
                                      **kw)


def pilot(winners, fused):
    """The identity pilot (see the module docstring)."""
    kw = {"phase": "pilot"}
    win = winner_for(winners, fused, "voice")
    for kind in ("dsnn", "cosine"):
        yield phase01_profile(f"pil_{kind}_voice_raw", "voice", kind, "dep", False, True, win,
                              **kw)
        for scope in ("probes", "test"):
            deg = {"enabled": True, "profile": "resynthesis_control", "scope": scope,
                   "seed": DEGRADATION_SEED}
            yield phase01_profile(f"pil_{kind}_voice_control_{scope}", "voice", kind, "dep",
                                  False, True, win, degradation=deg, **kw)


# The WORLD grid (proposal section 4.5; decided 2026-11-16): the 14 calibrated levels and the
# control. Rough and tremor levels are MEASURED targets: the request that reaches each comes
# from calibration.json (05_thesis_dysphonia_calibration.py), never typed here. Break rates are
# requested as such (their measured rates are in calibration.json "breaks").
WHISPER_LEVELS = tuple(_PARAMS.get("experiment.dysphonia.whisper_levels"))
WORLD_TARGETS = (
    [(f"rough-j{str(j).replace('.', '')}", "rough", {"jitter_pct": j, "shimmer_db": s})
     for j, s in _PARAMS.get("experiment.dysphonia.world_rough_targets")]
    + [(f"tremor-d{d}", "tremor", {"f0_depth_pct": d})
       for d in _PARAMS.get("experiment.dysphonia.world_tremor_depths_pct")])
WORLD_BREAKS = [(f"{short}-r{str(r).replace('.', '')}", kind, r)
                for kind, short in (("pitch_jump", "jump"), ("aphonic", "aphonic"))
                for r in _PARAMS.get("experiment.dysphonia.world_break_rates_per_s")]
# The same constants 05_thesis_dysphonia_calibration.py calibrated with (TREMOR_RATE_HZ,
# BREAK_MS); test_thesis_phase_scripts.py checks they agree.
TREMOR_RATE_HZ = _PARAMS.get("experiment.dysphonia.tremor_rate_hz")
BREAK_MS = _PARAMS.get("experiment.dysphonia.break_ms")
WORLD_GRIDS = {"world": ("coretto2017", "p01w", ("voice", "earlypron", "earlyimag",
                                                  "latepron", "lateimag")),
               "bxworld": ("biomex2021", "bx01w", ("voice", "earlypron", "latepron"))}


def load_calibration(path):
    """calibration.json, refused unless every WORLD_TARGETS level is in it and reachable."""
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    found = {}
    for name, prof, targets in WORLD_TARGETS:
        hits = [lv for lv in cal["levels"] if lv["profile"] == prof and lv["targets"] == targets]
        bad = [lv for lv in cal.get("unreachable_levels", [])
               if lv["profile"] == prof and lv["targets"] == targets]
        if bad or len(hits) != 1:
            raise SystemExit(f"[generate] {path}: level {name} ({prof} {targets}) is "
                             f"{'unreachable' if bad else f'found {len(hits)} times'} in the "
                             f"calibration; re-run 05_thesis_dysphonia_calibration.py with its "
                             f"LEVELS; nothing was written.")
        req = hits[0]["request"]
        if set(req) != set(targets):
            raise SystemExit(f"[generate] {path}: level {name} has requests for {sorted(req)}, "
                             f"not {sorted(targets)}; nothing was written.")
        found[name] = req
    return found


def world_levels(requests):
    """(level name, degradation keys) for the 14 levels and the control."""
    yield "control", {"profile": "resynthesis_control"}
    for name, prof, _ in WORLD_TARGETS:
        keys = {"profile": prof, **requests[name]}
        if prof == "tremor":
            keys["rate_hz"] = TREMOR_RATE_HZ
        yield name, keys
    for name, kind, rate in WORLD_BREAKS:
        yield name, {"profile": "voice_breaks", "break_kind": kind, "breaks_per_second": rate,
                     "break_ms": BREAK_MS}


def world(winners, fused, requests):
    """The WORLD grid on both bases (see WORLD_GRIDS): every source that reads the voice x
    scope x (control + 14 levels); DSNN, dependent, flat, std, as p01_dysph_*."""
    for phase, (base, prefix, sources) in WORLD_GRIDS.items():
        for src in sources:
            for scope in ("probes", "test"):
                for level, keys in world_levels(requests):
                    deg = {"enabled": True, **keys, "scope": scope, "seed": DEGRADATION_SEED}
                    yield phase01_profile(f"{prefix}_{src}_{scope}_{level}", src, "dsnn", "dep",
                                          False, True, winner_for(winners, fused, src),
                                          degradation=deg, base=base, phase=phase)


# ── Per-fold protocol (.wiki/Experiments/Thesis-Per-Fold-Protocol.md) ─────────────────────
# The hyperparameter grid of section 3 (author's choice 2026-11-18: compact, T fixed). The fixed
# configuration (linear:128, residual:2, lr 1e-3, no decay) is one of its 36 points.
SELECTION_GRID = {
    "inner_k": _PARAMS.get("experiment.selection.inner_k"),
    "hidden_widths": list(_PARAMS.get("experiment.selection.hidden_widths")),
    "residual_blocks": list(_PARAMS.get("experiment.selection.residual_blocks")),
    "learning_rates": list(_PARAMS.get("experiment.selection.learning_rates")),
    "weight_decays": list(_PARAMS.get("experiment.selection.weight_decays")),
}
PER_FOLD_DIRS = ("perfold", "pfbiomex", "pfworld", "pfbxworld", "pftdbn", "pfneuron", "pfae", "pflvl4", "pfext")
# pfneuron: what each DSNN arm changes in DSNN_NEURON.
_ABLATION_T = tuple(_PARAMS.get("experiment.dsnn.ablation_time_steps"))
NEURON_ARMS = {
    **AE_NEURON_ARMS,
    **{f"t{t}": {"snn_time_steps": t} for t in _ABLATION_T},
}
_ANN_SHORT = {"relu": "annrelu", "leaky_relu": "annleaky", "tanh": "anntanh"}
TWIN_ARMS = {
    "ann": {},
    **{_ANN_SHORT[a]: {"activation": a} for a in _PARAMS.get("experiment.ann.ablation_activations")},
}
# alpha = 1: Zheng et al. (AAAI 2021) use 1 for layers in series; their 1/sqrt(2) is for a tdBN
# whose output is summed with a shortcut BEFORE the activation, and the DSNN adds its skip after
# the LIF (spikes + spikes), so no tdBN output is summed with another pre-activation.
TDBN_ALPHA = _PARAMS.get("experiment.dsnn.tdbn_alpha")
PER_FOLD_WORLD_PREFIX = {"p01w": "pf01w", "bx01w": "pfbx01w"}


def ranked_signal(source):
    """The signal a source's candidates are ranked on: its own, or the voice for a fusion
    (the fold's voice winner feeds both parts, as in the fixed grid with --fused voice)."""
    return "voice" if SOURCES[source]["modality"] == "fused" else source


def load_autoencoder_choice(path):
    """{(base, signal, "all" | "ae"): the new autoencoders some fold took}, in the order of autoencoder_arms, from the
    file of 14_thesis_autoencoder_choice.py. "all": every extractor was offered; "ae": autoencoders only. One key more,
    "shortcut": the winners of "all" that are not handcrafted, for phase pfskip."""
    with open(path, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    if not cells:
        raise SystemExit(f"[generate] {path} has no cells: run 14_thesis_autoencoder_choice.py again")
    taken = {}
    for cell, chosen in cells.items():
        base, signal, family, _, _ = cell.split("/")
        taken.setdefault((base, signal, family), set()).add(chosen["extractor"])
    new = {}
    for (base, signal, family), names in taken.items():
        arms = {in_one_line(fe): fe for fe in autoencoder_arms(signal)}
        present = {in_one_line(c["feature_extraction"]) for c in extractor_candidates(signal)}
        unknown = names - set(arms) - present
        if unknown:
            raise SystemExit(f"[generate] {path}, {base}/{signal}/{family}: {sorted(unknown)[0]} is no candidate of the profiles")
        new[base, signal, family] = [fe for name, fe in arms.items() if name in names - present]
        if family == "all":
            # The shortcut test starts from the handcrafted extractors and needs every other winner, so that its networks
            # read the same vector as the networks they compete with (20_thesis_pool_choice.py).
            classic = {in_one_line(c["feature_extraction"]) for c in extractor_candidates(signal, "hc")}
            every = {in_one_line(c["feature_extraction"]): c["feature_extraction"] for c in extractor_candidates(signal)} | arms
            new[base, signal, "shortcut"] = [fe for name, fe in every.items() if name in names - classic]
    return new


def extractor_candidates(signal, family=None, dtwpt_level=None, new=()):
    """The Phase 00 set of `signal`, in Phase 00 order (the order D_pen ties are broken in);
    family keeps only hc / ae / pca, or is "classic" (hc and pca), or is "pfae": every
    autoencoder of autoencoder_arms. An
    autoencoder carries the budget Phase 00 ranked it at. dtwpt_level overrides the handcrafted
    level without mutating the global DTWPT_LEVEL table. new: autoencoders a fold took in phase pfae, offered last."""
    if family == "pfae":
        return [{"feature_extraction": fe, "training": dict(AE_TRAINING)} for fe in autoencoder_arms(signal)]
    out = []
    for ext_name, fe in phase00_extractors(signal):
        if family is not None and not ext_name.startswith(("hc_", "pca_") if family == "classic" else family + "_"):
            continue
        fe = copy.deepcopy(fe)
        if dtwpt_level is not None and fe.get("strategy") == "handcrafted":
            fe["handcrafted"]["dtwpt_level"] = dtwpt_level
        cand = {"feature_extraction": fe}
        if fe["strategy"] == "autoencoder":
            cand["training"] = dict(AE_TRAINING)
        out.append(cand)
    if not out:
        raise SystemExit(f"[generate] no {family} candidate for {signal}")
    return out + [{"feature_extraction": copy.deepcopy(fe), **({"training": dict(AE_TRAINING)} if fe["strategy"] == "autoencoder" else {})}
                  for fe in new]


def per_fold_profile(name, source, kind, text, degradation=None, family=None,
                     base="coretto2017", phase="perfold", tdbn=False,
                     neuron=None, score_hidden=False,
                     residual_shortcut=True, hidden_widths=None, residual_blocks=None,
                     dtwpt_level=None, taken=None):
    """A profile of the per-fold protocol: no extractor and no network hyperparameters of its
    own; the selection block lists what each outer fold chooses among. taken: load_autoencoder_choice()."""
    signal = ranked_signal(source)
    new = (taken or {}).get((base, signal, "shortcut" if phase == "pfskip" else {None: "all", "ae": "ae"}.get(family)), ())
    sel = {"enabled": True, "rank_modality": SOURCES[signal]["modality"],
           "extractor_candidates": extractor_candidates(signal, family, dtwpt_level=dtwpt_level, new=new)}
    if kind != "cosine":
        sel.update(copy.deepcopy(SELECTION_GRID))
        if hidden_widths is not None:
            sel["hidden_widths"] = list(hidden_widths)
        if residual_blocks is not None:
            sel["residual_blocks"] = list(residual_blocks)
        sel["score_hidden_layer"] = score_hidden
    prof = {"experiment": experiment(name), "dataset": dataset(source, phase, base),
            "paraconsistent": {"enabled": False},
            "classifier": classifier(kind, text, selects=True,
                                     residual_shortcut=residual_shortcut),
            "selection": sel}
    if SOURCES[source]["modality"] != "eeg":
        prof["degradation"] = degradation or {"enabled": False}
    prof["training"] = training(kind, False, True, selects=True)
    if tdbn:
        if kind != "dsnn":
            raise SystemExit(f"[generate] {name}: tdBN exists only in the DSNN")
        prof["training"].update({"batch_normalization": "threshold-dependent",
                                 "tdbn_alpha": TDBN_ALPHA})
    if neuron:
        if not set(neuron) <= {"dsnn": set(DSNN_NEURON), "ann": {"activation"}}[kind]:
            raise SystemExit(f"[generate] {name}: {neuron} does not apply to a {kind}")
        prof["training"].update(neuron)
    return f"{phase}/{name}.json", prof


def whisper_levels():
    for scope in ("probes", "test"):
        for level in WHISPER_LEVELS:
            yield (f"{scope}_l{round(level * 100)}",
                   {"enabled": True, "profile": "whisper_mix", "level": level, "scope": scope,
                    "seed": DEGRADATION_SEED})


def per_fold(requests, taken=None):
    """Every per-fold profile, with the autoencoders the folds took in phase pfae (load_autoencoder_choice) offered too."""
    return _per_fold(requests, functools.partial(per_fold_profile, taken=taken))


def _per_fold(requests, per_fold_profile):
    """The per-fold mirror of every flat, standardized cell of the fixed grid (see the module
    docstring); nested CV is replaced by the selection, and raw features stay a fixed-grid
    ablation."""
    voice_sources = [s for s in SOURCES if SOURCES[s]["modality"] != "eeg"]
    for src in SOURCES:
        for text in ("dep", "indep"):
            for kind in ("dsnn", "ann", "cosine"):
                yield per_fold_profile(f"pf01_{kind}_{src}_{text}", src, kind, text)
    for src in voice_sources:
        for tag, deg in whisper_levels():
            yield per_fold_profile(f"pf01_dysph_{src}_{tag}", src, "dsnn", "dep", degradation=deg)
    for fam in FAMILIES:
        for sig in SIGNALS:
            for text in ("dep", "indep"):
                yield per_fold_profile(f"pf01_cmp-{fam}_{sig}_{text}", sig, "dsnn", text,
                                       family=fam)
    kw = {"base": "biomex2021", "phase": "pfbiomex"}
    for src in BIOMEX_SOURCES:
        for text in ("dep", "indep"):
            for kind in ("dsnn", "ann", "cosine"):
                yield per_fold_profile(f"pfbx01_{kind}_{src}_{text}", src, kind, text, **kw)
    for src in BIOMEX_SOURCES:
        if SOURCES[src]["modality"] == "eeg":
            continue
        for tag, deg in whisper_levels():
            yield per_fold_profile(f"pfbx01_dysph_{src}_{tag}", src, "dsnn", "dep",
                                   degradation=deg, **kw)
    for prefix, base, sources in (("pftd", "coretto2017", tuple(SOURCES)),
                                  ("pfbxtd", "biomex2021", BIOMEX_SOURCES)):
        # Only the tdbn arm is generated: the none arm is identical to pfn_base_*/pfbxn_base_*
        # in pfneuron (except selection.score_hidden_layer), saving 352.73 core-hours.
        for arm in ("tdbn",):
            for src in sources:
                for text in ("dep", "indep"):
                    yield per_fold_profile(f"{prefix}_{arm}_{src}_{text}", src, "dsnn", text,
                                           base=base, phase="pftdbn", tdbn=True)
    # Phase pfext (approved 2026-12-31, Part 64): extractor fragility to full whisper (l100)
    # on voice, seen stimuli, initial DSNN (output layer). Coretto clean uses perfold/pf01_cmp-*;
    # BIOMEX-DB AE clean uses pfneuron/pfbxn_base_voice_dep (158 candidates, AE won 15/15 folds);
    # BIOMEX-DB hc and pca clean are trained here.
    l100_degs = {tag: deg for tag, deg in whisper_levels() if tag.endswith("_l100")}
    for fam in ("hc", "pca"):
        yield per_fold_profile(f"pfbxext_cmp-{fam}_voice_dep", "voice", "dsnn", "dep",
                               base="biomex2021", phase="pfext", family=fam)
    for fam in FAMILIES:
        yield per_fold_profile(f"pfext_{fam}_clean", "voice", "dsnn", "dep",
                               phase="pfext", family=fam)
        yield per_fold_profile(f"pfbxext_{fam}_clean", "voice", "dsnn", "dep",
                               base="biomex2021", phase="pfext",
                               family=None if fam == "ae" else fam)
        for tag, deg in l100_degs.items():
            yield per_fold_profile(f"pfext_{fam}_{tag}", "voice", "dsnn", "dep",
                                   phase="pfext", family=fam, degradation=deg)
            yield per_fold_profile(f"pfbxext_{fam}_{tag}", "voice", "dsnn", "dep",
                                   base="biomex2021", phase="pfext",
                                   family=None if fam == "ae" else fam, degradation=deg)
    for prefix, base, sources in (("pfn", "coretto2017", tuple(SOURCES)),
                                  ("pfbxn", "biomex2021", BIOMEX_SOURCES)):
        for arm, change in {**NEURON_ARMS, **TWIN_ARMS}.items():
            for src in sources:
                for text in ("dep", "indep"):
                    yield per_fold_profile(f"{prefix}_{arm}_{src}_{text}", src,
                                           "ann" if arm in TWIN_ARMS else "dsnn", text, base=base,
                                           phase="pfneuron", neuron=change,
                                           score_hidden=True)
    for bx, base, signals in (("", "coretto2017", tuple(SIGNALS)),
                              ("bx", "biomex2021", tuple(s for s in BIOMEX_SOURCES if s in SIGNALS))):
        for prefix, family in ((f"pf{bx}ae", "pfae"), (f"pf{bx}cl", "classic")):
            for sig in signals:
                yield per_fold_profile(f"{prefix}_{sig}_dep", sig, "cosine", "dep", family=family,
                                       base=base, phase="pfae")
    # pfskip: residual shortcut ablation without tdBN (180 profiles = 540 units).
    # It offers the handcrafted extractors, and the others that won a fold in phase pfae (per_fold_profile, "shortcut").
    # Single arm at B=0 (no shortcut: skip and plain are identical); two arms at B in {1,2,4,8}.
    _pfskip_widths = [_PARAMS.get("experiment.selection.pfskip_hidden_width")]
    _pfskip_blocks = tuple(_PARAMS.get("experiment.selection.pfskip_blocks"))
    _pflvl4_level = _PARAMS.get("experiment.selection.pflvl4_dtwpt_level")
    for prefix, base, signals in (("pfskip", "coretto2017", tuple(SIGNALS)),
                                  ("pfbxskip", "biomex2021", tuple(s for s in BIOMEX_SOURCES if s in SIGNALS))):
        for sig in signals:
            for text in ("dep", "indep"):
                for kind in ("dsnn", "ann"):
                    yield per_fold_profile(
                        f"{prefix}_{kind}_{sig}_{text}_b0", sig, kind, text,
                        family="hc", base=base, phase="pfskip",
                        residual_shortcut=True, hidden_widths=_pfskip_widths, residual_blocks=[_pfskip_blocks[0]])
                    for blocks in _pfskip_blocks[1:]:
                        for arm, shortcut in (("skip", True), ("plain", False)):
                            yield per_fold_profile(
                                f"{prefix}_{kind}_{sig}_{text}_b{blocks}_{arm}", sig, kind, text,
                                family="hc", base=base, phase="pfskip",
                                residual_shortcut=shortcut, hidden_widths=_pfskip_widths, residual_blocks=[blocks])
    # pflvl4: 18 per-fold EEG profiles at DTWPT level 4 (for thesis_eeg_level_effect.py).
    for prefix, base, sources in (("pfl4", "coretto2017", ("eegpron", "eegimag")),
                                  ("pfbxl4", "biomex2021", ("eegpron",))):
        for src in sources:
            for text in ("dep", "indep"):
                for kind in ("dsnn", "ann", "cosine"):
                    yield per_fold_profile(f"{prefix}_{kind}_{src}_{text}", src, kind, text,
                                           base=base, phase="pflvl4", dtwpt_level=_pflvl4_level)
    for phase, (base, prefix, sources) in WORLD_GRIDS.items():
        for src in sources:
            for scope in ("probes", "test"):
                for level, keys in world_levels(requests):
                    deg = {"enabled": True, **keys, "scope": scope, "seed": DEGRADATION_SEED}
                    yield per_fold_profile(f"{PER_FOLD_WORLD_PREFIX[prefix]}_{src}_{scope}_{level}",
                                           src, "dsnn", "dep",
                                           degradation=deg, base=base, phase="pf" + phase)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def manifest_winners(path=None):
    """(winners path relative to software/nn, sha256, fused) as profiles.manifest records them,
    or None for a --phase00-only tree."""
    path = path or os.path.join(PROFILES, "profiles.manifest")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# winners: "):
                rel, _, sha, fused = line[len("# winners: "):].split()
                return rel, sha, fused
    return None


def manifest_calibration(path=None):
    """(calibration path relative to software/nn, sha256) as profiles.manifest records them,
    or None for a --phase00-only tree."""
    path = path or os.path.join(PROFILES, "profiles.manifest")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# calibration: "):
                rel, _, sha = line[len("# calibration: "):].split()
                return rel, sha
    return None


def manifest_autoencoder_choice(path=None):
    """(path of the autoencoder choice relative to software/nn, sha256) as profiles.manifest records it, or None when
    the profiles were made before the choice."""
    path = path or os.path.join(PROFILES, "profiles.manifest")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# autoencoder choice: "):
                rel, _, sha = line[len("# autoencoder choice: "):].split()
                return rel, sha
    return None


def remove_others(phases, keep):
    """Remove, from the folders of these phases, every file that is not in keep (paths relative to PROFILES)."""
    for phase in phases:
        for folder, _, files in os.walk(os.path.join(PROFILES, phase), topdown=False):
            for name in files:
                path = os.path.join(folder, name)
                if os.path.relpath(path, PROFILES) not in keep:
                    os.remove(path)
            if not os.listdir(folder):
                os.rmdir(folder)


def write_if_changed(path, text):
    """Write the file only when its content changes; return whether it did. The command centre compares the date of the
    profiles with that of the program installed on the grid: an untouched profile must not ask for a new installation."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--winners", help="winners.json from 01_thesis_phase00_rank.py")
    what.add_argument("--phase00-only", action="store_true",
                      help="Before the ranking: write Phase 00 and remove the Phase 01, "
                           "BIOMEX-DB and pilot profiles.")
    ap.add_argument("--fused", choices=("voice", "eeg"),
                    help="Which signal's winner the fused sources use (required with --winners).")
    ap.add_argument("--calibration",
                    help="calibration.json from 05_thesis_dysphonia_calibration.py: the requests "
                         "of the WORLD grid's levels (required with --winners).")
    ap.add_argument("--decisions-dir", default=os.path.join(NN, "results", "decisions"),
                    help="Directory holding confirmed parameter decision JSONs (default: results/decisions).")
    args = ap.parse_args(argv)
    if args.winners and not (args.fused and args.calibration):
        ap.error("--winners needs --fused voice|eeg (no default: it is a design choice) and "
                 "--calibration results/thesis/dysphonia_calibration/calibration.json")
    if args.phase00_only and (args.fused or args.calibration):
        ap.error("--fused and --calibration apply only with --winners")

    # Build everything before touching the tree: a refusal leaves the profiles as they were.
    rows = list(phase00()) + list(phase00_levels()) + list(phase00_frames())
    rows += list(phase00_neuron()) + list(phase00_depth())
    header = ["# Written by scripts/pipeline/thesis/00_thesis_generate_profiles.py; do not edit."]
    if args.winners:
        winners = load_winners(args.winners)
        requests = load_calibration(args.calibration)
        choice = os.path.join(args.decisions_dir, "pfae.json")
        taken = None
        if os.path.isfile(choice):
            try:
                cells_of(pathlib.Path(choice))
            except DecisionError as e:
                raise SystemExit(f"[generate] {e} Nothing was written.") from None
            taken = load_autoencoder_choice(choice)
        rows += (list(phase01(winners, args.fused)) + list(biomex(winners, args.fused))
                 + list(pilot(winners, args.fused)) + list(world(winners, args.fused, requests))
                 + list(per_fold(requests, taken)))
        rel = os.path.relpath(os.path.abspath(args.winners), NN)
        header.append(f"# winners: {rel} sha256 {sha256(args.winners)} {args.fused}")
        rel = os.path.relpath(os.path.abspath(args.calibration), NN)
        header.append(f"# calibration: {rel} sha256 {sha256(args.calibration)}")
        if taken is not None:
            header.append(f"# autoencoder choice: {os.path.relpath(os.path.abspath(choice), NN)} sha256 {sha256(choice)}")
    else:
        header.append("# phase00 only: no Phase 01 or BIOMEX-DB profile before the winners")
    seen = set()
    for rel, _ in rows:
        if rel in seen:
            raise SystemExit(f"[generate] {rel} would be written twice")
        seen.add(rel)

    remove_others(("phase00", "p00lvl", "p00lvle", "p00frm", "p00neuron", "p00depth", "phase01", "biomex", "pilot",
                   "pfskip", *WORLD_GRIDS, *PER_FOLD_DIRS), seen)
    written = ["debug.json"]  # hand-written, outside the grid
    changed = 0
    for rel, prof in rows:
        changed += write_if_changed(os.path.join(PROFILES, rel), json.dumps(prof, indent=2) + "\n")
        written.append(rel)
    with open(os.path.join(PROFILES, "profiles.manifest"), "w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        for rel in sorted(written):
            f.write(rel + "\n")
    n00 = sum(r.startswith("phase00/") for r in written)
    nlv = sum(r.split("/")[0] in ("p00lvl", "p00lvle") for r in written)
    nfr = sum(r.startswith("p00frm/") for r in written)
    nne = sum(r.startswith("p00neuron/") for r in written)
    nde = sum(r.startswith("p00depth/") for r in written)
    n01 = sum(r.startswith("phase01/") for r in written)
    nbx = sum(r.startswith("biomex/") for r in written)
    npi = sum(r.startswith("pilot/") for r in written)
    nw = {g: sum(r.startswith(f"{g}/") for r in written) for g in WORLD_GRIDS}
    npf = sum(r.split("/")[0] in PER_FOLD_DIRS for r in written)
    print(f"[generate] {n00} Phase 00 + {nlv} level-sweep + {nfr} frame-test + {nne} SNN-AE neuron + "
          f"{nde} deeper autoencoder + {n01} Phase 01 + {nbx} BIOMEX-DB + {npi} pilot + "
          f"{nw['world']} WORLD + {nw['bxworld']} BIOMEX-DB WORLD + {npf} per-fold profiles "
          f"-> {PROFILES} ({changed} new or changed)")


if __name__ == "__main__":
    main()
