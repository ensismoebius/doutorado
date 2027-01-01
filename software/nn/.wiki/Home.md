# Neural Network Library (nn)

This is a comprehensive C++20 neural network library designed for research and experimentation with spiking neural networks (SNN), LSTM autoencoders, and multimodal learning on EEG and audio data.

## Quick Start

```cpp
// Minimal example: Create and train a simple autoencoder.
// Headers under include/ have no prefix ("models/..."); headers under src/core/
// are included with a "core/" prefix ("core/training/...").
#include "models/autoencoder/AudioWindowAutoencoder.hpp"
#include "core/training/Trainer.hpp"

nn::models::autoencoder::AutoencoderConfig config;
config.input_features = 128;
config.hidden_size = 64;
config.latent_size = 32;
config.depth = 2;

nn::models::autoencoder::AudioWindowAutoencoder model(config);
nn::training::TrainerConfig trainerCfg;
trainerCfg.epochs = 10;
trainerCfg.batch_size = 32;
trainerCfg.learning_rate = 0.001F;

nn::training::Trainer trainer(model, trainerCfg);
auto history = trainer.fit_autoencoder(training_data, validation_data);
```

## Project Overview

The `nn` library is organized into several key components:

- **Core Library** (`src/core/`) - Tensor operations, layers, optimizers
- **Data Loaders** (`include/data_loaders/`, `src/core/data_loaders/`) - EEG, audio, and multimodal datasets
- **Experiments** (`src/experiments/`) - Research experiments with trained models

## New here? Start with the tutorials

These are step-by-step and every command in them has been run as written:

1. **[Getting Started](./Tutorials/Getting-Started.md)** — build the library, run a test, run a
   real experiment. ~20 minutes, mostly waiting on the compiler.
2. **[Adding a Layer](./Tutorials/Adding-a-Layer.md)** — the layer contract, a worked example
   with a gradient check, and the mistakes that catch everyone.
3. **[Reproducing the thesis results](./Tutorials/Reproducing-the-Thesis.md)** — from a clone to
   the thesis numbers: rebuild every table and number from the committed results in one command,
   or run the experiments again (that half quotes the runs of record); every script and file on the way.

Then follow one of these reading paths depending on what you came for:

| I want to… | Read, in order |
|---|---|
| **Understand the research** | [Research Context](./Research-Context.md) → [Imagined Speech and EEG](./Concepts/Plain/Imagined-Speech-and-EEG.md) → [Experiment05](./Experiments/Thesis.md) |
| **Understand spiking networks** | [SNN and Surrogate Gradients (plain)](./Concepts/Plain/SNN-and-Surrogate-Gradients.md) → [Membrane Dynamics](./Concepts/Membrane-Dynamics.md) → [Time-Major Layout](./Concepts/Time-Major-Layout.md) |
| **Work on the framework** | [Getting Started](./Tutorials/Getting-Started.md) → [Architecture](./Architecture.md) → [Tensor](./Core/Tensor.md) → [Layers](./Core/Layers.md) |
| **Find where a change goes** | [How to Change Anything](./Guides/How-To-Change-Anything.md) — task → files → test → docs |
| **Reproduce the thesis** | [Reproducing the thesis results](./Tutorials/Reproducing-the-Thesis.md) |
| **Re-run the experiments** | [Data Bases](./Guides/Data-Bases.md) → [Running Thesis Profiles](./Guides/Running-Thesis-Profiles.md) → [Re-run Runbook](./Guides/Re-run-Runbook.md) |
| **Edit the thesis** | [Thesis Document](./Guides/Thesis-Document.md) |
| **Know why the code is like this** | [Engineering Fixes Log](./Guides/Engineering-Fixes-Log.md) |

> **"Plain" pages exist for most topics.** They explain the same idea without heavy maths and
> are the better starting point. They are linked in the *Plain* column below — you do not have
> to hunt for them.

---

## Table of Contents

### Concepts — the ideas behind the code

| Topic | Technical | Plain language |
|---|---|---|
| Spiking networks & surrogate gradients | [SNN and Surrogate Gradients](./Concepts/SNN-and-Surrogate-Gradients.md) | [plain](./Concepts/Plain/SNN-and-Surrogate-Gradients.md) |
| Straight-Through Estimator (quantization) | [Straight-Through Estimator](./Concepts/Straight-Through-Estimator.md) | — |
| LIF membrane dynamics | [Membrane Dynamics](./Concepts/Membrane-Dynamics.md) | [plain](./Concepts/Plain/Membrane-Dynamics.md) |
| Spike encoding (rate vs latency) | [Spike Encoding](./Concepts/Spike-Encoding.md) | [plain](./Concepts/Plain/Spike-Encoding.md) |
| Spike-rate regularization | [Spike Rate Regularization](./Concepts/Spike-Rate-Regularization.md) | [plain](./Concepts/Plain/Spike-Rate-Regularization.md) |
| tdBN for deep SNNs | [Threshold-Dependent Batch Norm](./Concepts/Threshold-Dependent-Batch-Normalization.md) | — |
| `(T*B, F)` tensor convention | [Time-Major Layout](./Concepts/Time-Major-Layout.md) | [plain](./Concepts/Plain/Time-Major-Layout.md) |
| LSTM and BPTT | [LSTM and BPTT](./Concepts/LSTM-and-BPTT.md) | [plain](./Concepts/Plain/LSTM-and-BPTT.md) |
| Autoencoders | [Autoencoders](./Concepts/Autoencoders.md) | [plain](./Concepts/Plain/Autoencoders.md) |
| Residual blocks / skip connections | [Residual Blocks](./Concepts/Residual-Blocks.md) | [plain](./Concepts/Plain/Residual-Blocks.md) |
| Weight initialisation | [Weight Initialisation](./Concepts/Weight-Initialisation.md) | [plain](./Concepts/Plain/Weight-Initialisation.md) |
| Adam optimiser | [Adam Optimiser](./Concepts/Adam-Optimiser.md) | [plain](./Concepts/Plain/Adam-Optimiser.md) |
| Input normalisation | [Data Normalisation](./Concepts/Data-Normalisation.md) | [plain](./Concepts/Plain/Data-Normalisation.md) |
| Cross-validation (incl. nested) | [K-Fold Cross-Validation](./Concepts/K-Fold-Cross-Validation.md) | [plain](./Concepts/Plain/K-Fold-Cross-Validation.md) |
| LFCC speaker features | [LFCC](./Concepts/LFCC.md) | [plain](./Concepts/Plain/LFCC.md) |
| Imagined speech & EEG biometrics | [Imagined Speech and EEG](./Concepts/Imagined-Speech-and-EEG.md) | [plain](./Concepts/Plain/Imagined-Speech-and-EEG.md) |
| `time_steps` vs `delta_t` | [What time_steps Really Means](./Concepts/Time-Steps.md) | — |
| Multi-objective search (NSGA-II) | [Multi-Objective Optimisation](./Concepts/Multi-Objective-Optimisation.md) | — |

### Core modules — the code itself

| Module | Technical | Plain language |
|---|---|---|
| Tensor (start here) | [Tensor](./Core/Tensor.md) | [plain](./Core/Plain/Tensor.md) |
| Layers | [Layers](./Core/Layers.md) | — |
| Optimizers | [Optimizers](./Core/Optimizers.md) | — |
| Training loop | [Training](./Core/Training.md) | — |
| Models (autoencoders) | [Models](./Core/Models.md) | — |
| Data loaders | [DataLoaders](./Core/DataLoaders.md) | — |
| Initializers | [Initializers](./Core/Initializers.md) | — |
| Paraconsistent features | [Paraconsistent](./Core/Paraconsistent.md) | [plain](./Core/Plain/Paraconsistent.md) |
| Wavelet transforms | [Wavelet](./Core/Wavelet.md) | [plain](./Core/Plain/Wavelet.md) |
| Audio / WAV | [Wave](./Core/Wave.md) | [plain](./Core/Plain/Wave.md) |
| Signal windowing | [Windowing](./Core/Windowing.md) | [plain](./Core/Plain/Windowing.md) |
| Statistics & metrics | [Statistics](./Core/Statistics.md) | [plain](./Core/Plain/Statistics.md) |
| Linear algebra | [LinearAlgebra](./Core/LinearAlgebra.md) | — |
| Serialization | [Saver](./Core/Saver.md) | — |
| Device (CPU) | [Device](./Core/Device.md) | — |
| Logging | [Logging](./Core/Logging.md) | — |

### Experiments

Directories, build targets and classes are named after **what each experiment is**, not a
number. The old numeric names still appear inside stored result files (run tags like
`e05_p00_...`), so this is the mapping:

| Name | Was | What it is |
|---|---|---|
| `meeting01` | 04 | SNN-AE vs its matched ANN control, PCA and the mean (nested LOSO) — the conference paper |
| `thesis` | 05 | **Thesis primary** — biometric authentication via imagined speech |
| `paraconsistentGA` | — | NSGA-II autoencoder architecture search ranked by `d_penalized` (extends thesis phase00) |

Run in order; `thesis` is the primary experiment.

- [Meeting01](./Experiments/Meeting01.md) — what spiking costs an autoencoder (conference paper)
- [Thesis](./Experiments/Thesis.md) — **thesis primary**: biometric authentication
  of dysphonic speakers via imagined speech
  - [Per-fold protocol](./Experiments/Thesis-Per-Fold-Protocol.md) — **the primary result
    since 2026-11-18**: extractor and classifier hyperparameters chosen inside each outer fold,
    on its training speakers only; pre-registered rule, dated amendments, measured costs
  - [Voice degradation proposal](./Experiments/Thesis-Voice-Degradation-Proposal.md) — the WORLD
    dysphonia profiles: decisions, Praat calibration, the pre-registered identity tests, the
    WORLD grid and the floor test, with their results
  - [Profile fingerprints](./Experiments/Thesis-Profile-Fingerprints.md) — old → new
    `config_hash` of the profiles `degradation.profile` changed
- [paraconsistentGA](./Experiments/ParaconsistentGA.md) — NSGA-II search over autoencoder
  architectures, ranked by paraconsistent `d_penalized` under a latency constraint
  ([design spec](./Experiments/ParaconsistentGA-Design.md))

### Research context

- [Research Context](./Research-Context.md) — thesis overview, goals, datasets, pipeline
- [Notebooks](./Notebooks.md) — Python/Jupyter prototyping

### Guides

**Building and testing**
- [Build System](./Guides/Build-System.md) — CMake presets, and the two `ctest` gotchas that
  silently make test commands match nothing
- [Ground-Truth and Smoke Testing](./Guides/Ground-Truth-and-Smoke-Testing.md) — PyTorch/snnTorch parity
- [Test Quality and Determinism](./Guides/Test-Quality-and-Determinism.md)
- [Static Analysis](./Guides/Static-Analysis.md)

**Finding your way**
- [How to Change Anything](./Guides/How-To-Change-Anything.md) — for every kind of change: the
  files to edit, the test that checks it, and what must follow (profiles, results, text, docs)

**Data, experiments and the thesis text**
- [Data Bases](./Guides/Data-Bases.md) — obtaining, converting and verifying the Coretto and
  BIOMEX-DB SQLite files; the verification stamps the thesis quotes
- [Running Thesis Profiles](./Guides/Running-Thesis-Profiles.md) — the thesis runner and the
  full Phase 00 → Phase 01 → BIOMEX-DB → WORLD dysphonia pipeline
- [Thesis Document](./Guides/Thesis-Document.md) — the monograph: structure, generated tables
  and numbers (`\tn`), figures, building the PDF
- [Response Time](./Guides/Response-Time.md) — 2 s per authentication on a Raspberry Pi 3: what is timed, how, and the result
- [Thesis Numbers](./Guides/Thesis-Numbers.md) — the path from a parameter or a result to a number in the PDF, and the two
  checks that refuse typed and outdated numbers
- [Parameter Choices](./Guides/Parameter-Choices.md) — which test decides what, and the check that
  every dependent result ran with the chosen value
- [Re-run Runbook](./Guides/Re-run-Runbook.md) — regenerate every result, in dependency order
- [GridUnesp Deployment](./Guides/GridUnesp-Deployment.md) — running Meeting01's LOSO
  training loop on UNESP's free HPC cluster instead of a local machine; for any other Slurm cluster,
  `scripts/pipeline/cluster/README.md`

**Inspecting results**
- [The Experiment Microscope](./Guides/Experiment-Microscope.md) — the PySide6 inspection GUI
  (`software/experiment_microscope/`) and its `nn_microscope` pybind11 binding: walk any pipeline
  number back to the raw signal

**Performance and debugging**
- [Memory Diagnostics](./Guides/Memory-Diagnostics.md) — leak vs. bounded high-water-mark
- [PGO](./Guides/PGO.md) — profile-guided optimization

**Project history and conventions**
- [Engineering Fixes Log](./Guides/Engineering-Fixes-Log.md) — the D1–D6 decision log
- [Naming Conventions](./Development/Naming-Conventions.md)
- [Dual-Agent Consensus](./Development/Dual-Agent-Consensus.md)

### Demos

Runnable examples per subsystem — see [Demos/Overview](./Demos/Overview.md) for the full list.

**C++:** [FFT](./Demos/fft-demo.md) · [Wavelet](./Demos/wavelet-demo.md) ·
[LFCC](./Demos/lfcc-feature-demo.md) · [ResNet classifier](./Demos/resnet-classifier-demo.md) ·
[SNN speaker](./Demos/snn-speaker-demo.md) ·
[WPT biometrics](./Demos/wpt-voice-biometrics.md) ·
[Autoencoder LeakyReLU](./Demos/autoencoder-leakyrelu.md)

**Python:** [Multimodal EEG+Audio](./Demos/multimodal-eeg-audio.md) ·
[SNN hyperparameter search](./Demos/snn-hyperparam-search.md) ·
[Voice biometrics](./Demos/voice-biometrics-snn-py.md)

**Lecture companion (standalone app):**
[Efficient Neural Networks Lab](./Demos/efficient-nn-lab.md) — 13 interactive demos of BitNet
quantization and SNN mechanics, opened live from the lecture slides

### System architecture

- [Architecture](./Architecture.md) — high-level design and module interactions

## Key Features

1. **Backend Support**: xtensor (CPU) tensor backend, plus a `Device` backend skeleton for adding new ones
2. **Spiking Neural Networks**: Leaky Integrate-and-Fire neurons with surrogate gradients
3. **LSTM Autoencoders**: Sequence-to-sequence learning for time-series
4. **Multimodal Learning**: Combined EEG and audio processing pipeline
5. **Experiment Tracking**: JSON-based results logging with metrics

## Recent Highlights

- New **`nn_microscope`** pybind11 binding (`src/bindings/`, `python-bindings` preset) and the
  **[Experiment Microscope](./Guides/Experiment-Microscope.md)** GUI at
  `software/experiment_microscope/`. The GUI recomputes wavelet / handcrafted-feature /
  paraconsistent intermediates by calling the experiment's own C++ — a live thesis Phase-00
  recompute matches the persisted `*_paraconsistent.csv` to all 8 decimals.
- `meeting01` `save_models` now also writes `NetworkSerializer` `.npz` for the SNN-AE
  encoder/decoder ([Meeting01 → Saved models](./Experiments/Meeting01.md#saved-models-datasetsave_models-true)).
- Pre-GridUnesp SOTA audit of `meeting01` found and fixed three encoding/training bugs:
  `poisson` was max-only normalized (silently zeroing negative post-z-score samples),
  `latency` was a threshold-crossing code rather than canonical TTFS, and the SNN-AE used
  the framework's default `ExponentialSurrogate` instead of ArcTan (snnTorch's default since
  2023). New `ArcTanSurrogate` layer, opt-in via `AutoencoderConfig::surrogate_gradient`
  ([Meeting01 → Encoding and Surrogate-Gradient Fixes](./Experiments/Meeting01.md#encoding-and-surrogate-gradient-fixes-found-fixed-2026-09-21-pre-gridunesp-audit)).

## Requirements

- A C++20 compiler. The `max-performance` preset does not pin one, so CMake takes the system
  default (`c++`/`$CXX`); both GCC and Clang build it, and CI builds on GitHub's `ubuntu-latest`.
- **CMake ≥ 3.28** — `CMakePresets.json` is schema version 8, which older CMake rejects
  (the `cmake_minimum_required(3.10)` in `CMakeLists.txt` is not the real floor), and Ninja.
- System libraries: OpenMP, BLAS/LAPACK/OpenBLAS, Eigen3, pkg-config. **The configure step
  installs missing ones itself** on Ubuntu/Debian (`apt-get`, through `sudo`), Arch
  (`pacman`/`yay`) and macOS (Homebrew) — see `cmake/{Ubuntu,ArchLinux,MacOSX}Dependencies.cmake`.
- Everything else (xtensor, xsimd, GoogleTest, nlohmann/json, CLI11, matio, sqlite, FFTW, …)
  is fetched and built by CMake (`cmake/Vendor*.cmake`); there is nothing to install by hand.
- Python ≥ 3.10 with `scripts/requirements.txt` for the analysis and pipeline scripts.

## Building

```bash
cmake --preset=max-performance
cmake --build --preset=max-performance -j$(nproc)
ctest --test-dir out/build/max-performance --output-on-failure -j4
```

## License

MIT License
