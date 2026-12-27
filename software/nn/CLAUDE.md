# nn project — Claude Code rules

## OpenCode delegation (optional)

OpenCode is available through `mcp__opencode__run_task` and runs on free or cheap models,
so it can save money on work that splits cleanly: mechanical multi-file edits, bulk search
or analysis, a second opinion while planning. It is worth it when the piece is sizeable and
the handoff is narrow; for small or tightly coupled work, doing it directly is cheaper,
because a delegated task has to re-read its context and its output still has to be reviewed.

When delegating, prefer models in this order: Gemini / Gemma (code generation and analysis),
MiniMax on OpenCode Zen (reasoning and debate), other free models, paid models last. Review
what OpenCode returns before reporting it. If OpenCode reports a quota or token-limit error,
tell the user. If the `mcp__opencode__*` tools are absent, OpenCode is not running: work
directly and mention it.

---

## Code intelligence MCP

`code_intelligence` (`.code-intelligence/index.sqlite3`) is the default tool for code here,
C++ and Python: `search_text`/`inspect` to locate and read, `impact`/`context_for_task` for
callers, callees and affected tests, `plan`/`task` for validated edits, `diagnose`/`run_tests`
for build and test failures. Its server instructions give the workflow. A heuristic
(name-matched) "0 callers" is not evidence of dead code: a `run` method once matched 0 callers
by name and was called everywhere. Formatting and static analysis of C++ go through the
`analysis-all` target and `clang-format-changed.sh`.

---

## Build & test

Use the presets rather than hand-written cmake flags (they carry the toolchain, ccache and analysis settings):

```bash
# Configure (first time or after CMakeLists change)
cmake --preset=max-performance

# Build a specific target
cmake --build out/build/max-performance --target <target> -j$(nproc)

# Run all tests
ctest --test-dir out/build/max-performance --output-on-failure -j4

# Run one test binary directly (fastest iteration)
./out/build/max-performance/path/to/test_binary --gtest_filter="SuiteName.*"
```

**Named build targets** (all phony, use with `--target`):

| Target | What |
|---|---|
| `core_gtest` | Serialization tests (each core module has its own `*_gtest`; see `src/core/<module>/README.md`) |
| `meeting01` | SNN-vs-LSTM comparative binary — conference paper (was experiment04) |
| `meeting01_lib` | Meeting01 library only |
| `thesis` | **Thesis primary** experiment binary (was experiment05) |
| `thesis_lib` | Thesis library only |
| `thesis_features` | `--config <profile> --out-dir <dir>`: writes the clean (and degraded) feature vectors of a non-AE thesis profile, one CSV row per sample; read by `scripts/pipeline/thesis/07_thesis_identity_margin.py` |
| `paraconsistentGA` | NSGA-II AE architecture search ranked by paraconsistent `d_penalized` under a latency constraint (reuses `thesis_lib`) |
| `paraconsistentGA_lib` | paraconsistentGA library only |
| `paraconsistent_ga_gtest` | NSGA-II + genome + config unit tests (dominance, crowding, d_penalized refs) |
| `thesis_spike_loss_e2e_gtest` | SpikeCount/SpikeTime AE training smoke (encoding<->loss invariant, time-major layout) |
| `thesis_profile_audit_gtest` | Every profile in `profiles/profiles.manifest` parses and validates under the strict config; a profile on disk the manifest does not name fails. The manifest is written by `scripts/pipeline/thesis/00_thesis_generate_profiles.py --winners results/thesis/phase00/winners.json --fused voice --calibration results/thesis/dysphonia_calibration/calibration.json` (its output only: `GeneratedTree` in `test_thesis_phase_scripts.py` refuses any other tree). Profile families and counts: `.wiki/Experiments/Thesis.md` |
| `trainer_gtest` | Trainer/EpochResult/TrainerConfig tests |
| `profile_audit_gtest` | Every profile in `profiles/` parses + validates (directory-wide); fuller hand-maintained checks for `meeting01-loso.json` |
| `nn_progress` | Progress bar library |
| `analysis-cppcheck` | cppcheck static analysis |
| `analysis-clang-tidy` | clang-tidy static analysis |
| `analysis-all` | All static analysis |
| `clean-cache` | Clear ccache |

**Debug build** (for sanitisers or gdb):
```bash
cmake --preset=Clang_20.1.8_x86_64-pc-linux-gnu
cmake --build out/build/Clang_20.1.8_x86_64-pc-linux-gnu --target <target> -j$(nproc)
```

---

## `time_steps` vs `delta_t`

- `time_steps` (int) = HOW MANY steps one sample spans. Splits a `(T*B, F)` tensor:
  `batch_size = rows / time_steps`. Default 0 = unset and raises; assuming 1
  that silently builds a single-step network with no temporal credit assignment.
- `delta_t` (float) = HOW LONG one step lasts. Feeds `beta = exp(-delta_t/(R*C))`.
  Renamed from `time_step` (one letter from `time_steps`), so that name stays retired.

Full explanation: `.wiki/Concepts/Time-Steps.md`.

---

## No fallbacks

If something does not work, raise an exception rather than fall back.

A fallback turns a broken run into a plausible-looking result, which in this project
means a published number that nobody can trace. Concretely, do not:

- substitute a default when a required config value is missing or empty
  (`token.empty() ? "mse" : token` — throw instead);
- treat an unrecognised enum/token as the common case (a trailing
  `else { /* assume mse */ }` — throw on unknown);
- invent a dimension/width when a spec fails to parse (`first_encoder_dim(spec, 64)`);
- return a neutral value (`0.0f`, `{}`, `NaN`) from an accessor that has no real answer
  — constrain the member out of existence instead (`requires requires(...)`);
- downgrade a hard failure into a soft status (scoring a broken extraction as merely
  "infeasible" so a GA run completes normally);
- silently clamp/repair a value the caller explicitly asked for.

Exceptions must name the cause AND the remedy — see
`assert_gradients_were_live()` in `ThesisFeatureExtraction.cpp` for the expected shape.

Genuine *defaults* in a config struct are fine (a documented initial value). What is
banned is recovering from an error by guessing.

**Thesis bases (2026-11-13).** `dataset.source` is required: `coretto2017` (`~/Documentos/academico/UNESP/doutorado/databases/database.sqlite`)
or `biomex2021` (`~/Documentos/academico/UNESP/doutorado/databases/biomex.sqlite`, written by `scripts/data/biomex_to_sqlite.py`; pronounced
digits only, so `eeg_condition imagined` is refused). Sample rates come from the base
(`ThesisDatasetView::voice_sample_rate` / `eeg_sample_rate`, `require_rate`), never from
constants: a hand-built view in a test must set them. BIOMEX-DB is written at the Coretto rates
(44.1 kHz / 1024 Hz, upsampled from 16 kHz / 128 Hz) and `load_paired` refuses any other rate:
the DTWPT sub-bands are fractions of Nyquist, so a feature column is the same Hz on both bases
only at the same rate (`.wiki/Experiments/Thesis.md` §11). The converter applies the Coretto
authors' own EEG filter (FIR LP 372 / HP 1204 at 1024 Hz, after per-channel offset removal) and
the strict rule: a volunteer is kept only with exactly one complete 01G10 and one complete 01G04
EDF under its own name (no per-file exceptions; `biomex_verify.py` re-implements the rule and
must reach the same excluded list). `biomex_verify.py` stamps `<db>.verified`; the deploy refuses
a base without it.

**Thesis / paraconsistentGA config: no defaults at all (2026-11-11).** `ThesisConfig`
holds every value in `thesis::Required<T>` (`Required.hpp`): reading one that was never
declared throws. The parser (`ThesisConfig.cpp`, one applicability table `for_each_field`)
refuses a missing key the run reads, a key it does not read, an unknown key and a wrong
JSON type. `declared_json()` is what the summary records as `config`. Tests build configs
with `tests/ThesisTestConfig.hpp`. The GA embeds the thesis config (`GaConfig::embedding()`):
the genome sets the architecture keys, and the GA validates the fixed ones instead of forcing them.

---

## Language & compiler rules

- **C++20** required. `std::span`, `std::ranges`, concepts, designated initialisers all available.
- Compiler: clang preferred (project ships clang preset). `clang-tidy` must pass.
- `-Wall` is on. `-Wno-sign-compare` suppressed. Fix warnings, do not add more suppressions.
- **No raw `new`/`delete`** — use RAII, smart pointers, value types.
- **No naked xtensor includes** in targets that should remain backend-agnostic. Ensure core modules only depend on the `Tensor` interface, not the `XTensorBackend` implementation directly.

---

## Module / Layer contract

Every layer inherits `Module<Backend>`. Required overrides:

```cpp
template <typename Backend>
struct MyLayer : public Module<Backend> {
    using Tensor = typename Module<Backend>::Tensor;

    // REQUIRED
    auto forward(const Tensor& input, bool requires_grad) -> Tensor override;
    auto backward(const Tensor& grad_output) -> Tensor override;

    // If layer has trainable params — return span of raw pointers to member Tensors
    auto params() -> std::span<nn::Tensor*> override;

    // If layer is stateful (SNN) — clear hidden state for next sequence
    void reset_state() override;

    // If layer should be saveable
    auto state_dict() const -> std::map<std::string, nn::Tensor> override;
    void load_state_dict(const std::map<std::string, nn::Tensor>&) override;
};
```

Rules:
- `forward(requires_grad=true)` **must** be called before `backward()` — caches intermediate state.
- `params()` returns raw pointers to **member** tensors (not temporaries). Store params as struct members, not locals.
- `reset_state()` must clear ALL persistent state (e.g., `v_mem`, `adapt_a`, LSTM hidden/cell).
- Stateful layers (SNN, LSTM): call `reset_state()` between independent sequences/batches.

---

## Tensor shape conventions

| Context | Shape | Notes |
|---|---|---|
| Standard 2D | `(rows, cols)` | rows=batch, cols=features |
| SNN time-major | `(T*B, F)` | T time steps, B batch, F features. Row order: t0 rows, then t1 rows, … |
| `T*B % time_steps == 0` | invariant | violated → `std::invalid_argument` |
| 3D data | `(d1, d2*d3)` | stored as 2D; access via `at(d1, d2, d3)` |

Gradient shape always matches forward input shape.

---

## SNN-specific invariants

1. **Time-major layout**: input to `LifBPTTImpl` and `SpikeTimeLossImpl` is `(T*B, F)`, not `(B, T, F)`.
2. **Loss ↔ encoding must match**:
   - Rate-coded (`poisson`) → `SpikeCountLoss`
   - Latency-coded (`latency`) → `SpikeTimeLoss`
   - Analog (`direct`) → `MSELoss`/`MAELoss`
   - Mixing these reverses gradient direction. **Now enforced** for the AE path by
     `ThesisConfig::validate()` via `autoencoder.ae_loss_type`; it also rejects spike
     losses for `ann-ae`/`lstm-ae` and for `direct`.
   - `SpikeTimeLoss` needs time-major `(T*B, F)` (`row = t*B + b`). `Trainer::create_batch`
     cannot build it (3-D `(B,T,C)` for multi-row samples + per-epoch reshuffle), so the
     thesis AE path pre-interleaves each batch into one `(T*g, D)` sample with
     `row = t*g + b`. `samples_per_batch` is honoured; a partial last group is fine.
3. **Surrogate arg order**: `LifImpl` and `LifBPTTImpl` constructors take `surrogate_grad` **before** `adapt_decay`/`adapt_coupling`. Wrong type passed → compile error.
4. **SNN lr**: biophysical params (R, C, V_th) need ~10× smaller lr than weights. Use `Optimizer::attach_with_scales()` (base-class, virtual — every optimizer honors it). `TrainerConfig::snn_lr_scale = 0.1` sets it; `Trainer` applies it **only to `size()==1` params** (R/C/V_th are always 1×1) — a uniform fill would make it a global lr multiplier instead (`.wiki/Guides/Engineering-Fixes-Log.md` D3).
5. **β = exp(−Δt/(R·C))** clamped: R and C are clamped to `1e-6` in forward and grad is zeroed in clamped region. Never let optimizer drive them negative.
6. **readout_mode**: `LifBPTTImpl` with `readout_mode=true` emits `v_mem` directly — no spike/reset. Backward is purely continuous. Don't mix with spike losses.
7. **Experiment04 SNN architecture modes are INPUT TRANSFORMS, not network architecture changes.** `dense`/`conv1d`/`recurrent` in the profile `snn_architectures` list select how the raw signal is pre-processed before entering the shared autoencoder network. All three modes use the same `linear:64:leaky / linear:32:identity` network. `conv1d` = 3-tap smoothing `{0.25, 0.5, 0.25}`; `recurrent` = stand-alone LIF transform on input; `dense` = pass-through.
8. **Experiment04 SNN builder only parses `linear:width[:activation]` and the bare token `time_mean`.** Entries like `conv1d:64:kernel=3`, `pool1d:4`, `residual` in `encoder_layer_spec`/`decoder_layer_spec` cause `parse_layer_module_spec` to throw at startup. `time_mean` adds a `TimeMeanPool` ((T*B, F) -> (B, F)); every layer after it runs once per sample, so no `LifBPTT` may follow it. meeting01 renders it from `model.snn_time_pool` (results_format 5).

---

## Adding a new layer checklist

1. Header in `include/layers/<category>/MyLayer.hpp`
2. Inherit `Module<Backend>`, implement `forward`, `backward`, `params` (if trainable), `reset_state` (if stateful), `state_dict`/`load_state_dict` (if serialisable)
3. Name the class `MyLayerImpl<Backend>`: `include/layers/Layers.hpp` is generated (gitignored) by `cmake/GenerateLayers.cmake` on every configure — never edit it; a header without a `FooImpl<Backend>` goes in that script's `_exclude_patterns`
4. Add a gtest in `src/core/layers/tests/` (or the nearest `tests/`), named `*_gtest.cpp`, with a numerical gradient check
5. Register it in that `tests/CMakeLists.txt`: `add_executable` + link `google_test` + `gtest_discover_tests(<exe>)` (`core_gtest` is the serialization suite, not a catch-all)
6. Update `.wiki/Core/Layers.md` with new entry
7. Build: `cmake --build out/build/max-performance --target <exe> -j$(nproc)`
8. Test by **suite** name: `ctest --test-dir out/build/max-performance -R '<Suite>' --output-on-failure` (`-R <exe>` silently matches nothing)

---

## Model serialisation

Save/load via `state_dict()` → `NetworkSerializer` or `NnSaver`:

```cpp
// Full model (map<string,Tensor>)
#include "nn/saver/NetworkSerializer.hpp"
NetworkSerializer::save(model.state_dict(), "model.npz");
model.load_state_dict(NetworkSerializer::load("model.npz"));

// Single weight/bias pair (legacy)
#include "nn/saver/NnSaver.hpp"
NnSaver::save("prefix", weights, bias);  // → prefix_weights.npy, prefix_bias.npy
```

---

## Project layout

```
include/          Public headers (backend-agnostic interface)
  layers/
    activations/     ReLU, LeakyReLU, Sigmoid, Tanh
    base/            Module<Backend>
    convolution/     Conv2D, MaxPool2D
    dense/           Linear
    losses/          MSELoss, MAELoss, CrossEntropyLoss, SpikeCountLoss, SpikeTimeLoss
    regularization/  L1/L2 regularizers
    residual/        ResNetBlock
    spiking/         Lif, LifBPTT, ThresholdDependentBatchNorm, PoissonLatentLayer
  optimizers/        Adam, SGD
  statistics/        kfold.hpp (KFold, StratifiedKFold, NestedKFold), metrics
  tensor/            Tensor.hpp, XTensorBackend, DeviceTensorBackend
  data_loaders/       10.1117/ (audio+EEG), datasets, samplers, sources
  saver/             NnSaver, NetworkSerializer
  wave/              WAV I/O
  wavelet/           Wavelet packet decomposition
  paraconsistent/    Da Costa paraconsistent logic (thesis novel contribution)

src/core/            Implementation + tests
  training/          Trainer.hpp, TrainerConfig.hpp, EpochResult.hpp
  statistics/        kfold.cpp, metrics
  models/autoencoder/ BaseAutoencoder + concrete models

src/experiments/
  meeting01/ thesis/ paraconsistentGA/   one binary each, with lib/, tests/, profiles/

results/             Experiment output (JSON, CSV, .npy)
.wiki/               Documentation wiki (keep in sync with code changes)
scripts/             Analysis scripts (Python + bash)
cmake/               Modular CMake includes
```

---

## Test conventions

- Framework: **GoogleTest**. File suffix: `*_gtest.cpp`.
- Place tests in `tests/` sibling to the code under test.
- Use `EXPECT_*` over `ASSERT_*` unless subsequent steps would crash.
- SNN tests: always call `layer.reset_state()` between independent forward passes.
- No mocking of internal state — test through the public API only.

---

## Wiki maintenance

When adding/changing any layer, loss, optimizer, or training feature:
1. Update `.wiki/Core/Layers.md` (or relevant Core/ page)
2. Update `.wiki/References.md` if new citations added
3. Update concept page in `.wiki/Concepts/` if theory changed

---

## Key file index

| What | Where |
|---|---|
| LIF neuron (single-step) | `include/layers/spiking/Lif.hpp` |
| LIF neuron (full BPTT) | `include/layers/spiking/LifBPTT.hpp` |
| tdBN | `include/layers/spiking/ThresholdDependentBatchNorm.hpp` |
| Poisson VAE latent | `include/layers/spiking/PoissonLatentLayer.hpp` |
| Spike count loss + reg | `include/layers/losses/SpikeCountLoss.hpp` |
| First-spike time loss | `include/layers/losses/SpikeTimeLoss.hpp` |
| Adam optimizer | `include/optimizers/Adam.hpp` |
| SGD optimizer | `include/optimizers/SGD.hpp` |
| Module base | `include/layers/base/Module.hpp` |
| Tensor | `include/tensor/Tensor.hpp` |
| KFold / NestedKFold | `include/statistics/kfold.hpp` |
| Trainer | `src/core/training/Trainer.hpp` |
| TrainerConfig | `src/core/training/TrainerConfig.hpp` |
| EpochResult | `src/core/training/EpochResult.hpp` |
| Surrogate gradients | `include/layers/spiking/ExponentialSurrogate.hpp`, `BoxcarSurrogate.hpp` |
| Paraconsistent logic | `include/paraconsistent/` |
| Wiki | `.wiki/` |
| CMake presets | `CMakePresets.json` |
| Exp04 dataset loading | `src/experiments/meeting01/lib/src/Meeting01Dataset.cpp` |
| Exp04 encoding transforms | `src/experiments/meeting01/lib/src/Meeting01Encoding.cpp` |
| Exp04 training loop | `src/experiments/meeting01/lib/src/Meeting01Training.cpp` |
| Exp04 output / CSV / DAT writers | `src/experiments/meeting01/lib/src/Meeting01Output.cpp` |
| Exp04 profile parser | `src/experiments/meeting01/lib/include/Meeting01Config.hpp` |
| Exp04 SNN/LSTM builder | `src/experiments/meeting01/lib/include/Meeting01Training.hpp` |
| Exp04 profile audit tests | `src/experiments/meeting01/tests/profile_audit_gtest.cpp` |
| Exp05 config parser | `src/experiments/thesis/lib/include/ThesisConfig.hpp` |
| Exp05 dataset loader | `src/experiments/thesis/lib/src/ThesisDataset.cpp` |
| Exp05 feature extraction | `src/experiments/thesis/lib/src/ThesisFeatureExtraction.cpp` |
| Exp05 paraconsistent ranking | `src/experiments/thesis/lib/src/ThesisParaconsistent.cpp` |
| Exp05 classifiers | `src/experiments/thesis/lib/src/ThesisClassifiers.cpp` |
| Exp05 output writers | `src/experiments/thesis/lib/src/ThesisOutput.cpp` |
| Exp05 profile audit tests | `src/experiments/thesis/tests/thesis_profile_audit_gtest.cpp` |
| Exp05 per-fold selection (extractor + HP search inside each fold) | `src/experiments/thesis/lib/src/ThesisPerFold.cpp` |
| Exp05 handcrafted feature cache | `src/experiments/thesis/lib/src/FeatureDiskCache.cpp` |
| Finished folds of a stopped per-fold run (a new field of `FoldResult` must be added there too) | `src/experiments/thesis/lib/src/FoldCheckpoint.cpp` |
| Thesis GridUnesp job monitor | `scripts/pipeline/thesis/thesis_grid_watch.sh` (runs `thesis_grid_status.py` on the login node) |
| Paper CSV aggregator | `scripts/pipeline/meeting01/02_meeting01_build_loso_paper_data.py` |
| LOSO run script | `scripts/pipeline/meeting01/01_meeting01_run_loso.sh` |
| Baseline pre-validation (run / report) | `scripts/pipeline/meeting01/00_meeting01_prevalidate_baselines.sh`, `00_meeting01_prevalidation_report.py` |
| Transformer warm-up / pre-norm test (T1) | `scripts/pipeline/meeting01/05_meeting01_t1_transformer.sh`, `05_meeting01_t1_transformer.py` |
| Stopping threshold calibration | `scripts/pipeline/meeting01/06_meeting01_stopping_calibration.py` |
| Design study (PyTorch twin) / budget test | `scripts/pipeline/meeting01/07_meeting01_design_study.{py,sh}`, `08_meeting01_budget_test.{py,sh}` |
| Spike break-even figure (port of the first-layer energy, pinned to the C++) | `scripts/pipeline/meeting01/09_meeting01_energy_breakeven.py`, `first_stage_energy_nj` in `meeting01_results.py` |
| Learning curves + training-set gap (F6, reviewer V004) | `scripts/pipeline/meeting01/10_meeting01_learning_curves.py` (reads the events, which are not in git) |
| Window-length test: profiles / jobs / choice by validation error | `scripts/pipeline/meeting01/11_meeting01_window_*`, `meeting01 --validate-selected <dir>`, `12_meeting01_window_choice.py` |
| Which test decides which parameter, and whether its dependents ran with it (blocks the tables and the thesis numbers) | `scripts/pipeline/parameter_decisions.py`, `.wiki/Guides/Parameter-Choices.md` |
| Autoencoder configuration (surrogate, reset, layers) chosen inside each fold | phase `pfae`, `scripts/pipeline/thesis/14_thesis_autoencoder_choice.py` |
| Autoencoders compared with one another (ch. 4 tables) | `scripts/pipeline/thesis/16_thesis_autoencoder_quality.py` |
| Response time on the Raspberry Pi 3 (limit: 2 s per authentication) | `scripts/pipeline/thesis/15_thesis_response_time.py`, target `thesis_response_time`, `.wiki/Guides/Response-Time.md` |
| Band-limited resampling | `include/utility/Resample.hpp` |

---

## Meeting01 paper pipeline (was Experiment04)

The `article-*.json` profiles and their pipeline (`01_meeting01_run_article_profiles.sh`
+ `02_meeting01_build_lstm_vs_snn_paper_data.py`) were **deleted 2026-09-23**: they never
set `dataset.cv_fold`, so they ran the pooled/shuffled split, letting the same
speaker/recording land in both train and validation — the leakage defect a reviewer
flagged as strong-reject on submission 71. `meeting01-loso.json` (nested leave-one-group-out)
is now the only paper-pipeline profile; there is no non-LOSO fallback (`dataset.cv_fold`
is validated `>= 0` for every profile).

Full chain from profile to compiled PDF:

```bash
# 1. Run the full nested-LOSO grid (multi-day/multi-week — see the profile's own
#    _total_runs_breakdown; EXPERIMENT_CONFIRMED=1 required, expensive-experiment-guard hook)
cd software/nn
EXPERIMENT_CONFIRMED=1 ./scripts/pipeline/meeting01/01_meeting01_run_loso.sh
# writes results/meeting01/meeting01_loso_<dataset>_fold<f>_{comparative_metrics,per_window_errors}.csv
# then runs 03_ (PCA/mean baselines) -> 02_ (paper tables) -> 04_ (recording-level significance)

# 2. Compile paper
cd documentation/07-articlesProduced/meeting01
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

**Paper data contract (results_format 15)**: the paper reads only generated files in its
`data/` (`paper_config.tex` macros, `paper_loso_overview.csv`, `paper_loso_<ds>_pareto.csv`,
`paper_loso_pareto_series.tex`, `paper_loso_snn_overview.tex`, `paper_loso_energy.tex`,
`paper_loso_energy_verdict.tex` (`\energyVerdict`, `\energyVsControl`, `\energySplit`), `paper_loso_energy_bars.tex`,
`paper_loso_significance.tex`,
`paper_loso_findings.tex` (`\sig*`: every quality claim of abstract/Results/conclusion, checked in `04_` `findings()`),
`paper_loso_sensitivity.tex`, `paper_prevalidation.tex`, `paper_prevalidation_config.tex`,
`paper_t1.tex`, `paper_t1_figure.tex`, `paper_design.tex`, `paper_design_shares.tex`, `paper_design_stats.tex`,
`paper_design_figure.tex`, `paper_design_lif_figure.tex`, `paper_budget.tex`, `paper_breakeven.tex`,
`paper_breakeven_figure.tex`, `paper_loso_learning.tex` (`\learn*`), `paper_loso_learning_figure.tex`);
never type a configuration number or a result into `paper.tex` -- not in a sentence either: a number
a sentence states is a macro, and the script that writes it checks the claims around it and refuses
when one fails (`findings()` in `07_`, `04_`, `09_` and `10_`, `energy_split()` in `02_`, `budget_findings()` in `08_`; a bound like "within" rounds UP). Before the run they are
placeholders: `meeting01 --comparative --comparative-config <profile> --print-resolved-config >
cfg.json`, then `02_ --placeholders cfg.json --data-dir <paper>/data`,
`04_ --placeholders cfg.json --out-dir <paper>/data` and
`00_meeting01_prevalidation_report.py --placeholders --profile <prevalidation profile>
--data-dir <paper>/data`. Headline tables exclude the development
fold (`DEVELOPMENT_FOLDS` in `meeting01_results.py`: fold 0 of fsdd and eegmmidb). T is an
SNN-AE GA gene (`ga.snn.time_steps_min/max`). Details:
`.wiki/Experiments/Meeting01.md` § "Ready for the grid run".

**Energy (results_format 8)**: the paper's $E$ is `energy_nj`, memory-aware (Lemaire et al.
2022 Eq. 18 at Horowitz 2014 prices, `Meeting01Energy.hpp`), NOT `arith_energy_nj` (now a
check). Since format 8 a direct-coded input through `dense`/`conv1d`
(`snn_input_repeats_every_step`) has its first layer priced ONCE per window plus the stored
current's n_out writes and T·n_out reads; `energy_nj_as_executed` keeps the T-times count as a
check. Every energy claim is generated with a robustness clause over `ENERGY_CHECKS`
(`meeting01_results.py`: one SRAM size 8 KB / 32 KB / 1 MB, arithmetic alone, as executed). A
new layer type in any family needs an energy model or `walk_sequential` throws; a
`repeated_steps > 1` on a network not starting Linear→LifBPTT throws. Since format 9 the GA cost
objective (`estimate_snn_macs(..., first_layer_steps)`) counts it once as well.

**Seeds (results_format 9)**: the run seed reaches every training. LSTM/GRU/Transformer-AE configs
carry `init_seed` (set by `to_*_cfg`, seed argument required; unset = the old fixed weights), and
`TrainerConfig::sampler_shuffle_seed = seed` for every family. Before, the three sequence models
started every seed from the same weights and every family saw one window order.

**Windows (results_format 10)**: `Wav::read` walks the RIFF chunks (it used to decode the header as
22 samples); `stratified_window_cap` balances speaker -> digit -> recording; a per-recording cap
draws across the recording (`cap_windows_per_recording`); each EDF is filtered at its own header
rate and converted to the profile's `sample_rate` (`nn::utility::resample_bandlimited`), the 128 Hz
files included: no subject is excluded, because excluding one moves others across folds. GA
checkpoints are stamped with `checkpoint_hash`, which covers the window values. Each split manifest
records its `composition`.

**Review conditions (results_format 11)**: the GA's front is re-scored on `winner_seeds` fresh seeds,
the search's score left out. The primary estimand is group level (`group_level` in `04_`: Student t
interval, Holm, each `d_g` printed); recording level is descriptive. Fold 1 of FSDD and EEGMMIDB leaves
the headline too (`DESIGN_INFORMED_FOLDS`: it tests on fold 0's validation block). `EQUIVALENCE_MARGIN`
(0.02) reads the two axes; PCA is priced (`pca_energy_nj`). Rows add `energy_nj_encoder`,
`hidden_silent_share`, `hidden_always_share`, `lif_v_th_mean/min`, `lif_beta_mean`, `train_mse`.
The design study (`07_meeting01_design_study.{py,sh}`, a logged PyTorch twin, 208 trainings) and the
budget test (`08_meeting01_budget_test.{py,sh}`, control width on EEG + 60-epoch cap, 36 trainings)
ran 2026-11-09 on the development folds; `--placeholders --data-dir` for each before a run.

**Control share (results_format 12)**: ann-ae rows carry `hidden_silent_share` (encoder leaky-ReLU
(unit, window) outputs <= 0.01, `count_ann_hidden`); `hidden_always_share` stays NaN for it. The
SNN-AE selection table prints the silent share as "SNN / ANN". Readers that never read that field
(`00_` report, `07_`/`08_` reading the format-11 pre-validation) pass
`accept=READS_WITHOUT_ANN_SHARE`; every other reader accepts RESULTS_FORMAT only.

**EEG window capacity (results_format 13)**: an EEG window must hold more independent values than
its latent (2 x 39.5 Hz x window duration > latent_dim), or PCA reconstructs it exactly and the
comparison is void. Siena is therefore filtered at its native 512 Hz and cut at 160 Hz like
eegmmidb (1.6 s windows; at 512 Hz: 0.5 s, ~39.5 values for latent 64, PCA test MSE 0.0000).
`Meeting01Config::validate()` refuses a violation (`check_eeg_windows`, `Meeting01EegBand.hpp`);
`check_results_format` refuses a Siena fold older than 13 even through `accept`.

**GA streams and 60 epochs (results_format 14)**: the GA draws its genomes from
`search_stream_seed(run seed, "<dataset>_fold<k>")` (`Meeting01GaSearch.hpp`; `GaSearchConfigT::stream`
is REQUIRED, empty throws); trainings keep the run seed. Grid 5321956 (format 13) seeded the draws with
the run seed alone: within a modality the searches of one seed shared 28-47 of ~46 candidates across
folds and datasets. `training.epochs` 30 -> 60 in `meeting01-loso.json` (at 30, 60/60 ann-ae EEG final
fits ran to the cap); the pre-validation profile keeps 30 (declared difference). Grid 5321956 is
archived in `results/meeting01_grid5321956_format13/` (with the paper data it produced) and superseded.

**Seeded control (results_format 15)**: `make_ann_twin_cfg(cfg, widths, init_seed)` requires the run
seed. Until then the ann-ae's starting weights came from `std::random_device`: its rows were
unbiased but did not reproduce (SNN-AE rows did). Grid 5322464 (format 14) is archived in
`results/meeting01_grid5322464_format14/`; the grid of record is jobs 5415096-5415119 (2026-12-25).

**Stopping (results_format 7, unchanged in 8)**: patience counts only once the monitor loss is
`training.early_stop_min_skill` (0.10, REQUIRED) below the mean predictor's
(`Meeting01Stopping.hpp`); best epoch's weights restored (`BestWeightsCallback`). Plain patience
stopped plateau runs and reported the mean predictor as a trained model (job 5314513).

**Events (results_format 8)**: one context, one training — `take_pending_context()` clears
the slot; GA evaluations set `ga_eval_context(...)`; a `Meeting01EventCallback` with no context
while the sink is open throws.

**Transformer switches (2026-11-03, default off = old behaviour)**: `training.lr_warmup_steps`
(linear warm-up, Adam only, `TrainerConfig::lr_warmup_steps`) and `model.transformer_norm_first`
(pre-norm blocks + a final LayerNorm per stack). Used by T1
(`scripts/pipeline/meeting01/05_meeting01_t1_transformer.sh`, `EXPERIMENT_CONFIRMED=1`, tens of
minutes locally → `results/meeting01_t1/`, `data/paper_t1.tex`), not by the production profiles.

**No ghosts**: the grid runs `snn-ae` + `ann-ae` only (LSTM/GRU/Transformer-AE removed
2026-11-02). Every paper element follows `configured_families(config)` in
`meeting01_results.py` — a family not configured leaves no row, column, series, legend entry
or macro, and a `\cfg*` macro of an absent family is an undefined control sequence (loud).
`dataset.latex_data_dir` must be `""` (`validate()` refuses anything else): its exports were read by nothing and were removed 2026-11-13.

**Pre-validation of the removed families**: `profiles/meeting01-prevalidation.json` (the grid
profile + the three families, one reduced budget, development folds only; its difference from
`meeting01-loso.json` is pinned by `ProductionProfiles.PrevalidationDiffersFromTheGridOnlyWhereDeclared`),
run by `00_meeting01_prevalidate_baselines.sh` (hours to days, `EXPERIMENT_CONFIRMED=1`) and
reported by `00_meeting01_prevalidation_report.py`. Details: `.wiki/Experiments/Meeting01.md`
§ "Sequence baselines removed, and measured once".

**Profile guard**: `profile_audit_gtest` verifies every profile in `profiles/` parses and
validates (`ProfileDirectoryAudit`, directory-wide, not a hardcoded list), plus a fuller
hand-maintained check (`loss=mse`, `seed_deterministic=false`, GA bounds sane, `cv_fold`
set, ...) for `meeting01-loso.json` specifically (`ProductionProfiles`). Run after any
profile edit:
```bash
cmake --build out/build/max-performance --target profile_audit_gtest -j$(nproc)
ctest --test-dir out/build/max-performance -R profile_audit --output-on-failure
```
