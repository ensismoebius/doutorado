# Thesis: extractor and hyperparameters chosen inside each fold (pre-registration draft)

Status: **design agreed with the author 2026-11-18; stages (a)-(f) of §6 implemented, tested
and run on `thesis-per-fold-protocol`.** Runs of record (deploy `271cbb5b`, one CPU per task):
`perfold` 300/300 units (job 5331068), `pfbiomex` 144/144 (5335100 + rerun 5338456 at 16G),
`pfworld` 150/150 (5345042), `pfbxworld` 270/270 (5345820, 2026-11-26). Tables and the
declared tests are generated for all four (§6 amendments). The thesis text quotes them as the
primary result since 2026-11-26 (ch. 8-10, abstracts; `pf01.*`, `pfbx.*`, `world.pf.*` keys of
`thesis_build_text_numbers.py`); the fixed configuration is its comparison section.
This page is the rule. It is committed before any code that produces a result, and a result
never changes it: a deviation is written here as a dated amendment, with its reason, before the
run it affects.

## 1. The problem

The thesis results (Phase 01) carry two choices made with information the test speakers helped
produce:

| Choice | How it is made today | Who sees the test speakers |
|---|---|---|
| Feature extractor (Phase 00 winner per signal) | $D_{\text{pen}}$ ranked on **all 15** speakers | the ranking does |
| PCA / autoencoder weights | fitted on **all 15** speakers (unsupervised) | the fit does |
| Classifier architecture and training | fixed by hand (`linear:128`, `residual:2`, lr 1e-3, no decay) | nobody, but nothing is tuned either |

Example of why it matters: if the voice winner is chosen because it separates the 15 speakers
best, then fold 3, which tests speakers 7, 11 and 14, is scored with an extractor those three
speakers helped elect. The thesis reports this as a limitation ("o extrator é escolhido com
todos os locutores"; the bias is nil on EEG, where the choice is the same in every fold, and
real on voice). A model that is never tuned, on the other hand, describes one configuration
and not what each family can reach ("os hiperparâmetros não foram ajustados").

Cost is no longer the obstacle: the slowest Phase 00 profile took 230 s on GridUnesp (array
5323006), and a DSNN fold trains in about 1.3 s (`train_ms` in the Phase 01 summaries).

## 2. The protocol

For every repetition (seed) and every outer fold of the existing speaker-disjoint split
(`GroupKFoldPolicy`, k = 5, 12 training speakers, 3 test speakers), using **only the 12
training speakers** until the single test evaluation:

```
outer fold f (seed s)
├── 12 train speakers ──┬─ Phase 00 inside the fold
│                       │    · handcrafted: rank the stored feature vectors by D_pen on these 12
│                       │    · PCA and autoencoders: fit on these 12, then rank by D_pen on these 12
│                       │    · winner per signal (voice, EEG pronounced, EEG imagined)
│                       ├─ hyperparameter search (inner GroupKFold, k = 4: 9 train / 3 validation speakers)
│                       │    · every candidate of §3, mean validation EER over the 4 inner folds
│                       │    · winner = lowest mean EER; ties -> fewer parameters
│                       └─ refit the winner on all 12
└── 3 test speakers ──── scored ONCE (EER, AUC)
```

- **Fused sources** use the fold's voice winner for both parts, as today.
- **DSNN and its non-spiking twin get the same search** (same candidates, same inner folds, same
  selection rule); the cosine control has no hyperparameters and uses the fold's extractor.
- **Comparison configurations** (the extractor comparison of Phase 01) choose, inside the fold,
  the best member of the family they declare.
- The selected extractor and hyperparameters of every (seed, fold) are written to the results,
  so the stability of the choices is reported, not hidden.

## 3. Hyperparameter search space (author's choice: compact, T fixed)

| Hyperparameter | Values |
|---|---|
| Width of the hidden layers | 64, 128, 256 |
| Residual blocks (after the input stage) | 0, 1, 2 |
| Learning rate (Adam) | 1e-3, 3e-4 |
| Weight decay (matrices only) | 0, 1e-4 |

36 candidates for each network. T = 16 for the DSNN in every candidate, so the spiking network
and its twin have the same number of candidates (a T axis for the DSNN alone would give it
three times the chances). Everything else stays as in the current profiles (50 epochs, batch 32,
no clipping, no firing-rate regularisation, no tdBN).

## 4. Scope (author's choices)

- **PCA and autoencoders are refitted inside every fold** on the training speakers only.
- **This protocol becomes the primary result.** The current Phase 01 numbers move to a
  comparison section: how much the speaker-informed choice and the missing tuning moved them.
  The limitation about the extractor chosen with all speakers leaves the thesis.
- **BIOMEX-DB uses the same protocol per fold**, with the same search space: the replication
  repeats the method, not the choices. The WORLD grids follow the same protocol.

## 5. Estimands and tests (unchanged from the current thesis)

The same comparisons, the same statistics as the current Phase 01 (the corrected t test and
Holm correction of the thesis, chapter 3) and the same CLAIMS mechanism: every number of
the prose comes from `thesis_build_text_numbers.py`. What changes is only how each test-fold
model was produced.

## 6. Implementation (amendment 2026-11-18: route chosen by the author — inside the binary)

One `thesis` process runs one (profile, repetition) and does everything of §2 itself, so the
split it ranks on is, by construction, the split it scores. Nothing crosses a file boundary.

**Profile.** A Phase 01 profile gains a `selection` block; when it is enabled, the keys it owns
are refused elsewhere in the profile (the strict-config rule: a declared value that changes
nothing is a silent fallback):

```json
"selection": {
  "enabled": true,
  "rank_modality": "voice",                 // the signal the candidates are ranked on
  "extractor_candidates": [ {feature_extraction}, ... ],   // the Phase 00 set of that signal
  "inner_k": 4,
  "hidden_widths": [64, 128, 256],          // dsnn / ann only
  "residual_blocks": [0, 1, 2],             //   layer_spec residual:<blocks + 1>
  "learning_rates": [0.001, 0.0003],
  "weight_decays": [0.0, 0.0001]
}
```

Owned (refused when `selection.enabled`): `feature_extraction`, `classifier.layer_spec`,
`training.learning_rate`, `training.weight_decay`, `training.nested_cv`. The cosine control
declares only the extractor part. `rank_modality` is the profile's own signal, except for the
fused sources, where it is `voice` (§2: the fold's voice winner feeds both parts).

**Per outer fold** (the existing `GroupKFoldPolicy(k, shuffle, seed)` split, intersected with the
text split exactly as `run_flat_cv` does):

1. Candidate features. Handcrafted: extracted once per process for every sample (a sample's
   vector does not depend on any other sample). PCA and autoencoders: fitted on the fold's
   training rows only, then applied to every sample; the autoencoder's training frames keep the
   sample's own index in `frame_seed`, so a training sample is encoded with the frames it was
   trained on.
2. $D_{\text{pen}}$ of every candidate on the fold's training rows (`score_feature_set`); winner =
   lowest; ties -> first in profile order (the generator writes them in the Phase 00 order).
3. Features of the profile's own modality with the winner (for fused: the winner applied as in
   `extract_features`, early or late).
4. Inner `GroupKFoldPolicy(inner_k, shuffle, seed ^ 0xDEADBEEF)` over the training rows' speakers;
   every candidate of the grid trained on inner-train (scaler fitted there) and scored by EER on
   inner-validation; winner = lowest mean EER; ties -> fewer trainable parameters, then grid
   order.
5. Refit the winner on all training rows (scaler fitted there), score the test rows once
   (degraded test rows, when the profile degrades, extracted with the fold's winner).
6. The fold record carries the winning extractor's label, its $D_{\text{pen}}$, the winning
   hyperparameters and the mean inner EER of every grid candidate.

**Which rows, exactly** (amendment 2026-11-18, stage (c): fixed in `ThesisPerFold.hpp`). The
text split $T$ of the repetition's seed (`make_text_split`) cuts every speaker's rows by phrase,
so "the 12 training speakers" is not yet a row list. The rule is the outer fold copied one level
down:

| Rows | Speakers | Phrases | Used for |
|---|---|---|---|
| training | the 12 training speakers | $T$.train | extractor fit, $D_{\text{pen}}$, refit |
| test | the 3 test speakers | $T$.test | the single evaluation |
| inner train | the 9 inner-train speakers | $T$.train | each grid candidate's model and scaler |
| inner validation | the 3 inner-validation speakers | $T$.test | each grid candidate's EER |

Example (text-independent mode): if $T$.train = {arriba, abajo, ...} and $T$.test = {adelante,
...}, an inner-validation speaker is scored on "adelante" exactly as a test speaker is, and no
model of the fold ever trains on "adelante". The extractor is never fitted on a $T$.test row,
of any speaker: that is the text leak fixed on 2026-11-12, one level up.

**Degraded test rows with a fitted winner** (PCA, autoencoder). The degraded features must come
from the SAME model as the clean ones. The run builds a view whose training rows keep the clean
voice and whose other rows carry the degraded one, fits the winner on the training rows (so the
fit is the clean fit: it reads only those rows, and every autoencoder frame is seeded by the
sample's own index) and compares the training rows of both extractions bit for bit; a
difference stops the run. Only test rows are read from the degraded extraction. A handcrafted
winner fits nothing: its degraded features are extracted once per process. This lifts, for the
per-fold protocol only, the refusal of degradation with an autoencoder.

**What a fold records** (`FoldResult::selection`): every candidate's label and $D_{\text{pen}}$
(profile order) and the winner's index; every grid point with its parameter count, its EER per
inner fold and their mean, and the winner's index; the refitted winner's parameter count;
`fold_ms`, the wall-clock of the whole fold (extraction, ranking, search, refit, test).
`train_ms` stays the refit's, so it compares with the fixed-configuration run. The run-level
`param_count` is absent (each fold's winner has its own). The result's label is
`per-fold-<modality>` (`per-fold-fused-<mode>` for fused).

**Outputs** (amendment 2026-11-18, stage (d)). Beside the usual metrics, comparison and
learning-curve files of the repetition:

| File / key | Content |
|---|---|
| summary `"protocol"` | `"per-fold"` (`"fixed"` in every other run) |
| summary `"strategy"` | absent under the per-fold protocol, so a reader that groups by extractor fails loudly instead of filing the run under one |
| summary `fold_models[f].selection` | `extractors` [{label, d_penalized}], `extractor_index`, `extractor_label`, `param_count`, `fold_ms`; networks also `grid` [{hidden_width, residual_blocks, learning_rate, weight_decay, param_count, inner_eer[], mean_inner_eer}] and `grid_index` (the cosine control has no grid keys) |
| `e05_<tag>_selection_extractors.csv` | `feature_set,fold,candidate,label,d_penalized,chosen`, one row per (fold, candidate) |
| `e05_<tag>_selection_grid.csv` | `feature_set,fold,point,hidden_width,residual_blocks,learning_rate,weight_decay,param_count,inner_fold,inner_eer,mean_inner_eer,chosen`, one row per (fold, point, inner fold); header only for the cosine control |

The Python table builders (`thesis_build_phase01_auth_tables.py` and the rest) read the
profile's `feature_extraction.strategy`, which a per-fold profile does not have: they must be
adapted before they read a per-fold run. (Amendment 2026-11-19, after the `perfold` array: the
Phase 01 builder takes `--protocol per-fold` and adds `perfold_selection.csv` and the
descriptive `perfold_vs_fixed.csv`; `10_thesis_perfold_significance.sh` runs the families of
`03_` on the `pf01_*` names, as §5 requires; the significance engine pairs a per-fold profile
with a flat fixed one, its outer folds being the flat CV's. BIOMEX-DB: amendment 2026-11-23, after `pfbiomex`: `thesis_build_biomex_tables.py --protocol per-fold` writes `pfbiomex_*.csv` beside the Coretto per-fold cell, and `11_thesis_pfbiomex_significance.sh` is `04_`'s families on the `pfbx01_*` names. Same renaming-only rule as `10_`. WORLD: amendment 2026-11-24, after `pfworld`: `08_thesis_world_analysis.py --protocol per-fold --bases ...` runs Part B (the EER of every level against its cell's control, the same rule) on `pfworld`/`pfbxworld` into `world_eer_perfold.csv`. Part A, the confirmatory margin, is not re-run: it reads `thesis_features`, one vector per utterance from one extractor per profile, with no classifier, so it has no per-fold version; it stays the fixed extractor's.)

**Profiles** (amendment 2026-11-18, stage (e); `00_thesis_generate_profiles.py`, `per_fold()`).
Every fixed-configuration profile now declares `"selection": {"enabled": false}` and stays as
the comparison grid. The per-fold profiles mirror every flat, standardized cell of it, in their
own directories (results in `results/thesis/<dir>`):

| Directory | Profiles | Count |
|---|---|---|
| `perfold/` | `pf01_<dsnn,ann,cosine>_<7 sources>_<dep,indep>`; `pf01_dysph_<5 voice sources>_<scope>_l<level>`; `pf01_cmp-<hc,ae,pca>_<3 signals>_<text>` | 42 + 40 + 18 |
| `pfbiomex/` | `pfbx01_<kind>_<4 sources>_<text>`; `pfbx01_dysph_<3 sources>_<scope>_l<level>` | 24 + 24 |
| `pfworld/`, `pfbxworld/` | `pf01w_…`, `pfbx01w_…`: the WORLD grid | 150 + 90 |

Not mirrored: the DSNN's nested-CV cells (the selection is what replaces them) and its raw
(unstandardized) cells (an ablation of the fixed grid); the identity pilot. Candidates: the
Phase 00 set of the ranked signal, in Phase 00 order (voice: 153 = 138 handcrafted + 12
autoencoders + 3 PCA; EEG: 61), each autoencoder with the 100-epoch block Phase 00 ranked it
at. The `cmp-<family>` profiles keep only that family and now train the classifier 50 epochs
like every other cell (the fixed grid needed 100 because one training block drove both). The
per-fold profiles read no winners, and a fusion ranks the voice whatever `--fused` says.

**Smoke check** (local, 2026-11-18, smoke mirror: 240 samples, 2 folds, autoencoders 2 epochs,
one grid point, 2 inner folds): `pf01_cosine_eegpron_dep` and `pf01_dysph_voice_test_l100`
ran end to end on the real Coretto data; in the second, fold 0 chose an ANN-AE and the
degraded refit check passed on it; 522 s on the workstation for the degraded voice profile.
The smoke mirror needs 240 samples, not 120: PCA k = 32 is fitted on a fold's training rows,
about a quarter of the samples there.

**Timed debug run on GridUnesp** (stage (f), 2026-11-18, deploy `74b80587`, one CPU per
task, the full protocol: no reduction). One unit per kind; its fold 0 includes the one-time
extraction of the ranked signal's handcrafted candidates.

| Unit | Wall-clock | Peak RSS | Fold 0 | Folds 1-4, each |
|---|---|---|---|---|
| `pf01_dsnn_voice_dep.rep0` | 24 981 s | 4.5 GB | 15 564 s | ~2 350 s |
| `pf01_dysph_voice_test_l100.rep0` | 22 450 s | 6.0 GB | 13 927 s | ~2 100 s |
| `pf01_ann_voice_dep.rep0` | 14 296 s | 4.5 GB | 12 750 s | ~390 s |
| `pf01_cosine_voice_dep.rep0` | 13 547 s | 4.5 GB | 12 590 s | ~240 s |
| `pf01_dsnn_eegpron_dep.rep0` | 10 380 s | 2.1 GB | 2 522 s | ~1 950 s |
| `pfbx01_dsnn_voice_dep.rep0` | 45 349 s | 5.1 GB | 15 922 s | ~7 400 s |
| `pf01w_voice_test_rough-j2` (3 repetitions) | ~16.8 h (projected from 13.5 h) | | | ~2 300 s |

Read from the differences: the voice's 138 handcrafted candidates take ~12 350 s per process
(Coretto; ~8 500 s on BIOMEX-DB), the DSNN grid ~2 100 s per fold (~150 s for the ANN), the
autoencoder/PCA fits plus the ranking ~240 s per fold. Projected without a cache: ~9 100 CPU·h
for the four phases, and a whole `pfbxworld` profile ~43 h, beyond the partition's day. The
dysphonia unit chose exactly what the clean DSNN unit chose in every fold (same clean training
rows, same seed), as it must.

**Feature cache** (amendment 2026-11-18, author's choice after the debug run;
`FeatureDiskCache.hpp`). The handcrafted candidates of the ranked signal are computed once per
data view by a warm array (`thesis_warm_feature_cache.sbatch`, `thesis --warm-feature-cache`;
11 views: Coretto voice, eegpron, eegimag and the 4 fusions, BIOMEX-DB voice, eegpron and the 2
pronounced fusions) and read by every unit of the four phases, which refuse a miss. Key:
deploy revision + fingerprint of every loaded value and label + signal + the candidate's whole
`feature_extraction` block; the file holds the key and a checksum, and a mismatch is refused.
Nothing else is cached (PCA and the autoencoders are fitted per fold; the winner's fused or
degraded features are a few extractions per fold). Verified: a per-fold run gives bit-identical
choices and EERs with and without the cache (`FeatureDiskCache.PerFoldRunIsTheSameWithAndWithoutIt`,
and locally on the real Coretto EEG smoke: EER 0.310185 both ways). `pfbxworld` is split by
repetition. The debug units' markers carry deploy `74b80587`: the phase directories must be
moved aside before the full run of a new deploy.

**Refused with `selection.enabled`**: `paraconsistent.enabled = true` — the whole-dataset ranking
needs one extractor for every sample, and here each fold has its own.

**Stages** (each with its tests, committed on `thesis-per-fold-protocol`):
(a) fit-on-rows for PCA and autoencoders; (b) the `selection` block in `ThesisConfig` with the
refusals; (c) the per-fold runner; (d) outputs; (e) the profile generator; (f) a timed debug
profile per kind on GridUnesp, only with the author's confirmation, before any real run.

**Going on after a stop** (2026-12-27; `lib/*/FoldCheckpoint.*`; since 2027-01-01 the key includes the compiled constants). A unit writes its results at
the very end, and a BIOMEX-DB unit with 32 time steps takes about 18 h. Stopped by the queue's
time limit in the fifth fold, it used to lose the other four. Now each outer fold is saved as soon
as it ends, and a new attempt goes on from the first one that is missing:

```
attempt 1   fold 0 ✓ saved   fold 1 ✓ saved   fold 2 ✗ stopped
attempt 2   fold 0   read    fold 1   read    fold 2   run    fold 3   run    fold 4   run  ──► results
```

- **The numbers are those of a run that was never stopped.** A fold reads nothing another fold
  made: every random stream starts from the profile's seed. Tested bit by bit, model files
  included, for the ANN, the DSNN and the spiking autoencoder
  (`PerFoldCheckpoint.AStoppedRunEndsWithTheBitsOfAWholeOne`), and with the real binary under the
  job script. Only the measured times differ.
- **A saved fold serves only its own run.** The file holds the code revision with the thread
  count, a fingerprint of the samples and every key of the profile, and a hash of the fold's
  model. A difference stops the run with a message that names the folder to delete. A record that
  came home without its model (a copy cut short) counts as an unfinished fold: the log says so and
  the fold runs again.
- **Who turns it on.** `thesis_gridunesp.sbatch`, in every phase that chooses inside each fold,
  with `THESIS_FOLD_CHECKPOINT` (the folder) and `THESIS_FOLD_CHECKPOINT_REVISION`. Without them
  the program saves nothing. The files are in `results/thesis/<phase>/.folds/<run_tag>/` until the
  unit ends, and are then removed.

## 7. tdBN ablation (pre-registered 2026-12-17, before any run)

**Why.** tdBN ([Threshold-Dependent Batch Normalization](../Concepts/Threshold-Dependent-Batch-Normalization.md))
was off in every thesis run: `training.batch_normalization` is `"none"` in every DSNN profile,
from the July hand-written ones to the generated ones. The audit of 2026-12-17 found no harm in
the logs (the DSNN fits its training set as well as the ANN twin: median final loss 0.037 vs
0.025 on the paired cells; the folds that do not learn are the early-fusion ones in both
networks, 9 vs 10; epoch spike rates 0.087–0.488 over 16 500 epochs; test EER DSNN − ANN
+0.003 on Coretto, +0.006 on BIOMEX-DB), but the logs cannot say whether tdBN would generalise
better, nor whether a layer is silent: they record one rate pooled over every LIF layer.

**Defect found on the way, fixed before the ablation.** Nothing called `train(false)`: a
tdBN-enabled DSNN normalised the test set (one batch in `evaluate()`) by its own statistics and
updated the running averages with it. `ModelEvalScope` (`include/utility/ModelEvalScope.hpp`)
now wraps `evaluate()` and the Trainer's validation passes; `thesis_dsnn_eval_mode_gtest.cpp`
pins it, with a negative control. No earlier result is affected: tdBN was the only layer whose
forward depends on the mode, and it was off.

**Design.** `profiles/pftdbn/`, 44 profiles from `00_thesis_generate_profiles.py`: the 22 per-fold
DSNN cells without degradation (Coretto: 7 sources × dep/indep, `pftd_<arm>_<src>_<text>`;
BIOMEX-DB: 4 × 2, `pfbxtd_...`), in two arms that differ only in
`training.batch_normalization` (`none` | `threshold-dependent` with `tdbn_alpha` 1), run by one
deploy (`test_tdbn_ablation_arms_differ_only_in_the_normalization`). The none arm repeats
`pf01_dsnn_*` / `pfbx01_dsnn_*` with the new per-layer statistics. alpha = 1: Zheng et al. use 1
for layers in series and 1/√2 for a tdBN summed with a shortcut before the activation; the
DSNN adds its skip after the LIF, so no tdBN output is summed with another pre-activation.
Each fold model now records, on its test pass, the spike rate and the silent share (neurons that
never spiked) of every LIF layer (`test_layer_spike_rate`, `test_layer_silent_share`).

**Test and verdict** (`12_thesis_tdbn_ablation.sh`, `12_thesis_tdbn_ablation_report.py`): per cell,
EER(tdbn) against EER(none), Nadeau–Bengio corrected t on the 15 (repetition, fold) pairs; Holm
over the 22 cells. "Running without tdBN hurt the DSNN" if a cell has a negative delta with
p_holm < 0.05 (the thesis's DSNN results are then re-examined; the re-run is the author's
decision); "tdBN hurt the DSNN" for a positive one; "no effect detected" otherwise. Described,
not tested: per-layer rates and silent shares, final training loss, and the none arm against
the 2026-11-19 runs (reproducibility).

**Result (re-run at 2ec67590, all 132 units).** No effect detected: 22 cells, smallest uncorrected
p 0.319, every p_holm 1.0; tdBN has the lower EER in 15 cells, mean delta −0.0055 (−0.0294 to
+0.0132). It lowers the per-layer firing rate (Coretto 31.8–38.2 % → 21.3–25.9 %, BIOMEX-DB
32.4–40.5 % → 27.9–30.6 %) and raises the final training loss in 20 cells. The first run (2026-12-17)
evaluated with a biased running variance and is superseded; its none arm is reproduced exactly.
No equivalence margin was declared, so this is not a proof of equal performance. Thesis:
`sec:resAblacaoTdbn`.

**Cost**, from the 2026-11-19 runs (sum of `fold_ms`): a Coretto unit 3.0 h (max 3.33 h), a
BIOMEX-DB unit 9.9 h (max 10.7 h); 132 units ≈ 726 CPU-hours, plus the feature-cache warm step
of the new deploy. `THESIS_PHASE=pftdbn sbatch --array=0-131` (one unit per task, ~11 h wall).


## 8. Neuron and embedding ablations (plan of 2026-12-24, written before any run)

**Why.** Four choices of the networks were fixed without a measurement: the membrane reset (to zero),
the surrogate gradient (exponential, slope 1), the number of steps of the DSNN (T = 16) and the vector
compared in verification (the output layer; Variani et al. 2014 use the last hidden layer). For the
surrogate the literature is not enough: Zenke & Vogels 2021 found three shapes equivalent, and the
exponential is not one of them, so it is measured here against those three. These runs
come after the choices. They can say whether a choice hurt the network, not why it was made.

**One campaign.** One deploy (a folder of its own on the cluster), one phase `pfneuron/`, one submission.
Cells: the 22 per-fold cells without degradation (Coretto 7 sources x dep/indep, BIOMEX-DB 4 x 2),
3 repetitions, the search inside each fold as in § 2. Each arm changes one thing from `base`:

| arm | change | units | CPU-hours |
|---|---|---|---|
| `base` | none (zero reset, exponential, T = 16) | 66 | 353 (measured, § 7 none arm) |
| `subtract` | reset by subtraction: V <- V - V_th | 66 | ~353 |
| `fastsigmoid`, `sigmoid`, `linear` | surrogate: fast sigmoid, sigmoid, piecewise linear | 3 x 66 | ~3 x 353 |
| `t8`, `t32` | T = 8, T = 32 | 66 + 66 | ~180 + ~700 (scaled by T, not measured) |
| `ann` | the non-spiking twin (ReLU), its initial configuration | 66 | 57 (measured) |
| `annleaky`, `anntanh` | the twin with leaky ReLU (slope 0.01), with tanh | 66 + 66 | ~57 each |

*Embedding.* Every trained network is scored twice, on the output layer and on the last hidden layer
(the input of the output layer; in the DSNN, its mean over the T steps). The inner search picks one
grid point per layer, each by its own inner EER, and each is refitted and tested. The search already
trains all 36 points, so the second layer costs one refit per fold, not a second campaign (P1's
version B was priced at 1 706 h, over a scope that included the dysphonia cells).

*A sample with an all-zero hidden vector* (no neuron of the DSNN's last layer fires for it, and its
shortcut is zero too) has no cosine. Nothing is substituted for it. A grid point with such a sample in
any inner validation fold cannot be chosen for the hidden layer; if no point is left, the unit stops with
an error. If it happens on the test speakers, the fold's hidden EER is recorded as null with the count
(`hidden_layer.zero_embeddings`), the cell's comparison uses the remaining (repetition, fold) pairs, and
the report prints how many were left out. The output layer's results do not depend on any of this.

*One change per arm, in the gradient too.* Until 2026-12-24 `LifBPTT` detached the spike from the reset's
gradient in the zero reset (factor 1 - S) and not in the subtractive one (1 - V_th * surrogate), so
switching the reset would also have switched the gradient approximation. Both detach it now (factor 1 for
the subtractive reset, as in snnTorch). No recorded run had used the subtractive reset.

*Same height, same area.* The four surrogates h(x), x = V - V_th, are compared with height 1 at the
threshold and area 2, so an arm changes the shape and nothing else (`ThesisSurrogate.hpp`; heights and
areas verified with SymPy, pinned by `DsnnNeuronOptions.SurrogatesShareHeightAndArea`):

| name | h(x) | slope k | area | h at 0.5 | h at 1 | h at 3 |
|---|---|---|---|---|---|---|
| `exponential` | exp(-k abs(x)) | 1 | 2/k = 2 | 0.6065 | 0.3679 | 0.0498 |
| `fast_sigmoid` | 1 / (k abs(x) + 1)^2 | 1 | 2/k = 2 | 0.4444 | 0.2500 | 0.0625 |
| `sigmoid` | 4 s(1 - s), s = 1/(1 + exp(-k x)) | 2 | 4/k = 2 | 0.7864 | 0.4200 | 0.0099 |
| `piecewise_linear` | max(0, 1 - k abs(x)) | 0.5 | 1/k = 2 | 0.7500 | 0.5000 | 0 |

One slope per shape: the verdict is about the shapes at this width. Zenke & Vogels searched the slope of
each shape, and a shape that loses here could do better at another slope.

*SNN-AE.* The reset and surrogate questions are repeated on the Phase 00 extractor (phase `p00neuron/`,
126 profiles): its 27 configurations in the arms `base`, `fastsigmoid`, `sigmoid` and `linear`, and the 18
with T > 1 (poisson, latency) in `subtract`; the 9 `direct` ones run one step, so no step follows the
reset. 3 repetitions, one machine type (poisson differs in the 3rd decimal between machines). About 10
CPU-hours (scaled from the 36 profiles priced at 3, not measured).
Outcome: D_penalized; descriptive, no test.

**How the configuration is chosen (author's decision, 2026-12-24, before any run).** The aim is the best
configuration, and the experiments that depend on it are run again if it changes. Choosing it by the test EER
would make the final evaluation optimistic (the reason ch. 4 gives for keeping s = 0.1), so each (repetition,
outer fold) picks, for each network, the arm and layer with the lowest inner EER: the inner search of that
fold, training speakers only. A tie keeps the initial configuration. The DSNN picks among 7 arms x 2 layers = 14, the
ANN among 3 activations x 2 layers = 6 (added 2026-12-25 by the author, so the twin is tuned too). No extra run is needed: every run records its inner EERs.

**Test.** Primary: per cell, EER(chosen) - EER(initial) on the test speakers, Nadeau-Bengio corrected t on the 15
(repetition, fold) pairs, Holm over the 22 cells, one family per network. Descriptive: each arm against the
base (Holm inside each question: reset 22 comparisons, surrogate 66, T 44, embedding 44), and how often each arm
is chosen. "No effect detected" does not prove equality.

**Limits to state.** Arms change one item; combinations of changes are not run. The DSNN has 14 options and
the twin 6, so a DSNN-over-ANN advantage may partly come from the larger choice: the report also compares
the two initial configurations, each choosing only its layer (2 options each, no extra run). The twin keeps the
same initial weights with every activation (He, made for ReLU), which may disfavour tanh. The SNN-AE half is measured
on the whole base: it describes, it does not choose. (Replaced on 2026-12-26, next paragraph.)

**The SNN-AE's configuration is chosen inside each fold too (author's decision, 2026-12-26, after `p00neuron`
and before any run of `pfae`).** `p00neuron` found settings that score a little better than the initial one:
for the EEG of pronounced speech the best SNN-AE goes from D_penalized 1.8141 to 1.7795 (piecewise linear
surrogate), with the handcrafted features still ahead at 1.4920. A test whose result reaches nothing is not a
reason to keep a value, so the 33 new configurations enter the choice:

1. Phase `pfae/` (10 profiles x 3 repetitions) ranks, on each outer fold's training rows, 81 autoencoders (`pfae_*`,
   `pfbxae_*`: the 12 every fold has, these 33, and the 36 deeper ones of the next paragraph) and the handcrafted
   and PCA candidates of the main runs (141 for the voice, 49 for the EEG: 4 sub-bands at level 2 leave fewer scales) (`pfcl_*`, `pfbxcl_*`, added 2026-12-28: before, the choice read the main
   runs, which come after it when everything runs from zero). The
   ranking depends only on the base, the signal, the repetition and the fold (checked on the recorded runs: every
   unit of a fold has the same scores), so 75 rankings serve every experiment. It runs the cosine: no network.
2. `14_thesis_autoencoder_choice.py`: a fold changes its extractor only for a strictly lower D_penalized; a tie keeps
   the present one, the lowest of those and the 12 initial autoencoders.
3. `parameter_decisions.py` lists the cells whose fold changed, `pfneuron` and `pftdbn` included (their networks
   were trained on that vector). Those run again; the others are the same experiment and stay.

**Why PCA has no size below 8 (2026-12-29).** `alpha` and `beta` are averages over the features, so a feature that
separates the speakers worse than the others raises `D_penalized` even when it adds information: the score leans to short
vectors. `22_thesis_short_vectors.py` measures it with PCA of 2 to 32 values on the five signals (`results/thesis/pca_sizes`).
The score takes fewer than 8 values in 55 of the 75 folds; with the size it prefers, the EER is 0.140 higher than with 8 on
the BIOMEX-DB voice and 0.067 higher on imagined EEG, and about the same on pronounced EEG. The failure is silent: nothing in
a ranking shows that a vector won because it is short. The same lean exists among 8, 16 and 32 (it takes 8 in all 75 folds).

**Number of layers (author's request, 2026-12-26, before any run of `pfae`).** Every autoencoder of the thesis
had 2 encoder layers by choice, never by measurement. The same phase offers each of the 12 with more:

| encoder layers | latent 8 | latent 16 | latent 32 |
|---|---|---|---|
| 2 (initial) | 16-8 | 32-16 | 64-32 |
| 3 | 32-16-8 | 64-32-16 | 128-64-32 |
| 4 | 64-32-16-8 | 128-64-32-16 | 256-128-64-32 |
| 5 | 128-64-32-16-8 | 256-128-64-32-16 | (first layer above 256) |
| 6 | 256-128-64-32-16-8 | (above 256) | (above 256) |

The decoder mirrors the encoder, and the feature vector keeps its size. The depth stops where the first layer would be
wider than the 256 values it reads. Time does not stop it: on the target device an encoder takes tens of
milliseconds of the 2 s allowed ([Response time](../Guides/Response-Time.md)). Limits to state: each layer is twice as
wide as the next, so a deeper network also has more weights, and a difference cannot be put down to depth alone;
a change of depth is not combined with a change of surrogate or reset. The whole-base ranking (Phase 00)
always ranks them too (author's decision, 2026-12-29, after BIOMEX-DB voice folds took deeper ones): phase `p00depth`,
the same 36 configurations for each of the 3 signals (108 profiles), runs before the winners are chosen.
`01_thesis_phase00_rank.py` ranks `phase00`, `p00depth` and `p00neuron` together, so any autoencoder that a fold may
choose can also be the best of the whole base; if it is, the 6 `p01_cmp-ae_*` profiles change and run again.

**What carries each choice to the next runs.** `results/decisions/pfae.json` (`14_`) → the profiles (`00_`, which refuses a
choice whose results changed) → a new installation. The network of each fold does not go through the profiles: it is in
`results/thesis/pool_choice/fold_choices.json` (`20_`), sent by `21_`. The comparison phases (`pf01_cmp-*`, `pftdbn`, `pflvl4`)
keep the initial network on purpose: they change one thing at a time.

The whole-base ranking (Phase 00) does not change: with the 33 configurations added, the ANN-AE is still the best
autoencoder of the three signals (voice 1.7479 against 1.7642, pronounced EEG 1.7354 against 1.7795, imagined EEG
1.6697 against 1.7045), so the experiments with a fixed configuration keep their extractors.

**What peer-reviewed work already says** (full texts read 2026-12-24, before any result; none of it is
on record as the reason for the original choices, so the thesis may say "agrees with", not "was chosen
because of"):

| choice | evidence in the full text | limits | expectation |
|---|---|---|---|
| exponential surrogate, peak 1 | Zenke & Vogels 2021 (Neural Comput. 33:899): three shapes (fast sigmoid, sigmoid, piecewise linear) reach the same best accuracy; a scale above 1 hurts when gradients flow through the reset or recurrent weights; "should be appropriately normalized" | the exponential is not among the three (they list the one of Shrestha & Orchard 2018 as in use); each shape had its slope and learning rate searched | no difference between the four shapes |
| T = 16 | Deng et al. 2022 (ICLR), Table 1, CIFAR-100, direct training: 69.41 / 70.86 / 71.12 % at T = 2 / 4 / 6 (their own loss: 72.37 / 74.11 / 74.65) | still images. Table 3's larger T are fine-tuned from T = 2, not a comparison of T. Zenke & Vogels use 80 steps on spoken digits, but there the steps carry the signal's time axis; ours repeat a fixed vector | small gains at most above 16 |
| reset to zero | used by Zenke & Vogels 2021 and by Deng et al. 2022 (V_th = 1). Direct comparisons favour subtraction: Li et al. 2023 (Front. Neurosci. 17:1233037, Table 5) 4 of 4, by 0.20 to 1.29 points; Kim et al. 2023 (Front. Neurosci. 17:1230002, Table 4) 9 of 9, by 0.08 to 1.38, called "similar" by the authors | motion sensors and images; no significance test; Kim et al. compare it on their shared-neuron networks only | subtraction equal or better |
| output layer as embedding | Variani et al. 2014 (ICASSP, sec. 3.1) take the last hidden layer and report "better generalization to unseen speakers" from it than from the softmax output. Snyder et al. 2018 (ICASSP) take the second-to-last hidden layer, before its nonlinearity, with LDA and PLDA instead of the cosine | Variani et al. print no EER for the output layer | hidden layer better |

The window of the preliminary study (256 samples; Appendix B, not this campaign): 32 ms of voice at 8 kHz
agrees with Paliwal, Lyons & Wojcicki 2010 (ICSPCS): best intelligibility at 15-35 ms, best speech
recognition at 15-60 ms, on magnitude spectra. For the EEG (1.6 s at 160 Hz) nothing supports it:
Miladinovic et al. 2024 (Sensors 24:6125) recommend 1-2 s for the response delay of a real-time
interface, and their accuracy keeps rising up to 4 s, the longest window tested.

**Checks before the numbers are read.** The base arm must equal § 7's none arm wherever the scoring is the
output layer; one unit of each arm runs first as a smoke test; every unit carries one revision.

**Papers and citations.** The PDFs are in `documentation/03-articlesToRead/forTesis/networkParameters/`,
named by their key in `bibliography.bib` (the repository is public, so the folder's `.gitignore` keeps
out the four that may not be redistributed: fetch those from the DOI/URL of the entry). Where each one
is cited in the thesis:

| Key | Passage | State |
|---|---|---|
| `zenke2021remarkable` | ch. 2, surrogate gradient (shape and height) | written 2026-12-24; the comparison of the four shapes with arms `fastsigmoid`, `sigmoid`, `linear` |
| `paliwal2010preference` | appendix, sequence autoencoders: voice window, as agreement (its criterion is intelligibility, not reconstruction) | with the window results |
| `miladinovic2024optimizing` | same passage: EEG window; it does not support a short window | with the window results |
| `deng2022temporal` | ch. 3, T = 16 | with arms `t8`, `t32` |
| `li2023efficient`, `kim2023sharing` | ch. 3, membrane reset: soft reset ahead in both, no significance test | with arm `subtract` of `pfneuron` and `p00neuron` |
| `variani2014deep`, `snyder2018xvectors` | ch. 3, verification protocol: hidden layer as the embedding | with the `score_hidden_layer` results |

The design (both tables, the four shapes, the reading rule) is in ch. 3, `sec:ablacaoRedes`, with one
`\pendenteMarca` for the results. Still to write when they arrive: the results in ch. 4, the pseudocode and
flowchart of the test, a row for `pfneuron/` and `p00neuron/` in `tab:variacoesPerfis` and in
`tab:diretoriosExecucao`.

## 9. One choice of network per fold, and main runs that only score (2026-12-28)

**The problem.** The main comparison and the simulated dysphonia use the network each fold chose. Training it again
for every one of them repeats work already done: in the runs of record, 912 of 912 dysphonia folds had trained the
very network of the clean voice. And two tests that chose separately (`pfneuron` and `pfskip`) could choose two
networks for one fold.

```
 pfneuron (7 or 3 arms x 2 layers) ─┐
                                    ├─> 20_thesis_pool_choice.py ──> fold_choices.json ──> 21_ sends it to the grid
 pfskip   (9 options, one signal)  ─┘      lowest inner EER                                        │
                                                                                                   ▼
   thesis_gridunesp.sbatch: thesis_pool_units.py slice = the choices of ONE unit, checked ──> thesis --score-only-choices
                                                                                                   │
        perfold/ pfbiomex/ pfworld/ pfbxworld/: the usual files, with no training  <───────────────┘
```

- **Pool.** One signal: 23 networks for the DSNN, 15 for the ANN; a fusion: 14 and 6 (no `pfskip` run). Only the inner
  EER is read. The fold's extractor is the one the paraconsistent ranking chose. `pfskip` offers the handcrafted
  extractors and every other one that won a fold in `pfae`, so its networks read the same vector as those of `pfneuron`;
  20_ stops when two networks of a fold do not have the same extractor and `D_penalized`. **Order:** `pfae` → 14_ → 00_
  → (`pfneuron`, `pfskip`). Until 2026-12-29 `pfskip` offered handcrafted extractors only and was sent before 14_: in
  BIOMEX-DB voice an autoencoder won 15 of 15 folds, its networks would have left the pool, and those 108 units ran again.
- **What still trains** in those phases: the cosine control (no network, minutes) and the comparison of extractor
  types (`cmp-*`), which keeps the initial network for the three families.
- **The clean voice is scored too**, in minutes. Its EER has to be the one the test measured (1e-6), or the unit stops: that
  is the proof that the loaded network, the folds and the features are the same.
- **What a scored fold records.** `selection` is copied from the run that trained it (ranking and inner search), and
  `network` says which network it was (layer, shortcut, blocks, surrogate, reset, T or activation, `trained_in`). The
  profile does not say it: each fold can have another one. `parameter_decisions.py` reads `network`.
- **Hidden layer.** When the chosen network compares by its last hidden layer, `eer`, `auc`, `snorm`, and `energy` of the fold are those of that layer (`score_by_hidden_layer`). Until 2026-12-28 the code scored the output layer there and kept the whole-network energy; `ThesisDsnnClassifier::inference_ledger` and `ThesisAnnClassifier::inference_ledger` now compute a separate hidden-layer ledger (`include_output = false`, omitting output-layer MACs, additions, accesses, and memory), stored in `hidden_layer.energy`. The DSNN's hidden vector is a mean over the T steps, so its ledger also pays for counting the spikes: one addition per event with the read and write of the neuron's counter, and one scaling per neuron. `score_by_hidden_layer` refuses a fold without `hidden_layer.energy` rather than substituting whole-network energy. `accuracy`, `f1`, `precision`, `recall`, `specificity`, and `infer_ms` stay from the whole network pass (accuracy/F1 require output logits; `thesis_response_time` likewise times the whole network with the output layer).
- **Constant cohort (2026-12-28).** A collapsed network gives the same output for every recording, so all scores of the cohort are equal and there is no spread to divide by. Equal means a largest minus smallest score below `kMinCohortSpread` = 1e-6, because rounding alone gives up to 3e-8 (measured in two collapsed runs; the healthy ones have at least 0.33). `score_norm::score_fold()` then gives the normalized score `0.0`, keeps the trial and counts the enrolment or probe in `snorm.constant_cohorts` (summary JSON, output and hidden layer). The raw EER, the main result, is unaffected (it is about 0.5 there). Until 2026-12-28 the output layer threw instead: grid job 5422806 stopped on `p01_dsnn_eegpron_dep_nested_raw`, whose EER was already 0.5 in every fold before. Every cohort with spread gives the same bits as before. `18_thesis_snorm_report.py` counts the folds with it (`folds_constant_cohort`) and refuses a summary without the field.
- **Rule Z (zero vectors in the hidden layer, 2026-12-28).** Implemented only inside the thesis library (`ThesisHiddenScore.hpp`; `eer_scorer.cpp` stays strict and continues to throw on zero-norm vectors for every other caller, including the output layer). When every hidden embedding is non-zero, the scorer delegates verbatim to `score_embeddings()` / `score_norm::score_fold()` (bit-exact parity). When any enrolment mean, probe, or cohort vector is all-zero:
  - `cosine(a, b) = 0.0` whenever `a` or `b` is all-zero (including both zero, never `1.0`),
  - the trial stays in the EER/AUC denominator (the system refuses who it cannot read; spike rates and ReLU outputs are non-negative, so `0.0` is the lowest cosine there),
  - S-norm treats a constant cohort (`sd == 0.0`) as everywhere else (next item),
  - `zero_embeddings` and `cohort_zero_embeddings` counts are always recorded in the summary, and hidden-layer EER is never `null` due to a zero vector.

**Pitfall.** `pfneuron` or `pfskip` run again means 20_, 21_ and every scored phase again. An old choice is refused by its
hashes; nothing falls back to training.

## Classic voice reference: GMM-UBM (2026-12-31)

**Question.** Do the thesis networks err less than a classic speaker-verification method on the same recordings?
`19_thesis_ubm_reference.sh` trains a universal background model on the training speakers of each fold and adapts it to each enrolment;
folds, enrolments and probes come from the C++ program, and a cosine run proves that they are the same. About 3 h on 5 threads.

| Base | Stimuli | UBM (primary, mean subtraction) | UBM without subtraction | DSNN |
|---|---|---|---|---|
| Coretto | seen | 0.3615 | 0.3356 | 0.3008 |
| Coretto | unseen | 0.4155 | 0.3003 | 0.3201 |
| BIOMEX-DB | seen | 0.2866 | 0.2118 | 0.2731 |
| BIOMEX-DB | unseen | 0.3496 | 0.2557 | 0.3621 |

**Primary result (rule written before the run):** none of the 12 comparisons with the DSNN, the ANN twin and the cosine is significant.
**Exploratory (tests added after seeing the results):** without mean subtraction the UBM errs less in the four cells; only its differences to
the cosine on BIOMEX-DB survive Holm (p = 0.027 and 0.036). The quietest 10% of the frames alone give an EER of 0.43 to 0.46, below chance error on
BIOMEX-DB, so part of the advantage may come from the recording conditions: enrolment and test are from the same day in both bases.

## Extractor type against whisper: `pfext` (2026-12-31)

**Question.** Each fold chooses its extractor with clean voice only. Can that choice favour an extractor that fails when the voice fails?
Full whisper raised the EER of the voice on BIOMEX-DB, whose folds had chosen an autoencoder, and not significantly on Coretto, whose folds had
chosen a handcrafted extractor. `pfext` separates the extractor from the base: in the same folds, the voice goes through the best handcrafted
extractor, the best autoencoder and the best PCA. The network is trained with clean voice and tested with clean and with fully whispered voice.

Mean EER over 15 folds, seen stimuli. "Probes": only the probes are whispered. "Both": the enrolment too.

| Base | Extractor | Clean | Probes | Both |
|---|---|---|---|---|
| Coretto | handcrafted | 0.3131 | 0.3233 | 0.3583 |
| Coretto | autoencoder | 0.3215 | 0.3311 | 0.3497 |
| Coretto | PCA | 0.3624 | 0.3743 | 0.3771 |
| BIOMEX-DB | handcrafted | 0.3023 | 0.3284 | 0.3095 |
| BIOMEX-DB | autoencoder | 0.2704 | 0.4101 | 0.4157 |
| BIOMEX-DB | PCA | 0.2509 | 0.3714 | 0.3636 |

**What is tested:** the rise of the EER (whisper minus clean) against the rise of the handcrafted extractor, 8 comparisons in one Holm family,
with the rule written in the header of `24_thesis_extractor_fragility_report.py` before the runs.

**Result.** On BIOMEX-DB the autoencoder and the PCA are more fragile than the handcrafted extractor (4 of 4 comparisons). On Coretto no effect
is detected (0 of 4). The overall verdict is "partial support" for both. The two bases also differ in speakers and recordings, so this does not
prove that the extractor explains the whole difference between them.

**What to remember:** on BIOMEX-DB, the extractor with the highest EER for clean voice has the lowest EER for whispered voice. This order is
described, not tested. Report: `results/thesis/pfext_report/extractor_fragility_report.json`.
