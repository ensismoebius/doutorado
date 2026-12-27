# CHANGELOG

All notable changes to this project will be documented in this file.

## 2026-12-27 — a guide from the fresh clone to the final results, and dependencies installed by `run.sh`

- Command centre: the tab "Guia" and `run.sh guide` (`guide.toml`, `guide.py`): two ways, from the committed results or running
  everything again; each step explained, its results read out from the real files, state kept between sessions.
- `run.sh` checks what the thesis needs and installs what is missing, with the progress in % (`dependencies.toml`).
- **Fixed:** `import_mat_dataset_to_sqlite.py` labelled every trial "Pronounced", accepted a missing audio file, and assumed how the
  audio's EEG rows are counted. The base of record is right (9315 / 9315 labels equal to the public copy).
- `coretto_download_mirror.py`: the public EEG copy, MD5 checked. Meeting01 scripts no longer name one person's home folder.

## 2026-12-25 — any Slurm cluster, and the last settings that worked

- `scripts/pipeline/cluster/`: one description per cluster (address, queues, modules, conda, file copier), read by the
  install, by the five job scripts and by the command centre. `_own_nanny.sh` stands for job-nanny where there is none, with the
  same contract. The jobs refuse to run in an installed copy without `CLUSTER.env`, which the install writes.
- An ssh key works everywhere a password did (`GRIDUNESP_AUTH=key`). A login says whose it is and is refused for another machine.
- `submit_loso_array.sh` has no default partition; `GRIDUNESP_PORT`, `GRIDUNESP_CONDA_ENV` and `GRIDUNESP_CONDA_MODULE` moved to the description.
- `local_slurm.sh`: a one-machine Slurm in a container, to try the path without an account.
- Command centre: grids are chosen, described and examined in the settings, each with its own login, folders and queues.
- Command centre: every command keeps the values of its last run that ended well (`valid.py`), says where they differ from the
  values of now, and can run with them again (`--last-valid`). The first records are the values in use on 2026-12-25.
- The usage of `thesis_build_text_numbers.py` lists all of its arguments again; usage lines split over several lines are read whole.

## 2026-12-25 — command centre: the grid's workflow, and settings

- The grid tab draws the experiments in the order they have to be done, the steps of the chosen one, and
  the next step with its button (`run.sh jobs guide` in a terminal). It no longer offers to send what still lacks
  its preparation, and says so when the sender on the login node has stopped (it used to say that nothing was waiting).
- Settings: the login file, the cluster's folders and build processors, the data bases, the programs.
- `_gridunesp_env.sh` and `gridunesp_config.py` honour `GRIDUNESP_ENV_FILE`, and write and read the password
  quoted: with a space, `$` or `#` in it, the shell and Python used to read two different passwords.
- Choosing a command opens a small floating box with all its values and "Rodar"; the "Parâmetros…" button is gone.
- "Artigo: refazer dados e tabelas" passes the arguments its scripts require (it failed on the first one).

## 2026-12-25 — command centre (`software/command_center/`)

- A window and a command line that run the project's commands, show what they make, change a script's
  parameters for one run, and send and follow GridUnesp jobs. New scripts, documents, experiments and job
  scripts are found on disk. See its README.
- `thesis_warm_feature_cache.sbatch`: `THESIS_WARM_GROUPS=<N>` lets the groups be sent one at a time.

## 2026-12-25 — meeting01: the ann-ae's starting weights come from the run seed (results_format 15)

- `make_ann_twin_cfg` requires the seed. It was never set, so the ann-ae started from
  `std::random_device` and none of its rows reproduced. Found by re-running fold 2 of FSDD (window-study
  task 24): every SNN-AE row identical, the ann-ae test MSE up to ~1 % away. Test
  `AnnTwin.TheSeedFixesTheStartingWeights`.
- `results_format` 15; the readers refuse format 14, whose grid (5322464) was re-run (jobs
  5415096-5415119): SNN-AE rows identical, every group-level difference within 0.002, no verdict changed. The
  format-14 results are in `results/meeting01_grid5322464_format14/`.
- The thesis's ANN-AE has its own code path and was always seeded.

## 2026-12-24 — thesis: neuron and embedding ablations prepared (not run yet)

- New required keys: `training.snn_time_steps`, `training.membrane_reset`, `training.surrogate` (DSNN),
  `feature_extraction.autoencoder.membrane_reset` (SNN-AE, temporal codes),
  `feature_extraction.autoencoder.surrogate` (SNN-AE) and `selection.score_hidden_layer` (per-fold
  networks). Every profile declares the values the C++ had fixed (16, zero, exponential, zero,
  exponential, false); regenerated tree.
- `FastSigmoidSurrogate`, `SigmoidSurrogate`, `PiecewiseLinearSurrogate` (peak 1): the shapes the exponential
  is compared with, at equal height and area (`ThesisSurrogate.hpp`).
- `training.activation` (required for the `ann` classifier: `relu`, the value of record, `leaky_relu`,
  `tanh`; `ThesisActivation.hpp`).
- Phases `pfneuron/` (220 profiles) and `p00neuron/` (126): Thesis-Per-Fold-Protocol.md section 8.
- `LifBPTT`: the subtractive reset detaches the spike in the membrane gradient, as the zero reset does.
  No recorded run used it.
- `gridunesp_deploy.sh`: `SKIP_ENV_SETUP=1`; the running-jobs check looks at the target folder only, and a
  base is not changed under a running thesis job.

## 2026-12-21 — thesis: tdBN ablation and learning-rate-scale ablation reported from the data

- `results/thesis/pftdbn/` replaced by the re-run with the unbiased running variance (132 units, one
  revision, 2ec67590). Verdict: no effect detected (22 cells, smallest uncorrected p 0.319).
- Chapter 4: new `sec:resAblacaoTdbn`; `sec:resAblacaoLrBiofisico` rewritten. The latter used uncorrected
  paired tests and typed numbers; it now uses the Nadeau-Bengio corrected t with Holm, like every other
  comparison, and reports that s = 10 has the lowest mean EER (not significant).
- `thesis_build_text_numbers.py`: keys `lrs.*` and `tdbn.*` with their claims; new required
  `--snn-lr-ablation` and `--tdbn-report`. `12_thesis_tdbn_ablation_report.py`: new required `--tables-dir`
  (`tables/tdbn_ablation.csv`). `thesis_rebuild_from_results.sh` runs both.
- CI: `argv` signature (cppcheck) and two `const` locals returned by value (clang-tidy).
  `std::endl` and uninitialised `Job` members in the ablation tool; redundant temporaries in
  `ResidualBlock`; `thesis_profile_audit_gtest` is one ctest
  entry (its 22 000 cases still run, in one process; registering each took CMake over 8 minutes).
- `test_thesis_base_checks.py`: the fixture bases gained the columns and keys `thesis_base_facts.py` reads
  (4 of its tests failed, unseen because CI stopped earlier).
- Table headers: `\hd{...}` prints every header cell in white; only the first cell was white before.
  Appendix: paragraphs past the margin fixed; the blank page before the Haar figure removed.

## 2026-12-18 — thesis: appendix section on the file organisation

- New §A.1 "Organização dos arquivos" (`chapters/11-appendices.tex`): the four places files live
  (repository code/results, thesis folder, databases folder, GridUnesp), the path and naming of one run
  (`dirtree` figures), the file types of a run directory, the 15 run directories of `results/thesis/` and
  the code-revision label of the `.done` markers (commit, `+dirty`, tree hash, threads).
- Every count and revision in it is a `\tn{layout.*}` key from `results_layout()` in
  `thesis_build_text_numbers.py` (profiles, runs = `*_summary.json`, saved models, revision read from the
  `.done` markers / the probe's `probe_status/`; a directory with two revisions is refused). The list
  includes `pftdbn/`, so the rebuild needs those results committed.

## 2026-12-18 — tdBN: running variance unbiased, as in PyTorch

- `ThresholdDependentBatchNormImpl` checked against `torch.nn.BatchNorm1d` / SpikingJelly
  `ThresholdDependentBatchNorm1d`: the training forward, the backward and `running_mean` already matched;
  `running_var` stored the biased batch variance (÷N) where PyTorch stores the unbiased one (÷(N−1)). The
  eval-mode outputs were therefore larger than PyTorch's by √(N/(N−1)) (0.098 % at the thesis DSNN's
  N = 16·32 = 512). Fixed; training mode now refuses N < 2 rows, as PyTorch does.
- `gen_pytorch_refs.py` adds running stats after two training batches and an eval-mode output per tdBN case;
  `PyTorchParityTyped.ThresholdDependentBatchNorm` checks them. The existing reference arrays are unchanged.
- The 2026-12-17 tdBN ablation (pftdbn, job 5376839) evaluated with the biased running variance.

## 2026-12-17 — thesis: one visual style for every generated figure and table

- Shared TikZ styles in `chapters/data/visualStyle.tex` (`fstart`, `fproc` + `\fttl`, `fout`, `fwarn`, `fdec`,
  `fvec`, `farr`, `fthin`), modelled on `images/lifPassoFlow.tex`. Every flowchart (figs. 26, 40, 43, 52, 53, 56-59,
  61-63, 65-73) now has numbered steps with a bold title and is drawn at natural size (the `\scalebox`/`\resizebox`
  wrappers that shrank the text to 82-85 % are gone); the other diagrams (downsampling, aphasia tree, base layout,
  strategy, two-phase pipeline, the six band-energy figures) use the same styles instead of solid-green boxes or
  thin blue outlines.
- `\hac{...}`: an acronym in a blue table header prints white (a plain `\ac` was a black link).
- `images/thesis_plot_style.py`: every matplotlib generator calls `apply()` (Okabe-Ito cycle with the RGB of
  `visualStyle.tex`, DejaVu Sans, Computer Modern math in all plots instead of four); all 13 re-run, their checks
  pass.

## 2026-12-17 — thesis: §2.1.10.2 Hodgkin-Huxley and fig:sparsity with fictitious values

- Thesis figures and tables generated by code (user rule: every figure/plot comes from a script or TikZ;
  exempt only imported figures and the free-hand brain-lobe drawings). New generators in
  `documentation/00-thesis/monography/images/`: `generate_paraconsistent_figures.py` (calculoAlpha,
  betaCalculation redrawn in the original's flow, paraconsistentPlane; the Inkscape beta figure had "-10" vs "10"
  for one C1 value and the two figures disagreed on C2), `generate_haar_wavelet_figure.py` (appendix figure, comma
  decimals, 29,625 no longer truncated, and with `--tables-dir` tables 2-4; tables 3/4 lose their half-signal
  "Sinal" row, which suggested wrong sums), `generate_bptt_figure.py` and `generate_kaiming_figure.py` (write the
  TikZ with computed values; Kaiming drawn to scale for n_in = 64), `generate_band_labels.py` (Hz labels of the
  six band-energy TikZ figures: Mel/Bark from the chapter's own tables, read back and checked; linear = the voice's
  DTWPT level-4 sub-bands; labels no longer cross lines). `generate_membrane_figures.py` rewritten and now the real
  source of figs 32-34 (the PDFs were from a lost 2023 script): Euler of the printed C++ vs the exact solution,
  V(0) = 1 of the text's example, spikes at 58 and 66 asserted. Every generated figure's `\legend` names its
  script. Builder CLAIMs for the new numbers (115 statements, keys unchanged).
- tdBN audit and ablation set-up. tdBN was off in every thesis run (`batch_normalization: "none"` in every DSNN profile since July; the SNN autoencoder has no tdBN at all, though `assert_gradients_were_live()`'s message suggests enabling it). The logs show no harm (DSNN vs ANN twin on the paired cells: median final train loss 0.037 vs 0.025, non-learning folds 9 vs 10, all early fusion in both; epoch spike rates 0.087-0.488; EER DSNN - ANN +0.003 Coretto, +0.006 BIOMEX-DB) but cannot answer generalisation or per-layer silence. Fixed on the way: nothing called `train(false)`, so an enabled tdBN normalised the test batch by its own statistics; new `include/utility/ModelEvalScope.hpp` wraps the Trainer's validation passes and the thesis `evaluate()` (no earlier result affected: tdBN was the only mode-dependent layer and it was off). Tests `thesis_dsnn_eval_mode_gtest.cpp` (with a negative control). Each DSNN fold model now records `test_layer_spike_rate` / `test_layer_silent_share` per LIF layer on its test pass. New phase `pftdbn` (44 profiles, two arms none | tdbn alpha 1, 22 cells x 3 repetitions = 132 units) in the generator, sbatch, warm step and smoke mirror; analysis `12_thesis_tdbn_ablation.sh` + `12_thesis_tdbn_ablation_report.py` with the decision rule fixed before any run (`.wiki/Experiments/Thesis-Per-Fold-Protocol.md` § 7). The smoke mirror was regenerated and picked up the per-signal DTWPT levels of 2026-12-07 it had missed (148 files).
- Ch. 2 §2.1.10.8 (tdBN, `sec:tdbn`) rewritten for a reader new to the topic, problem first. The LIF of `sec:lifImplementado` with constant currents 0,02 / 0,45 / 3 (new figure `fig:tdbnEscala`, `images/generate_tdbn_figures.py`) shows the silent neuron (fixed point I/(1 - beta) ~ 0,1103 < 1) and the always-firing one, and the surrogate derivative there (~0,0585 and ~0,000227 against 5 at the threshold); the "problema da ausência de disparos" is now defined as this text's name (Zheng et al. only say a neuron "may fire no spike"). Batch normalisation is introduced from the z-score of §2.1.9 (lote, gamma, shift, running averages; Ioffe & Szegedy 2015 Alg. 1 and §3.1 checked). The two changes of tdBN (`tab:bnVsTdbn`) are worked on one example, T = 2, B = 2, currents 0, 2, 4, 6 (`tab:tdbnExemplo`): pooled statistics vs BNTT's per-step ones (Kim & Panda 2021 §3.2 checked), and the alpha V_th scale, shown exactly by Y > V_th <=> x-hat > 1/alpha (same value crosses for V_th = 1 and 2; the same x-hat for currents x10). The normal-distribution 15,9 % argument, which counted current values as "neurons that fire", was removed. Folding Linear + tdBN into one Linear at inference is shown with numbers. Notation: scale gamma_k and shift delta_k (Zheng write lambda_k and beta_k; beta is the LIF decay here). Claims checked in the ar5iv text of Zheng et al. 2021 (Eqs. 5-6, alpha = 1 for serial networks, gradient vanishing or explosion, input/threshold balance, folding, Block Dynamical Isometry, more than fifty layers) and the MPBN abstract; the unverified TEBN sentence was dropped. The section states that every thesis experiment keeps tdBN off (`sec:fase01`). The generic Gaussian TikZ figure `images/tdbn.tex` is no longer used. Builder CLAIM `ch2 (sec:tdbn, ...)`.
- Ch. 2 §2.1.10.6 (BPTT, `sec:bptt`) rewritten for a reader new to the topic. It starts from what a gradient
  and a loss are, then carries one example through: a neuron without threshold, V(t) = beta V(t-1) + w x(t)
  (the recurrence of `sec:lifImplementado`), T = 3, beta = 0,5, w = 2, x = (1, 0, 1), target 4. It shows the forward
  pass, g(t) = dL/dV(t) backwards with a perturbation check, dL/dw = sum g(t) x(t) = -1,875 (confirmed by the
  closed form 1,25 x (1,25 w - 4)) and one gradient step (L 1,125 -> 0,8009). It then explains why early steps
  teach less (beta^(T-t); 0,5^15 ~ 0,00003, a silent vanishing gradient), the memory cost of storing every V(t),
  and the spiking case (surrogate derivative, the reset cutting the path: g(t) = dL/dS · dS~/dV + beta (1 - S) g(t+1),
  checked against `LifBPTT::compute_grad_step`). The generic tanh-RNN figure, listing and flowchart were replaced
  by ones for this example: `images/bpttLif.tex` (forward, and with `\bpttbacktrue` the backward pass),
  `listings/bptt.c.tex` (compiled with gcc: it prints V = 2, 1, 2,5, L = 1,125, dL/dw = -1,875, w = 2,1875) and
  `images/bpttFluxogram.tex`. Builder CLAIM `ch2 (sec:bptt, ...)`; it caught a printed-value inconsistency
  (2,7344 squared is 1,6017, not 1,6018), fixed by printing the exact 2,734375.
- Ch. 2 §2.1.10.5 (Treinamento) now says why the thesis uses the surrogate gradient: the spike function's
  derivative is zero except at the threshold (dead neurons); with the surrogate the DSNN and its ReLU twin are
  trained by the same algorithm (same graph, grid and folds, `sec:fase01`), so a difference between them comes
  from the spikes; the SNN-AE encoder must learn from the reconstruction error (reservoirs train only the output,
  STDP uses no output error); R, C and V_th are learned too; and Eshraghian et al. 2023 report STDP behind
  backprop on hard datasets, surrogate gradients in most state-of-the-art direct training, and ANN-to-SNN
  conversion needing many steps and rarely matching the original (quotes checked in the ar5iv text, §4, 4.1,
  4.3.1, 5.3). New label `sec:gradienteSubstituto`.
- Ch. 2: the "Nota de implementação" paragraph became subsection 2.1.10.4 "O neurônio LIF usado nesta tese"
  (`sec:lifImplementado`). It describes, in the order the code runs them (`LifBPTT.hpp`, `Lif.hpp`, checked), the
  leak (beta = e^(-dt/(R C)), exact, against Euler's 1 - dt/tau: 0,8187 vs 0,8 for tau = 5), the input added
  without the R(1-beta) factor of the RC circuit (sympy-checked one-step solution) and why (R, C, V_th train with
  the weights; without the factor tau only changes the leak; same recurrence as snnTorch's Leaky), and the
  strict-threshold spike with reset to zero. A worked example (tau = 5, V_th = 1, I = 0,45) gives 0,45, 0,8184,
  1,1200 and a spike every 3 steps; builder CLAIM `ch2 (sec:lifImplementado)`.
- `sec:lifImplementado` gained three figures next to the text they illustrate: `fig:lifLeakSteps` (the exact
  steps beta^k on the continuous curve, Euler's 0,8^k below it), `fig:lifPasso` (TikZ `images/lifPassoFlow.tex`:
  one step, leak -> input sum -> spike decision, with the numbers of step 3 of the example) and
  `fig:lifStepExample` (input, potential after the sum against the threshold, and the spikes at steps 3, 6, 9).
  Generator `images/generate_lif_implemented_figures.py`; builder CLAIM `ch2 (fig:lifLeakSteps, fig:lifStepExample)`.
- Ch. 2 §2.1.10.2: the LIF paragraph now says what the LIF computes (one variable, 1 at the threshold crossing,
  0 elsewhere) before the sparsity sentence. A Hodgkin-Huxley paragraph (read in Gerstner et al. 2014 §2.2) and
  `tab:hhVsLif` were written, then removed by the author; the sentence pointing to the table was dropped.
- `fig:sparsity` (ch. 2) drew a real Coretto vowel through the SNN-AE input; a concept chapter takes made-up
  values, and the 10-neuron raster that replaced it still did not show what rate coding is. The figure now shows
  three input values (0,05, 0,25, 0,50), each with its spike train over T = 20 steps (blue tick = 1, grey dot = 0)
  and count / 20 giving the value back. The text before it derives the expected counts as displayed equations
  (20 x v = 1, 5, 10; 16 spikes in 60 steps, 44 zeros), checked by a builder CLAIM. SEED 129 is the first seed
  whose draw gives exactly those counts; the generator asserts them, refuses overlapping labels, and no longer
  needs the database. "Fictícios" is not written in the caption (RULE DO_NOT_ANNOUNCE_ILLUSTRATIVE_VALUES).

## 2026-12-17 — thesis: §2.1.9 normalisation opening rewritten and checked against the sources

- Ch. 2 §2.1.9 (`sec:normalizacaoEntrada`) gave the z-score and min-max only in words. It now defines the
  mean, standard deviation, minimum and maximum of a set and gives both formulas as labelled equations,
  `eq:zscore` (padronização; the result is the z-score, the distance to the mean in standard deviations) and
  `eq:minmax` (escala mín-máx), with one example on 2, 4, 4, 6 (z: -1,4142, 0, 0, 1,4142; min-max: 0, 0,5,
  0,5, 1; NumPy-checked).
- The opening now starts from what each stage requires: classifiers trained by gradient need zero mean and
  similar spreads (LeCun et al. 1998 §4.3, p. 9, read in the PDF); the spike codes and the paraconsistent
  degrees need values in [0,1] (rate code = Bernoulli(value) per step, latency = round((1-value)(T-1)),
  checked in `ThesisFeatureExtractionInternal.hpp`). "Normalização" is stated as the umbrella term of this text.
- Corrected against LeCun et al.: the sentence "the large feature's gradient dominates and the small one is
  ignored" and "more stable" are not in the paper; replaced by its own argument (all-positive inputs make the
  weights zig-zag; different scales make weights learn at different rates). Same fix in
  `.wiki/Concepts/Data-Normalisation.md`.
- New table `tab:normalizacaoNaoPorRede`: the normalisation follows the stage's requirement, not the network
  type: the DSNN classifier is a spiking network and gets the z-score (its input is a constant current over
  T = 16 steps, which may be negative); the ANN-AE and PCA use min-max without spikes; the paraconsistent
  evaluation is not a network. (A first version of the table wrongly said the classifiers use no spikes.)
- Wiki: `Concepts/Data-Normalisation.md` gained "Which Normalisation the Thesis Uses Where".
- Why the per-window z-score is not used moved from the end of §2.1.9.2 to the paragraph that introduces the two
  subsections, as a list per stage; it now also covers the AE/PCA input (per-sample normalisation already, but
  min-max because the values must stay in [0, 1]) and the paraconsistent evaluation. Redundant sentences removed
  (RULE NO_RESTATEMENT added to `.claude/commands/clear-portuguese-writing.md`).

## 2026-12-16 — thesis: chapter 2 reorganised so every concept and number is explained before use (pilot)

- Ch. 2 §2.1.5.1 (`sec:dPenalizado`) gained two figures generated by
  `images/generate_dpenalizado_figures.py`: `alfaBetaPlano.pdf` (`fig:alfaBetaPlano`, how (alpha, beta) maps to
  (G1, G2): the square becomes the diamond, iso-alpha and iso-beta lines become diagonals, the constant extractor
  lands on Ambiguidade) and `dPenalizadoLambda.pdf` (`fig:dPenalizadoLambda`, the plane coloured by
  D_penalizado for lambda = 0, 2 - sqrt(2) and 1, vertex values and example 2 labelled); a paragraph explains
  the three panels.
- §`sec:dPenalizado` no longer quotes thesis results (a concept section): the EEG extractor was replaced by two
  fictitious examples, (alpha, beta) = (0,80; 0,20) with D_{1,0} = 0,40 and (0,20; 0,70) with D_{1,0} ~ 1,50
  (behind the constant extractor, ahead of it once penalised: 1,56 < 2). `fig:dPenalizadoPlano` and
  `fig:dPenalizadoLambda` mark only these examples; labels were moved off the diamond (a callout per example in
  the TikZ figure, the example's value under each panel title, contour labels placed on the curve's most
  interior point). The two builder CLAIMs on the EEG extractor became CLAIMs on the examples (mutation-tested).
- Ch. 2 EEG bands: the gamma item said no consensual amplitude source existed. Peer-reviewed sources exist and
  agree: scalp gamma of neural origin can be below 1 uV while head-muscle activity in the same band reaches ~100 uV
  at temporal electrodes (Muthukumaraswamy 2013, doi 10.3389/fnhum.2013.00138); Whitham et al. 2007 (doi
  10.1016/j.clinph.2007.04.027, read in full) measured 10- to 200-fold less power above 20 Hz under neuromuscular
  paralysis (two subjects), ~100-fold at 40-100 Hz, ~6-fold at 25-30 Hz (84% EMG there). The review's "5x at
  40 Hz, 10x at 80 Hz" are not in the 2007 paper and were dropped. Both entries checked on Crossref.
- The band list was checked against the sources read in full: Bidgoly et al. 2020 §2 is its origin (5-100 uV,
  0.5-40 Hz, delta 1-4 Hz highest amplitude, theta < 100 uV, alpha < 50 uV, beta < 30 uV, gamma > 25 Hz lowest);
  Sanei & Chambers 2nd ed. §2.1 (2022, bib year corrected from 2021) confirm alpha < 50 and beta < 30 uV, give
  10-100 uV on the scalp and other band limits (now stated). "Delta up to 350 uV" is in neither source and was
  removed; the Mecarelli (2019) chapters are still unread (PENDENTE kept).
- Ch. 2 §2.1.8 (`subsec:sistema1020`) opened with the brain-region table and no explanation. It now starts with
  the problem (centimetres do not give the same place on heads of different sizes: 18 cm is the top of a 36 cm
  head but 60% of a 30 cm one), the 10-20 answer (percent of nasion-inion and preauricular distances,
  10+20+20+20+20+10 = 100%), the naming rule (letters = region, odd left / even right, z = midline) and only then
  the table, captioned as 10-20 electrodes. New bib entries `jasper1958report` (DOI 10.1016/0013-4694(58)90053-1,
  Crossref lists no author; cited as Jasper's report, as the literature does) and `homan1987cerebral`.
- Ch. 2 §2.1.9 (`sec:normalizacaoEntrada`) read as if the per-window z-score were used. Checked in the code: the
  classifiers get a per-feature z-score fitted on the training rows (`ThesisClassifiersInternal.hpp`); the AE/PCA
  input is min-max scaled per sample (`normalize01`); the paraconsistent evaluation min-max scales each position
  over all samples (`ThesisParaconsistent.cpp`); the per-window z-score is used nowhere. The section now opens
  with a table of these three stages (`tab:normalizacoesTese`), states once that the per-window z-score is shown
  only for contrast and says why it is not used (positions of a feature vector have different units). Also:
  "coluna" -> "posição"; the baseline shift is defined with an example; each worked example sits next to its
  formula, without units, with colours tracking each number (train blue, mean green, s.d. pink, test vermilion);
  the leakage subsection computes what the test value does to the statistics (mean 4,2, s.d. 1,3266, 0,6030
  instead of 0,7071) and `fig:normfitpipeline` shows these numbers in each box. The "metres and kilograms"
  opening and the "free of this risk by construction" sentence were removed.
- Ch. 3 early fusion (item fusão precoce, and the AE-input paragraph) said "176400 + 24576" and "12%" as if
  there were one base. Now both: the EEG is 24576/200976 = 12,2% of the concatenated signal on Coretto and
  28672/72772 = 39,4% on BIOMEX-DB (rate ratio 44100/1024 = 43 on both); a CLAIM pins the arithmetic from the
  measured base facts. Wiki `Experiments/Thesis.md` (handcrafted input row) gives both bases' lengths.
- The thesis-specific part of ch. 2 `sec:vetorAmostra` moved to ch. 3 (`sec:entradaDtwpt`, after the level
  paragraph): what enters the DTWPT (all channels, pre-emphasis, `tab:preenchimentoZeros`), the vector sizes,
  and the stop-on-undefined-descriptor rule. Ch. 2 keeps only the generic definition (descriptors side by
  side, size = groups x 6); it had forward references to ch. 3 and named BIOMEX-DB before ch. 3 introduces
  it. The CLAIMs are relabelled `ch3 sec:entradaDtwpt`, and a third pins 9 x 6 = 54 and 11 x 6 = 66
  (were hand-typed, unpinned).
- `sec:vetorAmostra` said "os seis canais" and gave only the Coretto padding; BIOMEX-DB has 14
  EEG channels (2 s) and a 1 s voice window. The text now gives both bases, and
  `thesis_base_facts.py` measures the channel counts and blob lengths of both bases
  (`base.{coretto,biomex}.{eeg.channels,eeg.channel.samples,voice.window.samples}`); two CLAIMs
  pin the counts and the next-power-of-two padding (24576/28672 -> 32768, 176400 -> 262144,
  44100 -> 65536). Stale BIOMEX rates in the early-fusion comment of
  `ThesisFeatureExtractionInternal.hpp` corrected (comment only).
- Order of ch. 2 §2.1: sub-sampling (now with `eq:nyquist`, f_Nyq = f_s/2, voice 22050 Hz, EEG
  512 Hz) -> wavelet filters (moved up from after the scales: the DTWPT was used 400 lines before
  it was explained; gains `eq:decibel`; the wavelet-packet part now defines sub-band, level L,
  `eq:larguraSubbanda` Δf = f_Nyq/2^L, the 1-to-2^L order and the name DTWPT) -> voice -> scales
  and energies -> paraconsistent engineering.
- Mel and Bark keep the classic text and gain their analytic formulas `eq:mel`, `eq:bark` with
  worked values; cochlea, basilar membrane and critical band are defined where "Bark" first
  needs them. New §"Agrupamento das sub-bandas pelas escalas Mel e Bark" (`sec:agrupamentoEscala`)
  holds the grouping rule, now 1-based (`eq:centroSubbanda` f_k = (k - 1/2)Δf,
  `eq:binEscala` interval = floor(S(f_k)/S(f_Nyq) B) + 1; the clamp in the code never acts) with
  a worked example, `fig:gruposEscala`, `tab:gruposEscala` (0/1-based caption note removed).
  The sample-vector paragraph became §`sec:vetorAmostra`; the log floor ε moved to LFCC.
- §"Aplicabilidade das escalas Bark e Mel ao EEG" rewritten: why a scale merges sub-bands
  (neighbouring centres less than one interval apart), `fig:escalasEegVoz`
  (`images/generate_scale_eeg_figure.py`) and `tab:intervalosEegVoz`; the claim now has its
  real scope, levels 1 to 4 (at 5 and 6 there are more sub-bands than intervals). The
  "linearidade" metric, `tab:escalaValores` and `tab:particaoEspectral` are gone (the EEG power
  references now point to `tab:potenciaEeg`, whose sub-bands are numbered from 1). The Phase 00
  cross-check, `lst:escalaEeg`, `fig:escalaEegFlow` and the tie note moved to ch. 3 (Fase 00).
- §`sec:dPenalizado` rewritten in the style of §2.1.5: the constant extractor computed step by
  step, the range of D_{1,0} (0 to 2), the real EEG-pronounced extractor of smallest D_{1,0}
  (1,4188 > √2: every EEG-pronounced extractor is behind a constant one), `fig:dPenalizadoPlano`
  (TikZ, `images/dPenalizadoPlano.tex`), the vertex table, then λ = 2 - √2 and three examples.
  The collapsed-autoencoder incident moved to `sec:snnAeFrReg`; the discarded alternative metric
  was dropped (development history).
- Builder (`thesis_build_text_numbers.py`): `scale_bins(level, signal)`; keys `<prefix>.g1/.g2`
  for every Phase 00 row; new claims pin `tab:intervalosEegVoz`, the EEG level-1-to-4 scope, the
  worked Bark example and the D_{1,0}/D_penalizado arithmetic of the EEG case; the four "ch2 frame
  test" claims relabelled ch3 (ch. 2 no longer prints those numbers). 102 claims hold.
- Rules behind it: `.claude/commands/didactic-explanation.md` (long-form text: linear reading)
  and `.claude/commands/clear-portuguese-writing.md`.

## 2026-12-08 — thesis: every numeric example and count shown as displayed equations

- Worked examples (pre-emphasis, octave loss, the six descriptors, vector sizes, ln(eps), LFCC
  centres, DCT, scale linearity, F/beta/G1/G2, D_penalizado, standardization, LIF exact vs
  Euler, surrogate gradient, BPTT sum, tdBN, firing-rate gradient, Kaiming bound, residual,
  learning-rate scale, appendix L2/decay/sparsity/firing-rate) and design counts (ch. 3 and 4
  configuration, fold and vector-size products, Welch frequency spacing) moved from inline math
  in paragraphs to unnumbered `align*`/`equation*` blocks, one step per line. Every number
  re-checked with NumPy from the printed rounded values.
- Fixed while re-checking: 5(1 - e^{-0.2}) is 0.9063, not 0.9066 (and 5 x 0.1813 gave 0.9065);
  5 x 0.3679 is 1.8395, so the surrogate example now shows 0.36788; entropy slices printed to
  4 decimals (with 3, -p4 log2 p4 gave 0.195, not the 0.197 the text printed).

## 2026-12-08 — thesis: one Portuguese term per concept for "bin"

- "bin" had two senses in the thesis and "grupo" had two more. Now: the B = 24 (Bark) / 20 (Mel)
  equal slots of eq:binEscala are "intervalos" (the equation reads `intervalo(p)`); "grupo" is
  only an occupied interval; the Welch spectrum points read by the autoencoders/PCA are
  "frequências k = 1 a 256 do espectro" (k = 0, DC, dropped; k x 86.13 Hz voice, k x 2 Hz EEG),
  no longer "bins" (listing/flowchart) or "bandas" (ch. 3). The other "intervalo" uses nearby
  (classic Mel table, [0, f_Nyq]) became "faixa". ch. 2 + 3, listings escalaEeg/aeEntrada,
  flowcharts escalaEegFlow/aeEntradaFlow, and the scale-groups figure labels
  (`scripts/analysis/thesis_scale_groups_figure.py`, regenerated). Code and wiki keep "bin".

## 2026-12-08 — thesis: a flowchart and a pseudocode for every programmed test

- Each test the thesis describes to justify a value or a choice now has a pseudocode
  (`listings/<name>.c.tex`, simplified C, read against the script or C++ that ran) and a TikZ
  flowchart (`images/<name>Flow.tex`, the visualStyle flow colours): DTWPT level choice, frame
  test, Bark/Mel on EEG, Coretto base check, BIOMEX-DB rule and verification, autoencoder input
  reference, ranking stability, DSNN controls + verification scoring, LPC whisper, Praat
  calibration, identity pilot, verification-margin test, WORLD grid, inference energy, corrected
  t + Holm, level effect on the EER (16 pairs; ch. 2, 3 and 4).
- tab:gruposEscala states its 1-based numbering against eq:binEscala's 0-based bins.
- Found while writing them: the Coretto count comparison against the paper's Tables 3-4 and the
  BIOMEX-DB verifier mutation test had no versioned script. Now they do:
  `scripts/data/coretto_verify_paper.py` (330 cells, transcription checked against the printed
  totals, one declared difference checked every run, stamp `<db>.paper-verified`, which
  `thesis_base_facts.py` now reads instead of a typed constant; new keys
  `base.coretto.paper.{cells,trials}`) and
  `test_biomex_convert.py::test_the_verifier_catches_a_swapped_voice_a_changed_label_and_a_swapped_epoch`.

## 2026-12-07 — frame test results; thesis text on frames and deltas

- `p00frm` (GridUnesp array 5356651, 100/100 units, 1242 result files) brought home: the window
  arm is byte-identical to Phase 00; same winner in the three arms, window < frames < frames + Δ.
- `thesis_build_text_numbers.py`: `frames()` (keys `frm.*`: per-arm best/median, paired counts,
  family bests, speaker subsets, vector sizes, frame geometry), 4 claims; scale-grouping keys
  `scale.voice.*` and the tab:gruposEscala claim. New `scripts/analysis/thesis_scale_groups_figure.py`.
- Thesis: ch. 3 `sec:quadrosDtwpt` (design, result, caveats); ch. 2 p. 34 justifies the absence
  of Δ by the measurement; Mel formula credited to Makhoul & Cosell (1976); BFCC sources
  (Hermansky 1990, Rajnoha & Pollák 2011), figure + table of the Bark/Mel groups.

## 2026-12-07 — per-fold phases re-run at the per-signal levels; thesis text on the levels

- perfold (300/300) and pfbiomex (144/144) re-run at revision 4f2a2e6e: non-EEG-handcrafted
  units identical to level 4 except timing; significance (`10_`, `11_`) redone, one flip (BIOMEX
  per-fold DSNN vs cosine, pronounced EEG, unseen: p_Holm 0.0014 -> 0.131).
- `thesis_build_text_numbers.py`: `levels()` (keys `lvl.*`: the sweeps, the probe, the chosen
  level), `eeg_level_effect()` (keys `lvl.eer.*`), per-fold selection keys
  `<prefix>.sel.<group>.{choices,mode.choices,others,others.n}`; new required args
  `--level-profiles`, `--level-results`, `--eeg-level-effect`; claims for the level choice and its
  EER effect; the BIOMEX EEG selection claim now allows the cepstral variant (84/90 folds chose
  the winner). New `scripts/analysis/thesis_eeg_level_effect.py` (level-4 EER read from git
  8f362c196); `thesis_eeg_band_power.py` measures the 0-64 and 0-128 Hz sub-bands.
- Thesis: ch. 3 (`08-proposedApproach.tex`) `sec:nivelDtwpt` (the measurement in four steps, table
  `tab:niveisDtwpt`, the choice, the re-run, the leakage caveat); ch. 4 `sec:nivelEer` (EER
  rises on Coretto, falls on BIOMEX-DB); ch. 2, introduction and conclusions use the per-signal
  levels; ch. 4 Q2 (on EEG the non-cepstral category now wins in the mean too).

## 2026-12-03 — phase01 and biomex re-run at the per-signal levels

- GridUnesp arrays 5351603 (phase01, 426/426) and 5351604 (biomex, 144/144), revision 4f2a2e6e.
  Every unit that does not read an EEG handcrafted extractor is identical to the level-4 run
  except the train_ms/infer_ms columns; the 28 + 6 EEG handcrafted profiles change.
- Significance (`03_`, `04_`) redone: 18 phase01 and 7 biomex families change, no verdict flips.
  Phase 00's lower EEG D_penalized does not carry to the Coretto EER: most EEG cells rise (DSNN
  pronounced dependent 0.2665 -> 0.3028), a few fall (cosine imagined dependent 0.2746 ->
  0.2456); all six BIOMEX-DB EEG cells fall (cosine dependent 0.3357 -> 0.3102).

## 2026-12-03 — Phase 00 re-run at the per-signal levels; full tree regenerated

- Phase 00 re-run on GridUnesp (array 5351481, revision 8f362c19, 275/275): all 1650 ranking
  CSVs byte-identical to their references (voice and EEG AE/PCA to the level-4 Phase 00, EEG
  handcrafted to `p00lvle` at levels 2/3). Winners unchanged in configuration
  (haar/lfcc/c1 for every signal); EEG D_penalized pronounced 1.57877 -> 1.49205 (L2), imagined
  1.51282 -> 1.46582 (L3); EEG winner rank 1 in 15/15 subsets (LOSO and fold).
- Tree regenerated with the new winners: 148 profiles change (phase00 92, phase01 28, biomex 6,
  perfold 16, pfbiomex 6), every one an EEG extractor; WORLD and pilot profiles identical.
  `biomex/coretto_phase00_winners_frozen.json` re-frozen before the BIOMEX-DB re-run.

## 2026-12-02 — Per-signal DTWPT level; Phase 00 regenerated alone

- `00_thesis_generate_profiles.py`: `DTWPT_LEVEL = {"voice": 4, "eegpron": 2, "eegimag": 3}`,
  each signal's minimum in the level sweeps (`p00lvl`, `p00lvle`, probe array 5351390 up to the
  jitter limit: voice L11, EEG L8). `handcrafted()` has no default level any more. Phase 00's 92
  EEG handcrafted profiles change; the per-fold EEG candidates follow.
- The tree is `--phase00-only` until Phase 00 is re-run and re-ranked: phase01, biomex, pilot,
  WORLD and per-fold profiles are out of it. `GeneratedTree` accepts that state only when the
  manifest declares it and names no winners or calibration, and then checks the tree is the
  generator's Phase 00 + level-sweep output. New test
  `LevelSweepProfiles.test_each_signal_uses_the_level_its_sweep_chose`.
- Every phase that reads an EEG extractor is re-run whole at one revision (phase00, phase01,
  biomex, perfold, pfbiomex); WORLD phases read only the voice winner.

## 2026-12-01 — DTWPT: no whole-signal copy per packet

- `WaveletTransformResults::get_wavelet_packet_transforms` took the transformed signal by value,
  so extracting the 2^L packets of a level-L transform copied the whole signal 2^L times
  (O(N·2^L)). It now takes `const std::vector<double>&`. Voice haar/lfcc/c1 at level 9: 515 s →
  29 s. Output byte-identical (Phase 00 at levels 4 and 7, old binary vs new). Needed to probe
  DTWPT levels above 6.

## 2026-12-01 — DTWPT level sweep profiles; Phase 00 is machine-dependent

- `p00lvl` ran (array 5350215, 920/920): level 4 reproduces the committed Phase 00 byte for
  byte; voice confirms level 4 (bracketed); the EEG improves at every step down (L3 best, 30/30
  subsets), so `p00lvle/` adds the EEG at levels 1-3 (276 profiles, level 3 = bridge between
  deploys), `THESIS_PHASE=p00lvle --array=0-59`.
- `00_thesis_generate_profiles.py`: `phase00_levels()` writes `profiles/p00lvl/`, every
  handcrafted Phase 00 configuration at DTWPT levels 3, 4, 5 and 6 (920 profiles; level 4 was a
  fixed default, never justified). `thesis_gridunesp.sbatch` accepts `THESIS_PHASE=p00lvl`
  (`--array=0-199`, whole profiles). Tests: `LevelSweepProfiles`; the audit gtest covers them
  (16179 tests). Local smoke: no undefined descriptor at any level.
- Found while timing it: `p00_hc_haar_lfcc_c1_voice` on the desktop gives alpha 0.36735 vs the
  committed 0.36706 (GridUnesp array 5323830). Same with the current binary, the results
  commit's binary (734bd7ff2), no dataset cache and one thread: the CPU (`-march=native`) moves
  the fourth decimal even for the handcrafted extractors. The reproduction guide § 6.8 said they
  were bit-identical anywhere; corrected.

## 2026-12-01 — Category 2: the logarithm floor is declared

- `extract_handcrafted` (cepstral): the `1e-10` added to each group energy before the logarithm
  was a literal in the expression; it is now the declared, documented constant
  `kLogEnergyFloor = 1e-10`. A zero energy is a valid measurement (digital silence, a band above
  the content of an upsampled recording) and gets ln(1e-10) = -23.03, a moderate floor (the
  smallest positive double was tried and rejected: ln(4.94e-324) = -744.44 would make one silent
  group an extreme outlier). The value is unchanged, so `thesis_features` output is
  byte-identical to the code that produced the committed results (checked on
  `p00_hc_haar_mel_c2_voice` and `p00_hc_daub10_lfcc_c2_eegimag`). New: a negative or non-finite
  energy throws `std::domain_error` naming the group. Measured size of the floor's effect on
  real data: at most 3.3e-7 absolute / 5.4e-5 relative on the voice cepstral columns,
  2.2e-9 / 1.1e-7 on the EEG; no group energy was zero.
- Tests: `ThesisCepstral.IsTheDctOfTheLogEnergiesPlusTheDeclaredFloor`,
  `ThesisCepstral.ZeroEnergyGroupHasTheLogOfTheDeclaredFloor`, `ThesisCepstral.NonFiniteEnergyThrows`.
- Thesis text: ch. 2 descriptors rewritten (one notation c_0..c_{M-1} shared with the energy
  equation, every variable defined, a "how to read" for entropy and Teager, each worked example
  right after its definition).
- Thesis text: Category 2 described as N energies replaced jointly by N cepstral coefficients
  (each mixing all groups), the six descriptors named, the categories as nested items.

## 2026-11-30 — thesis page-by-page review (pages 21-25)

- Text-mode labels renamed in the generators: "frases vistas / frases não vistas" →
  "estímulos vistos / estímulos não vistos" (`thesis_build_phase01_auth_tables.py`
  `TEXT_LABELS`, two prose checks in `thesis_build_text_numbers.py`, tests). No Coretto item is a
  phrase (5 vowels, 6 command words). Tables regenerated by `thesis_rebuild_from_results.sh`;
  after normalising the label every removed line has an identical added line (no result moved).
- Thesis: ch. 1 rewritten for clarity (gap, simulated dysphonia and its basis, objectives,
  research questions with the terms defined first, contributions, structure); ch. 3 gains the
  three-base comparison table, the KaraOne section (why it was not used: no documented voice-EEG
  alignment, inconsistent participant count) and the cosine control as an ablation with its
  references (Dehak 2011, Variani 2014); the defects appendix and the history narrations are
  removed (appendix letters shift: reproducibility is now A).
- `documentation/00-thesis/monography/pendencias-revisao.md`: open items found in the review
  (P1: the verification embedding is the output layer, Variani uses the last hidden one; cost of
  checking it).
- Thesis figures are vector PDFs. New generators in `documentation/00-thesis/monography/images/`:
  `generate_preemphasis_figure.py` (ch. 2 pre-emphasis), `generate_wavelet_flatness_figure.py`
  (`daubechies.pdf` / `noMaximallyFlat.pdf`: db31 vs discrete Meyer, 62 coefficients each, from
  PyWavelets), `generate_lif_spikes_figure.py` (`neuronSpikes.pdf`: a LIF simulation of the
  ch. 2 membrane equation, replacing a third-party screenshot), `generate_sparsity_figure.py`
  (`sparsity.pdf`: the SNN-AE input of a real vowel under `poisson` coding, T = 16).
  `simulatedDysphonia.pdf` is no longer rasterised. The old PNGs stay for the article and slides.
  PyWavelets installed in `~/.venv` (figure generation only).

## 2026-11-26 — reproducing the thesis: one guide, one command

- `.wiki/Tutorials/Reproducing-the-Thesis.md` (Tutorial 3): from a clone to the thesis numbers,
  step by step, in two paths: A rebuilds every derived file from the committed results, B runs
  the experiments again (order, commands, measured costs, how close a run on other hardware
  comes). Every script, result folder and ch. 9 table is listed with what writes and reads it.
- `scripts/pipeline/thesis/thesis_rebuild_from_results.sh`: path A in one command (calibration
  re-check in a scratch folder, ranking, profiles, tables, significance, WORLD analyses, base
  facts, text numbers, PDF), then every rebuilt file against git through
  `thesis_compare_rebuild.py` (byte-identical, or JSON within a stated relative tolerance with
  named wall-clock keys ignored; 7 tests in `CompareRebuild`). `--check` exits 1 on a different
  result, `--no-calibration` skips the ~50-minute re-check. Measured 2026-11-26: `REPRODUCED`;
  every file byte-identical except `world_floor.json` (16th digit, summation order) and the
  calibration's wall-clock `seconds`; steps 2-11 about 5 min, the calibration 48 min on an idle
  machine (1 h 47 min on a busy one). A second calibration run with `split_request`: identical.
- `run_thesis_profiles.sh`: the automatic post-processing after a clean Phase 00 called
  `00_thesis_generate_profiles.py --winners` without the `--calibration` it requires, so it
  stopped with an error; it now passes it (the calibration runs before Phase 00).
- Wiki: the documented `01_thesis_phase00_rank.py` commands (Running Thesis Profiles § 2, the
  Re-run Runbook smoke) lacked the required `--stability-out`; stale statements fixed (Re-run
  Runbook current state, Thesis Document's per-fold tables "not yet in the text").
- `documentation/00-thesis/monography/README.md`: the folder map of the thesis. Thesis appendix B
  names the two reproduction paths and the rebuild script. Links from the root README, the wiki
  Home, Getting Started, `documentation/README.md`, the experiment README and `scripts/README.md`.
- `thesis_grid_status.py`: the unit column is as wide as the longest unit name shown, never cut
  (a split phase's `.rep<N>` suffix was cut off at 36 characters).
- `05_thesis_dysphonia_calibration.py` stopped in its verification pass
  (`unknown parameters ['break_kind']`): since the C++ binding moved to
  `scripts/lib/thesis_dysphonia_lib.py` (238617afc, 2026-11-16) it refuses any parameter it does
  not know, and the voice-break levels still passed their kind among the numeric parameters.
  The committed `calibration.json` predates that move (438c38df6), so nothing of record changed;
  the script had simply not run since. Found by the first run of the rebuild script.
  The split now lives in the binding, `thesis_dysphonia_lib.split_request` (strict: a
  voice_breaks request must name a known kind, any other profile must not carry one), and CI
  tests it (`DysphoniaRequestSplit`, no Praat or compiler needed), so the calibration cannot
  rot unseen again.
- `import_mat_dataset_to_sqlite.py`: the usage line named an old path (`scripts/` instead of
  `scripts/data/`) and went to stdout.
- CI (clang-tidy 21, `bugprone-unchecked-optional-access`): 7 optional accesses after an
  `ASSERT_TRUE(x.has_value())` in `thesis_per_fold_gtest.cpp` and `thesis_protocol_gtest.cpp`
  now use the `if (!x.has_value()) { GTEST_FAIL() << …; }` form the rest of the suite uses
  (clang-tidy does not read the gtest macro as a check). They came in with the per-fold branch,
  which reached CI only at the merge.

## 2026-11-26 — pfbxworld results; the thesis text quotes the per-fold protocol

### Results

- `pfbxworld` (job 5345820): 270/270 units, mean 11.3 h, max 13.9 h, ~3 063 CPU·h, peak 9.3 GB.
  `08_thesis_world_analysis.py --protocol per-fold --bases coretto2017,biomex2021`: WORLD Part B
  on BIOMEX-DB 0 of 84 significant (c058f4978).

### Thesis text (`documentation/00-thesis/monography/`)

- `thesis_build_text_numbers.py` reads both protocols: new required `--perfold-*` and
  `--pfbiomex-*` arguments; keys `pf01.*`, `pfsig.*`, `pfbx.*`, `pfbxsig.*`, `world.pf.*`,
  the stability of the folds' choices (`*.sel.*`) and per-fold minus fixed EER
  (`pf01.vsfixed.*`); claims of sentences that left the text removed, per-fold claims added
  (79 hold); `TextNumbersPerFold` tests (ea4a03cb9).
- Ch. 8-9: the per-fold protocol is the method and the primary result; new sections on what
  the folds chose and on the comparison with the fixed configuration (which keeps the
  CV-scheme and standardization ablations); BIOMEX-DB replication freezes the method, not
  the choices; Phase 01 flowchart, listing and pipeline figures redrawn (19ae511f2).
- Ch. 10, both abstracts, the ch. 7 state-of-the-art rows and appendix B on the per-fold
  numbers; `issues.md` item 5 resolved (77b73d98f).
- Fourth independent read of the whole PDF (`opencode/big-pickle`, 9 chunks): 18 corrections
  checked against the sources, the tables and the code. Statements the data contradicted: the
  EEG beats the voice only with the handcrafted extractor and standardized features; the
  folds' unanimous EEG choice covers the grid and controls, not the AE/PCA comparison arms; the
  handcrafted-vs-automated gap is 8.7-10.1 times the winner's sigma_loc (keys
  `p00.gapratio.min|max`); the BPTT listing's gradient of W lacked the output term; decoupled
  weight decay is not equivalent to L2 under Adam; the latency bound applies to the spike
  instant, not to the frame mean. 4 new claims (83 hold). Record in `issues.md`.
- Findings that changed: on Coretto no verdict; against the fixed configuration the voice
  EER falls and 7 of 8 fusion cells rise; the handcrafted extractor is ahead on voice and
  overt-speech EEG, PCA on imagined-speech EEG (lowest EER, unseen phrases); on BIOMEX-DB
  late fusion vs voice is no longer significant and unseen phrases significantly worsen
  voice and late fusion (Mann-Whitney, optimistic).
- `monografia.pdf` regenerated.

## 2026-11-19/25 — per-fold runs, tables and tests; thesis job monitor

### Results (`results/thesis/`, committed with the fold models)

- `perfold` (job 5331068, 300/300 units): no declared significance family changes its verdict
  against the fixed configuration; EEG chose the fixed winner in every fold, voice chose 8
  distinct extractors over 15 folds (f619bf648).
- `pfbiomex` (jobs 5335100 + 5338456, 144/144): four families change verdict (c1e4ecf1e).
- `pfworld` (job 5345042, 150/150): Part B (EER) 0 of 140 tests significant, as with the fixed
  configuration (657f8da3c).
- `pfbxworld` (job 5345820, 270/270, 2026-11-26): Part B on BIOMEX-DB 0 of 84 significant (min
  p_holm 0.716), as with the fixed configuration (c058f4978).

### Analysis scripts (`scripts/pipeline/thesis/`)

- `thesis_build_phase01_auth_tables.py` and `thesis_build_biomex_tables.py` take a required
  `--protocol fixed|per-fold`; per-fold writes `perfold_*.csv` (adds `_selection` and
  `_vs_fixed`) and `pfbiomex_*.csv`; the fixed tables are byte-identical (f619bf648, c1e4ecf1e).
- `10_thesis_perfold_significance.sh`, `11_thesis_pfbiomex_significance.sh`: the declared
  families of `03_`/`04_` on the per-fold names; `thesis_cross_profile_significance.py` pairs a
  per-fold profile on its flat outer folds.
- `08_thesis_world_analysis.py --protocol per-fold --bases ...`: Part B only (a profile has no
  single extractor for the margin); writes `world_eer_perfold.csv`, `sig_pf*world_*.csv`.
- `thesis_grid_status.py` + `thesis_grid_watch.sh`: one ssh session, per job units done/failed
  and a job bar counting folds, per task folds, bar, measured pace per fold, time left, memory
  and limit warnings; markers from another deploy are flagged (de979e3d5, d576a52cd, e30d1e903,
  50cb794f9).
- `thesis_gridunesp.sbatch`: `--mem=16G` (pfbiomex degraded-voice units peaked at 9.3 GB and were
  killed at 8 GB, 423acdf4a); pfbxworld documented as `--array=0-269`, one unit per task (a unit
  takes ~11 h, 93a8a4739).

### Documentation

- Measured per-phase costs (Running Thesis Profiles), the per-fold branch of the results-to-text
  chain (Thesis Document), the thesis rules of the GridUnesp guide (cache warm-up, no redeploy
  mid-campaign, 16 GB, the monitor), the protocol page's status, the Home index.

## 2026-11-18/19 — per-fold protocol; feature cache

### Thesis experiment (`src/experiments/thesis/`)

- Per-fold protocol (pre-registered in `.wiki/Experiments/Thesis-Per-Fold-Protocol.md`), inside
  the binary: a profile's `selection` block makes every outer fold rank the Phase 00 candidates
  by $D_{pen}$ on its own training speakers, search a 36-point classifier grid with an inner
  4-fold split, refit the winner and score the test speakers once (`ThesisPerFold.{hpp,cpp}`;
  c98d187d8, bed1f603d). Outputs: `"protocol"` in the summary, `fold_models[f].selection`,
  `e05_<tag>_selection_{extractors,grid}.csv`.
- New profile directories `perfold/` (100), `pfbiomex/` (48), `pfworld/` (150), `pfbxworld/` (90);
  every fixed-configuration profile now declares `"selection": {"enabled": false}`.
- `FeatureDiskCache` and `thesis --warm-feature-cache` (271cbb5b1): the handcrafted candidates of
  each data view are computed once and read by every per-fold unit; key = revision + data
  fingerprint + signal + extractor block, checksummed, atomic writes; a miss in read mode stops.

### Cluster scripts

- `thesis_gridunesp.sbatch`: phases `perfold`, `pfbiomex`, `pfworld`, `pfbxworld` (read the
  cache), `THESIS_UNITS` for a trial run of named units (74b805873).
- `thesis_warm_feature_cache.sbatch`: the warm array, 11 data views.
- First runs: timed debug units (2026-11-18, deploy 74b80587), warm array 5331039 and `perfold`
  array 5331068 (2026-11-19).

### Documentation

- Running Thesis Profiles § 10 and § Feature cache, Re-run Runbook, the thesis README, the
  scripts README and How-To-Change-Anything describe how to run and change the per-fold protocol.

## 2026-11-17 — full read of the thesis; WORLD grid results; floor test

### Thesis text (`documentation/00-thesis/monography/`)

- Full read of the PDF; findings in `issues.md` § "Leitura integral do PDF", corrected in three
  commits: group A (8280b0599, the text describes the method that ran: the six descriptors per
  sub-band group, how Mel/Bark/LFCC/MFCC/BFCC are realized on the DTWPT groups, the DSNN readout
  as the mean of the logits over T), group B (3ab195841, statements no stronger than the data:
  energy *estimated* from counted spikes, non-significance not read as equivalence, the
  replication as one round without re-selection) and group C (b7065ecdf, form and bibliography).
- Items only the author can close are marked `\pendenteMarca{[PENDENTE: …]}` (e6bc63aa9): catalog
  record, examining board, defence date, dedication, acknowledgements, epigraph, the source of
  the Mel formula, the Mastrangelo (2019) chapter, the Web of Science record, the Fig. 48 image.
- `\dec` (tables read from CSV) prints a true minus sign.

### Changed — generators

- `thesis_build_text_numbers.py` takes a required `--profiles-manifest`: the profile counts the
  pipeline figure quotes (`pilot.n.total`, `world.n.co`, `world.n.bx`) are counted from
  `profiles.manifest`, and a missing or empty set is refused.
- `thesis_build_phase01_auth_tables.py` labels the extractors of `tables/phase01_extractors.csv`
  as the Phase 00 tables do ("Haar + Linear (c1)", "ANN-AE (base)", "PCA (k = 8)"); an unknown
  size or model is refused.
- `ThesisDsnnClassifier.hpp` and `Experiments/Thesis.md`: the readout is described as what the
  code computes, the mean over T of the final `Linear`'s output (analog logits), not a spike count.

### Fixed — CI

- CI's cppcheck 2.19 (Ubuntu 26.04) reports `constParameterReference` on `row_pointers` in
  `VoiceDysphonia.cpp` (WORLD writes through the returned pointers); suppressed on that line with
  the reason (5ad6874c7, whose message says 2.13 by mistake). CI green on b7065ecdf.
  `Guides/Static-Analysis.md` records the case.

### Added — WORLD grid results and the floor test

- Coretto grid (array 5328285, 150 profiles) and BIOMEX-DB grid (array 5328575, 90 profiles, on
  the rebuilt base), Part A features (`results/thesis/world_margin/`) and
  `08_thesis_world_analysis.py` → `results/thesis/world_analysis/`. Coretto: 9 of 14 levels move the
  per-utterance margin beyond resynthesis; BIOMEX-DB: none, so no level replicates; EER: 0 of 224.
- `09_thesis_world_floor.py` (rule committed first, 1fd75d377): the BIOMEX-DB null is not a
  floor effect, r = +0.14, p = 0.218, of the sign opposite to the prediction.
- BIOMEX-DB replication re-run on the base without the 3 WORLD-unanalysable pairs (array 5328574,
  6294 pairs): EERs moved by at most 0.0053; every prose claim holds.
- Thesis ch. 8–10, abstract and appendix B updated with generated numbers (`world.*` keys).

## 2026-11-16 — WORLD grid profiles; BIOMEX-DB leaves out 3 voices

### Added

- The WORLD dysphonia grid, its analysis rule committed before any run (438c38df6):
  `profiles/world/p01w_*` (Coretto, 5 voice-reading sources x 2 scopes x (control + 14 levels) =
  150) and `profiles/bxworld/bx01w_*` (BIOMEX-DB, 90). Every level is read against the control of
  its own cell. The generator takes `--calibration` (its sha256 goes in the manifest);
  `thesis_gridunesp.sbatch` gains `THESIS_PHASE=world` (0-149) and `bxworld` (0-89), one whole
  profile per task (31b0235b8: the extraction and resynthesis run once per profile).
- `scripts/data/world_voicing.py`: which voices WORLD's Harvest cannot analyse.

### Changed

- BIOMEX-DB leaves out the 3 voice windows Harvest finds unvoiced (M006 "siete", two short M014
  "seis"; `biomex_to_sqlite.py UNANALYSABLE_VOICES`); `biomex_verify.py` rebuilds each and requires
  the WORLD path to refuse it and to accept every stored voice. The base has 6294 pairs; the other
  pairs are byte-identical.

### Fixed

- `gridunesp_deploy.sh` resumes a base upload a dropped connection interrupted (`--partial-dir`),
  so a job never opens a truncated base.

## 2026-11-15 — WORLD dysphonia profiles, Praat calibration, identity tests

### Added

- `degradation.profile` selects the voice-degradation generator: `whisper_mix` (the previous one)
  or the WORLD profiles `resynthesis_control`, `rough`, `tremor`, `voice_breaks`, `diplophonia`
  (`VoiceDysphonia.cpp`; WORLD vendored at c794856b). Each profile declares only the keys it reads.
  The 64 manifest profiles with an enabled degradation now declare `whisper_mix`, which changes
  their config fingerprint (map in `Experiments/Thesis-Profile-Fingerprints.md`).
- `thesis_voice_dysphonia_gtest`: closed-loop calibration on a synthetic vowel, control
  transparency, determinism, concurrency, refusals.
- `05_thesis_dysphonia_calibration.py`: the rough/tremor requests calibrated on 134 real vowels,
  measured with Praat 6.1.38 (Parselmouth 0.4.7) → `results/thesis/dysphonia_calibration/`.
- Identity pilot (`profiles/pilot/`, `06_thesis_identity_pilot.py`, rule committed first):
  INCONCLUSIVE (15 dependent EER pairs cannot reach the ±0.01 margin).
- Powered identity test (`tools/thesis_features`, `07_thesis_identity_margin.py`, rule committed
  first): `resynthesis_control` is NOT transparent (margin shift −0.0976 against the whisper l25
  yardstick −0.0273). Every WORLD profile is therefore read as "profile minus control".
- Proposal page `Experiments/Thesis-Voice-Degradation-Proposal.md` (decisions, rules, results);
  bibliography: Praat, Parselmouth, WORLD, Kreiman and Gerratt 2005, Englert et al. 2017.

## 2026-11-14 — every data base in one directory

### Changed

- The bases moved from `~` into `~/Documentos/academico/UNESP/doutorado/databases` (the directory the Meeting01 corpora were already
  in): `database.sqlite` with its `.e05dscache` caches and `.mirror-verified` stamp,
  `biomex.sqlite` with its `.verified` stamp (sha256 re-checked after the move), `coretto_zenodo/`
  and `biomex/`.
- All 945 thesis and paraconsistentGA profiles read `dataset.root` from there (only that line
  changed in each; the profile generator and the smoke-profile maker produce the same tree, and
  `profile_audit` still passes). `paraconsistent_ga_gtest` pins the new path.
- Scripts that download, convert or verify a base default to that directory
  (`scripts/data/databases_dir.py`): `biomex_download.py`, `biomex_to_sqlite.py`,
  `biomex_verify.py`, `biomex_inventory.py`, `coretto_verify_mirror.py`, `thesis_base_facts.py`,
  `thesis_ae_input_reference.py`; an explicit path on the command line still wins.
  `ensure_datasets.sh` already used it.
- `gridunesp_deploy.sh` sends the thesis bases to `~/Documentos/academico/UNESP/doutorado/databases/`
  on the cluster (created if missing) instead of `~/`. **The next thesis deploy re-sends them**
  (about 2.3 GB + two 1.6 GB caches + 1.8 GB), and the copies at the cluster's `~/` are no
  longer read.
- `scripts/testing/test_databases_dir.py` (run by CI) keeps the directory equal in the helper,
  the generator, the deploy script and `ensure_datasets.sh`, and checks every tracked profile.
- `biomex/` was deleted after the new base was verified (see below): `biomex.sqlite` plus its
  stamp are all the thesis reads; to regenerate it, run `biomex_download.py` again.

### Added — the six excluded BIOMEX volunteers are in the base, flagged, never processed

- `biomex.sqlite` format `thesis-paired-v2`: `speaker.excluded` (0/1) and `speaker.excluded_reason`.
  F007, M001, M007, M010, M018 and M024 are stored as speakers 46..51 with 560 pairs (M001 and
  M007 get none: two complete recordings with nothing to choose between, and a 1.96 s digit
  gap), each reason saying why the strict rule dropped them and what could still be paired.
- Every reader selects `excluded = 0`, with a comment on why: `ThesisDataset.cpp` (`load_paired`),
  `biomex_verify.py`, `thesis_base_facts.py`. The strict rule is unchanged, and so are the kept
  ids (speakers 1..45, pairs 1..6297): the 6297 kept pairs are byte-identical to the previous
  base (sha256 of every row compared), the stamped facts (`results/thesis/base_facts.csv`) are
  byte-identical, and the verifier passes again (6297 equal, 0 differences; new stamp sha256
  `2a4aaf29…`). **The next thesis deploy re-sends this `biomex.sqlite` to the cluster.**
- Tests: C++ `ExcludedSpeakersAreNeverRead`; `test_biomex_convert.py` (excluded volunteers stored,
  flagged, numbered after the kept, ambiguous session gets no pairs) and
  `test_thesis_base_checks.py` (an excluded speaker's pair must not move any fact).

## 2026-11-14 — loaders tests: no hard-coded path, no skip

### Changed

- `loaders_gtest` held seven tests of real corpora that read `/home/<user>/Documentos/...` and
  called `GTEST_SKIP()` when it was absent, so in CI all seven "passed" as skipped. They moved to
  `loaders_corpus_gtest` (suites `CorpusFsdd`, `CorpusAudioMnist`, `CorpusMitBih`,
  `CorpusEegmmidb`, `CorpusSiena`): the data root is `NN_TEST_DB_ROOT`, a test whose corpus is
  missing FAILS naming the directory, and ctest registers a suite only when configured with
  `-DNN_TEST_DB_ROOT=<dir>` and that corpus exists under it (the configure log lists each). The
  three synthetic-EDF tests stay in `loaders_gtest` and always run.
- `.claude/commands` and `.github/skills`: removed the stale `guayaquil` references (the old name
  of meeting01). Besides the names, the text described things that no longer exist (the deleted
  `article-*.json` profiles and their pipeline, an `alpha_values` sweep, per-profile timings) and
  now describes the LOSO pipeline, the GA search and the per-window normalization as they are.

## 2026-11-13 — static analysis at zero

### Fixed

- `.clang-tidy` ran 131 of the intended ~400 checks: its `Checks` string was a folded block with
  `#` comments inside, which YAML keeps as text, so every glob after a comment matched nothing
  and only `clang-analyzer-*` ran. Rewritten (comments outside the string); `WarningsAsErrors: "*"`.
- Defects the full check set found:
  - the tensor comma initializer (`Tensor t; t << 1, 2, 3;`) silently accepted too few or too
    many values; it now throws `std::invalid_argument` (and stays quiet during unwinding);
  - `countShardRows` (`mat_file_utils.cpp`) ran a shell python command through `popen` and read a
    missing `count` as 0; it now parses the JSON with nlohmann and requires each count;
  - `read_csv_signal` read an empty or non-numeric field as 0; it now throws;
  - `generate_autoencoder_spike_data` drew from a global `random_device` engine; it takes a seed;
  - `NetworkSerializer::loadParametersInto` swallowed a missing LIF parameter (`try {} catch {}`)
    and kept the constructed value: a different network from the one saved. Now required;
  - meeting01: `extract_latent_size` fell back to 16 and the layer-width parsers swallowed a bad
    width; both throw, naming the key to set;
  - `reduce_time_major_output` tested `time_steps <= 0` after a cast to unsigned (never true);
  - the SQLite test helper ignored a failing step; `analysis-all` passed when a tool was absent.
  - the `autoencoder_leakyrelu` spike demo pretended to load NPZ weights (a stub that printed
    "Weights not found" and fell back to Kaiming init); it now just initializes, as documented.
- `thesis_output_gtest` wrote `e05_output_test/` into the source tree; it now uses a temp dir.

### Removed

- meeting01's LaTeX/pgfplots exports (`write_latex_exports`, the `.dat` writers, five CSV writers
  that wrote 0.0 for a missing family) and their tests: nothing read them.
  `dataset.latex_data_dir` must now be empty.
- `scripts/ci/validate_static_analysis.py`, the unread `.cppcheck` file and the never-run
  `software/nn/.github/workflows/` (GitHub runs only the repository-root workflows).

### Changed

- `analysis-cppcheck` reads `compile_commands.json` (each file with its real include paths) and
  fails on any finding. `useStlAlgorithm` and `shadowFunction` are off on purpose; false
  positives carry an inline `cppcheck-suppress` with the reason. See
  `.wiki/Guides/Static-Analysis.md`.
- CI runs clang-tidy on `software/nn/src/` only (not the vendored `_deps` sources) and prints the
  cppcheck findings when that step fails. CI's cppcheck (2.13, Ubuntu 24.04) reports findings
  2.22 does not; reproduce it with the `ubuntu:24.04` container (Static-Analysis.md).
- Tests check an optional with `if (!x.has_value()) { GTEST_FAIL() << ...; }` instead of
  `ASSERT_TRUE(x.has_value())`: CI's clang-tidy 18 does not model the macro and reported 32
  unchecked accesses after it (same semantics; Static-Analysis.md).

## 2026-11-13 — legacy experiments removed

### Removed

- The legacy experiments `autoencoderRunner` (was 03, with its grid scripts and profiles),
  `waveletAE` (was 02) and `paraconsistentBaseline` (was 00), the shared `experiments_config`
  library they used, `scripts/data/e03_dedup_master_table.py`, and their wiki pages
  (`Experiments/AutoencoderRunner.md`, `WaveletAE.md`, `ParaconsistentBaseline.md`,
  `Guides/Grid-Runbook.md`). None of them feeds the thesis or the paper; git history keeps them.

### Changed

- `meeting01_lib` is defined in `src/experiments/meeting01/CMakeLists.txt` (it was inside the
  autoencoderRunner build file) and links the core libraries directly. `thesis_lib`, the
  `nn_microscope` bindings and the autoencoder demo link `autoencoder_models` instead of
  `autoencoderRunner_lib`.
- The tests of core models that lived with autoencoderRunner moved to the core:
  `src/core/models/autoencoder/tests/autoencoder_models_gtest.cpp` (suite
  `AutoencoderModelsTest`, was `AutoencoderRunnerRedesignTest`; it guards the thesis SNN-AE
  firing-rate regularization) and `src/core/models/lstm/tests/lstm_autoencoder_training_gtest.cpp`.
- The PGO example workload is the thesis `debug.json` profile.

## 2026-11-13 — documentation overhaul

### Fixed

- `waveletAE` no longer falls back to synthetic samples when its data cannot be read (its
  hard-coded placeholder paths meant it always did), and no longer skips a wavelet that
  yields no window: both are errors. The data paths are the required spec keys
  `data.eeg_path` / `data.audio_path` (`src/experiments/waveletAE/spec.example.json`); the
  spec path is a required argument.
- `waveletAE` and `paraconsistentBaseline` printed nothing, errors included: their
  `StreamRedirector` suppresses the Logger's console output until a progress printer drains
  it, and neither has one. Removed.
- `run_thesis_profiles.sh`: new `biomex` scope; `start-over-all` runs phase00 → phase01 →
  biomex; `all` no longer includes the BIOMEX-DB profiles (sorted first, they ran before
  Phase 00); with no argument in a pipe it refuses instead of defaulting to `all`.
  `run_thesis_smoke.sh` gains `biomex`.
- `progress_gtest` is registered with `gtest_discover_tests` like every other suite (it was
  one opaque `add_test`).
- Removed two dangling symlinks (`src/protocols/`) and the unused thesis draft `backup.tex`.

### Documentation

- New entry points: repository `README.md`, `software/nn/README.md`, `documentation/README.md`,
  `notebooks/README.md`, `src/experiments/paraconsistentGA/README.md`; new wiki guides
  `How-To-Change-Anything`, `Data-Bases`, `Thesis-Document`; every `src/core/*/README.md`
  rewritten from the tree; `scripts/README.md` and the thesis experiment README rewritten.
- Stale paths (`include/nn/…`, `docs/…`, deleted scripts), a merged citation (Guido 2019 was
  given the Coretto DOI), the non-existent `nn_gtest_discover_tests` wrapper, and the
  hand-edited `Layers.hpp` instructions were corrected.
- CI runs the five Meeting01 pytest suites.

## Unreleased (2026-05-02)

### Changed

- Trainer progress callbacks now expose fractional intra-batch progress via `TrainingState::batch_progress`, and Experiment04 batch bars advance while the active batch is still being assembled and executed instead of only jumping at batch completion.
- Tensor frontend decoupling: `include/nn/tensor/Tensor.hpp` no longer depends on concrete backend headers (`XTensorBackend`/`OpenCLTensorBackend`) and no longer provides a concrete-backend default template argument.
- Active tensor alias now resolves through central backend selection (`nn::Backend`), preserving single-point backend binding in `include/nn/Backend.hpp`.
- OpenCL runtime verification API now takes `OpenCLTensorBackend` inputs directly, removing dependency on global `nn::Tensor` alias for backend-local verification probes.
- Added backend switchability coverage (`tensor_backend_switchability_gtest`) with a custom backend conformance test and source-contract assertions that guard `Tensor.hpp` against concrete-backend leakage.
- Added CMake backend-reference enforcement (`cmake/BackendImplementationGuard.cmake`): build now generates a guard translation unit that emits a compile-time error with the exact message `Backend implementation must only be refereced inside include/nn/Backend.hpp !` when concrete backend tokens are used outside allowed boundaries.

- OpenCL linear algebra: added a tiled local-memory kernel for direct
  `A^T * B` computation (`matmul_lhs_transposed_kernel`) and integrated it
  through `OpenCLTensorBackend::matmul_lhs_transposed(...)`.
- Linear backward (`dL/dW`) on OpenCL now uses the tuned lhs-transposed
  primitive instead of materializing transpose + matmul in the hot path.
- Benchmark coverage was extended to include explicit comparison between
  the new lhs-transposed path and the prior transpose-based route.

### Validation

- Added/updated targeted correctness coverage for lhs-transposed matmul in
  OpenCL backend tests.
- Long-run benchmark samples (`NN_TENSOR_BENCH_ITERS=20`) showed stable
  speedup for grad-weight computation on the active AMD rusticl stack:
  roughly 1.76x to 1.83x faster than the transpose-based probe.

## Unreleased (2026-03-17)

- Refactor: Move experiment pipeline into `LstmAutoencoderExperiment` class
  - Integrated the LSTM autoencoder runner into `autoencoderRunner`; new API in
    `src/experiments/autoencoderRunner/lib/include/meeting01.hpp` and
    `src/experiments/autoencoderRunner/lib/src/meeting01.cpp`.
  - Folded former `src/experiments/04` library, tests, and profiles into
    `src/experiments/autoencoderRunner/lib`, `src/experiments/autoencoderRunner/tests`, and
    `src/experiments/autoencoderRunner/profiles`.

- Prefetcher: `BatchPrefetcher` redesigned to single-producer thread with
  a bounded deque to serialize MAT I/O and avoid concurrent `matio` reads.

- Dataset summary: added `printDatasetSummary()` with a fast `AudioWithEEG`
  estimate (uses `min(audio_rows, eeg_rows)` by default); optional
  `--exact-summary` can compute exact counts at higher I/O cost.

- Progress UI: added in-place single-line progress helper (`progress.hpp/.cpp`)
  with effective-total logic and display capping.

- Formatting: updated `.clang-format` to allow more aggressive breaking of
  function return types and parameter lists; applied `clang-format` across
  tracked `.cpp`/`.hpp` files.

- Documentation: updated `.github/copilot-instructions.md` to reflect
  the refactors, threading and I/O constraints, and repository conventions.

### Notes
- Public header changes and API-breaking changes require a changelog entry
  and a migration guide; consider bumping the project's semantic version.
- Recommend reviewing and committing formatting-only changes as a separate
  commit to simplify review of behavioral changes.
## Unreleased (2026-03-20)

### Changed (2026-04-21)

- Experiment04 runner behavior unified: `src/experiments/meeting01/lib/src/meeting01.cpp`
  now defaults to the comparative SNN-vs-LSTM pipeline.
- Legacy standalone LSTM execution path was removed from Experiment04 runner;
  execution now always delegates to the comparative SNN-vs-LSTM pipeline.
- Legacy CLI aliases (`--meeting01`, `--lstm-autoencoder`,
  `--lstm-profile`, `--config`) were removed. The runner now accepts only
  comparative CLI flags (for example, `--comparative` and
  `--comparative-config`).

### Fixed (2026-04-16)

- SNN stability: `Leaky` and `LeakyIntegrator` now clamp effective membrane
  parameters (`R`, `C`) to positive minima during dynamics/gradient evaluation so
  `tau = R*C` and `beta = exp(-dt/tau)` remain numerically stable when optimizers
  push raw parameters toward non-positive values.
- `LeakyBPTT` backward consistency:
  - readout mode now computes resistance/capacitance gradients from the same
    non-spiking recurrence used in forward mode (no spike/reset reconstruction path).
  - threshold gradient now includes explicit direct and recurrent reset-path terms
    instead of the previous simplified accumulator.
  - capacitance is now a trainable parameter (`Tensor`) exposed by `params()` and
    updated in backward pass (aligned with `Leaky`/`LeakyIntegrator`).
- Surrogate safety: `ExponentialSurrogate` and `BoxcarSurrogate` now validate
  constructor hyperparameters and throw `std::invalid_argument` for non-positive
  `sharpness` / `window` to prevent divide-by-zero and degenerate gradients.

### Changed (2026-04-03)

- OpenCL backend initialization checks are now backend-owned via
  `OpenCLTensorBackend::initialize_runtime_or_throw(bool)`. Experiment entry
  points no longer perform sanitizer/runtime availability checks directly.
- OpenCL runtime activity verification (GPU busy probe + reconstruction-MSE
  workload) is now backend-owned via
  `OpenCLTensorBackend::verify_runtime_activity_or_throw(...)`, reducing
  OpenCL-specific code in `autoencoderRunner`.
- OpenCL runtime init/shutdown lifecycle is now backend-owned through
  `OpenCLTensorBackend::RuntimeScope` and
  `OpenCLTensorBackend::start_runtime_scope_or_throw(...)`.

### Added

- Added integrated Experiment04 LSTM assets under the AutoencoderRunner module:
  `src/experiments/autoencoderRunner/lib/include/meeting01`,
  `src/experiments/autoencoderRunner/lib/src/meeting01`, `src/experiments/autoencoderRunner/tests`, and
  `src/experiments/autoencoderRunner/profiles/lstm-*.json`.

- Dual-branch multimodal autoencoders for `autoencoderRunner`: separate EEG and audio encoder branches
  with latent-space fusion and modality-specific decoders. Implementations live under
  `src/experiments/autoencoderRunner/lib/` (Fused & Protocol autoencoders).
  - Trainable SNN membrane parameters: membrane resistance `R` and capacitance `C` are now
  learnable scalar parameters exposed via profile fields (`ae.resistance`, `ae.capacitance`) and
  persisted with model weights.
- Transparent architecture fallback: models can automatically fall back from `DualBranchFusion`
  to `ResidualDense` when modality split hints are missing.
- Shared builder utilities: `AutoencoderBuilders.hpp` centralizes encoder/decoder construction
  helpers used across ANN and SNN autoencoders.
- `reset_state()` support and proper membrane state clearing added to SNN modules (Leaky layers
  and Sequential wrappers).
- Redesign test suite: added `src/experiments/autoencoderRunner/tests/AutoencoderRedesign_gtest.cpp` with tests
  covering dual-branch and dense fallback modes for ANN and SNN.

### Changed

- `autoencoderRunner` model construction now infers protocol/eeg/audio splits and auto-selects
  `DualBranchFusion` when applicable. See `src/experiments/autoencoderRunner/lib/src/autoencoderRunner.cpp`.
- Refactored `ProtocolAutoencoder` and `ProtocolSpikingAutoencoder` to support both
  dual-branch and dense fallback execution paths.

- I/O and config formats: runtime ingestion of YAML and `.npz` (NumPy) files has been
  disabled in this branch in favor of JSON configuration. The project now vendors
  `nlohmann::json` and expects experiment configs as `.json` files (e.g. `spec.json`,
  `config.json`). The `cnpy` library remains vendored for tooling and future use,
  but runtime NPZ loading paths are guarded or disabled to avoid silent runtime
  dependencies on `.npz` artifacts.

### Fixed

- Implemented `Leaky::reset_state()` to correctly zero internal membrane state, resolving
  state-leak issues across batches and enabling deterministic reset behavior in SNN tests.

### Notes

- Validation: focused regression and redesign suites passing locally (redesign tests + Leaky
  and serializer regression slice). Static analysis (cppcheck, flawfinder) reported no new
  issues related to these changes; existing findings are in unrelated data-loader tests.
- Recommended reviewer focus: `src/experiments/autoencoderRunner/lib/*`, `include/nn/layers/Leaky.hpp`, and
  `src/experiments/autoencoderRunner/tests/AutoencoderRedesign_gtest.cpp` for behavioral review.

