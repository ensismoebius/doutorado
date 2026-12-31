# Thesis Document: editing the monograph and keeping it true to the results

## The problem this page solves

The thesis PDF quotes several hundred numbers from experiments that have been re-run several
times. After one re-run, the tables (typeset from CSVs) were right, while the sentences around
them still quoted July: an EER of 0.4534 sat in the abstract next to tables that said 0.22. The
PDF compiled and nothing warned anyone. **A hand-typed number fails silently.** So the
monograph is built like code: every number and every qualitative claim about results comes
from the committed results through a script, and a stale one stops the build.

```
results/thesis/{phase00,phase01,biomex}/   (committed run outputs)
        │
        ├─ thesis_build_phase00_paraconsistent_tables.py ─► tables/phase00_*.csv ─┐
        ├─ thesis_build_phase01_auth_tables.py ───────────► tables/phase01_*.csv ─┤ csvreader
        ├─ thesis_build_biomex_tables.py ─────────────────► tables/biomex_*.csv ──┤ in ch. 9
        ├─ 03_/04_..._significance.sh ─► results/.../significance_*.csv ─┐        │
        │                                                                ▼        ▼
        └────────────────────► thesis_build_text_numbers.py ─► tables/thesis_numbers.tex ─► \tn{key}
             (+ base_facts.csv, ae_input_reference.csv)     │      in the prose
                                                            └─ CLAIMS: stops if a sentence became false

results/thesis/{perfold,pfbiomex,pfworld,pfbxworld}/   (the per-fold protocol, 2026-11-18)
        ├─ ..._phase01_auth_tables.py --protocol per-fold ─► tables/perfold_*.csv ─┐ csvreader
        ├─ ..._biomex_tables.py --protocol per-fold ───────► tables/pfbiomex_*.csv ┘ in ch. 9
        ├─ 10_/11_..._significance.sh ─► results/.../significance_*.csv
        ├─ 08_thesis_world_analysis.py --protocol per-fold ─► world_eer_perfold.csv, sig_pf*world_*.csv
        └─► thesis_build_text_numbers.py (the same run as above: keys pf01.*, pfsig.*, pfbx.*,
            pfbxsig.*, world.pf.*, and their CLAIMS)
```

Both protocols feed `thesis_build_text_numbers.py`: the per-fold keys are the primary result,
the fixed ones (`p01.*`, `bx.*`, `sig.*`) the comparison and the ablations (CV scheme,
standardization) the per-fold grid does not have.

All paths below are relative to the repository root unless stated.

## Where things are

`documentation/00-thesis/monography/`:

| Path | What |
|---|---|
| `monografia.tex` | the root file: front matter, chapters 06–10, bibliography, appendices |
| `chapters/preamble.tex`, `chapters/data/` | class and packages (`packages.tex`), title page (`faceAndCover.tex`), **date** (`date.tex`), **keywords** (`keyWords.tex`), and `visualStyle.tex`: colours, table style, `\tn`, `\pendenteMarca` |
| `chapters/00-*.tex … 05-*.tex` | catalog record, approval sheet, dedication, thanks, epigraph, abstracts, lists, acronyms (`00-acronym.tex`) |
| `chapters/06-Introduction.tex` | context, gap and hypothesis, objectives, research questions, contributions |
| `chapters/07-bibliographicRevision.tex` | concepts used, and the state of the art (systematic review + its 2026 update) |
| `chapters/08-proposedApproach.tex` | the two bases, the strategy (Phase 00 / 01 / BIOMEX), the procedures, the simulated dysphonia |
| `chapters/09-testsAndResults.tex` | Phase 00, Phase 01, the BIOMEX-DB replication, the WORLD dysphonia grid, the research questions answered |
| `chapters/10-conclusions.tex` | synthesis, contributions, limitations, future work |
| `chapters/11-appendices.tex` | defects found and fixed, reproducibility, Bayesian inference, how to build a neural network, parallelism |
| `tables/` | generated CSVs and `thesis_numbers.tex` (below); generated `.tex` tables: `regularWaveletExample`, `packetWaveletExample` (`images/generate_haar_wavelet_figure.py`), `ablacaoRedesBracos`, `gradienteFormatos` (`13_thesis_neuron_ablation_tables.py`); one hand-made, `someWaveletsProperties` |
| `images/` | figures; TikZ sources (`*.tex`), and the three figure scripts (below) |
| `listings/` | code listings quoted in the text |
| `bibliography.bib` | the bibliography (BibTeX, `abntex2` style) |
| `issues.md` | the open review items and the pending list, in Portuguese — **read it before changing the text** |
| `unesp.pdf` | the university logo used by the title page |

## Building the PDF

```bash
cd documentation/00-thesis/monography
latexmk -pdf -interaction=nonstopmode -halt-on-error monografia.tex
```

`latexmk` runs pdflatex and BibTeX as often as needed. Add `-outdir=/some/dir` to keep the
build products out of the folder (they are gitignored either way). The result must have no
undefined references (`??` in the PDF) and no overfull box above a few points. Check the log
for both. A missing `\tn` key is a compile **error**, not a warning: see below.

`monografia.pdf` is tracked. Regenerate it after a change; the author decides when a build is
committed.

## The rules of the text

| Rule | How it is enforced | What breaks if ignored |
|---|---|---|
| **No hand-typed result.** Every number that comes from a run is `\tn{key}` (decimal comma) or `\tnen{key}` (decimal point, for the English abstract) | an unknown key is a LaTeX error (`visualStyle.tex`) | **silent**: a typed number compiles and goes stale at the next re-run |
| **Every qualitative claim about results is a CLAIM.** "The same extractor wins on the three signals" has no number, yet a re-run can make it false | `CLAIMS` in `thesis_build_text_numbers.py`: each sentence as a condition on the keys; a broken one stops the script with the sentence's text | **silent** without it: every `\tn` still compiles under a false sentence |
| **Pending items are marked.** Anything not yet decided is `\pendenteMarca{[PENDENTE: …]}` (inline) or the block form in `visualStyle.tex` | highlighted in the PDF; `grep -n pendente chapters/*.tex` lists them | an unmarked placeholder reaches the defence version |
| **One visual style.** Tables: `\tableZebraStripe` before the environment, `\tableHeaderRow` on the header row, `\bottomrule`, and an acronym inside the header written `\hac{EEG}` (a plain `\ac` is a black link on the blue fill). Diagrams and flowcharts: the shared TikZ styles of `visualStyle.tex` (`fstart` orange start/end, `fproc` white box with a green outline whose first line is a numbered `\fttl{1. título}`, `fout` side box, `fwarn` dashed vermillion "path to avoid", `fdec` yellow decision, `fvec` blue data/vector, `farr`/`fthin` grey arrows), at natural size (no `\scalebox`); the model is `images/lifPassoFlow.tex`. Conceptual comparison figures (model: `images/researchQuestion4.pdf`, approved 2026-12-19): left-to-right numbered causal/experimental flow (`1. setup fixo → elemento compartilhado → 2a/2b ramos contrastados → métrica/diferença final`) with concrete real thesis examples inside rounded color-coded Okabe-Ito chips (never abstract placeholders like `E1..E10`), explicitly contrasting fixed vs. varied branches, a 1-line bottom takeaway, and one individual figure placed directly beside each question/topic. Plots: every matplotlib generator calls `images/thesis_plot_style.apply()` (Okabe–Ito cycle with the RGB of `visualStyle.tex`, DejaVu Sans text, Computer Modern math, embedded fonts) | review | a figure with its own colours or fonts looks like another author's |
| **Every data-treatment choice is stated in ch. 8** (filters, exclusions, resampling, pairing rules) | review; the facts come from `base_facts.csv` | the replication cannot be judged |
| **Citations are verified** (DOI, venue, year against the publisher) before they enter `bibliography.bib` | review | a merged or invented reference (it happened in the wiki) |

### Adding a number to the text

1. Find the key: `python3 software/nn/scripts/pipeline/thesis/thesis_build_text_numbers.py <the arguments of § Results to text> --list`.
   The key families are listed in the script's docstring (`p00.*`, `p01.*`, `bx.*`, `sig.*`,
   `base.*`, `aeinput.*`, `lvl.*` (the DTWPT level sweep, `levels()`), and the per-fold `pf01.*`,
   `pfsig.*`, `pfbx.*`, `pfbxsig.*`, `world.pf.*`).
2. If it does not exist, add it to the function of that family in the script (it reads the
   same collectors as the table scripts, so it refuses an incomplete result set), regenerate,
   and run `python3 software/nn/scripts/testing/test_thesis_phase_scripts.py`.
3. Write `\tn{the.key}` in the sentence. If the sentence also *asserts* something (an order, a
   "beats", a "no significant difference"), add the assertion to `CLAIMS` next to the others.

## Results to text

`scripts/pipeline/thesis/thesis_rebuild_from_results.sh` runs every step below (and the
per-fold ones after it) in order, then the PDF, and with `--check` fails if any rebuilt file
differs from git ([Reproducing the thesis results § 5](../Tutorials/Reproducing-the-Thesis.md#5-path-a--rebuild-everything-from-the-committed-results)).
The steps, for a partial re-run:

After any run that changes results (from `software/nn/`, in this order: each step reads what
the one before wrote):

```bash
# 1. tables (Phase 00 tables are also written automatically after a clean phase00 run)
python3 scripts/pipeline/thesis/thesis_build_phase00_paraconsistent_tables.py \
  --profiles-dir src/experiments/thesis/profiles/phase00 --results-dir results/thesis/phase00 \
  --tables-dir ../../documentation/00-thesis/monography/tables
python3 scripts/pipeline/thesis/thesis_build_phase01_auth_tables.py --protocol fixed \
  --profiles-dir src/experiments/thesis/profiles/phase01 --results-dir results/thesis/phase01 \
  --tables-dir ../../documentation/00-thesis/monography/tables
python3 scripts/pipeline/thesis/thesis_build_biomex_tables.py --protocol fixed \
  --profiles-dir src/experiments/thesis/profiles/biomex --results-dir results/thesis/biomex \
  --coretto-profiles-dir src/experiments/thesis/profiles/phase01 \
  --coretto-results-dir results/thesis/phase01 \
  --tables-dir ../../documentation/00-thesis/monography/tables

# 2. the declared significance tests
scripts/pipeline/thesis/03_thesis_phase01_significance.sh src/experiments/thesis/profiles/phase01 results/thesis/phase01
scripts/pipeline/thesis/04_thesis_biomex_significance.sh  src/experiments/thesis/profiles/biomex  results/thesis/biomex

# 3. facts about the bases and the AE-input reference (only when a base or the AE input changed)
python3 scripts/analysis/thesis_base_facts.py --biomex ~/Documentos/academico/UNESP/doutorado/databases/biomex.sqlite --coretto ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite \
  --out results/thesis/base_facts.csv
python3 scripts/analysis/thesis_ae_input_reference.py --db ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite \
  --out results/thesis/ae_input_reference.csv          # needs torch; about a minute

# 4. every number and claim of the prose
python3 scripts/pipeline/thesis/thesis_build_text_numbers.py \
  --phase00-profiles src/experiments/thesis/profiles/phase00 --phase00-results results/thesis/phase00 \
  --phase01-profiles src/experiments/thesis/profiles/phase01 --phase01-results results/thesis/phase01 \
  --biomex-profiles  src/experiments/thesis/profiles/biomex  --biomex-results  results/thesis/biomex \
  --perfold-profiles src/experiments/thesis/profiles/perfold --perfold-results results/thesis/perfold \
  --pfbiomex-profiles src/experiments/thesis/profiles/pfbiomex --pfbiomex-results results/thesis/pfbiomex \
  --ae-input-reference results/thesis/ae_input_reference.csv --base-facts results/thesis/base_facts.csv \
  --dysphonia-calibration results/thesis/dysphonia_calibration/calibration.json \
  --identity-pilot results/thesis/pilot/pilot_verdict.json \
  --identity-margin results/thesis/identity_margin/identity_margin_verdict.json \
  --world-analysis results/thesis/world_analysis \
  --profiles-manifest src/experiments/thesis/profiles/profiles.manifest \
  --eeg-band-power results/thesis/eeg_band_power.csv \
  --level-profiles src/experiments/thesis/profiles --level-results results/thesis \
  --eeg-level-effect results/thesis/eeg_level_effect.csv \
  --out ../../documentation/00-thesis/monography/tables/thesis_numbers.tex

# 5. the PDF (§ Building the PDF)
```

The per-fold results ([Thesis per-fold protocol](../Experiments/Thesis-Per-Fold-Protocol.md))
have their own tables and tests; run them before step 4, which reads them too:

```bash
python3 scripts/pipeline/thesis/thesis_build_phase01_auth_tables.py --protocol per-fold \
  --profiles-dir src/experiments/thesis/profiles/perfold --results-dir results/thesis/perfold \
  --fixed-profiles-dir src/experiments/thesis/profiles/phase01 --fixed-results-dir results/thesis/phase01 \
  --tables-dir ../../documentation/00-thesis/monography/tables
python3 scripts/pipeline/thesis/thesis_build_biomex_tables.py --protocol per-fold \
  --profiles-dir src/experiments/thesis/profiles/pfbiomex --results-dir results/thesis/pfbiomex \
  --coretto-profiles-dir src/experiments/thesis/profiles/perfold --coretto-results-dir results/thesis/perfold \
  --tables-dir ../../documentation/00-thesis/monography/tables
scripts/pipeline/thesis/10_thesis_perfold_significance.sh  src/experiments/thesis/profiles/perfold  results/thesis/perfold
scripts/pipeline/thesis/11_thesis_pfbiomex_significance.sh src/experiments/thesis/profiles/pfbiomex results/thesis/pfbiomex
python3 scripts/pipeline/thesis/08_thesis_world_analysis.py --protocol per-fold \
  --bases coretto2017,biomex2021 \
  --profiles-root src/experiments/thesis/profiles --results-root results/thesis \
  --out results/thesis/world_analysis
```

What each writes, and why the per-fold WORLD analysis has no margin part:
[Running Thesis Profiles § 10](./Running-Thesis-Profiles.md#10-per-fold-protocol--extractor-and-hyperparameters-chosen-inside-each-fold).

If step 4 stops on a CLAIM, the data contradicts a sentence: **rewrite the sentence**. Do not
loosen the claim. Then commit results, tables, `thesis_numbers.tex` and the text together.

## Generated figures

| Figure | Script (in `images/`) | Regenerate with |
|---|---|---|
| `spikeEncodings.pdf` (ch. 8, the three temporal encodings) | `generate_encoding_figure.py` | `python3 generate_encoding_figure.py .` |
| `membranePotential{Full,Increase,Decay}.pdf` (ch. 2: decay from V(0) = 1 and increase with I = 1, the steps of the printed C++ listings on the continuous solution; the full LIF with 0,5 mA at steps 51-70, spikes at 59 and 68) | `generate_membrane_figures.py` — the listings' step, V = R I + (V - R I) e^(-dt/tau) (R = 5, C = 1, dt = 1, V_thresh = 2, reset to 0); asserts the text's t = 1 values and the spike steps; replaced the 2023 PDFs of a lost script 2026-12-17 | `~/.venv/bin/python generate_membrane_figures.py --out-dir .` |
| `simulatedDysphonia.pdf` (ch. 8, a real utterance degraded by the thesis code) | `generate_dysphonia_figure.py` — compiles `software/nn/src/experiments/thesis/lib/src/VoiceDegradation.cpp` with `g++` and calls it, so the figure shows what the experiment does | `python3 generate_dysphonia_figure.py --db ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite --out-dir .` |
| `preemphasis.pdf` (ch. 7, the spectral tilt of the voice and the pre-emphasis gain, with a real vowel of the base) | `generate_preemphasis_figure.py` — same coefficient as `kPreEmphasisAlpha` (0.97) | `python3 generate_preemphasis_figure.py --db ~/Documentos/academico/UNESP/doutorado/databases/database.sqlite --out-dir .` |
| `escalasEegVoz.pdf` (ch. 7 §Bark/Mel no EEG, the two scales over each signal's range, 0 to f_Nyq, with the 16 sub-band centres of level 4) | `generate_scale_eeg_figure.py` — the same `hz_to_bark`/`hz_to_mel` and Nyquist normalisation as `group_by_scale()` | `python3 generate_scale_eeg_figure.py --out-dir .` |
| `alfaBetaPlano.pdf`, `dPenalizadoLambda.pdf` (ch. 7 §D_penalizado, how (alpha, beta) maps to the paraconsistent plane, and the plane coloured by D_penalizado for lambda = 0, 2 - sqrt(2), 1) | `generate_dpenalizado_figures.py` — G1 = alpha - beta, G2 = alpha + beta - 1, D_penalizado = D_{1,0} + lambda abs(G2); the marked point is the text's fictitious example 2 (alpha 0,20, beta 0,70), not a thesis result | `~/.venv/bin/python generate_dpenalizado_figures.py --out-dir .` |
| `daubechies.pdf`, `noMaximallyFlat.pdf` (ch. 7, maximally flat plateaus: db31 vs discrete Meyer, both 62 coefficients, same axes) | `generate_wavelet_flatness_figure.py` — coefficients from PyWavelets (`pywt.Wavelet(name).dec_lo`) | `python3 generate_wavelet_flatness_figure.py --out-dir .` |
| `neuronSpikes.pdf` (ch. 7, a LIF neuron driven by a noisy current: input, membrane potential, spike train) | `generate_lif_spikes_figure.py` — the passive-membrane equation of ch. 7 (`eq:memLinear`), Euler, RC = 10 ms, fixed seed | `python3 generate_lif_spikes_figure.py --out-dir .` |
| `sparsity.pdf` (ch. 2, rate coding: three input values 0,05 / 0,25 / 0,50, their spike trains over T = 20 steps and count / 20 giving each value back) | `generate_sparsity_figure.py` — Bernoulli(v) per step; SEED 129 is the first seed whose draw gives exactly the expected counts 1, 5, 10 (asserted); fails if two labels overlap | `python3 generate_sparsity_figure.py --out-dir .` |
| `lifStepExample.pdf` (ch. 2, `sec:lifImplementado`: the text's example tau = 5, V_th = 1, I = 0,45 over nine steps, spikes at 3, 6, 9) | `generate_lif_implemented_figures.py` — the recurrence of `LifBPTT.hpp` (V = beta V + I, strict threshold, reset to 0); asserts the printed values and the spike steps; fails if two labels overlap | `python3 generate_lif_implemented_figures.py --out-dir .` |
| `tdbnScaleProblem.pdf` (ch. 2, `sec:tdbn`: the LIF of `sec:lifImplementado` with constant currents 0,02 (approaches I/(1 - beta) ~ 0,1103, never fires), 0,45 (a spike every 3 steps) and 3 (a spike every step)) | `generate_tdbn_figures.py` — same recurrence as `LifBPTT.hpp`; asserts the fixed point, the spike steps and the silent case over 200 steps; fails if two labels overlap | `python3 generate_tdbn_figures.py --out-dir .` |
| `calculoAlpha.pdf`, `betaCalculation.pdf`, `paraconsistentPlane.pdf` (ch. 2, `sec:analiseParaconsistente`: the amplitudes and largest mean amplitude of three integer classes; the beta flow with vector 1 of C_1 against the ranges of C_2 and C_3, R = 35, F = 72; the plane with the text's point G_1 = 0,845, G_2 = -0,005) | `generate_paraconsistent_figures.py` — computes every drawn value and asserts it (amplitudes, means, the per-vector hits, R, F, beta, G_1, G_2); replaced the Inkscape drawings 2026-12-17 | `~/.venv/bin/python generate_paraconsistent_figures.py --out-dir .` |
| `bandLabels.tex` (the Hz labels of the TikZ figures `linearBandEnergies`, `melBandEnergies`, `barkFeatureVect`, `lfccFeatureVect`, `melFeatureVect`, `bfccFeatureVect`, ch. 2) | `generate_band_labels.py` — linear: the voice's DTWPT level-4 sub-bands (Delta f = 1378,125 Hz); Mel/Bark: the edge tables the chapter prints (read back from the chapter, refuses a mismatch) | `~/.venv/bin/python generate_band_labels.py --chapter ../chapters/07-bibliographicRevision.tex --out bandLabels.tex` |
| `bpttLif.tex` (TikZ, ch. 2 `sec:bptt`, fig:bpttBackward, forward pass on top and backward pass below: the threshold-free neuron unrolled over T = 3 with beta = 0,5, w = 2, x = (1, 0, 1), y = 4) | `generate_bptt_figure.py` — writes the TikZ; V(t), the loss, g(t), g x and dL/dw from exact fractions, asserted | `~/.venv/bin/python generate_bptt_figure.py --out bpttLif.tex` |
| `kaimingDistribution.tex` (TikZ, ch. 2, fig:kaimingdist: the uniform He/Kaiming density for the text's n_in = 64, horizontal axis to scale) | `generate_kaiming_figure.py` — writes the TikZ; l = sqrt(6/64) ~ 0,306 and 1/(2l) ~ 1,633 computed and asserted | `~/.venv/bin/python generate_kaiming_figure.py --out kaimingDistribution.tex` |
| `regularWaveletExample.tex`, `packetWaveletExample.tex` (tables, ch. 2: tab:regularWaveletExample, tab:packetWaveletExampleLF/HF) | `generate_haar_wavelet_figure.py --tables-dir ../tables` — the same computation as the appendix figure; the LF/HF tables start at level 1 (each half descends from one level-1 output of the whole signal) | `~/.venv/bin/python generate_haar_wavelet_figure.py --out-dir . --tables-dir ../tables` |
| `haarWaveletExamples.pdf` (appendix `sec:aplicaWavelet`: a 16-sample signal over four levels with the didactic Haar pair {1/2, 1/2} / {1/2, -1/2}; (a) regular wavelet, carried coefficients in grey; (b) wavelet-packet, children in frequency order h g g h) | `generate_haar_wavelet_figure.py` — exact fractions, comma decimals; asserts the node order and the level values; replaced the Inkscape drawing 2026-12-17 | `~/.venv/bin/python generate_haar_wavelet_figure.py --out-dir .` |

Run them from `images/`. **Every generated figure is a vector PDF** (matplotlib `savefig(...pdf)`,
included by `\includegraphics` like any PDF): never pass `rasterized=True` and never save a PNG
for the thesis. Check with `pdfimages -list <figure>.pdf`, which must list no image. The
spectrograms of `simulatedDysphonia.pdf` were rasterised until 2026-11-30 (3 embedded images);
as vector cells the file is 3.7 MB. The TikZ flowcharts (`strategicStructure.tex`, `processoPesquisa1.tex` to `processoPesquisa8.tex`,
`e05Phase00Flow.tex`, `e05Phase01Flow.tex`, all in ch. 8) are compiled with the document.
`processoPesquisa1.tex` to `processoPesquisa8.tex` are the map of the whole research (2026-12-29, they replaced
`e05PipelineTwoPhase.tex`): 16 numbered steps in open sub-steps, each box understood alone by a reader
outside the field. The order is the one of
`software/command_center/guide.toml`, and the numbers with a macro come from `\tn{...}` (bands, speakers, time limit).
Part 1 follows one real recording to its 24 values; `scripts/analysis/thesis_vector_example.py` writes them
(`tables/thesis_vector_example.tex`, keys `vex.*`) and stops if another extractor wins Phase 00 on the pronounced EEG.
Parts 4 to 6 follow one real fold (speakers and extractor, network, authentication); `scripts/analysis/thesis_authentication_example.py` rebuilds the
network in NumPy (`tables/thesis_authentication_example.tex`, keys `cex.*` for the choices and `aex.*` for the authentication) and writes only if its EER is the recorded one. All of them show the method and must be redrawn by hand when the method changes.

## Every number comes from a program

No number of the text is typed (author's rule, 2026-12-31). Before a sentence is written, the number has a key:

| What the number is | Where it is computed | How the chapter reads it |
|---|---|---|
| a result, a count, a design value (folds, speakers, search grid, T) | `scripts/pipeline/thesis/thesis_build_text_numbers.py` (`proto.*` = the protocol) | `\tn{proto.k}` |
| a term of a worked example, its steps included | `scripts/analysis/thesis_worked_examples.py` -> `tables/thesis_worked_examples.tex` | `\tn{ex.kl.rho}` |
| a number measured on results that were later replaced (they exist only in the git history) | `scripts/analysis/thesis_historical_facts.py` -> `results/thesis/historical_facts.csv` (key, value, commit) | `\tn{hist.eeg_scales.pairs}` |
| a cell of a table | the script named in the table's source line | `\csvreader` |
| a count written as a word ("quatro rodadas") | an entry of `CLAIMS` in the first script | the build stops when it is false |

A label in a CSV that LaTeX reads must not contain a comma: `\csvreader` drops such a row **in silence** (it hid 12 of 18 rows
of the score-normalization table). Replacing typed numbers by keys must leave the printed text identical: compile before and after,
and compare the output of `pdftotext`.

## Still open

`issues.md` (status section at its top) holds the review items and what is left before the
defence; its section "Leitura integral do PDF" (2026-11-17) holds the findings of the full read
(groups A/B/C, all corrected). What only the author can close is marked in the text with
`\pendenteMarca` (10 marks in the PDF on 2026-11-17): the catalog record, the examining board,
the defence date (`chapters/data/date.tex`), dedication, acknowledgements, epigraph (front
matter, `chapters/00-*.tex … 03-*.tex`); in ch. 7 the source of the Mel formula, the Mastrangelo
(2019) chapter and the Web of Science record of the review update; in the wavelet-filter appendix (C since 2026-11-30, when the defects appendix was removed) the text inside
the Fig. 48 image. Remove each mark when its item is closed; none may reach the defence version.

## Related

- [Running Thesis Profiles](./Running-Thesis-Profiles.md) — producing the results this page consumes
- [Data Bases](./Data-Bases.md) — where `base_facts.csv` comes from
- [Experiment05](../Experiments/Thesis.md) §10 — the history of the "no typed number" rule
