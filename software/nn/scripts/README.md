# scripts/

Every script of the project except the C++ binaries. All commands run from `software/nn/`
unless a script says otherwise. Each script's own docstring or header comment is the full
reference (why it exists, every argument, every refusal); this page says which one to open.

```
scripts/
  pipeline/          ordered chains that turn runs into paper/thesis material
    thesis/            the thesis (Phase 00 → Phase 01 → BIOMEX-DB → WORLD dysphonia → tables → text numbers)
    meeting01/         the conference paper (nested LOSO) + the install and access of the cluster
    cluster/           what differs from one Slurm cluster to another, and a local one to try (its README)
    paraconsistentGA/  the NSGA-II autoencoder search
  analysis/          one-off studies whose CSV a pipeline or the thesis reads
  data/              obtaining, converting and verifying the bases
  testing/           test suites, ground-truth fixture generators, the thesis profile runners
  ci/                CI gates (called by .github/workflows/ci.yml)
  dev/               developer tooling
  lib/               helpers sourced or imported by other scripts
  requirements.txt   Python dependencies of all of the above
```

Conventions every script here follows: **every argument is required** (no default paths), an
incomplete or unreadable input is **refused** with exit status ≠ 0 (never skipped), and
scripts in an ordered chain carry their position in the name (`01_`, `02_`, …).

Python: the machine's single shared venv — `~/.venv/bin/pip install -r scripts/requirements.txt` (CMake configure does this automatically). The heavy
packages (`torch`, `snntorch`, …) are needed only by the PyTorch references and analyses;
the pipeline scripts need only numpy and scipy, and several only the standard library; the
dysphonia calibration (`05_`) also needs `praat-parselmouth` (Praat 6.1.38) and a C++ compiler.

---

## pipeline/thesis/ — the thesis

Order and commands: [Running Thesis Profiles › Full pipeline](../.wiki/Guides/Running-Thesis-Profiles.md#full-pipeline)
and [Thesis Document › Results to text](../.wiki/Guides/Thesis-Document.md#results-to-text).

| Script | Role |
|---|---|
| `00_thesis_generate_profiles.py` | writes every profile under `src/experiments/thesis/profiles/` and `profiles.manifest`. `--phase00-only` before the ranking; `--winners results/thesis/phase00/winners.json --fused voice --calibration results/thesis/dysphonia_calibration/calibration.json` after it (the Phase 01, BIOMEX, pilot and WORLD profiles carry the winners; the WORLD levels carry the calibrated requests) |
| `01_thesis_phase00_rank.py` | reads the Phase 00 results each profile declares, picks the winner per signal and the best per family by `d_penalized`, writes `winners.json`; reports ties |
| `03_thesis_phase01_significance.sh` | the declared significance families of Phase 01 → `results/thesis/phase01/significance_*.csv` |
| `11_thesis_pfbiomex_significance.sh` | `04_`'s families on the per-fold BIOMEX-DB profiles (`pfbx01_*`) → `results/thesis/pfbiomex/significance_*.csv` |
| `10_thesis_perfold_significance.sh` | `03_`'s families on the per-fold profiles (`pf01_*`) → `results/thesis/perfold/significance_*.csv` |
| `04_thesis_biomex_significance.sh` | the same families on the BIOMEX-DB replication → `results/thesis/biomex/significance_*.csv` |
| `05_thesis_dysphonia_calibration.py` | Praat (parselmouth) calibration of the WORLD rough/tremor requests on real vowels → `results/thesis/dysphonia_calibration/calibration.json` (needed by `00_ --calibration`); about an hour (48 min in the run of record), no training |
| `06_thesis_identity_pilot.py` | verdict of the six `pilot/` profiles (does resynthesis alone move the EER?) → `results/thesis/pilot/pilot_verdict.json` |
| `07_thesis_identity_margin.py` | the powered identity test on per-utterance margins (`thesis_features` output) → `results/thesis/identity_margin/identity_margin_verdict.json` |
| `08_thesis_world_analysis.py` | the WORLD grid: Part A margins (confirmatory, each level minus its control) and Part B EER → `results/thesis/world_analysis/`. `--protocol fixed` (both parts) or `--protocol per-fold --bases ...` (Part B only, on `pfworld`/`pfbxworld` → `world_eer_perfold.csv`: Part A reads `thesis_features`, one extractor per profile, so it does not change with the protocol) |
| `09_thesis_world_floor.py` | the pre-registered floor test of the BIOMEX-DB WORLD null → `results/thesis/world_analysis/world_floor.json` |
| `thesis_cross_profile_significance.py` | the test engine both `.sh` call: per-fold metrics of a family of profiles vs a reference; `--pairing paired\|corrected\|independent`, Holm within the family |
| `thesis_build_phase00_paraconsistent_tables.py` | `tables/phase00_{hc,ae,pca}_{voice,eegpron,eegimag}.csv` |
| `thesis_build_phase01_auth_tables.py` | `--protocol fixed`: `tables/phase01_{auth,controls,dysphonia,energy,extractors}.csv`; `--protocol per-fold` (+ `--fixed-profiles-dir/--fixed-results-dir`): the same five as `perfold_*.csv`, plus `perfold_selection.csv` (the folds' choices) and `perfold_vs_fixed.csv` |
| `thesis_build_biomex_tables.py` | `--protocol fixed`: `tables/biomex_{auth,dysphonia}.csv`, each BIOMEX cell beside its Coretto cell; `--protocol per-fold`: `pfbiomex_{auth,dysphonia,selection}.csv`, beside the Coretto per-fold cell |
| `thesis_rebuild_from_results.sh` | rebuilds every derived file from the committed results, in order (calibration re-check, ranking, profiles, tables, significance, WORLD analyses, base facts, text numbers, PDF), then compares each with git through `thesis_compare_rebuild.py`; `--check` exits 1 on a different result, `--no-calibration` skips the ~50-minute calibration re-check, `--no-pdf` stops before LaTeX; measured 2026-11-26: `REPRODUCED`. The walk-through: [Reproducing the thesis results](../.wiki/Tutorials/Reproducing-the-Thesis.md) |
| `thesis_compare_rebuild.py` | one rebuilt file against its committed version: byte-identical, or JSON value by value within `--rel-tol` with `--ignore-key` wall-clock fields; exit 1 on a different result |
| `thesis_build_text_numbers.py` | `tables/thesis_numbers.tex`: every number the prose quotes (`\tn{key}`), and `CLAIMS`, the qualitative sentences checked against the data; `lvl.*` = the DTWPT level sweeps (`p00lvl`, `p00lvle`, `p00probe`, args `--level-profiles`/`--level-results`); `frm.*` = the frame test (`p00frm`, read from the same two roots) |
| `thesis_gridunesp.sbatch` | one phase as a Slurm array on GridUnesp: `THESIS_PHASE=phase00 sbatch --array=0-63 …` (phase01: `0-141`, biomex: `0-47`, world: `0-149`, bxworld: `0-89`; per-fold protocol: perfold `0-99`, pfbiomex `0-47`, pfworld `0-149`, pfbxworld `0-269` (one unit per task: a unit takes ~11 h, max 13.9 h)). `THESIS_UNITS=a.rep0,b.rep0` restricts it to named units (a trial run) |
| `thesis_grid_watch.sh` | live view of the thesis arrays on GridUnesp, refreshed in place over ONE ssh session: per job the phase, tasks running/pending/finished, units done/failed against the phase total, mean unit time and a time-left estimate, and per running task its unit, its folds done, a task progress bar, unit time, an estimate of the task's time left, task time against the limit (`NEAR LIMIT` past 85%, `MAY HIT LIMIT` by the estimate) and memory. Runs `thesis_grid_status.py` on the login node (sent over stdin: no redeploy) |
| `thesis_warm_feature_cache.sbatch` | fills `results/thesis/feature_cache/` before any per-fold phase, once per deploy: `sbatch --array=0-13 …` (one task per data view; the per-fold units only read the cache and stop on a miss) |

The profile runners themselves are in `testing/` (`run_thesis_profiles.sh`, `run_thesis_smoke.sh`).

## pipeline/cluster/ — any Slurm cluster

| Script | What it does |
|---|---|
| `<name>.env` | the description of a cluster: address, queues, compiler, copier (`gridunesp.env`, `local.env`) |
| `cluster_file.py <file>` | reads and checks a description (the Python half) |
| `_cluster.sh`, `_own_nanny.sh` | the shell half every job sources; the file copier for clusters without job-nanny (`--self-test`) |
| `local_slurm.sh start\|stop\|remove` | a one-machine Slurm in a docker container (`local/`) |

## pipeline/meeting01/ — the conference paper and the cluster

The paper's experiment is the nested leave-one-group-out grid of `profiles/meeting01-loso.json`
(see [Meeting01](../.wiki/Experiments/Meeting01.md)). It runs for weeks, so it runs on GridUnesp
([GridUnesp Deployment](../.wiki/Guides/GridUnesp-Deployment.md)).

**The chain** (numbered by execution order):

| Script | Role |
|---|---|
| `00_meeting01_prevalidate_baselines.sh`, `00_meeting01_prevalidate_gridunesp.sbatch`, `00_meeting01_prevalidation_report.py` | the reduced-GA pre-validation of every family on the development folds (the evidence for removing LSTM/GRU/Transformer-AE from the grid), locally or as one cluster job, and its report |
| `01_meeting01_run_loso.sh` | the full grid, one process per (dataset, outer fold); needs `EXPERIMENT_CONFIRMED=1`; chains into 03 → 02 → 04 when done |
| `01_meeting01_run_loso_gridunesp.sbatch`, `submit_loso_array.sh` | the same on the cluster: one job under job-nanny, or a Slurm array of one-CPU tasks |
| `02_meeting01_build_loso_paper_data.py` | aggregate `*_comparative_metrics.csv` into the paper's pgfplots DAT files |
| `03_meeting01_pca_mean_baselines.py` | PCA and mean-frame reference baselines |
| `04_meeting01_significance_tests.py` | recording-level hierarchical significance tests |
| `05_meeting01_t1_transformer.{sh,py}` | T1: does warm-up or pre-norm get the Transformer-AE off the mean-predictor plateau |
| `06_meeting01_stopping_calibration.py` | measures the stopping rule's skill threshold |
| `07_meeting01_design_study.{sh,py}` | the design study on a logged PyTorch twin of the SNN-AE |
| `08_meeting01_budget_test.{sh,py}` | does the training budget, not the model, decide two pre-validation results |
| `09_meeting01_energy_breakeven.py` | the paper's energy break-even figure and numbers |
| `10_meeting01_learning_curves.py` | the paper's learning-curve figure (fit gap vs generalization gap) |
| `11_meeting01_window_profiles.py`, `11_meeting01_window_gridunesp.sbatch`, `11_meeting01_window_join.py` | the window-length test: its profiles, its jobs (at 1024 samples one per repetition), and the step that joins the repetitions of a fold |
| `12_meeting01_window_validation_gridunesp.sbatch`, `12_meeting01_window_choice.py` | the validation errors of the finished folds, and the length each fold takes; `--tables DIR` writes the two tables of the thesis's appendix (validation and test error at every length, PCA included) |

**Shared modules and cluster tooling** (not numbered: used by the chain, or run by hand):

| Script | Role |
|---|---|
| `meeting01_results.py` | which files of `results/meeting01/` belong to one run, and whether they can be used (shared by 02/03/04) |
| `source_revision.py`, `_provenance.sh` | which code produced a run (the cluster tree has no git metadata) |
| `ensure_datasets.sh`, `check_dataset_progress.sh` | fetch the four datasets (FSDD, AudioMNIST, EEGMMIDB, Siena) into the layout the profile expects; check a running fetch |
| `gridunesp_deploy.sh` | push this checkout to the cluster `CLUSTER_FILE` describes (default: GridUnesp), bootstrap the toolchain, fetch datasets, build (`meeting01`, `thesis`), send the thesis bases |
| `gridunesp_setup_env.sh` | one-time conda toolchain on the cluster |
| `run_gridunesp_docker_sim.sh` | rehearse the cluster toolchain in a local AlmaLinux container (`Dockerfile.gridunesp-sim`) |
| `_gridunesp_env.sh`, `gridunesp_config.py` | SSH credentials and connection settings (read from `.env`, or from the file named in `GRIDUNESP_ENV_FILE`; never printed) — sourced/imported, not run |
| `_job_nanny_reconcile.sh` | after a job, make `~/software/nn/results` hold what the run left, not also what it deleted |
| `monitor.py`, `remote_monitor.sh`, `pull_progress.sh` | live progress of a grid run: locally, on the login node, or on a synced copy |
| `gridunesp_tui.py`, `gridunesp_status_remote.py` | a terminal dashboard of every cluster script (queue, builds, progress, actions) and its remote half |
| `ga_cache.py`, `collect_ga_local.py` | GA per-individual cache: incremental reader, and the SSH collector |
| `dashboard/` | read-only FastAPI web dashboard (`server.py`, `static/`), with `downsample.py` and `sweep_state.py` |

## pipeline/paraconsistentGA/

| Script | Role |
|---|---|
| `01_paraconsistentGA_run_all_profiles.sh` | build, run all 12 NSGA-II population profiles, summarise the Pareto fronts ([paraconsistentGA](../.wiki/Experiments/ParaconsistentGA.md)) |

## analysis/

| Script | Writes / answers | Read by |
|---|---|---|
| `thesis_base_facts.py --biomex --coretto --out` | `results/thesis/base_facts.csv`: the base facts ch. 8 states, from the bases and their verification stamps | `thesis_build_text_numbers.py` (`base.*`) |
| `thesis_ae_input_reference.py --db --out` | `results/thesis/ae_input_reference.csv`: does the AE/PCA input carry the speaker (needs torch) | `thesis_build_text_numbers.py` (`aeinput.*`) |
| `thesis_vector_example.py --db --winners --out` | `tables/thesis_vector_example.tex`: the sizes and the 24 values of one real recording, step by step (keys `vex.*`) | the process figure of ch. 3 (`images/processoPesquisa1.tex`) |
| `thesis_authentication_example.py --db --results --folds --out` | `tables/thesis_authentication_example.tex`: one real fold: how it chose its extractor and its network (keys `cex.*`), then one authentication up to the EER (keys `aex.*`); refuses to write if its EER is not the recorded one | the process figures of ch. 3 (`images/processoPesquisa4.tex` to `6`) |
| `thesis_eeg_band_power.py --db --out` | `results/thesis/eeg_band_power.csv`: where the EEG power lies relative to the DTWPT sub-bands (32 Hz at level 4, 64 Hz at level 3, 128 Hz at level 2; levels, shares, blink count, median energy of a recording) | `thesis_build_text_numbers.py` (`eegpow.*`: ch. 2 table and text, ch. 4, ch. 5) |
| `thesis_eeg_level_effect.py --ref 8f362c196 --results --out` | `results/thesis/eeg_level_effect.csv`: the EER of every EEG grid/control cell at DTWPT level 4 (read from git at `--ref`) and at the per-signal level | `thesis_build_text_numbers.py` (`lvl.eer.*`: ch. 9 `sec:nivelEer`) |
| `compare_ann_ae_torch.py`, `compare_lstm_ae_torch.py`, `snn_gap_ablation_torch.py` | Meeting01: PyTorch twins and ablations that explain the SNN-AE gap | the Meeting01 wiki page |

## data/ — the bases

Full procedure: [Data Bases](../.wiki/Guides/Data-Bases.md).

| Script | Role |
|---|---|
| `import_mat_dataset_to_sqlite.py <root> <db>` | Coretto `.mat` (S01..S15) → `~/Documentos/academico/UNESP/doutorado/databases/database.sqlite` |
| `coretto_download_mirror.py [--dest]` | the public EEG copy (Zenodo record 19502780, 15 zips, MD5 checked, goes on after a stop) → `<databases>/coretto_zenodo` |
| `coretto_verify_mirror.py --db --mirror` | the Coretto SQLite against the Zenodo EEG copy → stamp `<db>.mirror-verified` |
| `coretto_verify_paper.py --db` | the Coretto trial counts against the paper's Tables 3-4 (330 cells, one declared difference) → stamp `<db>.paper-verified` |
| `biomex_download.py --dest` | BIOMEX-DB from Mendeley Data (SHA-256 checked; EEG + voice only) |
| `biomex_inventory.py --src [--csv]` | what each BIOMEX volunteer folder holds (read before changing a rule) |
| `biomex_to_sqlite.py --src --out` | the paired BIOMEX SQLite (`~/Documentos/academico/UNESP/doutorado/databases/biomex.sqlite`) |
| `biomex_verify.py --src --db` | the converted SQLite re-derived by a second path → stamp `<db>.verified` |
| `world_voicing.py --db` | which voices WORLD's Harvest cannot analyse (the 3 BIOMEX-DB windows the base leaves out); `biomex_verify.py` uses it to prove the list |
| `sqlite_reader.py`, `verify_sqlite_roundtrip.py`, `verify_sqlite_full.py` | inspect a SQLite base; older MAT → SQLite fidelity checks |
| `npz_to_pytorch.py` | convert `.npz` model files to PyTorch `.pt` |

## testing/

Details on the ground-truth fixtures: [`testing/README.md`](testing/README.md) and
[Ground-Truth and Smoke Testing](../.wiki/Guides/Ground-Truth-and-Smoke-Testing.md).

**Profile runners (the thesis):**

| Script | Role |
|---|---|
| `run_thesis_profiles.sh [phase00\|phase01\|biomex\|all\|start-over-all]` | the real profiles: resumable, parallel, live dashboard; no default scope |
| `run_thesis_smoke.sh [phase00\|phase01\|biomex\|all]` | the smoke mirror (tiny parameters, same code paths) |
| `thesis_make_smoke_profiles.py` | regenerate `profiles/smoke/` from the real profiles |

**Test suites** (Python; the C++ tests run through `ctest`):

| File | Tests | Runner | In CI |
|---|---|---|---|
| `test_thesis_phase_scripts.py` | the thesis pipeline scripts, and `GeneratedTree` (the tracked profiles are the generator's output) | `python3 <file>` (stdlib unittest) | yes |
| `test_import_coretto.py` | `import_mat_dataset_to_sqlite.py` on small `.mat` files, `coretto_download_mirror.py` without the network | `~/.venv/bin/python <file>` | yes |
| `test_biomex_convert.py` | `biomex_to_sqlite.py` on a synthetic volunteer | `python3 <file>` | yes |
| `test_thesis_base_checks.py` | `coretto_verify_mirror.py`, `coretto_verify_paper.py`, `thesis_base_facts.py` | `python3 <file>` | yes |
| `test_parameter_decisions.py` | every result ran with what its parameter test chose, and the autoencoder choice (`parameter_decisions.py`, `14_`) | `python3 scripts/testing/test_parameter_decisions.py` | yes |
| `test_downsample.py`, `test_ga_cache.py`, `test_sweep_state.py`, `test_meeting01_dashboard_data.py`, `test_remote_ga_collect.py` | the Meeting01 monitoring tools | `python3 -m pytest scripts/testing/test_<name>.py` | yes |

**Ground-truth fixture generators** (developer steps; the fixtures are committed and the C++
parity tests read them without the reference library):

| Script | Fixture → C++ test |
|---|---|
| `gen_pytorch_refs.py` | layers vs PyTorch → `pytorch_parity_gtest` |
| `gen_micro_network_refs.py` | whole micro-networks vs PyTorch → `micro_network_parity_gtest` |
| `gen_lstm_ae_refs.py`, `lstm_ae_torch.py` | the whole LSTM autoencoder vs its PyTorch twin → `lstm_ae_pytorch_parity_gtest` |
| `gen_optimizer_refs.py` | optimizers vs their reference implementations → `optimizer_parity_gtest` |
| `gen_pywt_refs.py` | wavelet sub-band energies vs PyWavelets → `pywt_parity_gtest` |
| `gen_thesis_spectrum_refs.py` | the thesis AE/PCA input vs scipy + PyTorch → `thesis_spectrum_parity_gtest` |
| `gen_independent_refs.py` | independent cross-checks of `SpikeTimeLoss` / `PoissonLatentLayer` (not an external library: read its warning) |

## ci/

Called from `.github/workflows/ci.yml`; renaming one needs the workflow changed too.

| Script | Role |
|---|---|
| `check_core_coverage_gate.sh` | fail if core line coverage is below the gate |
| `run_ci_docker.sh` | the CI pipeline inside Docker (`Dockerfile.ci`) |
| `collect_external_logs.sh` | gather logs from external build steps |

## dev/

| Script | Role |
|---|---|
| `clang-format-changed.sh` | format staged C/C++ files; install as a hook with `cp .githooks/pre-commit-template ../../.git/hooks/pre-commit && chmod +x ../../.git/hooks/pre-commit` (the `.git` is at the repository root) |
| `apply_header_style.py` | apply the file-header style to C++ sources |
| `check_core_coverage.py` | the coverage check, locally |
| `dual_agent_consensus.sh` | cross-check a proposer/antagonist agent report pair ([Dual-Agent Consensus](../.wiki/Development/Dual-Agent-Consensus.md)) |
| `export_wiki_for_anytype.sh [--clean]` | export `.wiki/` as plain Markdown (default `out/anytype/wiki/`) |
| `sync_cross_project_skills.sh` | publish `.claude/commands/` and `.github/skills/` to the global agent directories |

## lib/

| Script | Role |
|---|---|
| `run_eta.sh` | work-weighted, EMA-smoothed ETA, sourced by `run_thesis_profiles.sh` and `01_meeting01_run_loso.sh` |
| `thesis_dysphonia_lib.py` | compiles the thesis's own `VoiceDysphonia.cpp` (vendored WORLD) into a shared library for ctypes; used by `05_thesis_dysphonia_calibration.py` and `data/world_voicing.py` |
