# Meeting01: what does spiking cost an autoencoder? (was "Experiment04")

## Start here (state on 2026-11-13)

**The question.** A spiking autoencoder (SNN-AE) is often presented as the cheap one. Is it,
once it is compared fairly? The paper *What Does Spiking Cost an Autoencoder?*
(`documentation/07-articlesProduced/meeting01/paper.tex`) answers on four bases: FSDD and
AudioMNIST (spoken digits), EEGMMIDB and Siena (EEG). Each SNN-AE is compared with its
**matched control** `ann-ae` (the same network with a leaky ReLU instead of the LIF neuron), PCA,
and the mean frame, under **nested leave-one-group-out** cross-validation. Architectures are
chosen by a small GA inside the training groups only.

**What is current.**

| Item | Where |
|---|---|
| the profile of record | `src/experiments/meeting01/profiles/meeting01-loso.json` (results_format 15) |
| the run of record | GridUnesp jobs 5415096-5415119, synced to `results/meeting01/` — [§ The grid of record](#the-grid-of-record-jobs-5415096-5415119-results_format-15-2026-12-25) |
| results → paper data | `scripts/pipeline/meeting01/03_` → `02_` → `04_` (then `05_`–`10_` for the studies), writing `documentation/07-articlesProduced/meeting01/data/` — [`scripts/README.md`](../../scripts/README.md#pipelinemeeting01--the-conference-paper-and-the-cluster) |
| running it (weeks) | [GridUnesp Deployment](../Guides/GridUnesp-Deployment.md) |
| the code | `src/experiments/meeting01/` ([README](../../src/experiments/meeting01/README.md)) |

**How to read the rest of this page.** It is a log, oldest first. Each section records one
defect or decision, why it was made, and the `results_format` it introduced. The LSTM, GRU and
Transformer autoencoders of the early sections were **removed from the grid** on 2026-11-02
([§ Sequence baselines removed](#sequence-baselines-removed-and-measured-once-2026-11-02)), and
the `article-*.json` profiles were deleted on 2026-09-23. Sections that describe them are
history, not instructions.


## Reviewer-driven revision (`meeting01-loso.json`)

> **The problem this fixes.** The original study pooled every window, shuffled,
> then split — so the same speaker *and the same recording* landed in both train
> and validation. Reported error then partly measured memorization, not
> generalization. A reviewer flagged this as a strong-reject defect.
>
> **The fix.** Nested six-fold **leave-one-group-out** cross-validation. A
> *group* is the speaker (FSDD, AudioMNIST) or the EEG subject (eegmmidb, siena;
> the group directory a recording's `.edf` file lives in — see below). Windows
> are partitioned by group *before any pooling*; per fold: test block = one
> group-block, validation block = the next (rotating), the rest train. The SNN's
> architecture (encoder depth/width, encoding, input-transform, `v_th`, `alpha`)
> is NSGA-II-searched on the **validation block only** ([details below](#nsga-ii-architecture-search-added-2026-09-22-grid-removed-2026-09-22)),
> then the winner is retrained on train ∪ validation (early-stopping on a
> recording-disjoint monitor carved from train) and evaluated **once** on the
> test block. A startup assert aborts the run if any group or `recording_id`
> crosses a split; a `*_split_manifest.json` records the partition.

### Three datasets (multi-dataset answer to "one small database")

> **Dataset swap, 2026-09-22 → 2026-09-23.** The grid originally paired the two
> spoken-digit datasets with `mitbih` (single-lead ECG) as its third, structurally
> different signal — the point being "not just audio". 2026-09-23: `mitbih` was
> replaced by *two* EEG datasets instead of one, per direct request, so the grid
> now has **four** datasets. `mitbih`'s loader code (`Meeting01MitBih.{hpp,cpp}`,
> dataset name `"mitbih"`) was **not deleted** — it still parses and dispatches
> correctly, it is simply no longer listed in `meeting01-loso.json`'s
> `evaluation.datasets`. The heading below still says "Three" because renaming a
> stable anchor breaks every internal link to it; read it as historical, the table
> is current.

| key | signal | group | #groups / K | per-recording window cap | root (default) |
|---|---|---|---|---|---|
| `fsdd` | spoken digits, 8 kHz | speaker | 6 / 6 | none | `.../databases/fsdDataset` |
| `audiomnist` | spoken digits, offline-resampled 48→8 kHz | speaker | 60 / 6 | 2 | `.../databases/audioMNIST_8k` |
| `eegmmidb` | EEG, 64 ch (signal 0 read), 160 Hz, EDF+ | subject (parent dir) | 109 / 6 | 40 | `.../databases/eegmmidb` |
| `siena` | EEG, up to 35 ch (signal 0 read), 512 Hz, EDF; filtered at 512, windows cut at 160 Hz (format 13, [why](#siena-at-160-hz-results_format-13-2026-11-10)) | subject (parent dir) | 14 / 6 | 40 | `.../databases/siena` |

**Why a new loader, not the existing `EEGLoader`.** The codebase already has an
EEG loader (`nn::dataLoaders::EEGLoader`), but it reads a MAT-file/sqlite
"imagined speech" format for the `thesis`/`paraconsistentGA` experiments — a
different format, a single dataset, not wired into meeting01. `eegmmidb` and
`siena` are public PhysioNet corpora distributed as **EDF** (European Data
Format, Kemp et al. 1992), a different binary layout entirely. Rather than an
offline edf→WFDB conversion step, `Meeting01Eeg.{hpp,cpp}` reads EDF directly:
fixed 256-byte main header, `ns × 256` bytes of per-signal header fields, then
2-byte little-endian samples — parsed and cross-checked against the format spec's
own worked example before being wired in. It reads signal 0 of every `.edf`
file (assumed to be an EEG channel — verified 2026-09-23 against real
downloaded file headers: signal 0 is labelled `EEG Fp1` for Siena and `Fc5.`
for eegmmidb, both genuine 10-20-system electrode positions, not a status/EKG
channel).

**Why the group is a directory name, not a filename.** Both target corpora
organize files as one subdirectory per subject — `PNNN/PNNN-M.edf` for
Siena, `SNNN/SNNNRMM.edf` for eegmmidb — so `EegWindowDataset` takes each
`.edf` file's *immediate parent directory name* as the leave-one-group-out
group, with no dataset-specific filename parsing needed. This is the same
"group = whatever the LOSO split must never let leak across train/val/test"
idea as `fsdd`/`audiomnist`'s per-speaker grouping and `mitbih`'s per-record
grouping — only *where the loader reads the group from* differs.

- `dataset.sources[]` in the profile gives each dataset its `root` / `window_size` /
  `cv_num_folds` / `sample_rate` / `max_windows_per_recording` / `loso_max_{train,val,test}_windows`;
  unset fields inherit the singular `dataset.*`. `Meeting01Config::Dataset::resolve(name)`
  does the merge.
- **Stratified per-fold window caps** (`loso_max_train_windows` 1200, `loso_max_val_windows`
  300, `loso_max_test_windows` 1500 in `meeting01-loso.json`): after the LOSO split,
  `stratified_window_cap` subsamples each partition balanced by speaker, digit and recording
  ([since format 10](#the-windows-were-wrong-results_format-10-2026-11-04); before, it walked a
  sorted list and stopped at the cap). Full pooled FSDD is ~27k train windows/fold —
  intractable at batch-size 1 across the GA's population(10)×(1+generations(8))=90 SNN
  trainings × 5 seeds × 18 (dataset, fold) processes. The caps do **not** touch the leave-one-group-out structure
  or the recording-level statistical unit; they bound per-epoch cost. `cap <= 0` = unlimited.
  Per-epoch progress prints as `[loso] <ctx> epoch N/M train=… val=…` (`Meeting01EpochLogger`,
  to stderr — survives nohup, where the `ProgressManager` bars collapse to one line).
- **Grouped folds:** `assign_speaker_fold` partitions the sorted group ids into `K`
  contiguous blocks (reduces to plain leave-one-speaker-out when `#groups == K`).
- **Loaders:** `fsdd`/`audiomnist` reuse `FsddWindowDataset` (AudioMNIST filenames
  `digit_speaker_index.wav` parse identically; convert to 8 kHz mono first, e.g.
  `sox in.wav -r 8000 -c 1 -b 16 out.wav`). `mitbih` uses `MitBihWindowDataset`
  (`Meeting01MitBih.{hpp,cpp}`) — a minimal WFDB format-212 reader (non-recursive
  `.hea` scan, 12-bit two's-complement decode, physical units via header gain/baseline);
  loader still present, `"mitbih"` no longer in the active profile's `evaluation.datasets`.
  `eegmmidb`/`siena` both use `EegWindowDataset` (`Meeting01Eeg.{hpp,cpp}`) — a minimal
  EDF reader (recursive `.edf` scan, header self-check against its own declared byte size,
  reads data records until a short read rather than trusting `n_data_records`, digital→
  physical via the header's min/max, group = parent directory name).
- Tests: `loaders_gtest` (the EDF loader on hand-built `.edf` fixtures, e.g.
  `EegSyntheticEdfDecodesAndGroupsBySubject`: runs everywhere, no corpus needed),
  `loaders_corpus_gtest` (the five real corpora through the real loaders; opt-in, see below),
  `meeting01_split_audit_gtest`, `profile_audit_gtest` (`DatasetSourceResolution…`).

  **Real-corpus tests are opt-in, and never skip.** The corpora are large and not in the
  repository. `cmake --preset=max-performance -DNN_TEST_DB_ROOT=<dir>` registers, with ctest, the
  suite of every corpus found under `<dir>` (`fsdDataset`, `audioMNIST_8k`, `mitbih`,
  `eegmmidb`, `siena`) and prints which suite it left out. Without the variable none is
  registered (CI is in that case). Run directly, `loaders_corpus_gtest` reads `NN_TEST_DB_ROOT`
  from the environment, and a test whose corpus is missing FAILS naming the directory to provide:
  these tests used to `GTEST_SKIP`, which a CI log reads as a pass, and hard-coded one
  developer's path.

### Running it

One process per **(dataset, fold)**:

```bash
cd software/nn
EXPERIMENT_CONFIRMED=1 ./scripts/pipeline/meeting01/01_meeting01_run_loso.sh
# loops --dataset {fsdd,audiomnist,eegmmidb,siena} --cv-fold 0..5, then 03_ (PCA/mean,
# k = each dataset's latent_dim) → 02_ (paper tables) → 04_ (recording-level significance).
```

Outputs are tagged `meeting01_loso_<dataset>_fold<f>_*`. Weeks-scale even with the
window caps; run once, checkpoints cleared first.

### Live monitoring

Each `meeting01` process appends structured events to
`results/meeting01/<run_tag>_<dataset>_fold<f>_events.jsonl` (schema v1, written by
`Meeting01Events.cpp` + the `Meeting01EventCallback` training hook). Events:
`session_begin` (search space, seed, caps, git commit, backend), `fold_begin` /
`fold_end`, `config_begin` / `epoch` / `train_end` / `config_end` per trained model,
`epoch_progress` (throttled intra-epoch heartbeat — one line per ~5 s of a slow
epoch: batch fraction, running batch loss, epoch ETA; a fast epoch emits none),
`config_selected` (GA-selected SNN winner), `session_end` / `session_error`. Raw values at
full precision; NaN → `null`. Emitting never gates training — pure side output.

```bash
# attach anytime, in a separate terminal (18 processes write 18 files; the monitor
# tails all of them and folds a single session view)
python3 scripts/pipeline/meeting01/monitor.py --run-tag meeting01_loso
python3 scripts/pipeline/meeting01/monitor.py --plain          # non-interactive / piped
python3 scripts/pipeline/meeting01/monitor.py --self-test      # CI known-answer check
```

The dashboard (needs `rich`, in `scripts/requirements.txt`) has four panels:
**SESSION** (identity, done/running/failed, rough ETA, the grid summary), **TRAINING
NOW** (the active config: epoch bar, plus — for epochs slower than ~5 s — a live
batch bar with running loss and epoch ETA; train/val, best-val @ epoch, train/val
gap, epochs-since-improvement, train/val sparklines), **COMPLETED** (every finished config
ranked by held-out test loss — else best inner-validation loss — plus, once SNN
configs finish, **descriptive** marginal best-val per sweep dimension and
per-(model, encoding) `mean ± std`), and **RECENT** (event tail). Read-only — start,
kill, re-attach freely; `Ctrl-C` exits. `monitor.py --rank N` prints one completed
config's full detail (all metrics + reproducibility). `--no-tui` on the `meeting01`

#### Web dashboard (FastAPI + Plotly.js)

A browser-based alternative to the `rich` TUI — same read-only philosophy, richer
visualizations. Serves a SPA from `dashboard/static/`. No C++ changes required.

```bash
# start the dashboard (needs fastapi + uvicorn in the venv)
~/.venv/bin/python scripts/pipeline/meeting01/dashboard/server.py --results-dir results/meeting01

# or with explicit run tag
~/.venv/bin/python scripts/pipeline/meeting01/dashboard/server.py --results-dir results/meeting01 --run-tag meeting01_loso
```

Defaults are `--host 127.0.0.1 --port 8000`, so the dashboard is at
`http://localhost:8000/`. It binds loopback only; it is a read-only view with no
authentication, so do not expose it on a shared network.

**Architecture.** The server (`dashboard/server.py`) is a FastAPI app that tails
events + GA cache files on disk, same as the TUI monitor. A single `RunWatcher`
per `(results_dir, run_tag)` polls every `POLL_INTERVAL` (2 s) and holds the last
snapshot, so N browser tabs cost one set of file reads, not N.

Every endpoint below takes the same `results_dir` and `run_tag` query parameters.

| Endpoint | Method | Description |
|---|---|---|
| `/api/session` | GET | Session overview (total cells, done/running/failed, per-dataset counts, elapsed/ETA) |
| `/api/folds` | GET | 2D grid of (dataset × fold) cells with status and active config |
| `/api/configs/active` | GET | All currently training configs with epoch/batch progress |
| `/api/configs/completed` | GET | Finished configs ranked by best validation loss |
| `/api/configs/{config_id}/history` | GET | Full epoch history for one config |
| `/api/marginals` | GET | Per-sweep-dimension marginal best-val (once enough configs complete) |
| `/api/aggregation` | GET | Per-fold/per-dataset aggregated results |
| `/api/events` | GET | Last N events from the event tail |
| `/api/ga/summary` | GET | Per-cell GA progress: Pareto frontier, generations, `progress` series, per-family breakdown |
| `/api/ga/individuals` | GET | Raw individuals for the **in-flight** searches (see the cap note below) |
| `/api/ga/remote` | GET | GA data from the last local `collect_ga_local.py` output |
| `/api/ga/remote/collect` | POST | Trigger one SSH collection from GridUnesp (needs `.env` credentials) |
| `/api/runs` | GET | Historical run tags discovered by globbing `*_events.jsonl` |
| `/api/stream` | GET | SSE — named frames pushed as training progresses |
| `/api/health` | GET | Liveness probe |

**SSE event types:** `summary`, `fold_grid`, `active_configs`, `completed_configs`,
`marginals`, `aggregation`, `events`, `ga_summary`, plus an unconditional
`heartbeat` carrying the last-poll timestamp. A panel frame is sent **only when
its serialized payload has changed** (`SseDedupe`), so a tab left open for days
does not re-send byte-identical `aggregation`/`completed_configs` frames every
2 s; the heartbeat still fires each tick to prove the stream is alive. Frames are
serialized with `allow_nan=False`, and a panel that cannot be serialized is
skipped rather than killing the stream. The client
(`dashboard/static/app.js`) re-renders panels on each named event, with 400 ms
debounced flushes to avoid layout thrashing.

**Browser tabs:**

- **Overview** — fold grid (color-coded cells: blue=running, green=done,
  orange=failed, grey=queued), session summary, elapsed/ETA.
- **Training Now** — active config cards with epoch progress bar, batch loss chart
  (live), train/val loss overlay with best-epoch marker. Charts use LTTB downsampling
  (MAX_POINTS=500) to keep Plotly responsive.
- **Architecture Search** — GA Pareto frontier scatter (MSE vs inference cost) and a
  log-scale generation-progress chart per cell, both driven by the compact
  `progress` series (`[{gen, n, best_val_mse, best_cost}]`) that the server
  computes in `GaSearchState.progress`. "Collect from GridUnesp" triggers an SSH
  fetch (below).
- **Comparison** — sortable table of completed configs (click column headers),
  best-val-per-fold highlighted in green.
- **Events** — raw event tail with search, colored by event type.
- **Historical Runs** — run tags found by globbing `<results_dir>/*_events.jsonl`,
  with event-file counts and datasets per run, plus a Rescan button. Fetched on tab
  open rather than pushed over SSE (run history changes once per run, so
  re-globbing it every 2 s would be wasted work).

**GA remote collection.** `GET /api/ga/remote` reads the last complete record from
`<results_dir>/<run_tag>_ga_remote.jsonl`, produced by `collect_ga_local.py`.
`POST /api/ga/remote/collect` triggers a one-shot SSH fetch. The endpoint is
**synchronous** and bounded by `SSH_TIMEOUT_S` (60 s): one SSH round-trip plus a
cold `conda activate`. Run it against a single-worker server — with several
uvicorn workers a burst of clicks fans out into concurrent SSH sessions, which is
what GridUnesp's lockout policy punishes.

Both the CLI and the endpoint read credentials from
`scripts/pipeline/meeting01/.env` (`GRIDUNESP_USER`, and `GRIDUNESP_PASSWORD` for
password auth). Two mutually exclusive auth modes are supported — see
[GridUnesp Deployment §7](../Guides/GridUnesp-Deployment.md#7-remote-ga-collection-from-the-dashboard).

**Known operational prerequisite.** The remote command imports `collect_ga` from
`scripts/pipeline/meeting01/gridunesp_status_remote.py` **on the cluster**. If the
cluster checkout predates that function, collection fails with
`ImportError: cannot import name 'collect_ga'`. Check the remote tree before
relying on this button; see the deployment guide.

**Bounded GA state.** GA cache files are deleted on successful completion, so
`RunWatcher` collapses a search's per-individual state into a summary once its
file disappears and keeps at most `MAX_GA_FINISHED` (64) such summaries. Without
that, a 480-cell run would retain every genome and re-serialize all of them into
every SSE frame for weeks. A consequence: `/api/ga/individuals` covers in-flight
searches, not finished ones.

**Performance optimizations:** LTTB downsampling in `charts.js` limits line
charts to 500 points. Debounced SSE renders (400 ms `FLUSH_MS`) batch multiple
panel updates into a single DOM flush, and Plotly `react()` calls are debounced so
a burst of frames does not trigger a re-layout per frame. Training and GA charts
render only when their tab is active (lazy rendering), which matters because
Plotly needs a non-zero-size container to measure. The GA convergence y-axis is
logarithmic, since `val_mse` for an SNN spans several orders of magnitude over a
run.

**Static file serving.** `app.mount("/", StaticFiles(directory=..., html=True))` serves
`dashboard/static/{index.html,style.css,api.js,charts.js,app.js}`. The mount must
be registered last in the FastAPI app (it catches `/*`).

### Statistics & paper data

- **Primary estimand:** recording-level paired difference `d_r` (bootstrap over
  recordings, Wilcoxon, Holm across references), **per dataset**. Group-level and
  seed-level are robustness only. `04_meeting01_significance_tests.py` →
  `meeting01_loso_<ds>_significance_recording.tex` + `meeting01_loso_significance.json`.
- `02_meeting01_build_loso_paper_data.py` → `paper_loso_<ds>_{summary,recon_by_encoding,mse_plot}.csv`
  + `paper_loso_<ds>_snn_selection.tex` (mean ± std over 5 seeds; best cell bolded).
- Model inventory: **four trained families** (SNN-AE, LSTM-AE, GRU-AE, Transformer-AE)
  + PCA (`k` = the dataset's `latent_dim`) and mean-frame references, fitted on train ∪ val
  and scored against the analog window like the families — see
  [The References Were Scored Against the Wrong Thing](#the-references-were-scored-against-the-wrong-thing-found--fixed-2026-10-06).
  SNN `dense/conv1d/recurrent` are *input transforms* selected per fold, not families.
- Paper: `documentation/07-articlesProduced/meeting01/paper.tex`
  (`\resultsForDataset` macro, one block per dataset).

> **Fixed: AudioMNIST window degeneracy (found 2026-09-16, live LOSO run; fixed 2026-09-23, before any run started on this data — no re-run risk).**
>
> **The symptom.** A handful of `meeting01_loso_audiomnist_fold*_comparative_metrics.csv`
> rows report `mse == 0.000000` for `model=snn-ae, encoding=direct, architecture=recurrent`
> (mostly `alpha=0.8`) — on the held-out **test** speaker too, across all 5 seeds. That
> looks like the model reached perfect reconstruction; it has not.
>
> **The mechanism.** `load_grouped_windows` (`Meeting01Dataset.cpp`) filters strictly by
> `source_window_index`, in sequential order, with no silence trim. The stratified
> train/val/test split then round-robins **one window per recording** to fill its quota
> (`loso_max_{train,val,test}_windows`). AudioMNIST has far more distinct recordings per
> fold than the quota needs, so index 1+ is never reached — every sampled AudioMNIST
> window, train and test, is window 0 (the first 32 ms at 8 kHz) of its recording.
> Confirmed directly: `source_window_index` distribution over a real fold was `{0: 1200}`
> (train) and `{0: 1500}` (test) — no other index appeared.
>
> **Why AudioMNIST and not FSDD.** Raw WAV inspection: AudioMNIST's first 32 ms is a
> near-silent lead-in (`audioMNIST_8k` recordings begin quiet — raw int16 values in
> roughly ±2..±12) in essentially every file, whereas FSDD's window 0 already carries
> real speech amplitude (hundreds) or a recording-specific pattern. `zscore_inplace`
> forces `std == 1` regardless of original scale, so AudioMNIST's near-silent window 0
> gets amplified into a shape that is virtually identical across the whole corpus. Direct
> measurement on a real fold, `encode_sample("direct")` + `apply_snn_architecture_transform`
> (`"recurrent"`, `alpha=0.8`, `v_th=1.0`) over every train+test window:
>
> | dataset | unique spike patterns | mean pairwise Hamming distance |
> |---|---|---|
> | AudioMNIST | 1 / 2700 | 0.0000 |
> | FSDD | 1144 / 1500 (test only) | 0.21 |
>
> The autoencoder is not learning digit reconstruction for this config — it is
> memorizing one near-constant "silence" spike train, which trivially reconstructs on
> train and on the LOSO-held-out test speaker because that speaker's window is the same
> degenerate pattern. `alpha=0.8` (fastest leak) concentrates the exact-`0.000000` hits
> because it is most sensitive to reproducing that one fixed shape precisely; `0.9`/`0.99`
> blur it just enough to land above the CSV's 6-decimal rounding floor instead of on it.
>
> **Scope.** Was not limited to the rows that printed exactly `0.000000`: every model/config
> trained on AudioMNIST in the affected run was trained on 32 ms of near-silent recording
> lead-in, never the spoken digit — so any *past* AudioMNIST reconstruction numbers from
> before the fix below remain suspect, not only the exact-zero rows.
> `02_meeting01_build_loso_paper_data.py::check_degenerate_reconstruction` still flags this
> automatically (`paper_loso_<ds>_CAVEATS.txt`, >2% of a dataset's test rows below
> `mse=1e-4`) whenever the paper tables are built — kept as a safety net after the fix below,
> not removed, since it catches the *symptom* (degenerate reconstruction) regardless of
> cause, and costs nothing when the run is healthy.
>
> **The fix (2026-09-23).** `stratified_window_cap` (`Meeting01Dataset.cpp`, declared in
> `Meeting01Dataset.hpp` for direct unit testing — see `StratifiedWindowCap.*` in
> `split_audit_gtest.cpp`) now shuffles each recording's own candidate-window list with a
> seeded `std::mt19937` **before** the round-robin loop runs, instead of always handing the
> loop `idxs.front()` in ascending `source_window_index` order. Candidate fix (a) from the
> original note — silence-trim/VAD before windowing — was rejected: it changes what a
> "window" *is* for every dataset, not just AudioMNIST, and trims are themselves a source of
> leakage/selection bias that would need its own validation before trusting it. Candidate fix
> (b) as literally worded ("round-robin over `(recording,
> window_index)` pairs") would **not** have worked: a plain round-robin over those pairs in
> a fixed, deterministic order still drains every recording's index 0 before any recording's
> index 1 is reached — the bug is the deterministic *order*, not the grouping. The shuffle is
> the part that actually breaks the "always index 0" bias, while leaving the round-robin's
> per-recording/per-speaker fairness guarantee (the thing that made caps safe in the first
> place) untouched. Same seed → same kept windows (reproducible); different seed → different
> window-index mix.
>
> **Why this was safe to change without a re-run.** The multi-day live GridUnesp LOSO run
> referenced above had not started as of the fix date — this repo was still at the
> dataset-swap/deployment-tooling stage (CHB-MIT → Siena, `gridunesp_deploy.sh`). No
> published result depends on the pre-fix behavior.
>
> **Verification.** `meeting01_split_audit_gtest` gained two tests:
> `StratifiedWindowCap.ShuffleDiversifiesKeptWindowIndex` reproduces the exact bug shape (50
> recordings, 2 candidate windows each, cap=30 — more recordings than the cap needs, exactly
> like AudioMNIST) and asserts the kept set is *not* 100% `source_window_index == 0`, plus
> that per-recording fairness still holds (one window per recording, no recording
> double-counted). `StratifiedWindowCap.DeterministicForFixedSeed` asserts the same seed
> produces byte-identical output across two independent calls. Full suite: 3206/3207 passing
> (the one failure, `SienaRealCorpusLoadsAndGroupsBySubject`, is pre-existing and unrelated —
> partial Siena download in this environment, not this fix).
>
> **Reframed as a reusable transform (2026-09-23).** The inline `std::mt19937` shuffle above
> was factored out into `nn::transforms::RandomIndexCrop` (`include/utility/
> RandomIndexCrop.hpp`) — this framework's PyTorch-style `nn::transforms::ITransform`/
> `Compose` system (previously only wired into `autoencoderRunner`) now also covers meeting01.
> `stratified_window_cap` calls `RandomIndexCrop(seed)` once and applies it per recording,
> which is the exact same `std::mt19937` + `std::shuffle` call sequence as before — same seed,
> byte-identical output, confirmed by re-running `StratifiedWindowCap.*` unchanged after the
> refactor. `RandomIndexCrop` is the discrete counterpart of a new, genuinely general
> `nn::transforms::RandomCrop` (the literal `torchvision.transforms.RandomCrop` analogue,
> cropping one random window from a continuous signal) added alongside it for any future
> dataset that loads lazily instead of pre-slicing. See [Core/DataLoaders.md](../Core/DataLoaders.md#transforms)
> for the full transform catalogue, including the three normalizers' easy-to-confuse shape
> conventions (`WindowZScore`, used by all three meeting01 loaders as of this change, replaces
> the ad hoc `zscore_inplace()` call sites with the same underlying numeric implementation).
>
> **EEG preprocessing gap closed (2026-09-24).** Literature review found the standard practice
> for both Siena and eegmmidb (and EEG deep learning generally) is bandpass 0.5-40 Hz + mains
> notch (50 Hz Italy/Siena, 60 Hz US/eegmmidb) applied **before** normalization — this loader
> previously z-scored the raw signal directly, with no filtering at all. `EegWindowDataset`
> (`Meeting01Eeg.cpp`) now runs `nn::utility::bandpass_notch` on each full recording before
> windowing (see [Core/DataLoaders.md](../Core/DataLoaders.md#transforms) for why this has to
> happen on the full recording, not per-window, and for a real, unrelated FIR-normalization bug
> this work found — and left unfixed, zero blast radius today — in
> `wave/filter_operations.hpp`). Verified with frequency-response tests (sine tone in-band
> survives near-unity gain; sub-0.5 Hz drift, above-40 Hz noise, and the mains tone are all
> attenuated >90%), not just "matches its own formula."
>
> **Activity mask for FSDD/AudioMNIST zero-padded windows (2026-09-24).** A *different*
> issue from the degeneracy above: `FsddWindowDataset` zero-pads the *last*, trailing
> window of any recording whose length isn't a multiple of `window_size` (unaffected by
> `RandomIndexCrop` — that fix addresses which window gets *selected*, not what a selected
> window's *content* is). The reconstruction loss for all four model families counted that
> padding as real signal to reconstruct, with no error or warning. `WindowMetadata` gained
> `valid_length` (real, non-padded sample count); `MSELossImpl::set_mask()`
> (`include/layers/losses/MSELoss.hpp`) and `Trainer::fit_supervised_masked()`
> (`src/core/training/Trainer.hpp`, purely additive — every existing `Trainer`/`MSELossImpl`
> caller across `thesis`/`autoencoderRunner`/core tests is unaffected) exclude the padded
> region from both training loss and reported evaluation metrics
> (`mse_between_masked`/`mae_between_masked`,
> `include/statistics/reconstruction_metrics.hpp`). A second, independent bug found in the
> same investigation: z-score was previously computed over the *whole* padded window,
> contaminating its statistics and leaving the padded tail no longer even literally zero —
> fixed to normalize only the real prefix. See
> [Core/DataLoaders.md](../Core/DataLoaders.md#activity-mask--excluding-zero-padding-from-the-loss-not-from-the-window)
> for the full mechanism and a worked example, and
> [Core/Layers.md](../Core/Layers.md#mselossimplset_mask--restricting-a-loss-to-part-of-a-tensor)
> for the loss-side API. EEG (`eegmmidb`/`siena`) and MIT-BIH are unaffected — those loaders
> drop a trailing partial window instead of padding it.
>
> **Denoising-autoencoder corruption, all 4 model families (2026-09-24).** Third and last of
> a 3-task sequence (bandpass+notch → activity mask → this). Vincent et al. (2008 ICML, 2010
> JMLR): corrupt the encoder's input with noise, keep the reconstruction target clean, so the
> network can't cheat toward a low loss by approximating the identity function — it has to
> learn signal structure well enough to denoise. New `nn::transforms::GaussianNoise`
> (`include/utility/GaussianNoise.hpp`, elementwise `out = x + N(0, std²)`, same stateful-RNG
> contract as `RandomCrop`/`RandomIndexCrop`) is applied to the raw analog window ONCE per
> run/seed, before `encode_sample`, in `make_triples` — not per epoch. A per-epoch option via
> `Trainer::sample_transform_` was considered and rejected: that hook only sees the tensor
> AFTER encoding, where adding Gaussian noise to a 0/1 spike train has no physical meaning.
> Applying it before encoding keeps the corruption physically meaningful and identical across
> SNN/LSTM/GRU/Transformer-AE — the same reasoning that already pins poisson encoding to one
> draw per run instead of resampling every epoch. New `model.denoising_noise_std` config field
> (default `0.0`, exact no-op — `GaussianNoise` short-circuits at `std=0` instead of hitting
> `std::normal_distribution`'s stddev=0 UB) means every profile written before this feature
> trains byte-identically to before. Validation/test input is never corrupted
> (`apply_noise=false`) — only training input is; the target and the activity mask (above) are
> always built from the clean sample. See
> [Core/DataLoaders.md](../Core/DataLoaders.md#denoising-autoencoder-corruption) for the full
> mechanism, the corrupted-input/clean-target diagram, and the per-epoch-vs-per-run tradeoff
> table.

---

## Encoding and Surrogate-Gradient Fixes (found + fixed 2026-09-21, pre-GridUnesp audit)

> **The problem this fixes.** A state-of-the-art audit ahead of the GridUnesp submission
> found `Meeting01Encoding.cpp`'s `poisson` and `latency` encodings — the core independent
> variable of the encoding comparison — diverging from both the literature and this
> project's own paper text (`documentation/07-articlesProduced/meeting01/paper.tex` already
> described the intended full-range design; the code had drifted from it).
>
> **Poisson encoding normalized by `max_v` only** (`clamp(sample/max_v, 0, 1)`). Every
> sub-mean, post-z-score sample — roughly half the signal, by construction — is negative,
> so it was silently clamped to firing probability 0. `latency`, by contrast, already used
> the full `(sample - min_v) / range`. This asymmetry meant `poisson` and `latency` were not
> being compared on the same information content: one discarded half the window's dynamic
> range, the other didn't. **Fix:** `poisson` now uses the same full-range
> `(sample - min_v) / range` as `latency`.
>
> **Latency encoding was a threshold-crossing/step code, not TTFS.** `encoded.at(t,d) =
> (t >= t_spike) ? 1 : 0` fires at `t_spike` and *stays on* afterward (~50% duty-cycle
> spike trains), whereas canonical time-to-first-spike coding (Thorpe; Mostafa 2017; Comşa
> et al. 2020/2021) is exactly one spike per channel, silent otherwise. **Fix:**
> `(t == t_spike) ? 1 : 0` — single spike, matching the paper's own description
> ("A binary step fires once per element") which the old code never actually implemented.
>
> **Surrogate gradient.** `meeting01`'s SNN-AE previously fell back on the framework's
> `ExponentialSurrogate` default (see [SNN and Surrogate Gradients](../Concepts/SNN-and-Surrogate-Gradients.md#surrogate-gradient-methods)).
> ArcTan has been the default spike-derivative estimator in snnTorch since 2023, with
> heavier gradient tails that avoid the saturation Exponential/Boxcar show away from
> threshold. A new opt-in field, `AutoencoderConfig::surrogate_gradient` (default
> `nullptr` — every other experiment's behavior is unchanged), lets `meeting01::make_snn_cfg`
> (`Meeting01Training.cpp`) select `ArcTanSurrogate` without touching `thesis`/
> `autoencoderRunner`/demos. `LifBPTT::compute_grad_step` already calls
> `surrogate_gradient->calculate_scalar()` polymorphically — no per-type special-casing —
> so this is a config-level swap, not a new code path per surrogate.
>
> **Parameter matching.** The paper's Limitations section ("Dimension-matched, not
> parameter-matched") now explicitly covers the whole comparison set (SNN-AE, LSTM-AE,
> GRU-AE, Transformer-AE share $H=64$/$d=32$, not trainable-parameter count $P$), not just
> the Transformer-AE as before — `parameter_count_gtest.cpp` already verifies GRU-AE has
> fewer parameters than LSTM-AE at matched dims (3 gates vs. 4), and the SNN-AE carries its
> own biophysical parameters ($R$, $C$, $V_{th}$) with no non-spiking analogue.
> *(Superseded 2026-09-23: only $d$ is still shared, per dataset — 16 audio, 64 EEG — and
> $H$ is a searched gene; see [`latent_dim` is fixed, not evolved](#latent_dim-is-fixed-not-evolved--on-purpose).)*
>
> **Verified.** New direct coverage for `Meeting01Encoding.cpp` (`meeting01_encoding_gtest`,
> previously zero) plus new `ArcTanSurrogate` unit + `LifBPTT` integration tests
> (`layers_spiking_basic_gtest`, `spiking_mechanisms_gtest`) — 111 tests, zero regressions.
> Re-validated end to end with the GridUnesp docker toolchain sim (138/138 build steps).
>
> **Consequence for the Results tables below.** They were generated under the *pre-fix*
> encoding implementation — the Poisson numbers in particular reflect the max-only bug, and
> the specific MSE/R²/spike-rate values will change on the next LOSO run. Treat them as
> historical (pre-2026-09-21), not current, until the pipeline is rerun.

---

## The Missing Time Axis (found + fixed 2026-09-22, second pre-GridUnesp audit)

### Start with the thing that was wrong

A spiking neuron does not compute an answer from one snapshot. It charges up, fires,
resets, charges again. Take that sequence away and it is no longer a spiking neuron — it
is a step function with extra parameters that never get used.

`meeting01` ran with `time_steps = 1`.

That single number is the root of everything in this section. The framework itself warns
about it ([Time-Steps](../Concepts/Time-Steps.md): *"Default 0 = unset and RAISES — never
assume 1"*), and `meeting01` was assuming 1 anyway.

### Where the confusion came from

A window is 256 audio samples. The old code treated *those 256 samples* as the time axis,
and told the network there was 1 time step. Two different things were both called "time":

```
OLD  encode_sample(window)  ->  (256, 1)      network time_steps = 1
     row = window sample #             "1 neuron, observed for 256 steps"
     col = the single channel

NEW  encode_sample(window, T=16) -> (16, 256)  network time_steps = 16
     row = simulation step t                   "256 neurons, simulated for 16 steps"
     col = window sample #  (= one input neuron)
```

Canonical time-to-first-spike coding says: **each input neuron fires exactly once.** Under
the old layout there was exactly *one* input neuron, so a whole 256-sample window produced
**one spike**. Measured on a real z-scored speech window: **1.07 spikes per window, 99.58%
zeros, and frequently 0 spikes.** The SNN was being handed a nearly empty tensor and asked
to reconstruct a signal from it.

The test suite did not catch this because the one latency test built its input as
`sample.at(t, d) = values[d]` — each channel held *constant across time*. That is the single
input distribution under which the broken implementation looks correct.

### Same tensor, two meanings

| | Old (`T = 1`) | New (`T = 16`) |
|---|---|---|
| What a row is | one window sample | one simulation step |
| What a column is | the mono channel | one input neuron (one window sample) |
| Input neurons | 1 | 256 |
| Latency spikes per window | **1** (measured 1.07) | **256** (one per neuron, asserted) |
| Poisson draws per feature | 1 Bernoulli coin flip | 16 draws → a real firing *rate* |
| `v = v*beta + vin` | `v` is always 0 at entry, so `beta` multiplies zero | `v` carries 15 steps of history |
| `alpha` (→ `beta`) | **inert** | governs the leak |
| `voltage_threshold` | **never assigned at all** | drives the spike/reset |

### The four silent failures

Every one of these produced a completed run with a plausible MSE. None of them crashed,
warned, or logged anything. That is what makes them expensive: a GridUnesp job would have
burned weeks and published numbers nobody could trace back to a mechanism.

| # | Failure | Evidence | Loud or silent |
|---|---|---|---|
| B1 | Latency encoding was a coincidence detector, not TTFS | 1.07 spikes / 256-sample window; 0 spikes on speech-like input | **Silent** |
| B2 | Models were trained to reconstruct their **own spike code**, not the signal | see below | **Silent**, and it biased the GA |
| B3 | LIF membrane leaked across independent samples for a whole epoch | `has_reset_state` trait existed but `Trainer` never called `reset_state()`; `LifBPTT` only re-zeroes `v_mem` when the tensor *shape* changes, and the shape is constant all epoch | **Silent** |
| B4 | `voltage_threshold` was never written into the model config | zero occurrences of the assignment in `Meeting01Training.cpp` | **Silent** |
| B5 | `time_steps = 1` contradicted the framework's own invariant | `.wiki/Concepts/Time-Steps.md`, CLAUDE.md | **Silent** |

B3 had a second edge: the evaluation paths *did* reset explicitly, so training and
evaluation were running the same network under two different regimes.

### B2 in numbers: the 261× free win

`evaluate_snn` scored `mse_between(encoded, reconstruction)` — the target was the *encoded*
tensor. Different encodings have wildly different variance, so a model that learns nothing
at all still scores very differently depending on which encoding it drew:

| Encoding | Target | MSE of a trivial (mean-predicting) model |
|---|---|---|
| `direct` | z-scored analog values | **1.000** |
| `poisson` | Bernoulli 0/1, p ≈ 0.5 | **0.247** |
| `latency` | 0/1 with ~99.6% zeros | **0.0038** |

The GA minimizes validation MSE. Selecting `latency` therefore bought a **261× lower score
for free**, with no reconstruction skill involved. The search would have reported "the GA
discovered latency coding is best" when it had discovered that sparse targets have small
variance.

**Fix (user decision, 2026-09-22): reconstruct the ORIGINAL signal.** Every model — the
SNN *and* all three baselines — is now scored against `make_reconstruction_target(window, T)`:
the original z-scored window, repeated across the T steps. The target no longer depends on
the encoding at all, which is exactly the property `TargetVarianceIsIdenticalAcrossEncodings`
asserts. `val_mse` is now comparable across encodings, and the GA's encoding gene competes
on reconstruction quality alone.

### What changed, file by file

| File | Change |
|---|---|
| `src/core/training/Trainer.hpp` | **Core framework.** New `reset_model_state()` (calls `reset_state()` when the model has it) invoked before all four `forward()` sites; new `stack_time_major(parts)` building `(T*B, F)` with `out.at(t*B + b, f)`, throwing on shape disagreement and degenerating to the old `(B, F)` stacking at `T == 1`. Fixes B3 for every experiment, not just this one. |
| `Meeting01Encoding.cpp` | `encode_sample(sample, encoding, seed, time_steps)` → `(T, F)` time-major; throws below `T = 2`. `latency` = exactly one spike per feature at `t_f = round((1 − scaled_f)·(T − 1))`; `poisson` = T Bernoulli draws per feature; `direct` holds the analog value at every step. New `make_reconstruction_target` and `reduce_time_major_output`. `conv1d_temporal_smooth` now smooths along the signal axis (columns) after the relayout. |
| `Meeting01Training.cpp` | `make_snn_cfg` finally assigns `voltage_threshold` (B4) and sets `time_steps` from config, `delta_t = 1`, `R = 1`, `C = −1/ln(alpha)` so `beta = exp(−Δt/RC) = alpha` exactly. SNN training moved from `fit_autoencoder` to `fit_supervised` with explicit `(encoded, target)` pairs. |
| `Meeting01AeCommon.hpp`, `Meeting01Evaluation.cpp` | `evaluate_ae` / `per_window_errors_ae` / `evaluate_lstm` / `evaluate_snn` / `per_window_errors_snn` all take `time_steps` and score against the original-signal target. Baselines keep the `to_lstm_frames` framing of the `(T, F)` tensor, so LSTM/GRU/Transformer parameter counts and the H=64 / latent=32 matching with the SNN are unchanged. *(Superseded 2026-09-23: `latent_dim` is per dataset — 16 audio, 64 EEG — and `H` is a searched gene; see [`latent_dim` is fixed, not evolved](#latent_dim-is-fixed-not-evolved--on-purpose).)* |
| `Meeting01GaSearch.cpp` | `tournament()` throws instead of spinning forever when the exclusion is unsatisfiable (H1). Winner's-curse mitigation (H5): each final Pareto-front member is re-scored on `winner_seeds` seeds and its `val_mse` replaced by the mean. |
| `Meeting01Config.cpp` | Rejects `time_steps < 2`, `winner_seeds < 1`, and `population_size < 2` combined with `generations ≥ 1` — the last used to validate cleanly and then hang forever in `tournament()`. |
| `Meeting01Metrics.cpp` | New `estimate_snn_macs(input_features, encoder_widths, time_steps)` summing real per-layer projections × steps. The old `(hidden_size, layers)` proxy gave `{128, 8}` and `{128, 120}` the same cost, so the GA's second objective could not tell a cheap architecture from an expensive one (H3). |
| `Meeting01Experiment.cpp` | `SnnSelection` now records `encoding` (H6), and the model-selection manifest's `selected` block records `encoding`, `encoder_widths` and `time_steps` alongside `architecture`/`v_th`/`alpha`. Without those three the published network could not be rebuilt from the manifest — the GA searches a free-form shape *and* its encoding, so "architecture: dense" alone says almost nothing. Note the manifest's top-level `encoding` is the per-run loop label, not the winning genome's gene; they can differ. |
| `profiles/*.json` + `profile_audit_gtest.cpp` | Four shipped profiles (`debug_nested`, `lstm-lightweight`, `minimal-dat-test`, `test-dat-writers`) plus flat-schema `debug.json` failed `validate()` outright (`early_stop_patience >= epochs`) and nothing caught it — the audit only covered the five *article* profiles by name. New `ProfileDirectoryAudit` walks the directory instead of a list, dispatching flat vs nested exactly as `Meeting01Cli::load_config` does, and separately requires every SNN-bearing profile to declare `time_steps >= 2` explicitly. `debug_nested.json` also gained `loso_max_*` caps: without them, `--cv-fold 0` silently ignores the pooled sample caps and trains on every window of FSDD (~105k batches/epoch) on a profile named "debug". |
| `src/bindings/bind_meeting01.cpp` | `encode_sample` now requires `time_steps` (deliberately positional *before* `seed`, so an old caller breaks loudly rather than silently getting a different shape); `snn_ae_forward` feeds the `(T, F)` tensor in as is and returns `reconstruction_window` / `target_window` / `time_steps`. |

### Paying for the 16× (the budget compensation)

Real temporal simulation multiplies every forward and backward pass by T. At T = 16 that is
a 16× bill, on a job that already ran for weeks. Two levers were used to pay it — the
profile's window caps and the GA budget:

| Knob | Before | After | Why |
|---|---|---|---|
| `model.time_steps` | 1 (hardcoded) | **16** | the whole point |
| `loso_max_train_windows` | 1200 | **200** | the dominant cost (30 epochs × fwd+bwd × T) |
| `loso_max_val_windows` | 300 | **150** | evaluated every epoch for early stopping |
| `loso_max_test_windows` | 1500 | **1500 (unchanged)** | forward-only, and these windows *are* the recording-level statistical unit — cutting them buys little compute and costs statistical power directly |
| `ga.population_size` × `(1 + generations)` | 10 × 9 = 90 | **8 × 6 = 48** | fewer trainings per cell |
| `ga.winner_seeds` | — | **3** | new cost: `\|front\|` × 2 extra trainings per cell, buying the winner's-curse fix |

Net effect ≈ 1.8× the old wall-clock, i.e. still weeks, not months. The window caps apply
to the SNN and the baselines alike, so the reduction is matched across the comparison — all
arms train on the same 200 windows. Absolute reconstruction quality will be lower than the
old tables for every model; the *comparison* stays fair.

### New config keys

| Key | Default | Meaning |
|---|---|---|
| `model.time_steps` | 16 | simulation steps per window. **< 2 is rejected at validation**, not clamped |
| `evaluation.ga.winner_seeds` | 3 | seeds each final Pareto-front member is re-scored on before `pick_winner`. 1 disables the mitigation |

Only 4 profiles remain after the 2026-09-23 unused-profile cleanup (the other 6
non-production ones had no real consumer — nothing loaded them by name, they were only
swept by the directory-wide audit). `meeting01-loso.json` (production) and
`lstm-bench.json` (the cited benchmark behind [LSTM Performance](../Guides/LSTM-Performance.md))
both declare `time_steps: 16` to match production. `lstm-compare.json` (the CLI's own
default profile) declares `time_steps: 4` with `winner_seeds: 1` to stay fast. `debug.json`
is flat-schema (see below) and has no `model.time_steps` field at all — it inherits the
struct default (16) since the flat-schema branch is exempt from the explicit-declaration
requirement.

### `snn_time_steps` → `time_steps`: the name was lying about who it affects

The field used to be called `model.snn_time_steps`. The `snn_` prefix said "this is an SNN
knob, the baselines are not affected". That was false, and the false half is the dangerous
half: `run_baseline` (`Meeting01Experiment.cpp`) reads the very same field, because the
baselines are trained on the same encoded tensor. So it sets the **LSTM/GRU/Transformer
unroll length** as well:

```
sequence length fed to the baseline = T * window_size / lstm_frame_size

T = 1,  window 256, frame 8  ->   32 frames    (the pre-2026-09-22 layout)
T = 16, window 256, frame 8  ->  512 frames    (now)
```

Two profiles were inheriting it invisibly and were caught only by the new audit:

- `article-lstm-ae.json` — a **production** profile feeding the paper's LSTM-AE numbers.
  It happened to inherit 16, matching `article-snn-*`, so the comparison was never wrong;
  but nothing in the profile said so, and a change to the struct default would have
  silently desynchronised the two arms of the published comparison.
- `lstm-bench.json` — the LSTM throughput benchmark behind
  [LSTM Performance](../Guides/LSTM-Performance.md). Its recorded wall time was measured
  at a 16× shorter unroll and is now stale. Flagged there.

`EveryProfileDeclaresTimeStepsExplicitly` now requires the field on every nested profile,
LSTM-only ones included.

**The field was renamed to `model.time_steps` on the user's decision (2026-09-22).** The
Python demo `src/demos/pyDemos/multimodal_eeg_audio/` keeps its own unrelated
`snn_time_steps` and was deliberately left alone.

A profile still carrying the old key is **rejected**, not quietly ignored:

```
Meeting01Config: 'snn_time_steps' was renamed to 'time_steps' on 2026-09-22 (the field
sets the unroll length for the LSTM/GRU/Transformer baselines too, not only the SNN's
membrane depth). Remedy: rename the key to 'time_steps' in this profile. Do NOT delete
it — dropping the key would silently fall back to the default of 16 steps.
```

Ignoring the stale key would have meant falling back to the 16-step default — a run that
completes and reports a plausible number under a temporal resolution nobody chose, which
is precisely the failure class this audit existed to remove. Copies of these profiles live
on the cluster, so the old key will resurface; `RenamedKey.OldSnnTimeStepsKeyIsRejectedNotIgnored`
covers both the stale-key-only and both-keys-present cases.

### Dev-profile GA budgets were inherited, and the CLI default was the worst case

Four profiles declared an SNN arm but no `evaluation.ga` block, so they silently ran the
struct default of population 10 × (1 + 8 generations) = **90 evaluations**. The worst of
them is `lstm-compare.json`, which is what the CLI runs when given no
`--comparative-config` at all (`Meeting01Cli.cpp`: `kDefaultComparativeProfileStem`).

Measured on this machine (FSDD, window 256, 500 train windows, `T = 4`, 12 threads):
**SNN ≈ 4 s/epoch, LSTM-AE ≈ 62 s/epoch.** Extrapolating over each profile's own
`epochs`/`repeats`/`encodings`:

| Profile | GA budget before → after | Est. SNN time | Est. baseline time | Est. total after |
|---|---|---|---|---|
| `lstm-compare` (CLI default) | 90 → **24** (6×(1+3)) | 30 h → 8 h | 15.5 h | **≈ 24 h** |
| `lstm-default` | 90 → **8** (4×(1+1)) | ~20 h → 1.8 h | ~3.4 h | **≈ 5 h** |
| `lstm-deep` | 90 → **8** (4×(1+1)) | ~20 h → 1.8 h | ~3.4 h | **≈ 5 h** |
| `lstm-lightweight` | 90 → **2** (2×(1+0)) | minutes → seconds | seconds | **seconds** |

`SnnProfilesDeclareTheirGaBudgetExplicitly` now requires the block, so a new profile
cannot inherit a 90-evaluation search by omission.

**The remaining ~24 h in `lstm-compare` is deliberate (user decision, 2026-09-22).** After
the GA fix, what is left is the profile's *own* `epochs: 100` × `repeats: 3` × 3 encodings
on the baseline loop — 15.5 h that no GA budget can touch. Cutting it to ~2.5 h (30 epochs,
1 repeat) was offered and **declined**: those numbers define what the profile measures, and
1 repeat would drop the standard deviation. So the CLI default is a ~24 h run by choice,
not by omission — the difference that matters, since the same 24 h reached by inheriting a
struct default is a trap and this one is a decision.

### Why `winner_seeds` exists

The GA scores each genome on one seed, then reports the best of ~48 noisy scores. The best
of many noisy draws is biased high by construction — the *winner's curse*. Re-scoring only
the final front (not all 48 genomes) on 3 seeds and publishing the mean makes the selected
architecture reflect expected quality rather than one lucky initialization, at a cost
proportional to the front size rather than the population.

### Verified

`meeting01_encoding_gtest` was rewritten from scratch (the old tests are what let B1
through): time-major shape contract, `T < 2` rejection, exactly-one-spike-per-feature on a
*varying* signal with an explicit `EXPECT_EQ(count_spikes(e), 256)` regression guard,
Poisson firing rate tracking normalized amplitude over 4000 steps, and the
encoding-independence of the target. `meeting01_ga_gtest` gained the first direct coverage
of the selection machinery (`pick_winner` ordering and its empty-front throw, non-dominated
sort, crowding boundary preservation, the `population_size = 1` validation guard, the MAC
proxy fix).

Whole tree: **3204 tests pass, 0 failing binaries**, including `trainer_gtest`, `core_gtest`
and `paraconsistent_ga_gtest` — the `Trainer.hpp` change touches every experiment, so those
were re-run deliberately. The `nn_microscope` Python bindings were configured and built
under the `python-bindings` preset to confirm the new `encode_sample` signature compiles.

End to end, the `meeting01` binary was run on a capped nested-LOSO smoke config (FSDD,
fold 0, `T = 4`, 20/10/20 windows, population 1 × 0 generations): split → leakage gate →
analytic-baseline dump → LSTM-AE baseline → GA → retrained winner → metrics CSVs, all the
way to a `model_selection_manifest.json` carrying the winner's `encoder_widths`. **No
production profile was run** — `meeting01-loso.json` remains a multi-week cluster job.

### Consequence for the Results tables below

They are now **twice** superseded: once by the 2026-09-21 encoding fixes, and again by
everything in this section. Under `T = 1` the reported SNN numbers describe a network with
no membrane dynamics, an inert `alpha`, an unset `voltage_threshold`, a latency encoding
emitting ~1 spike per window, and an encoding-dependent target. They are not a weaker
version of the current result — they measure a different object. Treat them as historical
until the LOSO pipeline is rerun.

---

## The References Were Scored Against the Wrong Thing (found + fixed 2026-10-06)

### Start with the question a reference answers

A trained family's test MSE of, say, 0.90 says nothing on its own. Is 0.90 good? The paper
answers with two references, scored on the same held-out windows:

```
mean-frame   x_hat = mu                         "knows no structure at all"
PCA          x_hat = mu + (x - mu) V_k V_k^T    "the best LINEAR code through a k-wide hole"
```

The primary estimand pairs every family against them per recording,
`d_r = MSE_family(r) − MSE_PCA(r)`. A negative `d_r` means "this family beat every linear
compression through the same bottleneck" — but only if PCA is built exactly like the
families: same hole, same target, same data, same metric. Until 2026-10-06 it matched on
none of the four.

### Same reference, two constructions

| | Families | References until 2026-10-06 | Bias on `d_r` | Loud or silent |
|---|---|---|---|---|
| hole `k` | the dataset's `latent_dim`: 16 (fsdd, audiomnist), 64 (eegmmidb, siena) | `--latent 32` for every dataset | audio: PCA twice as wide → too strong; EEG: half → too weak | **Silent** |
| target | the analog window `x` (the B2 fix above) | the **encoded** window, per encoding — 0/1 spikes under poisson/latency | reference error far too low → every family looks worse | **Silent** |
| fit data | final fit on (train \ monitor) ∪ val, early-stopped on monitor ⊂ train | train only | reference a little weaker → families look better | **Silent** |
| metric | masked: zero-padded samples excluded | unmasked | small, only on a recording's last window | **Silent** |
| re-runs | — | rows **appended**: every `RESUME=1` re-run duplicated them | none on means; mixed `k` if the flag changed in between | **Silent** |

B2 was fixed for the four families on 2026-09-22 — they reconstruct the analog window. The
reference dump (`dump_analytic_baseline_inputs`) was not part of that fix and kept writing
`encode_sample(x)`, so the references were still scored the B2 way.

### In numbers (real FSDD fold 0, the 2026-09-23 dumps)

Measured on the only real dumps on disk (`results/meeting01/meeting01_loso_fsdd_fold0_*`:
200 train / 1500 test windows; no val dump existed, so every row is a train-only fit). The
old per-encoding targets have very different variances, and `04_` paired each family
against their pool:

| target the reference was scored on | target variance | zeros | mean-frame MSE | PCA MSE |
|---|---|---|---|---|
| direct (= the analog window) | 1.000 | 0 % | 1.356 | 0.717 (k = 32) |
| poisson spikes | 0.194 | 62.4 % | 0.346 | 0.244 (k = 32) |
| latency spikes | 0.059 | 93.8 % | 0.082 | 0.065 (k = 32) |
| **pooled — what `04_` paired against** | | | **0.595** | **0.342** |
| **correct: analog window, k = 16** | 1.000 | 0 % | **1.356** | **1.068** |

A family with test MSE 0.90 on this fold:

```
old   d_r = 0.90 − 0.342 = +0.56    "loses to PCA, badly"
new   d_r = 0.90 − 1.068 = −0.17    "beats PCA"
```

The sign flips, and nothing along the way crashed, warned or looked odd: 0.34 is a
perfectly plausible PCA error.

### Why neither T nor the encoding enters the reference

Every family is scored against `make_reconstruction_target(x, T)`, the window repeated over
the `T` simulation steps (then reframed for the sequence models — a fixed reshuffle of the
same entries). A reference predicts the same `x_hat` at every step:

```
target   x0  x1  ... x255 | x0  x1  ... x255 | ...   (T copies)
recon    x̂0  x̂1  ... x̂255 | x̂0  x̂1  ... x̂255 | ...
MSE      mean over T·256 entries  =  mean over the 256 of one copy
```

So one reference value per window serves every encoding. `03_` still writes it once per
encoding of the profile — the same number each time — because `02_`/`04_` pair rows by
encoding label.

### Padding is missing data, not zeros

A recording's last window is zero-padded after `valid_length` real samples:

| step | what a padded sample does |
|---|---|
| position mean `mu` | nothing — averaged over real samples only |
| PCA fit | replaced by `mu`: its centred value is 0, so it adds no variance and pulls no axis |
| PCA projection of a test window | replaced by `mu`: contributes nothing to the code |
| error | excluded, with the same activity mask as the families |

`03_ --self-test` checks it directly: junk (1e6) in a padded tail, at fit or at test time,
changes no number.

### What changed, file by file

| File | Change |
|---|---|
| `Meeting01Output.{hpp,cpp}` | New `write_reference_inputs`: per fold, `<tag>_fold<f>_target_{train,val,test}_windows.npy` (float32, `(N, window_size)`, sample order) + `_meta.csv` with `valid_length`. Throws on an empty part, ragged windows, an impossible `valid_length`, an unwritable file. |
| `Meeting01Experiment.cpp` | Writes them once per fold at fold start, replacing the per-encoding encoded dumps (~84 MB/fold). The split manifest records `latent_dim` and `window_size`. `resolve_dataset_config` factored out of the loop. (A `--dump-reference-inputs-only` mode added here was removed later the same day — see below.) |
| `Meeting01Cli.cpp` | **Unknown arguments now throw**: a misspelt option (say `--cv_fold 3`) used to fall through to a full training run of the profile's own fold, truncating that fold's events log. |
| `03_meeting01_pca_mean_baselines.py` | Rewritten. `--profile` (required) gives `k` per dataset by the binary's own resolution chain, cross-checked against every fold's manifest; fits on train ∪ val; masks; refuses mismatched dumps, manifests or test windows (all folds checked before anything is written); replaces its own rows atomically; `--self-test`, wired into CI. |
| `01_meeting01_run_loso.sh` | `--profile "$PROFILE"` instead of `--latent 32`; header rewritten for the NSGA-II pipeline. |

### A run made by an older binary

**Superseded later the same day.** This subsection used to describe a
`--dump-reference-inputs-only` mode that rebuilt an old fold's reference targets without
retraining. It was removed: the rebuilt references made an old fold pass `03_` while its
family rows still carried the old binary's normalization, empty encodings and zero
`train_ms`. Every reader now refuses a fold whose manifests lack `results_format`, and the
only remedy is to rerun the fold — see
[What the Post-Processing Refuses to Read](#what-the-post-processing-refuses-to-read-found--fixed-2026-10-06-second-pass).

### Found on the way: three defects outside the references

The fix was verified by running the real `meeting01` binary end to end on a synthetic
FSDD-shaped corpus (6 speakers × 10 digits × 3 trials, window 64, `T = 4`, most recordings
ending in a padded window), then `03_` → `02_` → `04_`. That run exposed:

| # | Defect | Loud or silent | Fix |
|---|---|---|---|
| R1 | LSTM/GRU/Transformer-AE activity mask skipped the `T` repeat: mask `(W/f, f)` against target `(T·W/f, f)`, so the first training batch threw `xt::broadcast_error: Incompatible dimension of arrays`. Introduced by commit `6f332734` ("Transformations added"). | **Loud** — every AE family crashed before producing a number | `make_reconstruction_mask` (`Meeting01Encoding`) at all four AE sites, mirroring the SNN path |
| R2 | Baseline-family test rows said `train_ms = 0`: `finalize_baseline_selection` never copied the final fit's time into the row (`finalize_snn_selection` does) | **Silent** — `02_` bolded that 0 as the fastest training in the cost table | one line, as in the SNN path |
| R3 | Every family's per-window rows had an empty `encoding` column | **Silent** — recording-level statistics pool over encodings, so unaffected; any per-encoding window analysis was impossible | `proto.encoding = encoding` in both finalize paths |

### Verified

- C++ (all 12 meeting01 test binaries pass): `dat_writer_gtest` +6 (layout, `valid_length`,
  every refusal), `profile_audit_gtest` +2 (CLI), `meeting01_encoding_gtest` +1 (mask stays
  aligned with the framed target), `meeting01_recurrent_ga_gtest` +1 (a real LSTM-AE trains
  and scores on padded windows). Both R1 tests were confirmed to **fail** with the old mask
  shape — with the production `xt::broadcast_error` — before the fix was restored.
- `03_ --self-test`: k resolution (nested and flat profiles), PCA exact on its own subspace,
  padding invariance at fit and test time, T-repeat invariance, end-to-end write,
  idempotency, family rows byte-identical, every refusal. A mutation sweep of 10
  deliberate regressions — including the original `k = 32`, the train-only fit and
  append-instead-of-replace — was caught 10/10.
- Synthetic end to end: 2 folds → `03_` twice (byte-identical output, family rows
  untouched, file mode kept) → `02_` → `04_`. (The dump-only mode tested here was later
  removed; see the next section.)
- **Not run:** any production profile, and any real dataset (none is on this machine).

---

## What the Post-Processing Refuses to Read (found + fixed 2026-10-06, second pass)

### The problem: a results directory cannot vouch for itself

`03_`, `02_` and `04_` see nothing but files named `<run_tag>_<dataset>_fold<f>_<what>`.
Until this pass they trusted three things they never checked:

| They assumed | What can actually be on disk | Loud or silent |
|---|---|---|
| the file is this run's, for the dataset its name says | another run whose tag shares the prefix (`meeting01_loso_smoke_fsdd_…`); a name with no dataset segment, which `02_`/`04_` read as `fsdd` | **Silent** |
| the rows come from the current binary | a fold from a binary older than 2026-10-06: empty `encoding`, `train_ms = 0` on baseline rows, and (before `6f332734`) padded windows z-scored together with their padding | **Silent** |
| one file holds one run | a re-run fold **appended** its per-window rows after the old run's; the readers averaged both runs as one | **Silent** |

And one statistics hole. `04_` paired a family with PCA/mean by intersecting the keys
`(cv_fold, window_id, seed)`. The references have no seed (`03_` writes `"0"`), the families
have 42…46: the intersection was empty, so every window- and seed-level comparison against
a reference returned nothing, and only the recording level (`d_r`) produced a number.
**Silent** — an absent row looks like "not computed", not like "broken".

### One stamp per fold: `results_format`

The binary writes `"results_format": 10` into every JSON manifest of a fold
(`kResultsFormat`, `Meeting01Output.hpp`); every reader accepts exactly that value
(`RESULTS_FORMAT`, `scripts/pipeline/meeting01/meeting01_results.py`). The stamp was 2 when this
section was first written (second pass, commit `b434792e`) and became 3 on 2026-10-07, when two more silent changes
to what a row means landed ([frames](#frames-of-the-sequence-models-gathered-until-2026-10-07-consecutive-now),
[cost](#the-lstmgru-operation-count-covered-half-the-network-found--fixed-2026-10-07)).

```
manifest without the key    ->  refused: "older than 2026-10-06 ... rerun the fold"
results_format == 2         ->  refused: "the frames were a strided gather and the cost counted one stack of two ... rerun"
results_format == 3         ->  refused: "the baselines read the window repeated 16 times and did not learn ... rerun"
results_format == 4         ->  refused: "the SNN-AE was scored at every step, its spike_rate counted outputs > 0 ... rerun"
results_format == 5         ->  refused: "the SNN-AE's T was one fixed value for every genome ... rerun"
results_format == 6         ->  refused: "patience stopped networks still on the mean-predictor plateau ... arithmetic-only energy ... rerun"
results_format == 7         ->  refused: "a direct-coded first layer was priced at every step ... rerun"
results_format == 8         ->  refused: "every seed started from the same weights ... rerun"
results_format == 9         ->  refused: "the windows were wrong: WAV header, sorted caps, 128 Hz files ... rerun"
results_format == 10        ->  read
results_format >= 11        ->  refused: "newer than the scripts (or the manifest was edited)"
```

| `results_format` | Written by | What its rows contain |
|---|---|---|
| absent | binaries before 2026-10-06 | empty `encoding`; `train_ms = 0` on baseline rows; padded windows z-scored together with their padding |
| 2 | the second-pass binary, commit `b434792e` (interim — **no production fold ran with it**) | padding fixed and stamped, but LSTM/GRU/Transformer frames were a strided gather and the LSTM/GRU `C_raw` counted one stack of two |
| 3 | 2026-10-07 to 2026-10-24 (**no production fold ran with it**) | consecutive frames; encoder **and** decoder counted; the LSTM/GRU/Transformer read the window repeated at the SNN's `time_steps` (512 frames) |
| 4 | 2026-10-24 to 2026-11-01 (**no production fold ran with it**) | the baselines read the window at `model.recurrent_time_steps` (1: 32 frames), encoding `direct` only — [why](#why-the-recurrent-baselines-read-the-window-once-found--fixed-2026-10-24) |
| 5 | 2026-11-01 to 2026-11-02 | the SNN-AE averages its latent over T = 4 steps and decodes once with an analog decoder (`model.snn_time_pool` / `snn_decoder_neuron`); `spike_rate` counts hidden LIF spikes (NaN for non-spiking models); `energy` replaced by `acs` + `arith_energy_nj`; the SNN's `macs` is counted — [why](#the-snn-ae-after-the-diagnosis-results_format-5-2026-11-01) |
| 6 | 2026-11-02 to 2026-11-03 (pre-validation job 5314513 only) | T is an SNN-AE GA gene, recorded per winner — [why](#ready-for-the-grid-run-results_format-6-2026-11-02) |
| 7 | 2026-11-03 (pre-validation job 5315335 only) | patience armed only below the mean predictor, best epoch's weights kept; memory-aware energy columns (`energy_nj` and its checks) — [why](#stopping-rule-and-memory-aware-energy-results_format-7-2026-11-03) |
| 8 | 2026-11-03 to 2026-11-04 (T1 only) | a repeated input's first layer priced once; `energy_nj_as_executed` as a check |
| 9 | 2026-11-04 (pre-validation job 5316016, T1) | the run seed reaches every training; the GA cost counts a repeated first layer once |
| 10 | 2026-11-04 | the windows themselves corrected, every dataset — [why](#the-windows-were-wrong-results_format-10-2026-11-04) |
| 11 | 2026-11-05 | the GA's front re-scored on fresh seeds only; rows log the network's insides and the encoder's energy — [why](#what-the-review-changed-results_format-11-2026-11-05) |
| 12 | 2026-11-09 | ann-ae rows carry `hidden_silent_share` (the control's share row); readers that never read it accept 11 too — [why](#a-share-row-for-the-control-results_format-12-2026-11-09) |
| 13 | 2026-11-10 on | Siena's windows cut at 160 Hz, not 512; `validate()` refuses an EEG window its latent carries whole — [why](#siena-at-160-hz-results_format-13-2026-11-10) |

### The windows were wrong (results_format 10, 2026-11-04)

Found by the adversarial review of the paper (`documentation/07-articlesProduced/meeting01/review/`).
All four defects share one property, and it is why they lasted: **nothing failed.** Every count
was right, every loss finite, every test green. Only the content of the windows was wrong.

| Defect | What the network received | What it broke | Loud? |
|---|---|---|---|
| WAV header read as audio | 22 samples of header at the start of each recording; the last 22 real ones lost | every FSDD and AudioMNIST recording | silent |
| Caps walk a sorted list | FSDD fold 0: train digits 0-4, validation 0-2, test 0-9; EEGMMIDB validation 11 of 18 subjects | who is in the sample | silent |
| Per-recording cap keeps the start | EEGMMIDB's first 64 s of each run, Siena's first 20 s of each file, AudioMNIST's windows 0 and 1 | what is in the sample | silent |
| 36 EDF files at 128 Hz treated as 160 Hz | the 40 Hz edge at 32 Hz, the 60 Hz notch at 48 Hz, windows of 2.0 s | S088, S092, S100 | silent |

**The header, drawn.** The file is `[44 bytes of header][samples]`, and the reader seeked back to
byte 0 after parsing the header:

```
expected:  -369  -431  -475  -543  -571 ...
read:     18770 17990 10332     0 16727 ... (22 values) -369 -431 ...
```

Speech is in the hundreds and those values are in the tens of thousands, so after the per-window
z-score window 0 is nearly the same pattern in every recording (mean pairwise correlation 0.98,
86% of its energy in those 22 samples). About 8% of the windows could be memorized. In a
replica, the T1 control erred 0.113 on window 0 and 1.000 on the others:

```
0.08 x 0.113 + 0.92 x 1.000 = 0.93     the T1 control's 0.935: not a network that learned a little
```

Measured effect on absolute errors: PCA k=16 goes from 0.649 to 0.707, the mean predictor from 0.995
to 1.001. Measured effect on the SNN-AE / ANN-AE gap, in the replica: 0.060 to 0.064-0.066. Both arms
memorize the header, so a difference between them barely moves. Absolute numbers were wrong; that
comparison was not.

**The caps.** `stratified_window_cap` now balances speaker -> digit -> recording -> window, and a
per-recording cap draws across the recording, uniformly and without looking at the signal
(voice-activity selection was rejected: it is a selection the protocol would have to defend).
The draw is fixed per dataset and fold, from `experiment.seed`, so every repeat sees the same
windows and PCA and the mean predictor, fitted once, score the same test set. The cost of that
choice: the repeats do not sample the draw, and PCA k=16 moved 0.047 between two balanced draws
on FSDD fold 0. Every split manifest now records its `composition`, because a cap's bias cannot be
seen in a window count.

**The 128 Hz files are kept, not excluded.** Each file's rate comes from its own header. The filter
runs at that rate, because its cut-offs are in Hz, and then `nn::utility::resample_bandlimited`
converts the signal to the profile's `sample_rate`, so a window lasts 1.6 s and a frequency means one
thing in every recording. Nothing is lost: after the 0.5-40 Hz band, the signal holds nothing near
either Nyquist (64 and 80 Hz). Excluding the three subjects would also have moved seven others
across the folds, one of them (S019) from the development test block into a headline test block,
because blocks follow the sorted subject list. Converting leaves all 109 where they were.

| Rejected fix | Why |
|---|---|
| Exclude S088, S092, S100 | moves 7 subjects between blocks; loses data that is fine |
| Filter at 128 Hz, keep 128 Hz windows | one window, two durations: the frequency axis still differs |
| Select voiced windows | a content-based selection, the kind this protocol avoids |

**Checkpoints.** The GA stamp was already refusing another `results_format`, which covers this
change. It now also carries `checkpoint_hash`: `config_hash` extended by the split's window ids and
values. A code fix that alters the windows changes neither the profile nor, unless someone remembers,
the format; the hash notices either way, and the resume stops with an error.

Verified on the real files (2026-11-04, every header on GridUnesp): FSDD 3000 and AudioMNIST 30000
files, data at byte 44, 16-bit mono 8 kHz; EEGMMIDB 1490 files at 160 Hz and 36 at 128 Hz, signal 0
`Fc5.`; Siena 41 files at 512 Hz, signal 0 `EEG Fp1`. Known-answer tests: `WavFileTest.*`,
`ResampleBandlimited.*`, `StratifiedWindowCap.*`, `CapWindowsPerRecording.*`, `CheckpointHash.*`,
`CorpusFsdd.FirstSampleIsAudioNotTheHeader`,
`CorpusFsdd.CapsKeepEveryDigit` (both need `NN_TEST_DB_ROOT`),
`Meeting01Loaders.EegFilesAtAnotherRateBecomeTheDatasetRate`.

Everything before format 10 carries these defects: T1, jobs 5314513, 5315335 and 5316016, the
design-study tables, and probably the speech numbers of submission 71 (the seek is old; inferred
from `Wav.cpp`'s history, not measured).

A format-2 fold is refused with its reason, not with "unknown version": the message tells the
reader which of the two changes makes those rows incomparable.

Why old folds are refused rather than repaired: their baseline `train_ms` was never written
anywhere, and a fold from before `6f332734` normalized its padded windows differently, which
nothing on disk records. The `--dump-reference-inputs-only` mode added earlier the same day
(it rebuilt the reference targets of an old fold without retraining) was **removed** for the
same reason: the rebuilt references then passed `03_` while the fold's family rows still
carried the old binary's numbers. An old fold has exactly one remedy — rerun it.

Checkpoints carry the same stamp, and that closes the last way back in. A checkpoint is a
finished result row keyed by a config hash, and the hash does not know which binary computed
the row: `RESUME=1` on a fold first run by an old binary used to restore that binary's test
rows and publish them under the new stamp. `checkpoint_is_valid` now also requires
`results_format == kResultsFormat`, so such a checkpoint is retrained, never restored (test
`CheckpointResultsFormat.OneFromAnotherBinaryIsNotRestored`).

### One run per file, one file per run

| Check | Where | Refuses |
|---|---|---|
| per-window CSV is truncated, never appended | `write_per_window_errors_csv` | — (test `PerWindowErrorsOfARerunReplaceTheEarlierRunsRows`) |
| file name ↔ manifest ↔ rows agree on dataset and fold | `fold_files`, `split_manifest`, `read_per_window` | renamed or concatenated files; a name with no dataset |
| one row per (model, seed, split, window) | `read_per_window` | "mixes two runs" |
| every selection manifest has its test rows and back | `check_folds_and_manifests` (`02_`) | "left over from an earlier run" |
| a trained winner took time | `load_comparative` (`02_`) | `train_ms <= 0` |
| no NaN/inf error | `load_per_window` (`04_`) | "diverged" |

### Pairing a family with a reference that has no seed (`04_`)

A reference is fitted once per fold on train ∪ val; it has no seed. A family has five test
rows per window, one per seed. Each seed is paired with the **same** reference error:

```
window  seed   family MSE   PCA MSE (fold fit)   difference
w17     42     0.91         1.07                 −0.16
w17     43     0.88         1.07                 −0.19
w17     44     0.95         1.07                 −0.12
 ...
```

`check_coverage` then demands the full rectangle — every window of the fold under every seed
the family has, for both sides. Pairing on the shared part only would silently shrink `n`
and change what the mean is a mean of; a missing fold or seed is refused instead.

The seed level has `n = 5` pairs. An exact two-sided Wilcoxon test on 5 pairs cannot go below
`2/2^5 = 0.0625` even when all five agree, so `p < 0.05` is unreachable there. `04_` reports
that floor as `min_attainable_p` next to the `p`: a seed-level "not significant" is a
statement about `n`, not evidence of no difference. The recording level stays the primary
estimand.

### Reference rows averaged like the families' (`02_`)

A family's `mse` in `comparative_metrics.csv` is the mean window error **of one fold**
(`evaluate_ae`); the table then averages folds. `02_` used to average the references' per-window
rows of all folds at once, which weights folds by their window counts. The `02_ --self-test`
case:

```
fold 0: 1 window,  PCA 1.0        pooled over windows:  (1.0 + 3 × 0.2) / 4 = 0.40
fold 1: 3 windows, PCA 0.2        per fold, then folds: (1.0 + 0.2) / 2     = 0.60  <- same estimand as the families
```

### Frames of the sequence models (gathered until 2026-10-07, consecutive now)

An LSTM, GRU or Transformer reads its input as a sequence of *frames*, and what one frame
holds decides what "the next step" means to it. `to_lstm_frames()` cuts the encoded window
into those frames. It cut them differently from what every document said, and nothing failed.

**What the docs said.** `to_lstm_frames()` "groups `lstm_frame_size` consecutive samples into
each timestep" (its own comment, [LSTM Performance](../Guides/LSTM-Performance.md),
[Tensor pitfall 3](../Core/Tensor.md#common-pitfalls)), on the premise that storage is
column-major. The paper said the window "is reshaped into T/f frames of f samples": 32.

**What the code did (2026-09-22 to 2026-10-06).** Storage is row-major (`xt::xarray`'s default;
`DeviceTensorBackend` delegates to the same host tensor), and since 2026-09-22 the input is the
`(T, M)` encoded window, not `(M, 1)`. The function reshaped to `(frame, T·M/frame)` and
transposed. A scratch probe ran those operations on a `(T=4, M=6)` window labelled `100·t + m`,
frame width 2:

```
frame  0:    0  200     <- sample 0 at steps 0, 2
frame  1:    1  201     <- sample 1 at steps 0, 2
 ...
frame  6:  100  300     <- sample 0 at steps 1, 3
```

In production (`T = 16`, `M = 256`, frame 8):

```
S = T·M / frame = 16 · 256 / 8 = 512 frames
frame j, j < 256:   window sample j        at steps 0, 2, 4, ..., 14
frame j, j >= 256:  window sample j − 256  at steps 1, 3, 5, ..., 15
```

**Were the numbers wrong?** No error was miscomputed: input, target and mask all pass through
the same function, and MSE is elementwise, so the gather is a fixed permutation of the same
entries on both sides. What changed was the *task* the three sequence families were given — and
that changed silently: nothing crashes or warns. Before 2026-09-22 (input `(256, 1)`) the same
operations gave frame `t` = samples `t, t+32, …, t+224`, the polyphase split the docs warned
against. Whether the submission-71 LSTM-AE numbers were produced this way depends on the
binary that made them (not checked).

**Decision (2026-10-07): consecutive framing.** The two layouts are both internally consistent
and are different tasks. The author chose the documented one: a plain row-major reshape of the
`(T, M)` window to `(S, F)`. The same probe, before and after:

```
(T=4, M=6) window, element = 100·t + m, F = 2, S = 4·6/2 = 12 frames

gather (until 2026-10-06)             consecutive (now)
frame  0:    0  200                   frame  0:    0    1    <- samples 0, 1 of step 0
frame  1:    1  201                   frame  1:    2    3
 ...                                  frame  2:    4    5
frame  6:  100  300                   frame  3:  100  101    <- samples 0, 1 of step 1
```

Production (`T = 16`, `M = 256`, `F = 8`): `M / F = 32` frames per step, and frame `j` holds
window samples `8·(j mod 32) … 8·(j mod 32) + 7` of step `⌊j / 32⌋`.

| | what the docs said | gather (until 10-06) | consecutive (now) |
|---|---|---|---|
| one frame holds | 8 consecutive window samples | 1 window sample at 8 alternate steps | 8 consecutive samples of **one** step |
| `direct` encoding, one frame | 8 different values | 8 copies of one value | 8 different values |
| sequence length | 32 (paper) | 512 | 512 |
| the sequence axis runs through | the window, once | the window's samples in order, twice | the window, once per step: 16 times |

**What does not go away: the sequence models still read the window `T` times.** All four
families receive the same encoded `(T, M)` array. For the sequence models that is 512 frames
of which only 32 are distinct:

| Encoding | The 16 sweeps of the window are |
|---|---|
| `direct` | identical copies |
| `poisson` | 16 independent Bernoulli draws of the same window |
| `latency` | one spike per sample, at one of the 16 steps |

It keeps the input identical across families, but it makes the sequence models' cost (`S`
frames; quadratic in `S` for self-attention) a consequence of the shared encoding rather than
of the window length. The paper's Limitations now say so.

**What changed in code.** `to_lstm_frames` is `reshape({total / frame, frame})` and throws
`std::invalid_argument` — naming `model.lstm_frame_size` — when `frame` does not divide the
element count. The `frame == 1` early return is gone: it handed the `(T, M)` window to a model
built for `(T·M, 1)`. Input, target and mask still all pass through the function, so they stay
aligned. `Meeting01Config::validate` already required `frame | window_size`; its message now
says why (a frame must not straddle two steps). Tests:
`FramesHoldNeighbouringSamplesOfOneStep`, `FrameSizeOneUnrollsTheWholeEncodedWindow`,
`FramingRefusesAnUnevenSplit` (`meeting01_encoding_gtest.cpp`), and the existing
mask-aligned-with-target test, unchanged.

### The paper's notation

`T` meant both the window length (256) and the number of simulation steps (16). The paper now
uses one symbol per quantity, matching the code:

| Symbol | Meaning | Value | Code |
|---|---|---|---|
| `T` | simulation steps per window | 16 | `model.time_steps` |
| `M` | window length (samples) | 256 | `dataset.window_size` |
| `F` | frame width of the sequence models | 8 | `model.lstm_frame_size` |
| `S` | sequence length of the sequence models, `TM/F` | 512 | `arch.seq_len` (`make_*_cfg`) |

`f` (frame) collided with the outer-fold index and `r` (spike fraction) with the recording
index; they became `F` and `ρ`. The fix exposed claims that were false, not just badly named:

| Paper said | True |
|---|---|
| sequence models read `T/f = 32` frames | `S = 512` |
| "at 32 frames this quadratic term is modest" | attention / (projections + FFN) = `S / (2 d_model + d_ff)` ≥ 1 everywhere in the searched range, up to 8 (`d_model = 16`, `d_ff = 32`) |
| BPTT unrolls LSTM and SNN "through `T`" | SNN through `T` steps, LSTM/GRU through `S` frames |
| conv1d smooths over time `t` | over neighbouring window samples (`conv1d_temporal_smooth` runs along columns) |
| latency figure: `1[t ≥ t_sp]` | fires once: `1[t = t_i]` (the paper's own equation and `encode_sample`) |
| "the encoding only reshapes the SNN's input" | every family reads the encoded window; encoding is a gene for all four |

### The LSTM/GRU operation count covered half the network (found + fixed 2026-10-07)

**The problem.** `C_raw` — the multiply-accumulates of one forward pass over one window — is
the paper's cost column, and the second objective each family's architecture search minimises
next to validation MSE. A cost column ranks families only if all four count the same thing.
The Transformer's estimate counted its encoder **and** its decoder. The LSTM and GRU
estimates did not.

```
LSTM-AE, one window: S = 512 frames of D = 8 values

 frames ─► encoder stack ─► h ─► enc_proj ─► z ─► dec_expand ─► z × S ─► decoder stack ─► out_proj ─► frames
           layer 0: D→H          H→Z             Z→H                    L layers, H→H     H→D at EVERY
           layers 1..: H→H      (once)          (once)                                     position
```

A recurrent layer costs `layer(in) = gates · H · (in + H)` per position (the input and the
previous state both enter every gate; `gates` = 4 for the LSTM, 3 for the GRU):

| Piece | Old estimate | Now | Why |
|---|---|---|---|
| encoder layer 0 | `layer(D)` | `layer(D)` | reads the `D`-wide frame |
| encoder layers 1 … L−1 | `layer(D)` each | `layer(H)` each | they read the `H`-wide state below, not a frame |
| decoder, `L` layers | not counted | `L · layer(H)` | it runs over the same `S` positions |
| `out_proj` | `H·D` once | `H·D` per position | one reconstructed frame per position |
| `enc_proj`, `dec_expand` | `2·H·Z` once | `2·H·Z` once | once per window |

One network — LSTM, `H = 64`, `L = 1`, `D = 8`, `Z = 16`, `S = 512`:

```
old   512 · 4·64·(8 + 64)                          + (2·64·16 + 64·8)   =  9 437 184 +  2 560 =  9 439 744
now   512 · (4·64·72 + 4·64·128 + 64·8)           +  2·64·16           = 26 476 544 +  2 048 = 26 478 592   <- 2.8×
```

The GRU (`gates` = 3) of the same shape now counts 19 924 992.

**Loud or silent?** Silent: the column printed a plausible number, and the search used it. The
old count priced every layer at the cheap first-layer width and ignored the decoder's `L`
layers, so it under-charged depth — which, from reading the formula (not from a search run),
gave the LSTM/GRU searches less reason to stop at a shallow stack than the corrected objective
does.

**How it is pinned now.** `parameter_count_gtest` builds the real `LSTMAutoencoder` /
`GRUAutoencoder`, counts its parameters, and requires

```
MACs = S · (params − biases − 2·H·Z) + 2·H·Z
```

The identity holds because every dense weight on a per-position path (the gates, `out_proj`)
is used once per position, the two latent projections once per window, and a bias is an
addition, not a MAC. The estimate therefore cannot drift from the network's real size without
a test failing. The same file holds hand-computed anchors (26 478 592, 19 924 992, and the two
[LSTM Performance](../Guides/LSTM-Performance.md) cases) and checks that an impossible
architecture (`seq_len`, `input_size`, `hidden_size`, `latent_size` or `num_layers` < 1 — for
instance `latent_size = -1`, an unset `model.latent_dim`) throws instead of returning a number.

All four families still count dense MACs only; nonlinearities, softmax, LayerNorm and biases
are in none of them.

### Which code made these numbers? (added 2026-10-07)

**The problem.** A results directory says *what* was computed, never *by which code*. Each
fold's `session_begin` event has a `git_commit` field, but on GridUnesp it always read
`unknown`: the deploy rsyncs the working tree and `software/nn/.git` is an empty directory
(the repository root is its parent). A commit hash alone would have been wrong anyway — a
deploy ships the working tree, uncommitted edits included. And the binary and the sources can
disagree: a sync of a newer tree whose build then fails or is skipped leaves new sources next
to an old binary, and a job that waited days in the queue would start on it without a word.

**Two questions, two identifiers.**

| | commit | `tree_sha256` |
|---|---|---|
| answers | which history | which bytes |
| sees an uncommitted edit | no | yes |
| equal after an edit and its undo | — | yes |

The one-line label combines them: `414e2422+dirty/3fa9c01b2d4e` is the commit, a `+dirty` mark
when `git status --porcelain` is non-empty, and the first 12 hex digits of the tree hash.

`tree_sha256` covers what git tracks plus what it would track
(`git ls-files --cached --others --exclude-standard`), one sorted line per file: `F <path>
<sha256 of the content>` (`L` symlink, `D` tracked but deleted, `G` submodule directory). Ignored
files — the code index, logs, `out/`, `results/` — never change it; an edit, an added file, a
rename or a deletion always does. `source_revision.py --self-test` (a CI step) demonstrates each
and recomputes the recipe with `sha256sum`, so a person can follow it by hand.

```
local machine (has git)                         cluster (no git)
gridunesp_deploy.sh
  1. source_revision.py compute  -> SOURCE_REVISION block + label
  2. rsync the tree (--delete removes a stale SOURCE_REVISION)
  3. rsync SOURCE_REVISION, AFTER the tree
  4. remote build + smoke check, then
       cp SOURCE_REVISION  out/build/max-performance/SOURCE_REVISION.built
                                                01_meeting01_run_loso.sh
                                                  provenance_resolve: label -> MEETING01_GIT_COMMIT
                                                    -> session_begin "git_commit" -> monitor
                                                  SKIP_BUILD=1: SOURCE_REVISION must equal .built
                                                  provenance_log_start: one line per start in
                                                    results/meeting01/source_revisions.log
```

| State of the tree | Outcome |
|---|---|
| deployed, binary built from it | `SOURCE_REVISION` = `.built` → runs |
| sync done, build failed or skipped | `.built` older or absent → **refused** (loud) |
| a git checkout (local run) | no `SOURCE_REVISION` → label computed live |
| neither git nor `SOURCE_REVISION` | refused in seconds, before the build, not after ten minutes of it |

`source_revisions.log` keeps the trail across `RESUME=1` restarts, which may run different
revisions: `2026-10-08T01:02:03Z start resume=0 revision=414e2422+dirty/3fa9c01b2d4e`.

Not covered, and silent: a file git ignores that a run nevertheless needs. None exists today
(the production profile is tracked; the credentials file `.env` is neither tracked nor shipped);
a new one would have to be added to git, or it is not part of the identity.

**Found on the way.** The deploy used to rsync `scripts/pipeline/meeting01/.env` — a password
file — to the cluster on every run. It is excluded now. A copy already on the cluster stays
until someone removes it; the deploy prints a warning when it finds one
([GridUnesp Deployment](../Guides/GridUnesp-Deployment.md)).

### Verified

- C++: clean build; all 12 meeting01 test binaries pass, including the new framing, cost
  (`parameter_count_gtest`: built-network identity, hand-computed anchors, refusals) and
  `CheckpointResultsFormat` tests. That last test was **not** shown to fail with the check
  removed (the mutation run was not done); that it would is reasoned from the code, not
  measured.
- Python: `02_`, `03_`, `04_` and `source_revision.py` `--self-test` all pass (all four are CI
  steps); `ruff` clean at the CI settings (Python 3.9, line length 100). The earlier mutation
  sweep of 15 deliberate regressions of `02_`/`03_`/`04_` was caught 15/15; it was not repeated
  for `source_revision.py`.
- Synthetic end to end with the real binary (6 speakers, window 64, `T = 4`, all four families,
  2 seeds, fold 0; 16 s): every manifest and 8 of 8 checkpoints carry `results_format` 3;
  `03_` → `02_` → `04_` ran on it without a refusal; the recorded LSTM (42 768) and GRU
  (32 688) `macs` equal an independent Python recomputation from each winner's `H` and `L`
  (`S = 32`, `D = 8`, `Z = 8`). Every trained family's MSE is ≈ 1.0 there (2 epochs on 24
  windows), so that run shows "finite, no crash", not model quality.
- The run script's provenance block was syntax-checked and simulated under `set -euo
  pipefail` on a scratch copy; `01_meeting01_run_loso.sh` itself was not run (it is the
  expensive-experiment guard's target).
- Paper: compiles with 0 errors and no undefined references; the overfull boxes left are in the
  results-table macros, as before.
- **Not run:** any production profile, any real dataset, CI itself, and the cluster deploy.

---


> **This section through [Results](#results) documents the pre-LOSO design** (the
> `article-*.json` profiles, the pooled/shuffled split, and the single-family GA). That
> pipeline was **deleted 2026-09-23**: the profiles never set `dataset.cv_fold`, so they
> pooled every window across speakers/recordings, shuffled, then split — the same
> speaker/recording could land in both train and validation, the leakage defect a
> reviewer flagged as strong-reject on submission 71. `dataset.cv_fold` is now a hard
> requirement everywhere; there is no non-LOSO fallback left in the code, and the
> `article-*.json` profiles no longer exist on disk. The general theory (seq2seq, surrogate
> gradients, layer specs) below is still accurate; the concrete config schema, data-loading
> description, profile table, run commands, and result numbers are **not** — for those, see
> [Reviewer-driven revision](#reviewer-driven-revision-meeting01-losojson) above and
> [Multi-family architecture search](#multi-family-architecture-search-added-2026-09-22-same-day-later-scope-change)
> below, plus [Re-run Runbook](../Guides/Re-run-Runbook.md) for how to actually run it today.

## Why the recurrent baselines read the window once (found + fixed 2026-10-24)

### The problem

A comparison "SNN-AE reconstructs better than LSTM-AE" is only worth something if the LSTM was
given a fair chance to learn. The first cluster job showed the LSTM-AE at loss 1.0001 at every
epoch. A z-scored window has variance 1, so **1.0 means the model outputs the mean and has
learned nothing** — a *baseline that never trained*, and a win over it proves nothing.

### One window, two ways to feed it

The SNN needs `T = 16` simulation steps: a neuron integrates input over time, so it has to *see*
the window several times before it can fire. The encoder therefore repeats the window (`direct`
encoding), and the LSTM/GRU/Transformer inherited that repetition:

```
window: 256 samples, cut into frames of 8             -> 32 frames

SNN   time_steps = 16     [window][window] ... x16    (the neuron needs the time)
LSTM  used to see         [window][window] ... x16    S = 16 x 32 = 512 steps; 15 of the 16 copies add nothing
LSTM  now sees            [window]                    S = 32 steps   (model.recurrent_time_steps = 1)
```

An LSTM has its own memory; repeating the window gives it **no information, only a longer
sequence for the gradient to cross**.

### Measured (FSDD fold 0, the same 200 train / 150 val windows, H=64, L=1, 1 thread)

| Sequence length S | PyTorch twin (`compare_lstm_ae_torch.py`) | C++ (`meeting01`) |
|---|---|---|
| 512 (T=16, the old setting) | train 0.994 at 30 epochs, 0.991 at 60; val ~1.00 | train 0.999 at 7 epochs (flat) |
| 64 (T=2) | train 0.958 at 30 epochs | — |
| 32 (T=1) | plateau ~0.997 until epoch ~20-30, then falls; 0.80 at epoch 100 (val back at 1.0) | 0.999 → 0.962 (epoch 5) → 0.927 (10) → 0.889 (30); val best 0.955 |

The C++ LSTM-AE equals the PyTorch twin *step for step*: `lstm_ae_pytorch_parity_gtest` loads the
same weights into both and compares the reconstruction, the masked loss and the gradient of
**every** parameter after a backward pass (agreement within 2e-5 / 5e-5), for a stacked and a
single-layer case. So the stuck loss was the setup, not a bug. An epoch also costs ~1 s instead
of ~16 s at S=32.

### What is measured and what is not

* **Measured:** S=512 does not learn in either implementation; S=32 does in the C++ one.
* **Reasoned, not isolated:** that the cause is the gradient crossing 512 steps. A per-step
  gradient-norm check would confirm it.
* **Open, unfixed:** at S=32 the loss *plateaus near 1.0 before it falls* (PyTorch: until epoch
  ~20-30), and validation is noisy (0.95-1.02) with only 200 training windows. With
  `early_stop_patience = 5` an unlucky seed can stop inside the plateau. The production profile
  still uses patience 5; whether to change it (a method change) is the author's call.

### What changed in the code

| Where | Change |
|---|---|
| `model.recurrent_time_steps` (new, default 1, `>= 1`) | steps the LSTM/GRU/Transformer read per window; `model.time_steps` stays the SNN's |
| `encode_sample` | 1 step allowed **only for `direct`**; rate and latency still throw (no axis to encode on) |
| recurrent GA | the encoding gene is `{direct}` when `recurrent_time_steps < 2`; throws if `direct` is not in `evaluation.encodings` |
| recurrent GA | throws (cause + remedy) when `max_hidden < max(min_hidden, latent_dim)`; before, that was undefined behaviour and a segfault |
| `results_format` | 3 → 4 |

**Silent if forgotten:** an old profile without the key now gets 1, so its baselines change
meaning without any error — `results_format` 4 is what makes the readers refuse mixed folds.

## The matched ANN control: `ann-ae` (added 2026-10-29)

### The problem

LSTM, GRU and Transformer differ from the SNN in *everything at once* (recurrence, attention,
sequence length, no spikes). When one of them beats the SNN, nothing says it was the spikes. The
control that isolates the spike is the **same network with a different neuron**.

```
SNN-AE   window(256) x T steps -> Linear 64 -> LIF   -> Linear 16 -> Linear 64 -> LIF   -> Linear 256   (loss on every one of the T rows)
ann-ae   window(256) x 1 step  -> Linear 64 -> leaky -> Linear 16 -> Linear 64 -> leaky -> Linear 256
                                                        ^ analog latent in BOTH (no neuron after Linear 16)
         (the widths come from the SNN GA winner of the same dataset / fold / run)
```

The only spiking layers are the two 64-wide hidden ones (`linear:64:leaky` renders to `LifBPTT` in
SNN mode). The bottleneck (`linear:16:identity`) and the output (`linear:output:identity`) are
plain analog `Linear` layers in both arms; there is no readout integrator. (An earlier version of
this page drew a LIF after the bottleneck and a LIF-integrator readout — wrong, corrected from
`AutoencoderBuilders.hpp` on 2026-11-01.)

### How it is wired

| Piece | Choice | Why |
|---|---|---|
| Widths | copied from the SNN winner, **not searched** | a second GA would change neuron *and* widths; this arm exists to change only the neuron |
| Encoding | `direct`, one step, the window is its own "frame" | rate / latency coding exist to give spikes a time axis; an analog net has none |
| Training | the same final fit as every baseline (train \ monitor + val, recording-disjoint early stop, one test evaluation) | only the neuron differs |
| Profile | `evaluation.baselines: ["ann-ae"]`; validation requires an SNN arm | without one there are no widths to copy |
| Winner comparison | **not** part of `overall_winner`: it is a control, not a searched candidate | |
| Rows | `model = ann-ae`, `architecture = ann`; the selection manifest has `val_mse` null | no selection of its own |

### Measured (FSDD fold 0, test MSE, 1.0 = predicting the mean, mean of 2 runs, 1 thread)

| Training windows | SNN-AE | ann-ae | gap | GRU-AE |
|---|---|---|---|---|
| 200 | 0.880 | **0.706** | 0.174 | 0.952 |
| 500 | 0.851 | **0.680** | 0.171 | not run |
| 1000 | 0.827 | **0.662** | 0.165 | 0.867 |
| 2000 | 0.791 | **0.630** | 0.161 | not run |
| 3000 | 0.783 | **0.599** | 0.184 | not run |
| 5000 | 0.782 | **0.584** | 0.198 | not run |
| 10000 | 0.764 | **0.544** | 0.220 | not run |

The same network is better by ~0.16–0.22 once it stops spiking, and more data does not close
the gap: from 3000 windows on the ann-ae keeps improving and the SNN-AE barely moves. (The SNN
GA picked the same two winners at every size: direct / recurrent / v_th 1.28 / alpha 0.91 and
poisson / dense / v_th 0.63 / alpha 0.83.) An independent PyTorch
prototype (`scripts/analysis/compare_ann_ae_torch.py`) gave 0.69 / 0.66 / ~0.64, so this is not a
quirk of the C++ trainer. PCA with the same bottleneck: 0.59–0.66 on the same test windows.

**Not the number of simulation steps.** SNN with `time_steps` 4 / 16 / 32 (1000 windows, `direct`,
`dense`): 0.793/0.770, 0.797/0.776, 0.797/0.776 (two runs each) — flat. The gap is not closed by
simulating longer.

### What is measured and what is not

* **Measured:** the gap on one fold of one dataset (FSDD fold 0), 2 runs per cell, a minimal GA
  (population 4 × 2 generations for the SNN) — a direction, not a result.
* **Not measured:** other folds; other EEG datasets (Siena does not fit on the dev disk). EEG
  (eegmmidb fold 0): [below](#the-diagnosis-on-eeg-eegmmidb-fold-0-2026-11-01).
* **Not an energy advantage either (estimate, not measurement):** with `direct` input and an
  analog bottleneck, the layers fed by the window and by the latent are MACs at every step; at
  T = 16 and the measured hidden spike rates (0.35–0.45, dense) the format-4 SNN costs ~8.6x the
  ann-ae per window (MAC 4.6 pJ / AC 0.9 pJ [77]). Up to format 4 the `spike_rate` / `energy`
  columns did not measure this; format 5 counts it (`acs`, `arith_energy_nj`).

### Where the gap comes from (FSDD fold 0, PyTorch twin, 2026-11-01)

`scripts/analysis/snn_gap_ablation_torch.py` is a PyTorch twin of the C++ SNN-AE (validated: SNN
val 0.646–0.656 vs C++ 0.644–0.662 at the same `v_th = 0.6`, `alpha = 0.83`; ANN test 0.667 vs C++
0.662). 1000 training windows, 3 seeds per row, one change per variant. Test MSE:

```
0.667  ann            (leaky ReLU)
0.685  ann_sigmoid    (bounded, smooth gradient)        bounded range costs little:   +0.018
0.743  ann_clip       (clamp(x, 0, 1), NO spikes)        hard saturation costs:        +0.076
0.734  snn_rate       (spikes, loss on the mean over T)  ~= ann_clip
0.780  snn            (spikes, loss on every step)       per-step loss costs:          +0.046
```

| Not the cause (measured) | Result |
|---|---|
| Simulation steps | `snn` T 16/64: 0.780/0.779; `snn_rate` T 4/16/32/64: 0.742/0.734/0.735/0.735 |
| Surrogate width (ArcTan alpha 0.5 / 2 / 8, `snn_rate`) | 0.754 / 0.734 / 0.744 — the C++ value is already best |
| Threshold (`v_th` 0.3 / 0.6 / 1.0) | 0.790 / 0.780 / 0.789 |
| Reset (soft `v -= v_th`) | 0.799, worse than hard reset |
| Readout integrator on the output | 0.771 |

Where the spikes sit matters: decoder-only analog (`enc_lif_only`) 0.737, encoder-only analog
(`dec_lif_only`) 0.759; best spiking variant measured: `enc_lif_only_rate` 0.721.

Reasoned, not proven: under `direct` input the encoder LIF sees the same current every step, and a
hard-reset LIF then *is* a clipped transfer function — silent for I <= v_th(1 - beta), firing every
step for I > v_th (for 0.6 / 0.83 the useful band is (0.10, 0.60]). That is why a clamp with no
spikes reproduces it and why more steps do not help. Not yet run in C++ or on EEG.

### The SNN-AE after the diagnosis (results_format 5, 2026-11-01)

**The problem.** The diagnosis above found two costs that come from how the SNN-AE was *set up*,
not from spiking itself: the loss scored every one of the T steps (+0.046), and the decoder's
spiking layer added to the encoder's (`enc_lif_only_rate` 0.721 vs `snn_rate` 0.734). Leaving
them in would compare a handicapped SNN against the ANN control.

**The change** (author's decision, 2026-11-01): three profile fields, so results_format 4 is still
reproducible with the defaults.

```
format 4   window x T=16 -> Linear 64 -> LIF -> Linear 16 -> Linear 64 -> LIF   -> Linear 256    loss on all 16 rows
format 5   window x T=4  -> Linear 64 -> LIF -> Linear 16 -> mean over T
                                                           -> Linear 64 -> leaky -> Linear 256    loss on 1 row
                                                              ^ decoder runs ONCE per window
ann-ae     window x 1    -> Linear 64 -> leaky -> Linear 16 -> Linear 64 -> leaky -> Linear 256
```

| Field | format 4 (default) | format 5 (production) | Why |
|---|---|---|---|
| `model.snn_time_pool` | `none` | `latent` | scoring the mean, not each step, is what a rate code can deliver; at the latent the decoder runs once |
| `model.snn_decoder_neuron` | `lif` | `analog` | the decoder's LIF added error; `latent` requires it (one row has no time axis) |
| `model.time_steps` | 16 | 4 | T buys no quality (below) and every step is a dense pass of the first layer |

Now SNN-AE and ann-ae differ in **one neuron**: the encoder's hidden layer is a LIF unrolled over
4 steps in one and a leaky ReLU applied once in the other. `make_ann_twin_cfg` keeps ann-ae on its
own specs, so the SNN's time stage never leaks into the control.

Twin, FSDD fold 0, 1000 windows, `v_th 0.6 / alpha 0.83`, 3 seeds, test MSE:

| T | mean after the latent (format 5) | mean after the output | format 4 network |
|---|---|---|---|
| 1 | 0.726 | 0.726 | — |
| 2 | 0.717 | 0.718 | — |
| 4 | **0.724** | 0.724 | — |
| 16 | 0.729 | 0.721 | 0.780 |

ann-ae on the same windows: 0.667. The changes close about half of the twin's gap (0.113 → 0.057);
the other half is the clipped transfer function, which no setting above removes. T = 1 is
excluded although it scores the same: at one step `alpha` is inert and poisson/latency coding
lose their time axis, so the GA's genes would stop meaning what they say (`validate()` rejects
`time_steps < 2`).

#### Cost columns (format 5)

Format 4's `spike_rate` counted *output* values > 0 and its `energy` added that count to 10 × MACs.
Format 5 counts what the forward pass did (`count_snn_ops`, `Meeting01Metrics.hpp`) and prices it
with Horowitz's 45 nm figures [77], the convention of Spikformer [78]:

| Operation | Class | Count |
|---|---|---|
| `Linear` whose input is all 0/1 (spikes, poisson/latency input, `recurrent` transform) | AC | nonzero inputs × outputs |
| `Linear` with any other input (`direct`, `conv1d`, latent, decoder) | MAC | rows × inputs × outputs |
| LIF membrane update `v = beta v + I` | MAC | neurons × steps |
| time mean | AC + MAC | one add per input value, one 1/T per output |
| activations, biases, input encoding | — | not counted (as in every `estimate_*_macs`) |

`arith_energy_nj = (4.6 macs + 0.9 acs) / 1000`. Worked example, production widths 64/16, T = 4,
`direct` input, encoder spike rate 0.39 (twin): MACs = 256·64·4 (65 536) + 64·4 (256) + 16 +
16·64 + 64·256 (17 408) = 83 216; ACs ≈ 100 spikes × 16 + 64 = 1 664; **≈ 384 nJ**, against
ann-ae's 34 816 MACs = **160 nJ** (2.4×). The first layer dominates: a `direct` window is analog,
so it is a dense pass at each of the 4 steps. (An implementation that noticed the input is the
same at every step could compute it once, 16 384 MACs, ≈ 0.99× ann-ae; the count reports what
the code executes.) With poisson input the first layer becomes ACs instead.

**Failure mode — silent.** A CSV from format 4 still has a column called `spike_rate`, with
plausible numbers in it (~0.5). The post-processing scripts refuse format-4 folds
(`RESULTS_FORMAT = 5`), so it cannot reach a paper table, but anyone reading the CSV by hand
would be misled.

#### Same initializer for both arms (`model.initializer`, 2026-11-01)

**The problem.** The SNN builder initialises every `Linear` with Kaiming (uniform √(6/fan_in)),
the ANN builder with Xavier (uniform √(6/(fan_in + fan_out))). ann-ae is built by the ANN
builder, so until this fix the "matched" control differed from the SNN in its starting weights as
well as its neuron. For the 65 → 256 output layer of the EEG winner that is a 2.2x wider draw.

On FSDD it did not show; on eegmmidb it decides the comparison (PyTorch twin, 3 seeds, test MSE):

| Init of both arms | SNN-AE (format 5, T = 4) | ANN | Gap | FSDD: SNN-AE / ANN |
|---|---|---|---|---|
| Kaiming | 0.484 | 0.489 | ~0 | 0.724 / 0.667 |
| Xavier | **0.449** | **0.293** | 0.156 | 0.729 / 0.654 |

The ANN's Kaiming deficit is not speed: with a 200-epoch cap (early stopping still on) it stops at
0.479 against Xavier's 0.291. Under Kaiming the SNN only *looks* level because the control is
handicapped. `model.initializer` now sets one init for both arms (`AutoencoderConfig::initializer`,
honoured by every builder; empty keeps each builder's own, so no other experiment changes), and
`validate()` refuses a profile with ann-ae and no initializer. Production uses `xavier`: it is the
best or equal init for **each** arm on both datasets, so the matched comparison is also the
best-against-best one. Failure mode: **silent** — both arms train, report plausible numbers, and
the gap is off by the init's effect on whichever arm is more sensitive.

### The diagnosis on EEG (eegmmidb fold 0, 2026-11-01)

Same twin, the EEG GA winner (widths 65/64 — latent 64 forces hidden >= 65 —, `v_th 0.96`,
`alpha 0.965`, `direct`, `dense`), 1000 training windows, 3 seeds. Twin validated: `snn` 0.592 vs
C++ 0.593 (2 runs); `ann` with Xavier 0.293 vs C++ ann-ae 0.305. Test MSE:

| Variant | Kaiming | Xavier |
|---|---|---|
| `ann` (the control) | 0.489 | **0.293** |
| `ann_sigmoid` | 0.308 | — |
| `ann_clip` (clamp, no spikes) | 0.547 | — |
| `snn` (format 4, T = 16) | 0.592 | 0.589 |
| `snn_rate` (mean at the output, LIF decoder, T = 16) | 0.454 | — |
| `dec_lif_only` | 0.606 | — |
| format 5: latent mean, analog decoder, T = 4 | 0.484 | 0.449 |
| output mean, analog decoder, T = 4 | — | 0.446 |
| latent mean, T = 16 | 0.457 | 0.396 |
| output mean, T = 16 | 0.403 | 0.392 |

* The FSDD picture holds: a clamp without spikes lands near the format-4 SNN, a sigmoid near the
  ANN — hard saturation is still the main cost — and latent vs output averaging tie.
* The format-5 changes halve the EEG gap: 0.296 → 0.156 (Xavier in both arms).
* **Unlike FSDD, T matters on EEG:** T = 16 is ~0.05 better than T = 4, at ~4x the arithmetic. The
  T = 4 of the production profile was chosen on FSDD alone; it is an author's decision.
* Nearly every EEG run stops at the 30-epoch cap still improving, so these are "after 30 epochs"
  numbers. With a 200-epoch cap the change was small (SNN-AE Kaiming T = 4: 0.484 → 0.465).
* **Fold 0 is now a development fold.** The format-5 design (latent mean, Xavier, T) was chosen
  looking at fold-0 *test* windows of FSDD and eegmmidb. Every choice comes out the same on the
  fold's *validation* windows (latent vs output 0.425 / 0.424 EEG and 0.598 / 0.592 FSDD; Xavier vs
  Kaiming SNN 0.425 / 0.465 EEG; T 4 / 16 EEG 0.425 / 0.372, FSDD flat), but the test windows were
  seen: report the paper's numbers without fold 0 of these two datasets, or flag it.

#### The C++ binary agrees (fold 0, 2026-11-01)

**The problem.** Everything above is the PyTorch twin, which runs one fixed genome. The paper's
numbers come from the C++ binary, where the GA picks the genome per (fold, run). So the format-5
profile was run end to end: 1000 training windows, a local GA of population 4 × 2 generations,
2 runs, ann-ae built from each run's SNN winner. Test MSE, mean of the 2 runs; energy is
`arith_energy_nj` (above):

| Dataset | Init (both arms) | SNN-AE | ann-ae | Gap | Energy SNN / ann |
|---|---|---|---|---|---|
| FSDD | Kaiming | 0.786 | 0.731 | 0.055 | 485 / 339 nJ |
| FSDD | **Xavier** | 0.768 | 0.652 | 0.116 | 180 / 292 nJ |
| eegmmidb | Kaiming | 0.543 | 0.550 | ~0 | 546 / 268 nJ |
| eegmmidb | **Xavier** | 0.532 | 0.302 | 0.230 | 263 / 191 nJ |

On the same windows, the format-4 design gives FSDD 0.827 vs 0.662 and eegmmidb 0.593 vs 0.305.

* **Format 5 improves the SNN by ~0.06 on both datasets.** The Xavier gap shrinks 0.165 → 0.116
  (FSDD) and 0.29 → 0.23 (eegmmidb). This is less than the twin's 0.156 on EEG, because the GA
  budget is tiny (next bullet).
* **Under Kaiming, the C++ shows the twin's trap too.** The EEG arms look level only because the
  control is handicapped.
* **Selection noise in a small GA.** EEG Xavier run 1 picked `direct`/`dense` (0.476); run 2 picked
  `recurrent` (0.589). With 8 evaluations per run, which architecture wins is close to a coin flip.
  The GridUnesp budget is what makes the selection meaningful; don't read these 2 runs as the
  result.
* **Energy depends on what the GA picks.** On FSDD Xavier the SNN is cheaper than ann-ae (180 vs
  292 nJ) because both winners take binary input (`poisson`, `recurrent`), so the first layer is
  priced as ACs. A `direct` winner pays a dense first layer at each of the T = 4 steps instead.
  Encoder spike rates were 0.15–0.46. ann-ae's `spike_rate` is written as `nan` (not applicable).
* **Matched ANN ≈ PCA on FSDD.** With k = latent = 16, PCA scores 0.649 on the same windows, against
  ann-ae's 0.652. The SNN-AE (0.768) loses to both.
* **The whole Python pipeline reads format 5.** `03_` → `02_` → `04_` run on these folds. `02_`
  refused `ann-ae` until 2026-11-01: its selection-manifest map knew only the searched families.
  It now lists ann-ae as an *unsearched* family. Its manifest is still checked against its test
  row, its rows reach `summary.csv` / `mse_plot.csv` as "ANN-AE (matched)" (`ann_ae`), and it gets
  no selection table: it has no genome of its own. The failure mode was **loud** (`ResultsError`).
  It would have stopped the paper build, not falsified it.

## Ready for the grid run (results_format 6, 2026-11-02)

### The problem

The diagnosis above left three things that a months-long GridUnesp run must not get wrong:

1. **T was fixed at 4, chosen on FSDD alone**, while eegmmidb fold 0 preferred T = 16 (validation
   0.425 vs 0.372). Fixing either value hands one modality a handicap the author picked.
2. **Fold 0 of FSDD and eegmmidb was looked at.** Its *test* windows steered the format-5 design.
   If those folds enter the headline, the paper reports numbers partly tuned on its own test set.
3. **The paper's tables were typed by hand.** A configuration number in the text (epochs, window
   caps, search ranges) could describe a run that never happened, and nobody would notice.

### What changed

| Problem | Fix | Where |
|---|---|---|
| T fixed | T is a **gene** of the SNN-AE search: an integer drawn uniformly in [2, 32] (author's decision: a free range, not preset values such as {4, 8, 16}) | `ga.snn.time_steps_min/max` in the profile; `Genome::time_steps`; `with_snn_time_steps` |
| fold 0 seen | fold 0 of FSDD and eegmmidb is a **development fold**: headline tables use folds 1–5 there (all 6 for AudioMNIST and Siena); `04_` repeats the analysis with fold 0 in, as `sensitivity_all_folds` | `DEVELOPMENT_FOLDS` in `meeting01_results.py` |
| typed numbers | every fold's split manifest records the **resolved configuration** (`"config"`, `"source"`); `02_` turns it into LaTeX macros (`paper_config.tex`) and refuses folds that disagree | `resolved_config_json` (`Meeting01Cli.cpp`), `run_configuration`, `write_config_tex` |

Also in this format: `loso_max_train_windows` 200 → **1000** (the design was validated at 1000),
and `ann-ae` is in the production `evaluation.baselines`.

### How T moves through the search

```
genome  = {layers, widths, encoding, architecture, v_th, alpha, T}
            crossover: T from either parent (coin flip)     mutation: T redrawn in [2, 32]
            key:       "...|T12"  (two genomes differing only in T are two candidates)
fitness = (validation MSE,  estimate_snn_macs(window, widths, T, pool == latent ? 1 : T))
            ^ a longer simulation must buy its quality: every step of a `direct` input is a
              dense pass of the first layer, so the cost objective grows with T
winner  -> manifest "time_steps": T     -> paper Table "SNN-AE selected": median T [range]
```

`model.time_steps` is no longer in `meeting01-loso.json`: with the gene on, no SNN reads it
(`with_snn_time_steps` copies the config with the genome's T for build, encode, train, evaluate and
cost). The baselines never read it either: since format 4 they use `model.recurrent_time_steps`.
`ProfileDirectoryAudit.EveryProfileDeclaresTimeStepsExplicitly` therefore accepts T stated either
way, fixed (`model.time_steps`) or searched (`ga.snn.time_steps_min/max`), and still fails a
profile that states neither (the SNN would run the struct default **silently**). Its new sibling
`EveryProfileDeclaresTheBaselinesSequenceExplicitly` does the same for
`model.recurrent_time_steps`: lstm-bench.json and lstm-compare.json had inherited it, while
lstm-bench's comment still said `model.time_steps` set its LSTM unroll (S = 512; it ran S = 32 —
see [LSTM-Performance](../Guides/LSTM-Performance.md#experiment-benchmark)).

### `config_hash` covered a subset (found + fixed on the way)

`RESUME=1` restores a checkpoint only when the profile's `config_hash` matches. Until 2026-11-02
that hash was built from a hand-picked subset that left out most of `model.*` (time pool, decoder
neuron, initializer, latent width, `recurrent_time_steps`), the biophysical learning rate and every
GA block's `winner_seeds` and operator probabilities. Editing any of those between two starts
**silently** reused checkpoints trained under the old values. The hash is now taken over
`resolved_config_json`, the same record the manifests carry, minus the fields that cannot change a
result (`latex_data_dir`, `save_models`, `checkpoint_every_generations`).

### The paper's data contract

The paper (`documentation/07-articlesProduced/meeting01/paper.tex`) reads only generated files from
its `data/` directory. Before the run they hold placeholders (empty cells, `\cfgDataStatus` =
`placeholder`, which also prints a banner and replaces the figure by a box). After the run, `01_`
calls `02_` and `04_` with `--data-dir` / `--out-dir` pointing there and the same files are
overwritten with results (`\cfgDataStatus` = `results`).

| File | Paper element | Written by |
|---|---|---|
| `paper_config.tex` | every configuration number (`\cfgEpochs`, `\cfgTmin`, `\cfgTrainWindows`, ...) | `02_` `write_config_tex` |
| `paper_loso_overview.csv` | Table "Test MSE and energy" (MSE ± std over seeds; PCA/Mean without std: fitted once) | `02_` `write_overview` |
| `paper_loso_<ds>_pareto.csv` | Figure "quality vs energy" (the configured families, then PCA) | `02_` `write_pareto` |
| `paper_loso_pareto_series.tex` | the figure's series, legend and PCA row, one per configured family | `02_` `write_pareto_series` |
| `paper_loso_snn_overview.tex` | Table "SNN-AE selected" (modal encoding, median T [range], ρ) | `02_` `write_snn_overview` |
| `paper_loso_significance.tex` | Table "SNN-AE minus reference", group level (format 11; recording level before), Holm | `04_` `write_overview_tex` |
| `paper_loso_sensitivity.tex` | Table "with and without the development fold" | `04_` `write_sensitivity_tex` |
| `paper_prevalidation.tex` | Table "Pre-validation" (development folds, every family) | `00_meeting01_prevalidation_report.py` `write_table` |
| `paper_prevalidation_config.tex` | `\pre*` macros: budget, search ranges, generated verdicts | `00_meeting01_prevalidation_report.py` `write_macros` |
| `paper_t1.tex` | the warm-up / pre-norm test (T1) | `05_meeting01_t1_transformer.py` |
| `paper_t1_figure.tex` | Figure "Transformer-AE check": every final fit per arm, armed filled (review F5) | `05_` `strip_figure` |
| `paper_design.tex`, `paper_design_shares.tex` | the design study's cell table and share table: released, no longer printed (the figure below replaced the table) | `07_meeting01_design_study.py` `design_table` / `shares_table` |
| `paper_design_figure.tex` | Figure "Design study": every cell and seed, one panel per winner, harness rows (review F5) | `07_` `dots_figure` |
| `paper_design_lif_figure.tex` | Figure "LIF ladder and code shares" (review F1) | `07_` `lif_figure` |
| `paper_breakeven.tex`, `paper_breakeven_figure.tex` | `\be*` macros and Figure "spike break-even" (review F3, curve part) | `09_meeting01_energy_breakeven.py` |
| `paper_design_stats.tex` | `\design*` macros: the study's size AND every number its prose states | `07_` `write_tex` + `findings` |
| `paper_budget.tex` | `\budget*` macros: the budget paragraph (v) and limitation (vii) | `08_meeting01_budget_test.py` `budget_findings` |

The last two hold numbers that sit inside sentences, so they carry a second contract: see
[numbers in prose](#numbers-in-prose-come-from-the-data-too-2026-11-09).

Placeholders, before any fold has run:

```bash
cd software/nn
out/build/max-performance/src/experiments/meeting01/meeting01 --comparative \
  --comparative-config src/experiments/meeting01/profiles/meeting01-loso.json \
  --print-resolved-config > /tmp/resolved.json
~/.venv/bin/python scripts/pipeline/meeting01/02_meeting01_build_loso_paper_data.py \
  --placeholders /tmp/resolved.json --data-dir ../../documentation/07-articlesProduced/meeting01/data
~/.venv/bin/python scripts/pipeline/meeting01/04_meeting01_significance_tests.py \
  --placeholders /tmp/resolved.json --out-dir ../../documentation/07-articlesProduced/meeting01/data
~/.venv/bin/python scripts/pipeline/meeting01/00_meeting01_prevalidation_report.py --placeholders \
  --profile src/experiments/meeting01/profiles/meeting01-prevalidation.json \
  --data-dir ../../documentation/07-articlesProduced/meeting01/data
~/.venv/bin/python scripts/pipeline/meeting01/07_meeting01_design_study.py --placeholders \
  --data-dir ../../documentation/07-articlesProduced/meeting01/data
~/.venv/bin/python scripts/pipeline/meeting01/08_meeting01_budget_test.py --placeholders \
  --data-dir ../../documentation/07-articlesProduced/meeting01/data
```

`write_config_tex` refuses a configuration the text has no wording for (**loud**): a biophysical
learning rate left at 0, unequal GA budgets among the families that ran, LSTM-AE and GRU-AE with
different bounds, datasets with different fold counts or caps.

### Verified (2026-11-02)

* All 11 meeting01 test binaries pass (179 tests, counted from the binaries' own summaries;
  an earlier version of this line said 199/200, a miscount; `checkpoint_gtest` was deleted with
  the test-row checkpoint, see the cross-review below), including the new T-gene tests in
  `meeting01_ga_gtest` and `Meeting01ConfigHash.MovesWithEveryResultChangingField`.
* Smoke run of the binary with the gene: format 6, winner T = 28, candidates T = 20–32; `02_`
  correctly reports an empty headline for development fold 0.
* **End to end on a synthetic grid run** (4 datasets × 6 folds × 5 seeds × 5 families + PCA/Mean,
  672 files written the way the binary and `03_` leave them, recorded config = the production
  `--print-resolved-config`): `02_` and `04_` accept it, the paper compiles with every table and the
  figure filled (0 errors, 0 overfull boxes, 6 pages), n_rec = 20 on the 5 headline folds of FSDD
  and 24 on the 6 of AudioMNIST.
* Found by that test: the figure's key filter compared `\thisrow{key}`, which inside a pgfplots
  filter expands to the parser form `thisrow("key")`, so it never matched and **every point was
  dropped silently** (empty axes, no error). It reads the cell with `\getthisrow` now.

Not done yet (as of this section): the Transformer-AE still does not train (test MSE ≈ 1.0, the
mean predictor), and one fold's wall time at S = 32 / 1000 windows has not been measured. Both
blocked the grid run; the same day the three sequence families left the grid (see "Sequence
baselines removed, and measured once" below), which removes the first and leaves the second to
the SNN-AE alone.

### Cross-review with a second agent (2026-11-02)

**Why.** One reviewer checking its own work finds what it already thought of. The format-6 work
was therefore re-reviewed by OpenCode (Gemini 2.5 Flash) on a secret-free snapshot of the tree,
in three independent passes (C++, Python statistics, paper vs code), then a second round in
which each side defended or conceded its findings with file:line evidence. Every claim below was
checked against the code before it was accepted or rejected.

| Finding | Raised by | Verdict | Outcome |
|---|---|---|---|
| Eq. (1) fires on V ≥ V_th; `LifBPTT` fires on `v > eff_thresh` | OpenCode | confirmed | paper fixed |
| Holm correction cited to Cawley & Talbot (a selection-bias paper) | Claude | confirmed | cites Holm (1979) |
| "Holm-corrected interval": Holm adjusts p-values, the bootstrap CI is uncorrected | Claude | confirmed | paper fixed |
| Limitation (i): the recording-level test treats recordings nested in 5 FSDD speakers as independent; it speaks to new recordings, not new speakers (n = 5 Wilcoxon cannot go below p = 0.0625) | Claude | confirmed | paper fixed |
| "the cost objective trades T against quality": the winner is the lowest re-scored validation MSE on the front, cost only breaks ties | Claude | confirmed | paper fixed |
| `02_` skipped a NaN test error silently (`_per_seed_means`), dropping a diverged seed | both (OpenCode's energy finding led to it) | confirmed, **silent** | `load_comparative` refuses non-finite metrics |
| `02_` tabulated an incomplete grid (a fold, family or run missing) that `04_` refuses only later, after `02_` has written the paper's tables; a family missing from *every* fold had no row to notice it by | both (debate round) | confirmed, **silent** | `check_complete_grid` against the recorded configuration |
| `make_snn_cfg` clamped `alpha` to [0.001, 0.999] and `v_th` to ≥ 0.001 | both | confirmed (unreachable with the shipped profiles) | throws; `check_ga` enforces the limits |
| Test-row checkpoint keys do not identify the genome (see below) | both, independently | confirmed | restore removed (option B) |
| `04_` `_means` pools seeds and windows (pseudoreplication) | OpenCode | rejected: `check_coverage` forces every seed onto every window, so the pooled mean equals the mean of per-seed means | conceded in round 2 |
| `estimate_snn_macs` counts T decoder passes with `snn_time_pool = output` | OpenCode | rejected: `time_mean` sits at the *end* of the decoder there, which does run T times | conceded in round 2 |
| Holm family should span models/datasets | OpenCode | design choice: the confirmatory claims are SNN-AE vs every reference per dataset, as the paper states (six then; three since the sequence families left the grid, `\cfgHolmRefs`) | kept |

**Resuming a cut-short fold restored test rows by a key that was not the genome.** The
SNN-AE's test-row checkpoint was keyed by (family, encoding, architecture, `v_th`, `alpha`, run,
fold), with `v_th`/`alpha` rounded to two decimals in the file name; crossover sets both genes to
the parents' mean, so siblings share them exactly while differing in T and widths. The baselines'
key held no hyperparameter at all. Under `RESUME=1` inside a fold:

```
before (until 2026-11-02)                        after (option B, author's choice)
  run r's GA       -> searched again               run r's GA       -> searched again
  run r's test row -> restored if the KEY matched  run r's test row -> recomputed
  per-window rows  -> missing -> 04_ refused       per-window rows  -> recomputed
  interrupted GA   -> resumed, NO stamp            interrupted GA   -> resumed, stamp checked
```

The test-row checkpoint (`Meeting01Checkpoint.{hpp,cpp}`, `checkpoint_gtest`) is deleted: it
saved nothing (the search reruns anyway) and could only break or mislabel a fold. The cost: a
resumed fold recomputes its finished runs. The alternative (store genome + per-window rows per
run and skip a finished run's search) would save that time and was not chosen.

**Found while doing it: the GA's own resume had no guard.** The interrupted-search files
(`meeting01_ga_<tag>_checkpoint.json`, `_cache.jsonl`) were identified by (dataset, fold, run)
only, so `RESUME=1` after a profile edit continued the search with validation MSEs scored under
the old profile while the fold's manifest recorded the new one — **silent**, and invisible to
`02_`. Both files now carry `config_hash` and `results_format`; a mismatch or a missing stamp
throws (`Meeting01GaCheckpoint.ResumeRefusesAnotherConfigurationsCheckpoint`). A fresh run
(`RESUME` unset) deletes them first. Checked live on the smoke profile: a search cut at
generation 0, resumed with `training.epochs` 3 → 4, was refused with the message naming both
hashes; resumed with the original profile, it finished (exit 0, all three families with 60
per-window rows each, the stamped hash in the comparative CSV, no `meeting01_ga_*` file left).

**Found in the review of option B (by Claude; OpenCode's pass reported nothing): a torn cache
line broke the resume after the next one.** A crash in the middle of an append leaves a last
line with no closing brace and no `\n`. `load_cache_entries` dropped it, correctly, but left it
in the file, so the resumed search's next append was glued onto it:

```
after the crash          after resume 1 + two appends           resume 2
  {a}\n                    {a}\n                                  line 1  ok
  {"genome":{...[1         {"genome":{...[1{b}\n   <- glued       line 2  not the last line
                           {c}\n                                          -> "corrupt cache", refused
```

Loud, not silent, but it would have blocked a weeks-long fold after its second interruption.
The dropped line is now removed from the file (rewrite + rename). The same rule was also too
lenient: a last line that *parsed* but was not an individual of this binary (a schema change)
was dropped as "torn" and retrained; only a parse failure is a torn write now, anything else
throws. Tests: `TornTrailingCacheLineDoesNotCorruptTheNextResume`,
`ParseableTrailingLineOfAnotherSchemaIsRefusedNotDropped` (both failed before the fix). The
`paraconsistentGA` experiment's own `GaCheckpoint.cpp`, which this code was ported from, keeps
the old rule; it is not part of this paper.

## Sequence baselines removed, and measured once (2026-11-02)

### The problem

Format 6 searched five families in every cell of the grid (4 datasets × 6 folds × 5 runs = 120
cells). Three of them — LSTM-AE, GRU-AE, Transformer-AE — had two problems:

1. **They answer another question.** The paper asks what the *spike* costs. A sequence model
   differs from the SNN-AE in recurrence, sequence length and capacity at once, so a gap between
   them cannot be put on the neuron. The matched control `ann-ae` answers the paper's question.
2. **They were nearly all of the compute.** The 2026-09-23 calibration (cited in the profile's
   `_total_runs_breakdown`, not re-measured): SNN-AE ~0.27 h per cell, the three families
   ~45–74 h per cell *each*, ~172 h per cell in all. Also, the Transformer-AE did not train
   (test MSE ≈ 1.0), a blocker of the grid run.

The author removed them (`evaluation.baselines = ["ann-ae"]`). But "they were slow" is a
sentence, not evidence; a reviewer can ask for the numbers. The **pre-validation** produces
them once, on the folds the paper already sets aside for design decisions.

### What it runs

```
profiles/meeting01-prevalidation.json      grid profile + the three families back, ONE reduced
        |                                  budget for all: 4 x (1 + 2) = 12 evaluations, 2 seeds
        |  00_meeting01_prevalidation_report.py --plan     (grid: 8 x (1 + 5) = 48, 3 seeds)
        v
results/meeting01_prevalidation/
  snn-ae/profile.json          baselines [ann-ae]        snn_architectures = the grid's
  lstm-ae/profile.json         baselines [lstm-ae]       snn_architectures = []
  gru-ae/profile.json          baselines [gru-ae]        snn_architectures = []
  transformer-ae/profile.json  baselines [transformer-ae] snn_architectures = []
        |
        |  00_meeting01_prevalidate_baselines.sh: 4 families x {fsdd, eegmmidb} fold 0
        |  = 8 processes, JOBS at a time, 1 compute thread each
        v
  <family>/<ds>_fold0_process.json   exit code + process wall time (written last, via rename)
  <family>/..._events.jsonl          fold_begin ... fold_end   <- the training-side cost
  <family>/..._model_selection_manifest.json  final_fit: windows, epochs, train_ms, infer_ms
        |
        |  03_ on snn-ae/ (PCA, mean)  ->  00_..._report.py --report
        v
  prevalidation_summary.csv          + paper data/paper_prevalidation.tex (Table "Pre-validation")
                                       + paper data/paper_prevalidation_config.tex (\pre* macros)
```

`ProductionProfiles.PrevalidationDiffersFromTheGridOnlyWhereDeclared` diffs the two profiles
(comments stripped) and fails on any difference outside a declared list (run tag, repeats,
results dir, datasets, baselines, the SNN budget, the three families' GA blocks, the sequence
fields). Without it, an edit to `meeting01-loso.json` not carried over would make the
pre-validation compare something the grid does not run — **silently**.

### Three costs, two sides of training

The author asked for the cost of training and the cost of processing data after training. They
are different numbers and answer different questions:

| Column | Side | Measured or estimated | Answers |
|---|---|---|---|
| Fold (h), ×SNN | training | measured: `fold_begin` → `fold_end` (search, re-scoring, final fit, test) | what it costs to *obtain* a model of this family |
| Train (ms/win.) | training | measured: final fit's `train_ms / (epochs_run × fit_windows)` | what one training step costs, independent of how many epochs early stopping allowed |
| Infer. (ms/win.) | after training | measured: forward pass over the monitor set / its windows | what it costs to *use* the model on one window, on this CPU |
| E (nJ) | after training | estimated: MACs × 4.6 pJ + ACs × 0.9 pJ | the same, under the paper's hardware-independent convention |

**Process time vs fold time — same run, two answers.** The process also loads the dataset,
which is the same for every family. Smoke run (below), eegmmidb fold 0:

```
                 process wall     fold (fold_begin -> fold_end)
SNN-AE           0.0180 h         0.0019 h       <- ~56 s of the process is loading
LSTM-AE          0.0411 h         0.0251 h
ratio            2.3x             13x
```

The first version of the report divided process times: the ratio shrank toward 1 by a constant
nobody would see — **silent**. It reads the events log now, and refuses a log with ≠ 1
`fold_begin` or `fold_end` (two sessions appended to one file). On the real run a minute of
loading is small against hours, but the bias has a known direction and is gone.

**The ANN-AE has no fold of its own.** It is trained inside the SNN-AE's process (it copies
that run's winner), so the SNN-AE's fold time includes it. That enlarges the denominator of
every ×SNN ratio: the ratios err *against* the removal, the safe direction.

### What the paper prints

The two verdict sentences are generated (`_cost_verdict`, `_verdict`), so the text cannot claim
more than the table holds. Each cost clause takes the *smallest* ratio over the three families
and both folds; it says "each … at least r times" only when every one is the costlier, and
names the exception otherwise. Self-test, synthetic numbers:

```
all costlier:  "each of the three families' runs took at least 83 times the SNN-AE's wall time
                on the same fold, each winner took at least 125 times the SNN-AE's time to
                reconstruct a window, and each winner needed at least 145 times ..."
GRU-AE cheaper in energy only:
               "... and the GRU-AE winner on FSDD needed only 0.50 times the SNN-AE's
                arithmetic energy per window"   (the other two clauses still say "at least")
```

Quality: "none of the three reached the test error of PCA on either development fold", or the
families and folds that did, with both numbers.

### Refusals (all loud)

A family left out of the profile, a dataset without a development fold or a development fold
left out (`--plan`); a task without `_process.json` or with exit ≠ 0; an events log without
exactly one fold; a fold of another `results_format`; families run under different resolved
configurations (`_PER_FAMILY_FIELDS` excepted); a missing or duplicated seed; a NaN/inf
metric; a manifest without `final_fit` (binary older than 2026-11-02); LSTM-AE and GRU-AE with
different bounds (the paper gives one range); a profile without `model.lstm_frame_size` or
`model.recurrent_time_steps` (the paper states the sequence S = 256 × 1 / 8 = 32 frames).

### Found by the smoke test: four processes, one file name

`dataset.latex_data_dir` pointed at the paper's `data/`. Every fold process wrote its LaTeX
exports there (`<run_tag>_<ds>_fold<f>_summary.dat`, `_sweep.dat`, `_mse_plot.csv`, … — 9
files), files **nothing reads** (the paper's data come only from `02_`/`04_`/`00_`). In the
pre-validation the four family processes share a run tag, so they wrote the *same* names and
the last to finish overwrote the others: files in the paper's directory that looked like a
fold's results and held one family's — **silent**. `latex_data_dir` is now `""` in both
profiles (`ProductionProfiles.LeaveNoExportsNothingReads`); it is output-only, outside
`config_hash`, so no checkpoint is invalidated. On the cluster this also removes the per-fold
`/home` writes the GridUnesp guide used to list. Since 2026-11-13 the exports themselves are
gone (`write_latex_exports` and the `.dat`/plot-CSV writers), and `validate()` refuses a
non-empty `latex_data_dir`.

### The pipeline without ghosts

Removing a family must remove every trace of it from the paper, or the paper describes a run
that did not happen. `configured_families(config)` (`meeting01_results.py`) is the one place
that says which families ran — `snn-ae` if `snn_architectures` is non-empty, then `ann-ae`,
`lstm-ae`, `gru-ae`, `transformer-ae` in that order, filtered by `baselines`:

| Paper element | Before (fixed list) | Now |
|---|---|---|
| Overview table rows | 7 rows, a removed family as a row of "--" | Mean, PCA + configured families |
| Pareto CSV / figure series / legend | 5 series, PCA read as row 5 | `paper_loso_pareto_series.tex`: `\paretoAllSeries`, `\paretoAllLegend`, `\paretoPcaRow` |
| `\cfgFrame`, `\cfgSeqLen`, `\cfgRnn*`, `\cfgTf*` | always written | only if a family that reads them ran: a sentence still using one is an *undefined control sequence* — loud |
| Holm family | "six references" typed in the text | `\cfgHolmRefs` = configured families − SNN-AE + PCA + mean ("three") |
| Significance / sensitivity columns | fixed list | references from the configuration; `04_` refuses rows ≠ configuration |
| `recurrent_selection` / `transformer_selection` tables | — | written only when that family has rows (was already so) |

The Holm count was the silent one: with three families gone, "Holm-corrected across the six
references" would have described a stronger correction than the one computed.

### Smoke test (2026-11-02, not evidence)

Smoke profile = the pre-validation with 80/20/30 windows, 2 epochs, population 2 × 1
generation. All 8 processes exit 0 (fsdd 7–53 s, eegmmidb 65–148 s, loading included), `03_`
and the report run, the table compiles in the paper (worst-case synthetic widths too, with
`\scriptsize`). Its numbers mean nothing for the paper (2 epochs: every family near the mean
predictor).

### Running it

```bash
cd software/nn
EXPERIMENT_CONFIRMED=1 ./scripts/pipeline/meeting01/00_meeting01_prevalidate_baselines.sh
#   JOBS=N (default 4)   RESUME=1 (keeps tasks whose _process.json says exit 0)
#   SKIP_BUILD=1   PREVALIDATION_PROFILE / PREVALIDATION_DIR / PAPER_DATA (smoke tests)
```

Hours to days (the three sequence families dominate it — that is what it measures); the
`expensive-experiment-guard` hook and the script's own gate both require the confirmation.
On GridUnesp: `00_meeting01_prevalidate_gridunesp.sbatch`, one 16-CPU job on one node, then 03_
and the report locally — see [GridUnesp § The baseline pre-validation on the grid](../Guides/GridUnesp-Deployment.md#the-baseline-pre-validation-on-the-grid-2026-11-02).
Under `RESUME=1` an unfinished task starts over (its fold time must be one interval).

## Stopping rule and memory-aware energy (results_format 7, 2026-11-03)

Two changes, both made after the pre-validation job 5314513 (2026-11-02/03, 8/8 tasks ok),
both on the author's decision of 2026-11-03 ("the more rigorous option"; "the paper must
prioritise the options that spend less energy, and the energy must be well-founded enough not
to be rejected in review").

### The problem: patience stopped networks that had not started

Every window is z-scored on its own statistics, so the cheapest thing a network can output is
the mean window, and its MSE is about 1.0. Every family starts there and sits there for a
while -- a **plateau** -- before it starts reconstructing. Plain patience (stop after 5 epochs
without a new best) cannot tell "sitting on the plateau" from "finished learning":

```
monitor MSE, one LSTM-AE search run on EEG (job 5314513, shape of the 8 that stopped)

1.00 | ■ ■ ■ ■ ■ ■ ■ ■ ■ ■            <- plateau: the mean predictor's error
     |                     ✗ stopped (5 epochs without a new best)
0.58 |                                   ... where the runs that left the plateau got to
      1 2 3 4 5 6 7 8 9 10 11 12 epoch
```

Measured in job 5314513's events logs: **8 of 11** LSTM-AE search evaluations on EEG stopped at
epochs 8-16 with validation MSE 0.98-1.00, while the ones that left the plateau reached 0.58;
**3 of 8** final refits of the recurrent families returned the mean predictor. The failure is
**silent**: the run ends normally and its MSE (≈ 1.0) is a valid-looking number, which the
pre-validation table then reports as "this family cannot learn".

### The rule (`EarlyStoppingCallback` `arm_below` + `BestWeightsCallback`)

```
monitor MSE
 L0 = 1.00 | ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■                   12 epochs on the plateau: NOT counted
arm_below  |- - - - - - - - - - - - - - - - - - -    (1 - s)·L0, s = 0.10  ->  0.90
     0.80  |                         ■ <- armed (epoch 13)
     0.75  |                              ■ ■ ■ ■ ■  1..5 epochs without a new best -> stop at 19
     0.70  |                            ■ <- best (epoch 14): these weights are kept
             1 . . . . . . . . . .  12 13 14 15 .. 19
```

That exact sequence is `EarlyStoppingCallback.PlateauEpochsDoNotCountUntilArmed`
(`src/core/training/tests/trainer_gtest.cpp`): armed at 13, stopped at 19.

| Rule | Question it answers | The run above |
|---|---|---|
| plain patience 5 | has the loss stopped improving? | stops at epoch 6, on the plateau; reports the mean predictor |
| patience armed below $(1-s)L_0$ | has it stopped improving **since it started learning**? | trains on, arms at 13, stops at 19 |
| never armed | -- | trains all `training.epochs` (30); the result is honestly "did not learn in 30 epochs" |
| best-weight restore | **which** epoch's network is evaluated? | epoch 14 (0.70), not the last one (0.75) |

**$L_0$, the mean predictor's loss**, is computed per training from that training's own data
(`input_independent_monitor_loss`, `Meeting01Stopping.hpp`): the elementwise mean of the fit
windows' targets (padded positions masked), scored on the monitor windows exactly as the
Trainer scores validation (chunked masked MSE, chunks weighted by size). It is **not** the
constant 1.0: on FSDD the plateau sits at ≈ 0.962, so a constant would arm late there.
Recorded per training in the events log (`config_begin`: `trivial_val_loss`, `arm_below`,
`early_stop_min_skill`; `train_end`: `armed_epoch`, null when never armed). Smoke
(2026-11-03, 2-epoch tiny profile): $L_0$ = 1.008, `arm_below` = 0.907, 7 of 99 trainings armed.

**Why s = 0.10** (`training.early_stop_min_skill`, required, in [0, 1)).

The threshold has one job: a run sitting on the plateau must not arm, or patience stops it and the
mean predictor enters the results as a trained model. So s must sit above what plateau noise
reaches. The first value came from format-7 runs (deepest excursion 0.066), whose FSDD plateau
was shaped by the WAV header, so it was measured again on the corrected windows
(`06_meeting01_stopping_calibration.py`, the pre-validation profile cut to 4 random genomes per
family, `results/meeting01_s_calibration/`): 84 trainings of the five families, fold 0 of FSDD and
EEGMMIDB, monitor losses only.

| dataset | trainings | plateau | collapsed | learned | deepest plateau excursion | lowest learned peak | learned below 0.10 |
|---|---|---|---|---|---|---|---|
| EEGMMIDB | 42 | 16 | 0 | 26 | 0.0505 (GRU-AE) | 0.1004 (GRU-AE) | 0 |
| FSDD | 42 | 13 | 1 | 28 | 0.0487 (Transformer-AE) | 0.0519 (GRU-AE) | 14 |

No plateau run passed 0.0505, so 0.10 is about twice what noise reaches. EEGMMIDB shows a clean
gap around it. FSDD does not: 14 runs of LSTM/GRU/Transformer-AE learned a little (peaks 0.052 to
0.095) and never armed.

The rule fixed before the run (`choose`) refused 0.10 because of those 14: s must not exceed the
lowest learned peak. That condition treats a run that cannot arm as a harmed run, so it was
measured. Replaying each recorded curve through `EarlyStoppingCallback`'s rule (`replay`; exact for
a lower s, since arming sooner only cuts a curve earlier):

| s | epochs, of 2349 | runs stopping sooner | runs with a worse best monitor loss | SNN-AE and ANN-AE runs changed |
|---|---|---|---|---|
| 0.08 | 2345 | 2 | 0 | 0 |
| 0.06 | 2340 | 3 | 1 | 0 |
| 0.05 | 2336 | 4 | 2 | 0 |

All 14 ended within 0.01 of their peak, so patience had almost nothing to cut. **Decision (author,
2026-11-05): keep 0.10**, overriding the automatic refusal, which remains in the script as its
output. A lower s would save 0.6% of the epochs at best, and leave the grid's two families
unchanged.

**"Armed" does not mean "learned", silently.** On FSDD a run can reach 0.09 without arming, so a
report that counts armed runs as "left the plateau" (T1's verdict, the pre-validation) undercounts
the sequence models there. Read their monitor curves, or their test error, instead.

References: patience criteria [82]; the best-parameters meta-algorithm, Alg. 7.1 of [83].

### The problem: the energy counted arithmetic only

Up to format 6 the energy was `arith_energy_nj` = 4.6 pJ × MACs + 0.9 pJ × ACs. A spike turns
a 4.6 pJ MAC into a 0.9 pJ add, so the SNN wins whenever its spikes are sparse. But in the same
Horowitz table [77] **fetching** the operand costs more than using it: one access to a 32 KB
SRAM is 20 pJ, 22 times the add. And an SNN has memory traffic an ANN does not: it reads and
writes every neuron's membrane potential at every one of its T steps. The same windows, the two
estimates (local smoke of 2026-11-03, 2 epochs, tiny caps -- plumbing, **not evidence**):

| FSDD, smoke | arithmetic only | memory-aware `energy_nj` | memory share |
|---|---|---|---|
| SNN-AE | 283 nJ | 7000 nJ | 96 % |
| ANN-AE | 292 nJ | 1852 nJ | 84 % |
| SNN-AE ÷ ANN-AE | **0.97 (SNN cheaper)** | **3.8 (SNN dearer)** | |

Same counts, opposite conclusion: that is why an arithmetic-only SNN energy claim is what
reviewers reject [80, 81], and why the paper's number now counts memory.

### The model (`Meeting01Energy.hpp/.cpp`)

Lemaire et al. 2022 [79], Eq. 18, applied unchanged to every family:
$E = E_\text{ops} + E_\text{addr} + E_\text{mem}$. Per linear layer $n_{in} \to n_{out}$
over $R$ rows ($R = T$ steps for the SNN-AE, 1 for the ANN-AE, $S$ positions for the sequence
models), $\theta$ input spikes:

| Term | analog input | spike input |
|---|---|---|
| fp32 MAC | $R\,n_{in}n_{out}$ | -- |
| fp32 add (bias; synapse) | $R\,n_{out}$ | $(\theta+R)\,n_{out}$ |
| int32 address add | $R(n_{in}+n_{out})$ | $\theta\,n_{out}$ |
| read input | $R\,n_{in}$ | $\theta$ |
| read weight + bias | $R(n_{in}+1)\,n_{out}$ | $(\theta+R)\,n_{out}$ |
| read, write potential | -- | $(\theta+R)\,n_{out}$ each |
| write output | $R\,n_{out}$ (none if an LIF follows) | -- (the LIF writes one event per spike) |

LIF per (neuron, step): leak MAC, threshold add (ours, see below), and after an analog-input
layer a potential read + write; per spike: reset add, one event write.
**Prices**, Horowitz ISSCC 2014 Fig. 1.1.9, 45 nm 0.9 V, read off the figure [77]: fp32 add
0.9, mul 3.7, int32 add 0.1, int32 mul 3.1 pJ; one 64-bit SRAM access 10 / 20 / 100 pJ at
8 KB / 32 KB / 1 MB. Each layer's memories (weights, potentials, input/output buffers) are
priced at their own size on the straight lines through those points; one access = one 32-bit
word at the 64-bit price; above 2 MB of weights with their biases (2 101 248 bytes, `kMaxSramBytes`) the code throws (that is
DRAM, 1.3-2.6 nJ, not modelled). The limit was 2 MB flat until 2026-12-27: the 1024-sample window test may draw a layer of 512
units, 2 to 4 KB over it, and one such network stopped its task. `validate()` now refuses at the start a search whose widest
network has no price. Nothing priced before was above 2 MB, so no earlier number changes.

**Choices the paper leaves to us, each against the claim it could flatter:** below 8 KB =
10 pJ (overprices the SNN's small potential memories); LIF threshold test = 1 add per
(neuron, step) (Lemaire do not count it); spike encoder charged to the SNN-AE (Poisson: LCG
draw + compare per value and step; latency: one spike time per value + an int compare per
value and step); nonlinearities ReLU = 1 add, leaky ReLU / tanh / sigmoid / exp = add +
multiply (below a real exp: favours the sequence baselines); window not re-read from DRAM by
anyone. **Sensitivity** (`total_nj_at`): the same counts with every access at one SRAM size,
and arithmetic alone.

**Cited for what they say, checked 2026-11-03:** Lemaire et al. [79] find their SNNs 6-8×
more efficient than FNNs (memory counted) -- they are the model, not evidence against SNNs;
Dampfhoffer et al. [80]: SNNs match efficient ANN accelerators only at 0.15-1.38 spikes per
synapse per inference; Yan et al. [81]: an advantage needs strict limits on T and sparsity.

### Where it lands

* CSV columns (`write_rows_csv`, after `acs`): `energy_nj, energy_ops_nj, energy_mem_nj,
  mem_accesses, energy_nj_sram8k, energy_nj_sram32k, energy_nj_sram1m`; NaN for a model kind
  not priced, which both readers refuse ("did not price"), never "diverged".
* `00_` report: the table's $E$ is `energy_nj`; `\preCostVerdict` gains a clause saying whether
  each removed-family-vs-SNN-AE energy ordering survives all four repricings, naming the first
  that turns one around.
* `02_`: `paper_loso_energy.tex` (per dataset × family: $E$, memory share, the three
  one-size repricings, arithmetic only, then SNN-AE ÷ each other family per column) and
  `paper_loso_energy_verdict.tex` (`\energyVerdict`, same robustness logic); `\cfgMinSkill`.
* Paper: Sec. "Energy" (model, prices, choices, sensitivity, Table I counts), Sec. "Training"
  (the stopping rule), "Energy first" in Experimental Setup: where the recording-level test does
  not separate two models, the lower-$E$ one is recommended; otherwise the error-vs-energy
  trade-off is reported. **Selection inside the GA is unchanged** (min validation MSE on the
  front; the author's choice, 2026-11-03).

## A repeated input is computed once (results_format 8, 2026-11-03)

### The problem: the direct code pays for the same layer T times

With direct coding the SNN-AE gets the **same** analog window at every one of its T steps. The
code runs the first `Linear` T times, on T identical rows, so format 7 priced it T times. An
accelerator, which is what the energy model assumes (on-chip SRAM, Lemaire et al. [79]), would
compute that current once and feed the stored value to the LIF at every step. The format-7 count
therefore charged the SNN-AE for work no sensible hardware does.

FSDD fold 0, seed 42, job 5315335 winner: direct, T = 28, first layer 256 → 59, recomputed after
the job from its counts (`questionsAndTasks.md`, T2; the script reproduced the binary's
`energy_nj` on the four ANN-AE rows to < 1e-3 nJ):

| $E$ per window | as executed (format 7) | first layer once (format 8) | ANN-AE | SNN ÷ ANN |
|---|---|---|---|---|
| memory-aware (the paper's) | 12 321 nJ | **1 304 nJ** | 854 nJ | 14.4× → **1.53×** |
| arithmetic only | 2 038 nJ | 162 nJ | 148 nJ | 13.8× → 1.10× |

The ANN-AE is still cheaper, and still more accurate, under every pricing. But the magnitude of
the gap was mostly this accounting choice, not the network.

### The rule

```
direct + dense / conv1d             every other SNN-AE input (poisson, latency, recurrent)
x ─ [transform once] ─ Linear once ─┐       x_t (differs per step) ─ Linear ─ LIF   × T
                                    ├─ write I once (n_out words)
              LIF  ×T  ← read I ────┘  (T · n_out reads)
```

* Which inputs count once: `snn_input_repeats_every_step(encoding, architecture)` (=
  `direct` and `dense` or `conv1d`). `recurrent` is excluded because its input transform is
  itself an LIF, whose output differs per step. Poisson and latency are excluded because their
  input differs per step.
* Counted once per window: the conv1d smoothing (priced with time_steps = 1) and the first
  `Linear` (MACs, input and weight reads, bias). Added: `n_out` writes of the stored current and
  `T · n_out` reads of it by the LIF.
* `count_snn_ops(..., repeated_steps)` and `snn_ae_energy(..., repeated_steps)` check the
  claim instead of assuming it. With `repeated_steps > 1` the input must be analog and its rows
  divisible by T, and the network must start with `Linear` followed by `LifBPTT`. Anything else
  throws (`std::logic_error`), so a new layer order cannot be silently priced as "once".
  Tests: `RepeatedInput.*` in `parameter_count_gtest.cpp`.

### The check: `energy_nj_as_executed`

The format-7 count, with the first layer recomputed at every step as the code runs it, is still
written, as a new CSV column (`energy_nj_as_executed`) and a config_end event field. It joins
`ENERGY_CHECKS` (`meeting01_results.py`): every generated energy claim must hold under the one-size
SRAM repricings, arithmetic alone, **and** as executed (`ENERGY_CHECKS_HOLD`), and the energy
table gains an "As exec." column.

| | `energy_nj` (format 8, the paper's) | `energy_nj_as_executed` (check) |
|---|---|---|
| Direct-coded SNN-AE, dense/conv1d | first layer once + stored-current traffic | first layer T times |
| Every other model and input | identical | identical |
| Favours | the SNN-AE (the claim it could flatter is "SNN-AE costs more") | — |

**GA cost objective (results_format 9, 2026-11-04):** `estimate_snn_macs(..., first_layer_steps)`
counts the repeated first layer once too (`first_layer_steps = 1` when
`snn_input_repeats_every_step`), so the search ranks a direct genome by the same rule as its
`energy_nj`. Format 8 still charged it T times there. It shapes the Pareto front and breaks ties
(the winner is the front's lowest validation MSE), so the search changes.

### Events: one context, one training

**Bug found in job 5315335 (silent):** in `events.jsonl`, every GA evaluation after run 1's
final retraining carried that final's `config_id` and role, because the pending context was read
and never cleared. Now `ExperimentEvents::take_pending_context()` moves the context out (one
context, one training). The GA fitness functions set `ga_eval_context(...)`
(`"<model>_ga_<genome key>_seed<s>"`, role `ga_eval`) before each evaluation. A
`Meeting01EventCallback` constructed with no context while the sink is open throws
(`EventSink.ATrainingWithoutAContextThrowsWhileTheSinkIsOpen`). The failure is now loud.

### T1: does the Transformer-AE fail because of post-norm without warm-up?

In job 5315335 the Transformer-AE never armed in 55 trainings. Xiong et al. [84] give an
alternative explanation: post-norm at a fixed Adam rate needs warm-up. T1 tests that explanation
locally (CPU, xtensor). Arms and criterion were fixed before the run (`questionsAndTasks.md`):

| Arm | Block | Rate | Switch |
|---|---|---|---|
| A (control) | post-norm | Adam 1e-3 constant | — |
| B | post-norm | linear warm-up over 4000 steps (≈ 4 epochs), then 1e-3 | `training.lr_warmup_steps: 4000` |
| C | pre-norm + final LayerNorm per stack | Adam 1e-3 constant | `model.transformer_norm_first: true` |

* Configurations: the two FSDD fold-0 winners of the job, c1 = (d_model 27, d_ff 135, 1 head,
  1 layer), c2 = (24, 101, 4 heads, 3 layers). Seeds: 42 and 43.
* Each run is the job's transformer-ae profile with the GA pinned to one genome (population 1,
  generations 0, winner_seeds 1: one search training, then the final fit) and one arm switch.
* Run by `scripts/pipeline/meeting01/05_meeting01_t1_transformer.sh` (`EXPERIMENT_CONFIRMED=1`),
  which generates the profiles from `meeting01-prevalidation.json` (`05_..._transformer.py
  --profiles`, winners in its `WINNERS`), runs the 12 processes and writes
  `results/meeting01_t1/t1_summary.csv` and the paper's `data/paper_t1.tex` (`\tOneVerdict`).
  Since 2026-11-04 it covers EEGMMIDB fold 0 too (winners (96, 135, 8 heads, 1 layer) and
  (79, 105, 1 head, 1 layer)).
* Success: the run arms (validation ≤ 0.90 · L0) **and** its test MSE is clearly below L0.

**Result of record (2026-11-04, results_format 9, seeds fixed, 48 trainings).** The test MSE is the
mean of the 4 final fits per arm. "Armed" counts all 8 trainings (GA evaluations and final fits).

| | A control | B warm-up | C pre-norm | mean predictor |
|---|---|---|---|---|
| FSDD armed | 0 / 8 | 1 / 8 | 1 / 8 | |
| FSDD test MSE | 0.935 | 0.916 | 0.931 | 0.996 |
| EEGMMIDB armed | 1 / 8 (a GA evaluation) | 0 / 8 | 1 / 8 | |
| EEGMMIDB test MSE | 0.992 | 0.993 | 0.921 | 1.001 |

* Leaving the plateau is rare and random in every arm, the control included: 1, 1 and 2 of 16.
* The best single fits (0.867 FSDD warm-up, 0.792 EEG pre-norm) are still above the GRU-AE
  (0.857 / 0.688 in job 5315335) and far above the ANN-AE (0.661 / 0.291).
* Neither switch explains the plateau, and the removal stands. The paper cites Xiong et al.
  [84] and states these numbers through `\tOneVerdict` (`data/paper_t1.tex`).
* The first run below said warm-up armed both c1 finals. Those two shared one initialisation; with
  distinct initialisations it was 1 of 4.

**First result (2026-11-04, results_format 8, FSDD only, before the seed fix; its files were
deleted, the numbers are kept here and in `questionsAndTasks.md`).** L0 = 1.001 on validation and 0.996 on test.
"Windows" is the share of the 1500 test windows whose error is at least 10% below the mean
predictor's.

| Config | Arm | Armed (of 3) | Test MSE s42 / s43 | Windows |
|---|---|---|---|---|
| c1 | A | 0 | 0.931 / 0.931 | 8% |
| c1 | **B warm-up** | **2** (both finals; the GA evaluation did not arm) | **0.900 / 0.901** | 18–22% |
| c1 | C pre-norm | 0 | 0.932 / 0.946 | 8% |
| c2 | A / B / C | 0 / 0 / 0 | 0.931–0.941 | 8% |

For reference, the same fold in job 5315335: GRU-AE 0.857, SNN-AE 0.713, ANN-AE 0.661, PCA 0.649.

* Pre-norm changes nothing.
* Warm-up lets only the shallow config off the plateau, and only just: its best epochs were 29
  and 30, so it was still descending at the 30-epoch cap. It does nothing for the 3-block config,
  which is the opposite of what Xiong et al. predict, since deep post-norm should need warm-up
  most. "Post-norm without warm-up" does not explain the plateau.
* No arm comes near the other families.
* The a-priori criterion said "clearly below L0" without a number. c1-B is 9.6% below L0,
  exactly the arming margin, so the criterion was not decidable as written (a design flaw).
* Control A reproduces the job's plateau (no arming, about 8% of windows), not its exact numbers:
  c2 s43 gives 0.9313 against 0.9316 in the job, c1 s42 gives 0.9309 against 0.9135. The likely
  cause, unverified, is a different machine and BLAS.
* **Caveat:** the three trainings per arm share one initialisation. See the seed finding below.

**Seed finding (silent; found by T1).** For LSTM-AE, GRU-AE and Transformer-AE, the run seed
changes neither the initialisation nor the window order. Their weights are initialised from
constants in the model code, and `train_ae` never sets `TrainerConfig::sampler_shuffle_seed`
(default 42), so the same genome trained under two seeds in a GA search gives identical numbers.
The seed changes only the GA's genome sampling and the final fit's recording-disjoint monitor
carve. SNN-AE and ANN-AE do get the seed in their initialisation (`initializer_seed`,
`proto.seed`). No meeting01 path seeds the shuffle, so every family sees one window order across
all seeds. **Fixed in results_format 9 (2026-11-04):** `LSTMAutoencoderConfig` / `GRUAutoencoderConfig` /
`TransformerAutoencoderConfig::init_seed` (unset = the old fixed weights, byte for byte), set from
the run seed by `to_lstm_cfg` / `to_gru_cfg` / `to_transformer_cfg`, whose seed argument is
required; `train_ae` and the SNN path set `TrainerConfig::sampler_shuffle_seed = seed`. Per-tensor
seeds come from `nn::utility::derive_seed(seed, stream)` (`include/utility/SeedDerivation.hpp`,
`std::seed_seq`), not `seed + offset`, under which run 42's second tensor would be run 43's first.
Tests: `*AutoencoderInitSeed.*`, `SeedDerivation.*`, `Meeting01SeedReach.*` (the same genome
trained under two seeds now differs, and the window order alone changes the result).

Both switches default to off, and off reproduces the old behaviour byte for byte. The two
fields are in `resolved_config_json`, so the config hash changes, which is why a format-7 GA
cache is not reused.

## Theoretical Background

### Sequence-to-Sequence Learning

LSTM autoencoders compress variable-length sequences into fixed-size latent vectors: 

1. **Encoder LSTM**: Processes input sequence, produces final hidden state
2. **Latent Space**: Fixed-dimensional representation of entire sequence
3. **Decoder LSTM**: Reconstructs sequence from latent state

### SNN Surrogate Gradients

Spiking Neural Networks use surrogate gradient methods to approximate the non-differentiable spike function [1]:

$$\frac{\partial S}{\partial V} \approx \frac{\partial \sigma}{\partial V}$$

where $\sigma$ is a smooth approximation (e.g., fast sigmoid).

### Comparative Framework

The experiment compares:
- **LSTM Autoencoder**: Standard recurrent autoencoder with BPTT
- **SNN Autoencoder**: Layer-based spiking autoencoder with Leaky Integrate-and-Fire neurons

#### Latent Space and Compression

The latent space dimensionality is now defined explicitly within the `encoder_layer_spec` and `decoder_layer_spec`. For example, specifying the last encoder layer as `linear:32:identity` explicitly sets the latent size to 32.

Forcing a small latent dimensionality prevents the model from simply copying the input to the output, requiring it to learn the most critical features of the data. In this comparative study, both models are assigned the same latent dimensionality to ensure a fair comparison of their compression efficiency and reconstruction accuracy.

## Implementation

### Comparative Configuration

Config is loaded from a JSON profile. Top-level sections:

```jsonc
{
  "experiment": { "run_tag", "seed", "repeats", "seed_deterministic", "check_determinism" },
  "dataset":    { "dataset_root", "results_dir", "window_size",
                  "max_loaded_train_samples", "max_validation_samples",
                  "latex_data_dir", "save_models" },
  "training":   { "epochs", "early_stop_patience", "learning_rate",
                  "samples_per_batch", "batches_per_epoch",
                  "beta1", "beta2", "epsilon", "max_reconstruct_mean_deviation" },
  "model":      { "loss_function", "latent_dim", "lstm_hidden_size",
                  "lstm_frame_size",
                  "encoder_layer_spec", "decoder_layer_spec" },
  "evaluation": { "datasets", "encodings", "baselines", "snn_architectures",
                  "ga": { "population_size", "generations",
                          "min_layers", "max_layers", "min_width", "max_width",
                          "voltage_threshold_min", "voltage_threshold_max",
                          "alpha_min", "alpha_max",
                          "crossover_prob", "mutation_prob", "tournament_k" } }
}
```

`evaluation.ga` is the NSGA-II search's bounds and budget — see
[NSGA-II Architecture Search](#nsga-ii-architecture-search-added-2026-09-22-grid-removed-2026-09-22)
below. It is only consulted when `snn_architectures` is non-empty; omitting it falls
back to `Meeting01Config::Ga`'s struct defaults (population=10, generations=8), but
every SNN-bearing profile shipped in `profiles/` declares it explicitly.

Only listed keys are parsed. All other JSON keys (including `_`-prefixed doc strings) are silently ignored.

Parsed by: `src/experiments/meeting01/lib/include/Meeting01Config.hpp` (`from_nested_json`).

#### `model.lstm_frame_size` (default 8)

> **Updated 2026-10-07.** Read this subsection with the history in mind: the sequence length
> has been `time_steps × window_size / lstm_frame_size` (512 in production) since 2026-09-22,
> because encoding happens on the `(time_steps, window_size)` layout and not on the flat
> window; and `to_lstm_frames()` cut a strided gather until 2026-10-07, when it became a plain
> row-major reshape (consecutive frames). See
> [Frames of the sequence models](#frames-of-the-sequence-models-gathered-until-2026-10-07-consecutive-now).

Values fed to the sequence models per timestep. The input is the encoded `(T, M)` window, so
the sequence length is `S = T · M / lstm_frame_size`: with the production `time_steps = 16`,
`window_size = 256` the default gives $S = 512$, $D = 8$. (The July-2026 numbers further down
are for the layout of that date, the window alone: $S = 32$.)

Before 2026-07-18 this was hard-coded to `input_size = 1`, i.e. the window was
consumed one scalar per timestep ($S = 256$, $D = 1$). Because the dominant cost
per step is the recurrent term $h \cdot U^\top$ — independent of $D$ — that made
the LSTM roughly 8× more expensive than necessary. Both stacks, `H = 64`, `L = 2`, `Z = 32`:

| | frame=1 | frame=8 |
|---|---|---|
| sequential steps | 256 | 32 |
| MACs (encoder + decoder, [corrected 2026-10-07](#the-lstmgru-operation-count-covered-half-the-network-found--fixed-2026-10-07)) | 29 446 144 | 3 756 032 |
| CPU LSTM train (6 samples, 2 epochs) | 3 711 ms | 478 ms |

The table used to read 8 523 840 / 1 184 256 — one stack of the two, ratio 7.2×. The corrected
ratio is 7.8×, next to the measured 3 711 / 478 = 7.8×; that agreement is a sanity check, not a
validation, because wall-clock time contains work that is not a MAC.

Constraints and caveats:

- Must divide `window_size`, enforced by `Meeting01Config::validate()` — so a frame never
  straddles two simulation steps — and again by `to_lstm_frames()` itself.
- Encoding is applied to the window **first** and yields the `(T, M)` array; framing then
  cuts that array into frames in row-major order (neighbouring samples of one step).
- Evaluation compares reconstruction in framed space. MSE/MAE/$R^2$ are
  elementwise, so framing both sides leaves them unchanged.
- **This changes the LSTM-AE architecture and therefore the paper's LSTM
  results.** No setting reproduces pre-2026-07-18 numbers any more: with the `(T, M)` input,
  `lstm_frame_size: 1` gives $S = T \cdot M = 4096$ steps, not 256. It is
  arguably a fairer baseline, since the SNN-AE sees the whole window at once via
  `linear:64` while the old LSTM saw one scalar per step.

Implemented by `to_lstm_frames()` in `src/experiments/meeting01/lib/src/Meeting01Encoding.cpp`.
The claim that used to stand here — a plain reshape would give a polyphase split, which the
function avoids — was backwards: storage is row-major, so the plain reshape is the consecutive
one, and the function's old reshape-then-transpose was the strided gather. Since 2026-10-07 the
function is the plain reshape. See
[Frames of the sequence models](#frames-of-the-sequence-models-gathered-until-2026-10-07-consecutive-now).

### Data Loading Limits

**Superseded — this describes `build_legacy_split`, deleted 2026-09-23 along with the
`article-*.json` profiles that relied on it.** It pooled every loaded window across every
speaker/recording, shuffled the pool (seeded by `experiment.seed`), then sliced train/val
from the shuffled pool with zero group-disjointness — the leakage defect described in the
banner above. `build_split` now unconditionally calls `build_loso_split`
(`Meeting01Dataset.cpp`), which partitions by speaker/recording group per `dataset.cv_fold`;
see [Reviewer-driven revision](#reviewer-driven-revision-meeting01-losojson) for the current
split mechanics. `max_loaded_train_samples`/`max_validation_samples` are still required at
JSON-parse time but are no longer consulted by the split; the active caps are
`loso_max_{train,val,test}_windows`.

### Training Stability and Reproducibility

Because neural network performance can vary based on random weight initialization, the experiment uses a `repeats` parameter to ensure statistical reliability:

1. **Statistical Reliability**: By training each configuration multiple times (e.g., `repeats = 3`), the experiment allows for the calculation of averages and standard deviations, ensuring that results are not due to "lucky" random seeds.
2. **Determinism Verification**: When `seed_deterministic` is enabled, every repeat uses the same seed. The `check_determinism` flag then verifies that the results are identical across all repeats, which is critical for scientific reproducibility.
3. **Stability Analysis**: When `seed_deterministic` is disabled, each repeat uses a unique seed. This reveals how robust the model is to different initializations.

### Profile Configurations

**Superseded — the four `article-*.json` profiles this table listed were deleted
2026-09-23.** `meeting01-loso.json` (nested leave-one-group-out, all 4 datasets, all 4
model families searched by GA) is now the only production profile; see
[Multi-family architecture search](#multi-family-architecture-search-added-2026-09-22-same-day-later-scope-change)
for its shape and `_total_runs_breakdown` field for its actual run/ETA counts.

Profile validation test: `profile_audit_gtest`. Run after every profile edit.

### Dataset Support

**FSDD (Free Spoken Digit Dataset)**:
- Location: `/home/ensismoebius/Documentos/academico/UNESP/doutorado/databases/fsdDataset`
- Format: `.wav` audio files (16-bit PCM, mono, 8kHz)
- Organization: `{digit}_{speaker}_{index}.wav`
- Samples: ~3,000 recordings (50 digits × 6 speakers)

### WAV Loading

`to_window_tensor` (windowing/z-score on an already-loaded signal) was deleted
2026-09-23 along with `build_legacy_split`, its only caller; windowing/normalization for
the current LOSO split lives in `build_loso_split` (`Meeting01Dataset.cpp`) instead. The
WAV file reading itself is unaffected — still delegated to the shared FSDD loader:

```cpp
// File: src/core/data_loaders/10.5281/zenodo.1342401/loaders/FsddLoader.cpp
#include "wave/Wav.hpp"

Wav wav;
wav.read(wav_path.string());
const auto& raw = wav.get_data();  // std::vector<double>
if (raw.empty())
    throw std::runtime_error("Empty WAV file: " + wav_path.string());

nn::Tensor signal(static_cast<nn::Index>(raw.size()), 1);
for (std::size_t i = 0; i < raw.size(); ++i)
    signal.at(static_cast<nn::Index>(i), 0) = static_cast<float>(raw[i]);
```

### Progress Tracking

Real-time progress bars during training using `nn::utility::printProgress`:

```cpp
// Inside Meeting01Training.cpp
printProgress(train_samples.size(),
    1,
    train_samples.size() * cfg.epochs,
    epoch * train_samples.size() + train_samples.size(),
    epoch * train_samples.size() + train_samples.size(),
    false,
    run_id,
    total_runs,
    epoch + 1,
    cfg.epochs,
    train_samples.size(),
    train_samples.size(),
    static_cast<double>(val_mse),
    std::span<nn::Tensor*>{},
    "LSTM");
```

Output (multiline ANSI):
```
LSTM Fold:  [===================>                  ]  50%
Epoch: [===================>                  ]  50% (50/100)
Batch: [========================================] 100% (500/500b, 500/500s)  loss: 1.219896
```

### Reconstruction Metrics

The experiment is a **pure reconstruction study**. FSDD carries no anomaly labels, so F1/precision/recall are not computed. Reported metrics:

| Metric | Formula | Notes |
|--------|---------|-------|
| MSE | $\frac{1}{N}\sum(x-\hat x)^2$ | Primary quality metric |
| MAE | $\frac{1}{N}\sum|x-\hat x|$ | Robust alternative |
| $R^2$ | $1 - \text{SS\_res}/\text{SS\_tot}$ | Coefficient of determination |
| `spike_rate` | spikes / (neuron, step) pairs of the hidden LIF layers, over the evaluated windows | SNN only; NaN (not applicable) for the non-spiking families. Until results_format 4 it was the fraction of *output* values > 0 |
| `macs` | dense multiply-accumulates per window | SNN: counted from its forward passes (`count_snn_ops`), a direct-coded first layer once since format 8; others: analytic `estimate_*_macs` |
| `acs` | spike-driven accumulates per window (a binary input × each output) | SNN only; 0 for the others (a true count) |
| `arith_energy_nj` | $4.6\,\text{pJ}\cdot\text{macs} + 0.9\,\text{pJ}\cdot\text{acs}$ | Arithmetic-only estimate, 45 nm fp32 [77, 78]; memory traffic, which dominates real energy, is not in it. Replaces `energy` ($r \cdot N + 10 \cdot$ MACs, unitless). Since format 7 a **check** of `energy_nj`, not the paper's number |
| `energy_nj` | $E_\text{ops} + E_\text{addr} + E_\text{mem}$ per window [79, 77] | **The paper's energy** (format 7): operations, address adds and memory accesses, each local SRAM priced at its own size — [section](#stopping-rule-and-memory-aware-energy-results_format-7-2026-11-03) |
| `energy_ops_nj`, `energy_mem_nj` | the two parts of `energy_nj` (ops + address adds; memory) | `energy_ops_nj + energy_mem_nj = energy_nj` |
| `mem_accesses` | 32-bit SRAM accesses per window | the count `energy_mem_nj` prices |
| `energy_nj_sram8k` / `_sram32k` / `_sram1m` | the same counts with every access priced at one SRAM size | sensitivity: a claim must survive all three, `arith_energy_nj` and `energy_nj_as_executed` |
| `energy_nj_as_executed` | `energy_nj` with a direct-coded input's first layer recomputed at every step, as the code runs it | format 8 check; equals `energy_nj` for every other model and input — [section](#a-repeated-input-is-computed-once-results_format-8-2026-11-03) |

`max_reconstruct_mean_deviation` remains in the config but is only used as a per-sample pass/fail threshold for logging — it does not affect the reported metrics.

### Layer Specification Manual

The architecture of the autoencoder is defined using a domain-specific language (DSL) in the `encoder_layer_spec` and `decoder_layer_spec` lists. Each string in the list represents a layer or a block of layers.

#### 1. Linear Layers
The most common layer used in Experiment04.
- **Format**: `linear:<width>[:<activation>]`
- **Width**: Can be a numeric value (e.g., `32`) or a special token:
    - `hidden`: Resolves to the base hidden size.
    - `latent`: Resolves to the bottleneck dimensionality.
    - `output`: Resolves to the input signal window size.
    - `branch_hidden` / `fusion_hidden`: Resolves to the specific branch/fusion sizes.
- **Activation**: Optional.
    - **ANN Mode**: `relu`, `leaky_relu`, `identity`.
    - **SNN Mode**: `leaky` (LIF), `leaky_integrator`, `identity`.
- **Example**: `linear:64:leaky` $\rightarrow$ A linear layer with 64 units and a LeakyReLU/LIF activation.

#### 2. Convolutional, Pooling, Residual (ANN mode only)
- **Conv1D**: `conv1d:<out_channels>:<kernel_size>[:<stride>[:<activation>]]`
- **Pool1D**: `pool1d:<kernel_size>[:<stride>]`
- **Residual**: `residual` or `residual:<repeat_count>`

> ⚠️ **SNN mode restriction**: In SNN autoencoders (`snn-ae`), `parse_layer_module_spec` only instantiates `linear` entries. Any `conv1d`, `pool1d`, or `residual` entry in `encoder_layer_spec` / `decoder_layer_spec` will **throw a `std::invalid_argument` at startup**. Keep SNN specs to `linear:width:leaky` / `linear:width:identity` only.

#### 3. Standalone Activations
- **Format**: `<activation_type>` (e.g., `relu`)

#### 4. SNN Architecture Modes (input transforms, not network layers)

`snn_architectures` in the profile selects how the raw signal is pre-processed **before** entering the autoencoder. All three modes share the same network (e.g., `linear:64:leaky / linear:32:identity`).

| Mode | Pre-processing applied to input |
|------|-------------------------------|
| `dense` | Pass-through (no transform) |
| `conv1d` | 3-tap smoothing filter: kernel `{0.25, 0.5, 0.25}` |
| `recurrent` | Stand-alone LIF transform (stateless, fixed V_th/alpha) |

These are **not** different network architectures — they are signal conditioning steps applied at `Meeting01Encoding.cpp:apply_snn_architecture_transform`.

The `recurrent` transform iterates the window samples as time steps:
$v[t] = \alpha\,v[t-1] + x[t] - s[t-1]\,V_{th}$, $s[t] = \mathbb{1}[v[t] \ge V_{th}]$.
It normally returns only the spike train $s$; `meeting01::recurrent_lif_trace` (bound as
`nn_microscope.meeting01.recurrent_lif_trace`) returns the discarded membrane trajectory
$v[t]$ as well, so the [Experiment Microscope](../Guides/Experiment-Microscope.md) SNN Lab
can plot a real per-step membrane curve. This is the only place meeting01 has a membrane
*trajectory* — the SNN-AE itself runs `time_steps == 1` (the window is a feature vector,
so its LIF layer has a single `v_mem` per neuron, not a curve).

#### Building a Full Architecture
The total network is built by concatenating these specs. 
**Example Encoder**: `["linear:128:leaky", "residual:2", "linear:32:identity"]`
1. Linear(input $\rightarrow$ 128) $\rightarrow$ Lif ReLU
2. 2x Residual Blocks (128 $\rightarrow$ 128)
3. Linear(128 $\rightarrow$ 32) $\rightarrow$ Identity (Latent Bottleneck)

## Usage

```bash
# Run a single (dataset, fold) slice directly (from software/nn/)
./out/build/max-performance/src/experiments/meeting01/meeting01 \
  --comparative-config src/experiments/meeting01/profiles/meeting01-loso.json \
  --dataset fsdd --cv-fold 0

# Run the full nested-LOSO grid (all datasets x folds) + build paper CSVs
# (weeks-scale; see Re-run Runbook)
EXPERIMENT_CONFIRMED=1 ./scripts/pipeline/meeting01/01_meeting01_run_loso.sh
```

Both `--comparative-config` and `--profile` are accepted as the flag name.

`--repeat <k>` runs only repetition `k` of the fold (1 to `experiment.repeats`), with the seed and the
file names it has in the whole run. See "One job per repetition".

### Outputs

Results written to `results/` (or `dataset.results_dir` from profile):

| File | Contents |
|------|----------|
| `{run_tag}_comparative_metrics.csv` | One row per (model, encoding, architecture, v_th, alpha, run_id) |
| `{run_tag}_publication_table.csv` | Aggregated, formatted for paper tables |
| `{run_tag}_summary.json` | Config hash, per-model stats |
| `data/{run_tag}_*.dat` | pgfplots DAT files for paper figures |
| `data/paper_*.csv` | Aggregated across all runs (written by `02_meeting01_build_lstm_vs_snn_paper_data.py`) |

Checkpoints in `results/checkpoints/` — safe to interrupt and resume.

#### Saved models (`dataset.save_models: true`)

Written to `results/meeting01/models/`, per (dataset, fold, encoding, architecture,
v_th, alpha, run):

| File | Format | Consumer |
|------|--------|----------|
| `…_encoder_params.txt` / `…_decoder_params.txt` | text parameter dump | human inspection, `scripts/data/npz_to_pytorch.py` |
| `…_encoder.npz` / `…_decoder.npz` | `NetworkSerializer` npz (`Linear`/`Lif`) | `nn_microscope.meeting01.snn_ae_forward` — the [Experiment Microscope](../Guides/Experiment-Microscope.md) reloads these to reproduce a window's latent + reconstruction without retraining |

`role` in the filename is `combo` for a GA-evaluated candidate genome and `final` for
the retrained winner. `01_meeting01_run_loso.sh` clears `results/meeting01/models/`
on a fresh run.

### Paper data pipeline

`01_meeting01_run_loso.sh` chains into this automatically once the grid finishes (skip with
`SKIP_POSTPROCESS=1` and run manually later — see [Re-run Runbook](../Guides/Re-run-Runbook.md)):

```bash
python3 scripts/pipeline/meeting01/03_meeting01_pca_mean_baselines.py \
    --profile src/experiments/meeting01/profiles/meeting01-loso.json        # required (k per dataset); --results-dir/--run-tag default to results/meeting01, meeting01_loso
python3 scripts/pipeline/meeting01/02_meeting01_build_loso_paper_data.py    # writes DAT files to --data-dir (defaults to documentation/07-articlesProduced/meeting01/data)
python3 scripts/pipeline/meeting01/04_meeting01_significance_tests.py

# Compile paper:
cd documentation/07-articlesProduced/meeting01
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

## Common Pitfalls

1. **SNN spec with non-linear entries throws at startup.** `parse_layer_module_spec` in SNN mode only handles `linear:width[:activation]`. Any `conv1d:`, `pool1d:`, `residual`, or `spiking_neuron:` entry throws `std::invalid_argument` before training begins.

2. **`early_stop_patience` must be < `epochs`.** `validate()` enforces this — profile will reject with a clear error if violated.

3. **`seed_deterministic: true` with `repeats > 1` produces identical runs.** Use `false` for article profiles (different seed per repeat).

4. **SNN architecture modes are signal transforms, not layers.** `conv1d`/`recurrent` in `snn_architectures` do not add conv or LSTM layers to the network — they pre-process the input window before it enters the autoencoder.

5. **FSDD path must match `dataset_root` in profile.** Default: `/home/ensismoebius/Documentos/academico/UNESP/doutorado/databases/fsdDataset`.

6. **F1/precision/recall are always 0 for FSDD.** FSDD has no anomaly labels. These fields exist in the output CSV but should not be cited.

7. **Benchmark runs resume from `results/checkpoints/`.** Results are cached by config hash, so re-running after a code change reuses the old numbers — a "run" that finishes in seconds with metrics identical to the previous one is the tell. Delete the results directory before any timing comparison.

8. **`lstm_frame_size` changes LSTM-AE results, not just its speed.** Do not mix runs with different values in one comparison table.

## Results

> **Grid-era results, pending a GA re-run.** Everything below was collected while the
> SNN arm still used the fixed `linear:64:leaky, linear:32:identity` shape selected by
> the exhaustive `v_th × alpha × architecture` grid (see
> [NSGA-II Architecture Search](#nsga-ii-architecture-search-added-2026-09-22-grid-removed-2026-09-22)
> for what replaced it). The grid code no longer exists, so these numbers cannot be
> reproduced by re-running the current binary — they describe the files already on disk
> in `results/`, not the current search mechanism. Row counts (e.g. "81 rows") describe
> those existing CSVs, not what a fresh GA run would produce (~144 rows at the current
> population/generations/seeds budget). Treat this whole section as a snapshot to be
> superseded once a real GA run completes.
>
> **They are also pre-`T=16`.** These SNN numbers were produced at `time_steps = 1`, with
> no membrane dynamics, an inert `alpha`, an unset `voltage_threshold`, a latency encoding
> emitting ~1 spike per 256-sample window, and an encoding-dependent reconstruction target.
> See [The Missing Time Axis](#the-missing-time-axis-found--fixed-2026-09-22-second-pre-gridunesp-audit).
> They do not describe a weaker version of the current SNN — they describe a different
> model.
>
> **Their `Spike Rate` and `Energy` columns measure nothing.** Up to results_format 4,
> `spike_rate` was the fraction of the reconstruction's values above zero (no spike is
> involved; ~0.5 for any model) and `energy` was that fraction times the value count plus
> 10 × MACs — two unitless terms added. The "227× lower energy" below is that sum. Format 5
> replaced both; see [The SNN-AE after the diagnosis](#the-snn-ae-after-the-diagnosis-results_format-5-2026-11-01).

All results from 3 independent runs, FSDD dataset, window size 256, Adam(lr=1e-3, β₁=0.9, β₂=0.999), up to 30 epochs with early stopping (patience=10). SNN: 2 linear layers (64→32 latent). LSTM: 1-layer hidden=64, latent=32.

### Raw Publication Tables

Values are means across 3 runs. Energy unit: proxy score = spike\_rate × N + 10 × MACs (dimensionless relative measure). Train time in ms.

#### LSTM-AE (article-lstm-ae profile, 3 repeats)

| Model | Encoding | Layers | MSE | MAE | R² | Spike Rate | Energy | Train ms |
|-------|----------|--------|-----|-----|----|------------|--------|----------|
| lstm-ae | direct | 1 | 0.9978 | 0.7049 | 0.0022 | 0 | 8.52e+07 | 452 708 |
| lstm-ae | latency | 1 | 0.2348 | 0.4780 | 0.0483 | 0 | 8.52e+07 | 186 683 |
| lstm-ae | poisson | 1 | 0.1179 | 0.2523 | −0.0352 | 0 | 8.52e+07 | 158 527 |

#### SNN-dense (article-snn-dense profile, 3 repeats)

| Model | Encoding | Layers | MSE | MAE | R² | Spike Rate | Energy | Train ms |
|-------|----------|--------|-----|-----|----|------------|--------|----------|
| lstm-ae | direct | 1 | 0.9968 | 0.7054 | 0.0032 | 0 | 8.52e+07 | 666 860 |
| lstm-ae | latency | 1 | 0.2415 | 0.4863 | 0.0213 | 0 | 8.52e+07 | 385 226 |
| lstm-ae | poisson | 1 | 0.1185 | 0.2728 | −0.0408 | 0 | 8.52e+07 | 572 979 |
| snn-ae | direct | 2 | 1.1056 | 0.7709 | −0.1056 | 0.499 | 372 471 | 3 986 |
| snn-ae | latency | 2 | 0.1364 | 0.2673 | 0.4472 | 0.877 | 375 374 | 3 266 |
| snn-ae | poisson | 2 | 0.1244 | 0.1707 | −0.0921 | 0.970 | 376 092 | 6 485 |

#### SNN-conv1d (article-snn-conv1d profile, 3 repeats)

Conv1d mode = 3-tap smoothing filter {0.25, 0.5, 0.25} applied before encoding.

| Model | Encoding | Layers | MSE | MAE | R² | Spike Rate | Energy | Train ms |
|-------|----------|--------|-----|-----|----|------------|--------|----------|
| lstm-ae | direct | 1 | 0.9968 | 0.7054 | 0.0032 | 0 | 8.52e+07 | 302 894 |
| lstm-ae | latency | 1 | 0.2415 | 0.4863 | 0.0213 | 0 | 8.52e+07 | 323 118 |
| lstm-ae | poisson | 1 | 0.1185 | 0.2728 | −0.0408 | 0 | 8.52e+07 | 281 009 |
| snn-ae | direct | 2 | 0.8052 | 0.6342 | −0.1155 | 0.489 | 372 393 | 1 963 |
| snn-ae | latency | 2 | 0.1032 | 0.2331 | 0.5269 | 0.881 | 375 410 | 2 809 |
| snn-ae | poisson | 2 | 0.0697 | 0.1516 | −0.1284 | 0.994 | 376 271 | 1 363 |

#### SNN-recurrent (article-snn-recurrent profile, 3 repeats)

Recurrent mode = stand-alone LIF transform on input before encoding.

| Model | Encoding | Layers | MSE | MAE | R² | Spike Rate | Energy | Train ms |
|-------|----------|--------|-----|-----|----|------------|--------|----------|
| lstm-ae | direct | 1 | 0.9968 | 0.7054 | 0.0032 | 0 | 8.52e+07 | 318 625 |
| lstm-ae | latency | 1 | 0.2415 | 0.4863 | 0.0213 | 0 | 8.52e+07 | 566 580 |
| lstm-ae | poisson | 1 | 0.1185 | 0.2728 | −0.0408 | 0 | 8.52e+07 | 435 531 |
| snn-ae | direct | 2 | 0.1276 | 0.1786 | −0.0876 | 0.947 | 375 917 | 8 912 |
| snn-ae | latency | 2 | 0.1594 | 0.2859 | 0.2507 | 0.834 | 375 043 | 18 182 |
| snn-ae | poisson | 2 | 0.1156 | 0.1605 | −0.0836 | 0.970 | 376 090 | 15 787 |

---

### Compiled Analysis

#### Best MSE per encoding (lowest = best reconstruction)

| Encoding | Best model | MSE | vs LSTM-AE MSE | Improvement |
|----------|-----------|-----|----------------|-------------|
| direct | SNN-recurrent | 0.1276 | 0.9978 | **7.8×** |
| latency | SNN-conv1d | 0.1032 | 0.2348 | **2.3×** |
| poisson | SNN-conv1d | 0.0697 | 0.1179 | **1.7×** |

SNN consistently outperforms LSTM-AE on reconstruction MSE for all three encodings. Best overall: SNN-conv1d + poisson (MSE = 0.0697).

#### Energy efficiency (proxy: spike\_rate × N + 10 × MACs) — withdrawn

> Withdrawn 2026-11-01: this "energy" adds a count of output values > 0 to 10 × MACs, so the
> 227× is an artefact of the formula, not a cost. See the banner at the top of Results.

| Model | Energy (mean) | vs LSTM-AE | Factor |
|-------|--------------|------------|--------|
| LSTM-AE | ~8.52 × 10⁷ | baseline | 1× |
| SNN-dense | ~374 646 | 227× lower | **227×** |
| SNN-conv1d | ~374 691 | 227× lower | **227×** |
| SNN-recurrent | ~375 683 | 227× lower | **227×** |

SNN architecture mode does not affect energy — all three use the same network; the pre-processing transform is essentially free.

#### Spike rates

| Architecture | Encoding | Spike Rate |
|-------------|----------|------------|
| dense | poisson | 0.970 |
| conv1d | poisson | 0.994 |
| recurrent | poisson | 0.970 |
| dense | latency | 0.877 |
| conv1d | latency | 0.881 |
| recurrent | latency | 0.834 |
| dense | direct | 0.499 |
| conv1d | direct | 0.489 |
| recurrent | direct | 0.947 |

Poisson encoding produces highest spike rates (~0.97–0.99). Direct encoding varies by architecture (recurrent: 0.947, dense/conv1d: ~0.49).

#### Training time

| Model | Fastest encoding | Time (ms) | Slowest encoding | Time (ms) |
|-------|-----------------|-----------|-----------------|-----------|
| LSTM-AE | poisson | 158 527 | direct | 452 708 |
| SNN-dense | latency | 3 266 | poisson | 6 485 |
| SNN-conv1d | poisson | 1 363 | latency | 2 809 |
| SNN-recurrent | direct | 8 912 | latency | 18 182 |

SNN-conv1d trains fastest (1 363–2 809 ms). SNN-recurrent is slowest among SNNs (~9–18 s) due to LIF transform overhead per window. LSTM-AE trains slowest overall (~158–453 s).

#### R² summary

Positive R² indicates the model explains variance beyond the mean baseline. Only some configurations achieve positive R²:

| Model | Encoding | R² |
|-------|----------|----|
| SNN-conv1d | latency | **0.527** |
| SNN-dense | latency | **0.447** |
| SNN-recurrent | latency | **0.251** |
| LSTM-AE | latency | 0.048 |
| LSTM-AE | direct | 0.002–0.003 |
| all others | direct/poisson | < 0 |

Latency encoding is the only configuration where models learn meaningful variance structure. All direct and poisson encodings yield near-zero or negative R², indicating the models learn the signal mean but not its shape.

---

### Raw Data Files

| File | Description |
|------|-------------|
| `results/article_lstm_ae_comparative_metrics.csv` | Per-run raw metrics (9 rows: 3 encodings × 3 runs) |
| `results/article_snn_dense_comparative_metrics.csv` | Per-run raw metrics (81 rows: 3 enc × 3 arch-sweep × v_th × alpha × 3 runs) |
| `results/article_snn_conv1d_comparative_metrics.csv` | Same structure as dense |
| `results/article_snn_recurrent_comparative_metrics.csv` | Same structure as dense |
| `results/article_*_publication_table.csv` | Aggregated mean over runs, formatted for paper |
| `results/article_*_summary.json` | Config hash, seed, stat tests |
| `data/article_*_history.dat` | Per-run epoch loss curves (pgfplots format) |
| `data/article_*_convergence.dat` | Convergence diagnostic per run |
| `data/article_*_summary.dat` | Summary statistics (pgfplots format) |
| `data/article_*_sweep.dat` | Hyperparameter sweep results |

## NSGA-II Architecture Search (added 2026-09-22, grid removed 2026-09-22)

**Problem.** The SNN-AE's own shape was never searched — `encoder_layer_spec`/
`decoder_layer_spec` were a profile constant (`linear:64:leaky, linear:32:identity`),
dimension-matched to the LSTM/GRU/Transformer baselines. Only `architecture` (the
input-transform selector: dense/conv1d/recurrent), `v_th`, and `alpha` were swept, via
an exhaustive 3×3×3=27-candidate grid (`run_snn_sweep`, one grid per encoding × dataset
× fold × seed).

**What changed.** NSGA-II search now evolves the SNN-AE's architecture jointly with its
hyperparameters. **This is the only SNN architecture search mechanism in the code —
`run_snn_sweep`, `run_snn_combo`, and the `v_th_values`/`alpha_values` discrete-sweep
config fields were deleted outright, not kept behind a toggle.** The initial
implementation added GA as an opt-in `evaluation.ga.enabled` flag alongside the
unchanged grid; this was deliberately reversed the same day at the user's explicit
request, specifically to rule out any code path that could produce an SNN result not
generated by the GA. There is no default that silently falls back to a grid — a profile
either declares `evaluation.snn_architectures` non-empty (GA runs) or empty (no SNN
arm), full stop.

| Gene | Range | Notes |
|---|---|---|
| `encoder_widths` | free length + free per-element width | layer count AND neurons/layer are both evolved (strictly decreasing, last = latent); decoder mirrors the encoder |
| `encoding` | direct / poisson / latency | drawn from `evaluation.encodings` (the profile's existing whitelist) |
| `architecture` | dense / conv1d / recurrent | drawn from `evaluation.snn_architectures` (existing whitelist) |
| `voltage_threshold`, `alpha` | `evaluation.ga.{voltage_threshold,alpha}_{min,max}` | continuous, no longer discrete sweep lists |

Objectives (minimized): validation MSE, and inference cost (`estimate_snn_macs`,
reused unchanged — `Meeting01Metrics.hpp`). No feasibility constraint is modeled: unlike
paraconsistentGA's latent-collapse guard (a real, previously observed failure mode of
*that* pipeline's scoring), plain reconstruction MSE has no known degenerate false
optimum — a collapsed model scores worse, not better — so every individual is
unconditionally feasible and NSGA-II's constrained-dominance branch degenerates to
plain Pareto dominance. Haploid, not diploid: the diploidy paraconsistentGA uses exists
specifically to hedge against `d_penalized`'s known false optimum (the Ambiguity
vertex); that rationale does not transfer here.

Budget: **population=8, generations=5** in the shipped production profiles, μ+λ elitism,
48 evaluations per (dataset, fold, seed), plus `|Pareto front| × (winner_seeds − 1)`
re-scorings of the final front. This was cut from the originally planned 10×9=90 on
2026-09-22 to help pay for real temporal simulation (`time_steps = 16`) — see
[The Missing Time Axis](#the-missing-time-axis-found--fixed-2026-09-22-second-pre-gridunesp-audit)
for the full compensation table. Every SNN-bearing profile shipped in `profiles/` declares
`evaluation.ga` explicitly (population/generations/`winner_seeds`/`voltage_threshold_min-max`/
`alpha_min-max`) rather than relying on the invisible struct default, so the search budget
for a paper run is readable straight from the profile. Because `encoding` moved from an
outer sweep loop into the genome, one GA run covers all three encodings jointly — removing
the ×3 outer encoding loop for the SNN arm is what made the reduced budget affordable
without shrinking the searched space.

**Consequence for results framing (real, not a bug).** The old grid's `evaluation.encodings`
loop applied the *same* encoding to the SNN **and** the baselines for each of 3 rows —
"SNN vs LSTM under latency encoding" was a controlled, matched-input comparison. Now that the
SNN's own encoding is GA-evolved (picked once per fold, not fixed per row), the SNN no
longer has a separate number *under* each encoding — one number per fold, using
whichever encoding the GA found best. Baselines still run per encoding (`run_baseline_family`
is unchanged). So the comparison is now "GA-optimized SNN (its own preferred encoding
logged per fold) vs. LSTM/GRU/Transformer under each of 3 controlled encodings," not
"matched-encoding SNN vs LSTM/GRU/Transformer." The `## Results` R²
table above (`Latency encoding is the only configuration where models learn meaningful
variance structure`) is a grid-search-era, matched-encoding finding from before this
change — it does not carry over as a like-for-like SNN-side result; the SNN-side
analogue is the GA's own encoding-selection frequency, logged per individual in
`*_model_selection_manifest.json`. This table needs updating once a real GA run exists.

**Where it lives:**

| File | Role |
|---|---|
| `lib/include/Meeting01GaGenome.hpp` + `.cpp` | Genome struct, repair/random/crossover/mutate, `to_ae_config` |
| `lib/include/Meeting01GaFitness.hpp` + `.cpp` | `Meeting01GaIndividual`, `evaluate_individual` (trains + scores one genome) |
| `lib/include/Meeting01GaSearch.hpp` + `.cpp` | The NSGA-II generational loop, `pick_winner` |
| `lib/include/Meeting01GaCheckpoint.hpp` + `.cpp` | Two-layer crash-resilient checkpoint (per-individual cache + per-generation state), ported from `paraconsistentGA`'s `GaCheckpoint` |
| `include/ga/Nsga2Core.hpp` | Shared, population-shape-agnostic NSGA-II core (`constrained_dominates`/`fast_non_dominated_sort`/`assign_crowding_distance`), used by both `paraconsistentGA` and this search — see [ParaconsistentGA](ParaconsistentGA.md) |
| `Meeting01Experiment.cpp`: `finalize_snn_selection` | The nested-LOSO final retrain-on-train∪val + test-evaluation tail: retrains the GA winner from `run_snn_ga_search`, early-stops on the carved recording-disjoint monitor, evaluates once on the held-out test speaker |
| `Meeting01Experiment.cpp`: `run_snn_ga_search` | Builds the initial population, runs the generational NSGA-II loop, picks the winning genome from the rank-0 Pareto front — the only entry point into the SNN arm |

Tests: `tests/meeting01_ga_gtest.cpp` — genome legality, the free-form `to_ae_config`
path reproducing today's fixed profile shape as a regression anchor, checkpoint
round-trip, the shared NSGA-II core contract, and (added 2026-09-22) the selection
machinery itself: `pick_winner`'s (val_mse, then cost) ordering and its empty-front throw,
non-dominated sort separating dominated individuals, crowding preserving the front's
boundary solutions, the `population_size = 1 with generations ≥ 1` validation guard that
replaced an infinite loop, and the MAC proxy distinguishing `{128, 8}` from `{128, 120}`.
Paper text changes (Limitations / Methodology) are deliberately **not** part of this
change — they need a real GA run's results to write accurately.

## Multi-family architecture search (added 2026-09-22, same day, later scope change)

### The question changed, not just the code

Everything in the section above answers "does a *searched* SNN beat three *fixed*
baselines?" — LSTM-AE, GRU-AE and Transformer-AE each still had exactly one shape
(`hidden_size=64`, `d_model=64`, …), read straight from the profile, never evolved.
That comparison is unfair in a specific, nameable way: the SNN got to try dozens of
shapes and report its best; the baselines got exactly one guess each. A baseline that
lost might just have had the wrong `hidden_size` — nothing in the old design could tell
you which.

The user's decision (2026-09-22, same day as the section above): stop asking "SNN vs.
three fixed baselines" and start asking **"what is the best autoencoder overall, at a
fixed compression ratio, for the next thesis phase and a paper"** — which means every
family now gets the same deal the SNN already had: its own architecture, searched.

### Four searches, not one population

A tempting shortcut would be one NSGA-II population containing all four model types,
competing directly. That was considered and rejected (user decision, locked via
`AskUserQuestion`): a mixed population needs crossover between an SNN genome and a
Transformer genome to mean something, and it doesn't — there is no principled way to
"average" `encoder_widths=[96,40,12]` with `d_model=64,n_heads=4`. Instead:

```
   SNN-AE search  --> Pareto front --> winner_snn  (val_mse, cost)
   LSTM-AE search --> Pareto front --> winner_lstm (val_mse, cost)
   GRU-AE search  --> Pareto front --> winner_gru  (val_mse, cost)
   Transformer-AE search --> Pareto front --> winner_transformer (val_mse, cost)
                                    |
                                    v
                    min(val_mse, then cost) over the 4 winners
                                    |
                                    v
                    <run>_overall_winner_manifest.json
```

Four independent NSGA-II runs, each with its own population, its own Pareto front, its
own winner — then the 4 winners (not the 4 populations) are compared once, by the exact
same rule `pick_winner` already used inside each search: lowest validation MSE, ties
broken by lowest inference cost. This is the same shape as choosing a race winner per
event and then comparing gold-medal times across events, not merging every runner from
every event into one race.

### `latent_dim` is fixed, not evolved — on purpose

Every genome (SNN, recurrent, Transformer) can freely evolve its hidden width, depth,
attention heads, and input encoding. None of them can evolve `latent_dim`. It is read
once from `cfg.model.latent_dim` and held fixed across all four families and every
individual in every population, for that dataset's runs.

**Why this matters:** the bottleneck width is *the* thing that decides how hard the
compression problem is. An SNN allowed a 64-wide bottleneck and a Transformer stuck at
8 are not competing on architecture quality — the SNN's task is strictly easier. Fixing
`latent_dim` means a win is "this family reconstructs better *through the same size
hole*," not "this family gave itself a bigger hole." Every genome struct's bounds
comment says this explicitly (`GenomeBounds::latent_dim`, `RecurrentGenomeBounds`'s
header note, `TransformerGenome`'s header note) — the same sentence, repeated at each
of the four call sites, so nobody wiring a fifth family later has to go hunting for the
rule.

**The hole is per dataset, not a single global number (2026-09-23).** Before this date
`latent_dim` was one value (32) shared by all 4 datasets, with no recorded justification
— `git log -S'latent_dim'` traces it to the prototype's earliest commits with nothing
explaining the choice. Since meeting01 is part of a thesis that explicitly compares
handcrafted vs. automated feature-engineering strategies, an unexamined magic number
here was the wrong default to keep. A short literature pass (see table) found that audio
and EEG autoencoders use different bottleneck widths in practice, so `latent_dim` is now
per **signal domain**, resolved once per dataset before that dataset's 4 searches start —
still fixed *within* a dataset (the "same hole" argument above is untouched), just no
longer fixed *across* dataset domains that were never comparable to begin with.

| Dataset | Domain | `latent_dim` | Ratio (window=256) | Source |
|---|---|---|---|---|
| fsdd | short speech | 16 | 16:1 | Traditional/LSTM speech autoencoders typically bottleneck at 8–16. |
| audiomnist | short speech | 16 | 16:1 | Same domain as fsdd; AudioMNIST encoder architectures in the literature sit in the 16–64 range. |
| eegmmidb | EEG (motor imagery) | 64 | 4:1 | No eegmmidb-specific autoencoder paper found; extrapolated from Khan et al. (2023)'s shallow-AE result on CHB-MIT (same EEG modality and window scale, but a dataset not used in this study — see `siena` row) — unverified extrapolation, not a direct citation. |
| siena | EEG (seizure) | 64 | 4:1 | No Siena-specific autoencoder paper found; extrapolated from Khan et al. (2023), shallow autoencoder on CHB-MIT, hidden_size=64 (a separate {32, 64, 128} sweep on CHB-MIT also selected 64) — same seizure-EEG task category as Siena, not a direct hit. Siena replaced CHB-MIT itself in the active grid 2026-09-23 (CHB-MIT's 42.6GB did not fit available disk; Siena is a complete 14-subject, 20.3GB dataset in the same category). |

A tempting-looking counter-claim surfaced during the search — "latent dimensions ≤50
fail to reconstruct reliably" — and was checked all the way to the source (arXiv:2109.11045)
rather than taken at face value: it is specific to **MNIST images (784-dim)**, holds only
for the paper's **non-spiking** baselines, and that paper's own **spiking autoencoders are
the stated exception**. It does not transfer to meeting01's SNN-AE or to a 256-sample 1-D
signal window, and was discarded as a reason to keep a larger `latent_dim`.

Mechanism: `Meeting01Config::Dataset::resolve(name)` returns a `DatasetSource` whose
`latent_dim` follows the same "0 inherits, >0 overrides" rule already used for
`sample_rate`/`max_windows_per_recording` — a `DatasetSource`-level value wins if set,
else the `Dataset`-level value, else 0. Inside `run_comparative_experiment`
(`Meeting01Experiment.cpp`), each iteration of the per-dataset loop resolves this value
and, only when it is `> 0`, copies the whole config with `model.latent_dim` overridden
for that iteration — a profile that never sets a per-dataset `latent_dim` keeps reading
its own single global `model.latent_dim`, unchanged from today's behavior.

**A "same hole" hole, found and closed the same day.** The "same hole" guarantee above
only held structurally for the SNN: `repair_widths` forces `hidden_min =
max(min_width, latent_dim+1)`, so every SNN genome's real bottleneck is exactly
`latent_dim`. LSTM-AE/GRU-AE and Transformer-AE had no equivalent floor —
`repair_recurrent`/`repair_transformer` clamp `hidden_size`/`d_model` only to
`[min_hidden, max_hidden]`/`[min_d_model, max_d_model]`, never checking `latent_dim`.
Both models project down to the latent through a separate linear
(`LSTMAutoencoder::enc_proj_: H→Z`, `TransformerAutoencoder::to_latent_: d_model→Z`), so
a genome drawing `hidden_size`/`d_model` below `latent_dim` has a REAL bottleneck
narrower than the one the comparison assumes — silently, no crash, just a worse-than-
labeled individual. With a single global `latent_dim=32` this affected a modest slice of
the search range (`min_hidden=8` → 24/249 ≈ 9.6% of draws for LSTM/GRU, `min_d_model=16`
→ 16/113 ≈ 14.2% for Transformer). Making `latent_dim` per-dataset made it worse
specifically for EEG (`latent_dim=64`): 56/249 ≈ 22.5% for LSTM/GRU, 48/113 ≈ 42.5% for
Transformer — found during the per-dataset `latent_dim` review, before any real EEG data
was on disk to run against, and fixed the same day: `run_lstm_ga_search`/
`run_gru_ga_search`/`run_transformer_ga_search` now set `bounds.min_hidden`/
`bounds.min_d_model = std::max(profile_value, config.model.latent_dim)`, mirroring the
SNN's own floor. The profile's own `min_hidden`/`min_d_model` values are untouched —
this only raises the *effective* floor for datasets whose `latent_dim` exceeds it.

### `d_model % n_heads == 0`: the one constraint no other family has

Every other gene in every other genome is a free integer inside a range — any
`hidden_size` in `[min_hidden, max_hidden]` is legal. The Transformer's `d_model` is
not: multi-head attention splits the embedding into `n_heads` equal pieces, so
`d_model` must be an exact multiple of `n_heads`, not merely close to one. `d_model=100,
n_heads=3` is not a worse Transformer — it is a Transformer that cannot be constructed
at all.

`repair_transformer` (`Meeting01TransformerGaGenome.cpp`) enforces this the same way
`repair_widths` enforces the SNN's strictly-decreasing widths: applied unconditionally
after every random draw, crossover, and mutation, never left to chance. It first snaps
`n_heads` to the nearest value in `head_choices` (a short list of legal counts — 1, 2,
4, 8 — not an arbitrary range, because "nearest integer" doesn't make sense for a divisor
constraint the way it does for a width), then rounds `d_model` to the nearest legal
multiple of *that* `n_heads` inside `[min_d_model, max_d_model]`. `meeting01_transformer_ga_gtest.cpp`
asserts `d_model % n_heads == 0` after 200 random draws, 100 crossovers, and 500
mutations, plus a direct repair of a deliberately illegal `(d_model=100, n_heads=3)`
pair — the one property that must never slip.

### Distinct C++ types for one shared genome (the LSTM/GRU trick)

LSTM-AE and GRU-AE vary over exactly the same axes — `hidden_size`, `num_layers`,
`encoding` — so they share one genome struct, `RecurrentGenome`. But the generic search
driver (`run_ga_search<Ind>`, templatized once and reused by all four families) needs to
know, for a given individual, which recurrent cell to actually train — and that
decision can't be a runtime string threaded through every call site without undoing the
point of having a generic driver.

The resolution: `LstmGaIndividual` and `GruGaIndividual` are two **empty structs**, both
deriving from `GaIndividualT<RecurrentGenome>`:

```cpp
struct LstmGaIndividual : GaIndividualT<RecurrentGenome> {};
struct GruGaIndividual  : GaIndividualT<RecurrentGenome> {};
```

Same layout, same genome, same everything — except the C++ type. `evaluate_individual`
is overloaded on that type, so `void evaluate_individual(LstmGaIndividual&, ...)` trains
an LSTM and `void evaluate_individual(GruGaIndividual&, ...)` trains a GRU, and ordinary
overload resolution — not a family string checked at runtime — decides which one runs.
The generic driver never special-cases either type; it just calls `evaluate_individual`
unqualified (ADL) on whatever `Ind` it was instantiated with. The Transformer, having no
sibling to share a genome with, doesn't need this trick: `TransformerGaIndividual` is a
plain alias, `GaIndividualT<TransformerGenome>`.

### Equal TIME budget, not equal evaluation count

**The problem this solves.** "Give every family the same population size and generation
count" sounds fair and is not: population×generations counts *evaluations*, and one
evaluation costs wildly different amounts of wall-clock time per family, because it costs
a different number of *sequential steps*. The encoder turns every window into a
`(time_steps, window_size)` tensor before any family-specific framing — that axis is
real and shared, not an SNN-only artifact — but each family then unrolls a different
number of steps over it:

| Family | Steps actually unrolled | Why |
|---|---|---|
| SNN-AE | `time_steps` (16 in production) | LIF membrane updates once per simulation step |
| LSTM-AE / GRU-AE | `(window_size * time_steps) / lstm_frame_size` (512 at `window_size=256, time_steps=16, lstm_frame_size=8`) | recurrent cell processes one frame per step, sequentially, no cross-step batching |
| Transformer-AE | same 512, but attention is over the whole sequence per layer, not one step at a time | self-attention is `O(seq_len²)` per layer, not `O(seq_len)` |

512 sequential recurrent steps per sample vs. 16 membrane updates is not a rounding
difference — equal *evaluation counts* across families would have handed the SNN a
generous search budget and starved the other three, or handed the SNN a starved budget
to let the others run 32× more evaluations, either way silently. This is exactly why
"48 evaluations for everyone" was rejected in favor of measuring real wall-clock cost per
family and solving for the evaluation count each one can afford in the SNN's already-
budgeted time.

**The method.** SNN's budget was fixed first (population=8, generations=5 → 48
evaluations, see the section above) and its wall-clock cost at production settings (200
train windows, 150 validation windows, `time_steps=16`, `window_size=256`) becomes the
TIME ceiling every other family must fit inside. A short probe (population=1,
generations=0 — exactly one evaluation — for each family, pinned to a
production-representative genome: the same `H=64`/`d_model=64,n_heads=4,n_layers=2,d_ff=128`
dimensions the old fixed baselines used) measures real seconds-per-epoch at those exact
settings. Assuming the same expected epochs-per-evaluation across families — a stated,
checkable assumption, not a hidden one: all four share the identical `epochs=30`/
`early_stop_patience=5`/learning-rate regime and train on the same windows, so nothing
in the setup would make one family's early-stopping behavior systematically different
from another's without actually observing it — the equal-time condition reduces to:

```
population_family × (1 + generations_family)   sec_per_epoch_SNN
──────────────────────────────────────────── = ──────────────────
population_SNN × (1 + generations_SNN)          sec_per_epoch_family
```

**The measurement, and the wall it hit.** A probe (population=1, generations=0, one
evaluation, production-representative genome per family) at production settings
(window_size=256, time_steps=16, 200 train / 150 val windows) measured:

| Family | sec/epoch (measured) | vs. SNN |
|---|---|---|
| SNN | 0.5 | 1× |
| Transformer | 83.75 | 168× |
| LSTM | 97.2 | 194× |
| GRU | 136.0 | 272× |

SNN's already-fixed budget (48 evaluations) costs **at most ~12 minutes** even at the
full 30-epoch cap. At 168–272× that per-epoch cost, 12 minutes buys the other three
families **less than one evaluation each** — the equal-time design, as originally
conceived, is mathematically incompatible with running any real search on LSTM/GRU/
Transformer. This was not visible before the measurement: the plan's original "roughly
quadruples total wall-clock" estimate (see [the Cost consequence section](#cost-consequence-stated-plainly-not-buried))
assumed the baselines would cost about the same per evaluation as the SNN. They do not.

**Resolution (user decision, 2026-09-23, confronted with the exact numbers above).**
Equal wall-clock time was abandoned for the three baseline families in favor of each
getting its **own independently-sized budget**. Offered a smaller, cheaper option
(`population=4, generations=4`, ~29 evaluations worst case, ≈ 288 days grid-wide) against
a larger one matching the SNN's own shape, the user edited `meeting01-loso.json`
directly to set `ga.lstm`/`ga.gru`/`ga.transformer` to **`population=8, generations=5,
winner_seeds=3` — the same shape as `ga.snn`** (48 search evaluations each, ~65 with
re-scoring and the final retrain) — deliberately choosing search thoroughness over
minimizing wall-clock, consistent with a standing preference for the more rigorous
option even at real cost. Worst-case total per (dataset, fold, run) cell, assuming every
evaluation runs the full 30-epoch cap (no early stop): SNN ≈ 0.27 h, Transformer ≈ 45.4 h,
LSTM ≈ 52.7 h, GRU ≈ 73.7 h — summing to **≈ 172 h/cell**. Across the grid as it stood
that day (3 datasets × 6 folds × 5 repeats = 90 cells): **≈ 15 476 CPU-hours, ≈ 645 days
(≈ 21.5 months) worst case.** The grid widened to 4 datasets the same day (`mitbih`
replaced by two EEG datasets — see [Three datasets](#three-datasets-multi-dataset-answer-to-one-small-database));
per-cell cost is unchanged, so this scales directly: **120 cells → ≈ 20 635 CPU-hours,
≈ 860 days (≈ 28.7 months) worst case** (cited from the profile's own
`_total_runs_breakdown`, not re-derived here). Real elapsed time will be lower — `early_stop_patience=5` truncates
most evaluations well before 30 epochs — but no measured average-epochs-under-early-
stopping exists, so this is a stated **upper bound**, not a point estimate; deriving a
tighter number would need an actual multi-evaluation run, which is exactly the
multi-month commitment being sized here. The one OS process per (dataset, fold) design
already lets cells run in parallel across a cluster to reduce *elapsed* wall-clock — CPU-
hours are unchanged. `meeting01-loso.json`'s own `_total_runs_breakdown` carries this
same derivation so the number is checkable against the profile that will actually run,
not just this page.

**Failure mode this prevents, and how loud it is.** Before this fix, `meeting01-loso.json`
shipped without `ga.lstm`/`ga.gru`/`ga.transformer` set at all, silently falling back to
`Meeting01Config`'s struct defaults (population=10, generations=8 → 90 evaluations) for
all three — a number picked for no reason connected to this profile's actual cost, just
however many evaluations the SNN's own struct happened to default to before its budget
was calibrated. That failure is **silent**: the run completes, produces plausible
numbers, and nothing anywhere says the three baseline arms cost roughly 90/48 ≈ 1.9× the
SNN arm each rather than the intended equal-time budget — and even that 1.9× framing
turns out to have been the wrong order of magnitude entirely once the real per-epoch
cost was measured. `SnnProfilesDeclareTheirGaBudgetExplicitly`-style guards exist for
exactly this class of mistake; the fix here is the LSTM/GRU/Transformer analogue.

### Config schema: `evaluation.ga` is now four blocks, not one

```jsonc
"evaluation": {
  "baselines": ["lstm-ae", "gru-ae", "transformer-ae"],
  "snn_architectures": ["dense", "conv1d", "recurrent"],
  "ga": {
    "snn":         { "population_size": 8, "generations": 5, "min_layers", "max_layers",
                      "min_width", "max_width", "voltage_threshold_min/max", "alpha_min/max", ... },
    "lstm":        { "population_size", "generations", "min_hidden", "max_hidden",
                      "min_layers", "max_layers", ... },
    "gru":         { "population_size", "generations", "min_hidden", "max_hidden",
                      "min_layers", "max_layers", ... },
    "transformer": { "population_size", "generations", "min_d_model", "max_d_model",
                      "head_choices", "min_layers", "max_layers", "min_d_ff", "max_d_ff", ... }
  }
}
```

A profile on the OLD flat `"ga": {"population_size": ..., ...}` schema (pre-2026-09-22,
SNN-only) is **rejected at load**, not silently reinterpreted as "only the SNN arm
searches, the baselines stay fixed" — the same discipline `reject_renamed_time_steps`
uses for the `time_steps` rename. `evaluation.ga.lstm`/`.gru` are only consulted when
`"lstm-ae"`/`"gru-ae"` appears in `evaluation.baselines`; `.transformer` likewise for
`"transformer-ae"`; `.snn` only when `snn_architectures` is non-empty — a family absent
from the profile has no arm and its GA block, if present, is simply unread.

### Where the new code lives

| File | Role |
|---|---|
| `lib/include/Meeting01RecurrentGaGenome.hpp` + `.cpp` | `RecurrentGenome` (shared LSTM/GRU shape), repair/random/crossover/mutate, `to_lstm_cfg`/`to_gru_cfg` |
| `lib/include/Meeting01RecurrentGaFitness.hpp` + `.cpp` | `LstmGaIndividual`/`GruGaIndividual` (the distinct-type overload trick), their `evaluate_individual` overloads |
| `lib/include/Meeting01TransformerGaGenome.hpp` + `.cpp` | `TransformerGenome`, `repair_transformer` (the `d_model % n_heads` invariant), `to_transformer_cfg` |
| `lib/include/Meeting01TransformerGaFitness.hpp` + `.cpp` | `TransformerGaIndividual`, its `evaluate_individual` |
| `Meeting01Experiment.cpp`: `finalize_baseline_selection<Model>` | Shared nested-LOSO final retrain/test/checkpoint/manifest tail for LSTM-AE/GRU-AE/Transformer-AE — one template instead of three near-identical copies, mirroring `finalize_snn_selection`'s shape |
| `Meeting01Experiment.cpp`: `run_lstm_ga_search` / `run_gru_ga_search` / `run_transformer_ga_search` | Build that family's bounds from the profile, run its NSGA-II search, retrain+finalize the winner, return a `FamilyWinnerSummary` |
| `Meeting01Experiment.cpp`: `FamilyWinnerSummary` | `{family_token, val_mse, inference_cost}` — what each of the 4 per-family searches hands back to the comparison step |

Tests: `tests/meeting01_recurrent_ga_gtest.cpp` (`RecurrentGenome` legality, `to_lstm_cfg`/
`to_gru_cfg` regression anchors — including the `(window_size * time_steps) / lstm_frame_size`
seq_len formula and the fixed-`latent_dim` rule — checkpoint round-trip for both
`LstmGaIndividual` and `GruGaIndividual`), `tests/meeting01_transformer_ga_gtest.cpp`
(`TransformerGenome` legality including `d_model % n_heads == 0` under repair/crossover/
mutation, the same seq_len regression anchor, checkpoint round-trip for
`TransformerGaIndividual`).

### Three bugs this change's own smoke-verification step found

The approved plan for this change required an end-to-end smoke run (small windows,
minimal population) confirming all 4 families search, retrain, and appear in the
manifests before calling the work done. That step is what caught these — none were
introduced by the multi-family orchestration code itself; all three were pre-existing
and would have silently corrupted a real GridUnesp run.

1. **`seq_len` missing the `time_steps` factor.** `make_lstm_cfg`/`make_gru_cfg`/
   `make_transformer_cfg` computed `arch.seq_len = window_size / lstm_frame_size`, dating
   from before [the missing-time-axis fix](#the-missing-time-axis-found--fixed-2026-09-22-second-pre-gridunesp-audit)
   made the encoder expand every window into a real `(time_steps, window_size)` tensor.
   The correct formula, `(window_size * time_steps) / lstm_frame_size`, was already
   documented in this file's "Paying for the 16×" section — but only the reasoning had
   been updated, not this one call site. For LSTM/GRU this only under-costs the MAC
   estimate (they infer their real sequence length dynamically at forward time). For the
   Transformer it is **loud**: `TransformerAutoencoder` sizes a *fixed* positional-encoding
   buffer from `seq_len` once at construction, so a wrong value throws "Block indices out
   of range" on the very first real forward pass — which is exactly how this was found.

2. **`Trainer`'s validation loop ignored `batch_size`.** `fit_loop_supervised` stacked the
   *entire* validation set into one `stack_time_major` call, rather than chunking it by
   `cfg_.batch_size` the way the training loop already did. For a frame-consuming sequence
   autoencoder this silently concatenates every validation sample into one impossibly long
   pseudo-sequence — 10 validation windows at `seq_len=128` became one `1280`-row
   tensor — which is **loud** for the same reason as bug 1 (the Transformer's fixed
   positional buffer overruns), but would have been **silent** corruption for any model
   that tolerates an arbitrary `T` at inference (the loss would still compute, just over
   the wrong groupings). Fixed by chunking validation the same way training already was;
   existing SNN/time-major consumers are unaffected because their `batch_size` is
   typically ≥ their validation set size, so the new chunked loop degenerates to the old
   single-batch behavior for them.

3. **The SNN GA's own bottleneck was never pinned to `latent_dim`.** `Genome::encoder_widths.back()`
   carried a comment saying "last = latent" and a `latent()` accessor implying the
   invariant was enforced — but `repair_widths` treated the last width as just another
   free draw in `[min_width, max_width]`, and `Genome::latent()` turned out to have zero
   call sites anywhere in the codebase: a documented invariant nobody actually checked.
   `build_snn_decoder` (`AutoencoderBuilders.hpp`, shared core code) always builds its
   first decoder layer expecting exactly `cfg.model.latent_dim` input features, regardless
   of what the genome's encoder actually output — so any genome whose smallest width
   landed away from `latent_dim` crashed with "Linear layer forward: input features (…)
   do not match expected in_features (…)" on its very first real forward pass. This is the
   SNN-side version of the same rule LSTM/GRU/Transformer already followed correctly
   (§"`latent_dim` is fixed, not evolved") — the SNN just never had it enforced in code.
   Fixed by adding `GenomeBounds::latent_dim` and rewriting `repair_widths` to
   unconditionally force `encoder_widths.back() == bounds.latent_dim`, raising the
   effective minimum for every *hidden* width to `latent_dim + 1` so the strictly-decreasing
   sequence can still terminate there.

All three were confirmed fixed by a full rebuild (0 errors/warnings), the full test suite
(3198 → 3220 after the two new test files, 0 failures), and re-running the 4-family smoke
profile end to end: all four families now train, retrain their GA winner, and write both
their own `_model_selection_manifest.json` and the combined `_run<r>_overall_winner_manifest.json`.

### Cost consequence (stated plainly, not buried)

Before this change: 1 GA search (SNN) + 3 fixed-architecture trainings per (dataset, fold,
encoding, run). After: 4 GA searches, one per family — but **not** of comparable size.
The original estimate here said swapping 3 cheap fixed trainings for 3 more searches
"roughly quadruples" total grid wall-clock time, on the assumption that a baseline
evaluation would cost about what an SNN evaluation costs. The real measurement (see
[Equal TIME budget, not equal evaluation count](#equal-time-budget-not-equal-evaluation-count)
above) found LSTM/GRU/Transformer cost 168–272× more **per epoch** than the SNN, not
roughly the same — and the search budget the user ultimately chose for the three
baselines matches the SNN's own shape (`population=8, generations=5`) rather than a
smaller one, so the full grid lands at an estimated **≈ 860 days worst case** (≈ 28.7
months, cited from `_total_runs_breakdown` after the 2026-09-23 dataset-grid widening
from 3 to 4 datasets — see [Three datasets](#three-datasets-multi-dataset-answer-to-one-small-database)),
not a ~4× multiple of the SNN-only design's already-multi-week cost. This is
inherent to the scope change the user asked for (search every family's architecture, not
just the SNN's) combined with how expensive a truly sequential 512-step recurrent/
attention unroll is at batch size 1, compounded by the deliberate choice to give the
baselines the same search power as the SNN rather than a cheaper, smaller one.

## What the review changed (results_format 11, 2026-11-05)

A review can only reject what it can see. Three adversarial reviewers found that the paper's numbers
could not answer the questions it asked, for reasons that had nothing to do with the windows. This is
what changed, and what each change protects against. Windows and training are the same as format 10,
so the stopping calibration stands (`CALIBRATED_FORMAT` in the script).

### The winner's score was its own luck

The GA scores each genome once, then re-scores the Pareto front to pick a winner. Take a front member
that won with 0.60 on a lucky seed, and whose true mean is 0.66. With `winner_seeds = 3`, format 10
averaged 0.60 with two fresh scores near 0.66, and reported 0.64. The number that selected the member
was also a third of its estimate, so the bias shrank without leaving. Format 11 averages three fresh
seeds and leaves the search's score out. Silent if wrong: the pick simply leans towards luck.

| | format 10 | format 11 |
|---|---|---|
| Scores in the mean | search + 2 fresh | 3 fresh |
| Extra trainings | `|front| x (winner_seeds - 1)` | `|front| x winner_seeds` |
| Bias from selection | a third of it stays | gone from the estimate |

### One number per person, not per recording

A new user is a new speaker or subject. On EEG, recordings of one subject share an effect (intra-class
correlation 0.33), so counting recordings as independent makes the interval far narrower than the
evidence. The primary estimand is now `d_g`, one difference per held-out group, tested with a Student
t interval. On 4 FSDD speakers a rank test cannot go below `2/2^4 = 0.125`, whatever the data, and a
percentile bootstrap undercovers.

```
 FSDD, 4 groups        d_g:  .   .  .   .        mean, wide t interval, each dot printed
 EEGMMIDB, ~70 groups  d_g:  ..:::||:::..        mean, narrow t interval
```

### Two folds leave the headline, not one

Fold `f` tests on block `f` and validates on block `f + 1`. The design study used fold 0, so it read
block 1's errors, and block 1 is what fold 1 tests on. `DESIGN_INFORMED_FOLDS` takes fold 1 of FSDD and
EEGMMIDB out of the headline, leaving folds 2-5. It is a table of its own because the pre-validation
and T1 run on `DEVELOPMENT_FOLDS` and must not start running on fold 1. Those two datasets are still
design-informed, and the paper says so: fold 5 validates on block 0, and all six FSDD speakers took
part in fold 0.

### "Energy first" needs a number

"The test does not separate them, so take the cheaper model" rewards a noisy comparison: with 4
speakers almost nothing separates, so the rule would hand the verdict to energy. The rule now reads the
interval: only when all of it lies inside `+-Delta` is the cheaper model recommended, and that must hold
over groups AND over fold means, because the 18 subjects of a fold share one set of models. `Delta =
0.02` (`EQUIVALENCE_MARGIN`) is 2% of the window's variance, treated as negligible (0.12 dB at error
0.71, 0.46 dB at 0.18). It is a judgement of relevance, not a noise estimate, confirmed by the paper's
author on 2026-11-06, before any format-11 test number was read. A wide
interval centred on 0 is flagged as not equivalent. On 4 FSDD speakers the interval fits only if their
sd is below 0.0126, so the rule will rarely fire there and the paper reports the trade.

PCA now has a price (`pca_energy_nj`): 158 nJ at k = 16, 903 nJ at k = 64, half of it the encoder. It is
in every energy table, because a cheaper, better linear code is the first thing a reader would ask about.
`energy_nj_encoder` prices only what a sensor pays, and a "memory halved" column answers Horowitz's
figures being 64-bit accesses applied to a 32-bit word.

### What training did to the network

Reading only the test error, "it did not fit" and "it does not generalize" look the same. Rows now
carry `train_mse`, and for the SNN-AE `hidden_silent_share`, `hidden_always_share` (rate <= 0.01 and
>= 0.99, kept apart because never firing and always firing are different failures), `lif_v_th_mean`,
`lif_v_th_min` and `lif_beta_mean`. `V_th` has no bound in `LifBPTT`, and the project does not clamp a
value silently, so the paper says it is unbounded and the minimum shows whether it reached 0.

### The reset in the gradient

`dvpost_dvpre = 1 - s` detaches the reset; `dvpost_dVth` keeps the surrogate through it. This is on
purpose. Keeping the surrogate on the membrane path gives a factor multiplied once per step, whose size
can pass 1. On the threshold path it is one term in a scalar's accumulator, and dropping it biased
`V_th` (`layers_spiking_basic_gtest` pins it). Neither is an exact derivative, because a spike has none.

### Not done yet

T1 and the design study reran on the format-11 windows on 2026-11-09 (next section). Figures that need
real winners (energy break-even with EEG widths and `recurrent`, the
hidden-share panel, the design dots) wait for those runs. AudioMNIST and Siena raw files were read on
the cluster and look like speech and EEG in microvolts; their windows through the real loader are
checked from the split dumps of a short job. The quiet start of AudioMNIST files (first-window RMS 8
against 49 overall) is amplified by the per-window z-score, a known property, not a defect.

## Design study, budget test, and the framing (2026-11-09)

### The question the pre-validation left

On both development folds PCA beat both networks (test MSE, fold 0, job 5317827):

| | FSDD test | EEGMMIDB test | FSDD train | EEGMMIDB train |
|---|---|---|---|---|
| PCA, k = d | 0.675 | 0.192 | 0.568 | 0.105 |
| ANN-AE (control) | 0.713 | 0.303 | 0.53 | 0.19 |
| SNN-AE | 0.773 | 0.425 | | |

So the paper had to decide what it is about. The author chose **framing A** (2026-11-09): the question
stays "what does the spike cost against the matched control"; PCA is an explicit reference in every
table and in the abstract; the search space does not change. The rule was fixed before any grid
number exists: where PCA errs less than both networks on a modality, the paper says that first, and
the gap is read as the price of spiking among models that both lose to a linear projection.

Two things could have made that gap an artefact of the budget, not of the model. The design study
(`07_`) and the budget test (`08_`) check them, on a PyTorch twin of the network with the harness's
code, neuron, gradient, initializers, optimizer, batch size, stopping rule and best-epoch weights
(it matches the C++ numbers within 0.034).

### What was measured (development folds, 4 seeds, seed-paired 95% t intervals)

| Question | Answer | Where |
|---|---|---|
| Loss on every step instead of the time mean? | +0.06 to +0.12 on the 3 Poisson winners, not significant on the direct one | `results/meeting01_design` |
| LIF decoder instead of leaky ReLU? | up to +0.07, significant on EEG only | same |
| Kaiming instead of Xavier? | the control gets 0.20 worse on EEG and the SNN-AE "wins" (0.43 / 0.46 vs 0.50); Xavier is better for both arms, so they share it | same |
| Is it the bound, not the spike? | sigmoid = leaky ReLU (within 0.012); clamp [0,1] costs 0.05-0.09 FSDD, 0.19 EEG; Poisson codes are not near binary yet the gap stays | same |
| Is the control too narrow for PCA's solution? (the GA raises widths below d+1 to d+1: 50% of EEG draws) | **no**: at 2d / 4d hidden units it errs MORE (+0.06 / +0.10), validation stops improving by epoch 9-28 while training error still falls | `results/meeting01_budget` |
| Does the 30-epoch cap bias the gap? (58% of LIF trainings had their best epoch in the last 3, 38% of leaky-ReLU) | 60 epochs move the gap by at most 0.009, no interval excludes 0, but the widest reaches 0.028 > Delta = 0.02: an EEG effect of that size is not excluded | same |

The 30-epoch snapshots of the budget test reproduce the design study's 28 matching trainings exactly
(the twin is deterministic).

### Numbers in prose come from the data too (2026-11-09)

**The problem.** Tables were generated; sentences were not. The design section's sentences carried
about 25 numbers typed from the reports, and when they were checked against the data, three were
already wrong, and nothing would ever have flagged them (LaTeX compiles either way, a **silent**
failure):

| Sentence as typed | Data | What went wrong |
|---|---|---|
| "0.10 to 0.14 on EEGMMIDB" | 0.0967, 0.1349 | 0.1349 rounds to 0.13 |
| "the replica is within 0.03" | max 0.0336 | a bound must not be below the data |
| "the control improved at least as much" | FSDD r2: SNN -0.0027, control 0.000 | a claim true on EEG, written for all |

**The rule.** The number and every claim its sentence makes come from one function:
`findings()` in `07_` and `budget_findings()` in `08_`. Each returns the macros and checks the claims;
a claim that stops holding **refuses** the report (loud), naming the sentence to rewrite, before any
paper file is written.

```
sentence:  "...raised the test error by \designLossStep{} ..., every interval excluding zero"
macro:     designLossStep = span of the Poisson winners' per-step contrasts  -> "0.06 to 0.12"
check:     every one of those intervals has lo > 0, else ResultsError("(i) ...")
```

Rounding has two kinds, and confusing them is the second silent failure:

| Kind | Used for | Rule | Example |
|---|---|---|---|
| value | "raised it by 0.13" | nearest | 0.1349 -> 0.13 |
| bound | "within", "at most" | **up** | 0.0113 -> 0.012, 0.0080x -> 0.009 |
| span | "0.04 to 0.06" | nearest, both ends; one number when they agree | 0.1911, 0.1911 -> 0.19 |

`--placeholders` defines every macro as `$-$`, so the paper compiles before a run. The GA width
sentence uses `\cfgSnnWidthMin` and `\cfgWidthFloorShare<Ds>` from `02_` (the share of uniform draws in
`[min_width, max_width]` that `repair_widths` raises to `d + 1`).

### Provenance of the two runs

| Run | Provenance label | Code |
|---|---|---|
| design study, 208 trainings | `49aa9524+dirty/503d7ee88edc` matches no commit: `results/` is not ignored, so the tree hash covered T1 outputs written at that moment | 117e5100 + `results/meeting01_design/07_meeting01_design_study.py.used` |
| budget test, 36 trainings | `8d2dafd1+dirty/6f3c8c8dbdc7` | the tree of 4f1dfb2d (verified) |

Both scripts' report code changed afterwards (the macros); training code did not, and the `.used`
copies are what ran. Regenerating the reports reproduces every committed CSV byte for byte.

## A share row for the control (results_format 12, 2026-11-09)

### The problem: a share with nothing beside it

The SNN-AE's selection table prints how many (hidden neuron, window) pairs never fired. On the
direct-coded FSDD winner of the design study that was 48%. Is 48% a lot? The round-4 review (R3)
noticed that the leaky-ReLU replica had 49% of its values at or below 0.01, so the same number can
describe a perfectly ordinary analog layer. A share with no control beside it cannot be read.

### The rule

The ANN-AE has a leaky ReLU exactly where the SNN-AE has a hidden LIF layer (both are built from
the `linear:W:leaky` token). `count_ann_hidden` (`Meeting01Metrics.cpp`) counts, after each test
window's forward pass, the encoder's leaky-ReLU outputs at or below `kSilentRate` (0.01), the cut
the SNN-AE's rate uses:

```
encoder:  Linear(W -> h) -> LeakyReLU (counted) -> Linear(h -> d), identity (not counted)
pair:     (unit j, window i)   silent  <=>  LReLU(z_ij) <= 0.01
table:    silent  "0.48 / 0.49"  = SNN-AE never fired / ANN-AE output <= 0.01
          always  "0.39"         = SNN-AE only: a leaky ReLU has no upper end
```

| | SNN-AE silent | ANN-AE silent |
|---|---|---|
| what is counted | rate over T steps <= 0.01, i.e. no spike at T <= 32 | one output <= 0.01 |
| what it means | the neuron sent nothing for that window | the unit sent a negative leak (1% of its input) or about 0 |
| "always" | fired at every step | undefined (NaN), not 0 |

The two are not the same quantity: a silent LIF neuron sends nothing, while a "silent" leaky-ReLU
unit still sends 1% of a negative input. Read the pair as "how much of each code sits at its low
end", and beside T.

### Failure modes, all loud

- `count_ann_hidden` before a forward pass, with more than one row per pass (two windows counted as
  one), or with no LeakyReLU in the encoder: `std::logic_error`.
- An ANN-AE row without the share in `02_`: `ResultsError` naming the dataset. A format-11 row
  would otherwise print the SNN-AE's share beside "--".

### Why the format moved, and who still reads 11

Format 11 rows carry NaN for the control's share and format 12 rows carry a number, so the stamp
moved (the CLAUDE.md rule: fix and bump before any grid). Nothing else changed. Readers that never
read that field declare it, `split_manifest(..., accept=READS_WITHOUT_ANN_SHARE)`: `00_`'s report,
and `07_`/`08_` reading the pre-validation's winners. Their outputs on the format-11 pre-validation
are byte-identical before and after. `02_`, `03_` and `04_` accept 12 only.

## Siena at 160 Hz (results_format 13, 2026-11-10)

### The problem: a window the bottleneck holds whole

An autoencoder is tested only if its window holds MORE than the latent can carry. If it holds
less, a plain linear projection copies the window through without loss, and the comparison
measures how close each optimizer gets to zero instead of what each family keeps.

How much can a window hold? A signal with nothing outside a band of B Hz, watched for T seconds,
has about 2·B·T independent values (the time-bandwidth product). Every EEG window here is
band-passed to 0.5–40 Hz (B = 39.5) and is 256 samples long, so T depends on the rate the
windows are cut at:

```
                      window      2·B·T      latent 64 is ...
eegmmidb  160 Hz      1.6 s       126.4      a real bottleneck
siena     512 Hz      0.5 s        39.5      wider than the signal          <- until format 12
siena     160 Hz      1.6 s       126.4      a real bottleneck              <- format 13
```

### What was measured (smoke job 5321565, fold 0, 512 Hz windows)

| | EEGMMIDB (160 Hz) | Siena (512 Hz) |
|---|---|---|
| training variance in the top 40 / 64 PCs | 0.805 / 0.897 | 0.9988 / **1.0000** |
| PCA k=64 test MSE (fit on train) | 0.1924 (the paper's .192) | **0.0000** |
| median lag-1 autocorrelation | 0.89–0.92 | 0.987–0.991 |

The decision rests on the training-split number alone (100% of the variance in 64 components); the
test MSE was computed as a data property, before any model result on Siena existed.

### Why it was silent

Nothing throws. The grid would run for weeks and the Siena column would read "PCA 0.000, every
network above it", which looks like more evidence that PCA beats the nets, for a reason that has
nothing to do with the nets.

### The fix, and the guard

- Both profiles: `siena.sample_rate` 512 → 160. The loader already filtered each file at its own
  rate and converted afterwards (`nn::utility::resample_bandlimited`, anti-aliased; its test
  `resample_gtest` checks 512 → 160 drops a 100 Hz tone and keeps a 30 Hz one), so the change is
  configuration only. A Siena window now lasts 1.6 s, as an eegmmidb one does.
- `Meeting01EegBand.hpp` holds the band and `eeg_window_degrees_of_freedom`;
  `Meeting01Config::validate()` (`check_eeg_windows`) refuses any EEG dataset in
  `evaluation.datasets` whose window holds no more than its latent, and one with no
  `sample_rate`. **Loud**, at start-up, before the ~26 min a Siena fold spends reading its EDF
  files. Tests: `EegWindowCapacity.*`, `Meeting01ConfigValidation.RefusesAnEegWindowTheLatentCanCarryWhole`
  and its neighbours, `ProductionProfiles.EveryEegWindowLastsAsLongAndHoldsMoreThanItsLatent`.
- `meeting01_results.py`: `RESULTS_FORMAT = 13`. `READS_WITHOUT_ANN_SHARE` = {11, 12, 13}, because
  FSDD, AudioMNIST and eegmmidb did not change, but `check_results_format` refuses a Siena fold
  older than `SIENA_WINDOWS_FROM` (13) even through `accept`.

### Smaller things the same smoke showed (not changed)

- Siena fold 0 has 320 test windows, not 1500: the per-recording cap (40) times its 8 test
  recordings binds first. The paper says "at most"; the primary statistic is per subject, so 200
  windows for one subject and 40 for another do not change the weights.
- 2 of 1000 fold-0 training windows are flat (subject 7, recording 25: the raw signal is constant
  there and the z-score turns it into zeros).
- Building one Siena fold's split takes ~26 min (job 5321565: 00:49 → 01:15), about 2.6 h over
  the six folds.

## The review's figures F1, F3 and F5 (2026-11-10)

### The problem: three claims the paper argued in words

The visual reviewer (`review/review_visual.md`, rulings `ruling_visual.md` and
`ruling_visual_round4.md`) asked for three things to be **drawn**, because prose let a reader
take them on trust:

| Figure | The claim it has to show | What the ruling required |
|---|---|---|
| F1 | a LIF under constant current is a staircase, not a clip, and how often codes sit at 0 or 1 | each end (0 and 1) separately, both datasets |
| F3 | when a spike-fed first layer can be cheaper at all | the *corrected* curve (Poisson generator included), the recurrent transform marked, EEG widths too |
| F5 | the design study with its dispersion, and the T1 check | per-seed spread, T1 regenerated on clean windows |

### F3 in one example: why a spike is not cheaper here

Take the FSDD winner's first layer, 256 samples into $w_1 = 59$ units.

```
ANN-AE first layer, once:   256 x 59 MACs + weight reads + bias + leaky ReLU   = 409.5 nJ
spike-fed, per input spike: 59 targets x (add 0.9 + int add 0.1
                             + weight read ~26 pJ + potential read 10 + write 10) ~ 2.8 nJ
```

So the spike stage wins only below ~409.5 / 2.8 ≈ 150 spikes per window, i.e. about
**0.6 spikes per sample** (less once the Poisson generator and the LIF's per-step leak are
charged, and less at larger $T$, because those per-step costs grow with $T$):

```
theta/M at break-even   T=2    T=4    T=8    T=16   T=28   T=32
Poisson, FSDD w1=59     0.60   0.58   0.54   0.47   0.35   0.31
recurrent, FSDD w1=59   0.59   0.55   0.48   0.33   0.11   0.04
Poisson code emits      p_bar x T with p_bar = 0.50 (FSDD), 0.44 (EEGMMIDB) -> 0.87 already at T=2
latency code emits      exactly 1
```

The min–max scaling of every z-scored window puts the mean firing probability near one half,
so a Poisson code is never sparse enough and a latency code never is. Only the recurrent
transform, whose own threshold and decay set its spike count, can land below the curve.

**How the numbers stay tied to the harness.** The curve is drawn in Python
(`first_stage_energy_nj` / `break_even_spikes` in `meeting01_results.py`), a port of
`add_dense_fc`, `add_spiking_fc`, `add_lif`, `encoding_energy` and
`architecture_transform_energy`. Two tests pin the **same three totals** (409.5424…, 796.4763…,
818.6599… nJ): `MemoryAwareEnergy.FirstStageOfTheBreakEvenFigure` in `parameter_count_gtest.cpp`
and `09_meeting01_energy_breakeven.py --self-test`. Change either side and one of them fails
(loud); without the pair the figure would drift from the harness silently.

The hidden LIF's own output spikes are not charged, so each break-even is an **upper bound**:
the claim "a spike only wins below this" can only get stronger.

### F1: the ladder, and a bug the self-test caught

Under a constant current $I$ a hard-reset LIF ($v \leftarrow \beta v + I$, spike if $v > V_{th}$)
fires every $k$ steps, so its time mean takes the values $1, 1/2, 1/3, \dots$ and **nothing
between 1/2 and 1**: $I > V_{th}$ fires at every step, and any smaller current needs at least
two steps. The panel draws it at the direct winner's trained $V_{th}=0.85$, $\beta=0.91$
(FSDD D28, mean over 4 seeds), beside the clamp and the sigmoid of the design study.

The first version of `lif_rate(…, steps=None)` looped "until $v > V_{th}$". At the boundary
current $I = V_{th}(1-\beta)$ (plus rounding), the potential converges to a floating-point value
equal to $V_{th}$, never above it, so the loop never ended. The self-test's sweep hit exactly
that point and hung (silent: no error, just no return). The loop now stops when $v$ stops
rising, which in the same arithmetic means the neuron never fires.

### Where they come from

| Figure | Generator | Inputs |
|---|---|---|
| F1 `paper_design_lif_figure.tex` | `07_ --report` `lif_figure` | `results/meeting01_design` rows (trained $V_{th}$, $\beta$, shares) |
| F5 `paper_design_figure.tex` | `07_ --report` `dots_figure` | the same rows + the harness's test MSE from the pre-validation |
| F5 `paper_t1_figure.tex` | `05_ --report --out-root results/meeting01_t1_format11` | the format-11 T1 (`results/meeting01_t1` is the stale format-9 run and is refused) |
| F3 `paper_breakeven*.tex` | `09_ --report` | the grid's T range, SNN-AE winners' first widths, training windows ($\bar p$) |
| F3 bars `paper_loso_energy_bars.tex` | `02_` `write_energy_bars` | the grid's comparative rows: $E$ and `energy_nj_encoder` (Table energy's means) |
| F6 `paper_loso_learning_figure.tex` | `10_ --report` | the grid's events (final fits' per-epoch training loss) and `train_mse` |

F7 (forest plot) is in. The reviewer's F3 mock-up split the bill into five blocks (first layer,
LIF, to latent, time mean, decoder); the harness logs only two sides (`energy_nj_encoder` and the
rest), so the panel draws those two rather than re-deriving five in Python, which a second port
of the energy model would let drift from the C++ silently.

### F3 bars and F6 from the grid of record (2026-11-11)

**Where the energy goes.** On every dataset the SNN-AE's decoder side costs what its control's
does (ratio 1.00: the decoder is the same analog network), and its encoder side 7.9 to 14 times.
So all of the SNN-AE's extra energy, to the nearest percent, is spent before the latent:

```
                 E (nJ)   encoder side   decoder side        (headline folds, mean over winners)
FSDD   SNN-AE     5551        4922            629
       ANN-AE     1252         623            629
Siena  SNN-AE     8484        7895            589
       ANN-AE     1173         584            589
```

`\energySplit` states this; `energy_split()` in `02_` says "all" only when the share rounds
to 100 % on every dataset, adds no share at all when the SNN-AE is the cheaper one, and waits
("$-$") until every paper dataset has rows, as `\energyVsControl` does.

**Fit gap, not generalization gap (V004).** The question: the SNN-AE errs more on held-out
groups, but does it already err more on the windows it trained on? Paired by (fold, run) on
the headline folds, `train_mse` (final network, eval mode, training windows) against test MSE:

| Dataset | Pairs | Train gap | Test gap | Share | Pairs with train gap > 0 |
|---|---|---|---|---|---|
| FSDD | 20 | 0.056 | 0.051 | 109 % | 20 |
| AudioMNIST | 30 | 0.034 | 0.039 | 88 % | 28 |
| EEGMMIDB | 20 | 0.088 | 0.110 | 80 % | 20 |
| Siena | 30 | 0.092 | 0.102 | 90 % | 30 |

80 to 109 % of the held-out gap is already there on the training set: the SNN-AE fits worse,
and the test gap is mostly that fit gap carried over. What the curves cannot say is why --
whether the spike code cannot represent a better fit or surrogate training does not find it;
the paper says so. `10_` refuses (asks for the paragraph to be rewritten, not softened) if the
train or test gap is not positive on some dataset.

The curves need the events (`*_events.jsonl`), which are not committed (size); the figure file
in the paper's `data/` is. The final fits are `config_end` events with role `snn_final` /
`ann_final`; `10_` refuses a final fit trained twice (a resumed task), an epoch hole, or a
count that is not one per run. GA genomes do repeat config ids (the same genome drawn twice in
a search); they are not final fits and are ignored.

## Grid 5321956 superseded: one candidate pool per seed, and a cap that ended the control (results_format 14, 2026-11-11)

### The problem: six "searches" that were one

The grid ran 24 (dataset, fold) tasks, each with 5 seeds, and each (fold, seed) runs its own
NSGA-II search. The paper reads that as 120 searches, one per fold and seed. They were not:
the GA's random generator was seeded with the **run seed alone** (`std::mt19937 rng(base_seed)`
in `run_ga_search`), so seed 42 drew the same initial population on every fold of every dataset.
The offspring only diverge when the folds rank the parents differently. Measured in the archived
grid (`results/meeting01_grid5321956_format13/`, the `candidates` of each model-selection
manifest), seed 42, shared genomes out of ~46:

```
             fsdd f0  audiomnist f0  audiomnist f2  eegmmidb f0  siena f0
fsdd f0        47          42             47             0          0
eegmmidb f0     0           0              0            45         29
```

Speech and EEG share nothing only because the width floor (`d+1`: 17 vs 65) differs. Within a
modality one seed evaluated one candidate pool and each fold re-ranked it on its own validation
group. That is **not leakage**: no fold saw another's validation or test data. But the folds'
selections were not independent draws of "the search". The same winner genome came back over
and over (seed 42: 18 of 24 tasks picked one genome, 6 distinct winners in all). This failure
is **silent**: every manifest looked right, and only comparing candidate lists across folds
shows it.

### The second problem: the cap, not the data, ended the control

| | final fits that ran to 30 epochs |
|---|---|
| ANN-AE, EEGMMIDB | 30 of 30 |
| ANN-AE, Siena | 30 of 30 |
| SNN-AE, EEGMMIDB / Siena | 24 / 21 of 30 |
| ANN-AE, FSDD / AudioMNIST | 5 / 8 of 30 |

So on EEG, limitation (vii) ("the cap binds more on LIF") was false. The control was the one
cut short, so the gap was probably *understated*. The budget test had already run up to 60
epochs on the development folds, and **no** training there reached 60 (latest best epoch: 45).

### The fix

| Change | Where | What stays |
|---|---|---|
| gene draws from `search_stream_seed(run seed, "<dataset>_fold<k>")` (FNV-1a of the stream, then `std::seed_seq`; both fixed by definition, unlike `std::hash`) | `Meeting01GaSearch.hpp`; `GaSearchConfigT::stream` set at all 4 call sites in `Meeting01Experiment.cpp` | every training still uses the run seed |
| an empty stream **throws** | `search_stream_seed` | — |
| `training.epochs` 30 -> 60 | `meeting01-loso.json` | the pre-validation profile keeps 30, the run it records (declared in `PrevalidationDiffersFromTheGridOnlyWhereDeclared`) |

`Meeting01GaSearch.EachFoldDrawsItsOwnPopulation` checks three things. Another fold, another
dataset or another seed shares none of `fsdd_fold0`'s 8 initial genomes. The same stream
reproduces them. And `search_stream_seed(42, "fsdd_fold0") == 318140021` is pinned, so a change
of the derivation fails loudly instead of quietly changing every search.

### What the superseded run said, and why it is kept

Read before the rerun was decided, so the rerun is *not* blind. The author chose
(2026-11-11) not to report the first run in the paper; this page and the archive are its
record. PCA erred least on all four datasets; the SNN-AE erred more than its control
everywhere (group level, Holm, all intervals excluding zero: +0.027 FSDD, +0.030 AudioMNIST,
+0.108 EEGMMIDB, +0.080 Siena); it needed 9-12x the control's energy, under every repricing;
Poisson coding was selected almost everywhere. The archive keeps every fold file and, in
`paper_data/`, the tables `02_`/`04_` made from it, so the two runs can be compared once the
format-14 grid is in.

## Grid 5322464 (results_format 14, 2026-11-11), superseded on 2026-12-25

Superseded by [the format-15 run](#the-grid-of-record-jobs-5415096-5415119-results_format-15-2026-12-25): its
ann-ae rows do not reproduce. Archived in `results/meeting01_grid5322464_format14/`, with the paper
data it produced in `paper_data/`.

24/24 tasks `COMPLETED 0:0`, all at revision `5c1eacc4/3c7cd364f8df`, 3h08 to 5h43 each,
reconciled, nothing left in `/store`. Synced to `results/meeting01/` (moved since), then `03_` -> `02_` ->
`04_`.

### Did the two fixes take?

| Check | format 13 (5321956) | format 14 (5322464) |
|---|---|---|
| candidates shared by two searches of one seed, same modality (660 pairs) | median 19, max 47 | **0**, max 0 |
| final fits that ran to the epoch cap (of 240) | 148 (at 30) | **3** (at 60) |

### What it found (headline folds)

| | FSDD | AudioMNIST | EEGMMIDB | Siena |
|---|---|---|---|---|
| SNN-AE − control, test MSE (group level, Holm) | +0.051 | +0.039 | +0.110 | +0.103 |
| its 95% interval | [0.018, 0.084] | [0.035, 0.042] | [0.104, 0.116] | [0.097, 0.109] |
| control − PCA | +0.054 | +0.045 | +0.112 | +0.103 |
| SNN-AE energy / control's | 4.4 | 6.8 | 7.0 | 7.2 |

PCA erred least everywhere; the SNN-AE erred more than its control everywhere and needed more
energy under every repricing. Same orderings as the superseded run; the gap grew on every
dataset, most on Siena (+0.080 -> +0.103), as expected once the control was no longer cut at
30 epochs.

### Every sentence about it is generated

The abstract, Results and conclusion state these numbers only through macros whose generator
first checks the claim around them, and refuses (loud) if the data do not support it:

| Macro file | Generator | Refuses when |
|---|---|---|
| `paper_loso_findings.tex` (`\sig*`) | `04_` `findings()` | a gap is not significant on some dataset; PCA does not beat both autoencoders on some dataset; the gap stops being significant with the development folds in |
| `paper_loso_energy_verdict.tex` (`\energyVsControl`) | `02_` `energy_vs_control()` | never: it writes whichever ordering holds, and says when it is not the same on every dataset and repricing |

### F3 now reads the grid

`09_meeting01_energy_breakeven.py --report` reads `results/meeting01` (was the format-11
pre-validation): every SNN-AE winner's first width on the headline folds of all four datasets,
and p_bar on their **training** windows (the author's choice: no test statistic in the figure).
It draws each dataset's median width and checks its claims over every width. New: on the
narrowest winner (w1 = 17) at T = 32 even the Poisson stage is dearer than the analog layer with
zero input spikes, so its break-even is "none" there, like the recurrent transform's.

## The control's starting weights were not seeded (results_format 15, 2026-12-25)

**The problem.** A run is repeatable only if everything random in it comes from the run seed. The
window order, the Poisson draws and the SNN-AE's weights did. The ann-ae's weights did not:
`make_ann_twin_cfg` left `AutoencoderConfig::initializer_seed` unset, and the builders then draw from
`std::random_device`. The failure was silent: each run trained normally and gave a plausible error,
only not the same one twice.

**How it was found.** The window-length study re-ran one cell of the grid (FSDD, fold 2, 256
samples) to check that the same program gives the same numbers:

| Network | Second run against the grid of record |
|---|---|
| SNN-AE | identical, all 5 runs and all 10 703 logged epochs |
| ann-ae | different from epoch 1; test MSE up to ~1 % away (e.g. 0.754469 against 0.751189) |

**What it does and does not affect.** The weights were still random and still independent between
runs, so format-14 comparisons are not biased; they cannot be reproduced. The SNN-AE, the windows,
the architectures and the energy are unchanged. The thesis's ANN-AE has its own code path and was
always seeded.

**The fix.** `make_ann_twin_cfg(cfg, encoder_widths, init_seed)`: the seed has no default, so a caller
cannot forget it. `AnnTwin.TheSeedFixesTheStartingWeights` checks that one seed gives one network and
two seeds give two. `kResultsFormat` is 15 and the readers refuse 14, so the two never mix in one
table.

## One job per repetition (`--repeat`, 2026-12-27)

**The problem.** A fold is 5 repetitions, one after the other. With windows of 1024 samples that was
estimated at 20 to 36 h, more than the one-day queue of GridUnesp allows, and the queue for longer
jobs had started nothing for days.

**Why a repetition can run alone.** No random sequence goes from one repetition to the next. Each one
creates its generators again, from its own seed:

| | one sequence for all (not what we do) | what the program does |
|---|---|---|
| repetition 1 | seed 42, from the start | seed 42, from the start |
| repetition 2 | goes on where 1 stopped | seed 43, from the start |
| repetition 3 | goes on where 2 stopped | seed 44, from the start |
| repetition 3 alone | other numbers | the same numbers |

**The trap.** The draw of the windows uses seed 42 (`experiment.seed`) in *every* repetition, so that all
of them train and test on the same data. Running repetition 3 as "a run with seed 44" would therefore
change the data too, silently. That is why there is an option: `--repeat 3` keeps 42 for the data and
gives 44 to the rest.

**The files.**

```
job of repetition k  ->  results/meeting01_window_parts/<fold>/run<k>/   whole, or absent
last job of the fold ->  11_meeting01_window_join.py  ->  results/meeting01_window/<fold>_*
```

A part appears under its final name only when it is complete, so a job cut in the middle can be sent again.
The joining script compares the windows and the split byte by byte, and refuses parts of two programs or
two configurations. The joined fold has the files one job would have left. Two things are made again: the
means of the publication table (from the exact values in the event logs) and the opening and closing lines
of the event log.

**Checked** on 2026-12-27 with fewer windows and trainings (1024 samples, fold 2 of FSDD and of EEGMMIDB):
the program from before the change, the new one with the 5 repetitions together, and 5 runs of the real job
script joined. The 27 files of each base are equal in every digit; only clock readings differ.

## The grid of record: jobs 5415096-5415119 (results_format 15, 2026-12-25)

24/24 tasks `COMPLETED 0:0`, all at revision `7ba82ea6+dirty/c227e8e38e5b`, 2h25 to 4h26 each, one job
per (dataset, fold), sent with the command centre (`run.sh jobs submit loso`). Then `03_` -> `02_` ->
`04_` -> `09_` -> `10_`.

### Did the fix take?

| Check | Result |
|---|---|
| SNN-AE rows against format 14 (120) | identical in every column except the two timings |
| ann-ae rows against format 14 (120) | errors and silent share differ, as expected; energy and sizes identical |
| FSDD fold 2 run twice with format 15 (grid task and window-study task 24, two jobs) | 10 of 10 rows and 10 822 of 10 822 logged epochs identical, **ann-ae included** |

### What it found (headline folds)

| | FSDD | AudioMNIST | EEGMMIDB | Siena |
|---|---|---|---|---|
| SNN-AE − control, test MSE (group level, Holm) | +0.050 | +0.038 | +0.109 | +0.102 |
| its 95% interval | [0.015, 0.085] | [0.034, 0.042] | [0.104, 0.115] | [0.096, 0.108] |
| control − PCA | +0.055 | +0.045 | +0.112 | +0.104 |

Every difference moved by less than 0.002 from format 14 (most on Siena, 0.0017) and no verdict changed: PCA errs least, the
SNN-AE errs more than its control on the four datasets. The energy ratios are the ones of format 14.

## See Also

- [LSTM and BPTT](../Concepts/LSTM-and-BPTT.md) - Theory
- [SNN and Surrogate Gradients](../Concepts/SNN-and-Surrogate-Gradients.md)
- [Autoencoders](../Concepts/Autoencoders.md)
- [Wave Processing](../Core/Wave.md)
- [Training](../Core/Training.md) - Progress bars

## References

[1] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735

[2] A. Graves, "Generating sequences with recurrent neural networks," arXiv preprint arXiv:1308.0850, 2013. [Online]. Available: https://arxiv.org/abs/1308.0850

[3] FSDD Dataset: https://github.com/Jakobovski/Free-Spoken-Digits-Dataset
