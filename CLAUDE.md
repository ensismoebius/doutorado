# doutorado — Claude Code instructions

## Code intelligence MCP (default, not skill-gated)

`code_intelligence` (auto-loaded skill at `.claude/skills/code-intelligence/`) is
persistent and incremental — prefer it over `Read`/`grep`/raw `git`/raw
`cmake`/`ctest` for anything about the code itself, whenever it saves tokens,
in ANY task, not only when a specific skill below is invoked:
- Locate: `find_symbol` / `search_text` / `list_symbols` (each hit tagged with its enclosing symbol — replaces `grep`/`find` for indexed files)
- Read narrow: `get_source_range` / `symbol_source` / `outline_symbol` — never a full-file `Read` when a symbol or range answers it
- Structural pattern (shape, not text): `ast_search` / `ast_replace` — `foo($A, $B)` matches a 2-arg call regardless of formatting; a regex asked for the same distinction either over- or under-matches
- Impact: `find_references` / `find_dependencies` — tagged `"exact"`/`"heuristic"`; never read a heuristic "0 callers" as dead code
- Quality/edit: `get_violations` / `rank_symbols` / `rename_symbol` / `replace_symbol` / `insert_lines` — hash-gated, refuses on a stale target instead of guessing
- Build/test/repo state: `run_build` / `run_tests` / `run_lint` / `run_format` / `git_status` / `git_log` / `git_blame` / `git_diff_stat` / `compare_baseline` — structured results instead of raw log/diff text

## Python environment: shared `~/.venv` (PERMANENT)

The machine has ONE Python env, `~/.venv`, shared by every project. Never create a
venv/conda env (`python -m venv`, `uv venv`, `virtualenv`, conda/mamba) — not even
the `.venv` older docs mention. `software/nn` uses `$HOME/.venv`: CMake
(`cmake/VendorPythonEnv.cmake`, `cmake/VendorMatplotlibCpp.cmake`) installs
`scripts/requirements.txt` + numpy/matplotlib into it at configure time and refuses
(FATAL_ERROR) to delete or recreate a broken shared venv — keep that guard. Scripts
run `~/.venv/bin/python` (fallback `python3`). Install extra deps with
`~/.venv/bin/pip`; torch is the CPU build. Version conflict → ask the user. The
GridUnesp cluster follows the same rule: one `~/.venv` there.

## Working directory

Most work happens in `software/nn/`. Detailed CLAUDE.md there covers: build system, module contract, SNN invariants, tensor shapes, serialization, test conventions, wiki maintenance.

**Always `cd software/nn` before cmake/ctest commands** — presets and paths are relative to that dir.

## Scope constraints (permanent)

Do NOT treat these as active goals or mention as deliverables:
- Own database creation — removed from scope 2026-05-12
- FAMERP partnership — removed from scope 2026-05-12

## Expensive experiment guard

Long-running commands (full pipeline, `timeout 600+`, `01_meeting01_run_loso.sh` (potentially months; `01_meeting01_run_article_profiles.sh` was deleted 2026-09-23 along with the leakage-prone `article-*.json` profiles it ran)) require explicit confirmation. Add `# CONFIRMED` to the command or set `EXPERIMENT_CONFIRMED=1`. The `expensive-experiment-guard` hook blocks unlabeled runs.

## Repo structure

```
software/nn/         C++20 SNN/ML framework — primary codebase
  CLAUDE.md          Full technical rules (build, layers, SNN, tests, wiki)
  .wiki/             Documentation wiki
  include/           Backend-agnostic public headers
  src/               Implementation (core/) + named experiments (thesis, meeting01, paraconsistentGA, ...)
  results/           Experiment outputs (the only results folder; results/thesis/ is the thesis of record)
  scripts/           Python + bash analysis scripts
AGENTS.md            OpenCode guidance (build commands, conventions)
notebooks/           Jupyter notebooks (audio features, neuron maths prototypes)
documentation/       Thesis, papers, presentations, reading library (see documentation/README.md)
software/experiment_microscope/, software/efficient_nn_lab/   inspection GUI; lecture demos
.claude/
  commands/          33 slash commands (ML, C++, SNN, research skills)
  hooks/             PreToolUse: expensive-experiment-guard
                     PostToolUse: wiki-sync-reminder, completion-gate-reminder
```

## Formulas and numbers are verified with SymPy/NumPy (PERMANENT)

Every formula and numeric example written into the thesis, papers, wiki or study notes is
checked before it is presented:
- identities and derivations with SymPy;
- every number with NumPy (`~/.venv/bin/python`);
- every example recomputed from the rounded values the text prints;
- quantities that come from the code or the data checked against the code or recomputed from the base.

One OK/FAIL line per claim. A FAIL is fixed before anything is shown.

## Explanations must be didactic (PERMANENT)

Any answer to "what does X mean / why is this like this", any wiki page, and any rationale
comment follows `/didactic-explanation`: problem before definition, one concrete example
with real numbers, the structure drawn rather than described, confusable pairs contrasted
side by side, and the failure mode named as loud or silent. If the user asks twice, the
first answer failed — rebuild it from first principles instead of rephrasing.

Reference page: `software/nn/.wiki/Concepts/Time-Steps.md`.

---

## Key skills available

| Skill | Use when |
|-------|----------|
| `/build-test` | CMake build + test patterns |
| `/snn-efficiency-optimizer` | SNN temporal overhead |
| `/snn-parameter-bounds-enforcer` | LIF/BPTT param safety |
| `/nn-core-usage-enforcer` | Reuse existing abstractions |
| `/gradient-flow-validator` | Backward pass correctness |
| `/checkpoint-versioning-enforcer` | Save/load compatibility |
| `/experiment-reproducibility` | Seed, config, output tracing |
| `/bibliography-verifier` | .bib entry correctness |
| `/state-of-the-art-code-reference-search` | Paper/method lookup |
| `/wiki` | Generate/update wiki |
| `/didactic-explanation` | **Always on** for any explanation, wiki page, or "why" comment |
| `/agent-performance-enforcer` | End-of-task gates |
| `/validation-sequencing-enforcer` | Fastest-first validation |

## Wiki maintenance rule

After any layer, loss, optimizer, or training feature change: update `.wiki/Core/` and `.wiki/References.md`. The `wiki-sync-reminder` hook prompts this after every source edit.

## CI

`.github/workflows/ci.yml` — runs on push/PR. Uses cmake + ninja + clang-tidy + cppcheck. Check CI before marking work done.
