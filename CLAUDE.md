# doutorado — Claude Code instructions

## Code intelligence MCP

`code_intelligence` is the default tool for code in this repo (C++ via clangd, Python):
locating code (`search_text`, `inspect`), impact questions (`impact`, `context_for_task`),
validated edits (`plan`/`task`) and build/test diagnosis (`diagnose`, `run_tests`), in place
of whole-file reads and raw logs. Its server instructions give the workflow; the
`prefer-code-intelligence` hook blocks Grep/find/ctest/`cmake --build` on the source tree
(a `# raw-*-ok` marker allows a deliberate exception) and nudges on whole-file reads. A heuristic (name-matched) "0 callers" is not evidence of dead code: a `run`
method once matched 0 callers by name and was called everywhere.

## Python environment: shared `~/.venv`

The machine has ONE Python env, `~/.venv`, shared by every project. Never create a
venv/conda env (`python -m venv`, `uv venv`, `virtualenv`, conda/mamba), including
the `.venv` older docs mention. `software/nn` uses `$HOME/.venv`: CMake
(`cmake/VendorPythonEnv.cmake`, `cmake/VendorMatplotlibCpp.cmake`) installs
`scripts/requirements.txt` + numpy/matplotlib into it at configure time and refuses
(FATAL_ERROR) to delete or recreate a broken shared venv — keep that guard. Scripts
run `~/.venv/bin/python` (fallback `python3`). Install extra deps with
`~/.venv/bin/pip`; torch is the CPU build. Version conflict → ask the user. The
GridUnesp cluster follows the same rule: one `~/.venv` there.

## Working directory

Most work happens in `software/nn/`. Detailed CLAUDE.md there covers: build system, module contract, SNN invariants, tensor shapes, serialization, test conventions, wiki maintenance.

Run cmake/ctest from `software/nn` — presets and paths are relative to that dir.

## Scope constraints

These were removed from the project's scope; they are not goals or deliverables:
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
software/command_center/   the author's window/CLI for every command and the GridUnesp jobs (README there).
                     It finds new scripts by itself: keep a usage line in each script's header.
software/experiment_microscope/, software/efficient_nn_lab/   inspection GUI; lecture demos
.claude/
  commands/          slash commands (ML, C++, SNN, research skills)
  hooks/             expensive-experiment-guard, prefer-code-intelligence,
                     wiki-sync-reminder, completion-gate-reminder
```

## Formulas and numbers are verified with SymPy/NumPy

Every formula and numeric example written into the thesis, papers, wiki or study notes is
checked before it is presented, because a wrong number there ends up in a publication:
- identities and derivations with SymPy;
- every number with NumPy (`~/.venv/bin/python`);
- every example recomputed from the rounded values the text prints;
- quantities that come from the code or the data checked against the code or recomputed from the base.

One OK/FAIL line per claim. A FAIL is fixed before anything is shown.

## Explanations are didactic

Any answer to "what does X mean / why is this like this", any wiki page, and any rationale
comment follows `/didactic-explanation`: problem before definition, one concrete example
with real numbers, the structure drawn rather than described, confusable pairs contrasted
side by side, and the failure mode named as loud or silent. If the user asks twice, the
first answer failed — rebuild it from first principles instead of rephrasing.

Reference page: `software/nn/.wiki/Concepts/Time-Steps.md`.

## Thesis writing & visual explanation

- **Reviewing a text (chapter, section, abstract, paper) follows `.claude/commands/item-review.md`**: read it all, verify each finding, ask one question per item (current text, new text, why, what is lost; recommended option first), apply only what was approved, then compile, check and report in a table. Commit only when asked.
- **Portuguese is thought in Portuguese**: every Brazilian Portuguese text a person reads (thesis, papers, chat, window notices, buttons, error messages) is composed directly in Portuguese, never written in English and translated. Reasoning may be in English (rule THINK_THE_SENTENCE_IN_PORTUGUESE of `.claude/commands/clear-portuguese-writing.md`).
- **No concept or variable comes from nowhere**: before its first use, the text says which question it answers, what it is, how it is calculated and what its values mean (rule NOTHING_FROM_NOWHERE of `.claude/commands/clear-portuguese-writing.md`).
- **The reader understands first**: besides correct results, the most important thing in the thesis and in any text is that the reader understands what is happening. A step that transforms data is shown step by step with one real example and its sizes (how many go in, how many come out, per what). A figure may take as many parts as it needs (rule READER_UNDERSTANDS_FIRST of `.claude/commands/clear-portuguese-writing.md`).
- **Numbers are generated, never typed**: every numeric element of a text (results, counts, parameters, table cells, terms of equations, numbers in captions and figures) comes from a program that reads its source, and enters the thesis as `\tn{key}`; a count written as a word is checked by a CLAIMS entry. Typing it and checking it afterwards is not enough (rule NUMBERS_ARE_GENERATED_NEVER_TYPED of `.claude/commands/clear-portuguese-writing.md`).
- **No generic references**: each sentence, caption and figure box is understood alone. Write the thing itself, never a pointer ("os passos 5 e 6", "o mesmo teste", "outra cópia", "testes à parte") (rule SAY_IT_DO_NOT_POINT_AT_IT of `.claude/commands/clear-portuguese-writing.md`).
- Brazilian Portuguese prose follows `.claude/commands/clear-portuguese-writing.md` and `.claude/commands/didactic-explanation.md` (subject-first direct order, old-before-new, active defining verbs, no speculative detours).
- Preferred conceptual diagram & explanation style (model: `documentation/00-thesis/monography/images/researchQuestion4.pdf`, approved 2026-12-19): left-to-right numbered causal/experimental flow (`1. setup fixo → elemento compartilhado → 2a/2b ramos contrastados → métrica/diferença final`), filled with concrete real thesis examples inside rounded color-coded Okabe-Ito chips (never abstract placeholders like `E1..E10` or disconnected flat rows), explicitly showing what stays fixed vs. what varies, a 1-line bottom takeaway, and placing each figure directly beside its own question/topic rather than bundling multiple questions into one figure.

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
| `/didactic-explanation` | Any explanation, wiki page, or "why" comment |
| `/item-review` | Review of any text the author owns: one verified question per item, applied after the answer |
| `/clear-portuguese-writing` | Any Brazilian Portuguese prose for a reader (thesis, papers, review): sentence order, verbs, one term per concept |
| `/agent-performance-enforcer` | End-of-task gates |
| `/validation-sequencing-enforcer` | Fastest-first validation |

## Wiki maintenance rule

After any layer, loss, optimizer, or training feature change: update `.wiki/Core/` and `.wiki/References.md`. The `wiki-sync-reminder` hook prompts this after every source edit.

## CI

`.github/workflows/ci.yml` — runs on push/PR. Uses cmake + ninja + clang-tidy + cppcheck. Check CI before marking work done.
