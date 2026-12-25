# AGENTS.md — OpenCode guidance for nn project

## Build & Test Commands

```bash
# Using CMake presets (recommended)
cmake --preset=max-performance
cmake --build --preset=max-performance -j$(nproc)
ctest --test-dir out/build/max-performance --output-on-failure -j4

# Alternative: manual build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -j4

# Format check
clang-format --check src/**/*.cpp src/**/*.hpp include/**/*.hpp
```

## Critical Conventions

- **Language**: C++20, Linux only
- **Build**: CMake + preset `max-performance` (O3 + LTO + march=native)
- **Tests**: GoogleTest, run via `ctest` or ninja test targets
- **Formatting**: `.clang-format` in repo root; run `clang-format -i` before committing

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

## Directory Ownership

| Path | Purpose |
|------|---------|
| `src/core/` | Core library (layers, tensor, optimizers, dataLoaders) |
| `src/experiments/<name>/` | One binary per experiment (`thesis`, `meeting01`, `paraconsistentGA`, …), each with `lib/include`, `lib/src`, `profiles/`, `tests/` |
| `src/demos/` | Standalone demo applications |
| `include/` | Public headers, included without prefix (`"tensor/Tensor.hpp"`); there is no `include/nn/` |

## Important Gotchas

1. **Logging**: Use `nn::logging::Logger` (`NN_LOG_INFO`, `NN_LOG_ERROR`, etc.). Avoid `std::cout`/`std::cerr` in core code.
2. **MAT I/O**: All direct `matio` reads must be serialized. Use `BatchPrefetcher` to avoid concurrent reads.
3. **Header guards**: Some files use `#pragma once`, others use `#ifndef`. Don't change existing style.
4. **State I/O**: `include/io/StateIO.hpp` saves/loads state dicts; `include/serialization/` holds `NnSaver` and `NetworkSerializer` (`.npz`).

## Key APIs

- `nn::Tensor` — main tensor type
- `nn::layers::Linear`, `Leaky`, `ReLU` — core layers
- `nn::optimizers::Adam`, `SGD` — optimizers
- `model.state_dict()` / `model.load_state_dict()` — PyTorch-like serialization
- `optimizer.step()` / `optimizer.zero_grad()` — standard optimizer interface

## Testing

- Tests live in `src/core/*/tests/` or `src/experiments/<N>/tests/`
- GTest files typically named `*_gtest.cpp`
- Run specific test: `ctest --test-dir build -R <test-name>`

## OpenCode Skills Available

- `logging` — enforces `nn::logging::Logger` usage
- `build-test` — deterministic CMake/Ninja build patterns
- `nn-core-usage-enforcer` — reuse existing core abstractions
- `patching` — focused edit workflow with compile/test validation

## Existing Documentation

- **Wiki** (comprehensive): `.wiki/` directory - See `.wiki/Home.md` for table of contents
- Full guidance: `.github/copilot-instructions.md`

## Thesis writing & visual explanation

- **Reviewing a text (chapter, section, abstract, paper) follows `.claude/commands/item-review.md`**: read it all, verify each finding, ask one question per item (current text, new text, why, what is lost; recommended option first), apply only what was approved, then compile, check and report in a table. Commit only when asked.
- Brazilian Portuguese prose follows `.claude/commands/clear-portuguese-writing.md` and `.claude/commands/didactic-explanation.md` (subject-first direct order, old-before-new, active defining verbs, no speculative detours).
- Preferred conceptual diagram & explanation style (model: `documentation/00-thesis/monography/images/researchQuestion4.pdf`, approved 2026-12-19): left-to-right numbered causal/experimental flow (`1. setup fixo → elemento compartilhado → 2a/2b ramos contrastados → métrica/diferença final`), filled with concrete real thesis examples inside rounded color-coded Okabe-Ito chips (never abstract placeholders like `E1..E10` or disconnected flat rows), explicitly showing what stays fixed vs. what varies, a 1-line bottom takeaway, and placing each figure directly beside its own question/topic rather than bundling multiple questions into one figure.