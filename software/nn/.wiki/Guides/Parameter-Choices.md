# Parameter choices: a test that chooses a value makes its dependents run again

## The problem

The preliminary study was run with windows of 256 samples. The `window` test repeats it with 64, 128,
512 and 1024. Suppose 128 wins in one fold and nobody runs the main comparison again: the thesis would
say "128 is the best length" and print errors measured with 256. The PDF compiles, every test passes,
and nothing says the two sentences disagree. It is a silent failure.

## The guarantee

`scripts/pipeline/parameter_decisions.py` compares two things that are both written by programs:

```
  test (window, pfneuron, pfae)           experiment that uses the parameter (loso, perfold, ...)
        │ its report script                          │ each run records its own configuration
        ▼                                            ▼
  results/decisions/window.json              ..._split_manifest.json / ..._summary.json
  fsdd/fold2: window_size = 128              fsdd/fold2: window_size = 256
        └────────────────────┬───────────────────────┘
                             ▼
              rerun: "window_size 256, chosen 128"
```

| State | Meaning | Does it stop the tables and the numbers of the text? |
|---|---|---|
| `open` | the test has not chosen yet | no |
| `ok` | every cell ran with the chosen value | no |
| `rerun` | some cell ran with another value | **yes** |
| `gap` | some cell has no choice: the test has to cover it | **yes** |

A cell is the smallest piece that gets its own choice: one fold of one base (`fsdd/fold2`), or one
fold of one repetition of a network (`coretto2017/voice/dependent/dsnn/rep0/fold0`).

Who asks: `thesis_build_text_numbers.py` (every number of the thesis) and
`02_meeting01_build_loso_paper_data.py` (the paper's tables) refuse to run; the command centre paints
a `rerun` in orange, "rodar de novo", and for a `gap` the test itself, "faltam 2 de 24 dobras", while the dependent waits; the CI runs `parameter_decisions.py --check`.

```bash
~/.venv/bin/python scripts/pipeline/parameter_decisions.py          # the state of every pair
```

## When the test itself ran the winner

The `window` test runs the whole protocol with every length, so a fold that chooses 128 already has its result. The main
comparison (256) does not run again: the tables read each fold from the run with its chosen length, and
`Dependent.test` tells this script where those runs are. The state is `ok` when one run of the cell has the chosen value.

In the thesis, the units that only score a network write it in each fold (`network`), because their profile does not
know which network the fold chose ([protocol, section 9](../Experiments/Thesis-Per-Fold-Protocol.md)).

## Adding a test that chooses a parameter

1. Add a `Decision` to `DECISIONS`: the parameters, and every result that depends on them, with the
   function that reads what each run recorded. Look for the dependents in the results, not from memory.
2. In the test's report script, write the rule in the docstring **before** reading any score, and call
   `write_choice(key, rule, cells, inputs, not_tested)`. The choice keeps a digest of its inputs: when
   they change, it is refused until the report runs again.
3. A value kept without measuring goes in `not_tested`, with the reason.
4. When one dependent sets something that all the others use, name it in `Decision.first`: it runs again before them. For
   `window` it is the calibration of the stopping threshold: the trainings made before it might have to run once more.
   The command centre then makes the others wait ("espera a calibração"); give it a name in `workflow.FIRST`.

## Pitfalls

- A run that does not record a parameter counts as the value the program had before the option existed
  (`before`). A program that starts to use another value has to record it, or it is reported again.
- `ok` says the values agree. It does not say the set of files is complete: the scripts that build the
  tables check that.
- Studies 07 and 08 (PyTorch) record no window. Before a new run, make them write `window_size`.

Tests: `scripts/testing/test_parameter_decisions.py` (made-up cases, and every reader over the
committed results).

## A number only counts beside the profile it was made with

**The problem.** The tables take the *name* of what ran (which extractor, which network) from the profile and the *number*
from the result. The two are joined by the file name. When a profile is written again after a choice and the old result is
still in the folder, the join still works, and the table says something false:

| | profile of today | result in the folder | the table said |
|---|---|---|---|
| `p01_cmp-ae_voice_dep` | ANN-AE, 5 encoder layers | made with 2 layers, EER 0.2859 | "5 layers: 0.2859" |

Nothing failed. It was found on 2026-12-29, before the table reached the thesis.

**The check.** `require_run_of_profile()` in `parameter_decisions.py` compares the configuration each summary recorded with
the profile, field by field. Only the repetition's name, its seed and the output folder may differ. `require_same_seed_rule()`,
which the programs that read thesis results call, runs it on every file; so do `thesis_cross_profile_significance.py`, which also
checks that `metrics.csv` and the summary give the same mean, and `thesis_build_text_numbers.py`, on every folder the thesis lists.

**What it does not see.** Two runs of the same profile by different versions of the program (inside one phase, the `.done`
marks of the job script refuse that), and a results folder copied away from its program, which has no profile beside it.

**Order.** `test_no_experiment_comes_before_a_choice_it_depends_on` (command centre) reads `DECISIONS` and fails when an
experiment of the guide does not wait for the step that makes a choice it depends on.
