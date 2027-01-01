# Where the Numbers of the Thesis Come From

## The problem

Chapter 2 once said that a constant inside the logarithm changes the cepstral coefficients by "at most 5 parts in 100 thousand".
Nobody could say which program had produced that 5. When the effect was finally measured, over every recording of both bases, it was
105.5 parts in 100 thousand. Nothing had failed: **a wrong number typed in a text is silent.**

So no number of the thesis is typed. Each one is written by a program, and two checks refuse the exceptions.

## The path of one number

```
thesis_parameters.toml ──┐
 (what was chosen)       ├──> a program ──> tables/thesis_numbers.tex ──> \tn{logfloor.rel.pct} ──> 0,11
results/thesis/*  ───────┘    (computes)     key  = value                 (in the chapter)          (in the PDF)
 (what was measured)
```

| Piece | File | What it answers |
|---|---|---|
| Parameters | `src/experiments/thesis/thesis_parameters.toml` | which values were chosen? |
| Numbers | `scripts/pipeline/thesis/thesis_build_text_numbers.py` | what does each `\tn{key}` print? |
| Record of origins | `results/thesis/derived_manifest.json` | was this table built from the files that are here now? |
| List of exceptions | `documentation/00-thesis/monography/typed_numbers_allowed.csv` | which typed numbers are accepted, and why? |

`\tn{key}` prints with a decimal comma, `\tnen{key}` with a decimal point (the abstract in English).

## The two halves of the parameter file

| Group | Changing a value means | Example |
|---|---|---|
| `[experiment.*]` | the experiments that used it must run again | the seed, the number of folds |
| `[report.*]` | only tables, tests and figures are computed again | the significance level |

If an `[experiment.*]` value does not match the stored results, the build of the numbers stops and names the experiments to re-run.
The command centre edits this file in its tab "Parâmetros". The C++ programs receive these values when they are
compiled: `scripts/lib/generate_thesis_parameters_hpp.py` writes `ThesisParameters.hpp` in the build folder, and CMake runs it again when the file
changes.

Most `[experiment.*]` values are also in the profiles, so a wrong one is noticed there. The constants compiled into the programs (pre-emphasis, number of
Bark intervals, threshold of the neurons) are in no profile. `results/thesis/compiled_parameters.json` keeps the values the stored results were made with,
and the build of the numbers compares the two. After a re-run with a new value, update that file in the same commit as the results.
Every run since 2027-01-01 also writes these values into its summary (`compiled_constants`). A program built before the file changed runs as usual;
the build of the numbers then stops at its results and names the value that differs.

## The record of origins

Each program that writes a table notes, while it runs, every file it opened and every file it wrote, with their hashes. Then

```bash
~/.venv/bin/python scripts/lib/derived_manifest.py --check
```

fails when a result, a parameter or a table changed after the table was built, when a result file was added, or when a chapter uses a
table that no program declared. Editing a table by hand fails too: the hash of the output no longer matches.

## The lock against typed numbers

`scripts/testing/test_no_typed_numbers.py` reads the chapters and the files they include, skips what is not a statement (labels, lengths,
file paths, drawing coordinates) and compares the rest with the list of exceptions.

| The test says | What to do |
|---|---|
| a number is not listed | create a key in the builder and use `\tn{key}`. List it only if it is a citation, a name, a formula, a unit or the input of an example |
| a row is stale | the sentence was removed or rewritten: delete the row, or run `scripts/lib/typed_numbers.py --refresh` |

`--refresh` updates and removes rows. It never adds one: a new exception is always a decision.

## Adding a number

1. Compute it in the builder (or in an analysis program whose output the builder reads) and give it a key.
2. Write the sentence with `\tn{key}`.
3. Run `scripts/pipeline/thesis/thesis_check_text_numbers.sh`, then the two checks above.

## Pitfalls

- **Silent: a comma inside a CSV cell.** `csvsimple` drops the whole row, and the PDF compiles without it. Use parentheses.
- **Silent: a key that means something else but has the same value.** One figure printed the time steps with the key of the autoencoder
  size; both were 16. The PDF was right until one of them changed.
- **Loud: an undefined key** stops the LaTeX build.
- A number written as a word ("quatro se repetem") has no key. A `CLAIMS` entry in the builder checks it.

See also: [Thesis Document](./Thesis-Document.md), [Parameter Choices](./Parameter-Choices.md), [Re-run Runbook](./Re-run-Runbook.md).
