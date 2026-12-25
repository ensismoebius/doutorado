# Command centre (Central da tese)

One window to run the project by hand: compile the thesis and the papers, redraw figures and tables,
build and test the C++, look at every picture and PDF, and send jobs to GridUnesp and follow them.
Everything it does is also a command in a terminal.

```bash
software/command_center/run.sh                 # the window
software/command_center/run.sh shortcut        # adds "Central da tese" to the desktop's menu
```

It uses the machine's one Python environment (`~/.venv`; the window needs `PySide6`). "O que falta
instalar" lists what is missing and the command that installs it.

## The window

| Part | What it does |
|---|---|
| list on the left | every command by group; type to filter; double click runs it; tick several, or a group's box to tick all of its commands, and "Rodar marcados" runs them in order |
| Parâmetros… | a form with every option, constant and environment variable of the command's scripts, and the exact command that will run |
| Execução | the output, as it comes; the first step that fails stops the command |
| Arquivos | what was generated last, the files of each command, the other figures, the papers; pictures, PDFs and text open beside the list. A PDF rebuilt while open stays on the same page |
| Grid UNESP | the campaigns of jobs: send, pause, cancel, send again, read the output, bring the results |

## It follows the repository

`catalogue.py` describes the commands used every day. Everything else is found on disk
(`discovery.py`), again on F5 and whenever the window gets the focus, and marked "novo":

| Something new | Where it appears | What tells how to run it |
|---|---|---|
| a `*.py` that runs on its own, or a `*.sh` | "Outros scripts: folder" (`generate_*.py` of the thesis's `images/`: among the figures) | the usage line of its header, already filled in for you to confirm |
| a root `.tex` | "Artigos e apresentações" | `latexmk` |
| `src/experiments/<name>` with `add_executable` | "Código C++" | CMake |
| a notebook | "Cadernos" | Jupyter |
| a thesis profile, or a phase of `thesis_gridunesp.sbatch` | the grid tab | the profiles and the job script |
| another `*.sbatch` | the grid tab | the `sbatch` line of its header |

A script may describe itself, on one comment line near its top; it is then shown with that label and
runs without asking for arguments:

```python
# command-center: label="Erro por dobra" args="--out-dir ." makes="documentation/x/y.pdf" cost="1 min"
```

(also `folder`, relative to the repository, and `confirm`, a warning to accept first; `makes` paths are
relative to the repository.) Scripts whose name starts with `_`, tests, and files that are only imported
are left out.

## Other values for one run

The form reads the script's text; it never edits it. Options come from `add_argument`, constants from the
top-level `NAME = value` lines (`SEED = 129`), environment variables from `${NAME:-default}` in shell
scripts. **"Só para experimentar"** puts the files the run wrote in `out/trials/` and gives the thesis's
own files back: use it whenever a value is not the one the thesis describes. Many figure scripts also check
themselves and refuse values that would contradict the text.

```bash
run.sh --params figures:lif_spikes_figure
run.sh figures:lif_spikes_figure --with SEED=3 --with NOISE_SD=0.8 --trial
```

## The grid

A campaign is one experiment cut into one-CPU jobs (`campaigns.py`). GridUnesp holds at most 10 000 jobs
and is usually almost full, so a large array is refused whole. Sending therefore only writes down what to
send: a small process on the login node offers the tasks one at a time, 20 s apart while there is no room,
until each is accepted. It goes on with this window closed and this machine off.

```bash
run.sh jobs list
run.sh jobs submit pfneuron --smoke      # the short trial first
run.sh jobs submit pfneuron              # the rest; nothing is sent twice
run.sh jobs status pfneuron
run.sh jobs retry pfneuron --time 2-00:00:00
run.sh jobs fetch pfneuron
```

- **Order for the thesis:** install the program (group "Grid UNESP"), then `warm`, then the phases.
- **Fetching** refuses to mix new results with committed ones: move the old folder first, as it says.
- **After a new install**, "Começar de novo" (`reset`) forgets the campaign so it can be sent again.
- The records live in `~/.thesis_grid` on the cluster. Jobs sent some other way can be followed with `adopt`.
- The login is read from `software/nn/scripts/pipeline/meeting01/.env` and never printed. One connection is
  shared for ten minutes, because the cluster locks out an address that logs in too often.

## Not here on purpose

The annotated reference PDF of the thesis (`monography/.review-reference/`) is not listed, and no command
writes to it.

## Files

`catalogue.py` the everyday commands · `discovery.py` what is found on disk · `parameters.py`,
`with_constants.py` changed values · `engine.py` runs commands · `latex_report.py`, `tikz_previews.py`
helpers · `campaigns.py`, `grid.py`, `grid_remote.py` the cluster · `gui.py`, `grid_panel.py` the window ·
`out/` logs, history, previews and trials (not in git).

```bash
~/.venv/bin/python -m pytest -q software/command_center/tests
```

The tests check every command against the files on disk, so a renamed script fails there.
