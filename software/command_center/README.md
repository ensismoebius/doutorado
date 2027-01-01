# Command centre (Central da tese)

One window to run the project by hand: compile the thesis and the papers, redraw figures and tables,
build and test the C++, look at every picture and PDF, and send jobs to a Slurm cluster (GridUnesp, or yours) and follow them.
Everything it does is also a command in a terminal.

```bash
software/command_center/run.sh                 # the window
software/command_center/run.sh shortcut        # adds "Central da tese" to the desktop's menu
software/command_center/run.sh guide           # the guide, in the terminal
software/command_center/run.sh deps            # what is installed and what is missing
```

**Just cloned the repository?** Run the first line. It checks what the thesis needs, installs what is missing (it shows the
system packages first, asks for your password through `sudo`, and prints how far it is in %), and opens the window at the **Guia**,
which goes with you from the empty machine to the PDF of the thesis.

It uses the machine's one Python environment (`~/.venv`). The button
**Configurações…** says how many things are missing and opens where they are set (below).

## The window

| Part | What it does |
|---|---|
| Guia | the way from a machine with nothing on it to the final results, one step at a time (below). It is the first tab for who has not run anything yet, or has chosen a way in it |
| on the left | the description of what was clicked last: a command, a category, a file, a parameter, an experiment or a step. Before any click, and after Esc, what the open tab is for. The divider puts it away |
| Execução: the list | every command, by what it is for; type a word of its name or of its description to find it (Ctrl+F); a click on a category says what it is for; a click shows the values of the command, a double click runs it; tick several, or a category's box to tick all of its commands, and "Rodar marcados" runs them in order. A legend of the signs ✓ ✗ ✎ ● is under the list |
| Execução: the values | every option, constant and environment variable of the scripts of the chosen command ready to be filled in, the exact command that will run, and **Rodar**. What you change stays (✎ before the name in the list), also for "Rodar marcados", until "Valores originais". "Última que funcionou" brings back the values of the last run that ended well. "Só para experimentar" is beside **Rodar** when the command says which files it writes. Esc or ✕ closes it |
| Execução: the output | the output, as it comes; the first step that fails stops the command |
| Arquivos | what was generated last, the files of each command, the other figures, the papers; pictures, PDFs and text open beside the list. A PDF rebuilt while open stays on the same page |
| Parâmetros | every value the programs of the thesis read, to look at and to change (below) |
| the grid's name | the map of the experiments, the steps of the chosen one with the button of the next step, and its tasks (below) |
| Raspberry Pi | the response time measured on the device: what to do next, how far the measurement is, and the slowest authentication of each case (below) |
| Configurações… | which grid and what it is like, its login, the folders and processors there, the login of the Raspberry Pi, the data bases, the installed programs |

## The parameters of the thesis

`software/nn/src/experiments/thesis/thesis_parameters.toml` is the one file with the values that the programs of the thesis read. The tab
"Parâmetros" has the subjects on the left and, for the chosen one, a card for each parameter: its name, what it is, and the field to change
it. A click on a card explains the parameter on the left of the window: what it is, what it does, what for, how to use it, the values it
accepts, what moves with it, what to do after a change and which programs read it.

- **What was changed stays marked until it is saved**: ✎ blue is what you wrote; ⇄ orange is what moved by itself, with the reason in the card
  and in the notice above, whose names lead to the cards; ✗ red is what stops the saving. "Desfazer" in a card also undoes what moved with it.
  "Só o que mudou" puts all of them on one page.
- **Values that depend on one another never disagree.** What you wrote wins and the others follow (the FFT size follows the frame, the
  learning rate follows the optimizer). When no correction is safe, the field turns red instead.
- **The field fits the value**, so that a mistake is hard to write: a list to choose from, boxes to tick, − and + that stop at the limits, one
  box per number of a list, a table with named columns for pairs, and one number where the other is calculated. A × or a tick that would break a
  rule is disabled and its tip says why. A new box starts empty and blocks the saving until it is filled. A value 10 times larger or smaller than
  the one of the file is pointed out. `parameter_fields.py` has the fields; the rules stay in `parameter_file.py` alone.
- **"Ver o que precisa rodar de novo"** compares the values on the screen with the stored results, before saving. It takes about a minute.
- Saving changes only the values, never the comments, and is refused while a command runs or when the file changed meanwhile.

```bash
run.sh parameters                                              # every value, by subject
run.sh parameters experiment.dsnn.surrogate                    # explain one
run.sh parameters experiment.dsnn.surrogate sigmoid --effect   # what would have to run again; nothing is saved
```

`parameter_file.py` has the rules (`links`), `parameter_texts.toml` the explanations: a new parameter needs a text there, and a test fails
without it. After a change, the numbers of the thesis are not generated until the tables that read that parameter are made again
(`scripts/lib/derived_manifest.py`).

## The guide

Two ways, chosen on the first page (and changed there at any time):

| | "stored": from the results in the repository | "scratch": run everything again |
|---|---|---|
| Runs | the tables, the numbers of the text, the figures and the PDF | the same, after every experiment |
| Needs | this machine | this machine, a Slurm cluster and the Raspberry Pi |
| Time | a few hours, most of them downloading and checking the data bases | weeks |

Each step says what will be done and why, how long it takes, what comes out, and asks for what it needs (a folder, a login). When its
results arrive, the page says where each file is, how to read it, what each column means, and reads one line of the **real** file as an
example. "Rodar este passo" runs its commands in order; an experiment of the grid is worked through with the same steps as in the
grid's tab.

**It goes on from where it stopped.** Whether a step is done is never written down: it is found again each time, from the files, from the
record of what ended well (`out/history.json`) and from the grid. `out/guide.json` keeps only the choices: the way, the page, the
answers, what was left out, and the experiments whose committed results the person chose to keep. In "scratch", committed results do not
count as done until they are made again or kept on purpose; with no way chosen, the rest of the window works as before.

```bash
run.sh guide                     # the steps and the next one
run.sh guide --way stored        # or scratch
run.sh guide <step>              # its page
run.sh guide --do <step>
run.sh guide --help
```

The steps and their texts are in `guide.toml`. A test walks both ways from an empty machine to the end, and fails when a step names a
command, a file or a column that does not exist.

## What the thesis needs

`run.sh` checks the programs, libraries, LaTeX packages and Python packages of `dependencies.toml` each time it starts (under a
second), and installs only when something essential is missing: Arch, Debian/Ubuntu and Fedora families; on any other system it
lists what to install. It never deletes or remakes `~/.venv`, and refuses an installation that would change the version of a Python
package that is already there. All that the installers printed is in `out/logs/install.log`.

```bash
run.sh deps                      # the list
run.sh deps --install            # install what is missing
```

## It follows the repository

`catalogue.py` describes the commands used every day. Everything else is found on disk
(`discovery.py`), again on F5 and whenever the window gets the focus, and marked with ●:

| Something new | Where it appears | What tells how to run it |
|---|---|---|
| a `*.py` that runs on its own, or a `*.sh` | "Novos, ainda sem categoria", until it is placed | the usage line of its header, already filled in for you to confirm |
| a root `.tex` | the same | `latexmk` |
| `src/experiments/<name>` with `add_executable` | the same | CMake |
| a notebook | the same | Jupyter |
| a thesis profile, or a phase of `thesis_gridunesp.sbatch` | the grid tab | the profiles and the job script |
| another `*.sbatch` | the grid tab | the `sbatch` line of its header, with the chosen grid's queue |

**Its category and its description** are the two things to write by hand. `categories.toml` is the whole list as it is shown: the
categories, one sentence about each, and their commands in order. A category answers "what do I want to do?", not "in which folder
is the file?"; a test fails while a command is in none, or a category has more than 15. A command keeps its name
(`run.sh other_data:biomex_inventory`) in whatever category it is.

`descriptions.toml` has the text of every command, in plain Portuguese,
in three parts: what it does, when to use it, and what is there when it ends. A script or a notebook also gets its
name in the list there (`label`), and what to accept before it runs (`confirm`, empty when it is safe): needed when
its header speaks of days, of another computer or of deleting, because the words alone do not tell a warning from a story. A command without a text says so in the window,
and `tests/test_descriptions.py` fails until it is written; it also refuses titles, very long sentences and the workshop's own words.

```toml
["other_data:biomex_inventory"]
what = "Lista o que há na pasta de cada voluntário da BIOMEX-DB: ..."
when = "Depois de baixar a base e antes de convertê-la, ..."
gives = "A lista na saída e, se você pedir, também em uma tabela."
```

A script may give its own label, on one comment line near its top; it is then shown with that label and
runs without asking for arguments:

```python
# command-center: label="Erro por dobra" args="--out-dir ." makes="documentation/x/y.pdf" cost="1 min"
```

(also `after`, the experiments of the grid whose "Tabelas" step should run it, as `after="pfneuron"`; `folder`, relative to the repository, and `confirm`, a warning to accept first; `makes` paths are
relative to the repository.) Scripts whose name starts with `_`, tests, and files that are only imported
are left out. A `*.sbatch` takes `label`, `about` (what it is, in plain words) and `results` (the folder it writes,
found by itself when the script names only one).

**A new phase of the thesis** needs nothing here. From its profiles come its tasks, its place in the map
(`selection.enabled`: after the feature cache; only `classifier.enabled`: after phase00), a short trial with one task
of each kind, and an explanation: what it does, on which data, and which settings change. When the copy installed on
the grid is older than the phase, "Instalar" asks for a new install first (after the jobs of that copy end). If the job
scripts do not know the phase yet, the tab says in orange which line of which file is missing. Written by hand, and optional: a
better name (`PHASE_LABELS` in `campaigns.py`) and the question it answers (`explain.py`).

## Other values for one run

The box reads the script's text; it never edits it. Options come from `add_argument`, constants from the
top-level `NAME = value` lines (`SEED = 129`), environment variables from `${NAME:-default}` in shell
scripts. **"Só para experimentar"** puts the files the run wrote in `out/trials/` and gives the thesis's
own files back: use it whenever a value is not the one the thesis describes. Many figure scripts also check
themselves and refuse values that would contradict the text.

```bash
run.sh --params figures:lif_spikes_figure
run.sh figures:lif_spikes_figure --with SEED=3 --with NOISE_SD=0.8 --trial
run.sh figures:lif_spikes_figure --last-valid
```

**The last settings that worked.** Every run that ends well leaves all of its values in `out/valid_values.json`
(`valid.py`), not only the ones changed for it; a run that fails changes nothing there. The box says where they differ from the
values of now, so it also shows when the script itself changed: "SEED era 129, agora é 130". A command that never ran from here
starts with the values it had when it was first seen. Programs that are only opened (terminal, windows) leave no record,
because the centre does not see how they end.

## Settings

| Tab | What is set | Where it is kept |
|---|---|---|
| Grid | which grid; what it is like (address, queues, compiler); the folder of each program there, processors for the build, minutes between updates. "Outro grid…" describes a new one, "Salvar e examinar" asks it what it has and compares | the description in git, `software/nn/scripts/pipeline/cluster/<name>.env`; the rest in `out/settings.json`, once per grid |
| Acesso ao grid | the user and the password, or an ssh key; "Salvar e testar o acesso" enters once | a file of its own per grid, not in git, readable only by you (GridUnesp: `software/nn/scripts/pipeline/meeting01/.env`; others: `~/.config/thesis-grid/<name>.env`) |
| Raspberry Pi | the IP, the user, and the password or this account's ssh key; "Salvar e testar o acesso" enters once, and is refused during a measurement | `~/.config/thesis-grid/raspberry-pi.env`, readable only by you |
| Bases de dados | which bases are here; when they are in another folder, a link to it | the fixed place the profiles name (`databases_dir.py`) |
| Programas desta máquina | the terminal; what is installed, and the command for what is not | `out/settings.json` |

No password is ever shown. A login file inside the repository is refused (it is public, and the install
copies the tree to the cluster), except the default one, which git and the install leave out. What the centre runs reads the chosen file
through `GRIDUNESP_ENV_FILE`, and the grid's description through `CLUSTER_FILE`; a script started by hand reads GridUnesp's unless
you set those variables. A login is refused for any machine but its own.

Any Slurm cluster will do; what it must have, and a one-machine one to try: `software/nn/scripts/pipeline/cluster/README.md`.

```bash
run.sh config                    # the settings and what is missing
run.sh config --set build_cpus=4
run.sh config --login            # asks user and password
run.sh config --test             # enters the grid once
run.sh config --raspberry        # asks the IP, user and password of the Raspberry Pi
run.sh config --test-raspberry   # enters it once
run.sh config --set cluster=local
run.sh config --examine          # what the grid has, and what does not match its description
```

## The grid

The tab answers three questions, from top to bottom:

1. **In what order?** One map per track, from left to right. A solid arrow: that must come first (the jobs
   refuse to run without it). A dashed arrow: its result decides whether the next one runs again. Every path ends in
   "Texto da tese", which says which results are not in the text yet.
2. **What now?** The chosen experiment's steps, and one box that says what is happening or what to do, with
   the button that does it. A band says which steps happen on this machine and which on the cluster.
3. **Which tasks?** A bar with how many are in each state (click a state to list only those), the list, and
   the output of a task (double click).

In a low window the boxes get lower and the legend becomes the button "O que são os sinais?"; in one lower still, the tab scrolls.

| Sign | Meaning |
|---|---|
| ➜ pink: sua vez | something for you to press |
| ▶ blue: em andamento | the cluster is running it |
| clock, orange: esperando | goes on by itself |
| ! red: precisa de atenção | failed, and the box says what to do |
| lock, grey: ainda não | an earlier step has to end |
| ✓ green, filled or outlined: pronta, feita antes | done; the outline means the results were already in git |

```
Instalar ─► Preparar ─► Teste curto ─► Enviar ─► Rodar ─► Trazer ─► Tabelas
 here        cluster     cluster        cluster   cluster   here      here
```

**What is this?** Clicking a step or an experiment shows, in that same place, what it is, what it does and what
comes out, in plain words. It closes with ✕ or Esc.
The texts are in `explain.py`; an experiment without one is explained from its own profiles or its script's header.

The same in a terminal: `run.sh jobs guide` (the map) and `run.sh jobs guide pfneuron` (what it is, and the steps).
`workflow.py` decides the steps for both; the order between experiments is in `campaigns.py` (`needs`,
`decided_by`, `after`), and a new phase takes its place by itself.

**The lines of the map** go around the boxes, never behind them (`flow_routes.py`): the boxes stand in rows, and a line only goes along the
spaces between rows and columns. The experiments that wait for exactly the same things share one line; a dot is where lines join, an
interrupted line only passes over another. Each line has its colour, up to the heads of its arrows; the mouse on a box fades the lines of the others.

**Who sends.** The window only hands over the list. The *programa de envio*, a small process on the
cluster's login node (`grid_remote.py`), offers the tasks, one experiment at a time; "Enviar este
primeiro…" changes the order, after showing it. If the login node restarts, that process dies: the tab then says so in red, and
"Retomar o envio" starts it again.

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
run.sh jobs watch pfneuron
run.sh jobs fetch pfneuron
```

**How far, and until when.** The list of the grid tab has a bar for each running task, with the part done and the expected end;
`run.sh jobs status <experiment>` prints the same. `forecast.py` takes them from the parts the task itself finished: a job says so with a
line `[progress] 2026-12-28 01:23:45 3/5` in its Slurm output, and for a program without that line `campaigns.py` says what to
count (`counted`). Before the first part it uses the time of finished tasks that differ only in the fold or the repetition. With neither
it says "ainda sem previsão". On the 30 window tests of 2026-12-28 the forecast missed the whole time by 10% (median) at half of the task and by
17% at a tenth of it, with a worst case of 89%; below 30% the bar says "talvez".

**Who checks.** The same process on the login node watches what was sent, so this machine can be off. Every ten
minutes it asks Slurm how the tasks ended (`check` in `grid_remote.py`), and:

| How the task ended | What the watch does |
|---|---|
| finished, and its results are in the folder | nothing |
| finished, but the results are missing or older than the job | marks it as failed |
| stopped by the time limit (or by the warning 15 min before it) | sends it again, once, to the queue for jobs of several days |
| stopped by the limit of that longer queue | leaves it for a person |
| any other failure, or cancelled | leaves it for a person |

What it found and did appears in `run.sh jobs status`. Tasks sent from the window or with `submit` are watched by
themselves; `run.sh jobs watch <experiment>` turns it on for older ones. While there is something to watch, one line
in the crontab of the login node (marked `# thesis-grid watch`) starts the process again after a restart; the process
removes that line when it ends. A thesis task that chooses inside each fold goes on
from its first unfinished fold, when the installed program is of 2026-12-27 or later; before that it starts from zero.

**Replacing tasks.** When tasks still in the queue are cut into smaller ones, the old names no longer exist here, and
their cancelled records would keep the experiment from ever counting as complete. Cancel them, take them out, and
send the new ones (`forget` refuses a task that has results or is still in the cluster, and keeps its record):

```bash
run.sh jobs cancel window --tasks OLD_1,OLD_2
run.sh jobs forget window --tasks OLD_1,OLD_2
run.sh jobs submit window
```

- **Fetching** refuses to mix new results with committed ones; the window then offers to keep the old folder under another name.
- **Installing** is not offered while jobs of that copy are in the cluster: their program would change under them.
- **Tables made outside the window** count too: the step is done when what its commands write is newer than the results that arrived
  and the PDFs were made from the tables of now (`rebuilt` in `workflow.py`).
- **After a new install**, "Começar de novo" (`reset`) forgets the campaign so it can be sent again.
- **One experiment, one installed copy.** When the settings point to another folder of the cluster than the one an experiment was
  sent from, its results are fetched from the folder where it ran, and nothing more of it can be sent or sent again until "Começar
  de novo": the cluster keeps one folder per experiment, so its waiting tasks would change version (`moved` in `workflow.py`).
  The exception: when every result is already on this computer (`complete_here`), the experiment is ready, even if its tasks ran from
  two folders. Each marker must have its result, and two revisions of the program are accepted only as declared in
  `scripts/pipeline/thesis/unit_results.py`.
- **Results in git are not always done.** The map compares each summary of `results/thesis/<phase>` with its profile of today, as the
  programs that write the tables do, and says "rodar de novo" when they differ (`not_of_today` in `workflow.py`). In the preliminary study it also compares the
  stopping threshold each training recorded with the one of today (`stopping_rule.py`).
- **"107 of 107 tasks" is not "the test is done".** The tasks are the ones somebody listed; the folds are those of the results that
  need the choice. A parameter test that lacks folds says "faltam 2 de 24 dobras", and who uses its choice waits for it
  (`_again_for_test` in `workflow.py`). `tests/test_map_agrees.py` reads every box of the three maps, in every state of every
  decision, and fails when two of them disagree, when one waits for itself or when a file name reaches the screen.
- **Cancelled is not failed.** A running task that a person cancels leaves with an error code; it is shown as cancelled (`as_seen` in `grid.py`).
- The button "Esquecer…" does the same as `forget`, for the tasks replaced by others.
- The records live in `~/.thesis_grid` on the cluster. Jobs sent some other way can be followed with `adopt`.
- One connection is shared for ten minutes, because the cluster locks out an address that logs in too often. A
  refused login is not tried again by itself.

## The Raspberry Pi

One authentication has to end within 2 s on a Raspberry Pi 3. The time is measured on the device by
`software/nn/scripts/pipeline/thesis/15_thesis_response_time.py` (what is timed and why: `software/nn/.wiki/Guides/Response-Time.md`).

```
Compilar ─────► Medir o que falta ─────► Relatório
 this machine    the device, up to 1 h    this machine
```

The tab shows one box with the next step and its button, a bar with how far the measurement is, the 16 tables of times
(medida, medindo, na fila, desatualizada, falta medir), and, when all are there, the slowest authentication of each base and
signal against the limit. A table is out of date when the program that measures or the list of extractors changed after it.

**Following never connects.** The script that measures writes how far it is in a file of this machine, and the tab reads that
file. Entering the device during a measurement takes processor time there and spoils the largest time, which is the one that counts.
An orange line says when the device complained of a weak power supply.

```bash
run.sh raspberry                 # the same as the tab
run.sh raspberry:build           # compile for the device
run.sh raspberry:missing         # measure what is missing or out of date
run.sh raspberry:report          # add up, compare with the limit, write the table of the thesis
```

## Not here on purpose

The annotated reference PDF of the thesis (`monography/.review-reference/`) is not listed, and no command
writes to it.

## Files

`catalogue.py` the everyday commands · `discovery.py` what is found on disk · `parameters.py`,
`with_constants.py` changed values · `valid.py` the last values that worked · `engine.py` runs commands · `latex_report.py`, `tikz_previews.py`
helpers · `campaigns.py`, `workflow.py`, `stopping_rule.py`, `names_on_screen.py`, `grid.py`, `grid_remote.py` the cluster · `settings.py` the settings ·
`raspberry.py` the Raspberry Pi · `guide.py`, `guide_state.py`, `guide.toml` the guide ·
`dependencies.py`, `dependencies.toml` what has to be installed ·
`gui.py`, `guide_panel.py`, `grid_panel.py`, `pi_panel.py`, `flow_view.py`, `settings_dialog.py` the window ·
`out/` logs, history, previews and trials (not in git).

```bash
~/.venv/bin/python -m pytest -q software/command_center/tests
```

The tests check every command against the files on disk, so a renamed script fails there, and work the grid
tab from the first install to the tables against a cluster that is not there (`tests/fake_slurm.py`).
