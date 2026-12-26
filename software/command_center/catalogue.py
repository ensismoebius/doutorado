"""What the command centre can run: every group, its targets, and what each needs and writes.

A target is one thing the author runs by hand (compile the thesis, draw a figure, build the C++,
watch the cluster). This file only DECLARES the ones used every day; discovery.py finds the other
scripts on disk by itself; engine.py runs them and gui.py shows them.

Labels are in Portuguese (the window is for the author); keys and code are in English.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import settings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NN = REPO / "software" / "nn"
MONO = REPO / "documentation" / "00-thesis" / "monography"
IMAGES = MONO / "images"
PAPER = REPO / "documentation" / "07-articlesProduced" / "meeting01"
ARTICLE = REPO / "documentation" / "07-articlesProduced" / "article"
DEFENCE = REPO / "documentation" / "00-thesis" / "presentation"
LECTURE = REPO / "documentation" / "08-lectures" / "fronteiras-bitnets-redes-pulso"
MICROSCOPE = REPO / "software" / "experiment_microscope"
LAB = REPO / "software" / "efficient_nn_lab"
OUT = HERE / "out"
TIKZ_OUT = OUT / "tikz"
DATABASES = settings.DATABASES
CORETTO = DATABASES / "database.sqlite"
BIOMEX = DATABASES / "biomex.sqlite"
PY = str(Path.home() / ".venv/bin/python")
JOBS = str(os.cpu_count() or 1)
BUILD = "out/build/max-performance"
RESPONSE_TIME = "scripts/pipeline/thesis/15_thesis_response_time.py"


@dataclass(frozen=True)
class Step:
    """One command: an argument list (never a shell string), where it runs, and extra environment."""

    argv: tuple
    cwd: Path
    env: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Ask:
    """A value the target asks for before running; "{name}" in a step's arguments becomes it."""

    name: str
    label: str
    example: str
    pattern: str  # the whole answer must match this regular expression
    choices: object = ()  # values to offer, or a function that lists them
    optional: bool = False  # may be left empty


@dataclass(frozen=True)
class Target:
    """One thing to run.

    mode      "run" streams the output into the window; "terminal" opens a terminal (for programs
              that redraw the screen); "app" starts a window of its own and leaves it open
    makes     globs, relative to the repository, of the files it writes (shown under "Arquivos")
    confirm   why the author must confirm first (long, or it changes something outside this
              machine); empty when it is safe to just run
    cost      how long it takes, in words
    manual    left out when a whole group is ticked
    follows   the experiments of the grid (campaigns.py) whose results it turns into tables
    """

    label: str
    steps: tuple
    needs: tuple = ()
    makes: tuple = ()
    help: str = ""
    cost: str = ""
    confirm: str = ""
    mode: str = "run"
    manual: bool = False
    asks: tuple = ()
    endless: bool = False  # runs until stopped: it has no box to tick, since nothing after it would run
    follows: tuple = ()


@dataclass(frozen=True)
class Group:
    """Targets shown together."""

    label: str
    targets: dict


@dataclass(frozen=True)
class Need:
    """Something a target needs: how to tell whether it is there, and how to get it."""

    label: str
    check: object  # () -> (bool, what was found)
    fix: str


# ── What the targets need ─────────────────────────────────────────────────────────────────────


def _programs(*names):
    def check():
        missing = [n for n in names if shutil.which(n) is None]
        return not missing, f"falta: {', '.join(missing)}" if missing else ", ".join(names)
    return check


def _packages(*names):
    def check():
        missing = [n for n in names if importlib.util.find_spec(n) is None]
        return not missing, f"falta: {', '.join(missing)}" if missing else sys.executable
    return check


def _files(*paths):
    def check():
        missing = [str(p) for p in paths if not Path(p).exists()]
        return not missing, f"falta: {', '.join(missing)}" if missing else ", ".join(Path(p).name for p in paths)
    return check


def _all(*checks):
    def check():
        results = [c() for c in checks]
        return all(ok for ok, _ in results), "; ".join(found for ok, found in results if not ok) or results[0][1]
    return check


def _grid_programs():
    """What a connection needs here; sshpass only hands over a password."""
    return _programs("ssh", "rsync", *(() if settings.login()["auth"] == "key" else ("sshpass",)))()


def terminal():
    """The terminal program to open: the author's setting, $TERMINAL, or the first known one installed; None if there is none."""
    chosen = settings.load()["terminal"]
    if chosen:
        return chosen if shutil.which(chosen) else None
    for name in (os.environ.get("TERMINAL"), "kitty", "alacritty", "foot", "konsole", "gnome-terminal", "xterm"):
        if name and shutil.which(name):
            return name
    return None


NEEDS = {
    "python": Need("Pacotes Python", _packages("numpy", "scipy", "matplotlib", "sympy", "pywt", "PySide6", "pytest"),
                   "~/.venv/bin/pip install -r software/nn/scripts/requirements.txt matplotlib pywavelets PySide6 pytest"),
    "latex": Need("LaTeX", _programs("latexmk", "pdflatex", "bibtex"), "sudo pacman -S texlive texlive-binextra"),
    "cpp": Need("Compilador C++", _programs("cmake", "ninja", "clang++", "ccache"),
                "sudo pacman -S cmake ninja clang ccache"),
    "analysis": Need("Análise estática", _programs("cppcheck", "clang-tidy"), "sudo pacman -S cppcheck clang"),
    "thesis_bin": Need("Programa da tese compilado", _files(NN / BUILD / "src/experiments/thesis/thesis"),
                       "rode code:thesis"),
    "coretto": Need("Base de Coretto", _files(CORETTO), "software/nn/.wiki/Guides/Data-Bases.md"),
    "biomex": Need("Base BIOMEX-DB", _files(BIOMEX), "software/nn/.wiki/Guides/Data-Bases.md"),
    "grid_programs": Need("Programas de acesso ao grid", _grid_programs, "sudo pacman -S sshpass openssh rsync"),
    "grid": Need("Acesso ao grid", _all(_grid_programs, lambda: (not settings.login_problem(), settings.login_problem() or "preenchido")),
                 "Configurações, aba Acesso ao grid (ou run.sh config --login)"),
    "raspberry": Need("Acesso ao Raspberry Pi", lambda: (not settings.raspberry_pi.problem(), settings.raspberry_pi.problem() or "preenchido"),
                      "Configurações, aba Raspberry Pi (ou run.sh config --raspberry)"),
    "docker": Need("Docker", _programs("docker"), "sudo pacman -S docker"),
    "terminal": Need("Terminal", lambda: (terminal() is not None, terminal() or f"não encontrei {settings.load()['terminal'] or 'nenhum conhecido'}"),
                     "sudo pacman -S kitty"),
    "microscope": Need("Pacotes do microscópio", _packages("pyqtgraph", "pyvista", "pyvistaqt", "vtk", "pandas", "sklearn"),
                       "~/.venv/bin/pip install pyqtgraph pyvista pyvistaqt vtk pandas scikit-learn"),
    "lab": Need("Pacotes do laboratório", _packages("sounddevice", "pymunk"), "~/.venv/bin/pip install sounddevice pymunk"),
    "jupyter": Need("Jupyter", _packages("jupyterlab"), "~/.venv/bin/pip install jupyterlab"),
    "dashboard": Need("Pacotes do painel web", _packages("fastapi", "uvicorn"), "~/.venv/bin/pip install fastapi uvicorn"),
}


# ── Helpers to write the targets below shortly ────────────────────────────────────────────────


def nn(*argv, **env):
    """A step that runs in software/nn."""
    return Step(tuple(argv), NN, env)


def centre(script, *argv):
    """A step that runs one of this folder's own scripts."""
    return Step((PY, str(HERE / script), *argv), REPO)


def latex(folder, name, *makes_extra):
    """The steps that compile a document and then report its warnings."""
    return (Step(("latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", f"{name}.tex"), folder),
            centre("latex_report.py", str(folder / f"{name}.log")))


def rel(path):
    """A path relative to the repository, as makes wants it."""
    return str(Path(path).relative_to(REPO))


# ── The thesis document ───────────────────────────────────────────────────────────────────────

T = "scripts/pipeline/thesis"
THESIS_PDF = rel(MONO / "monografia.pdf")
NUMBERS = rel(MONO / "tables/thesis_numbers.tex")

THESIS = Group("Texto da tese", {
    "pdf": Target("Compilar o PDF", latex(MONO, "monografia"), ("latex",), (THESIS_PDF,),
                  "Compila a monografia e lista os avisos do LaTeX.", "1 a 3 min"),
    "numbers": Target("Conferir os números do texto", (nn(f"{T}/thesis_check_text_numbers.sh"),), ("python",), (NUMBERS,),
                      "Recalcula cada número impresso na tese a partir dos resultados e confere as frases que "
                      "dependem deles. Reescreve tables/thesis_numbers.tex.", "segundos"),
    "watch": Target("Recompilar a cada alteração", (Step(("latexmk", "-pdf", "-pvc", "-view=none", "-interaction=nonstopmode",
                                                         "monografia.tex"), MONO),),
                    ("latex",), (), "Fica rodando e recompila quando você salva um .tex. Termine com Parar.",
                    "até você parar", manual=True, endless=True),
    "clean": Target("Limpar arquivos auxiliares", (Step(("latexmk", "-c", "monografia.tex"), MONO),), ("latex",), (),
                    "Apaga .aux, .log etc. O PDF fica.", "segundos", manual=True),
    "rebuild": Target("Refazer tudo a partir dos resultados",
                      (nn(f"{T}/thesis_rebuild_from_results.sh", "--no-calibration"),),
                      ("python", "latex", "coretto", "biomex"), (),
                      "Refaz perfis, tabelas, testes, números e PDF, e compara com o git. Não treina nada.",
                      "cerca de 5 min", manual=True),
    "rebuild_all": Target("Refazer tudo, com a calibração da disfonia",
                          (nn(f"{T}/thesis_rebuild_from_results.sh", "--check"),),
                          ("python", "latex", "coretto", "biomex"), (),
                          "O mesmo, e recalcula a calibração no Praat. Falha se algum arquivo sair diferente do git.",
                          "cerca de 1 h", "Leva cerca de 1 h e ocupa todos os núcleos.", manual=True),
})


# ── Figures ───────────────────────────────────────────────────────────────────────────────────

# script stem -> (label, arguments, files it writes in images/). Run with images/ as the current
# folder. A new generate_*.py that is not here is found by discovery.py, from its header.
FIGURE_SCRIPTS = {
    "band_labels": ("Rótulos das bandas em Hz (TikZ)", ("--chapter", "../chapters/07-bibliographicRevision.tex",
                                                        "--out", "bandLabels.tex"), ("bandLabels.tex",)),
    "bptt_figure": ("BPTT: ida e volta (TikZ)", ("--out", "bpttLif.tex"), ("bpttLif.tex",)),
    "bptt_sequence_figure": ("BPTT: sequência", ("--out", "bpttSequence.pdf"), ("bpttSequence.pdf",)),
    "bptt_spike_sequence_figure": ("BPTT: sequência com disparos", ("--out", "bpttSpikeSequence.pdf"),
                                   ("bpttSpikeSequence.pdf",)),
    "dpenalizado_figures": ("D penalizado", ("--out-dir", "."), ("alfaBetaPlano.pdf", "dPenalizadoLambda.pdf")),
    "dysphonia_figure": ("Disfonia simulada", ("--db", str(CORETTO), "--out-dir", "."), ("simulatedDysphonia.pdf",)),
    "encoding_figure": ("Codificações em disparos", (".",), ("spikeEncodings.pdf",)),
    "fusion_comparison_figure": ("Comparação das fusões", (), ("fusionComparison.pdf",)),
    "haar_wavelet_figure": ("Wavelet de Haar (figura e tabelas)", ("--out-dir", ".", "--tables-dir", "../tables"),
                            ("haarWaveletExamples.pdf",)),
    "kaiming_figure": ("Distribuição de Kaiming (TikZ)", ("--out", "kaimingDistribution.tex"), ("kaimingDistribution.tex",)),
    "lif_implemented_figures": ("Neurônio LIF passo a passo", ("--out-dir", "."), ("lifStepExample.pdf",)),
    "lif_spikes_figure": ("Neurônio LIF com corrente ruidosa", ("--out-dir", "."), ("neuronSpikes.pdf",)),
    "membrane_figures": ("Potencial de membrana", ("--out-dir", "."),
                         ("membranePotentialFull.pdf", "membranePotentialIncrease.pdf", "membranePotentialDecay.pdf")),
    "network_architectures_figures": ("Arquiteturas das redes", (),
                                      ("autoencoderArchitectures.pdf", "classifierArchitectures.pdf")),
    "paraconsistent_figures": ("Análise paraconsistente", ("--out-dir", "."),
                               ("calculoAlpha.pdf", "betaCalculation.pdf", "paraconsistentPlane.pdf")),
    "preemphasis_figure": ("Pré-ênfase", ("--db", str(CORETTO), "--out-dir", "."), ("preemphasis.pdf",)),
    "research_questions_figure": ("Perguntas de pesquisa", (), tuple(f"researchQuestion{i}.pdf" for i in (1, 2, 3, 4))),
    "scale_eeg_figure": ("Escalas Bark e Mel no EEG", ("--out-dir", "."), ("escalasEegVoz.pdf",)),
    "sparsity_figure": ("Esparsidade", ("--out-dir", "."), ("sparsity.pdf",)),
    "tdbn_figures": ("Normalização tdBN", ("--out-dir", "."), ("tdbnScaleProblem.pdf",)),
    "wavelet_flatness_figure": ("Planicidade das wavelets", ("--out-dir", "."), ("daubechies.pdf", "noMaximallyFlat.pdf")),
    "wavelet_mirroring_figure": ("Espelhamento das wavelets", (), ("waveletMirroring.pdf",)),
    "wavelet_phase_figure": ("Fase das wavelets", (), ("waveletPhaseResponse.pdf",)),
}


def _figure(stem, label, arguments, files):
    steps = [Step((PY, f"generate_{stem}.py", *arguments), IMAGES)]
    makes = [rel(IMAGES / f) for f in files]
    drawn = [Path(f).stem for f in files if f.endswith(".tex") and f != "bandLabels.tex"]
    if drawn:  # a TikZ source is not a picture: also compile it to look at
        steps.append(centre("tikz_previews.py", *drawn))
        makes += [rel(TIKZ_OUT / f"{name}.pdf") for name in drawn]
    needs = ("python",) + (("coretto",) if str(CORETTO) in arguments else ()) + (("latex",) if drawn else ())
    return Target(label, tuple(steps), needs, tuple(makes), f"images/generate_{stem}.py", "segundos")


FIGURES = Group("Figuras da tese", {
    **{stem: _figure(stem, *entry) for stem, entry in FIGURE_SCRIPTS.items()},
    "scale_groups": Target("Grupos das escalas (TikZ)",
                           (nn(PY, "scripts/analysis/thesis_scale_groups_figure.py", "--level", "4", "--out",
                               str(IMAGES / "gruposEscala.tex")), centre("tikz_previews.py", "gruposEscala")),
                           ("python", "latex"), (rel(IMAGES / "gruposEscala.tex"), rel(TIKZ_OUT / "gruposEscala.pdf")),
                           "scripts/analysis/thesis_scale_groups_figure.py", "segundos"),
    "tikz": Target("Ver todos os diagramas TikZ", (centre("tikz_previews.py", "--all"),), ("latex",),
                   (rel(TIKZ_OUT) + "/*.pdf",),
                   "Compila cada images/*.tex sozinho, com o preâmbulo da tese, só para olhar. Não muda a tese.", "20 s"),
})


# ── Tables and analyses ───────────────────────────────────────────────────────────────────────

PROF, RES = "src/experiments/thesis/profiles", "results/thesis"
TABLES = "../../documentation/00-thesis/monography/tables"
TAB = rel(MONO / "tables")

# Every command of this group is one that thesis_rebuild_from_results.sh runs, with the same
# arguments: tests/test_catalogue.py compares them, so the two cannot drift apart.
TABLES_GROUP = Group("Tabelas e testes da tese", {
    "ranking": Target("Ordenação das características", (nn(
        PY, f"{T}/01_thesis_phase00_rank.py", "--profiles-dir", f"{PROF}/phase00", "--results-dir", f"{RES}/phase00",
        "--out", f"{RES}/phase00/winners.json", "--stability-out", f"{RES}/phase00/winner_stability.csv"),),
        ("python",), (f"software/nn/{RES}/phase00/winner*",), "Escolhe a vencedora por sinal.", "segundos"),
    "phase00": Target("Tabelas da seleção de características", (nn(
        PY, f"{T}/thesis_build_phase00_paraconsistent_tables.py", "--profiles-dir", f"{PROF}/phase00",
        "--results-dir", f"{RES}/phase00", "--tables-dir", TABLES),), ("python",), (f"{TAB}/phase00_*.csv",), "", "segundos"),
    "fixed": Target("Tabelas da configuração fixa", (
        nn(PY, f"{T}/thesis_build_phase01_auth_tables.py", "--protocol", "fixed", "--profiles-dir", f"{PROF}/phase01",
           "--results-dir", f"{RES}/phase01", "--tables-dir", TABLES),
        nn(PY, f"{T}/thesis_build_biomex_tables.py", "--protocol", "fixed", "--profiles-dir", f"{PROF}/biomex",
           "--results-dir", f"{RES}/biomex", "--coretto-profiles-dir", f"{PROF}/phase01",
           "--coretto-results-dir", f"{RES}/phase01", "--tables-dir", TABLES)),
        ("python",), (f"{TAB}/phase01_*.csv", f"{TAB}/biomex_*.csv"), "", "segundos"),
    "perfold": Target("Tabelas da escolha dentro de cada dobra", (
        nn(PY, f"{T}/thesis_build_phase01_auth_tables.py", "--protocol", "per-fold", "--profiles-dir", f"{PROF}/perfold",
           "--results-dir", f"{RES}/perfold", "--fixed-profiles-dir", f"{PROF}/phase01",
           "--fixed-results-dir", f"{RES}/phase01", "--tables-dir", TABLES),
        nn(PY, f"{T}/thesis_build_biomex_tables.py", "--protocol", "per-fold", "--profiles-dir", f"{PROF}/pfbiomex",
           "--results-dir", f"{RES}/pfbiomex", "--coretto-profiles-dir", f"{PROF}/perfold",
           "--coretto-results-dir", f"{RES}/perfold", "--tables-dir", TABLES)),
        ("python",), (f"{TAB}/perfold_*.csv", f"{TAB}/pfbiomex_*.csv"), "", "segundos"),
    "significance": Target("Testes de significância", (
        nn(f"{T}/03_thesis_phase01_significance.sh", f"{PROF}/phase01", f"{RES}/phase01"),
        nn(f"{T}/04_thesis_biomex_significance.sh", f"{PROF}/biomex", f"{RES}/biomex"),
        nn(f"{T}/10_thesis_perfold_significance.sh", f"{PROF}/perfold", f"{RES}/perfold"),
        nn(f"{T}/11_thesis_pfbiomex_significance.sh", f"{PROF}/pfbiomex", f"{RES}/pfbiomex")),
        ("python",), tuple(f"software/nn/{RES}/{p}/significance_*.csv" for p in ("phase01", "biomex", "perfold", "pfbiomex")),
        "", "menos de 1 min"),
    "tdbn": Target("Teste da normalização tdBN", (
        nn(f"{T}/12_thesis_tdbn_ablation.sh", f"{PROF}/pftdbn", f"{RES}/pftdbn"),
        nn(PY, f"{T}/12_thesis_tdbn_ablation_report.py", "--results-dir", f"{RES}/pftdbn", "--perfold-results",
           f"{RES}/perfold", "--pfbiomex-results", f"{RES}/pfbiomex", "--out-dir", f"{RES}/pftdbn_report",
           "--tables-dir", TABLES)),
        ("python",), (f"{TAB}/tdbn_ablation.csv", f"software/nn/{RES}/pftdbn_report/*"), "", "segundos"),
    "networks": Target("Tabelas da escolha da configuração das redes", (nn(
        PY, f"{T}/13_thesis_neuron_ablation_tables.py", "--profiles-root", PROF, "--surrogates",
        "src/experiments/thesis/lib/include/ThesisSurrogate.hpp", "--tables-dir", TABLES),),
        ("python",), (f"{TAB}/ablacaoRedesBracos.tex", f"{TAB}/gradienteFormatos.tex"), "", "segundos"),
    "world": Target("Análises da disfonia simulada (WORLD)", (
        nn(PY, f"{T}/08_thesis_world_analysis.py", "--protocol", "fixed", "--features", f"{RES}/world_margin",
           "--profiles-root", PROF, "--results-root", RES, "--out", f"{RES}/world_analysis"),
        nn(PY, f"{T}/08_thesis_world_analysis.py", "--protocol", "per-fold", "--bases", "coretto2017,biomex2021",
           "--profiles-root", PROF, "--results-root", RES, "--out", f"{RES}/world_analysis"),
        nn(PY, f"{T}/09_thesis_world_floor.py", "--features", f"{RES}/world_margin",
           "--out", f"{RES}/world_analysis/world_floor.json")),
        ("python",), (f"software/nn/{RES}/world_analysis/*",), "", "cerca de 1 min"),
    "eeg_power": Target("Potência do EEG por banda", (nn(
        PY, "scripts/analysis/thesis_eeg_band_power.py", "--db", str(CORETTO), "--out", f"{RES}/eeg_band_power.csv"),),
        ("python", "coretto"), (f"software/nn/{RES}/eeg_band_power.csv",), "", "cerca de 1 min"),
})


# ── The C++ program ───────────────────────────────────────────────────────────────────────────


def cmake_targets():
    """The names the configured build tree can compile."""
    result = subprocess.run(["cmake", "--build", BUILD, "--target", "help"], cwd=NN, capture_output=True, text=True, check=False)
    return sorted(set(re.findall(r"^([\w+-]+): phony$", result.stdout, re.M)))


def thesis_profiles():
    """Every thesis profile, relative to software/nn."""
    return sorted(str(p.relative_to(NN)) for p in (NN / PROF).rglob("*.json"))


def build(*targets):
    """A step that compiles CMake targets (all when none is named)."""
    return nn("cmake", "--build", BUILD, *(("--target", *targets) if targets else ()), "-j", JOBS)


CODE = Group("Código C++", {
    "configure": Target("Configurar (CMake)", (nn("cmake", "--preset=max-performance"),), ("cpp",), (),
                        "Necessário na primeira vez e depois de mudar um CMakeLists.txt.", "1 min"),
    "thesis": Target("Compilar o programa da tese", (build("thesis"),), ("cpp",), (), "", "segundos a alguns minutos"),
    "meeting01": Target("Compilar o estudo preliminar", (build("meeting01"),), ("cpp",), (), "", "segundos a alguns minutos"),
    "all": Target("Compilar tudo", (build(),), ("cpp",), (), "Programas e testes.", "minutos (a primeira vez, bem mais)",
                  manual=True),
    "one": Target("Compilar um alvo…", (build("{target}"),), ("cpp",), (), "Qualquer alvo do CMake.", manual=True,
                  asks=(Ask("target", "Nome do alvo", "layers_spiking_basic_gtest", r"[\w.+-]+", cmake_targets),)),
    "test": Target("Rodar os testes de C++", (nn("ctest", "--test-dir", BUILD, "--output-on-failure", "-j", "4"),),
                   ("cpp",), (), "Todos os testes já compilados.", "cerca de 10 min", manual=True),
    "test_one": Target("Rodar alguns testes…", (nn("ctest", "--test-dir", BUILD, "--output-on-failure", "--no-tests=error",
                                                 "-j", "4", "-R", "{filter}"),), ("cpp",), (),
                       "Os testes cujo nome contém o texto dado (nome da suíte).", manual=True,
                       asks=(Ask("filter", "Parte do nome do teste", "LifBPTT", r"\S.*"),)),
    "python_tests": Target("Rodar os testes de Python", (
        nn(PY, "-m", "pytest", "-q", "scripts/testing", str(HERE / "tests")),), ("python",), (), "", "cerca de 2 min"),
    "cppcheck": Target("Análise estática: cppcheck", (build("analysis-cppcheck"),), ("cpp", "analysis"), (), "", "minutos",
                       manual=True),
    "clang_tidy": Target("Análise estática: clang-tidy", (build("analysis-clang-tidy"),), ("cpp", "analysis"), (), "",
                         "dezenas de minutos", manual=True),
})


# ── The articles and the slides ───────────────────────────────────────────────────────────────

M = "scripts/pipeline/meeting01"
DATA = "../../documentation/07-articlesProduced/meeting01/data"
DATA_REL = rel(PAPER / "data")

DOCUMENTS = Group("Artigos e apresentações", {
    "paper_data": Target("Artigo: refazer dados e tabelas", (
        nn(PY, f"{M}/03_meeting01_pca_mean_baselines.py", "--results-dir", "results/meeting01", "--run-tag", "meeting01_loso",
           "--profile", "src/experiments/meeting01/profiles/meeting01-loso.json"),
        nn(PY, f"{M}/02_meeting01_build_loso_paper_data.py", "--results-dir", "results/meeting01", "--run-tag", "meeting01_loso",
           "--data-dir", DATA),
        nn(PY, f"{M}/04_meeting01_significance_tests.py", "--results-dir", "results/meeting01", "--run-tag", "meeting01_loso",
           "--out-dir", DATA),
        nn(PY, f"{M}/09_meeting01_energy_breakeven.py", "--report", "--data-dir", DATA),
        nn(PY, f"{M}/10_meeting01_learning_curves.py", "--report", "--data-dir", DATA)),
        ("python",), (f"{DATA_REL}/*",),
        "Do results/meeting01 para os arquivos que o artigo lê. Recusa resultados de outro formato.", "minutos", manual=True),
    "paper": Target("Artigo do estudo preliminar (PDF)", latex(PAPER, "paper"), ("latex",), (rel(PAPER / "paper.pdf"),),
                    "", "menos de 1 min"),
    "article": Target("Artigo de revisão (PDF)", latex(ARTICLE, "article"), ("latex",), (rel(ARTICLE / "article.pdf"),),
                      "", "menos de 1 min"),
    "defence": Target("Apresentação da defesa (PDF)", latex(DEFENCE, "apresentacao"), ("latex",),
                      (rel(DEFENCE / "apresentacao.pdf"),), "", "menos de 1 min"),
    "lecture": Target("Palestra BitNets e redes de pulso (PDF)", latex(LECTURE, "apresentacao"), ("latex",),
                      (rel(LECTURE / "apresentacao.pdf"),), "", "menos de 1 min"),
    "lecture_thesis": Target("Palestra, versão da tese (PDF)", latex(LECTURE, "apresentacao-tese"), ("latex",),
                             (rel(LECTURE / "apresentacao-tese.pdf"),), "", "menos de 1 min"),
})


# ── Experiments on this machine ───────────────────────────────────────────────────────────────

THESIS_BIN = f"{BUILD}/src/experiments/thesis/thesis"
EXPERIMENTS = Group("Experimentos nesta máquina", {
    "profile": Target("Rodar um perfil da tese…", (nn(THESIS_BIN, "--config", "{profile}"),), ("thesis_bin", "coretto"), (),
                      "Um arquivo de src/experiments/thesis/profiles. Grava em results/thesis, por cima do que houver.",
                      "minutos a horas", "Reescreve os resultados desse perfil em results/thesis.", manual=True,
                      asks=(Ask("profile", "Caminho do perfil, a partir de software/nn",
                                f"{PROF}/phase00/p00_pca_k8_voice.json", r"src/experiments/thesis/profiles/[\w./-]+\.json", thesis_profiles),)),
    "smoke": Target("Teste curto de todos os perfis", (nn("scripts/testing/run_thesis_smoke.sh", "all"),),
                    ("thesis_bin", "coretto", "terminal"), (), "Os mesmos caminhos do código, com parâmetros mínimos.",
                    "mais de 1 h", "São mais de 300 execuções curtas.", "terminal", True),
    "profiles": Target("Rodar a tese inteira nesta máquina", (nn("scripts/testing/run_thesis_profiles.sh"),),
                       ("thesis_bin", "coretto", "biomex", "terminal"), (),
                       "Pergunta qual fase rodar. Continua de onde parou.", "dias a semanas",
                       "Leva dias a semanas e escreve em results/thesis. Para isso existe o grid.", "terminal", True),
    "calibration": Target("Calibração da disfonia (Praat)", (nn(
        PY, f"{T}/05_thesis_dysphonia_calibration.py", "--db", str(CORETTO), "--subjects", "S10", "S03", "--jobs", JOBS,
        "--out-dir", str(OUT / "calibration")),), ("python", "coretto"), (rel(OUT / "calibration") + "/*",),
        "Escreve numa pasta à parte. A calibração usada pela tese não muda.", "cerca de 50 min",
        "Leva cerca de 50 min e ocupa todos os núcleos.", manual=True),
})


# ── The bases ─────────────────────────────────────────────────────────────────────────────────

BASES = Group("Bases de dados", {
    "coretto": Target("Conferir a base de Coretto com o artigo", (nn(PY, "scripts/data/coretto_verify_paper.py", "--db", str(CORETTO)),),
                      ("python", "coretto"), (), "Compara as contagens com as tabelas do artigo.", "segundos"),
    "biomex": Target("Conferir a BIOMEX-DB com os originais", (nn(
        PY, "scripts/data/biomex_verify.py", "--src", str(DATABASES / "biomex/extracted"), "--db", str(BIOMEX)),),
        ("python", "biomex"), (), "Refaz a conversão por outro caminho e compara.", "minutos", manual=True),
    "facts": Target("Fatos das bases citados na tese", (nn(
        PY, "scripts/analysis/thesis_base_facts.py", "--biomex", str(BIOMEX), "--coretto", str(CORETTO),
        "--out", f"{RES}/base_facts.csv"),), ("python", "coretto", "biomex"), (f"software/nn/{RES}/base_facts.csv",), "", "segundos"),
})


# ── The cluster (the "Grid" tab submits and follows jobs; these are the older tools) ──────────

def grid_group():
    """The commands of the cluster, with the folders and processors of the settings."""
    chosen = settings.load()
    thesis, paper, cpus = chosen["thesis_folder"], chosen["paper_folder"], chosen["build_cpus"]
    return Group(f"{settings.cluster()['CLUSTER_NAME']}: instalar e acompanhar", {
        "watch": Target("Acompanhar as fases da tese (terminal)", (nn(f"{T}/thesis_grid_watch.sh", GRIDUNESP_REMOTE_DIR="{folder}"),),
                        ("grid", "terminal"), (), "Mostra a unidade, as dobras e o tempo restante de cada tarefa.",
                        mode="terminal", manual=True,
                        asks=(Ask("folder", "Pasta no grid", thesis, settings.FOLDER),)),
        "deploy_networks": Target(f"Instalar o programa da tese ({thesis})", (nn(
            f"{M}/gridunesp_deploy.sh", SKIP_ENV_SETUP="if-present", GRIDUNESP_REMOTE_DIR=thesis, GRIDUNESP_TARGETS="thesis", GRIDUNESP_BUILD_CPUS=cpus),),
            ("grid",), (), "Envia o código desta pasta e compila no grid.", "10 a 30 min",
            "Troca o programa instalado no grid. A memória das características precisa ser refeita depois (etapa de 3 h). "
            "O próprio script recusa se houver trabalho rodando nessa pasta.", manual=True),
        "deploy_paper": Target(f"Instalar o estudo preliminar ({paper})", (nn(
            f"{M}/gridunesp_deploy.sh", SKIP_ENV_SETUP="if-present", GRIDUNESP_REMOTE_DIR=paper, GRIDUNESP_TARGETS="meeting01", GRIDUNESP_BUILD_CPUS=cpus),),
            ("grid",), (), "Envia o código desta pasta e compila no grid.", "10 a 30 min",
            "Troca o programa instalado no grid. O próprio script recusa se houver trabalho rodando nessa pasta.", manual=True),
    })


# ── The Raspberry Pi (its tab follows the measurement) ────────────────────────────────────────

RESPONSE = (f"software/nn/{RES}/response_time/*", rel(MONO / "tables/response_time.csv"))
QUIET = "Durante a medição, não entre no Raspberry Pi e não rode mais nada nele: qualquer outro uso aumenta os tempos medidos."
RASPBERRY = Group("Raspberry Pi: tempo de resposta", {
    "build": Target("Compilar o programa que mede", (nn(PY, RESPONSE_TIME, "--build"),), ("python", "cpp", "docker"), (),
                    "Compila nesta máquina, com o nosso código C++, o programa que roda no Raspberry Pi. Refaça depois de mudar o C++.", "5 a 15 min", manual=True),
    "missing": Target("Medir o que falta", (nn(PY, RESPONSE_TIME, "--measure", "--missing"),), ("python", "raspberry"), RESPONSE,
                      "Mede no Raspberry Pi as tabelas de tempo que faltam ou ficaram desatualizadas e faz o relatório. " + QUIET, "até 1 hora", manual=True),
    "all": Target("Medir tudo de novo", (nn(PY, RESPONSE_TIME, "--measure"),), ("python", "raspberry"), RESPONSE,
                  "Repete todas as medidas no Raspberry Pi e faz o relatório. " + QUIET, "cerca de 1 hora",
                  "Repete todas as medidas, e as de agora são trocadas pelas novas. " + QUIET, manual=True),
    "report": Target("Fazer o relatório", (nn(PY, RESPONSE_TIME),), ("python",), RESPONSE,
                     "Soma as partes de cada autenticação, compara com o limite de 2 s e escreve a tabela da tese. Não entra no Raspberry Pi.", "segundos", manual=True),
})


# ── The other programs of the repository ──────────────────────────────────────────────────────

APPS = Group("Programas", {
    "microscope": Target("Microscópio de experimentos", (Step((PY, "-m", "experiment_microscope"), MICROSCOPE,
                                                             {"PYTHONPATH": str(MICROSCOPE / "src")}),),
                         ("microscope",), (), "Recalcula cada número a partir do sinal.", mode="app", manual=True),
    "lab": Target("Laboratório de redes eficientes", (Step((PY, "-m", "efficient_nn_lab"), LAB, {"PYTHONPATH": str(LAB / "src")}),),
                  ("lab",), (), "Demonstrações da palestra.", mode="app", manual=True),
    "dashboard": Target("Painel web do estudo preliminar", (nn(
        PY, f"{M}/dashboard/server.py", "--results-dir", "results/meeting01", "--run-tag", "meeting01_loso"),),
        ("dashboard",), (), "Fica rodando; o endereço aparece na saída. Termine com Parar.", "até você parar", manual=True, endless=True),
})


GROUPS = {
    "thesis": THESIS, "figures": FIGURES, "tables": TABLES_GROUP, "code": CODE, "documents": DOCUMENTS,
    "grid": grid_group(), "raspberry": RASPBERRY, "experiments": EXPERIMENTS, "bases": BASES, "apps": APPS,
}


# ── Files to look at that no target writes ────────────────────────────────────────────────────


def media(groups):
    """Return {label: [paths]} of the pictures and documents that no target above writes."""
    made = {p for group in groups.values() for target in group.targets.values() for p in written(target)}
    pictures = sorted(p for p in IMAGES.iterdir()
                      if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".svg"} and p not in made)
    papers = sorted((REPO / "documentation/03-articlesToRead").rglob("*.pdf"))
    return {"Outras figuras da pasta da tese": pictures, "Projeto de pesquisa": [REPO / "documentation/projeto_de_pesquisa.pdf"],
            "Artigos lidos": papers}


def written(target):
    """The files a target writes, as they are on disk now."""
    return sorted({p for pattern in target.makes for p in REPO.glob(pattern) if p.is_file()})

