"""The explanations of the grid tab: none missing, none for what no longer exists, their facts still true, and new experiments."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaigns
import discovery
import explain
import workflow
from catalogue import NN


@pytest.fixture(scope="module")
def known():
    """The real experiments."""
    return campaigns.load()


def text(key):
    """Everything said of an experiment."""
    return " ".join(t for _, t in explain.EXPERIMENTS[key])


def test_every_step_and_every_experiment_is_explained(known):
    assert set(explain.STEPS) == set(workflow.MAKERS)
    for campaign in known.values():  # written, or taken from its own files
        assert len(explain.experiment(campaign, known)) >= 4, campaign.key
    assert set(explain.EXPERIMENTS) - set(known) == set(), "these experiments no longer exist"


def profile(modality="voice", repeats=3, selection=True, classifier=True, offers="handcrafted", **training):
    """A profile with what the centre reads."""
    return {"experiment": {"run_tag": "x", "repeats": repeats}, "dataset": {"source": "biomex2021", "modality": modality},
            "selection": {"enabled": selection, "extractor_candidates": [{"feature_extraction": {"strategy": offers}}]}, "classifier": {"enabled": classifier, "type": "dsnn"}, "training": training}


@pytest.fixture
def new_phase(tmp_path, monkeypatch):
    """add(name, profiles, sent=True, cached=True): a phase nobody told the centre about, on disk and in the job scripts."""
    scripts = {}
    read = campaigns._script
    monkeypatch.setattr(campaigns, "_script", lambda path: scripts.get(path) or read(path))
    monkeypatch.setattr(campaigns, "PROFILES", tmp_path)
    monkeypatch.setattr(campaigns, "_followers", dict)  # the scripts of the repository follow phases that are not in this folder

    def add(name, profiles, sent=True, cached=True):
        (tmp_path / name).mkdir()
        for stem, content in profiles.items():
            (tmp_path / name / f"{stem}.json").write_text(json.dumps(content))
        if sent:
            scripts[campaigns.THESIS] = read(campaigns.THESIS).replace("  phase01|biomex|perfold|", f"  {name}|phase01|biomex|perfold|")  # the SPLIT_REPEATS line, not the one of the altered voices
        if cached:
            scripts[campaigns.WARM] = read(campaigns.WARM).replace('in ("perfold",', f'in ("{name}", "perfold",')
    monkeypatch.setattr(campaigns, "_warm_campaign", lambda: campaigns.Campaign("warm", "Memória", "thesis", campaigns.WARM, "w", "", (), track="dobra"))
    return add


def test_a_new_phase_finds_its_place_its_tasks_its_trial_and_its_explanation(new_phase):
    new_phase("zznew", {f"zz_{arm}_{signal}": profile(signal, snn_time_steps=steps) for arm, steps in (("t8", 8), ("t64", 64))
                        for signal in ("voice", "eeg")})
    new = campaigns.load()["zznew"]
    assert (new.track, new.needs, new.label, len(new.tasks)) == ("dobra", ("warm",), "Fase nova: zznew", 12)
    assert new.smoke == ("zz_t64_eeg.rep0", "zz_t8_eeg.rep0")
    rows = dict(explain.experiment(new, campaigns.load()))
    assert "BIOMEX-DB; voz e EEG" in rows["Dados"] and "passos de tempo (8, 64)" in rows["O que muda"]
    assert rows["Tamanho"].startswith("12 tarefas") and "Em cada dobra" in rows["Como escolhe"] and "explain.py" in rows["Ainda falta"]
    assert campaigns.forgotten(campaigns.load()) == []


@pytest.mark.parametrize(("declares", "place"), [({"selection": False}, ("fixa", ("phase00",))),
                                                 ({"selection": False, "classifier": False}, ("fixa", ()))])
def test_the_place_comes_from_what_the_profiles_declare(declares, place):
    assert campaigns.place_of({"a": profile(**declares)}) == place


def test_a_phase_the_job_scripts_do_not_know_is_pointed_out(new_phase):
    new_phase("zznew", {"zz_a_voice": profile()}, sent=False)
    assert "zznew" in campaigns.forgotten(campaigns.load())[0] and campaigns.THESIS in campaigns.forgotten(campaigns.load())[0]


def test_a_phase_without_its_preparation_is_pointed_out(new_phase):
    new_phase("zznew", {"zz_a_voice": profile()}, cached=False)
    assert campaigns.WARM in campaigns.forgotten(campaigns.load())[0]


def test_a_phase_that_offers_no_handcrafted_features_needs_no_preparation(new_phase):
    new_phase("zznew", {"zz_a_voice": profile(offers="autoencoder")}, cached=False)
    known = campaigns.load()
    assert (known["zznew"].track, known["zznew"].needs, campaigns.forgotten(known)) == ("dobra", (), [])


def test_new_scripts_bring_their_name_their_results_and_the_tables_of_an_experiment():
    """A job script and a tables script, written in the repository, reach the grid tab with no change to the centre."""
    folder = NN / "scripts/pipeline/thesis"
    job, tables = folder / "zz_test_new_job.sbatch", folder / "zz_test_new_tables.py"
    try:
        job.write_text('#!/bin/bash\n# zz_test_new_job.sbatch -- counts something.\n#SBATCH --job-name=thesis-zz\n#SBATCH --time=02:00:00\n'
                       'OUT=results/thesis/zz_new\n')
        tables.write_text('# command-center: label="Tabelas novas" args="--k 1" after="pfneuron zz_test_new_job"\n')
        discovery.forget()
        known = campaigns.load()
        new = known["zz_test_new_job"]
        assert (new.results, new.program) == ("results/thesis/zz_new", "thesis")
        assert "counts something" in dict(explain.experiment(new, campaigns.load()))["O que o script diz"]
        mine = next(a for a in new.after if a.endswith("zz_test_new_tables"))
        assert mine in known["pfneuron"].after and known["pfneuron"].after[-1] == "thesis:pdf"
        tables.write_text('# command-center: after="nothing_has_this_name"\n')
        discovery.forget()
        assert "nothing_has_this_name" in campaigns.forgotten(campaigns.load())[0]
    finally:
        job.unlink()
        tables.unlink()
        discovery.forget()


def test_the_facts_in_the_texts_are_those_of_the_project(known):
    with (NN / "results/thesis/base_facts.csv").open(encoding="utf-8") as file:
        facts = {row["key"]: row["value"] for row in csv.DictReader(file)}
    for key in ("perfold", "phase01"):
        assert f"{facts['base.coretto.subjects']} pessoas" in text(key)
    for key in ("pfbiomex", "pfbxworld", "biomex", "bxworld"):
        assert f"{facts['base.biomex.kept']} pessoas" in text(key)
    profile = json.loads(next((campaigns.PROFILES / "perfold").glob("*.json")).read_text(encoding="utf-8"))
    assert f"divididas em {profile['training']['k_folds']} grupos" in explain.FOLD
    paper = json.loads((NN / "src/experiments/meeting01/profiles/meeting01-loso.json").read_text(encoding="utf-8"))
    assert f"{paper['dataset']['window_size']} amostras" in text("window")
    assert f"{len(known['loso'].tasks) // 4} divisões por base" in text("loso")


def test_the_words_the_author_finds_opaque_stay_out():
    said = " ".join(t for rows in (*explain.STEPS.values(), *explain.EXPERIMENTS.values()) for row in rows for t in row).lower()
    assert not [w for w in ("célula", "grade", "baseline", "array", "slurm", "phase", "fold", "deploy") if w in said]


def test_the_text_escapes_what_would_be_markup():
    assert "&lt;i&gt;" in explain.as_paragraphs((("a", "<i>"),), "#000").replace(">", "&gt;")


def test_each_experiment_says_what_comes_after_it(known):
    row = {k: explain.experiment(c, known)[-1] for k, c in known.items()}
    assert "precisa rodar de novo" in row["windowval"][1] and "comparação principal" not in row["windowval"][1]  # its tables read the chosen window
    assert "medida da janela" in row["loso"][1]
    assert "usam os dados que ele calcula" in row["warm"][1]
    assert "Nenhum outro experimento depende dele" in row["perfold"][1]


def test_the_box_of_the_text_lists_what_is_missing():
    assert ('Ainda falta "A"', "Falta o script.") in explain.text_of_the_thesis([("A", "falta o script")])
    assert "Nada" in explain.text_of_the_thesis([])[-1][1]
