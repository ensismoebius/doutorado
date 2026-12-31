#!/usr/bin/env python3
"""thesis_pool_units.py -- which thesis grid units train and which only score a network trained before.

ONE place used by both thesis_gridunesp.sbatch and command_center/campaigns.py.

Rules (reading profile JSON, never relying on the profile filename):
  - For perfold | pfbiomex | pfworld | pfbxworld:
      * score: the DSNN and the ANN with the full extractor set, on the clean and on the altered voice. Their networks
               are those of the network tests (pfneuron, pfskip), chosen per fold by 20_thesis_pool_choice.py. The
               clean units run too, in minutes: the tables, tests and numbers then read the files they always read, and
               each error has to repeat the one the test measured.
      * train: classifier.type == "cosine", OR selection.extractor_candidates is a single-family
               control subset (cmp-hc / cmp-ae / cmp-pca: fewer candidates than the full Phase 00 set)
  - For all other phases: every unit is "train".

Usage:
  python3 thesis_pool_units.py list perfold src/experiments/thesis/profiles/perfold 1
      (phase, folder of its profiles, and 1 for one unit per repetition or 0 for one per profile) Prints "<profile_path>\\t<rep_or_->\\t<unit_id>\\t<kind>" (or --short for "<unit_id>\\t<kind>").
  python3 thesis_pool_units.py slice <profile_json> <rep_or_-> <choices_json> <out_json> [--nn-root <dir>]
      Writes the choices of one score unit, checked, for --score-only-choices, and prints its model files.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import struct
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
POOL_PHASES = {"perfold", "pfbiomex", "pfworld", "pfbxworld", "pfext"}
FULL_FAMILIES = {"autoencoder", "handcrafted", "pca"}


def _load_pool_mod():
    p = pathlib.Path(__file__).resolve().parent / "20_thesis_pool_choice.py"
    spec = importlib.util.spec_from_file_location("thesis_pool_choice", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def classify_profile(phase: str, prof: dict) -> str:
    """Return 'train' or 'score' from the profile JSON."""
    if phase not in POOL_PHASES:
        return "train"
    clf = prof.get("classifier", {})
    ctype = clf.get("type")
    if ctype == "cosine":
        return "train"
    deg = prof.get("degradation") or {}
    if ctype == "dsnn" and deg.get("enabled") is True:
        return "score"
    if phase == "pfext" and prof.get("experiment", {}).get("run_tag", "").endswith("_clean"):
        return "score"
    cands = prof.get("selection", {}).get("extractor_candidates") or []
    fams = {c.get("feature_extraction", {}).get("strategy") for c in cands}
    if ctype in ("dsnn", "ann") and not deg.get("enabled") and fams != FULL_FAMILIES:
        return "train"  # cmp-hc / cmp-ae / cmp-pca single-family control
    if ctype in ("dsnn", "ann") and not deg.get("enabled"):
        return "score"
    raise ValueError(f"{phase}: no rule for classifier {ctype!r} with degradation {deg!r}; add one before sending it")


def unit_id(profile_path: pathlib.Path, rep: str) -> str:
    stem = profile_path.stem
    return stem if rep == "-" else f"{stem}.rep{rep}"


def list_units(phase: str, profiles_dir: pathlib.Path, split_repeats: bool) -> list[tuple[pathlib.Path, str, str, str]]:
    out = []
    for p in sorted(profiles_dir.glob("*.json")):
        prof = json.loads(p.read_text(encoding="utf-8"))
        reps = prof["experiment"]["repeats"]
        if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
            raise ValueError(f"{p}: experiment.repeats must be a positive integer, got {reps!r}")
        kind = classify_profile(phase, prof)
        for k in (range(reps) if split_repeats else ["-"]):
            rep = str(k)
            out.append((p, rep, unit_id(p, rep), kind))
    return out


def source_of(dataset: dict) -> tuple[str, str]:
    """(base, source) of a profile, by the names 20_thesis_pool_choice.py gives them."""
    base = {"coretto2017": "coretto2017", "biomex2021": "biomex"}[dataset["source"]]
    condition = {"pronounced": "pron", "imagined": "imag", None: ""}[dataset.get("eeg_condition")]
    kind = {"voice": "voice", "eeg": "eeg", "fused": dataset.get("fusion_mode")}[dataset["modality"]]
    return base, kind + condition


def selection_for_the_program(ranked: dict, trained: dict, layer: str) -> dict:
    """The "selection" block of a chosen fold, copied from the runs, with every field FoldCheckpoint.cpp reads.

    ranked: the fold's record in the run that ranked every extractor; trained: in the run that trained the network.
    grid_index becomes the point of the chosen network. mean_inner_eer stays that of the output layer, as the run wrote
    it; the value a hidden layer was chosen by is mean_inner_eer_hidden.
    """
    chosen = trained["hidden_grid_index"] if layer == "hidden" else trained["grid_index"]
    return {"extractors": ranked["extractors"], "extractor_index": ranked["extractor_index"],
            "grid": [{"inner_eer_hidden": [], "mean_inner_eer_hidden": None, **point} for point in trained["grid"]],
            "grid_index": chosen, "hidden_grid_index": trained.get("hidden_grid_index"),
            "param_count": trained["grid"][chosen]["param_count"],
            "fold_ms": 0.0}  # the program writes its own


def as_the_program_keeps_it(value):
    """value with every real number rounded to the 32 bits the program holds it in.

    A summary records the configuration the program read, so the 0.1 of a profile is 0.10000000149011612 there. Both sides
    of a comparison go through here, and the comparison itself stays exact: no tolerance.
    """
    if isinstance(value, dict):
        return {k: as_the_program_keeps_it(v) for k, v in value.items()}
    if isinstance(value, list):
        return [as_the_program_keeps_it(v) for v in value]
    return struct.unpack("f", struct.pack("f", value))[0] if isinstance(value, float) else value


def slice_choices(profile_path: pathlib.Path, rep: str, choices_path: pathlib.Path, out_path: pathlib.Path,
                  nn_root: pathlib.Path = NN) -> list[str]:
    """Write to out_path the choices of ONE score unit, in the form the program reads, and return its model files.

    The program looks a choice up by "<dataset.source>/<dataset.modality>/...", which does not tell two fusions apart,
    and hashes every file the choices came from, which a node does not hold. So a unit gets a file of its own:
    its folds only, under the program's names, with the hash of its models only. Each model is checked here against
    the hash recorded when the choice was made. A fold without a choice is refused; nothing falls back to training.
    """
    mod = _load_pool_mod()
    prof = json.loads(profile_path.read_text(encoding="utf-8"))
    if classify_profile(profile_path.parent.name, prof) != "score":
        raise SystemExit(f"[pool-units] REFUSED: {profile_path} is not a unit that only scores")
    if not choices_path.is_file():
        raise SystemExit(f"[pool-units] REFUSED: missing choices file {choices_path} (run 20_thesis_pool_choice.py --write-decisions first)")
    data = json.loads(choices_path.read_text(encoding="utf-8"))
    recorded = data["inputs"]
    if not recorded or mod._combined_sha(recorded) != data["inputs_sha256"]:
        raise SystemExit(f"[pool-units] REFUSED: {choices_path} was changed after it was written")
    if data["seed_rule"] != prof["experiment"]["seed_rule"]:
        raise SystemExit(f"[pool-units] REFUSED: seed rule {data['seed_rule']!r} in the choices, {prof['experiment']['seed_rule']!r} in {profile_path}")
    base, source = source_of(prof["dataset"])
    if profile_path.parent.name == "pfext":
        fam = next((f for f in ("hc", "ae", "pca") if f"_{f}_" in profile_path.stem), None)
        if fam is None:
            raise SystemExit(f"[pool-units] REFUSED: cannot tell extractor family of pfext profile {profile_path}")
        source = f"voice_{fam}"
    text = {"dependent": "dep", "independent": "indep"}[prof["classifier"]["text_mode"]]
    network = prof["classifier"]["type"]
    mine = as_the_program_keeps_it([c["feature_extraction"] for c in prof["selection"]["extractor_candidates"]])
    runs: dict[str, dict] = {}

    def fold_of(summary: str, fold: int) -> tuple[list, dict]:
        """The extractors a run offered and its record of one fold, from the very file the choice was made from."""
        if summary not in runs:
            if mod._sha256_file(nn_root / summary) != recorded.get(summary):
                raise SystemExit(f"[pool-units] REFUSED: {summary} is not the one the choice was made from")
            runs[summary] = json.loads((nn_root / summary).read_text(encoding="utf-8"))
        run = runs[summary]
        return (as_the_program_keeps_it([c["feature_extraction"] for c in run["config"]["selection"]["extractor_candidates"]]),
                next(m for m in run["results"][0]["fold_models"] if m["fold"] == fold)["selection"])

    choices, models = {}, {}
    for r in range(int(prof["experiment"]["repeats"])) if rep == "-" else [int(rep)]:
        for f in range(int(prof["training"]["k_folds"])):
            tail = f"{text}/{network}/rep{r}/fold{f}"
            name = f"{base}/{source}/{tail}"
            choice = data["choices"].get(name)
            if choice is None:
                raise SystemExit(f"[pool-units] REFUSED: {choices_path} has no choice for {name}")
            # The ranking comes from a run that offered every extractor; the residual test offers a shorter list.
            offered, ranked = fold_of(choice["ranking_path"], f)
            if offered != mine:
                raise SystemExit(f"[pool-units] REFUSED: {profile_path} does not offer the extractors {choice['ranking_path']} ranked")
            own, trained = fold_of(choice["summary_path"], f)
            if own[trained["extractor_index"]] != mine[ranked["extractor_index"]]:
                raise SystemExit(f"[pool-units] REFUSED: the network of {name} was not trained on the vectors of the fold's extractor")
            model = choice["model_path"]
            if not (nn_root / model).is_file() or mod._sha256_file(nn_root / model) != recorded.get(model):
                raise SystemExit(f"[pool-units] REFUSED: missing or changed model file {model}")
            models[model] = recorded[model]
            choices[f"{prof['dataset']['source']}/{prof['dataset']['modality']}/{tail}"] = {
                **choice, "selection": selection_for_the_program(ranked, trained, choice["layer"])}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"seed_rule": data["seed_rule"], "all_choices_sha256": data["inputs_sha256"],
                                    "inputs": models, "inputs_sha256": mod._combined_sha(models), "choices": choices}, indent=2) + "\n", encoding="utf-8")
    return sorted(models)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("phase")
    p_list.add_argument("profiles_dir", type=pathlib.Path)
    p_list.add_argument("split_repeats", choices=("0", "1"))
    p_list.add_argument("--short", action="store_true", help="Print '<unit>\\t<kind>' only.")

    p_st = sub.add_parser("slice")
    p_st.add_argument("profile_json", type=pathlib.Path)
    p_st.add_argument("rep")
    p_st.add_argument("choices_json", type=pathlib.Path)
    p_st.add_argument("out_json", type=pathlib.Path)
    p_st.add_argument("--nn-root", type=pathlib.Path, default=NN)

    args = ap.parse_args(argv)
    if args.cmd == "list":
        rows = list_units(args.phase, args.profiles_dir, args.split_repeats == "1")
        for p, rep, uid, kind in rows:
            if args.short:
                print(f"{uid}\t{kind}")
            else:
                print(f"{p}\t{rep}\t{uid}\t{kind}")
        return 0
    models = slice_choices(args.profile_json, args.rep, args.choices_json, args.out_json, nn_root=args.nn_root)
    for mp in models:
        print(mp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
