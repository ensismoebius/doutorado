#!/usr/bin/env python3
"""25_thesis_pfext_choices.py -- build results/thesis/pfext/fold_choices.json for scoring pfext.

Reads the 6 clean trained voice runs (18 units, 90 outer folds):
  - Coretto:  perfold/pf01_cmp-{hc,ae,pca}_voice_dep
  - BIOMEX-DB: pfext/pfbxext_cmp-{hc,pca}_voice_dep and pfneuron/pfbxn_base_voice_dep (AE)

Outputs fold_choices.json in the exact shape thesis_pool_units.py slice reads, with SHA-256 of
every summary, metrics CSV, and winning model file. Enforces seed_rule == 'mixed-v2', output layer
only, finite mean_inner_eer, and valid model_path inside software/nn.
"""
import argparse
import csv
import importlib.util
import json
import pathlib
import sys
from typing import Dict, List, Tuple

NN = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(NN / "scripts/pipeline"))
from parameter_decisions import DecisionError, in_one_line, require_same_seed_rule  # noqa: E402

_spec = importlib.util.spec_from_file_location("pool_choice", HERE / "20_thesis_pool_choice.py")
POOL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(POOL)

sys.path.insert(0, str(NN / "scripts/lib"))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
REPS = tuple(range(_PARAMS.get("experiment.seed.repeats")))
FOLDS = tuple(range(_PARAMS.get("experiment.folds.outer")))

SOURCES: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("coretto2017", "hc"): ("perfold", "pf01_cmp-hc_voice_dep"),
    ("coretto2017", "ae"): ("perfold", "pf01_cmp-ae_voice_dep"),
    ("coretto2017", "pca"): ("perfold", "pf01_cmp-pca_voice_dep"),
    ("biomex", "hc"): ("pfext", "pfbxext_cmp-hc_voice_dep"),
    ("biomex", "ae"): ("pfneuron", "pfbxn_base_voice_dep"),
    ("biomex", "pca"): ("pfext", "pfbxext_cmp-pca_voice_dep"),
}


def build_choices(nn_root: pathlib.Path, out_path: pathlib.Path) -> dict:
    seen_summaries: List[pathlib.Path] = []
    inputs_hashes: Dict[str, str] = {}
    choices: Dict[str, dict] = {}

    for (base, fam), (subdir, stem) in SOURCES.items():
        rdir = nn_root / "results/thesis" / subdir
        for rep in REPS:
            summary = rdir / f"e05_e05_{stem}_rep{rep}_summary.json"
            metrics = rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv"
            if not summary.is_file() or not metrics.is_file():
                raise DecisionError(f"Missing clean source for pfext: {summary} / {metrics}")
            data = json.loads(summary.read_text(encoding="utf-8"))
            fms = {int(fm["fold"]): fm for fm in data["results"][0]["fold_models"]}
            if set(fms) != set(FOLDS):
                raise DecisionError(f"{summary}: expected folds {FOLDS}, got {sorted(fms)}")
            eers = {int(r["fold"]): float(r["eer"]) for r in csv.DictReader(metrics.open(newline="", encoding="utf-8"))}
            if set(eers) != set(FOLDS):
                raise DecisionError(f"{metrics}: expected folds {FOLDS}, got {sorted(eers)}")
            sum_rel = POOL._rel_inside(summary, nn_root, str(summary))
            met_rel = POOL._rel_inside(metrics, nn_root, str(metrics))
            inputs_hashes[sum_rel] = POOL._sha256_file(summary)
            inputs_hashes[met_rel] = POOL._sha256_file(metrics)
            seen_summaries.append(summary)

            cfg = data["config"]
            clf = cfg["classifier"]
            trn = cfg["training"]
            cands = cfg["selection"]["extractor_candidates"]

            for f in FOLDS:
                fm = fms[f]
                sel = fm["selection"]
                grid = sel["grid"]
                gidx = int(sel["grid_index"])
                gp = grid[gidx]
                ex_idx = int(sel["extractor_index"])
                ex_obj = sel["extractors"][ex_idx]
                ex_strat = cands[ex_idx]["feature_extraction"]["strategy"]
                want_strat = {"hc": "handcrafted", "ae": "autoencoder", "pca": "pca"}[fam]
                if ex_strat != want_strat:
                    raise DecisionError(f"{summary} fold{f}: expected {want_strat} winner for family {fam}, got {ex_strat}")
                model_rel = POOL._rel_inside(fm["model_path"], nn_root, f"{summary} fold{f}")
                inputs_hashes[model_rel] = POOL._sha256_file(nn_root / model_rel)
                inner_eer = POOL._check_eer(gp.get("mean_inner_eer"), f"{summary} fold{f}")
                # Key includes family via synthetic source name so hc/ae/pca never collide.
                key = f"{base}/voice_{fam}/dep/dsnn/rep{rep}/fold{f}"
                choices[key] = {
                    "phase": subdir,
                    "stem": stem,
                    "summary_path": sum_rel,
                    "ranking_path": sum_rel,
                    "metrics_path": met_rel,
                    "model_path": model_rel,
                    "run_tag": data["run_tag"],
                    "layer": "output",
                    "classifier_type": clf["type"],
                    "residual_shortcut": bool(clf["residual_shortcut"]),
                    "surrogate": trn["surrogate"],
                    "membrane_reset": trn["membrane_reset"],
                    "snn_time_steps": int(trn["snn_time_steps"]),
                    "hidden_width": int(gp["hidden_width"]),
                    "residual_blocks": int(gp["residual_blocks"]),
                    "learning_rate": float(gp["learning_rate"]),
                    "weight_decay": float(gp["weight_decay"]),
                    "extractor_index": ex_idx,
                    "extractor_label": ex_obj["label"],
                    "extractor_d_penalized": float(ex_obj["d_penalized"]),
                    "extractor": in_one_line(cands[ex_idx]["feature_extraction"]),
                    "mean_inner_eer": inner_eer,
                    "test_eer": eers[f],
                }

    seed_rule = require_same_seed_rule(seen_summaries, "25_pfext_choices")
    if seed_rule != "mixed-v2":
        raise DecisionError(f"pfext requires seed_rule='mixed-v2', got {seed_rule!r}")
    payload = {
        "seed_rule": seed_rule,
        "inputs_sha256": POOL._combined_sha(inputs_hashes),
        "inputs": inputs_hashes,
        "n_inputs": len(inputs_hashes),
        "n_choices": len(choices),
        "choices": choices,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[25_pfext_choices] choices={len(choices)} inputs={len(inputs_hashes)} -> {out_path}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nn-root", type=pathlib.Path, default=NN)
    ap.add_argument("--out", type=pathlib.Path, default=NN / "results/thesis/pfext/fold_choices.json")
    args = ap.parse_args()
    build_choices(args.nn_root, args.out)


if __name__ == "__main__":
    main()
