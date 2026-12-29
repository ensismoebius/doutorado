#!/usr/bin/env python3
"""20_thesis_pool_choice.py -- one joint per-fold choice pool over pfneuron and pfskip.

For each (base, source, text_mode, network, rep, fold), collects every trained single-change run:
  - every pfneuron arm gives TWO candidates: (arm, output) and (arm, hidden), each with its own
    grid entry and inner EER (output before hidden on ties);
  - for single signals, all 9 pfskip options ({(skip, 0)} U ({skip, plain} x {1, 2, 4, 8})),
    output layer only (score_hidden_layer=false in pfskip).
Pool sizes: single signals DSNN 23 (7x2 + 9), ANN 15 (3x2 + 9); fusions DSNN 14 (7x2), ANN 6 (3x2).
Fusions have no pfskip runs and are marked pfskip_status = "not_tested". Every network of a fold has to have read the same
vector: the same extractor, with the same D_penalized on the training speakers. Otherwise the choice stops; until 2026-12-29
the pfskip networks of such a fold were left out of the pool instead, which hid that they had to run again.

The fold picks the candidate with the lowest mean_inner_eer (training speakers only; outer test EER
is NEVER read for selection). Non-finite or out-of-[0, 1] inner EER is refused. All stored paths
are relative to software/nn (paths outside it are refused). inputs_sha256 hashes the exact list of
summaries, metrics CSVs, and winning model files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys

NN = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(NN / "scripts/pipeline"))
from parameter_decisions import NETWORK, DecisionError, in_one_line, require_same_seed_rule, write_choice  # noqa: E402

# Two trainings of one autoencoder on the same speakers and seed gave the same D_penalized to the last bit on the grid (81 of 81
# SNN-AE runs of p00neuron against phase00, poisson code included, 2026-12-29).
SAME_VECTOR = 1e-6
REPS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)
TEXTS = ("dep", "indep")
NETWORKS = ("dsnn", "ann")

PFN_ARMS = {
    "dsnn": ("base", "subtract", "fastsigmoid", "sigmoid", "linear", "t8", "t32"),
    "ann": ("ann", "annleaky", "anntanh"),
}
EXPECTED_PFN_SPEC: dict[str, dict] = {
    "base": {"type": "dsnn", "surrogate": "exponential", "membrane_reset": "zero", "snn_time_steps": 16},
    "subtract": {"type": "dsnn", "surrogate": "exponential", "membrane_reset": "subtract", "snn_time_steps": 16},
    "fastsigmoid": {"type": "dsnn", "surrogate": "fast_sigmoid", "membrane_reset": "zero", "snn_time_steps": 16},
    "sigmoid": {"type": "dsnn", "surrogate": "sigmoid", "membrane_reset": "zero", "snn_time_steps": 16},
    "linear": {"type": "dsnn", "surrogate": "piecewise_linear", "membrane_reset": "zero", "snn_time_steps": 16},
    "t8": {"type": "dsnn", "surrogate": "exponential", "membrane_reset": "zero", "snn_time_steps": 8},
    "t32": {"type": "dsnn", "surrogate": "exponential", "membrane_reset": "zero", "snn_time_steps": 32},
    "ann": {"type": "ann", "activation": "relu"},
    "annleaky": {"type": "ann", "activation": "leaky_relu"},
    "anntanh": {"type": "ann", "activation": "tanh"},
}
PFSKIP_OPTIONS: tuple[tuple[str, int], ...] = (
    ("skip", 0),
    ("skip", 1),
    ("plain", 1),
    ("skip", 2),
    ("plain", 2),
    ("skip", 4),
    ("plain", 4),
    ("skip", 8),
    ("plain", 8),
)
BASES = (
    (
        "coretto2017",
        "pfn",
        "pfskip",
        ("voice", "eegpron", "eegimag", "earlypron", "earlyimag", "latepron", "lateimag"),
        {"voice", "eegpron", "eegimag"},
    ),
    (
        "biomex",
        "pfbxn",
        "pfbxskip",
        ("voice", "eegpron", "earlypron", "latepron"),
        {"voice", "eegpron"},
    ),
)


def _require(obj: dict, key: str, where: str):
    if key not in obj or obj[key] is None:
        raise DecisionError(f"{where}: missing required field {key!r}")
    return obj[key]


def _rel_inside(raw: str | pathlib.Path, root: pathlib.Path, where: str) -> str:
    p = pathlib.Path(raw)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise DecisionError(f"{where}: path {p} is outside {root}") from exc
        return rel.as_posix()
    resolved = (root / p).resolve()
    try:
        rel = resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise DecisionError(f"{where}: relative path {p} escapes {root}") from exc
    return rel.as_posix()


def _check_eer(val: object, where: str) -> float:
    if val is None:
        raise DecisionError(f"{where}: missing mean_inner_eer")
    x = float(val)
    if not math.isfinite(x) or not (0.0 <= x <= 1.0):
        raise DecisionError(f"{where}: invalid mean_inner_eer {x!r} (must be finite in [0, 1])")
    return x


def _sha256_file(path: pathlib.Path) -> str:
    if not path.is_file():
        raise DecisionError(f"Missing input file for hashing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _combined_sha(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(hashes):
        h.update(f"{rel}\0{hashes[rel]}\n".encode())
    return h.hexdigest()


def _skip_stem(prefix: str, net: str, src: str, text: str, arm: str, blocks: int) -> str:
    if blocks == 0:
        return f"{prefix}_{net}_{src}_{text}_b0"
    return f"{prefix}_{net}_{src}_{text}_b{blocks}_{arm}"


def _verify_config_matches_name(phase: str, stem: str, arm: str, blocks: int | None, data: dict, where: str) -> None:
    cfg = _require(data, "config", where)
    clf = _require(cfg, "classifier", where)
    trn = _require(cfg, "training", where)
    sel = _require(cfg, "selection", where)
    ctype = _require(clf, "type", where)
    sc = _require(clf, "residual_shortcut", where)
    if not isinstance(sc, bool):
        raise DecisionError(f"{where}: classifier.residual_shortcut must be bool, got {sc!r}")

    if phase == "pfneuron":
        exp = EXPECTED_PFN_SPEC[arm]
        if ctype != exp["type"]:
            raise DecisionError(f"{where}: stem {stem} expects type={exp['type']!r}, got {ctype!r}")
        if sc is not True:
            raise DecisionError(f"{where}: pfneuron stem {stem} expects residual_shortcut=True, got {sc!r}")
        if ctype == "dsnn":
            for k in ("surrogate", "membrane_reset", "snn_time_steps"):
                got = _require(trn, k, where)
                if got != exp[k]:
                    raise DecisionError(f"{where}: stem {stem} expects training.{k}={exp[k]!r}, got {got!r}")
        else:
            got = _require(trn, "activation", where)
            if got != exp["activation"]:
                raise DecisionError(f"{where}: stem {stem} expects training.activation={exp['activation']!r}, got {got!r}")
    else:
        assert blocks is not None
        want_sc = (arm == "skip")
        if sc is not want_sc:
            raise DecisionError(f"{where}: pfskip stem {stem} expects residual_shortcut={want_sc}, got {sc}")
        rbs = _require(sel, "residual_blocks", where)
        if rbs != [blocks]:
            raise DecisionError(f"{where}: pfskip stem {stem} expects residual_blocks=[{blocks}], got {rbs!r}")


def _read_unit(rdir: pathlib.Path, stem: str, rep: int) -> tuple[pathlib.Path, pathlib.Path, dict, dict[int, float], dict[int, dict]]:
    summary = rdir / f"e05_e05_{stem}_rep{rep}_summary.json"
    metrics = rdir / f"e05_e05_{stem}_rep{rep}_metrics.csv"
    if not summary.is_file():
        raise DecisionError(f"Missing summary: {summary}")
    if not metrics.is_file():
        raise DecisionError(f"Missing metrics CSV: {metrics}")
    data = json.loads(summary.read_text(encoding="utf-8"))
    results = _require(data, "results", str(summary))
    if len(results) != 1:
        raise DecisionError(f"{summary}: expected 1 result entry, got {len(results)}")
    fms = {int(fm["fold"]): fm for fm in _require(results[0], "fold_models", str(summary))}
    if set(fms.keys()) != set(FOLDS):
        raise DecisionError(f"{summary}: expected folds {FOLDS}, got {sorted(fms.keys())}")
    eers: dict[int, float] = {}
    with metrics.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eers[int(row["fold"])] = float(row["eer"])
    if set(eers.keys()) != set(FOLDS):
        raise DecisionError(f"{metrics}: expected folds {FOLDS}, got {sorted(eers.keys())}")
    return summary, metrics, data, eers, fms


def _candidate_records(
    phase: str,
    stem: str,
    arm_name: str,
    summary_path: pathlib.Path,
    metrics_path: pathlib.Path,
    data: dict,
    fm: dict,
    test_eer: float,
    nn_root: pathlib.Path,
) -> list[dict]:
    where = f"{summary_path} fold {fm['fold']}"
    sel = _require(fm, "selection", where)
    grid = _require(sel, "grid", where)
    gidx = int(_require(sel, "grid_index", where))
    if not (0 <= gidx < len(grid)):
        raise DecisionError(f"{where}: selection.grid_index {gidx} out of range")
    cfg = _require(data, "config", where)
    clf = _require(cfg, "classifier", where)
    trn = _require(cfg, "training", where)
    ctype = _require(clf, "type", where)
    run_tag = _require(data, "run_tag", where)
    out_model_rel = _rel_inside(_require(fm, "model_path", where), nn_root, where)
    sum_rel = _rel_inside(summary_path, nn_root, where)
    met_rel = _rel_inside(metrics_path, nn_root, where)
    ex_idx = int(_require(sel, "extractor_index", where))
    extractors = _require(sel, "extractors", where)
    ex_label = _require(extractors[ex_idx], "label", where)

    common = {
        "phase": phase,
        "stem": stem,
        "summary_path": sum_rel,
        "metrics_path": met_rel,
        "run_tag": run_tag,
        "extractor_index": ex_idx,
        "extractor_label": ex_label,
        "extractor_d_penalized": float(_require(extractors[ex_idx], "d_penalized", where)),
        "extractor": in_one_line(_require(_require(cfg, "selection", where), "extractor_candidates", where)[ex_idx]["feature_extraction"]),
        "residual_shortcut": bool(_require(clf, "residual_shortcut", where)),
        "classifier_type": ctype,
    }
    if ctype == "dsnn":
        common["surrogate"] = _require(trn, "surrogate", where)
        common["membrane_reset"] = _require(trn, "membrane_reset", where)
        common["snn_time_steps"] = int(_require(trn, "snn_time_steps", where))
    elif ctype == "ann":
        common["activation"] = _require(trn, "activation", where)
    else:
        raise DecisionError(f"{where}: unexpected classifier type {ctype!r}")

    # Output-layer candidate (always present for both pfneuron and pfskip).
    gp_out = grid[gidx]
    out_inner = _check_eer(gp_out.get("mean_inner_eer"), f"{where} output")
    recs = [{
        **common,
        "arm": f"{phase}:{arm_name}:output",
        "layer": "output",
        "model_path": out_model_rel,
        "mean_inner_eer": out_inner,
        "test_eer": test_eer,
        "hidden_width": int(_require(gp_out, "hidden_width", where)),
        "residual_blocks": int(_require(gp_out, "residual_blocks", where)),
        "learning_rate": float(_require(gp_out, "learning_rate", where)),
        "weight_decay": float(_require(gp_out, "weight_decay", where)),
    }]

    # Hidden-layer candidate (pfneuron only; output comes before hidden for deterministic tie-break).
    if phase == "pfneuron":
        hidx = int(_require(sel, "hidden_grid_index", f"{where} hidden"))
        if not (0 <= hidx < len(grid)):
            raise DecisionError(f"{where}: selection.hidden_grid_index {hidx} out of range")
        gp_hid = grid[hidx]
        hid_inner = _check_eer(gp_hid.get("mean_inner_eer_hidden"), f"{where} hidden")
        hl = _require(fm, "hidden_layer", f"{where} hidden")
        hid_test = _check_eer(hl.get("eer"), f"{where} hidden_layer.eer")
        hid_model_raw = hl.get("model_path") or (out_model_rel if hidx == gidx else None)
        if not hid_model_raw:
            raise DecisionError(
                f"{where}: hidden_grid_index ({hidx}) != grid_index ({gidx}) and hidden_layer.model_path is missing"
            )
        hid_model_rel = _rel_inside(hid_model_raw, nn_root, f"{where} hidden_layer.model_path")
        recs.append({
            **common,
            "arm": f"{phase}:{arm_name}:hidden",
            "layer": "hidden",
            "model_path": hid_model_rel,
            "mean_inner_eer": hid_inner,
            "test_eer": hid_test,
            "hidden_width": int(_require(gp_hid, "hidden_width", where)),
            "residual_blocks": int(_require(gp_hid, "residual_blocks", where)),
            "learning_rate": float(_require(gp_hid, "learning_rate", where)),
            "weight_decay": float(_require(gp_hid, "weight_decay", where)),
        })
    return recs


def build_pool(
    pfneuron_dir: pathlib.Path,
    pfskip_dir: pathlib.Path,
    out_dir: pathlib.Path,
    nn_root: pathlib.Path = NN,
    write_decisions: bool = False,
) -> dict:
    seen_summary_paths: list[pathlib.Path] = []
    inputs_hashes: dict[str, str] = {}
    unit_cache: dict[tuple[str, str, int], tuple[pathlib.Path, pathlib.Path, dict, dict[int, float], dict[int, dict]]] = {}

    def get_unit(phase: str, rdir: pathlib.Path, stem: str, arm: str, blocks: int | None, rep: int):
        k = (phase, stem, rep)
        if k not in unit_cache:
            sp, mp, data, eers, fms = _read_unit(rdir, stem, rep)
            _verify_config_matches_name(phase, stem, arm, blocks, data, str(sp))
            unit_cache[k] = (sp, mp, data, eers, fms)
            seen_summary_paths.append(sp)
            inputs_hashes[_rel_inside(sp, nn_root, str(sp))] = _sha256_file(sp)
            inputs_hashes[_rel_inside(mp, nn_root, str(mp))] = _sha256_file(mp)
        return unit_cache[k]

    fold_choices: dict[str, dict] = {}
    win_counts: dict[str, int] = {}

    for base, pfn_prefix, skip_prefix, sources, single_sources in BASES:
        for src in sources:
            has_skip = src in single_sources
            for text in TEXTS:
                for net in NETWORKS:
                    for rep in REPS:
                        for f in FOLDS:
                            cands: list[dict] = []
                            for arm in PFN_ARMS[net]:
                                stem = f"{pfn_prefix}_{arm}_{src}_{text}"
                                sp, mp, data, eers, fms = get_unit("pfneuron", pfneuron_dir, stem, arm, None, rep)
                                cands.extend(_candidate_records("pfneuron", stem, arm, sp, mp, data, fms[f], eers[f], nn_root))
                            if has_skip:
                                for s_arm, blocks in PFSKIP_OPTIONS:
                                    stem = _skip_stem(skip_prefix, net, src, text, s_arm, blocks)
                                    sp, mp, data, eers, fms = get_unit("pfskip", pfskip_dir, stem, s_arm, blocks, rep)
                                    cands.extend(_candidate_records("pfskip", stem, f"{s_arm}_B{blocks}", sp, mp, data, fms[f], eers[f], nn_root))
                            expected_size = (len(PFN_ARMS[net]) * 2) + (len(PFSKIP_OPTIONS) if has_skip else 0)
                            if len(cands) != expected_size:
                                raise DecisionError(f"{base}/{src}/{text}/{net}/rep{rep}/fold{f}: expected {expected_size} candidates, got {len(cands)}")
                            # The paraconsistent ranking chooses the fold's extractor; the networks compete on its vectors.
                            first = cands[0]
                            for c in cands:
                                if c["extractor"] != first["extractor"] or abs(c["extractor_d_penalized"] - first["extractor_d_penalized"]) > SAME_VECTOR:
                                    raise DecisionError(
                                        f"{base}/{src}/{text}/{net}/rep{rep}/fold{f}: {c['stem']} read the vector of {c['extractor']} (D_penalized "
                                        f"{c['extractor_d_penalized']:.6f}) and {first['stem']} that of {first['extractor']} ({first['extractor_d_penalized']:.6f}). "
                                        "Networks of one fold compete on one vector: write the profiles again after 14_ and run the older of the two phases again.")
                            skip_status = "included" if has_skip else "not_tested"
                            winner = cands[0]
                            for cand in cands[1:]:
                                if cand["mean_inner_eer"] < winner["mean_inner_eer"]:
                                    winner = cand
                            # Hash the winning model file into inputs_hashes.
                            w_model = nn_root / winner["model_path"]
                            inputs_hashes[winner["model_path"]] = _sha256_file(w_model)

                            key = f"{base}/{src}/{text}/{net}/rep{rep}/fold{f}"
                            fold_choices[key] = {
                                **winner,
                                "ranking_path": cands[0]["summary_path"],  # a pfneuron run: it ranked every extractor
                                "pfskip_status": skip_status,
                                "pool_size": len(cands),
                            }
                            win_counts[winner["arm"]] = win_counts.get(winner["arm"], 0) + 1

    seed_rule = require_same_seed_rule(seen_summary_paths, "20_pool")
    inputs_sha = _combined_sha(inputs_hashes)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed_rule": seed_rule,
        "inputs_sha256": inputs_sha,
        "inputs": inputs_hashes,
        "n_inputs": len(inputs_hashes),
        "n_choices": len(fold_choices),
        "win_counts": win_counts,
        "choices": fold_choices,
    }
    (out_dir / "fold_choices.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "seed_rule": seed_rule,
        "inputs_sha256": inputs_sha,
        "n_inputs": len(inputs_hashes),
        "n_choices": len(fold_choices),
        "win_counts": win_counts,
    }
    (out_dir / "pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if write_decisions:
        pfn_cells, skip_cells, skip_not_tested = {}, {}, {}
        for key, c in fold_choices.items():
            # parameter_decisions names a cell as the results do.
            base, src, text, net, rep, fold = key.split("/")
            k = "/".join(({"biomex": "biomex2021"}.get(base, base), src, {"dep": "dependent", "indep": "independent"}[text], net, rep, fold))
            pfn_cells[k] = {p: c[p] for p in NETWORK[net]}
            skip_cells[k] = {
                "residual_shortcut": c["residual_shortcut"],
                "residual_blocks": c["residual_blocks"],
            }
            if c["pfskip_status"] != "included":
                skip_not_tested[k] = "fusions have no pfskip profiles"
        in_paths = [nn_root / rel for rel in sorted(inputs_hashes)]
        write_choice("pfneuron", "lowest mean_inner_eer across pfneuron+pfskip pool (output before hidden on ties)", pfn_cells, in_paths, root=nn_root)
        write_choice("pfskip", "lowest mean_inner_eer across pfneuron+pfskip pool (fusions not_tested)", skip_cells, in_paths, not_tested=skip_not_tested, root=nn_root)

    print(f"[20_pool] choices={len(fold_choices)} inputs={len(inputs_hashes)} seed_rule={seed_rule}")
    return payload


def verify_choices_file(path: pathlib.Path, nn_root: pathlib.Path = NN) -> dict:
    """The choices, after hashing again the recorded list of inputs (summaries, metrics CSVs, winning models)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded: dict[str, str] = _require(data, "inputs", str(path))
    if not recorded:
        raise DecisionError(f"{path}: empty inputs hash map")
    recomputed = {rel: _sha256_file(nn_root / rel) for rel in sorted(recorded)}
    if _combined_sha(recomputed) != _require(data, "inputs_sha256", str(path)):
        raise DecisionError(f"{path}: one or more recorded inputs changed; rerun 20_thesis_pool_choice.py")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pfneuron-dir", type=pathlib.Path, default=NN / "results/thesis/pfneuron")
    ap.add_argument("--pfskip-dir", type=pathlib.Path, default=NN / "results/thesis/pfskip")
    ap.add_argument("--out-dir", type=pathlib.Path, default=NN / "results/thesis/pool_choice")
    ap.add_argument("--write-decisions", action="store_true", help="Write results/decisions/{pfneuron,pfskip}.json")
    args = ap.parse_args()
    build_pool(args.pfneuron_dir, args.pfskip_dir, args.out_dir, write_decisions=args.write_decisions)


if __name__ == "__main__":
    main()
