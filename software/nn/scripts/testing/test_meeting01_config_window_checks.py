"""Tests for _config_at_reference_window() using the two real split manifests (Part 26 item 6.2)."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(NN / "scripts/pipeline/meeting01"))
import meeting01_results as mr  # noqa: E402


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_real_main_and_window64_manifests_match() -> None:
    main = _load("meeting01_main_split_manifest.json")
    w64 = _load("meeting01_window64_split_manifest.json")
    assert mr._config_at_reference_window(main, "main") == mr._config_at_reference_window(w64, "w64")


def test_refuses_wrong_run_tag() -> None:
    w64 = copy.deepcopy(_load("meeting01_window64_split_manifest.json"))
    w64["config"]["experiment"]["run_tag"] = "meeting01_pilot"
    with pytest.raises(mr.ResultsError, match="run_tag"):
        mr._config_at_reference_window(w64, "w64")


def test_refuses_wrong_results_dir() -> None:
    w64 = copy.deepcopy(_load("meeting01_window64_split_manifest.json"))
    w64["config"]["dataset"]["results_dir"] = "results/scratch"
    with pytest.raises(mr.ResultsError, match="results_dir"):
        mr._config_at_reference_window(w64, "w64")


def test_refuses_model_vs_source_latent_dim_mismatch() -> None:
    w64 = copy.deepcopy(_load("meeting01_window64_split_manifest.json"))
    w64["config"]["model"]["latent_dim"] = 16
    with pytest.raises(mr.ResultsError, match="model.latent_dim"):
        mr._config_at_reference_window(w64, "w64")


def test_other_dataset_entry_in_sources_is_ignored() -> None:
    w64 = copy.deepcopy(_load("meeting01_window64_split_manifest.json"))
    w64["config"]["dataset"]["sources"].append({"name": "other_unused", "window_size": 999, "latent_dim": 123})
    main = _load("meeting01_main_split_manifest.json")
    assert mr._config_at_reference_window(main, "main") == mr._config_at_reference_window(w64, "w64")
