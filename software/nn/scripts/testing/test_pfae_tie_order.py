"""Tests for 14_thesis_autoencoder_choice.py candidate tie-break ordering (Part 26 item 6.3)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("pfae14", NN / "scripts/pipeline/thesis/14_thesis_autoencoder_choice.py")
assert _spec and _spec.loader
pfae14 = importlib.util.module_from_spec(_spec)
sys.modules["pfae14"] = pfae14
_spec.loader.exec_module(pfae14)


def test_exact_tie_matches_main_profile_order() -> None:
    main_order = pfae14.main_candidate_order(NN, "coretto2017", "voice")
    # In the real main profile, initial AEs sit at 138..149 BEFORE PCA at 150..152.
    ae_first = main_order[138]
    pca_last = main_order[150]
    assert main_order.index(ae_first) < main_order.index(pca_last)

    # Deliberately give PCA first in the raw list with an EXACT tie in D_penalized.
    raw_old = [(pca_last, 0.5), (ae_first, 0.5), *((name, 0.9) for name in main_order if name not in (ae_first, pca_last))]
    ordered = pfae14.order_like_main(raw_old, main_order)
    winner, is_new = pfae14.choose(ordered, [("new_ae", 0.6)])
    assert winner == ae_first
    assert is_new is False


@pytest.mark.parametrize(("source", "signal"), [("coretto2017", "voice"), ("coretto2017", "eegpron"), ("coretto2017", "eegimag"),
                                                ("biomex2021", "voice"), ("biomex2021", "eegpron")])
def test_the_two_lists_hold_exactly_the_candidates_of_the_main_profile(source: str, signal: str) -> None:
    order = pfae14.main_candidate_order(NN, source, signal)
    if (NN / "results/decisions/pfae.json").is_file():  # the profiles written after a choice offer its autoencoders too, last
        order = order[:pfae14.CLASSIC[signal] + pfae14.INITIAL]
    assert len(set(order)) == len(order) == pfae14.CLASSIC[signal] + pfae14.INITIAL
    scored = [(name, 0.5) for name in order]
    assert pfae14.order_like_main(scored[::-1], order) == scored
    with pytest.raises(pfae14.DecisionError, match="1 candidate"):
        pfae14.order_like_main(scored[:-1], order)
