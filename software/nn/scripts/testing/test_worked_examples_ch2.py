#!/usr/bin/env python3
"""Unit tests for thesis_worked_examples_ch2.py (no database required)."""
from __future__ import annotations

import pathlib
import sys
import pytest

NN = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NN / "scripts/analysis"))

import thesis_worked_examples_ch2 as ch2  # noqa: E402

BASE_FACTS = NN / "results/thesis/base_facts.csv"
PERFOLD_PROFILES = NN / "src/experiments/thesis/profiles/perfold"


def test_ch2_examples_without_db() -> None:
    exs = ch2.examples(db=None, base_facts=BASE_FACTS, perfold_profiles=PERFOLD_PROFILES)
    names = [ex.name for ex in exs]
    assert len(names) == len(set(names)), "duplicate example names in ch2"
    assert all(ex.keys for ex in exs), "empty example in ch2"
    assert "mel_f" in names and "bark_f" in names
    keys = {k: v for ex in exs for k, v in ex.keys.items()}
    assert "ex.pre_ex.bef.lo" not in keys
    assert keys["ex.mfcc_cmp.classic.total.fmt"] == r"15\,522"
    assert keys["ex.gr_row.r1.row"] == "1 & 0 -- 1378,1 & 7 & 4"
    assert keys["ex.bf.k3.vec"] == "18"


def test_mutation_teager_sign_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # Flip c1 from 0.6 to -0.6 so c1 * c3 < 0 -> psi2 becomes positive (> 0), violating 07:407.
    mutated = list(ch2.GROUP_COEFFS)
    mutated[1] = -mutated[1]
    monkeypatch.setattr(ch2, "GROUP_COEFFS", tuple(mutated))
    with pytest.raises(SystemExit) as exc:
        ch2.desc_teager()
    assert "[worked-examples]" in str(exc.value)
    assert "psi2" in str(exc.value)


def test_mutation_wrong_voice_level_caught() -> None:
    with pytest.raises(SystemExit) as exc:
        ch2.grupos_escala_rows(level=3)
    assert "[worked-examples]" in str(exc.value)


def test_mutation_voice_rate_mismatch_caught() -> None:
    bad_facts = dict(ch2._base_facts(BASE_FACTS))
    bad_facts["base.biomex.voice.sample.rate"] = "16000"
    with pytest.raises(SystemExit) as exc:
        ch2.base_and_vec_facts(bad_facts)
    assert "[worked-examples]" in str(exc.value)
    assert "sample.rate" in str(exc.value)


# ── Mutations for paraconsistent module (2) ────────────────────────────────────────────────────

def test_para_runs_and_catches_c3_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import thesis_worked_examples_paraconsistent as para
    exs = para.examples()
    names = [ex.name for ex in exs]
    assert len(names) == len(set(names)), "duplicate example names in para"
    assert all(ex.keys for ex in exs), "empty example in para"
    assert "pfig" in names
    import generate_paraconsistent_figures as gp
    bad = dict(gp.CLASSES)
    bad["C_1"] = bad["C_3"] * 10
    monkeypatch.setattr(gp, "CLASSES", bad)
    with pytest.raises(SystemExit) as exc:
        para.paraconsistent_figures()
    assert "[worked-examples]" in str(exc.value)


def test_para_catches_penalty_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import thesis_worked_examples_paraconsistent as para
    import types
    fake = types.SimpleNamespace(PENALTY=0.99)
    monkeypatch.setattr(para, "load", lambda _name: fake)
    with pytest.raises(SystemExit) as exc:
        para.d_penalized_section()
    assert "[worked-examples]" in str(exc.value)


# ── Mutations for snn module (2) ───────────────────────────────────────────────────────────────

def test_snn_catches_bptt_spike_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import thesis_worked_examples_snn as snn
    orig = snn.Example.put

    def bad_put(self, term, value, digits=None, exact=None):
        if self.name == "lif" and term == "v2":
            return orig(self, term, 1.5, digits, exact)
        return orig(self, term, value, digits, exact)

    monkeypatch.setattr(snn.Example, "put", bad_put)
    with pytest.raises(SystemExit) as exc:
        snn.lif_passive_and_implemented()
    assert "[worked-examples]" in str(exc.value)


def test_snn_catches_bptt_loss_mutation() -> None:
    import thesis_worked_examples_snn as snn
    _, state = snn.bptt_without_spikes()
    bad_state = dict(state)
    bad_state["loss"] = 0.01  # updated loss cannot beat 0.01
    with pytest.raises(SystemExit) as exc:
        snn.bptt_biophysical(bad_state)
    assert "[worked-examples]" in str(exc.value)


# ── Mutations for training module (2) ──────────────────────────────────────────────────────────

def test_training_catches_tdbn_silent_mutation() -> None:
    import thesis_worked_examples_training as tr
    with pytest.raises(SystemExit) as exc:
        tr.tdbn_scale_and_examples(beta_r=0.999)  # V* = 0.02 / 0.001 = 20 >= Vth=1
    assert "[worked-examples]" in str(exc.value)


def test_training_catches_stat_ci_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import thesis_worked_examples_training as tr
    orig = tr.Example.put

    def bad_put(self, term, value, digits=None, exact=None):
        if self.name == "stat" and term == "reg.lo":
            return orig(self, term, -0.5, digits, exact)
        return orig(self, term, value, digits, exact)

    monkeypatch.setattr(tr.Example, "put", bad_put)
    with pytest.raises(SystemExit) as exc:
        tr.statistics_examples()
    assert "[worked-examples]" in str(exc.value)
