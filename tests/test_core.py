"""Sanity tests. Run: python -m pytest -q tests  (offline, tiny model)."""
import numpy as np
import torch

from endocrine_steering.hormones import EndocrineConfig, EndocrineSystem
from endocrine_steering.runner import DialogueRunner, RunConfig
from endocrine_steering.scenario import tsst_scenario
from endocrine_steering.steering import EndocrineSteerer
from endocrine_steering.tiny import tiny_model
from endocrine_steering.vectors import extract_directions


def _setup():
    model, tok = tiny_model()
    enc = lambda t: torch.tensor([tok.encode(t)])
    dirs = extract_directions(model, enc, EndocrineConfig().channels, layer=1)
    st = EndocrineSteerer(model, dirs, [1], {c: 0.5 for c in EndocrineConfig().channels})
    st.attach()
    return model, tok, st


def test_decay_returns_to_baseline():
    e = EndocrineSystem()
    e.step({"stress": 1.0})
    for _ in range(200):
        e.step({})
    assert abs(e.deviation()["stress"]) < 1e-3


def test_delayed_peak_two_compartment():
    e = EndocrineSystem(EndocrineConfig(two_compartment_stress=True))
    ys = [e.step({"stress": 1.0} if t < 2 else {})["stress"] for t in range(15)]
    assert int(np.argmax(ys)) > 1  # peak after stimulus offset


def test_persistent_cache_matches_reprefill_without_steering():
    """With steering off, carrying the KV cache must not change greedy output."""
    model, tok, st = _setup()
    runner = DialogueRunner(model, tok, st)
    turns, _ = tsst_scenario(n_baseline=2, repeats=1, recovery_len=2)
    rc = RunConfig(max_new_tokens=8, temperature=0.0)
    a = runner.run(turns, "stateless", rc)
    # emulate persistent cache with zero steering via pulse_persistent at an unreachable turn
    rc2 = RunConfig(max_new_tokens=8, temperature=0.0, pulse_turn=10_000)
    b = runner.run(turns, "pulse_persistent", rc2)
    assert [r["reply"] for r in a] == [r["reply"] for r in b]
    st.detach()


def test_pulse_persists_only_with_cache():
    """A one-turn steering pulse should leave a trace in later turns' readouts
    only when the KV cache is carried (the confound we need to control)."""
    model, tok, st = _setup()
    runner = DialogueRunner(model, tok, st)
    turns, _ = tsst_scenario(n_baseline=6, repeats=1, recovery_len=2)
    rc = RunConfig(max_new_tokens=6, temperature=0.0, pulse_turn=1, pulse_coeffs={"stress": 3.0})
    rep = runner.run(turns, "pulse_reprefill", rc)
    per = runner.run(turns, "pulse_persistent", rc)
    base = runner.run(turns, "stateless", RunConfig(max_new_tokens=6, temperature=0.0))
    after = slice(2, 6)
    d_rep = np.mean([abs(r["readout"]["stress"] - b["readout"]["stress"]) for r, b in zip(rep[after], base[after])])
    d_per = np.mean([abs(r["readout"]["stress"] - b["readout"]["stress"]) for r, b in zip(per[after], base[after])])
    # reprefill re-encodes history unsteered after the pulse -> only text differences remain
    assert d_per >= d_rep - 1e-6
    st.detach()
