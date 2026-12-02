"""Endocrine state model.

A low-dimensional, slowly decaying, interacting "hormone" state that is updated
once per dialogue turn. Design follows the canonical form distilled from the
artificial endocrine system (AES) literature:

    stress (two-compartment, ACTH -> cortisol cascade):
        a_{t+1} = lam_a * a_t + alpha_s * s_stress * g_stress(x_t)
        c_{t+1} = c0 + lam_c * (c_t - c0) + kappa * a_t + [C (h_t - h0)]_stress

    other channels k:
        h_{k,t+1} = h0_k + lam_k (h_{k,t} - h0_k) + s_k A_k g_k(x_t) + [C (h_t - h0)]_k

    receptor / gland sensitivity (Lones et al. 2016 style adaptation):
        s_{t+1} = s_t - rho * (h_t - h0)_+ * s_t + eta * (1 - s_t)

with lam = 0.5 ** (1 / half_life_in_turns).

References (verify before citing): Neal & Timmis 2003; Vargas et al. 2009;
Lones, Lewis & Canamero 2016; Keramati & Gutkin 2014.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

CHANNELS: List[str] = ["stress", "arousal", "reward", "social"]


def decay_from_half_life(half_life_turns: float) -> float:
    """Per-turn retention factor lambda for a given half-life (in turns)."""
    if half_life_turns <= 0:
        return 0.0
    if np.isinf(half_life_turns):
        return 1.0
    return float(0.5 ** (1.0 / half_life_turns))


@dataclass
class EndocrineConfig:
    channels: List[str] = field(default_factory=lambda: list(CHANNELS))
    # Half-lives in dialogue turns. The turn->minute mapping is a free
    # parameter and must be reported with a sensitivity analysis.
    half_life: Dict[str, float] = field(
        default_factory=lambda: {"stress": 6.0, "arousal": 1.5, "reward": 2.0, "social": 4.0}
    )
    # Fast (ACTH-like) compartment half-life for the stress cascade.
    stress_fast_half_life: float = 1.0
    two_compartment_stress: bool = True
    kappa: float = 0.6  # transfer from fast to slow stress compartment
    baseline: Dict[str, float] = field(
        default_factory=lambda: {"stress": 0.0, "arousal": 0.0, "reward": 0.0, "social": 0.0}
    )
    # Secretion gain per channel (how strongly a unit stimulus releases hormone).
    gain: Dict[str, float] = field(
        default_factory=lambda: {"stress": 1.0, "arousal": 1.0, "reward": 1.0, "social": 1.0}
    )
    # Signed coupling matrix C[i, j]: effect of channel j's deviation on channel i.
    # Default: stress suppresses social & reward, stress raises arousal.
    coupling: Optional[np.ndarray] = None
    # Receptor down-regulation rate (rho) and recovery rate (eta).
    rho: float = 0.10
    eta: float = 0.05
    h_min: float = -1.0
    h_max: float = 3.0

    def coupling_matrix(self) -> np.ndarray:
        n = len(self.channels)
        if self.coupling is not None:
            C = np.asarray(self.coupling, dtype=float)
            assert C.shape == (n, n), f"coupling must be {n}x{n}"
            return C
        C = np.zeros((n, n))
        idx = {c: i for i, c in enumerate(self.channels)}
        if {"stress", "social", "reward", "arousal"} <= set(idx):
            C[idx["social"], idx["stress"]] = -0.10
            C[idx["reward"], idx["stress"]] = -0.08
            C[idx["arousal"], idx["stress"]] = 0.10
            C[idx["stress"], idx["social"]] = -0.05  # social buffering of stress
        return C


class EndocrineSystem:
    """Turn-level hormone dynamics. Call ``step(stimulus)`` once per turn."""

    def __init__(self, config: Optional[EndocrineConfig] = None):
        self.cfg = config or EndocrineConfig()
        self.channels = self.cfg.channels
        n = len(self.channels)
        self.h0 = np.array([self.cfg.baseline.get(c, 0.0) for c in self.channels])
        self.lam = np.array([decay_from_half_life(self.cfg.half_life[c]) for c in self.channels])
        self.gain = np.array([self.cfg.gain.get(c, 1.0) for c in self.channels])
        self.C = self.cfg.coupling_matrix()
        self.lam_fast = decay_from_half_life(self.cfg.stress_fast_half_life)
        self._stress_idx = self.channels.index("stress") if "stress" in self.channels else None
        self.reset()
        assert len(self.h0) == n

    def reset(self) -> None:
        self.h = self.h0.copy()
        self.fast = 0.0  # ACTH-like compartment
        self.sens = np.ones(len(self.channels))
        self.t = 0
        self.history: List[Dict[str, float]] = []

    def deviation(self) -> Dict[str, float]:
        return {c: float(v) for c, v in zip(self.channels, self.h - self.h0)}

    def state(self) -> Dict[str, float]:
        out = {c: float(v) for c, v in zip(self.channels, self.h)}
        out.update({f"sens_{c}": float(s) for c, s in zip(self.channels, self.sens)})
        out["stress_fast"] = float(self.fast)
        out["t"] = self.t
        return out

    def step(self, stimulus: Dict[str, float]) -> Dict[str, float]:
        g = np.array([float(stimulus.get(c, 0.0)) for c in self.channels])
        dev = self.h - self.h0
        coupling_term = self.C @ dev
        release = self.sens * self.gain * np.clip(g, 0.0, None)

        new_h = self.h0 + self.lam * dev + coupling_term
        if self._stress_idx is not None and self.cfg.two_compartment_stress:
            i = self._stress_idx
            # slow compartment is driven by the *previous* fast level -> delayed peak
            new_h[i] = self.h0[i] + self.lam[i] * dev[i] + self.cfg.kappa * self.fast + coupling_term[i]
            self.fast = self.lam_fast * self.fast + release[i]
            new_release = release.copy()
            new_release[i] = 0.0
            new_h = new_h + new_release
        else:
            new_h = new_h + release

        # receptor adaptation (habituation): down-regulate when hormone is elevated
        pos_dev = np.clip(self.h - self.h0, 0.0, None)
        self.sens = self.sens - self.cfg.rho * pos_dev * self.sens + self.cfg.eta * (1.0 - self.sens)
        self.sens = np.clip(self.sens, 0.05, 1.0)

        self.h = np.clip(new_h, self.cfg.h_min, self.cfg.h_max)
        self.t += 1
        snap = self.state()
        self.history.append(snap)
        return snap

    def describe(self) -> str:
        """Verbalised state for the prompt-injection baseline (Subaharan-style)."""
        words = []
        for c, d in self.deviation().items():
            if abs(d) < 0.15:
                level = "neutral"
            elif d > 0:
                level = "slightly elevated" if d < 0.6 else ("elevated" if d < 1.2 else "strongly elevated")
            else:
                level = "lowered"
            words.append(f"{c}: {level}")
        return "Internal state -> " + ", ".join(words) + ". Let this subtly colour your tone; do not mention it."
