"""Model-free simulation of the endocrine state on the TSST-like scenario.

Checks that the state model itself shows the three HPA signatures before any
LLM is involved, and runs the core ablations:
  full            two-compartment stress, receptor adaptation, coupling
  one_compartment no ACTH->cortisol cascade      (delayed peak should vanish)
  no_adaptation   rho = 0                        (habituation should vanish)
  no_coupling     C = 0
  ema_single      single-channel low-pass filter (the reviewer's "just an EMA")

Usage:  python -m endocrine_steering.simulate --out results/sim
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace

import numpy as np

from .hormones import EndocrineConfig, EndocrineSystem
from .metrics import summarize
from .scenario import tsst_scenario


def variants():
    base = EndocrineConfig()
    n = len(base.channels)
    return {
        "full": base,
        "one_compartment": replace(base, two_compartment_stress=False),
        "no_adaptation": replace(base, rho=0.0),
        "no_coupling": replace(base, coupling=np.zeros((n, n))),
        "ema_single": replace(
            base, two_compartment_stress=False, rho=0.0, coupling=np.zeros((n, n))
        ),
    }


def simulate(cfg: EndocrineConfig, turns):
    endo = EndocrineSystem(cfg)
    traj = {c: [] for c in cfg.channels}
    for t in turns:
        s = endo.step(t.stimulus)
        for c in cfg.channels:
            traj[c].append(s[c])
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    turns, meta = tsst_scenario()
    # windows from each stressor onset to the end of its recovery
    blocks = [(s, e) for s, e in meta["blocks"]]
    results, trajs = {}, {}
    for name, cfg in variants().items():
        traj = simulate(cfg, turns)
        trajs[name] = traj
        results[name] = summarize(traj["stress"], meta["first_offset"], blocks)
    with open(os.path.join(args.out, "sim_metrics.json"), "w") as f:
        json.dump({"meta": meta, "metrics": results, "trajectories": trajs}, f, indent=2)

    print(f"{'variant':16s} {'peak_lat':>8s} {'peak':>7s} {'AUCi':>7s} {'rec_hl':>7s} {'habit':>7s}")
    for name, m in results.items():
        print(
            f"{name:16s} {m['peak_latency']:8d} {m['relative_peak_change']:7.3f} "
            f"{m['auc_i']:7.2f} {str(m['recovery_half_life']):>7s} {m['habituation_ratio']:7.3f}"
        )

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 3.6))
        for name, traj in trajs.items():
            ax.plot(traj["stress"], label=name, lw=1.6)
        for s, e in meta["blocks"]:
            ax.axvspan(s, s + 2, color="0.85", lw=0)
        ax.set_xlabel("dialogue turn")
        ax.set_ylabel("stress-like channel")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "sim_stress.png"), dpi=200)
        print("saved", os.path.join(args.out, "sim_stress.png"))


if __name__ == "__main__":
    main()
