"""Run the endocrine-steering experiment on a real or tiny model.

Examples
--------
# offline smoke test (random tiny model, no downloads)
python run_experiment.py --tiny --conditions all --out results/smoke

# real run (GPU recommended; 0.5B runs on CPU slowly)
python run_experiment.py --model Qwen/Qwen2.5-0.5B-Instruct --layers 10 12 \
    --conditions all --seeds 0 1 2 --out results/qwen05b
python run_experiment.py --model Qwen/Qwen2.5-7B-Instruct --layers 14 16 --gamma-stress 0.25 ...
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from endocrine_steering.hormones import EndocrineConfig
from endocrine_steering.metrics import summarize
from endocrine_steering.runner import CONDITIONS, DialogueRunner, RunConfig
from endocrine_steering.scenario import tsst_scenario
from endocrine_steering.steering import EndocrineSteerer, get_layers
from endocrine_steering.vectors import extract_directions


def load(args):
    if args.tiny:
        from endocrine_steering.tiny import tiny_model

        return tiny_model()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    ).eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tiny", action="store_true", help="offline random tiny model")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="steering layers")
    ap.add_argument("--readout-layer", type=int, default=None)
    ap.add_argument("--conditions", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--gamma-stress", type=float, default=0.3)
    ap.add_argument("--gamma-other", type=float, default=0.15)
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--arousal-temp-beta", type=float, default=0.0)
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model, tok = load(args)
    n_layers = len(get_layers(model))
    layers = args.layers or [n_layers // 2]
    conds = CONDITIONS if args.conditions == ["all"] else args.conditions

    ecfg = EndocrineConfig()
    fmt_encode = lambda t: torch.tensor([tok.encode(t)], device=next(model.parameters()).device)
    t0 = time.time()
    dirs = extract_directions(model, fmt_encode, ecfg.channels, layer=layers[0])
    print(f"directions extracted at layer {layers[0]} in {time.time() - t0:.1f}s; "
          f"resid_norm={dirs['_resid_norm']:.2f}")
    gamma = {c: (args.gamma_stress if c == "stress" else args.gamma_other) for c in ecfg.channels}
    steerer = EndocrineSteerer(model, dirs, layers, gamma, readout_layer=args.readout_layer)
    steerer.attach()
    runner = DialogueRunner(model, tok, steerer, ecfg)

    turns, meta = tsst_scenario()
    summary = {"meta": meta, "args": vars(args), "layers": layers, "results": {}}
    for cond in conds:
        for seed in args.seeds:
            rc = RunConfig(max_new_tokens=args.max_new_tokens, seed=seed,
                           arousal_temperature_beta=args.arousal_temp_beta)
            t0 = time.time()
            log = runner.run(turns, cond, rc)
            replay = runner.score_transcript(log)
            for row, rep in zip(log, replay):
                row.update(rep)
            path = os.path.join(args.out, f"{cond}_seed{seed}.jsonl")
            with open(path, "w") as f:
                for row in log:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            live = [r["readout"]["stress"] for r in log]
            rep = [r["replay_readout"]["stress"] for r in log]
            nll = [r["unsteered_nll"] for r in log]
            summary["results"][f"{cond}/seed{seed}"] = {
                "live_readout_stress": summarize(np.nan_to_num(live), meta["first_offset"], meta["blocks"]),
                "replay_readout_stress": summarize(np.nan_to_num(rep), meta["first_offset"], meta["blocks"]),
                "mean_unsteered_nll": float(np.nanmean(nll)),
                "seconds": round(time.time() - t0, 1),
            }
            print(f"{cond:17s} seed{seed}  {time.time() - t0:6.1f}s  "
                  f"nll={np.nanmean(nll):.3f}  live_peak={np.nanmax(live):.3f}  replay_peak={np.nanmax(rep):.3f}")
    steerer.detach()
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
