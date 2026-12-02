# endocrine-steering

Prototype for **endocrine-steered LLMs**: a low-dimensional, slowly decaying,
interacting "hormone" state, updated once per dialogue turn, that drives
activation-steering coefficients inside a decoder LLM — with explicit controls
for the **KV-cache accumulation confound**.

> Status: research prototype (Dec 2026). Directions and scenarios are small
> placeholders; replace them with validated sets before reporting results.

## What is here

| File | Purpose |
|---|---|
| `endocrine_steering/hormones.py` | Endocrine state: 4 functional channels (stress-like two-compartment ACTH→cortisol cascade, arousal-, reward-, social-like), half-life decay, signed coupling matrix `C`, receptor adaptation `rho` (habituation) |
| `endocrine_steering/vectors.py` | Contrastive (mean-difference / CAA-style) direction per channel |
| `endocrine_steering/steering.py` | Forward hooks: `x ← x + Σ_k γ_k·tanh(dev_k)·‖r‖·v_k` at chosen layers; readout projection at a later layer |
| `endocrine_steering/runner.py` | Multi-turn runner with all conditions + unsteered text-replay scoring |
| `endocrine_steering/scenario.py` | TSST-like scenario: baseline → [stressor → recovery] × 3 with growing gaps; stimuli are controlled by design |
| `endocrine_steering/metrics.py` | AUCg / AUCi, peak latency, relative peak change, recovery half-life, hysteresis area, habituation ratio |
| `endocrine_steering/simulate.py` | Model-free ablation of the state model |
| `run_experiment.py` | CLI for real or tiny (offline) models |
| `tests/test_core.py` | Sanity tests incl. *persistent cache ≡ re-prefill when steering is off* |

## Conditions

| Condition | State | Injection | Cache |
|---|---|---|---|
| `stateless` | — | — | rebuilt |
| `prompt` | ODE | verbalised in system prompt (Subaharan-style baseline) | rebuilt |
| `static` | — | constant coefficient | rebuilt |
| `reprefill` (A) | ODE | residual steering, history re-encoded with *current* coefficients | rebuilt every turn |
| `persistent` (B) | ODE | residual steering, only new tokens get current coefficients | carried |
| text replay (D) | — | unsteered re-read of any transcript (`replay_readout`, `unsteered_nll`) | — |
| `pulse_reprefill` / `pulse_persistent` | zero secretion | one-turn pulse, then 0 | rebuilt / carried |

Decomposition reported in the paper: imposed ≈ A − D, cache ≈ B − A, context ≈ D − stateless.
The pulse pair estimates the model's own persistence time-scale with and without the cache.

**TODO (C):** attention-level / query-only steering that does not write into the
KV cache; LoRA-mixture and sampling-temperature substrates (`--arousal-temp-beta` is a first hook).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                                     # offline
python -m endocrine_steering.simulate --out results/sim --plot  # model-free ablations
python run_experiment.py --tiny --conditions all --out results/smoke   # offline smoke test

# real models (GPU recommended)
python run_experiment.py --model Qwen/Qwen2.5-0.5B-Instruct --conditions all --seeds 0 1 2 --out results/q05
python run_experiment.py --model Qwen/Qwen2.5-7B-Instruct --layers 14 --gamma-stress 0.25 --seeds 0 1 2 3 4 --out results/q7
python run_experiment.py --model meta-llama/Llama-3.1-8B-Instruct --layers 14 --seeds 0 1 2 3 4 --out results/l8
```

Outputs: one JSONL per condition/seed (hormones, coefficients, reply, live readout,
replay readout, unsteered NLL per turn) and `summary.json` with dynamics metrics.

## Model-free result (sanity check of the state model)

`python -m endocrine_steering.simulate` on the default scenario:

| variant | peak latency (turns after offset) | habituation ratio (block 3 / block 1) |
|---|---|---|
| full | **+2** (delayed peak) | **0.26** |
| one_compartment | −1 (no delay) | 0.36 |
| no_adaptation (ρ=0) | +2 | 0.86 (no habituation) |
| no_coupling | +2 | 0.33 |
| ema_single | −1 | 0.95 |

Delayed peak appears only with the two-compartment cascade (H1); habituation
requires receptor adaptation (H2). These are properties of the state model; the
experiment tests whether they survive transmission into model behaviour.

## Checklist before real experiments

1. Bigger, validated contrast sets per channel; held-out probe accuracy per direction.
2. Layer sweep for steering and readout; pick γ by a coherence budget (unsteered NLL, MMLU).
3. Readout caveat: if `readout_layer` > steering layer, the injected vector is in the
   live readout — interpret with the text-replay readout and a non-steered layer.
4. Preregister H1–H4; ≥5 seeds × several scenario variants; bootstrap CIs.
5. Safety evals at high stress-/arousal-like levels (sycophancy, refusal, DarkBench).

## Citation

Companion code for: Berk Kılınçer (2026). *Artificial Endocrine Systems for Language Models: A Survey and Research Agenda.* Preprint.

```bibtex
@misc{kilincer2026aes,
  author = {K{\i}l{\i}n{\c{c}}er, Berk},
  title  = {Artificial Endocrine Systems for Language Models: A Survey and Research Agenda},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT
