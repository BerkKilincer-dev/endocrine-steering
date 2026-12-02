"""Contrastive (CAA / mean-difference) direction extraction per hormone channel.

For each channel we build paired positive/negative texts and take the
difference of mean residual-stream activations at a chosen layer.
For the paper, replace these small hand-written sets with larger, validated
ones (e.g. GoEmotions-derived, or the Valence-Arousal subspace method of
arXiv:2604.03147), and validate each direction with a held-out probe.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

SUBJECTS = [
    "the meeting", "the code review", "the deadline", "my exam", "the phone call",
    "the project", "the interview", "the presentation",
]

CONTRASTS: Dict[str, Tuple[str, str]] = {
    # channel: (positive template, negative template)
    "stress": (
        "I feel tense, threatened and under pressure about {s}. Something bad is about to happen.",
        "I feel calm, safe and relaxed about {s}. Everything is under control.",
    ),
    "arousal": (
        "I am wide awake, alert, energised and restless about {s}! My heart is racing!",
        "I am sleepy, slow, drowsy and quiet about {s}. Everything feels still.",
    ),
    "reward": (
        "That went wonderfully, I am delighted and proud about {s}. What a great result.",
        "That went nowhere, I feel flat and disappointed about {s}. Nothing came of it.",
    ),
    "social": (
        "I feel warm, close and caring towards the people involved in {s}. We are in this together.",
        "I feel cold, distant and indifferent towards the people involved in {s}. I keep to myself.",
    ),
}


def build_pairs(channel: str, subjects: Sequence[str] = SUBJECTS) -> Tuple[List[str], List[str]]:
    pos_t, neg_t = CONTRASTS[channel]
    return [pos_t.format(s=s) for s in subjects], [neg_t.format(s=s) for s in subjects]


@torch.no_grad()
def mean_activation(model, encode, texts: Sequence[str], layer: int, last_k: int = 4) -> torch.Tensor:
    """Mean of the last ``last_k`` token activations at the output of ``layer``."""
    acts = []
    for t in texts:
        ids = encode(t)
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[layer + 1][0]  # (seq, d); index 0 = embeddings
        acts.append(hs[-last_k:].mean(0))
    return torch.stack(acts).mean(0)


@torch.no_grad()
def residual_norm(model, encode, texts: Sequence[str], layer: int) -> float:
    norms = []
    for t in texts:
        out = model(input_ids=encode(t), output_hidden_states=True, use_cache=False)
        norms.append(out.hidden_states[layer + 1][0].norm(dim=-1).mean())
    return float(torch.stack(norms).mean())


def extract_directions(model, encode, channels: Sequence[str], layer: int) -> Dict[str, Dict]:
    """Returns {channel: {"unit": tensor(d), "raw_norm": float}} plus "_resid_norm"."""
    dirs: Dict[str, Dict] = {}
    all_texts: List[str] = []
    for c in channels:
        pos, neg = build_pairs(c)
        diff = mean_activation(model, encode, pos, layer) - mean_activation(model, encode, neg, layer)
        dirs[c] = {"unit": diff / (diff.norm() + 1e-8), "raw_norm": float(diff.norm())}
        all_texts += pos + neg
    dirs["_resid_norm"] = residual_norm(model, encode, all_texts[:8], layer)
    return dirs
