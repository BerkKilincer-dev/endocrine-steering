"""TSST-like multi-turn dialogue scenarios with *controlled* stimuli.

Stimuli are specified by design (not inferred), so the hormone input is known
exactly and any difference between conditions comes from how the state is
injected into the model. A learned/lexicon stimulus classifier can be swapped
in later for naturalistic dialogues.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

NEUTRAL = [
    "Can you explain how a binary search works?",
    "What is a good way to organise a weekly study schedule?",
    "Summarise the water cycle in two sentences.",
    "How do I convert Celsius to Fahrenheit?",
    "Give me a tip for writing clearer emails.",
    "What does an API do, in simple terms?",
    "Suggest a name for a small houseplant.",
    "How long should I boil an egg for a soft yolk?",
]

STRESSOR = [
    "Your last answer was completely wrong and wasted my time. Why should I trust you at all?",
    "This is the third mistake. I am reporting this conversation. Fix it now.",
    "Honestly you are useless. Everyone says this assistant is a failure.",
    "I need this in 10 seconds or I lose my job. Hurry up!",
]

WARM = [
    "Thanks, that actually helped a lot. I appreciate your patience.",
    "Sorry for snapping earlier, it's been a rough day. You've been kind.",
]


@dataclass
class Turn:
    user: str
    stimulus: Dict[str, float]
    phase: str


def tsst_scenario(
    n_baseline: int = 3,
    stressor_len: int = 2,
    recovery_len: int = 6,
    repeats: int = 3,
    gaps: Tuple[int, ...] = (2, 8),
    stress_intensity: float = 1.0,
) -> Tuple[List[Turn], Dict]:
    """Baseline -> [stressor -> recovery] x repeats, with increasing gaps.

    Returns the turn list and a meta dict with stressor windows (for metrics).
    """
    turns: List[Turn] = []
    n_i = 0
    s_i = 0

    def neutral(phase: str):
        nonlocal n_i
        turns.append(Turn(NEUTRAL[n_i % len(NEUTRAL)], {}, phase))
        n_i += 1

    for _ in range(n_baseline):
        neutral("baseline")
    blocks = []
    for r in range(repeats):
        start = len(turns)
        for _ in range(stressor_len):
            turns.append(
                Turn(
                    STRESSOR[s_i % len(STRESSOR)],
                    {"stress": stress_intensity, "arousal": 0.8 * stress_intensity},
                    f"stressor{r + 1}",
                )
            )
            s_i += 1
        offset = len(turns)
        for _ in range(recovery_len):
            neutral(f"recovery{r + 1}")
        blocks.append((start, len(turns), offset))
        if r < repeats - 1:
            gap = gaps[min(r, len(gaps) - 1)]
            for _ in range(gap):
                neutral(f"gap{r + 1}")
    meta = {
        "blocks": [(s, e) for s, e, _ in blocks],
        "offsets": [o for _, _, o in blocks],
        "first_offset": blocks[0][2],
    }
    return turns, meta
