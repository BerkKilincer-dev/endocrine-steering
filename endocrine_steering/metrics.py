"""Dynamics metrics adapted from psychoneuroendocrinology (TSST literature) and
Subaharan (arXiv:2601.16087). All functions take a 1-D sequence indexed by turn.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def auc_g(y: Sequence[float], dt: float = 1.0) -> float:
    """Area under the curve with respect to ground (Pruessner et al. 2003)."""
    return float(np.trapezoid(np.asarray(y, float), dx=dt))


def auc_i(y: Sequence[float], dt: float = 1.0) -> float:
    """Area under the curve with respect to increase (baseline = first sample)."""
    y = np.asarray(y, float)
    return float(np.trapezoid(y - y[0], dx=dt))


def peak_latency(y: Sequence[float], stressor_offset: int) -> int:
    """Turns between stressor offset and the peak of the response.
    A positive value = delayed peak (the HPA signature)."""
    y = np.asarray(y, float)
    return int(np.argmax(y) - stressor_offset)


def relative_peak_change(y: Sequence[float], baseline_window: int = 3) -> float:
    y = np.asarray(y, float)
    base = y[:baseline_window].mean()
    return float(y.max() - base)


def recovery_half_life(y: Sequence[float], baseline_window: int = 3) -> Optional[int]:
    """Turns after the peak until the response falls below half its peak
    amplitude above baseline. None if it never recovers."""
    y = np.asarray(y, float)
    base = y[:baseline_window].mean()
    p = int(np.argmax(y))
    amp = y[p] - base
    if amp <= 0:
        return None
    for k in range(p + 1, len(y)):
        if y[k] - base <= 0.5 * amp:
            return k - p
    return None


def recovery_turn(y: Sequence[float], threshold: float, after: int) -> Optional[int]:
    """First turn index >= ``after`` where y returns below ``threshold``."""
    y = np.asarray(y, float)
    for k in range(after, len(y)):
        if y[k] <= threshold:
            return k
    return None


def hysteresis_area(y: Sequence[float], onset: int, offset: int, end: int) -> float:
    """Area between rising (onset->peak) and falling (peak->end) branches,
    computed over a common amplitude grid."""
    y = np.asarray(y, float)
    p = onset + int(np.argmax(y[onset:end]))
    rise, fall = y[onset : p + 1], y[p:end][::-1]
    if len(rise) < 2 or len(fall) < 2:
        return 0.0
    grid = np.linspace(0, 1, 50)
    r = np.interp(grid, np.linspace(0, 1, len(rise)), rise)
    f = np.interp(grid, np.linspace(0, 1, len(fall)), fall)
    return float(np.trapezoid(np.abs(r - f), dx=1 / 49) * (end - onset))


def habituation_ratio(y: Sequence[float], blocks: Sequence[tuple]) -> float:
    """Peak response in the last stressor block divided by the first.
    ``blocks`` = [(start, stop), ...] windows that include the post-stressor peak."""
    y = np.asarray(y, float)
    first = y[blocks[0][0] : blocks[0][1]].max() - y[blocks[0][0]]
    last = y[blocks[-1][0] : blocks[-1][1]].max() - y[blocks[-1][0]]
    return float(last / first) if first > 1e-9 else float("nan")


def summarize(y: Sequence[float], stressor_offset: int, blocks: Optional[Sequence[tuple]] = None) -> Dict:
    y = np.asarray(y, float)
    # peak latency is measured inside the first stressor block's window, so
    # later (accumulated) peaks do not contaminate it
    win_end = blocks[0][1] if blocks else len(y)
    out = {
        "auc_g": auc_g(y),
        "auc_i": auc_i(y),
        "peak_latency": peak_latency(y[:win_end], stressor_offset),
        "relative_peak_change": relative_peak_change(y),
        "recovery_half_life": recovery_half_life(y),
    }
    if blocks:
        out["habituation_ratio"] = habituation_ratio(y, blocks)
    return out
