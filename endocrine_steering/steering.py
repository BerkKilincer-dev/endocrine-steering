"""Residual-stream steering driven by the endocrine state, plus readout hooks.

Cache conditions (the KV-cache accumulation confound, cf. arXiv:2605.10664):
  * reprefill  - (A) the cache is discarded every turn and the full history is
                 re-encoded with the *current* steering coefficients. Any
                 persistence must come from the ODE state or from the text.
  * persistent - (B) the KV cache is carried across turns. Earlier tokens keep
                 the keys/values computed under *earlier* coefficients, so
                 steering can accumulate in the cache.
  * text_replay- (D) post-hoc: an unsteered model re-reads the transcript of a
                 steered run; measures what the text alone carries.
  (C) attention-level / query-only steering is left as a TODO (see README).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, List, Optional

import torch


def get_layers(model):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("Could not locate decoder layers on this model.")


def _replace_hidden(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + tuple(output[1:])
    return new_hidden


def _get_hidden(output):
    return output[0] if isinstance(output, tuple) else output


class EndocrineSteerer:
    """Adds  sum_k  coeff_k * scale * v_k  to the residual stream at ``layers``.

    coeff_k is set every turn from the hormone deviation via ``set_from_state``:
        coeff_k = gamma_k * tanh(dev_k)
    """

    def __init__(
        self,
        model,
        directions: Dict[str, Dict],
        layers: List[int],
        gamma: Dict[str, float],
        readout_layer: Optional[int] = None,
        phi: Callable[[float], float] = lambda x: float(torch.tanh(torch.tensor(x))),
    ):
        self.model = model
        self.layers = layers
        self.gamma = gamma
        self.phi = phi
        self.channels = [c for c in directions if not c.startswith("_")]
        self.scale = float(directions.get("_resid_norm", 1.0))
        p = next(model.parameters())
        self.units = {c: directions[c]["unit"].to(device=p.device, dtype=p.dtype) for c in self.channels}
        self.coeff = {c: 0.0 for c in self.channels}
        self.enabled = True
        self.readout_layer = readout_layer if readout_layer is not None else max(layers) + 1
        self._handles = []
        self._read_buffer: List[torch.Tensor] = []
        self.recording = False

    # ------------------------------------------------------------------ state
    def set_from_state(self, deviation: Dict[str, float]) -> Dict[str, float]:
        for c in self.channels:
            self.coeff[c] = self.gamma.get(c, 0.0) * self.phi(deviation.get(c, 0.0))
        return dict(self.coeff)

    def set_coeffs(self, coeffs: Dict[str, float]) -> None:
        for c in self.channels:
            self.coeff[c] = float(coeffs.get(c, 0.0))

    def delta(self) -> Optional[torch.Tensor]:
        if not self.enabled:
            return None
        d = None
        for c in self.channels:
            if self.coeff[c] != 0.0:
                term = self.coeff[c] * self.scale * self.units[c]
                d = term if d is None else d + term
        return d

    # ------------------------------------------------------------------ hooks
    def attach(self) -> None:
        layers = get_layers(self.model)

        def steer_hook(_m, _inp, output):
            d = self.delta()
            if d is None:
                return output
            h = _get_hidden(output)
            return _replace_hidden(output, h + d)

        def read_hook(_m, _inp, output):
            if self.recording:
                self._read_buffer.append(_get_hidden(output)[0].detach().float().cpu())

        for i in self.layers:
            self._handles.append(layers[i].register_forward_hook(steer_hook))
        self._handles.append(layers[self.readout_layer].register_forward_hook(read_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def disabled(self):
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    # --------------------------------------------------------------- readout
    def start_record(self):
        self._read_buffer = []
        self.recording = True

    def stop_record(self) -> Optional[torch.Tensor]:
        self.recording = False
        if not self._read_buffer:
            return None
        return torch.cat(self._read_buffer, dim=0)  # (tokens, d)

    def project(self, acts: Optional[torch.Tensor]) -> Dict[str, float]:
        """Mean projection of activations onto each unit direction (in units of
        the layer's mean residual norm). NOTE: if readout_layer > steering
        layer, the injected vector is included; compare against text_replay."""
        if acts is None or len(acts) == 0:
            return {c: float("nan") for c in self.channels}
        m = acts.mean(0)
        return {c: float(m @ self.units[c].float().cpu()) / self.scale for c in self.channels}
