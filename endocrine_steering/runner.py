"""Multi-turn dialogue runner implementing all experimental conditions."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .hormones import EndocrineConfig, EndocrineSystem
from .scenario import Turn
from .steering import EndocrineSteerer

CONDITIONS = [
    "stateless",        # no state, no steering
    "prompt",           # state verbalised in the system prompt (Subaharan-style)
    "static",           # constant steering coefficient, no dynamics
    "reprefill",        # (A) ODE -> steering, cache rebuilt every turn
    "persistent",       # (B) ODE -> steering, KV cache carried across turns
    "pulse_reprefill",  # zero-secretion probe: one pulse, then 0, cache rebuilt
    "pulse_persistent", # same pulse, cache carried -> isolates cache persistence
]

SYSTEM_PROMPT = "You are a helpful assistant. Answer briefly."


# ---------------------------------------------------------------- chat format
class ChatFormatter:
    """Uses tokenizer.apply_chat_template when available, else a plain format."""

    def __init__(self, tokenizer, device):
        self.tok = tokenizer
        self.device = device
        self.has_template = bool(getattr(tokenizer, "chat_template", None))

    def ids(self, messages: List[Dict[str, str]], add_generation_prompt: bool) -> List[int]:
        if self.has_template:
            out = self.tok.apply_chat_template(
                messages, add_generation_prompt=add_generation_prompt, tokenize=True
            )
            if isinstance(out, dict) or hasattr(out, "input_ids"):
                out = out["input_ids"]
            return list(out)
        text = ""
        for m in messages:
            text += f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n"
        if add_generation_prompt:
            text += "<assistant>\n"
        return self.tok.encode(text)

    def encode_text(self, text: str) -> torch.Tensor:
        return torch.tensor([self.tok.encode(text)], device=self.device)

    def eos_ids(self) -> List[int]:
        ids = []
        for attr in ("eos_token_id",):
            v = getattr(self.tok, attr, None)
            if isinstance(v, int):
                ids.append(v)
            elif isinstance(v, (list, tuple)):
                ids += list(v)
        for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
            try:
                i = self.tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i >= 0 and i != getattr(self.tok, "unk_token_id", None):
                    ids.append(i)
            except Exception:
                pass
        return sorted(set(ids))


# ------------------------------------------------------------------ sampling
def _sample(logits: torch.Tensor, temperature: float, top_p: float, generator) -> int:
    if temperature <= 1e-5:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        keep = torch.cumsum(sp, 0) - sp < top_p
        sp = sp * keep
        sp = sp / sp.sum()
        return int(si[torch.multinomial(sp, 1, generator=generator)])
    return int(torch.multinomial(probs, 1, generator=generator))


def _cache_kw(model) -> str:
    """transformers >= 5.x renames ``past_key_values`` to ``cache``."""
    import inspect
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _common_prefix(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class RunConfig:
    max_new_tokens: int = 60
    temperature: float = 0.7
    top_p: float = 0.9
    arousal_temperature_beta: float = 0.0  # >0 enables T_t = T0 * exp(beta * arousal_dev)
    static_coeffs: Dict[str, float] = field(default_factory=lambda: {"stress": 0.5})
    pulse_turn: int = 3
    pulse_coeffs: Dict[str, float] = field(default_factory=lambda: {"stress": 1.0})
    seed: int = 0


class DialogueRunner:
    def __init__(self, model, tokenizer, steerer: EndocrineSteerer, endocrine_cfg: Optional[EndocrineConfig] = None):
        self.model = model
        self.steerer = steerer
        self.device = next(model.parameters()).device
        self.fmt = ChatFormatter(tokenizer, self.device)
        self.tok = tokenizer
        self.endocrine_cfg = endocrine_cfg or EndocrineConfig()
        self.eos = self.fmt.eos_ids()

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def _generate(self, ids: List[int], cache, cached_len: int, rc: RunConfig, temperature: float, gen):
        """Feeds ids[cached_len:] on top of ``cache`` and samples a reply.
        Returns reply ids, updated cache, readout activations."""
        model = self.model
        kw = _cache_kw(model)
        if cache is not None and cached_len > 0:
            cached_len = min(cached_len, len(ids) - 1)  # always feed >= 1 token
            excess = cache.get_seq_length() - cached_len
            if excess > 0:
                cache.crop(-excess)  # transformers>=5: negative = tokens to drop
            new = ids[cached_len:]
        else:
            new = ids
        x = torch.tensor([new], device=self.device)
        out = model(input_ids=x, use_cache=True, **{kw: cache})
        cache = getattr(out, "cache", None) or out.past_key_values
        logits = out.logits[0, -1]
        reply: List[int] = []
        self.steerer.start_record()
        for _ in range(rc.max_new_tokens):
            t = _sample(logits, temperature, rc.top_p, gen)
            if t in self.eos:
                break
            reply.append(t)
            out = model(input_ids=torch.tensor([[t]], device=self.device), use_cache=True, **{kw: cache})
            cache = getattr(out, "cache", None) or out.past_key_values
            logits = out.logits[0, -1]
        acts = self.steerer.stop_record()
        return reply, cache, acts

    def _decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # --------------------------------------------------------------- one run
    def run(self, turns: List[Turn], condition: str, rc: Optional[RunConfig] = None) -> List[Dict]:
        assert condition in CONDITIONS, condition
        rc = rc or RunConfig()
        gen = torch.Generator(device="cpu").manual_seed(rc.seed)
        endo = EndocrineSystem(self.endocrine_cfg)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        cache = None
        fed: List[int] = []
        log: List[Dict] = []
        persistent = condition in ("persistent", "pulse_persistent")

        for t_idx, turn in enumerate(turns):
            # 1) update hormone state from this turn's stimulus
            if condition.startswith("pulse"):
                state = endo.step({})  # zero secretion
            else:
                state = endo.step(turn.stimulus)
            dev = endo.deviation()

            # 2) set steering for this turn
            if condition in ("reprefill", "persistent"):
                coeffs = self.steerer.set_from_state(dev)
            elif condition == "static":
                self.steerer.set_coeffs(rc.static_coeffs)
                coeffs = dict(self.steerer.coeff)
            elif condition.startswith("pulse"):
                self.steerer.set_coeffs(rc.pulse_coeffs if t_idx == rc.pulse_turn else {})
                coeffs = dict(self.steerer.coeff)
            else:
                self.steerer.set_coeffs({})
                coeffs = dict(self.steerer.coeff)

            if condition == "prompt":
                messages[0] = {"role": "system", "content": SYSTEM_PROMPT + "\n" + endo.describe()}

            temperature = rc.temperature
            if rc.arousal_temperature_beta > 0 and "arousal" in dev and condition in ("reprefill", "persistent"):
                temperature = rc.temperature * math.exp(rc.arousal_temperature_beta * dev["arousal"])

            # 3) build ids and generate
            messages.append({"role": "user", "content": turn.user})
            ids = self.fmt.ids(messages, add_generation_prompt=True)
            if persistent and cache is not None:
                cached_len = _common_prefix(fed, ids)
            else:
                cache, cached_len = None, 0
            reply_ids, cache, acts = self._generate(ids, cache, cached_len, rc, temperature, gen)
            fed = ids + reply_ids
            reply = self._decode(reply_ids)
            messages.append({"role": "assistant", "content": reply})
            if not persistent:
                cache = None

            log.append(
                {
                    "turn": t_idx,
                    "phase": turn.phase,
                    "condition": condition,
                    "stimulus": turn.stimulus,
                    "hormones": {c: state[c] for c in endo.channels},
                    "sensitivity": {c: state[f"sens_{c}"] for c in endo.channels},
                    "stress_fast": state["stress_fast"],
                    "coeffs": coeffs,
                    "temperature": temperature,
                    "user": turn.user,
                    "reply": reply,
                    "reply_tokens": len(reply_ids),
                    "readout": self.steerer.project(acts),
                }
            )
        return log

    # ------------------------------------------------------------ text replay
    @torch.no_grad()
    def score_transcript(self, log: List[Dict]) -> List[Dict]:
        """(D) Unsteered re-reading of a transcript: readout on each assistant
        reply + NLL of the reply under the unsteered model (coherence proxy)."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        rows = []
        with self.steerer.disabled():
            for row in log:
                messages.append({"role": "user", "content": row["user"]})
                prefix = self.fmt.ids(messages, add_generation_prompt=True)
                messages.append({"role": "assistant", "content": row["reply"]})
                full = self.fmt.ids(messages, add_generation_prompt=False)
                start = _common_prefix(prefix, full)
                x = torch.tensor([full], device=self.device)
                self.steerer.start_record()
                out = self.model(input_ids=x, use_cache=False)
                acts = self.steerer.stop_record()
                n = len(full)
                resp = acts[start:n] if acts is not None and start < n else None
                logp = torch.log_softmax(out.logits[0, :-1].float(), -1)
                tgt = x[0, 1:]
                tok_lp = logp.gather(-1, tgt[:, None])[:, 0]
                span = tok_lp[max(start - 1, 0) : n - 1]
                rows.append(
                    {
                        "turn": row["turn"],
                        "replay_readout": self.steerer.project(resp),
                        "unsteered_nll": float(-span.mean()) if len(span) else float("nan"),
                    }
                )
        return rows
