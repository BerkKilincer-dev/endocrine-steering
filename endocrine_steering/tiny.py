"""Offline smoke-test model: a randomly initialised tiny Qwen2 with a byte
tokenizer. Outputs are gibberish; this only checks that hooks, cache handling
and every condition run end to end without network access."""
from __future__ import annotations

from typing import List

import torch


class ByteTokenizer:
    chat_template = None
    eos_token_id = 0
    unk_token_id = None

    def encode(self, text: str) -> List[int]:
        return [b + 2 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return bytes([i - 2 for i in ids if 2 <= i < 258]).decode("utf-8", errors="replace")

    def convert_tokens_to_ids(self, t):
        return -1


def tiny_model(seed: int = 0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return model, ByteTokenizer()
