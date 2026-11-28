"""Language model wrapper: next-token prediction, loss/backward and text generation."""
from __future__ import annotations

import numpy as np

from core.neural_network import cross_entropy
from core.tokenizer import BOS, EOS, PAD, UNK, PersianTokenizer
from core.transformer import Transformer


class LanguageModel:
    def __init__(self, tokenizer: PersianTokenizer, cfg: dict):
        self.tok = tokenizer
        self.cfg = dict(cfg)
        self.net = Transformer(
            tokenizer.vocab_size, cfg["block_size"], cfg["n_layer"], cfg["n_head"], cfg["n_embd"]
        )
        self.trained_steps = 0

    @property
    def num_params(self) -> int:
        return self.net.num_params()

    def loss_and_backward(self, x, y) -> float:
        logits = self.net.forward(x)
        loss, dl = cross_entropy(logits, y)
        self.net.backward(dl)
        return loss

    def generate(self, prompt: str, max_new_tokens=60, temperature=0.8, top_k=20,
                 stop: tuple = (), rng=None) -> str:
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if top_k is not None and top_k < 0:
            raise ValueError("top_k cannot be negative")

        rng = rng or np.random.default_rng()
        ids = self.tok.encode(prompt) or [BOS]
        out: list[int] = []
        block = self.cfg["block_size"]
        for _ in range(max_new_tokens):
            ctx = np.array([(ids + out)[-block:]], dtype=np.int64)
            logits = self.net.forward(ctx)[0, -1].astype(np.float64)
            # PAD, UNK and BOS are never generated; EOS must remain available.
            logits[:EOS] = -np.inf
            if not np.isfinite(logits[EOS:]).any():
                break
            if temperature == 0:
                nxt = int(np.argmax(logits))
            else:
                logits = logits / temperature
                if top_k and top_k < len(logits):
                    cut = np.partition(logits, -top_k)[-top_k]
                    logits = np.where(logits < cut, -np.inf, logits)
                finite = np.isfinite(logits)
                p = np.zeros_like(logits)
                shifted = logits[finite] - np.max(logits[finite])
                probs = np.exp(shifted)
                p[finite] = probs / probs.sum()
                nxt = int(rng.choice(len(p), p=p))
            if nxt == EOS:
                break
            out.append(nxt)
            text = self.tok.decode(out)
            if any(s in text for s in stop):
                break
        text = self.tok.decode(out)
        for s in stop:
            if s in text:
                text = text.split(s)[0]
        return text
