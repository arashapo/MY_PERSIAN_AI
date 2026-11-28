"""Language model wrapper: next-token prediction, loss/backward and text generation."""
from __future__ import annotations

import numpy as np

from core.neural_network import cross_entropy
from core.tokenizer import BOS, EOS, PersianTokenizer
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
        rng = rng or np.random.default_rng()
        ids = self.tok.encode(prompt) or [BOS]
        out: list[int] = []
        block = self.cfg["block_size"]
        for _ in range(max_new_tokens):
            ctx = np.array([(ids + out)[-block:]], dtype=np.int64)
            logits = self.net.forward(ctx)[0, -1].astype(np.float64)
            logits[:4] = -1e9  # never emit special tokens except EOS handling below
            if temperature <= 0:
                nxt = int(np.argmax(logits))
            else:
                logits = logits / temperature
                if top_k and top_k < len(logits):
                    cut = np.sort(logits)[-top_k]
                    logits = np.where(logits < cut, -1e9, logits)
                p = np.exp(logits - logits.max())
                p /= p.sum()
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
