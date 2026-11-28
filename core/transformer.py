"""Small GPT-style Transformer (pre-LayerNorm), manual forward/backward."""
from __future__ import annotations

import numpy as np

from core.attention import CausalSelfAttention
from core.neural_network import GELU, Embedding, LayerNorm, Linear, Module


class Block(Module):
    def __init__(self, C, n_head, rng, proj_std):
        self.ln1 = LayerNorm(C)
        self.attn = CausalSelfAttention(C, n_head, rng, proj_std)
        self.ln2 = LayerNorm(C)
        self.fc = Linear(C, 4 * C, rng)
        self.act = GELU()
        self.fc2 = Linear(4 * C, C, rng, std=proj_std)

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        return x + self.fc2.forward(self.act.forward(self.fc.forward(self.ln2.forward(x))))

    def backward(self, dy):
        dm = self.fc2.backward(dy)
        dm = self.ln2.backward(self.fc.backward(self.act.backward(dm)))
        dx1 = dy + dm
        da = self.ln1.backward(self.attn.backward(dx1))
        return dx1 + da


class Transformer(Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, seed=1337):
        rng = np.random.default_rng(seed)
        proj_std = 0.02 / (2 * n_layer) ** 0.5
        self.block_size = block_size
        self.tok = Embedding(vocab_size, n_embd, rng)
        self.pos = Embedding(block_size, n_embd, rng)
        self.blocks = [Block(n_embd, n_head, rng, proj_std) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, rng)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.block_size, "sequence longer than block_size"
        x = self.tok.forward(idx) + self.pos.forward(np.arange(T)[None, :])
        for b in self.blocks:
            x = b.forward(x)
        return self.head.forward(self.ln_f.forward(x))

    def backward(self, dlogits):
        d = self.ln_f.backward(self.head.backward(dlogits))
        for b in reversed(self.blocks):
            d = b.backward(d)
        self.tok.backward(d)
        self.pos.backward(d.sum(0, keepdims=True))
