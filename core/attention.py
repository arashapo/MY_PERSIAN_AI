"""Multi-head causal self-attention with manual backward pass."""
from __future__ import annotations

import numpy as np

from core.neural_network import Linear, Module


class CausalSelfAttention(Module):
    def __init__(self, n_embd, n_head, rng, proj_std=0.02):
        assert n_embd % n_head == 0
        self.qkv = Linear(n_embd, 3 * n_embd, rng)
        self.proj = Linear(n_embd, n_embd, rng, std=proj_std)
        self._H = n_head

    def forward(self, x):
        B, T, C = x.shape
        H = self._H
        hd = C // H
        q, k, v = np.split(self.qkv.forward(x), 3, axis=-1)
        q, k, v = [t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in (q, k, v)]
        s = (q @ k.transpose(0, 1, 3, 2)) / (hd ** 0.5)
        s = np.where(np.triu(np.ones((T, T), dtype=bool), 1), -1e9, s)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        a = e / e.sum(-1, keepdims=True)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        self._c = (q, k, v, a)
        return self.proj.forward(o)

    def backward(self, dy):
        q, k, v, a = self._c
        B, H, T, hd = q.shape
        do = self.proj.backward(dy).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        da = do @ v.transpose(0, 1, 3, 2)
        dv = a.transpose(0, 1, 3, 2) @ do
        ds = a * (da - (da * a).sum(-1, keepdims=True)) / (hd ** 0.5)
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate(
            [t.transpose(0, 2, 1, 3).reshape(B, T, H * hd) for t in (dq, dk, dv)], axis=-1
        )
        return self.qkv.backward(dqkv)
