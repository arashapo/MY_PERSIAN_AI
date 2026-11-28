"""AdamW optimizer with global gradient clipping, written from scratch."""
from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01, clip=1.0):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.wd, self.clip = weight_decay, clip
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        gn = float(np.sqrt(sum(float((p.grad ** 2).sum()) for p in self.params)))
        scale = min(1.0, self.clip / (gn + 1e-6))
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad * scale
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            upd = (m / c1) / (np.sqrt(v / c2) + self.eps)
            if p.data.ndim > 1:
                upd = upd + self.wd * p.data
            p.data -= lr * upd
        return gn

    def state_arrays(self) -> dict:
        d = {}
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            d[f"o.m.{i}"] = m
            d[f"o.v.{i}"] = v
        return d

    def load_state(self, arrays, t: int):
        for i in range(len(self.params)):
            km, kv = f"o.m.{i}", f"o.v.{i}"
            if km in arrays and arrays[km].shape == self.m[i].shape:
                self.m[i][...] = arrays[km]
                self.v[i][...] = arrays[kv]
        self.t = t
