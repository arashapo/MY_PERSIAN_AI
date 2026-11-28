"""Neural-network building blocks with hand-written forward AND backward passes (NumPy only,
no autograd, no deep-learning framework)."""
from __future__ import annotations

import math

import numpy as np

DTYPE = np.float32  # tests switch this to float64 for gradient checking


class Param:
    __slots__ = ("data", "grad")

    def __init__(self, data):
        self.data = np.asarray(data, dtype=DTYPE)
        self.grad = np.zeros_like(self.data)


class Module:
    def named_parameters(self, prefix: str = ""):
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            name = f"{prefix}{k}"
            if isinstance(v, Param):
                yield name, v
            elif isinstance(v, Module):
                yield from v.named_parameters(name + ".")
            elif isinstance(v, (list, tuple)):
                for i, m in enumerate(v):
                    if isinstance(m, Module):
                        yield from m.named_parameters(f"{name}.{i}.")

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad.fill(0)

    def num_params(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))


class Linear(Module):
    def __init__(self, n_in, n_out, rng, std=0.02):
        self.W = Param(rng.normal(0, std, (n_in, n_out)))
        self.b = Param(np.zeros(n_out))

    def forward(self, x):
        self._x = x
        return x @ self.W.data + self.b.data

    def backward(self, dy):
        x = self._x
        x2 = x.reshape(-1, x.shape[-1])
        d2 = dy.reshape(-1, dy.shape[-1])
        self.W.grad += x2.T @ d2
        self.b.grad += d2.sum(0)
        return dy @ self.W.data.T


class LayerNorm(Module):
    def __init__(self, n, eps=1e-5):
        self.g = Param(np.ones(n))
        self.b = Param(np.zeros(n))
        self._eps = eps

    def forward(self, x):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        rstd = 1.0 / np.sqrt(var + self._eps)
        xh = (x - mu) * rstd
        self._c = (xh, rstd)
        return xh * self.g.data + self.b.data

    def backward(self, dy):
        xh, rstd = self._c
        C = xh.shape[-1]
        self.g.grad += (dy * xh).reshape(-1, C).sum(0)
        self.b.grad += dy.reshape(-1, C).sum(0)
        dxh = dy * self.g.data
        return rstd * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))


class Embedding(Module):
    def __init__(self, n, d, rng):
        self.W = Param(rng.normal(0, 0.02, (n, d)))

    def forward(self, idx):
        self._i = idx
        return self.W.data[idx]

    def backward(self, dy):
        np.add.at(self.W.grad, self._i, dy)


class GELU(Module):
    _C = math.sqrt(2.0 / math.pi)

    def forward(self, x):
        u = self._C * (x + 0.044715 * x ** 3)
        t = np.tanh(u)
        self._c = (x, t)
        return 0.5 * x * (1.0 + t)

    def backward(self, dy):
        x, t = self._c
        du = self._C * (1.0 + 3 * 0.044715 * x ** 2)
        return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du)


def cross_entropy(logits, targets):
    """Mean softmax cross-entropy. targets < 0 are ignored. Returns (loss, dlogits)."""
    B, T, V = logits.shape
    l2 = logits.reshape(-1, V)
    t = targets.reshape(-1)
    m = l2.max(1, keepdims=True)
    e = np.exp(l2 - m)
    p = e / e.sum(1, keepdims=True)
    valid = t >= 0
    n = max(int(valid.sum()), 1)
    rows = np.arange(len(t))[valid]
    loss = float(-np.log(p[rows, t[valid]] + 1e-12).sum() / n)
    d = p.copy()
    d[rows, t[valid]] -= 1.0
    d[~valid] = 0.0
    d /= n
    return loss, d.reshape(B, T, V)
