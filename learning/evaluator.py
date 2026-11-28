"""Model quality evaluation (loss / perplexity) on a deterministic set of batches."""
from __future__ import annotations

import math

import numpy as np

from core.neural_network import cross_entropy


def evaluate(net, dataset, split: str = "val", batches: int = 8, batch_size: int = 8) -> dict:
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(batches):
        x, y = dataset.get_batch(split, batch_size, rng)
        loss, _ = cross_entropy(net.forward(x), y)
        losses.append(loss)
    m = float(np.mean(losses))
    return {"loss": m, "perplexity": math.exp(min(m, 20))}
