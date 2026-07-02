"""Negative sampling strategies behind one swappable interface.

* ``uniform``     — unbiased baseline.
* ``popularity``  — sample ∝ freq**0.75 (word2vec/SGNS style); harder, more
  informative negatives that curb popularity bias.

In-batch negatives (the primary two-tower strategy) are handled inside the
training loop itself, not here, because they reuse the batch's own positives.
A user's known positives should always be excluded by the caller.
"""

from __future__ import annotations

import numpy as np


class NegativeSampler:
    def __init__(self, item_freq: np.ndarray, strategy: str = "popularity", power: float = 0.75, seed: int = 42):
        self.n_items = len(item_freq)
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)
        if strategy == "popularity":
            w = np.power(np.maximum(item_freq, 1e-6), power)
            w[0] = 0.0  # never sample UNK
            self.prob = w / w.sum()
        else:
            self.prob = None  # uniform

    def sample(self, n: int) -> np.ndarray:
        if self.strategy == "popularity":
            return self.rng.choice(self.n_items, size=n, p=self.prob)
        return self.rng.integers(1, self.n_items, size=n)
