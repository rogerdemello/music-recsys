"""Thompson-sampling multi-armed bandit for adaptive variant allocation.

An alternative to the fixed-split A/B test: instead of a static 50/50 split, each
variant is a Beta(successes+1, failures+1) arm and we sample to pick a variant,
so traffic shifts toward the better variant as evidence accrues (less regret,
no fixed sample-size commitment). Sticky per user via a seeded RNG.
"""

from __future__ import annotations

import hashlib

import numpy as np


class ThompsonBandit:
    def __init__(self, variants: list[str], salt: str = "bandit"):
        self.variants = variants
        self.salt = salt
        self.alpha = dict.fromkeys(variants, 1.0)  # successes + 1
        self.beta = dict.fromkeys(variants, 1.0)   # failures + 1

    def _rng(self, user_id: str) -> np.random.Generator:
        seed = int(hashlib.sha256(f"{self.salt}:{user_id}".encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed)

    def assign(self, user_id: str) -> str:
        rng = self._rng(user_id)
        samples = {v: rng.beta(self.alpha[v], self.beta[v]) for v in self.variants}
        return max(samples, key=samples.get)

    def update(self, variant: str, reward: int) -> None:
        if reward > 0:
            self.alpha[variant] += 1
        else:
            self.beta[variant] += 1

    def stats(self) -> dict[str, dict]:
        return {
            v: {
                "mean": self.alpha[v] / (self.alpha[v] + self.beta[v]),
                "trials": int(self.alpha[v] + self.beta[v] - 2),
            }
            for v in self.variants
        }
