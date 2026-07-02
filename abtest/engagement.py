"""Simulated user-engagement model for the A/B simulator.

Since there are no live users, feedback is drawn from a click model: the
probability a user engages with a recommended item is a function of a latent
user-item affinity (from held-out ground truth) attenuated by position bias,
plus noise. This lets us close the A/B loop offline.
"""

from __future__ import annotations

import numpy as np


class EngagementModel:
    def __init__(self, relevants: dict[int, set[int]], position_decay: float = 0.85, base_rate: float = 0.03, seed: int = 42):
        self.relevants = relevants
        self.position_decay = position_decay
        self.base_rate = base_rate
        self.rng = np.random.default_rng(seed)

    def prob(self, user_idx: int, item_idx: int, position: int) -> float:
        affinity = 1.0 if item_idx in self.relevants.get(user_idx, set()) else 0.0
        pos_bias = self.position_decay**position
        # Relevant items get a high base engagement; irrelevant ones near base_rate.
        p = (self.base_rate + 0.7 * affinity) * pos_bias
        return float(min(max(p, 0.0), 1.0))

    def sample(self, user_idx: int, item_idx: int, position: int) -> int:
        return int(self.rng.random() < self.prob(user_idx, item_idx, position))
