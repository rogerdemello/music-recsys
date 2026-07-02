"""Most-popular baseline. Every recommender must beat this to be worth anything.

Recommends the globally most-played items, skipping a user's excluded (seen)
items. Serves double duty as the cold-start fallback in serving.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class PopularityRecommender:
    def __init__(self, item_scores: np.ndarray):
        self.item_scores = item_scores
        # Item indices sorted by popularity (descending); index 0 (UNK) excluded.
        order = np.argsort(-item_scores)
        self.ranking = [int(i) for i in order if i > 0]

    def recommend(self, user_idx: int, k: int, exclude: set[int] | None = None) -> list[int]:
        if not exclude:
            return self.ranking[:k]
        out = []
        for it in self.ranking:
            if it not in exclude:
                out.append(it)
                if len(out) == k:
                    break
        return out

    @classmethod
    def from_matrix(cls, user_items: sp.csr_matrix) -> PopularityRecommender:
        # Column sums = total confidence/plays per item.
        scores = np.asarray(user_items.sum(axis=0)).ravel()
        return cls(scores)
