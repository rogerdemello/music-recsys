"""Feature engineering for the ranking stage.

Features combine retrieval signals, item features, user features and cross
features. All statistics must be computed on TRAIN only (passed in via
``FeatureContext``) to preserve the no-leakage contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = [
    "retrieval_score",
    "retrieval_rank",
    "item_pop",
    "item_pop_log",
    "user_activity",
    "user_activity_log",
    "user_item_pop_affinity",
]


@dataclass
class FeatureContext:
    """Precomputed TRAIN-only statistics used to build ranker features."""

    item_pop: np.ndarray       # per-item total plays (index-aligned)
    user_activity: np.ndarray  # per-user interaction count

    @property
    def item_pop_log(self) -> np.ndarray:
        return np.log1p(self.item_pop)

    def build(
        self,
        user_idx: int,
        item_ids: np.ndarray,
        retrieval_scores: np.ndarray,
    ) -> np.ndarray:
        """Return an (n_candidates, n_features) matrix for one user's candidates."""
        n = len(item_ids)
        item_ids = np.asarray(item_ids, dtype=np.int64)
        pop = self.item_pop[item_ids]
        pop_log = np.log1p(pop)
        activity = float(self.user_activity[user_idx]) if user_idx < len(self.user_activity) else 0.0
        act_log = np.log1p(activity)
        ranks = np.arange(n, dtype=np.float32)

        feats = np.column_stack(
            [
                retrieval_scores.astype(np.float32),
                ranks,
                pop.astype(np.float32),
                pop_log.astype(np.float32),
                np.full(n, activity, dtype=np.float32),
                np.full(n, act_log, dtype=np.float32),
                (pop_log * act_log).astype(np.float32),  # cross feature
            ]
        )
        return feats
