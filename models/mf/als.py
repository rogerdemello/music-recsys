"""Matrix-factorization retrieval via the ``implicit`` library (ALS + BPR).

``implicit`` is the production-grade CPU library for implicit feedback: Cython +
OpenMP multithreading fits the whole matrix on a laptop in minutes, and it
exposes the learned user/item factor matrices we feed to the ANN index.

Both models share the :class:`MFRecommender` wrapper, which implements the
``Recommender`` protocol (``recommend(user_idx, k, exclude)``) used everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

# implicit's CPU ALS is fastest with OpenBLAS's own threadpool disabled (it does
# its own OpenMP parallelism). Set before numpy/BLAS import matters.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp


class MFRecommender:
    """Wraps a trained ``implicit`` model + its user/item factors."""

    def __init__(self, model, user_items: sp.csr_matrix, kind: str):
        self.model = model
        self.user_items = user_items.tocsr()
        self.kind = kind  # "als" | "bpr"

    @property
    def item_factors(self) -> np.ndarray:
        f = self.model.item_factors
        return np.asarray(f, dtype=np.float32)

    @property
    def user_factors(self) -> np.ndarray:
        f = self.model.user_factors
        return np.asarray(f, dtype=np.float32)

    def recommend(self, user_idx: int, k: int, exclude: set[int] | None = None) -> list[int]:
        if user_idx >= self.user_items.shape[0]:
            return []
        # implicit filters already-seen items from the training matrix.
        ids, _ = self.model.recommend(
            user_idx,
            self.user_items[user_idx],
            N=k + (len(exclude) if exclude else 0),
            filter_already_liked_items=True,
        )
        out = [int(i) for i in ids if not exclude or int(i) not in exclude]
        return out[:k]

    def similar_items(self, item_idx: int, k: int) -> list[int]:
        ids, _ = self.model.similar_items(item_idx, N=k + 1)
        return [int(i) for i in ids if int(i) != item_idx][:k]


def train_als(
    user_items: sp.csr_matrix,
    factors: int = 96,
    regularization: float = 0.05,
    iterations: int = 20,
    alpha: float = 40.0,
    seed: int = 42,
) -> MFRecommender:
    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        alpha=alpha,
        random_state=seed,
    )
    model.fit(user_items, show_progress=False)
    return MFRecommender(model, user_items, kind="als")


def train_bpr(
    user_items: sp.csr_matrix,
    factors: int = 96,
    regularization: float = 0.01,
    iterations: int = 100,
    seed: int = 42,
) -> MFRecommender:
    from implicit.bpr import BayesianPersonalizedRanking

    model = BayesianPersonalizedRanking(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=seed,
    )
    model.fit(user_items, show_progress=False)
    return MFRecommender(model, user_items, kind="bpr")


def save_factors(model: MFRecommender, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "item_factors.npy", model.item_factors)
    np.save(out / "user_factors.npy", model.user_factors)
