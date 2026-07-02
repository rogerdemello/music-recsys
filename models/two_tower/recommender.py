"""Two-tower + ANN retrieval wrapped as a ``Recommender``.

Holds precomputed item embeddings in an ANN index and computes the user query
embedding on demand, so it plugs straight into the offline eval harness and the
serving pipeline.
"""

from __future__ import annotations

import numpy as np
import torch

from libs.ann.base import ANNIndex
from models.two_tower.model import TwoTowerModel


class TwoTowerRecommender:
    def __init__(self, model: TwoTowerModel, ann: ANNIndex):
        self.model = model
        self.ann = ann

    @torch.no_grad()
    def user_embedding(self, user_idx: int) -> np.ndarray:
        ids = torch.tensor([user_idx], dtype=torch.long)
        return self.model.user_embed(ids).cpu().numpy()[0]

    def recommend(self, user_idx: int, k: int, exclude: set[int] | None = None) -> list[int]:
        vec = self.user_embedding(user_idx)
        n_extra = len(exclude) if exclude else 0
        ids, _ = self.ann.query(vec, k + n_extra)
        out = [int(i) for i in ids if not exclude or int(i) not in exclude]
        return out[:k]

    def retrieve(self, user_idx: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (item_ids, scores) — used as the ranker's candidate generator."""
        return self.ann.query(self.user_embedding(user_idx), k)
