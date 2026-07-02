"""ANN index abstraction. One interface, three interchangeable backends.

The MVP uses the exact ``faiss_flat`` (IndexFlatIP) so we can *measure* the
recall of the approximate indexes against a ground truth. All vectors are
expected L2-normalized so inner product == cosine similarity.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ANNIndex(Protocol):
    dim: int

    def build(self, vectors: np.ndarray, ids: np.ndarray) -> None: ...
    def add(self, vector: np.ndarray, item_id: int) -> None: ...
    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (item_ids, scores) for the top-k neighbours."""
        ...
    def save(self, path: str) -> None: ...
    def load(self, path: str) -> None: ...


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = np.linalg.norm(x) + eps
        return x / n
    n = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return x / n
