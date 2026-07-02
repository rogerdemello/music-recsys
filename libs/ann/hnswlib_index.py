"""hnswlib backend (optional). Kept behind the same interface so it can be
benchmarked against faiss. If hnswlib fails to build on Windows, faiss's
IndexHNSWFlat is a drop-in with the same algorithm.
"""

from __future__ import annotations

import numpy as np

from libs.ann.base import l2_normalize


class HnswlibIndex:
    def __init__(self, dim: int, m: int = 32, ef_construction: int = 200, ef_search: int = 64):
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._index = None
        self._item_ids: np.ndarray | None = None

    def build(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        import hnswlib

        vectors = l2_normalize(vectors)
        self._item_ids = np.asarray(ids, dtype=np.int64)
        self._index = hnswlib.Index(space="ip", dim=self.dim)
        self._index.init_index(
            max_elements=len(vectors), ef_construction=self.ef_construction, M=self.m
        )
        self._index.add_items(vectors, np.arange(len(vectors)))
        self._index.set_ef(self.ef_search)

    def add(self, vector: np.ndarray, item_id: int) -> None:
        vec = l2_normalize(vector).reshape(1, -1)
        pos = len(self._item_ids)
        self._index.resize_index(pos + 1)
        self._index.add_items(vec, np.array([pos]))
        self._item_ids = np.append(self._item_ids, np.int64(item_id))

    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        vec = l2_normalize(vector).reshape(1, -1)
        k = min(k, len(self._item_ids))
        rows, dists = self._index.knn_query(vec, k=k)
        return self._item_ids[rows[0]], 1.0 - dists[0]  # ip distance -> similarity

    def save(self, path: str) -> None:
        self._index.save_index(f"{path}.hnsw")
        np.save(f"{path}.ids.npy", self._item_ids)

    def load(self, path: str) -> None:
        import hnswlib

        self._index = hnswlib.Index(space="ip", dim=self.dim)
        self._index.load_index(f"{path}.hnsw")
        self._index.set_ef(self.ef_search)
        self._item_ids = np.load(f"{path}.ids.npy")
