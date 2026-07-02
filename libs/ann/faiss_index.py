"""faiss-cpu ANN backends.

* ``FaissFlatIndex``  — exact inner-product search (IndexFlatIP). The MVP index
  and the ground-truth ceiling for measuring approximate recall.
* ``FaissHNSWIndex``  — approximate HNSW (IndexHNSWFlat). The "scale" showcase.

An external ``item_ids`` array maps faiss row positions back to encoder item
indices, so the caller never sees faiss's internal numbering.
"""

from __future__ import annotations

import numpy as np

from libs.ann.base import l2_normalize


class _FaissBase:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._index = None
        self._item_ids: np.ndarray | None = None

    def _new_index(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def build(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = l2_normalize(vectors)
        self._index = self._new_index()
        self._index.add(vectors)
        self._item_ids = np.asarray(ids, dtype=np.int64)

    def add(self, vector: np.ndarray, item_id: int) -> None:
        vec = l2_normalize(vector).reshape(1, -1)
        self._index.add(vec)
        self._item_ids = np.append(self._item_ids, np.int64(item_id))

    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        vec = l2_normalize(vector).reshape(1, -1)
        k = min(k, self._index.ntotal)
        scores, rows = self._index.search(vec, k)
        return self._item_ids[rows[0]], scores[0]

    def save(self, path: str) -> None:
        import faiss

        faiss.write_index(self._index, f"{path}.faiss")
        np.save(f"{path}.ids.npy", self._item_ids)

    def load(self, path: str) -> None:
        import faiss

        self._index = faiss.read_index(f"{path}.faiss")
        self._item_ids = np.load(f"{path}.ids.npy")
        self.dim = self._index.d


class FaissFlatIndex(_FaissBase):
    def _new_index(self):
        import faiss

        return faiss.IndexFlatIP(self.dim)


class FaissHNSWIndex(_FaissBase):
    def __init__(self, dim: int, m: int = 32, ef_construction: int = 200, ef_search: int = 64):
        super().__init__(dim)
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def _new_index(self):
        import faiss

        idx = faiss.IndexHNSWFlat(self.dim, self.m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = self.ef_construction
        idx.hnsw.efSearch = self.ef_search
        return idx
