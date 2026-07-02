"""Build an ANNIndex from the configured backend."""

from __future__ import annotations

from config.settings import AnnBackend, settings
from libs.ann.base import ANNIndex


def make_ann_index(dim: int, backend: AnnBackend | None = None) -> ANNIndex:
    backend = backend or settings.ann_backend
    if backend is AnnBackend.faiss_flat:
        from libs.ann.faiss_index import FaissFlatIndex

        return FaissFlatIndex(dim)
    if backend is AnnBackend.faiss_hnsw:
        from libs.ann.faiss_index import FaissHNSWIndex

        return FaissHNSWIndex(dim)
    if backend is AnnBackend.hnswlib:
        from libs.ann.hnswlib_index import HnswlibIndex

        return HnswlibIndex(dim)
    raise ValueError(f"unknown ANN backend: {backend}")


def ann_recall(approx: ANNIndex, exact: ANNIndex, queries, k: int = 20) -> float:
    """Mean overlap@k between an approximate index and the exact ground truth."""
    total = 0.0
    for q in queries:
        a_ids, _ = approx.query(q, k)
        e_ids, _ = exact.query(q, k)
        total += len(set(a_ids.tolist()) & set(e_ids.tolist())) / max(len(e_ids), 1)
    return total / max(len(queries), 1)
