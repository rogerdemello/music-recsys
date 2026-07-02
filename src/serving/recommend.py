"""The two-stage serving pipeline: retrieve -> (ANN) -> rank.

Loads portable file artifacts written by ``jobs/retrain`` and exposes a single
``recommend(user_id, k)`` used by both the FastAPI app and the offline eval
harness. Designed so the retriever is either factor-based (ALS/BPR) or
two-tower; a LightGBM ranker reranks the retrieved candidates when present.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config.settings import settings
from libs.ann.base import l2_normalize
from libs.ann.faiss_index import FaissFlatIndex
from models.ranker.features import FeatureContext
from src.data.encoders import Encoders


class FactorRetriever:
    """Retrieval from ALS/BPR factor matrices via an exact faiss inner-product
    index over L2-normalized item factors."""

    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray):
        self.user_factors = user_factors
        self.item_norm = l2_normalize(item_factors)
        self.ann = FaissFlatIndex(item_factors.shape[1])
        ids = np.arange(item_factors.shape[0], dtype=np.int64)
        self.ann.build(item_factors, ids)

    def user_vector(self, user_idx: int) -> np.ndarray:
        if user_idx >= len(self.user_factors):
            return np.zeros(self.user_factors.shape[1], dtype=np.float32)
        return self.user_factors[user_idx]

    def retrieve(self, user_idx: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.ann.query(self.user_vector(user_idx), k)


class Recommendation:
    __slots__ = ("item_idx", "score", "retrieval_rank", "rank_rank")

    def __init__(self, item_idx: int, score: float, retrieval_rank: int, rank_rank: int | None):
        self.item_idx = item_idx
        self.score = score
        self.retrieval_rank = retrieval_rank
        self.rank_rank = rank_rank


class RecommendPipeline:
    def __init__(
        self,
        encoders: Encoders,
        retriever: FactorRetriever,
        model_version: str,
        ranker=None,
        feature_ctx: FeatureContext | None = None,
        seen: dict[int, set[int]] | None = None,
        retrieval_k: int | None = None,
    ):
        self.encoders = encoders
        self.retriever = retriever
        self.model_version = model_version
        self.ranker = ranker
        self.feature_ctx = feature_ctx
        self.seen = seen or {}
        self.retrieval_k = retrieval_k or settings.retrieval_k

    # ---- Recommender protocol (index in, indices out) --------------------
    def recommend(self, user_idx: int, k: int, exclude: set[int] | None = None) -> list[int]:
        return [r.item_idx for r in self._recommend_detailed(user_idx, k, exclude)]

    def _recommend_detailed(
        self, user_idx: int, k: int, exclude: set[int] | None
    ) -> list[Recommendation]:
        exclude = exclude if exclude is not None else self.seen.get(user_idx, set())
        item_ids, scores = self.retriever.retrieve(user_idx, self.retrieval_k)

        keep = [(int(i), float(s), r) for r, (i, s) in enumerate(zip(item_ids, scores, strict=True))
                if i > 0 and int(i) not in exclude]
        if not keep:
            return []

        cand_ids = np.array([c[0] for c in keep], dtype=np.int64)
        cand_scores = np.array([c[1] for c in keep], dtype=np.float32)
        retr_ranks = {c[0]: c[2] for c in keep}

        if self.ranker is not None and self.feature_ctx is not None:
            feats = self.feature_ctx.build(user_idx, cand_ids, cand_scores)
            rank_scores = self.ranker.predict(feats)
            order = np.argsort(-rank_scores)
            out = [
                Recommendation(int(cand_ids[j]), float(rank_scores[j]), retr_ranks[int(cand_ids[j])], pos)
                for pos, j in enumerate(order[:k])
            ]
            return out

        order = np.argsort(-cand_scores)
        return [
            Recommendation(int(cand_ids[j]), float(cand_scores[j]), retr_ranks[int(cand_ids[j])], None)
            for j in order[:k]
        ]

    # ---- string-id facing API (used by FastAPI) --------------------------
    def recommend_for_user(self, user_id: str, k: int, exclude_seen: bool = True) -> list[dict]:
        u = int(self.encoders.user.transform([user_id])[0])
        if u == 0:  # cold user -> popularity handled by caller; return empty here
            return []
        exclude = self.seen.get(u, set()) if exclude_seen else set()
        recs = self._recommend_detailed(u, k, exclude)
        item_names = self.encoders.item.inverse_transform([r.item_idx for r in recs])
        return [
            {
                "item_id": name,
                "name": name,
                "score": r.score,
                "retrieval_rank": r.retrieval_rank,
                "rank_rank": r.rank_rank,
            }
            for name, r in zip(item_names, recs, strict=True)
        ]


def load_pipeline(artifacts_dir: str | Path | None = None) -> RecommendPipeline:
    art = Path(artifacts_dir) if artifacts_dir else settings.artifacts_dir
    manifest = json.loads((art / "manifest.json").read_text())
    encoders = Encoders.load(art / "encoders.json")

    factors_dir = art / "factors"
    user_f = np.load(factors_dir / "user_factors.npy")
    item_f = np.load(factors_dir / "item_factors.npy")
    retriever = FactorRetriever(user_f, item_f)

    ranker = None
    feature_ctx = None
    if manifest.get("has_ranker"):
        import lightgbm as lgb

        ranker = lgb.Booster(model_file=str(art / "ranker" / "model.txt"))
        fc = np.load(art / "feature_ctx.npz")
        feature_ctx = FeatureContext(item_pop=fc["item_pop"], user_activity=fc["user_activity"])

    seen = {}
    seen_path = art / "seen.json"
    if seen_path.exists():
        raw = json.loads(seen_path.read_text())
        seen = {int(u): set(v) for u, v in raw.items()}

    return RecommendPipeline(
        encoders=encoders,
        retriever=retriever,
        model_version=manifest["model_version"],
        ranker=ranker,
        feature_ctx=feature_ctx,
        seen=seen,
    )
