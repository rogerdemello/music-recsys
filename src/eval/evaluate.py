"""Model-agnostic offline evaluation harness.

Any object exposing ``recommend(user_idx, k, exclude) -> list[int]`` (ALS, BPR,
two-tower+ANN, or the full two-stage pipeline) can be scored on a held-out
split with a single call. Results are logged to MLflow by the calling job.
"""

from __future__ import annotations

from typing import Protocol

import polars as pl

from src.data.encoders import Encoders
from src.eval.metrics import evaluate_rankings


class Recommender(Protocol):
    def recommend(self, user_idx: int, k: int, exclude: set[int] | None = None) -> list[int]:
        """Return top-k item *indices* for a user index."""
        ...


def _relevance_by_user(df: pl.DataFrame, encoders: Encoders) -> dict[int, set[int]]:
    """user_idx -> set of relevant item_idx from a (test) split."""
    u = encoders.user.transform(df["user_id"].to_list())
    i = encoders.item.transform(df["item_id"].to_list())
    rel: dict[int, set[int]] = {}
    for uu, ii in zip(u.tolist(), i.tolist(), strict=True):
        if uu > 0 and ii > 0:
            rel.setdefault(uu, set()).add(ii)
    return rel


def evaluate_model(
    model: Recommender,
    test_df: pl.DataFrame,
    train_df: pl.DataFrame,
    encoders: Encoders,
    ks=(10, 20, 50),
    bootstrap: int = 200,
    max_users: int | None = None,
) -> dict[str, float]:
    """Score ``model`` on ``test_df``. Train positives are excluded from recs."""
    relevants = _relevance_by_user(test_df, encoders)
    train_pos = _relevance_by_user(train_df, encoders)

    users = list(relevants.keys())
    if max_users is not None:
        users = users[:max_users]

    top_k = max(ks)
    rankings: dict[int, list[int]] = {}
    for u in users:
        rankings[u] = model.recommend(u, top_k, exclude=train_pos.get(u, set()))

    return evaluate_rankings(
        rankings,
        {u: relevants[u] for u in users},
        ks=ks,
        n_items=encoders.item.size,
        bootstrap=bootstrap,
    )


def format_comparison(results: dict[str, dict[str, float]], ks=(10, 20, 50)) -> str:
    """Pretty-print a model-comparison table (rows=models, cols=metrics)."""
    metrics = [f"{m}@{k}" for m in ("recall", "ndcg", "map") for k in ks]
    header = f"{'model':<20}" + "".join(f"{m:>14}" for m in metrics)
    lines = [header, "-" * len(header)]
    for model_name, res in results.items():
        row = f"{model_name:<20}"
        for m in metrics:
            row += f"{res.get(m, float('nan')):>14.4f}"
        lines.append(row)
    return "\n".join(lines)
