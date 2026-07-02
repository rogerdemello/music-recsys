"""Ranking metrics for top-K recommendation.

All functions operate on a single user's ranked list of *item indices* plus the
set of that user's relevant (held-out) items, then are averaged across users by
:func:`evaluate_rankings`. Definitions follow the standard implicit-feedback
conventions and are unit-tested against hand-computed cases in tests/eval.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for it in ranked[:k] if it in relevant)
    return hits / len(relevant)


def precision_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for it in ranked[:k] if it in relevant)
    return hits / k


def average_precision_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, it in enumerate(ranked[:k], start=1):
        if it in relevant:
            hits += 1
            score += hits / i
    return score / min(len(relevant), k)


def ndcg_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / np.log2(i + 1) for i, it in enumerate(ranked[:k], start=1) if it in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    return 1.0 if any(it in relevant for it in ranked[:k]) else 0.0


_METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "map": average_precision_at_k,
    "ndcg": ndcg_at_k,
    "hitrate": hit_rate_at_k,
}


def evaluate_rankings(
    rankings: dict[int, Sequence[int]],
    relevants: dict[int, set[int]],
    ks: Iterable[int] = (10, 20, 50),
    n_items: int | None = None,
    bootstrap: int = 0,
    seed: int = 42,
) -> dict[str, float]:
    """Average metrics across users.

    ``rankings``  : user_idx -> ranked list of item indices
    ``relevants`` : user_idx -> set of held-out relevant item indices
    Returns a flat dict, e.g. ``{"recall@10": ..., "ndcg@10": ..., "coverage@10": ...}``.
    If ``bootstrap>0``, also returns ``<metric>@k_ci_low/_ci_high`` (95% CI).
    """
    ks = list(ks)
    users = [u for u in rankings if relevants.get(u)]
    out: dict[str, float] = {}
    if not users:
        return out

    # Per-user metric values, kept for optional bootstrap CIs.
    per_user: dict[str, np.ndarray] = {}
    for name, fn in _METRICS.items():
        for k in ks:
            vals = np.fromiter(
                (fn(rankings[u], relevants[u], k) for u in users),
                dtype=np.float64,
                count=len(users),
            )
            key = f"{name}@{k}"
            out[key] = float(vals.mean())
            per_user[key] = vals

    # Catalog coverage + mean recommendation popularity (diversity signals).
    for k in ks:
        recommended: set[int] = set()
        for u in users:
            recommended.update(rankings[u][:k])
        if n_items:
            out[f"coverage@{k}"] = len(recommended) / n_items

    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        n = len(users)
        for key, vals in per_user.items():
            samples = np.array(
                [vals[rng.integers(0, n, n)].mean() for _ in range(bootstrap)]
            )
            out[f"{key}_ci_low"] = float(np.quantile(samples, 0.025))
            out[f"{key}_ci_high"] = float(np.quantile(samples, 0.975))

    return out
