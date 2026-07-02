"""Explainable recommendations.

Two complementary explanations:

* **"Because you listened to X"** — attribute a recommended item to the user's
  most-similar previously-played items via item-embedding cosine similarity
  (the same embeddings the ANN index uses).
* **Ranker feature attribution** — SHAP values over the LightGBM ranker showing
  which features pushed an item up or down (SHAP imported lazily; optional dep).
"""

from __future__ import annotations

import numpy as np

from models.ranker.features import FEATURE_NAMES


def because_you_listened(
    item_norm: np.ndarray,
    rec_item_idx: int,
    user_history_idx: list[int],
    top_n: int = 3,
) -> list[tuple[int, float]]:
    """Return the user's history items most similar to the recommended item."""
    if not user_history_idx:
        return []
    rec_vec = item_norm[rec_item_idx]
    hist = np.array(user_history_idx, dtype=np.int64)
    sims = item_norm[hist] @ rec_vec
    order = np.argsort(-sims)[:top_n]
    return [(int(hist[j]), float(sims[j])) for j in order]


def ranker_shap(booster, features: np.ndarray, top_n: int = 5) -> list[list[tuple[str, float]]]:
    """Per-candidate SHAP feature attributions for the ranker.

    Falls back to LightGBM's built-in SHAP (``pred_contrib=True``) so no extra
    dependency is required; the last column is the base value and is dropped.
    """
    contribs = booster.predict(features, pred_contrib=True)
    contribs = np.asarray(contribs)
    out = []
    for row in contribs:
        pairs = list(zip(FEATURE_NAMES, row[:-1].tolist(), strict=True))
        pairs.sort(key=lambda kv: -abs(kv[1]))
        out.append(pairs[:top_n])
    return out
