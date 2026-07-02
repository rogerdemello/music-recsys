"""LightGBM LambdaMART ranking stage over *retrieved* candidates.

Critically, the ranker is trained on the candidates that retrieval actually
returns (not random items), so it learns to fix retrieval's ordering mistakes.
Positives = items the user really interacted with (graded by play-count);
negatives = retrieved-but-not-interacted items.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models.ranker.features import FEATURE_NAMES, FeatureContext


@dataclass
class RankerTrainingData:
    X: np.ndarray
    y: np.ndarray
    group: list[int]


def build_training_data(
    retriever,
    train_pos: dict[int, set[int]],
    ctx: FeatureContext,
    retrieval_k: int = 200,
    max_users: int | None = None,
) -> RankerTrainingData:
    """Assemble grouped (per-user) training rows from retrieved candidates."""
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    groups: list[int] = []

    users = list(train_pos.keys())
    if max_users:
        users = users[:max_users]

    for u in users:
        item_ids, scores = retriever.retrieve(u, retrieval_k)
        if len(item_ids) == 0:
            continue
        pos = train_pos.get(u, set())
        # Graded relevance: 2 if strongly relevant, 1 if relevant, else 0.
        labels = np.array([2 if int(i) in pos else 0 for i in item_ids], dtype=np.int32)
        if labels.sum() == 0:
            continue  # no positives retrieved -> nothing to learn for this group
        feats = ctx.build(u, item_ids, scores)
        X_parts.append(feats)
        y_parts.append(labels)
        groups.append(len(item_ids))

    if not X_parts:
        return RankerTrainingData(np.empty((0, len(FEATURE_NAMES))), np.empty(0), [])
    return RankerTrainingData(np.vstack(X_parts), np.concatenate(y_parts), groups)


def train_ranker(
    data: RankerTrainingData,
    val: RankerTrainingData | None = None,
    n_estimators: int = 400,
    learning_rate: float = 0.05,
    num_leaves: int = 63,
    truncation_level: int = 10,
    early_stopping_rounds: int = 30,
    seed: int = 42,
):
    import lightgbm as lgb

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        lambdarank_truncation_level=truncation_level,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    fit_kwargs = {"group": data.group}
    if val is not None and len(val.group) > 0:
        fit_kwargs["eval_set"] = [(val.X, val.y)]
        fit_kwargs["eval_group"] = [val.group]
        fit_kwargs["eval_at"] = [10]
        fit_kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
    model.fit(data.X, data.y, **fit_kwargs)
    return model


def save_ranker(model, path: str | Path) -> None:
    """Persist a LightGBM ranker. Accepts either an ``LGBMRanker`` or a raw
    ``Booster`` so callers can pass whichever they hold."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster = getattr(model, "booster_", model)
    booster.save_model(str(path))
