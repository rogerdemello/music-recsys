"""Closed-loop A/B simulation.

Compares two ranking variants on simulated traffic:
  * variant A (champion)   = retrieval-only ordering
  * variant B (challenger) = full two-stage ordering (with the LightGBM ranker)

For each simulated request we assign a sticky variant, produce its ranked list,
draw engagement from the click model (using held-out relevance as ground
truth), accumulate per-variant CTR, and run a significance test. Feedback is
also written to the ab_feedback table.

    python -m abtest.run_simulation --requests 4000
"""

from __future__ import annotations

import argparse

import numpy as np

from abtest.assignment import ABAssigner
from abtest.engagement import EngagementModel
from abtest.evaluator import VariantStats, decide
from config.settings import settings
from jobs._common import positives_by_user
from src.serving.recommend import load_pipeline


def _retrieval_only(pipeline, user_idx, k, exclude):
    ids, scores = pipeline.retriever.retrieve(user_idx, pipeline.retrieval_k)
    keep = [(int(i), float(s)) for i, s in zip(ids, scores, strict=True)
            if i > 0 and int(i) not in exclude]
    keep.sort(key=lambda x: -x[1])
    return [i for i, _ in keep[:k]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a closed-loop A/B simulation.")
    parser.add_argument("--requests", type=int, default=4000)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--promote", action="store_true", help="promote challenger if it wins")
    args = parser.parse_args()

    import polars as pl

    pipeline = load_pipeline(settings.artifacts_dir)
    proc = settings.data_dir / "processed"
    test = pl.read_parquet(proc / "test.parquet")
    relevants = positives_by_user(test, pipeline.encoders)
    eval_users = [u for u in relevants if u < len(pipeline.retriever.user_factors)]

    assigner = ABAssigner.from_config()
    engagement = EngagementModel(relevants)
    rng = np.random.default_rng(settings.random_seed)

    stats = {"A": VariantStats("A", 0, 0), "B": VariantStats("B", 0, 0)}
    feedback_rows: list[dict] = []

    has_ranker = pipeline.ranker is not None
    for _ in range(args.requests):
        user_idx = int(rng.choice(eval_users))
        user_id = pipeline.encoders.user.idx_to_id[user_idx]
        variant = assigner.assign(user_id)
        exclude = pipeline.seen.get(user_idx, set())

        if variant == "B" and has_ranker:
            items = pipeline.recommend(user_idx, args.k, exclude=exclude)
        else:
            items = _retrieval_only(pipeline, user_idx, args.k, exclude)

        vs = stats[variant]
        for pos, item_idx in enumerate(items):
            vs.impressions += 1
            click = engagement.sample(user_idx, item_idx, pos)
            vs.clicks += click
            if click:
                feedback_rows.append({
                    "request_id": f"sim-{user_idx}-{pos}", "user_id": user_id,
                    "item_id": pipeline.encoders.item.idx_to_id[item_idx],
                    "variant": variant, "event_type": "play", "reward": 1.0, "meta": "",
                })

    result = decide(stats["A"], stats["B"])
    print("A/B simulation result:")
    for line, val in result.items():
        print(f"  {line}: {val}")

    # Persist simulated feedback (best-effort).
    try:
        from libs.store.db import record_feedback

        if feedback_rows:
            record_feedback(feedback_rows)
            print(f"  wrote {len(feedback_rows):,} feedback rows to ab_feedback")
    except Exception as e:  # noqa: BLE001
        print(f"  feedback persistence skipped: {e}")

    if args.promote and result["winner"] == "B":
        try:
            from libs.registry.mlflow_registry import promote

            promote("recommender_ranker")
            print("  challenger promoted to champion")
        except Exception as e:  # noqa: BLE001
            print(f"  promotion skipped: {e}")


if __name__ == "__main__":
    main()
