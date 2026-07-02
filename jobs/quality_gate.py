"""Model-quality CI gate.

Loads the trained serving artifacts, evaluates on the held-out test split, and
exits non-zero if Recall@10 / NDCG@10 fall below the configured floor. Wired
into GitHub Actions so a model regression blocks the merge.

    python -m jobs.quality_gate --min-recall10 0.05 --min-ndcg10 0.05
"""

from __future__ import annotations

import argparse
import sys

import polars as pl

from config.settings import settings
from src.eval.evaluate import evaluate_model
from src.serving.recommend import load_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail CI on model-quality regression.")
    parser.add_argument("--min-recall10", type=float, default=0.05)
    parser.add_argument("--min-ndcg10", type=float, default=0.05)
    parser.add_argument("--eval-users", type=int, default=400)
    args = parser.parse_args()

    pipeline = load_pipeline(settings.artifacts_dir)
    proc = settings.data_dir / "processed"
    test = pl.read_parquet(proc / "test.parquet")
    train = pl.read_parquet(proc / "train.parquet")

    metrics = evaluate_model(
        pipeline, test, train, pipeline.encoders, ks=(10,), bootstrap=0, max_users=args.eval_users
    )
    recall10 = metrics.get("recall@10", 0.0)
    ndcg10 = metrics.get("ndcg@10", 0.0)
    print(f"[quality_gate] recall@10={recall10:.4f} (min {args.min_recall10}) "
          f"ndcg@10={ndcg10:.4f} (min {args.min_ndcg10})")

    ok = recall10 >= args.min_recall10 and ndcg10 >= args.min_ndcg10
    if not ok:
        print("[quality_gate] FAILED: metrics below floor")
        return 1
    print("[quality_gate] PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
