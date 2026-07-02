"""Offline model comparison — the headline results table.

Trains the full suite (popularity, ALS, BPR, two-tower retrieval, and the
two-stage two-tower + LightGBM ranker) on the processed data and prints a
Recall/NDCG/MAP@K comparison so the two-stage lift over retrieval-only is
visible. Also reports ANN recall-vs-exact for the two-tower embeddings.

    python -m jobs.offline_eval [--eval-users 800]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from config.loader import load_yaml
from config.settings import settings
from jobs._common import ProcessedData, feature_context, positives_by_user
from src.eval.evaluate import evaluate_model, format_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all models on the test split.")
    parser.add_argument("--eval-users", type=int, default=800)
    parser.add_argument("--fast", action="store_true", help="fewer epochs/iters for a quick pass")
    args = parser.parse_args()

    settings.ensure_dirs()
    data = ProcessedData.load()
    ks = (10, 20, 50)
    ctx = feature_context(data.matrix)
    train_pos = positives_by_user(data.train, data.encoders)

    from models.mf.als import train_als, train_bpr
    from models.mf.popularity import PopularityRecommender
    from models.two_tower.train import train_two_tower
    from src.serving.recommend import FactorRetriever, RecommendPipeline

    results: dict[str, dict] = {}

    def _eval(name, model):
        results[name] = evaluate_model(
            model, data.test, data.train, data.encoders, ks=ks,
            bootstrap=0, max_users=args.eval_users,
        )
        print(f"  [{name}] done")

    # 1. Popularity baseline.
    print("[eval] popularity ...")
    _eval("popularity", PopularityRecommender.from_matrix(data.matrix))

    # 2. ALS.
    print("[eval] ALS ...")
    acfg = load_yaml("configs/als.yaml")
    iters = 8 if args.fast else acfg["iterations"]
    als = train_als(data.matrix, acfg["factors"], acfg["regularization"], iters, acfg["alpha"], acfg["seed"])
    _eval("als", als)

    # 3. BPR.
    print("[eval] BPR ...")
    bpr = train_bpr(data.matrix, acfg["factors"], 0.01, 50 if args.fast else 100, acfg["seed"])
    _eval("bpr", bpr)

    # 4. Two-tower retrieval.
    print("[eval] two-tower ...")
    tcfg = load_yaml("configs/two_tower.yaml")
    epochs = 5 if args.fast else tcfg["epochs"]
    tt = train_two_tower(
        data.matrix, embedding_dim=tcfg["embedding_dim"], hidden_dim=tcfg["hidden_dim"],
        dropout=tcfg["dropout"], lr=tcfg["lr"], batch_size=tcfg["batch_size"],
        epochs=epochs, logq_correction=tcfg["logq_correction"], seed=tcfg["seed"], log_every=5,
    )
    n_users, n_items = data.matrix.shape
    with torch.no_grad():
        user_f = tt.user_tower(torch.arange(n_users, dtype=torch.long)).cpu().numpy()
        item_f = tt.all_item_embeddings(n_items).cpu().numpy()
    retriever = FactorRetriever(user_f, item_f)
    tt_pipeline = RecommendPipeline(data.encoders, retriever, "two_tower", seen=train_pos)
    _eval("two_tower", tt_pipeline)

    # 5. Two-stage: two-tower retrieval + LightGBM ranker.
    print("[eval] two-stage (two-tower + ranker) ...")
    from models.ranker.train import build_training_data, train_ranker

    rcfg = load_yaml("configs/ranker.yaml")
    tr = build_training_data(retriever, train_pos, ctx, rcfg["retrieval_k"], max_users=1500)
    val_pos = positives_by_user(data.val, data.encoders)
    vd = build_training_data(retriever, val_pos, ctx, rcfg["retrieval_k"], max_users=400)
    if tr.X.shape[0] > 0:
        ranker = train_ranker(
            tr, vd, rcfg["n_estimators"], rcfg["learning_rate"], rcfg["num_leaves"],
            rcfg["lambdarank_truncation_level"], rcfg["early_stopping_rounds"], rcfg["seed"],
        ).booster_
        two_stage = RecommendPipeline(
            data.encoders, retriever, "two_stage", ranker=ranker, feature_ctx=ctx, seen=train_pos,
        )
        _eval("two_stage", two_stage)

    # ANN recall vs exact ground truth (measured on a sample of users).
    print("[eval] ANN recall-vs-exact (HNSW vs Flat) ...")
    try:
        from libs.ann.factory import ann_recall
        from libs.ann.faiss_index import FaissHNSWIndex

        ids = np.arange(item_f.shape[0], dtype=np.int64)
        hnsw = FaissHNSWIndex(item_f.shape[1])
        hnsw.build(item_f, ids)
        sample = [retriever.user_vector(u) for u in list(train_pos)[:200]]
        rec = ann_recall(hnsw, retriever.ann, sample, k=20)
        print(f"  HNSW recall@20 vs exact IndexFlatIP: {rec:.4f}")
    except Exception as e:  # noqa: BLE001
        print(f"  ANN recall check skipped: {e}")

    print("\n" + "=" * 100)
    print("MODEL COMPARISON (test split)")
    print("=" * 100)
    print(format_comparison(results, ks=ks))
    print("=" * 100)


if __name__ == "__main__":
    main()
