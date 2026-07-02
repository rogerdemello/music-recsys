"""Retrain entrypoint (orchestrator-agnostic).

Trains a retrieval model (ALS / BPR / two-tower) + an optional LightGBM ranker,
evaluates on the held-out test split, saves the portable serving artifacts, and
logs everything to MLflow. Wrapped by Prefect (Phase 0) and Airflow (Phase 2).

    python -m jobs.retrain --config configs/als.yaml [--ranker]
"""

from __future__ import annotations

import argparse

import torch

from config.loader import load_yaml
from config.settings import settings
from jobs._common import (
    ProcessedData,
    feature_context,
    positives_by_user,
    save_serving_artifacts,
)
from src.eval.evaluate import evaluate_model


def _train_retriever(model_kind: str, cfg: dict, data: ProcessedData):
    """Return (user_factors, item_factors, retriever_for_ranker, version_tag)."""
    if model_kind in ("als", "bpr"):
        from models.mf.als import train_als, train_bpr

        if model_kind == "als":
            m = train_als(
                data.matrix, cfg["factors"], cfg["regularization"],
                cfg["iterations"], cfg["alpha"], cfg["seed"],
            )
        else:
            m = train_bpr(data.matrix, cfg["factors"], cfg["regularization"],
                          cfg["iterations"], cfg["seed"])
        return m.user_factors, m.item_factors, m, model_kind

    if model_kind == "two_tower":
        from models.two_tower.train import train_two_tower

        model = train_two_tower(
            data.matrix,
            embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
            dropout=cfg["dropout"], lr=cfg["lr"], batch_size=cfg["batch_size"],
            epochs=cfg["epochs"], logq_correction=cfg["logq_correction"],
            seed=cfg["seed"], log_every=5,
        )
        n_users, n_items = data.matrix.shape
        with torch.no_grad():
            user_f = model.user_tower(torch.arange(n_users, dtype=torch.long)).cpu().numpy()
            item_f = model.all_item_embeddings(n_items).cpu().numpy()
        return user_f, item_f, None, "two_tower"

    raise ValueError(f"unknown model: {model_kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain a retrieval model (+ optional ranker).")
    parser.add_argument("--config", default="configs/als.yaml")
    parser.add_argument("--ranker", action="store_true", help="also train a LightGBM ranker")
    parser.add_argument("--eval-users", type=int, default=1000, help="cap users for faster eval")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    settings.ensure_dirs()
    data = ProcessedData.load()
    ks = cfg.get("eval_ks", [10, 20, 50])
    model_kind = cfg["model"]

    print(f"[retrain] training {model_kind} on {data.matrix.shape} ...")
    user_f, item_f, mf_model, tag = _train_retriever(model_kind, cfg, data)

    from src.serving.recommend import FactorRetriever, RecommendPipeline

    retriever = FactorRetriever(user_f, item_f)
    ctx = feature_context(data.matrix)
    train_pos = positives_by_user(data.train, data.encoders)

    ranker = None
    if args.ranker:
        print("[retrain] training LightGBM ranker over retrieved candidates ...")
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
        else:
            print("[retrain] WARNING: no ranker training rows; skipping ranker")

    # Build the pipeline used for evaluation (mirrors serving).
    pipeline = RecommendPipeline(
        encoders=data.encoders, retriever=retriever, model_version=f"{tag}-v1",
        ranker=ranker, feature_ctx=ctx if ranker is not None else None,
        seen=train_pos,
    )

    print("[retrain] evaluating on test split ...")
    metrics = evaluate_model(
        pipeline, data.test, data.train, data.encoders, ks=ks,
        bootstrap=100, max_users=args.eval_users,
    )
    for k in ks:
        print(f"  recall@{k}={metrics.get(f'recall@{k}', float('nan')):.4f}  "
              f"ndcg@{k}={metrics.get(f'ndcg@{k}', float('nan')):.4f}  "
              f"map@{k}={metrics.get(f'map@{k}', float('nan')):.4f}")

    # Save artifacts.
    art_dir = settings.artifacts_dir
    save_serving_artifacts(
        art_dir, f"{tag}-v1", data.encoders, user_f, item_f, train_pos, ctx, ranker=ranker,
    )
    print(f"[retrain] artifacts -> {art_dir}")

    # Log to MLflow (best-effort; never block training on tracking).
    try:
        from libs.registry.mlflow_registry import log_metrics, log_params, start_run

        with start_run(experiment="retrieval", run_name=f"{tag}"):
            log_params({**cfg, "ranker": args.ranker})
            log_metrics(metrics)
        print("[retrain] logged run to MLflow")
    except Exception as e:  # noqa: BLE001
        print(f"[retrain] MLflow logging skipped: {e}")


if __name__ == "__main__":
    main()
