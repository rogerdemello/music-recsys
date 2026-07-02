"""Shared helpers for jobs: load processed data, build feature stats, save the
portable serving artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from config.settings import settings
from models.ranker.features import FeatureContext
from src.data.encoders import Encoders


class ProcessedData:
    def __init__(self, proc_dir: Path):
        self.encoders = Encoders.load(proc_dir / "encoders.json")
        self.matrix: sp.csr_matrix = sp.load_npz(proc_dir / "train_matrix.npz").tocsr()
        self.train = pl.read_parquet(proc_dir / "train.parquet")
        self.val = pl.read_parquet(proc_dir / "val.parquet")
        self.test = pl.read_parquet(proc_dir / "test.parquet")

    @classmethod
    def load(cls) -> ProcessedData:
        return cls(settings.data_dir / "processed")


def feature_context(matrix: sp.csr_matrix) -> FeatureContext:
    item_pop = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    user_activity = np.asarray((matrix > 0).sum(axis=1)).ravel().astype(np.float64)
    return FeatureContext(item_pop=item_pop, user_activity=user_activity)


def positives_by_user(df: pl.DataFrame, encoders: Encoders) -> dict[int, set[int]]:
    u = encoders.user.transform(df["user_id"].to_list())
    i = encoders.item.transform(df["item_id"].to_list())
    out: dict[int, set[int]] = {}
    for uu, ii in zip(u.tolist(), i.tolist(), strict=True):
        if uu > 0 and ii > 0:
            out.setdefault(uu, set()).add(ii)
    return out


def save_serving_artifacts(
    art_dir: Path,
    model_version: str,
    encoders: Encoders,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    seen: dict[int, set[int]],
    ctx: FeatureContext,
    ranker=None,
) -> None:
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "factors").mkdir(exist_ok=True)
    np.save(art_dir / "factors" / "user_factors.npy", user_factors.astype(np.float32))
    np.save(art_dir / "factors" / "item_factors.npy", item_factors.astype(np.float32))
    encoders.save(art_dir / "encoders.json")
    np.savez(art_dir / "feature_ctx.npz", item_pop=ctx.item_pop, user_activity=ctx.user_activity)
    (art_dir / "seen.json").write_text(
        json.dumps({str(u): list(v) for u, v in seen.items()})
    )
    if ranker is not None:
        from models.ranker.train import save_ranker

        save_ranker(ranker, art_dir / "ranker" / "model.txt")
    manifest = {
        "model_version": model_version,
        "retriever": "factor",
        "has_ranker": ranker is not None,
        "embedding_dim": int(item_factors.shape[1]),
    }
    (art_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
