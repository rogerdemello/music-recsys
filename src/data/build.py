"""Build the processed dataset: raw interactions -> clean -> split -> encode -> matrix.

Writes everything the models need into ``data/processed/``:
  * train.parquet / val.parquet / test.parquet   (canonical interaction rows)
  * encoders.json                                (fit on TRAIN only)
  * train_matrix.npz                             (CSR confidence matrix)

Run after ``src.data.synthetic`` (or with ``dataset: lastfm_*`` in the config).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import scipy.sparse as sp

from config.loader import load_yaml
from config.settings import settings
from src.data.clean import clean_interactions, k_core_filter
from src.data.download import ensure_dataset
from src.data.encoders import Encoders, IdEncoder
from src.data.matrix import build_interaction_matrix
from src.data.splits import make_split, restrict_to_known


def _load_raw(dataset: str, raw_dir: Path) -> pl.DataFrame:
    """Load the canonical interaction rows for a dataset.

    Synthetic prefers the timestamped ``events`` table so the temporal split is
    exercised (clean+dedup collapses it to one row per (user,item) keeping the
    most-recent timestamp). Falls back to the aggregate table if events are
    absent. Real datasets would load their normalized Parquet here.
    """
    if dataset == "synthetic":
        events = raw_dir / "events.parquet"
        if events.exists():
            return pl.read_parquet(events)
        return pl.read_parquet(raw_dir / "interactions_agg.parquet")
    path = raw_dir / f"{dataset}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    # Fallback: synthetic output should exist.
    return pl.read_parquet(raw_dir / "interactions_agg.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed dataset + encoders + matrix.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    settings.ensure_dirs()
    raw_dir = settings.data_dir / "raw"
    proc_dir = settings.data_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    granularity = cfg.get("item_granularity", "artist")
    dataset = ensure_dataset(cfg["dataset"], raw_dir, granularity)
    df = _load_raw(dataset, raw_dir)
    print(f"[build] loaded {df.height:,} raw interactions ({dataset})")

    # Clean + k-core.
    cc = cfg["clean"]
    df = clean_interactions(df, cc["min_play_count"], cc["play_count_clip_quantile"])
    df = k_core_filter(df, cc["k_core"])
    print(
        f"[build] after clean+{cc['k_core']}-core: {df.height:,} rows, "
        f"{df['user_id'].n_unique():,} users, {df['item_id'].n_unique():,} items"
    )

    # Split (temporal needs timestamps; synthetic agg has none -> random_holdout).
    sc = cfg["split"]
    mode = sc["mode"]
    if mode == "temporal" and df["timestamp"].max() == 0:
        print("[build] no timestamps in aggregate table -> using random_holdout")
        mode = "random_holdout"
    split = make_split(df, mode, sc["test_fraction"], sc["val_fraction"])
    split = restrict_to_known(split)
    print(f"[build] split: {json.dumps(split.summary())}")

    # Encoders fit on TRAIN ONLY (the no-leakage contract).
    encoders = Encoders(
        user=IdEncoder("user").fit(split.train["user_id"].to_list()),
        item=IdEncoder("item").fit(split.train["item_id"].to_list()),
    )
    encoders.save(proc_dir / "encoders.json")
    print(f"[build] encoders: users={encoders.user.n_known:,} items={encoders.item.n_known:,}")

    # Confidence matrix from TRAIN.
    mat = build_interaction_matrix(split.train, encoders, cfg["matrix"]["confidence_alpha"])
    sp.save_npz(proc_dir / "train_matrix.npz", mat)
    print(f"[build] train matrix: {mat.shape} nnz={mat.nnz:,}")

    # Persist splits.
    split.train.write_parquet(proc_dir / "train.parquet")
    split.val.write_parquet(proc_dir / "val.parquet")
    split.test.write_parquet(proc_dir / "test.parquet")
    print(f"[build] wrote splits -> {proc_dir}")


if __name__ == "__main__":
    main()
