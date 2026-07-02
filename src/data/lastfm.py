"""Normalize the real Last.fm datasets to the canonical interaction schema.

Last.fm-360K  (`usersha1-artmbid-artname-plays.tsv`, no header):
    user_sha1 \t artist_mbid \t artist_name \t plays
Last.fm-1K   (`userid-timestamp-artid-artname-traid-traname.tsv`, no header):
    user \t timestamp(ISO8601) \t artist_mbid \t artist_name \t track_mbid \t track_name

Both are mapped to: user_id, item_id, timestamp(unix s), play_count. ``item_id``
is the artist name (granularity=artist) or ``artist||track`` (granularity=track).
Parsing uses Polars' streaming CSV reader so the multi-GB 360K file fits in RAM.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import polars as pl


def normalize_360k(tsv_path: str | Path, granularity: str = "artist") -> pl.DataFrame:
    lf = pl.scan_csv(
        tsv_path,
        separator="\t",
        has_header=False,
        new_columns=["user_id", "artist_mbid", "artist_name", "play_count"],
        schema_overrides={"play_count": pl.Int64},
        ignore_errors=True,
    )
    # 360K is artist-level only; a track granularity request still maps to artist.
    lf = lf.filter(pl.col("artist_name").is_not_null() & (pl.col("play_count") > 0))
    lf = lf.select(
        pl.col("user_id"),
        pl.col("artist_name").alias("item_id"),
        pl.lit(0).cast(pl.Int64).alias("timestamp"),
        pl.col("play_count").cast(pl.Int32),
    )
    return lf.collect(streaming=True)


def normalize_1k(tsv_path: str | Path, granularity: str = "artist") -> pl.DataFrame:
    lf = pl.scan_csv(
        tsv_path,
        separator="\t",
        has_header=False,
        new_columns=["user_id", "ts", "artist_mbid", "artist_name", "track_mbid", "track_name"],
        ignore_errors=True,
    )
    lf = lf.filter(pl.col("artist_name").is_not_null())
    item = (
        pl.col("artist_name")
        if granularity == "artist"
        else pl.concat_str([pl.col("artist_name"), pl.col("track_name")], separator="||")
    )
    lf = lf.with_columns(
        item.alias("item_id"),
        # Last.fm-1K stamps are "YYYY-MM-DDThh:mm:ssZ"; unparseable -> null (dropped).
        pl.col("ts")
        .str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ", strict=False, time_zone="UTC")
        .dt.epoch(time_unit="s")
        .alias("timestamp"),
    )
    lf = lf.filter(pl.col("timestamp").is_not_null()).select(
        pl.col("user_id"),
        pl.col("item_id"),
        pl.col("timestamp").cast(pl.Int64),
        pl.lit(1).cast(pl.Int32).alias("play_count"),
    )
    return lf.collect(streaming=True)


def _find_tsv(root: Path) -> Path | None:
    candidates = sorted(root.rglob("*.tsv"))
    return candidates[0] if candidates else None


def extract_and_normalize(
    tar_path: str | Path, dataset: str, granularity: str, out_path: str | Path
) -> Path | None:
    """Extract a Last.fm tar.gz, normalize the TSV, write canonical Parquet."""
    tar_path = Path(tar_path)
    extract_dir = tar_path.with_suffix("").with_suffix("")  # strip .tar.gz
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_dir)  # noqa: S202 (trusted dataset mirror)

    tsv = _find_tsv(extract_dir)
    if tsv is None:
        return None
    df = normalize_360k(tsv, granularity) if dataset == "lastfm_360k" else normalize_1k(tsv, granularity)
    out_path = Path(out_path)
    df.write_parquet(out_path)
    return out_path
