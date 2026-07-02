"""Last.fm TSV ingestion tests using small fixtures in the exact real formats."""

from src.data.lastfm import normalize_1k, normalize_360k


def test_normalize_360k(tmp_path):
    # user_sha1 \t artist_mbid \t artist_name \t plays  (no header)
    tsv = tmp_path / "lastfm360k.tsv"
    tsv.write_text(
        "user_000001\tmbid-a\tRadiohead\t120\n"
        "user_000001\tmbid-b\tPortishead\t45\n"
        "user_000002\t\tAphex Twin\t9\n"
        "user_000002\tmbid-c\t\t7\n",  # missing artist -> dropped
        encoding="utf-8",
    )
    df = normalize_360k(tsv)
    assert df.columns == ["user_id", "item_id", "timestamp", "play_count"]
    assert df.height == 3  # last row dropped (null artist)
    row = df.filter(df["item_id"] == "Radiohead").row(0, named=True)
    assert row["play_count"] == 120 and row["timestamp"] == 0


def test_normalize_1k_artist_and_track(tmp_path):
    # user \t ISO-ts \t artist_mbid \t artist \t track_mbid \t track  (no header)
    tsv = tmp_path / "lastfm1k.tsv"
    tsv.write_text(
        "user_000001\t2009-05-04T23:08:57Z\tmbid-a\tDeadmau5\ttr-1\tStrobe\n"
        "user_000001\t2009-05-04T23:15:00Z\tmbid-a\tDeadmau5\ttr-2\tGhosts n Stuff\n",
        encoding="utf-8",
    )
    artist_df = normalize_1k(tsv, granularity="artist")
    assert artist_df["item_id"].to_list() == ["Deadmau5", "Deadmau5"]
    assert artist_df["timestamp"].min() > 0  # ISO parsed to unix seconds

    track_df = normalize_1k(tsv, granularity="track")
    assert "Deadmau5||Strobe" in track_df["item_id"].to_list()
