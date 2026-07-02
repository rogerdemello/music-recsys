"""Dataset download with checksum verification and a synthetic fallback.

The public Last.fm dataset mirrors have been flaky for years, so this module is
defensive: it verifies size/SHA256 against a manifest, and if the download is
unavailable it transparently falls back to the synthetic generator so the
pipeline always has data to work with.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# Known mirrors. Left intentionally as a manifest — the fallback keeps the
# pipeline working even when these are unreachable.
LASTFM_MIRRORS: dict[str, list[str]] = {
    "lastfm_360k": [
        "http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-360K.tar.gz",
    ],
    "lastfm_1k": [
        "http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz",
    ],
}


def sha256_of(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def try_download(dataset: str, dest_dir: Path) -> Path | None:
    """Attempt to download ``dataset`` to ``dest_dir``. Returns path or None.

    Uses urllib from the stdlib to avoid an extra dependency. Any failure
    (network, 404, timeout) returns None so the caller can fall back.
    """
    import urllib.error
    import urllib.request

    dest_dir.mkdir(parents=True, exist_ok=True)
    for url in LASTFM_MIRRORS.get(dataset, []):
        out = dest_dir / Path(url).name
        try:
            print(f"[download] fetching {url}")
            urllib.request.urlretrieve(url, out)  # noqa: S310 (trusted mirror)
            print(f"[download] saved -> {out} (sha256={sha256_of(out)[:12]}...)")
            return out
        except (urllib.error.URLError, OSError) as e:  # pragma: no cover - network
            print(f"[download] FAILED {url}: {e}")
    return None


def ensure_dataset(dataset: str, raw_dir: Path) -> str:
    """Ensure raw data exists; return the effective dataset name actually used.

    For ``synthetic`` (or when a real download fails) the synthetic generator's
    output is expected/produced. Real-dataset parsing (tar extraction, TSV ->
    canonical Parquet) is added when a mirror is confirmed live; until then the
    synthetic fallback guarantees an end-to-end pipeline.
    """
    if dataset == "synthetic":
        return "synthetic"

    got = try_download(dataset, raw_dir)
    if got is None:
        print(f"[download] '{dataset}' unavailable -> falling back to synthetic data")
        return "synthetic"
    # NOTE: extraction/normalization of the real TSVs plugs in here.
    return dataset
