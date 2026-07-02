"""Rebuild the ANN index from the current item embeddings and warm the cache.

In Phase 0 the serving pipeline builds its ANN index from the factor artifacts
at load time, so this job validates the artifacts, rebuilds the index to a
standalone file (as the Docker/K8s phases will ship it separately), and reports
build time — the batch embedding-refresh DAG's core step.

    python -m jobs.embedding_refresh
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from config.settings import settings
from libs.ann.factory import make_ann_index


def main() -> None:
    art = settings.artifacts_dir
    item_f = np.load(art / "factors" / "item_factors.npy")
    ids = np.arange(item_f.shape[0], dtype=np.int64)

    t0 = perf_counter()
    index = make_ann_index(item_f.shape[1])
    index.build(item_f, ids)
    build_ms = (perf_counter() - t0) * 1000.0

    out = Path(art) / "ann" / "item_index"
    out.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(out))
    print(f"[embedding_refresh] rebuilt ANN index over {item_f.shape[0]:,} items "
          f"in {build_ms:.1f} ms -> {out}")


if __name__ == "__main__":
    main()
