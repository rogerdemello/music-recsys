"""Drift report: compare the training item-popularity distribution against the
recently streamed events (from the interactions table or the events topic).

    python -m jobs.drift_report
"""

from __future__ import annotations

import numpy as np
import polars as pl

from config.settings import settings
from jobs._common import ProcessedData
from src.monitoring.drift import drift_report


def _recent_item_plays(encoders) -> np.ndarray | None:
    """Per-item play counts from the streamed interactions table, if present."""
    try:
        from sqlalchemy import func, select

        from libs.store.db import get_session
        from libs.store.models import Interaction

        with get_session() as s:
            rows = s.execute(
                select(Interaction.item_id, func.count()).group_by(Interaction.item_id)
            ).all()
        if not rows:
            return None
        counts = np.zeros(encoders.item.size, dtype=np.float64)
        for item_id, c in rows:
            idx = int(encoders.item.transform([item_id])[0])
            if idx > 0:
                counts[idx] = c
        return counts
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    data = ProcessedData.load()
    ref_pop = np.asarray(data.matrix.sum(axis=0)).ravel()

    cur = _recent_item_plays(data.encoders)
    if cur is None:
        # Fall back to the raw events file so the report always runs.
        events = settings.data_dir / "raw" / "events.parquet"
        if events.exists():
            df = pl.read_parquet(events).group_by("item_id").len()
            cur = np.zeros(data.encoders.item.size)
            for item_id, c in zip(df["item_id"].to_list(), df["len"].to_list(), strict=True):
                idx = int(data.encoders.item.transform([item_id])[0])
                if idx > 0:
                    cur[idx] = c
        else:
            print("[drift] no recent data to compare against")
            return

    report = drift_report({"item_popularity": ref_pop}, {"item_popularity": cur})
    print("[drift] report:")
    for feature, m in report.items():
        flag = "  ALERT" if m["alert"] else ""
        print(f"  {feature}: PSI={m['psi']:.4f} KS={m['ks']:.4f}{flag}")


if __name__ == "__main__":
    main()
