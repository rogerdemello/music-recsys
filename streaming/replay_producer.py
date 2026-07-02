"""Replay the timestamped listening history as a live event stream.

Reads the events table (synthetic or Last.fm-1K) in timestamp order and
publishes to the ``events.raw`` topic, time-warping the real inter-event gaps
by ``--speed`` (e.g. 3600 => one simulated hour per second) so features and
metrics visibly move in a demo. Targets whichever EventBus backend is
configured (file now, Kafka later) — the code is identical.

    python -m streaming.replay_producer --speed 3600 --max-events 5000
"""

from __future__ import annotations

import argparse
import time

import polars as pl

from config.settings import settings
from libs.eventbus.factory import make_event_bus
from libs.recsys_core.schemas import Event


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay listening history as a stream.")
    parser.add_argument("--events", default=None, help="Parquet events file (default: data/raw/events.parquet)")
    parser.add_argument("--speed", type=float, default=3600.0, help="time-warp factor")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--max-sleep", type=float, default=0.5, help="cap per-event sleep (s)")
    args = parser.parse_args()

    path = args.events or (settings.data_dir / "raw" / "events.parquet")
    df = pl.read_parquet(path).sort("timestamp")
    if args.max_events:
        df = df.head(args.max_events)

    bus = make_event_bus()
    prev_ts = None
    published = 0
    print(f"[replay] streaming {df.height:,} events at speed={args.speed} -> events.raw")
    for row in df.iter_rows(named=True):
        ts = int(row["timestamp"])
        if prev_ts is not None and args.speed > 0:
            delay = min((ts - prev_ts) / args.speed, args.max_sleep)
            if delay > 0:
                time.sleep(delay)
        prev_ts = ts
        bus.publish("events.raw", Event(user_id=row["user_id"], item_id=row["item_id"],
                                        event_type="play", timestamp=ts))
        published += 1
        if published % 1000 == 0:
            print(f"[replay] published {published:,}")
    print(f"[replay] done: {published:,} events")


if __name__ == "__main__":
    main()
