"""Sink consumer: events.raw -> interactions table (batched inserts).

The durable log of everything that happened, used for offline replay, retraining
data and A/B analysis.
"""

from __future__ import annotations

import argparse

from libs.eventbus.factory import make_event_bus
from libs.store.db import log_interactions


def run(follow: bool = False, batch_size: int = 500, max_events: int | None = None) -> int:
    bus = make_event_bus()
    buf: list[dict] = []
    written = 0
    for ev in bus.subscribe("events.raw", group="sink", follow=follow):
        buf.append(
            {"user_id": ev.user_id, "item_id": ev.item_id,
             "event_type": ev.event_type, "timestamp": ev.timestamp}
        )
        if len(buf) >= batch_size:
            written += log_interactions(buf)
            buf.clear()
        if max_events and written + len(buf) >= max_events:
            break
    if buf:
        written += log_interactions(buf)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Persist events to the interactions table.")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()
    n = run(follow=args.follow, max_events=args.max_events)
    print(f"[sink] wrote {n:,} interactions")


if __name__ == "__main__":
    main()
