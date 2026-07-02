"""Online-update job: drain recent events and refresh the co-visitation model.

Reads the ``events.raw`` topic, updates the co-visitation counter, and persists
it to ``artifacts/covisitation.json`` where serving can pick it up as a
real-time fallback / cold-start recommender between full retrains.

    python -m jobs.online_update [--max-events 20000]
"""

from __future__ import annotations

import argparse

from config.settings import settings
from libs.eventbus.factory import make_event_bus
from src.online.incremental import CoVisitationCounter


def main() -> None:
    parser = argparse.ArgumentParser(description="Update co-visitation model from the event stream.")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()

    settings.ensure_dirs()
    path = settings.artifacts_dir / "covisitation.json"
    counter = CoVisitationCounter.load(path) if path.exists() else CoVisitationCounter(args.window)

    bus = make_event_bus()
    n = 0
    for ev in bus.subscribe("events.raw", group="online_update"):
        counter.update(ev.user_id, ev.item_id)
        n += 1
        if args.max_events and n >= args.max_events:
            break

    counter.save(path)
    print(f"[online_update] processed {n:,} events; co-visitation items={len(counter.counts):,} -> {path}")


if __name__ == "__main__":
    main()
