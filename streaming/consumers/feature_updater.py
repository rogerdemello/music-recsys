"""Feature-updater consumer: events.raw -> rolling user features -> online store.

Maintains a small recent-item window and running play counts per user and
writes them to the feature store (cache) so the ranker can read fresh user
features at serving time. This is the real-time feature-freshness story.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque

from libs.eventbus.factory import make_event_bus
from libs.featurestore.store import FeatureStore

WINDOW = 20


def run(follow: bool = False, max_events: int | None = None) -> int:
    bus = make_event_bus()
    fs = FeatureStore()
    recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=WINDOW))
    plays: dict[str, int] = defaultdict(int)

    processed = 0
    for ev in bus.subscribe("events.raw", group="feature_updater", follow=follow):
        recent[ev.user_id].append(ev.item_id)
        plays[ev.user_id] += 1
        fs.write_online(
            "user",
            ev.user_id,
            {
                "play_count_total": plays[ev.user_id],
                "recent_items": list(recent[ev.user_id]),
                "distinct_items": len(set(recent[ev.user_id])),
            },
            ttl=300,
        )
        processed += 1
        if max_events and processed >= max_events:
            break
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume events and update user features.")
    parser.add_argument("--follow", action="store_true", help="tail the topic continuously")
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()
    n = run(follow=args.follow, max_events=args.max_events)
    print(f"[feature_updater] processed {n:,} events")


if __name__ == "__main__":
    main()
