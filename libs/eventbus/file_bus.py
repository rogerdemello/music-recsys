"""File-based event bus (Phase 0).

Each topic is an append-only JSONL file; each (topic, consumer-group) tracks a
byte offset in a sidecar file. This reproduces Kafka's log + offset model
closely enough to be a genuine teaching artifact and lets the producer and
consumers run as separate processes on Windows with no broker.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

from libs.recsys_core.schemas import Event


class FileEventBus:
    def __init__(self, topics_dir: str | Path):
        self.dir = Path(topics_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _topic_path(self, topic: str) -> Path:
        return self.dir / f"{topic}.jsonl"

    def _offset_path(self, topic: str, group: str) -> Path:
        return self.dir / f".{topic}.{group}.offset"

    def publish(self, topic: str, event: Event) -> None:
        line = json.dumps(event.model_dump()) + "\n"
        with self._topic_path(topic).open("a", encoding="utf-8") as f:
            f.write(line)

    def _read_offset(self, topic: str, group: str) -> int:
        p = self._offset_path(topic, group)
        if p.exists():
            return int(p.read_text().strip() or "0")
        return 0

    def _write_offset(self, topic: str, group: str, offset: int) -> None:
        self._offset_path(topic, group).write_text(str(offset))

    def subscribe(
        self, topic: str, group: str = "default", follow: bool = False, poll_interval: float = 0.5
    ) -> Iterator[Event]:
        """Yield unread events, committing the offset after each.

        With ``follow=True`` it tails the topic for new events (like a Kafka
        consumer); otherwise it drains what's currently there and returns.
        """
        path = self._topic_path(topic)
        path.touch(exist_ok=True)
        while True:
            offset = self._read_offset(topic, group)
            # Binary mode + readline() so tell() stays usable (iterating a text
            # file with `for line in f` disables tell()). Offsets are byte
            # positions, mirroring Kafka's log offsets.
            with path.open("rb") as f:
                f.seek(offset)
                while True:
                    raw = f.readline()
                    if not raw:
                        break
                    text = raw.decode("utf-8").strip()
                    pos = f.tell()
                    if text:
                        yield Event(**json.loads(text))
                    self._write_offset(topic, group, pos)
            if not follow:
                return
            time.sleep(poll_interval)
