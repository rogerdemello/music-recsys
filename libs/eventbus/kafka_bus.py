"""Kafka event bus (Phase 2). Same interface as the file bus; confluent-kafka is
imported lazily so the package only needs installing when this backend is used.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from libs.recsys_core.schemas import Event


class KafkaEventBus:  # pragma: no cover - exercised only in the Docker phase
    def __init__(self, bootstrap: str, group_prefix: str = "recsys"):
        from confluent_kafka import Consumer, Producer

        self.bootstrap = bootstrap
        self.group_prefix = group_prefix
        self._producer = Producer({"bootstrap.servers": bootstrap})
        self._Consumer = Consumer

    def publish(self, topic: str, event: Event) -> None:
        self._producer.produce(topic, key=event.user_id, value=json.dumps(event.model_dump()))
        self._producer.poll(0)

    def subscribe(self, topic: str, group: str = "default") -> Iterator[Event]:
        consumer = self._Consumer(
            {
                "bootstrap.servers": self.bootstrap,
                "group.id": f"{self.group_prefix}.{group}",
                "auto.offset.reset": "earliest",
            }
        )
        consumer.subscribe([topic])
        try:
            while True:
                msg = consumer.poll(1.0)
                if msg is None or msg.error():
                    continue
                yield Event(**json.loads(msg.value()))
        finally:
            consumer.close()
