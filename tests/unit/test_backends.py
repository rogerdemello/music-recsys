"""Protocol-backend tests — the swappable pieces that make phasing a config flip.
All run with zero external services (in-memory cache, file event bus)."""

import numpy as np

from libs.ann.faiss_index import FaissFlatIndex, FaissHNSWIndex
from libs.cache.memory import MemoryCache
from libs.eventbus.file_bus import FileEventBus
from libs.recsys_core.schemas import Event


def test_memory_cache_ttl_and_stats():
    c = MemoryCache(default_ttl=100)
    assert c.get("x") is None
    c.set("x", b"v")
    assert c.get("x") == b"v"
    c.set("y", b"w", ttl=0)  # already expired
    assert c.get("y") is None
    st = c.stats()
    assert st["hits"] >= 1 and st["backend"] == "memory"


def test_file_event_bus_roundtrip_and_offsets(tmp_path):
    bus = FileEventBus(tmp_path)
    for i in range(3):
        bus.publish("events.raw", Event(user_id=f"u{i}", item_id="i1"))
    first = list(bus.subscribe("events.raw", group="g1"))
    assert len(first) == 3
    # Offset committed -> a second drain yields nothing until new events arrive.
    assert list(bus.subscribe("events.raw", group="g1")) == []
    bus.publish("events.raw", Event(user_id="u9", item_id="i2"))
    assert len(list(bus.subscribe("events.raw", group="g1"))) == 1


def test_faiss_flat_exact_and_hnsw_agree_on_small_catalog():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(200, 16)).astype(np.float32)
    ids = np.arange(200, dtype=np.int64)
    flat = FaissFlatIndex(16)
    flat.build(vecs, ids)
    hnsw = FaissHNSWIndex(16)
    hnsw.build(vecs, ids)
    q = vecs[5]
    f_ids, _ = flat.query(q, 10)
    h_ids, _ = hnsw.query(q, 10)
    # exact top-1 must be the query item itself
    assert f_ids[0] == 5
    # strong overlap between approximate and exact on a tiny catalog
    assert len(set(f_ids.tolist()) & set(h_ids.tolist())) >= 8
