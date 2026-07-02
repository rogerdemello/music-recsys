"""Encoder + split correctness, including the no-leakage guards."""

import polars as pl

from src.data.clean import k_core_filter
from src.data.encoders import Encoders, IdEncoder
from src.data.splits import make_split, restrict_to_known


def test_encoder_reserves_unk_and_roundtrips():
    enc = IdEncoder("item").fit(["b", "a", "c"])
    assert enc.idx_to_id[0] == "<UNK>"
    assert enc.n_known == 3
    # deterministic sorted assignment: a=1, b=2, c=3
    assert enc.transform(["a", "c", "zzz"]).tolist() == [1, 3, 0]  # unknown -> 0
    assert enc.inverse_transform([1, 3, 0]) == ["a", "c", "<UNK>"]


def test_encoder_save_load(tmp_path):
    e = Encoders(user=IdEncoder("user").fit(["u1", "u2"]), item=IdEncoder("item").fit(["i1"]))
    p = tmp_path / "enc.json"
    e.save(p)
    loaded = Encoders.load(p)
    assert loaded.user.transform(["u2"]).tolist() == e.user.transform(["u2"]).tolist()


def _df(rows):
    return pl.DataFrame(
        rows, schema=["user_id", "item_id", "timestamp", "play_count"], orient="row"
    )


def test_k_core_removes_sparse_entities():
    rows = [("u1", "i1", 1, 1), ("u1", "i2", 2, 1), ("u2", "i1", 3, 1), ("u3", "i9", 4, 1)]
    out = k_core_filter(_df(rows), k=2)
    # u3/i9 have only 1 interaction -> dropped
    assert "u3" not in out["user_id"].to_list()
    assert "i9" not in out["item_id"].to_list()


def test_temporal_split_orders_by_time():
    rows = [(f"u{i%3}", f"i{i%4}", i, 1) for i in range(100)]
    split = make_split(_df(rows), "temporal", test_fraction=0.2, val_fraction=0.1)
    assert split.train["timestamp"].max() <= split.test["timestamp"].min()


def test_restrict_to_known_prevents_cold_leakage():
    train = _df([("u1", "i1", 1, 1), ("u1", "i2", 2, 1)])
    test = _df([("u1", "i1", 3, 1), ("u9", "i9", 4, 1)])  # u9/i9 unseen in train
    from src.data.splits import Split

    restricted = restrict_to_known(Split(train, test.clear(), test))
    users = restricted.test["user_id"].to_list()
    items = restricted.test["item_id"].to_list()
    assert "u9" not in users and "i9" not in items
