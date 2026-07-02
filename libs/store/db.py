"""Engine/session factory + repository helpers over the store models.

The engine URL comes from ``settings.store_url()`` so the same code targets
SQLite (Phase 0, WAL enabled for concurrent read/write during streaming) or
Postgres (Phase 2).
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from config.settings import settings
from libs.store.models import ABFeedback, Base, ExperimentAssignment, Interaction, ServingLog

_engine = None
_Session: sessionmaker | None = None


def _init() -> None:
    global _engine, _Session
    if _engine is not None:
        return
    url = settings.store_url()
    _engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        @event.listens_for(_engine, "connect")
        def _wal(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()
    Base.metadata.create_all(_engine)
    _Session = sessionmaker(bind=_engine, future=True)


def get_session() -> Session:
    _init()
    assert _Session is not None
    return _Session()


def log_interactions(rows: Iterable[dict]) -> int:
    with get_session() as s:
        objs = [Interaction(**r) for r in rows]
        s.add_all(objs)
        s.commit()
        return len(objs)


def log_serving(rows: Iterable[dict]) -> int:
    with get_session() as s:
        objs = [ServingLog(**r) for r in rows]
        s.add_all(objs)
        s.commit()
        return len(objs)


def record_assignment(experiment_id: str, user_id: str, variant: str) -> None:
    with get_session() as s:
        s.add(ExperimentAssignment(experiment_id=experiment_id, user_id=user_id, variant=variant))
        s.commit()


def record_feedback(rows: Iterable[dict]) -> int:
    with get_session() as s:
        objs = [ABFeedback(**r) for r in rows]
        s.add_all(objs)
        s.commit()
        return len(objs)


def reset_all() -> None:
    """Drop and recreate all tables (test/demo convenience)."""
    _init()
    assert _engine is not None
    with _engine.begin() as conn:
        Base.metadata.drop_all(conn)
        Base.metadata.create_all(conn)
    # keep-alive no-op so linters don't flag the import
    _ = text
