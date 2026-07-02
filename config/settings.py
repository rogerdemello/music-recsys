"""Central configuration — the single source of truth for backend selection.

The whole "Python-native now, Docker/K8s later" phasing hinges on this module.
Every stateful dependency (cache, event bus, store, model registry) reads its
backend choice from here, so moving between phases is a config change rather
than a rewrite.

Values are read from environment variables (prefix ``RECSYS_``) or a local
``.env`` file, falling back to laptop-friendly, zero-dependency defaults.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (config/settings.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[1]


class BackendMode(str, Enum):
    """High-level deployment phase. Flips the default for every backend below."""

    local = "local"    # Phase 0/1: in-memory / SQLite / file, optional local Redis
    docker = "docker"  # Phase 2: Redis, Postgres, Kafka via docker-compose
    k8s = "k8s"        # Phase 3: same networked backends, in-cluster


class CacheBackend(str, Enum):
    memory = "memory"
    redis = "redis"


class EventBackend(str, Enum):
    file = "file"      # append-only JSONL topics + per-consumer offsets
    queue = "queue"    # in-process queue.Queue (single-process demo)
    kafka = "kafka"    # confluent-kafka (Docker phase)


class StoreBackend(str, Enum):
    sqlite = "sqlite"
    postgres = "postgres"


class AnnBackend(str, Enum):
    faiss_flat = "faiss_flat"  # exact IndexFlatIP — the correctness ceiling
    faiss_hnsw = "faiss_hnsw"  # approximate IndexHNSWFlat
    hnswlib = "hnswlib"        # hnswlib adapter


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RECSYS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- deployment phase -------------------------------------------------
    backend_mode: BackendMode = BackendMode.local

    # --- backend selection (None => derived from backend_mode) ------------
    cache_backend: CacheBackend | None = None
    event_backend: EventBackend | None = None
    store_backend: StoreBackend | None = None
    ann_backend: AnnBackend = AnnBackend.faiss_flat

    # --- connection strings (only used by the networked backends) ---------
    redis_url: str = "redis://localhost:6379/0"
    postgres_url: str = "postgresql+psycopg://recsys:recsys@localhost:5432/recsys"
    kafka_bootstrap: str = "localhost:9092"
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    )

    # --- filesystem locations --------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    artifacts_dir: Path = REPO_ROOT / "artifacts"
    topics_dir: Path = REPO_ROOT / "streaming" / "_topics"
    sqlite_path: Path = REPO_ROOT / "data" / "recsys.sqlite"

    # --- modeling defaults ------------------------------------------------
    item_granularity: str = "artist"  # "artist" (dense, default) | "track"
    default_k: int = 20
    retrieval_k: int = 200            # candidates fetched before ranking
    embedding_dim: int = 64
    random_seed: int = 42

    # --- serving ----------------------------------------------------------
    cache_ttl_seconds: int = 300
    onnx_intra_op_threads: int = 1

    # --- derived backend resolution --------------------------------------
    def resolved_cache(self) -> CacheBackend:
        if self.cache_backend is not None:
            return self.cache_backend
        return CacheBackend.memory if self.backend_mode is BackendMode.local else CacheBackend.redis

    def resolved_event(self) -> EventBackend:
        if self.event_backend is not None:
            return self.event_backend
        return EventBackend.file if self.backend_mode is BackendMode.local else EventBackend.kafka

    def resolved_store(self) -> StoreBackend:
        if self.store_backend is not None:
            return self.store_backend
        return StoreBackend.sqlite if self.backend_mode is BackendMode.local else StoreBackend.postgres

    def store_url(self) -> str:
        if self.resolved_store() is StoreBackend.sqlite:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{self.sqlite_path.as_posix()}"
        return self.postgres_url

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.artifacts_dir, self.topics_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so the whole process shares one resolved config."""
    return Settings()


settings = get_settings()
