"""MLflow tracking + model-registry helpers.

Phase 0 uses a local SQLite tracking store (required for the registry) with a
local artifact dir. Promotion uses MLflow 3 **aliases** (champion/challenger)
rather than the deprecated stages, so serving loads ``models:/<name>@champion``
and the A/B simulator can point a traffic slice at ``@challenger``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from config.settings import settings


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return mlflow


@contextlib.contextmanager
def start_run(experiment: str, run_name: str | None = None) -> Iterator[Any]:
    mlflow = _mlflow()
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        yield run


def log_params(params: dict) -> None:
    _mlflow().log_params({k: v for k, v in params.items() if v is not None})


def _sanitize(name: str) -> str:
    # MLflow metric names allow only alphanumerics, _-./ and spaces.
    return name.replace("@", "_at_")


def log_metrics(metrics: dict, step: int | None = None) -> None:
    mlflow = _mlflow()
    clean = {_sanitize(k): float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    mlflow.log_metrics(clean, step=step)


def log_artifacts(local_dir: str) -> None:
    _mlflow().log_artifacts(local_dir)


def register_and_alias(model_name: str, run_id: str, artifact_path: str, alias: str) -> str:
    """Register a logged model as a new version and point ``alias`` at it."""
    mlflow = _mlflow()
    client = mlflow.tracking.MlflowClient()
    with contextlib.suppress(Exception):
        client.create_registered_model(model_name)
    src = f"runs:/{run_id}/{artifact_path}"
    mv = client.create_model_version(name=model_name, source=src, run_id=run_id)
    client.set_registered_model_alias(model_name, alias, mv.version)
    return mv.version


def promote(model_name: str, from_alias: str = "challenger", to_alias: str = "champion") -> None:
    """Move ``to_alias`` to whatever version ``from_alias`` currently points at."""
    mlflow = _mlflow()
    client = mlflow.tracking.MlflowClient()
    mv = client.get_model_version_by_alias(model_name, from_alias)
    client.set_registered_model_alias(model_name, to_alias, mv.version)
