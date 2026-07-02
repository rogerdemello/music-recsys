"""Prefect flows (Phase 0 orchestration, Windows-native).

Each task shells out to the same orchestrator-agnostic ``jobs/*`` entrypoints
that Airflow will wrap in Phase 2, so there is no logic to rewrite when we
switch orchestrators.

    python -m orchestration.prefect.flows retrain
    python -m orchestration.prefect.flows nightly
"""

from __future__ import annotations

import subprocess
import sys

try:
    from prefect import flow, task
except Exception:  # pragma: no cover - prefect optional for import
    def task(fn=None, **_):  # type: ignore
        return fn if fn else (lambda f: f)

    def flow(fn=None, **_):  # type: ignore
        return fn if fn else (lambda f: f)


def _run(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", module, *args], check=True)


@task
def build_data() -> None:
    _run("src.data.synthetic", "--config", "configs/data.yaml")
    _run("src.data.build", "--config", "configs/data.yaml")


@task
def retrain(with_ranker: bool = True) -> None:
    args = ["--config", "configs/two_tower.yaml"]
    if with_ranker:
        args.append("--ranker")
    _run("jobs.retrain", *args)


@task
def embedding_refresh() -> None:
    _run("jobs.embedding_refresh")


@task
def candidate_precompute() -> None:
    _run("jobs.candidate_precompute")


@task
def materialize_features() -> None:
    _run("jobs.materialize_features")


@task
def drift() -> None:
    _run("jobs.drift_report")


@flow(name="retrain-pipeline")
def retrain_pipeline() -> None:
    retrain(with_ranker=True)
    embedding_refresh()
    candidate_precompute()


@flow(name="nightly")
def nightly() -> None:
    build_data()
    retrain(with_ranker=True)
    embedding_refresh()
    materialize_features()
    candidate_precompute()
    drift()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "retrain"
    {"retrain": retrain_pipeline, "nightly": nightly}.get(which, retrain_pipeline)()
