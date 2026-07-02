"""Airflow DAGs (Phase 2) wrapping the same orchestrator-agnostic ``jobs/*``
entrypoints that Prefect wraps in Phase 0 — no business logic is duplicated.

Airflow imports are guarded so this file is importable (and testable) even when
Airflow isn't installed (it only is inside the Docker/K8s phase).
"""

from __future__ import annotations

# Job entrypoints as module invocations, so each task is `python -m <module>`.
RETRAIN = "jobs.retrain --config configs/two_tower.yaml --ranker"
EMBEDDING_REFRESH = "jobs.embedding_refresh"
CANDIDATE_PRECOMPUTE = "jobs.candidate_precompute"
MATERIALIZE = "jobs.materialize_features"
DRIFT = "jobs.drift_report"
ONLINE_UPDATE = "jobs.online_update --max-events 50000"

try:
    import pendulum
    from airflow import DAG
    from airflow.operators.bash import BashOperator

    _HAVE_AIRFLOW = True
except Exception:  # pragma: no cover - Airflow only present in Docker phase
    _HAVE_AIRFLOW = False


def _bash(dag, task_id: str, module_cmd: str):
    return BashOperator(task_id=task_id, bash_command=f"python -m {module_cmd}", dag=dag)


if _HAVE_AIRFLOW:
    _default_args = {"retries": 1}
    _start = pendulum.datetime(2026, 1, 1, tz="UTC")

    # Nightly full retrain -> refresh index -> precompute candidates.
    with DAG(
        "recsys_retrain",
        schedule="0 3 * * *",
        start_date=_start,
        catchup=False,
        default_args=_default_args,
        tags=["recsys"],
    ) as retrain_dag:
        t_retrain = _bash(retrain_dag, "retrain", RETRAIN)
        t_refresh = _bash(retrain_dag, "embedding_refresh", EMBEDDING_REFRESH)
        t_precompute = _bash(retrain_dag, "candidate_precompute", CANDIDATE_PRECOMPUTE)
        t_retrain >> t_refresh >> t_precompute

    # Hourly candidate precompute + feature materialization (keeps cache hot).
    with DAG(
        "recsys_hourly",
        schedule="0 * * * *",
        start_date=_start,
        catchup=False,
        tags=["recsys"],
    ) as hourly_dag:
        _bash(hourly_dag, "materialize_features", MATERIALIZE) >> _bash(
            hourly_dag, "candidate_precompute", CANDIDATE_PRECOMPUTE
        )

    # Daily drift report.
    with DAG(
        "recsys_drift",
        schedule="0 6 * * *",
        start_date=_start,
        catchup=False,
        tags=["recsys"],
    ) as drift_dag:
        _bash(drift_dag, "drift_report", DRIFT)
