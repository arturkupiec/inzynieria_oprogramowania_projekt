"""Celery application configuration for ReportersWatch audio worker (queue='audio', NF-15)."""

from __future__ import annotations

from celery import Celery

from shared.config import get_settings

settings = get_settings()

celery_app = Celery(
    "reporterswatch_audio",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["audio_worker.tasks"],
)

celery_app.conf.update(
    task_default_queue="audio",
    task_routes={
        "audio.*": {"queue": "audio"},
    },
    # NF-15 process isolation: 1 task per child worker process prevents memory/state leakage
    worker_max_tasks_per_child=1,
    worker_concurrency=2,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_soft_time_limit=3300,
    task_time_limit=3600,
    timezone="UTC",
    enable_utc=True,
)
