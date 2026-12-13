"""Celery application for the video anonymization worker (queue='video', NF-15 process isolation)."""

from __future__ import annotations

from celery import Celery

from shared.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "reporterswatch.video",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
    include=["video_worker.tasks"],
)

celery_app.conf.update(
    task_default_queue="video",
    task_routes={
        "video.*": {"queue": "video"},
    },
    # NF-15: isolate every task in a fresh worker child process so OOM/GPU/FFmpeg faults
    # cannot contaminate subsequent jobs.
    worker_max_tasks_per_child=1,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # NF-08: 4K 30-min processing budget is 120 min (7200 s).
    task_soft_time_limit=7200,
    task_time_limit=7500,
)
