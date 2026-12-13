"""Celery application and Beat schedule for ReportersWatch backend."""

from __future__ import annotations

from celery import Celery

from shared.config import get_settings

settings = get_settings()

celery_app = Celery(
    "reporterswatch_backend",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_default_queue="backend",
    task_routes={
        "video.*": {"queue": "video"},
        "audio.*": {"queue": "audio"},
        "backend.*": {"queue": "backend"},
    },
    beat_schedule={
        "retention-sweep-every-5s": {
            "task": "backend.run_retention_sweep",
            "schedule": 5.0,
            "options": {"queue": "backend"},
        }
    },
)
