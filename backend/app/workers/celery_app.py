"""Celery application: scheduled geospatial refresh, batch inference, notifications."""
from __future__ import annotations

from celery import Celery
from celery.schedules import crontab

from app.core.config import settings

celery_app = Celery(
    "dhenu",
    broker=str(settings.redis_url),
    backend=str(settings.redis_url),
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="Asia/Kolkata",
    enable_utc=True,
    task_acks_late=True,                 # redeliver if a worker dies mid-task
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,         # fair dispatch for long tasks
    task_time_limit=1800,
    task_soft_time_limit=1500,
    result_expires=3600,
    task_default_retry_delay=30,
    task_routes={
        "dhenu.ndvi.*": {"queue": "geo"},
        "dhenu.batch.*": {"queue": "batch"},
        "dhenu.notify.*": {"queue": "notify"},
    },
    beat_schedule={
        "refresh-ndvi-daily": {
            "task": "dhenu.ndvi.refresh_all",
            "schedule": crontab(hour=3, minute=17),   # off-peak, after Sentinel overpass
        },
        "refresh-weather-hourly": {
            "task": "dhenu.batch.refresh_weather",
            "schedule": crontab(minute="*/30"),
        },
        "weekly-model-eval": {
            "task": "dhenu.batch.run_eval",
            "schedule": crontab(day_of_week=1, hour=6, minute=0),
        },
    },
)
