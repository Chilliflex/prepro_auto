"""
Celery application.

Celery runs preprocessing work asynchronously so the API stays responsive.
The broker and result backend are both Redis.

Run a worker (after Redis is up):
    celery -A app.workers.celery_app worker --loglevel=info --pool=solo

Note: --pool=solo is required on Windows (Celery's default prefork pool
does not work on Windows). On Linux/Docker you can drop --pool=solo.
"""

from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "prepro_auto",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # Auto-discover tasks defined in app.workers.tasks
    imports=("app.workers.tasks",),
)
