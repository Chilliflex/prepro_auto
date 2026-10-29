"""
Celery tasks.

profile_dataset(job_id):
    Background-worker entry point. Delegates the actual work to
    run_profiling_sync so the profiling logic lives in exactly one place
    (app/services/profiling_service.py).

Because Celery runs in a separate process from the API, this task creates its
own database session via SessionLocal (it cannot use the FastAPI request
dependency get_db).
"""

from app.core.logging import get_logger
from app.workers.celery_app import celery_app
from app.db.session import SessionLocal
from app.services.file_reader import FileReadError
from app.services.profiling_service import run_profiling_sync

log = get_logger(__name__)


@celery_app.task(name="ping")
def ping() -> str:
    """Trivial task to confirm the worker is alive and reachable."""
    log.info("ping task executed")
    return "pong"


@celery_app.task(name="profile_dataset")
def profile_dataset(job_id: str) -> dict:
    """Profile an uploaded dataset in the background."""
    db = SessionLocal()
    try:
        try:
            job = run_profiling_sync(job_id, db)
        except FileReadError as e:
            return {"status": "failed", "detail": str(e)}
        except ValueError as e:
            return {"status": "error", "detail": str(e)}
        return {
            "status": "profiled",
            "quality_score": job.quality_score,
            "row_count": job.row_count,
            "column_count": job.column_count,
        }
    finally:
        db.close()
