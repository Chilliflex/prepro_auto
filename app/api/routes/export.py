"""
Export routes.

GET /datasets/{job_id}/export/data?format=csv|parquet
    Download the cleaned dataset (latest snapshot).

GET /datasets/{job_id}/export/audit
    Download the audit report (PDF, or text if reportlab is unavailable).

GET /datasets/{job_id}/export/pipeline
    Download a runnable Python script reproducing the preprocessing.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.services.export_service import (
    export_clean_data, export_audit_pdf, export_pipeline_code,
)

log = get_logger(__name__)
router = APIRouter(tags=["export"])


def _job_or_404(job_id: str, db: Session) -> PipelineJob:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return job


def _download(data: bytes, filename: str, media_type: str) -> Response:
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/datasets/{job_id}/export/data")
def export_data(
    job_id: str,
    format: str = Query("csv", pattern="^(csv|parquet)$"),
    db: Session = Depends(get_db),
):
    job = _job_or_404(job_id, db)
    data, filename, media = export_clean_data(job, db, fmt=format)
    log.info(f"Exported clean data for {job_id[:8]} as {format}")
    return _download(data, filename, media)


@router.get("/datasets/{job_id}/export/audit")
def export_audit(job_id: str, db: Session = Depends(get_db)):
    job = _job_or_404(job_id, db)
    data, filename, media = export_audit_pdf(job, db)
    log.info(f"Exported audit report for {job_id[:8]} ({media})")
    return _download(data, filename, media)


@router.get("/datasets/{job_id}/export/pipeline")
def export_pipeline(job_id: str, db: Session = Depends(get_db)):
    job = _job_or_404(job_id, db)
    data, filename, media = export_pipeline_code(job, db)
    log.info(f"Exported pipeline code for {job_id[:8]}")
    return _download(data, filename, media)
