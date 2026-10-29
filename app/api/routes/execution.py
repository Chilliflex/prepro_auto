"""
Execution / snapshot / audit routes.

POST /datasets/{job_id}/stages/{stage_name}/execute
    Apply the resolved decisions for a stage; produce a new snapshot.

GET /datasets/{job_id}/snapshots
    List all dataset snapshots (version history).

GET /datasets/{job_id}/snapshots/{version}/preview
    Preview a specific snapshot's data.

GET /datasets/{job_id}/transformations
    The audit log: every transformation applied to the dataset.
"""

import io

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.models.snapshot import PipelineSnapshot, TransformationLog
from app.schemas.execution import (
    StageExecuteResponse, SnapshotOut, TransformationLogOut,
)
from app.services.storage import storage
from app.services.execution_service import execute_stage

log = get_logger(__name__)
router = APIRouter(tags=["execution"])


@router.post(
    "/datasets/{job_id}/stages/{stage_name}/execute",
    response_model=StageExecuteResponse,
)
def execute_stage_endpoint(
    job_id: str, stage_name: str, db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        result = execute_stage(job_id, stage_name, db)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return StageExecuteResponse(job_id=job_id, stage_name=stage_name, **result)


@router.get("/datasets/{job_id}/snapshots", response_model=list[SnapshotOut])
def list_snapshots(job_id: str, db: Session = Depends(get_db)):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    snaps = db.scalars(
        select(PipelineSnapshot)
        .where(PipelineSnapshot.job_id == job_id)
        .order_by(PipelineSnapshot.version)
    ).all()
    return list(snaps)


@router.get("/datasets/{job_id}/snapshots/{version}/preview")
def preview_snapshot(
    job_id: str, version: int, rows: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    snap = db.scalars(
        select(PipelineSnapshot).where(
            PipelineSnapshot.job_id == job_id,
            PipelineSnapshot.version == version,
        )
    ).first()
    if snap is None:
        raise HTTPException(
            status_code=404,
            detail=f"Snapshot v{version} not found for job {job_id}.",
        )
    data = storage.load_bytes(snap.storage_key)
    df = pd.read_parquet(io.BytesIO(data))
    head = df.head(rows)
    preview = [
        {col: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
         for col, v in row.items()}
        for _, row in head.iterrows()
    ]
    return {
        "job_id": job_id,
        "version": version,
        "stage_name": snap.stage_name,
        "row_count": snap.row_count,
        "column_count": snap.column_count,
        "columns": list(df.columns),
        "preview": preview,
    }


@router.get(
    "/datasets/{job_id}/transformations",
    response_model=list[TransformationLogOut],
)
def list_transformations(job_id: str, db: Session = Depends(get_db)):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    logs = db.scalars(
        select(TransformationLog)
        .where(TransformationLog.job_id == job_id)
        .order_by(TransformationLog.created_at)
    ).all()
    return list(logs)
