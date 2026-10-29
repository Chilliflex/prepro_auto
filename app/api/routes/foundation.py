"""
Zero-shot forecasting routes (TimesFM), time-series jobs.

GET    /foundation/timesfm/status                        installed? device? weights? licence
POST   /datasets/{job_id}/foundation/timesfm/check       readiness report (never loads the model)
POST   /datasets/{job_id}/foundation/timesfm/runs        start a run → 202 + run_id
GET    /datasets/{job_id}/foundation/timesfm/runs        runs for this job
GET    /datasets/{job_id}/foundation/timesfm/runs/{run_id}          status, progress, result
GET    /datasets/{job_id}/foundation/timesfm/runs/{run_id}/export   ?fmt=csv|html
POST   /datasets/{job_id}/foundation/timesfm/runs/{run_id}/issue    into the forecast store
DELETE /datasets/{job_id}/foundation/timesfm/runs/{run_id}          discard
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.foundation.port import ModelUnavailable
from app.services import foundation_forecast_service as svc

router = APIRouter(tags=["foundation"])


class CheckBody(BaseModel):
    target: str
    horizon_steps: int = Field(96, ge=1, le=1024)


def _wrap(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    except ModelUnavailable as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


def _own(job_id: str, run_id: str, db: Session) -> None:
    from app.models.foundation_run import FoundationRun
    row = db.get(FoundationRun, run_id)
    if row is None:
        raise HTTPException(404, f"Run {run_id} not found.")
    if row.job_id != job_id:
        raise HTTPException(422, f"Run {run_id[:12]} belongs to job {row.job_id[:8]}, not this one.")


@router.get("/foundation/timesfm/status")
def status():
    return svc.model_status()


@router.post("/datasets/{job_id}/foundation/timesfm/check")
def check(job_id: str, body: CheckBody, db: Session = Depends(get_db)):
    return _wrap(svc.readiness, job_id, db, body.target, body.horizon_steps)


@router.post("/datasets/{job_id}/foundation/timesfm/runs", status_code=202)
def start(job_id: str, body: CheckBody, db: Session = Depends(get_db)):
    return _wrap(svc.start_run, job_id, db, body.target, body.horizon_steps, background=True)


@router.get("/datasets/{job_id}/foundation/timesfm/runs")
def runs(job_id: str, db: Session = Depends(get_db)):
    return _wrap(svc.list_runs, job_id, db)


@router.get("/datasets/{job_id}/foundation/timesfm/runs/{run_id}")
def run(job_id: str, run_id: str, db: Session = Depends(get_db)):
    _own(job_id, run_id, db)
    return _wrap(svc.get_run, run_id, db)


@router.get("/datasets/{job_id}/foundation/timesfm/runs/{run_id}/export")
def export(job_id: str, run_id: str, fmt: str = Query("csv", pattern="^(csv|html)$"),
           db: Session = Depends(get_db)):
    _own(job_id, run_id, db)
    if fmt == "html":
        data, name = _wrap(svc.export_html, run_id, db)
        media = "text/html; charset=utf-8"
    else:
        data, name = _wrap(svc.export_csv, run_id, db)
        media = "text/csv; charset=utf-8"
    return Response(content=data, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/datasets/{job_id}/foundation/timesfm/runs/{run_id}/issue")
def issue(job_id: str, run_id: str, db: Session = Depends(get_db)):
    _own(job_id, run_id, db)
    return _wrap(svc.issue_run, run_id, db)


@router.delete("/datasets/{job_id}/foundation/timesfm/runs/{run_id}")
def discard(job_id: str, run_id: str, db: Session = Depends(get_db)):
    _own(job_id, run_id, db)
    return _wrap(svc.discard_run, run_id, db)
