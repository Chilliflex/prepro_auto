"""
Forecast store routes (time-series jobs).

POST /datasets/{job_id}/forecasts/issue       predict from the latest row
POST /datasets/{job_id}/forecasts/reconcile   fill actuals that have arrived
GET  /datasets/{job_id}/forecasts/accuracy    live skill per (run, horizon)
GET  /datasets/{job_id}/forecasts/series      actual vs every issued prediction, one axis
GET  /datasets/{job_id}/forecasts/series/export.html   the same, as one offline .html file
POST /datasets/{job_id}/forecasts/schedule    start the in-process interval loop
GET  /datasets/{job_id}/forecasts/schedule    its status (incl. last tick)
DELETE /datasets/{job_id}/forecasts/schedule  stop it
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.forecast_service import (
    issue_forecasts, reconcile_forecasts, forecast_accuracy,
    forecast_series, forecast_series_html,
    start_schedule, stop_schedule, schedule_status,
)

router = APIRouter(tags=["forecasts"])


class IssueBody(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=64)


class ScheduleBody(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=64)
    interval_minutes: float = Field(120.0, ge=1, le=24 * 60)


def _wrap(fn, *args):
    try:
        return fn(*args)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/forecasts/issue")
def issue(job_id: str, body: IssueBody, db: Session = Depends(get_db)):
    return _wrap(issue_forecasts, job_id, body.run_ids, db)


@router.post("/datasets/{job_id}/forecasts/reconcile")
def reconcile(job_id: str, db: Session = Depends(get_db)):
    return _wrap(reconcile_forecasts, job_id, db)


@router.get("/datasets/{job_id}/forecasts/accuracy")
def accuracy(job_id: str, db: Session = Depends(get_db)):
    return _wrap(forecast_accuracy, job_id, db)


def _runs_param(runs: str | None) -> list[str] | None:
    return [r for r in (runs or "").split(",") if r.strip()] or None


@router.get("/datasets/{job_id}/forecasts/series")
def series(job_id: str,
           runs: str | None = Query(None, description="comma-separated run ids; default: all"),
           join: str = Query("latest", pattern=r"^(latest|lead:\d+)$"),
           db: Session = Depends(get_db)):
    return _wrap(forecast_series, job_id, db, _runs_param(runs), join)


@router.get("/datasets/{job_id}/forecasts/series/export.html")
def series_html(job_id: str, runs: str | None = Query(None),
                join: str = Query("latest", pattern=r"^(latest|lead:\d+)$"),
                db: Session = Depends(get_db)):
    data, name = _wrap(forecast_series_html, job_id, db, _runs_param(runs), join)
    return Response(content=data, media_type="text/html; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/datasets/{job_id}/forecasts/schedule")
def schedule_start(job_id: str, body: ScheduleBody,
                   db: Session = Depends(get_db)):
    return _wrap(start_schedule, job_id, body.run_ids,
                 body.interval_minutes, db)


@router.get("/datasets/{job_id}/forecasts/schedule")
def schedule_get(job_id: str):
    return schedule_status(job_id)


@router.delete("/datasets/{job_id}/forecasts/schedule")
def schedule_stop(job_id: str):
    return stop_schedule(job_id)
