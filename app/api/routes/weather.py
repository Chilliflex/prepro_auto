"""
Farm layout + weather routes (time-series jobs).

POST /datasets/{job_id}/farm           store the per-asset farm layout
GET  /datasets/{job_id}/farm           read it back (with computed summary)
POST /datasets/{job_id}/weather/fetch  fetch Open-Meteo weather for every
                                       asset and merge it into the dataset
                                       as a versioned, audited transformation
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.services.weather_service import set_farm, fetch_farm_weather

log = get_logger(__name__)
router = APIRouter(tags=["weather"])


class Asset(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    rated_kw: float | None = Field(None, gt=0)
    hub_height_m: float | None = Field(None, gt=0, le=300)
    tilt_deg: float | None = Field(None, ge=0, le=90)
    azimuth_deg: float | None = Field(None, ge=0, le=360)
    model: str | None = Field(None, max_length=128)


class FarmBody(BaseModel):
    name: str | None = Field(None, max_length=128)
    assets: list[Asset] = Field(min_length=1)
    grid_spacing_km: float | None = Field(None, gt=0, le=100)


class WeatherFetchBody(BaseModel):
    start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    end: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    source: str = Field("archive", pattern="^(archive|live)$")
    variables: list[str] | None = None
    model: str | None = None
    granularity: str = Field("minutely_15", pattern="^(minutely_15|hourly)$")
    per_asset: bool | None = None
    utc_offset_hours: float | None = Field(None, ge=-14, le=14)


def _ts_job(job_id: str, db: Session) -> PipelineJob:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    if (job.dataset_type or "tabular") != "time_series":
        raise HTTPException(
            status_code=422,
            detail="Farm layout and weather fetching apply to time-series "
                   "jobs only.")
    return job


@router.post("/datasets/{job_id}/farm")
def store_farm(job_id: str, body: FarmBody, db: Session = Depends(get_db)):
    job = _ts_job(job_id, db)
    try:
        record = set_farm(job, db, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return record


@router.get("/datasets/{job_id}/farm")
def get_farm(job_id: str, db: Session = Depends(get_db)):
    job = _ts_job(job_id, db)
    farm = (job.ts_meta or {}).get("farm")
    if not farm:
        raise HTTPException(status_code=404, detail="No farm layout stored "
                            "for this job yet.")
    return farm


@router.post("/datasets/{job_id}/weather/fetch")
def weather_fetch(job_id: str, body: WeatherFetchBody,
                  db: Session = Depends(get_db)):
    job = _ts_job(job_id, db)
    kwargs = body.model_dump(exclude_none=True)
    if "model" not in kwargs:
        kwargs.pop("model", None)
    try:
        report = fetch_farm_weather(job, db, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return report
