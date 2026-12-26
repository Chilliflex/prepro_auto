"""
Forecasting stages for time-series jobs (the run-table workflow).

  POST /datasets/{id}/stages/fc_describe        propose the dataset description
  POST /datasets/{id}/stages/fc_quality         propose the quality rules
  POST /datasets/{id}/stages/fc_drivers         propose the weather models (optional)
  POST /datasets/{id}/stages/fc_split           propose the fold plan
  POST /datasets/{id}/stages/fc_exp_{step}      test candidates (target|lead|drivers|pool|features|loss|settings)
  POST /datasets/{id}/stages/fc_holdout         the final read of the hold-out
  GET  /datasets/{id}/forecasting               where the job stands

Each POST creates DecisionCards; review them through the usual /decisions
endpoints and apply them with POST /datasets/{id}/stages/{stage}/execute.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.routes.decisions import _summarise
from app.db.session import get_db
from app.schemas.decision import StageRunResponse
from app.services import forecast_stage_service as svc

router = APIRouter(tags=["forecasting"])


class Delivery(BaseModel):
    schedule_every_seconds: float
    schedule_offset_seconds: float = 0.0
    horizon_steps: int
    delivered_from: int
    delivered_to: int


class DescribeInputs(BaseModel):
    """Facts only a person has. All optional; an empty body reuses what was
    entered before."""
    target: str | None = None
    capacity: float | None = None          # in the unit forecasts are wanted in
    driver_column: str | None = None       # a column that moves with the target, to check labels
    arrival_column: str | None = None      # when each reading arrived, to measure the delay
    delivery: Delivery | None = None
    # Optional site facts (the same ones the Weather stage uses). For a solar
    # plant they are needed here: night must not be read as missing output.
    site: dict | None = None


def _wrap(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/stages/fc_describe", response_model=StageRunResponse)
def run_describe(job_id: str, inputs: DescribeInputs | None = None,
                 auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
                 db: Session = Depends(get_db)):
    cards = _wrap(svc.run_describe_stage, job_id, db,
                  inputs.model_dump(exclude_none=True) if inputs else {},
                  auto_approve_threshold)
    return _summarise(job_id, "fc_describe", cards)


@router.post("/datasets/{job_id}/stages/fc_quality", response_model=StageRunResponse)
def run_quality(job_id: str, auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
                db: Session = Depends(get_db)):
    return _summarise(job_id, "fc_quality",
                      _wrap(svc.run_quality_stage, job_id, db, auto_approve_threshold))


class WeatherInputs(BaseModel):
    """Site facts only a person has. An empty body reuses what was entered."""
    domain: str | None = None              # "wind" | "solar"
    latitude: float | None = None
    longitude: float | None = None
    utc_offset_hours: float | None = None  # the dataset clock minus UTC (IST = 5.5)
    hub_height_m: float | None = None      # wind
    tilt: float | None = None              # solar: fixed panel tilt, degrees
    azimuth: float | None = None           # solar: panel azimuth, degrees (180 = south)
    models: list[str] | None = None        # catalog names; default: all
    cache_dir: str | None = None           # an existing folder of cached runs
    site_name: str | None = None           # the site's name inside a shared cache
    offline: bool | None = None            # read the cache only, never download
    day_old: bool | None = None            # also measure day-old forecasts (Previous Runs); default yes
    variables: list[str] | None = None     # Open-Meteo variables beyond what the plug-in needs


@router.post("/datasets/{job_id}/forecasting/weather-variables")
def weather_variables(job_id: str, inputs: WeatherInputs | None = None, db: Session = Depends(get_db)):
    """Every Open-Meteo variable ranked by how it moves with this series (from
    day-old values of the early data), with what the plug-in needs and what is
    usual. A suggestion for the Weather form; the person chooses."""
    return _wrap(svc.suggest_weather_variables, job_id, db,
                 inputs.model_dump(exclude_none=True) if inputs else {})


@router.post("/datasets/{job_id}/stages/fc_site", response_model=StageRunResponse)
def run_site(job_id: str, inputs: WeatherInputs | None = None,
             auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
             db: Session = Depends(get_db)):
    """Optional: settings the plug-in fits from the readings (solar: panel plane
    and clear-sky power), proposed as cards."""
    cards = _wrap(svc.run_site_stage, job_id, db,
                  inputs.model_dump(exclude_none=True) if inputs else {}, auto_approve_threshold)
    return _summarise(job_id, "fc_site", cards)


@router.post("/datasets/{job_id}/stages/fc_drivers/start")
def start_drivers(job_id: str, inputs: WeatherInputs | None = None,
                  auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0)):
    """Start the Weather stage in the background (downloads can take minutes).
    Follow it with GET .../fc_drivers/progress; the cards appear when it is done."""
    return _wrap(svc.start_drivers_stage, job_id,
                 inputs.model_dump(exclude_none=True) if inputs else {}, auto_approve_threshold)


@router.get("/datasets/{job_id}/stages/fc_drivers/progress")
def drivers_progress(job_id: str):
    return svc.weather_progress(job_id)


@router.post("/datasets/{job_id}/stages/fc_drivers", response_model=StageRunResponse)
def run_drivers(job_id: str, inputs: WeatherInputs | None = None,
                auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
                db: Session = Depends(get_db)):
    """Optional: which weather models the forecast may read. Downloads the
    runs it does not hold yet (this can take minutes on a first run)."""
    cards = _wrap(svc.run_drivers_stage, job_id, db,
                  inputs.model_dump(exclude_none=True) if inputs else {}, auto_approve_threshold)
    return _summarise(job_id, "fc_drivers", cards)


@router.post("/datasets/{job_id}/stages/fc_split", response_model=StageRunResponse)
def run_split(job_id: str, auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
              db: Session = Depends(get_db)):
    return _summarise(job_id, "fc_split",
                      _wrap(svc.run_split_stage, job_id, db, auto_approve_threshold))


@router.post("/datasets/{job_id}/stages/fc_holdout", response_model=StageRunResponse)
def run_holdout(job_id: str, auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
                db: Session = Depends(get_db)):
    """One card: read the hold-out now, or keep it sealed. Never auto-approved."""
    return _summarise(job_id, "fc_holdout",
                      _wrap(svc.run_holdout_stage, job_id, db, auto_approve_threshold))


@router.post("/datasets/{job_id}/stages/fc_after", response_model=StageRunResponse)
def run_after(job_id: str, auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
              db: Session = Depends(get_db)):
    """Bias corrections and P10/P90 ranges learned from the model's own
    verified errors, each proposed as a card."""
    cards = _wrap(svc.run_after_stage, job_id, db, auto_approve_threshold)
    return _summarise(job_id, "fc_after", cards)


class KnownInputs(BaseModel):
    """Columns known before their period: name -> hours before the period
    start it is published (null: known any time ahead)."""
    columns: dict[str, float | None] | None = None


@router.post("/datasets/{job_id}/stages/fc_known", response_model=StageRunResponse)
def run_known(job_id: str, inputs: KnownInputs | None = None,
              auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
              db: Session = Depends(get_db)):
    """Optional: columns whose value is known before the period (a schedule, a
    price forecast, a holiday flag), each proposed as a card."""
    cards = _wrap(svc.run_known_stage, job_id, db,
                  inputs.model_dump(exclude_none=True) if inputs else {}, auto_approve_threshold)
    return _summarise(job_id, "fc_known", cards)


class PoolInputs(BaseModel):
    """The other series to train with, named by their dataset ids."""
    partners: list[str] | None = None


@router.post("/datasets/{job_id}/stages/fc_exp_pool", response_model=StageRunResponse)
def run_pool(job_id: str, inputs: PoolInputs | None = None,
             auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
             db: Session = Depends(get_db)):
    """Optional: train together with other series (named by dataset id). Each
    compatible one is a candidate under the keep rule; only this series is scored."""
    cards = _wrap(svc.run_experiment_stage, job_id, "pool", db, auto_approve_threshold, False,
                  (inputs.partners if inputs else None))
    return _summarise(job_id, "fc_exp_pool", cards)


@router.post("/datasets/{job_id}/stages/fc_exp_{step}", response_model=StageRunResponse)
def run_experiment(job_id: str, step: str,
                   include_tune: bool = Query(False, description="settings step: also run "
                                              "the grid search (slower)"),
                   auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
                   db: Session = Depends(get_db)):
    cards = _wrap(svc.run_experiment_stage, job_id, step, db, auto_approve_threshold,
                  include_tune)
    return _summarise(job_id, f"fc_exp_{step}", cards)


class LiveReadings(BaseModel):
    rows: list[dict]


class LiveRun(BaseModel):
    issue: str | None = None               # a run time of the schedule; default: the newest


@router.post("/datasets/{job_id}/forecasting/live/readings")
def live_readings(job_id: str, body: LiveReadings, db: Session = Depends(get_db)):
    """New readings for a live (shadow) job: rows of {time, value}."""
    return _wrap(svc.add_live_readings, job_id, db, body.rows)


@router.post("/datasets/{job_id}/forecasting/live/run")
def live_run(job_id: str, body: LiveRun | None = None, db: Session = Depends(get_db)):
    """One shadow forecast with the kept model. Written to this application's
    storage only (a CSV per run and a log)."""
    return _wrap(svc.run_live, job_id, db, (body.issue if body else None))


@router.get("/datasets/{job_id}/forecasting/live")
def live_state(job_id: str, db: Session = Depends(get_db)):
    """Every shadow run, scored against the readings that have arrived since."""
    return _wrap(svc.live_status, job_id, db)


@router.get("/datasets/{job_id}/forecasting/report")
def forecasting_report(job_id: str, db: Session = Depends(get_db)):
    """Data for the forecast report page: test-window and hold-out forecasts
    against the actuals, metrics and their breakdowns."""
    return _wrap(svc.report, job_id, db)


@router.get("/datasets/{job_id}/forecasting")
def forecasting_state(job_id: str, db: Session = Depends(get_db)):
    return _wrap(svc.summary, job_id, db)
