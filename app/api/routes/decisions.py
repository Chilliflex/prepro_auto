"""
Decision / stage routes.

POST /datasets/{job_id}/stages/missing_values
    Run the missing-value analysis stage. Creates DecisionCards.

GET /datasets/{job_id}/decisions
    List all DecisionCards for a job (optionally filter by status/stage).

POST /decisions/{decision_id}/approve
    Approve a card (use the recommended action, optionally tweak params).

POST /decisions/{decision_id}/override
    Override with a different action.

POST /decisions/{decision_id}/skip
    Skip the decision (do nothing for that column).
"""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.schemas.decision import (
    StageRunResponse, DecisionCardOut, DecisionApprove, DecisionOverride,
)
from app.services.missing_value_service import run_missing_value_stage
from app.services.outlier_service import run_outlier_stage
from app.services.scaling_service import run_scaling_stage, run_correlation_stage
from app.services.encoding_service import run_encoding_stage
from app.services.time_index_service import run_time_index_stage
from app.services.ts_feature_service import run_ts_feature_stage
from app.services.ts_physics_service import run_ts_physics_stage

log = get_logger(__name__)
router = APIRouter(tags=["decisions"])


def _now():
    return datetime.now(timezone.utc)


def _summarise(job_id: str, stage: str, cards) -> StageRunResponse:
    auto = sum(1 for c in cards if c.status == DecisionStatus.AUTO_APPROVED)
    pending = sum(1 for c in cards if c.status == DecisionStatus.PENDING)
    return StageRunResponse(
        job_id=job_id,
        stage_name=stage,
        cards_created=len(cards),
        auto_approved=auto,
        pending=pending,
        cards=cards,
    )


@router.post(
    "/datasets/{job_id}/stages/time_index",
    response_model=StageRunResponse,
)
def run_time_index(
    job_id: str,
    time_column: str | None = Query(
        None,
        description="Force a specific column as the time axis instead of the "
                    "detected best candidate.",
    ),
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    """
    Time-series jobs only (422 otherwise): detect/diagnose the time index and
    create the repair DecisionCards (parse → sort → dedupe → grid).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_time_index_stage(job_id, db, auto_approve_threshold,
                                     time_column=time_column)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "time_index", cards)


@router.post(
    "/datasets/{job_id}/stages/missing_values",
    response_model=StageRunResponse,
)
def run_missing_values(
    job_id: str,
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_missing_value_stage(job_id, db, auto_approve_threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "missing_values", cards)


@router.post(
    "/datasets/{job_id}/stages/outliers",
    response_model=StageRunResponse,
)
def run_outliers(
    job_id: str,
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_outlier_stage(job_id, db, auto_approve_threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "outliers", cards)


@router.post("/datasets/{job_id}/stages/scaling", response_model=StageRunResponse)
def run_scaling(
    job_id: str,
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_scaling_stage(job_id, db, auto_approve_threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "scaling", cards)


@router.post("/datasets/{job_id}/stages/correlation", response_model=StageRunResponse)
def run_correlation(
    job_id: str,
    target_column: str | None = Query(None),
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_correlation_stage(job_id, db, auto_approve_threshold, target_column)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "correlation", cards)


@router.post("/datasets/{job_id}/stages/encoding", response_model=StageRunResponse)
def run_encoding(
    job_id: str,
    target_column: str | None = Query(None),
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_encoding_stage(job_id, db, auto_approve_threshold, target_column)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "encoding", cards)


@router.post(
    "/datasets/{job_id}/stages/ts_features",
    response_model=StageRunResponse,
)
def run_ts_features(
    job_id: str,
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    """
    Time-series jobs only (422 otherwise): propose lag features (PACF/ACF
    evidence), shift-by-1 rolling windows, and calendar/cyclical features.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_ts_feature_stage(job_id, db, auto_approve_threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "ts_features", cards)


from pydantic import BaseModel, Field


class WindSpeedLevel(BaseModel):
    column: str
    height_m: float = Field(gt=0, le=300)


class PhysicsConfig(BaseModel):
    """Site facts the physics stage needs — the data cannot supply these."""
    domain: str = Field(pattern="^(wind|solar)$")
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    utc_offset_hours: float | None = Field(None, ge=-14, le=14)
    hub_height: float | None = Field(None, gt=0, le=300)
    rated_kw: float | None = Field(None, gt=0)
    cut_in: float | None = Field(None, ge=0, le=10)
    rated_ws: float | None = Field(None, gt=0, le=30)
    cut_out: float | None = Field(None, gt=0, le=50)
    noct_c: float | None = Field(None, ge=20, le=70)
    alpha_fallback: float | None = Field(None, ge=0, le=0.5)
    wind_speeds: list[WindSpeedLevel] | None = None
    columns: dict[str, str] | None = None


@router.post(
    "/datasets/{job_id}/stages/ts_physics",
    response_model=StageRunResponse,
)
def run_ts_physics(
    job_id: str,
    config: PhysicsConfig | None = None,
    auto_approve_threshold: float = Query(0.90, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    """
    Time-series jobs only: wind/solar physics features from site facts
    (hub height, coordinates, rated power …). Column mapping is detected by
    name + plausible-range evidence; config.columns overrides it. An empty
    body reuses the configuration stored by a previous run (422 if none).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        cards = run_ts_physics_stage(
            job_id, db,
            config.model_dump(exclude_none=True) if config else {},
            auto_approve_threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _summarise(job_id, "ts_physics", cards)


@router.get("/datasets/{job_id}/decisions", response_model=list[DecisionCardOut])
def list_decisions(
    job_id: str,
    stage: str | None = None,
    status_filter: DecisionStatus | None = Query(None, alias="status"),
    db: Session = Depends(get_db),
):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    stmt = select(DecisionCard).where(DecisionCard.job_id == job_id)
    if stage:
        stmt = stmt.where(DecisionCard.stage_name == stage)
    if status_filter:
        stmt = stmt.where(DecisionCard.status == status_filter)
    stmt = stmt.order_by(DecisionCard.created_at)

    return list(db.scalars(stmt).all())


def _get_card(decision_id: str, db: Session) -> DecisionCard:
    card = db.get(DecisionCard, decision_id)
    if card is None:
        raise HTTPException(status_code=404, detail=f"Decision {decision_id} not found.")
    return card


@router.get("/decisions/{decision_id}/evidence")
def decision_evidence(decision_id: str, db: Session = Depends(get_db)):
    """Real rows captured from the dataset version this card analysed."""
    from app.services.decision_evidence import get_card_evidence
    card = _get_card(decision_id, db)
    job = db.get(PipelineJob, card.job_id)
    if job is None:
        raise HTTPException(404, "Dataset no longer exists.")
    return get_card_evidence(card, job)


@router.post("/decisions/{decision_id}/approve", response_model=DecisionCardOut)
def approve_decision(
    decision_id: str,
    body: DecisionApprove | None = None,
    db: Session = Depends(get_db),
):
    card = _get_card(decision_id, db)
    params = (body.params if body else None) or card.params
    card.status = DecisionStatus.APPROVED
    card.human_decision = {
        "action": card.recommendation,
        "params": params,
        "reason": "approved recommended action",
        "decided_at": _now().isoformat(),
    }
    card.resolved_at = _now()
    db.commit()
    db.refresh(card)
    return card


@router.post("/decisions/{decision_id}/override", response_model=DecisionCardOut)
def override_decision(
    decision_id: str,
    body: DecisionOverride,
    db: Session = Depends(get_db),
):
    card = _get_card(decision_id, db)
    card.status = DecisionStatus.OVERRIDDEN
    card.human_decision = {
        "action": body.action,
        "params": body.params or {},
        "reason": body.reason or "overridden by user",
        "decided_at": _now().isoformat(),
    }
    card.resolved_at = _now()
    db.commit()
    db.refresh(card)
    return card


@router.post("/decisions/{decision_id}/skip", response_model=DecisionCardOut)
def skip_decision(decision_id: str, db: Session = Depends(get_db)):
    card = _get_card(decision_id, db)
    card.status = DecisionStatus.SKIPPED
    card.human_decision = {
        "action": "none",
        "params": {},
        "reason": "skipped by user",
        "decided_at": _now().isoformat(),
    }
    card.resolved_at = _now()
    db.commit()
    db.refresh(card)
    return card


@router.post("/decisions/{decision_id}/drop-column", response_model=DecisionCardOut)
def drop_column_decision(decision_id: str, db: Session = Depends(get_db)):
    """
    Resolve a card by dropping its column entirely, regardless of the stage's
    recommendation. Available on every card (works on any stage) because the
    execution engine already knows how to apply 'drop_column'. The column-less
    cards (e.g. correlation row-drops) simply no-op safely.
    """
    card = _get_card(decision_id, db)
    if not card.column_name:
        raise HTTPException(
            status_code=422,
            detail="This decision is not tied to a single column, so it cannot drop one.",
        )
    card.status = DecisionStatus.OVERRIDDEN
    card.human_decision = {
        "action": "drop_column",
        "params": {},
        "reason": "user chose to drop the column",
        "decided_at": _now().isoformat(),
    }
    card.resolved_at = _now()
    db.commit()
    db.refresh(card)
    return card


@router.get("/datasets/{job_id}/queue")
def decision_queue_summary(job_id: str, db: Session = Depends(get_db)):
    """
    HITL queue summary: counts of decisions per stage and per status, plus the
    overall pending count. Powers the review dashboard (Week 10 UI).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    cards = db.scalars(
        select(DecisionCard).where(DecisionCard.job_id == job_id)
    ).all()

    # Order stages by the natural pipeline sequence (time_index runs first on
    # time-series jobs; absent from tabular jobs).
    stage_order = [
        "time_index", "missing_values", "outliers", "scaling", "correlation",
        "encoding", "ts_physics", "ts_features",
    ]
    by_stage: dict[str, dict] = {}
    for c in cards:
        s = by_stage.setdefault(
            c.stage_name,
            {"stage": c.stage_name, "total": 0, "pending": 0,
             "auto_approved": 0, "approved": 0, "overridden": 0, "skipped": 0},
        )
        s["total"] += 1
        s[c.status.value] = s.get(c.status.value, 0) + 1

    stages = sorted(
        by_stage.values(),
        key=lambda x: stage_order.index(x["stage"]) if x["stage"] in stage_order else 99,
    )
    total_pending = sum(s["pending"] for s in stages)

    return {
        "job_id": job_id,
        "filename": job.original_filename,
        "quality_score": job.quality_score,
        "row_count": job.row_count,
        "column_count": job.column_count,
        "total_decisions": len(cards),
        "total_pending": total_pending,
        "stages": stages,
    }
