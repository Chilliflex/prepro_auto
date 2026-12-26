"""
Stage execution service.

This is where decisions become reality. After the human has reviewed the
DecisionCards for a stage (approving / overriding / auto-approving them), this
service:

  1. Loads the current working dataset (latest snapshot, or the raw file if no
     snapshot exists yet).
  2. For each resolved card in the stage, applies its chosen action to the data
     using the imputation executor.
  3. Writes one TransformationLog row per applied action (the audit trail).
  4. Saves the resulting dataset as a new PipelineSnapshot (versioned).

Cards still PENDING are skipped (you cannot execute a decision the human hasn't
made yet) and reported back so the caller knows review is incomplete.

Reference: Architect Blueprint, Layer 3 (Pipeline Engine) + Layer 5 (State Store).
"""

from __future__ import annotations

import io

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob, JobStatus
from app.models.decision import DecisionCard, DecisionStatus
from app.models.snapshot import PipelineSnapshot, TransformationLog
from app.services.storage import storage
from app.services.file_reader import read_dataframe
from app.preprocessing.imputation import apply_action
from app.services.versioning_service import load_active_dataframe, commit_dataframe

log = get_logger(__name__)


def _latest_snapshot(job_id: str, db: Session) -> PipelineSnapshot | None:
    return db.scalars(
        select(PipelineSnapshot)
        .where(PipelineSnapshot.job_id == job_id)
        .order_by(PipelineSnapshot.version.desc())
    ).first()


def _load_working_df(job: PipelineJob, db: Session) -> pd.DataFrame:
    """Load the most recent snapshot, or the raw file if none exists yet."""
    snap = _latest_snapshot(job.id, db)
    if snap is not None:
        data = storage.load_bytes(snap.storage_key)
        return pd.read_parquet(io.BytesIO(data))
    data = storage.load_bytes(job.storage_key)
    return read_dataframe(data, job.file_extension)


def _save_snapshot(
    job_id: str, df: pd.DataFrame, stage_name: str, db: Session
) -> PipelineSnapshot:
    prev = _latest_snapshot(job_id, db)
    version = (prev.version + 1) if prev else 1
    key = f"snapshots/{job_id}/v{version}.parquet"

    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    storage.save_bytes(key, buf.getvalue())

    snap = PipelineSnapshot(
        job_id=job_id,
        version=version,
        stage_name=stage_name,
        storage_key=key,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
    )
    db.add(snap)
    db.commit()
    db.refresh(snap)
    return snap


def execute_stage(job_id: str, stage_name: str, db: Session) -> dict:
    """
    Apply all resolved decisions for a stage and produce a new snapshot.

    Returns a summary dict (see route for shape).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    cards = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == stage_name,
        ).order_by(DecisionCard.created_at)
    ).all()

    if not cards:
        raise ValueError(
            f"No decisions found for stage '{stage_name}'. Run the stage first."
        )

    df = load_active_dataframe(job, db)

    # Forecasting stages (fc_*) do not edit readings: they record a confirmed
    # description, add flag columns, or accept/reject a tested change. Their
    # execution lives with the stage service, which owns that state.
    if stage_name.startswith("fc_"):
        from app.services.forecast_stage_service import execute_forecast_stage
        return execute_forecast_stage(job, stage_name, cards, df, db)

    applied = 0
    skipped_pending = 0
    transformations = []

    for card in cards:
        if card.status == DecisionStatus.PENDING:
            skipped_pending += 1
            continue
        if card.status == DecisionStatus.SKIPPED:
            continue

        if card.status == DecisionStatus.OVERRIDDEN and card.human_decision:
            action = card.human_decision.get("action", card.recommendation)
            params = card.human_decision.get("params") or {}
            decided_by = "overridden"
        elif card.status == DecisionStatus.APPROVED and card.human_decision:
            action = card.human_decision.get("action", card.recommendation)
            params = card.human_decision.get("params") or card.params or {}
            decided_by = "approved"
        else:  # AUTO_APPROVED
            action = card.recommendation
            params = card.params or {}
            decided_by = "auto_approved"

        df, before, after = apply_action(df, card.column_name, action, params)
        applied += 1

        # Lift any captured fitted state (means, medians, category maps, target
        # means, …) out of the after-stats and persist it into params so the
        # exported pipeline can apply the IDENTICAL transform to new data without
        # re-fitting. Keeping it out of before/after keeps the audit stats clean.
        fitted = None
        if isinstance(after, dict) and "__fitted__" in after:
            fitted = after.pop("__fitted__")
        merged_params = dict(params or {})
        if fitted:
            merged_params["_fitted"] = fitted

        tlog = TransformationLog(
            job_id=job_id,
            stage_name=stage_name,
            column_name=card.column_name,
            action=action,
            params=merged_params,
            before_stats=before,
            after_stats=after,
            decided_by=decided_by,
        )
        db.add(tlog)
        transformations.append({
            "column": card.column_name,
            "action": action,
            "decided_by": decided_by,
            "before": before,
            "after": after,
        })

    db.commit()

    snap = commit_dataframe(job, df, stage_name, db)

    job.status = JobStatus.RUNNING
    job.row_count = snap.row_count
    job.column_count = snap.column_count
    db.commit()

    log.info(
        f"Executed stage '{stage_name}' for {job_id[:8]}: "
        f"{applied} applied, {skipped_pending} pending-skipped, "
        f"snapshot v{snap.version} shape=({snap.row_count},{snap.column_count})"
    )

    return {
        "applied": applied,
        "skipped_pending": skipped_pending,
        "snapshot_version": snap.version,
        "row_count": snap.row_count,
        "column_count": snap.column_count,
        "transformations": transformations,
    }
