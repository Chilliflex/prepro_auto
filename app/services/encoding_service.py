"""
Encoding stage service.

Runs encoding selection on the current working dataset and creates one
DecisionCard per categorical-like column, recommending the encoding strategy
(label / ordinal / one-hot / target / frequency). Follows the established
pattern: idempotent clear, build cards, auto-approve high-confidence ones.

This stage directly uses the ordinal orders detected during profiling — e.g.
Zomato "Rating text" (Poor < Average < Good < Very Good < Excellent) gets an
ordinal-encode recommendation that preserves that ranking.
"""

from __future__ import annotations

import io

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.decision_evidence import capture_card_evidence, delete_card_evidence
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.models.snapshot import PipelineSnapshot
from app.services.storage import storage
from app.services.file_reader import read_dataframe
from app.services.profiling_service import load_active_and_sync_profile
from app.preprocessing.encoding import select_encodings
from app.services.decision_alternatives import encoding_alternatives

log = get_logger(__name__)

STAGE_NAME = "encoding"


def _load_working_df(job: PipelineJob, db: Session):
    """
    Load the dataset at the job's ACTIVE version (respects undo/redo) and
    refresh job.profile_json to describe THAT frame — the analysis below reads
    column types and stats straight out of the profile, so a stale one would
    reason about a dataset that no longer exists.
    """
    return load_active_and_sync_profile(job, db)


def run_encoding_stage(
    job_id: str, db: Session, auto_approve_threshold: float = 0.90,
    target_column: str | None = None,
) -> list[DecisionCard]:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")

    # Idempotent clear.
    existing = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == STAGE_NAME,
        )
    ).all()
    for c in existing:
        delete_card_evidence(c)
        db.delete(c)
    db.commit()

    df = _load_working_df(job, db)
    recs = select_encodings(df, job.profile_json["columns"], target_column)

    # Look up each column's ordinal flag from the profile for contextual options.
    ordinal_by_col = {
        c["name"]: bool(c.get("is_ordinal"))
        for c in job.profile_json["columns"]
    }

    created = []
    for r in recs:
        conf = r["confidence"]
        col = r["column_name"]
        finding = f"Column '{col}': {r['reason']}"
        n_unique = int(df[col].dropna().nunique()) if col in df.columns else 0
        card = DecisionCard(
            job_id=job_id, stage_name=STAGE_NAME,
            column_name=col, confidence=conf,
            finding=finding,
            recommendation=r["recommendation"],
            recommendation_label=r["recommendation_label"],
            business_impact=(
                "The encoding choice controls how a model reads this category. "
                "One-hot avoids implying a false order; ordinal preserves a real "
                "one; target/frequency keep high-cardinality columns compact. The "
                "wrong choice either explodes the column count or invents fake order."
            ),
            alternatives=encoding_alternatives(
                n_unique=n_unique,
                is_ordinal=ordinal_by_col.get(col, False),
                has_target=bool(target_column),
                recommendation=r["recommendation"],
                rec_confidence=conf,
            ),
            params=r.get("params", {}),
            status=DecisionStatus.AUTO_APPROVED if conf >= auto_approve_threshold else DecisionStatus.PENDING,
        )
        db.add(card)
        created.append(card)

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(f"Encoding stage for {job_id[:8]}: {len(created)} cards ({n_auto} auto).")
    return created
