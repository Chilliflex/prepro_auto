"""
Snapshot + TransformationLog models.

PipelineSnapshot:
    A versioned copy of the dataset after a stage runs. Snapshot 0 is the raw
    parsed data; each executed stage produces the next snapshot. This enables
    rollback and before/after comparison.

TransformationLog:
    One row per transformation actually applied to the data (the audit trail).
    This is what powers the compliance audit report later (Week 15-16).

Reference: Architect Blueprint, Layer 5 (State Store) + Section 7 (schema).
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, JSON, Float, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PipelineSnapshot(Base):
    __tablename__ = "pipeline_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("pipeline_jobs.id"))

    # 0 = raw parsed dataset; increments by 1 per executed stage.
    version: Mapped[int] = mapped_column(Integer, default=0)
    stage_name: Mapped[str] = mapped_column(String(64))   # stage that produced it

    storage_key: Mapped[str] = mapped_column(String(1024))  # where the snapshot lives
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    column_count: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    def __repr__(self) -> str:
        return (
            f"<Snapshot v{self.version} job={self.job_id[:8]} "
            f"stage={self.stage_name} shape=({self.row_count},{self.column_count})>"
        )


class TransformationLog(Base):
    __tablename__ = "transformation_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("pipeline_jobs.id"))

    stage_name: Mapped[str] = mapped_column(String(64))
    column_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    action: Mapped[str] = mapped_column(String(64))       # e.g. "impute_median"
    params: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Which snapshot this step produced. Without it the audit trail cannot say
    # whether a step is still part of the dataset: undo moves the job's active
    # pointer but leaves every log row in place, so an exported pipeline would
    # keep replaying a step the user had undone. Stamped by commit_dataframe;
    # rows on a discarded redo branch are deleted with their snapshots.
    snapshot_version: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Small before/after stat summary for the audit trail.
    before_stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    after_stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # How the action was decided: auto_approved | approved | overridden.
    decided_by: Mapped[str] = mapped_column(String(32), default="auto_approved")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    def __repr__(self) -> str:
        return (
            f"<Transform {self.action} col={self.column_name} "
            f"stage={self.stage_name}>"
        )
