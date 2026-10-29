"""
ORM models for PrePro Auto.

Week 1 introduces the foundational table: PipelineJob.
Each uploaded dataset creates one PipelineJob row that tracks the dataset
through its entire preprocessing lifecycle.

Later weeks add: PipelineSnapshot, DecisionCard, TransformationLog,
DriftReport (see roadmap Sections 5-11).
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, JSON, Enum as SAEnum, Float
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, enum.Enum):
    """Lifecycle states of a preprocessing job."""
    UPLOADED = "uploaded"          # file received, not yet profiled
    PROFILING = "profiling"        # profiler worker running
    PROFILED = "profiled"          # profile complete, ready for pipeline
    RUNNING = "running"            # pipeline stages executing
    WAITING_HITL = "waiting_hitl"  # paused for human decision
    COMPLETED = "completed"        # pipeline finished, exports ready
    FAILED = "failed"              # something went wrong


class Domain(str, enum.Enum):
    """Preprocessing domain — selects which method set to use."""
    GENERAL = "general"
    FINANCE = "finance"


class PipelineJob(Base):
    __tablename__ = "pipeline_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)

    # Original uploaded file info
    original_filename: Mapped[str] = mapped_column(String(512))
    file_extension: Mapped[str] = mapped_column(String(16))
    storage_key: Mapped[str] = mapped_column(String(1024))   # where raw file lives
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)

    # Status + domain
    status: Mapped[JobStatus] = mapped_column(
        SAEnum(JobStatus), default=JobStatus.UPLOADED
    )
    domain: Mapped[Domain] = mapped_column(
        SAEnum(Domain), default=Domain.GENERAL
    )

    # Dataset type: "tabular" (default) or "time_series". Orthogonal to domain —
    # it selects which stage METHODS are valid (e.g. row-dropping outlier
    # repairs are wrong on a time series), not which business vocabulary is
    # used. Stored as a plain string so adding types never needs an enum
    # migration; the upload route validates the value.
    dataset_type: Mapped[str] = mapped_column(
        String(16), default="tabular", server_default="tabular"
    )

    # Time-series metadata written by the time_index stage: chosen time column,
    # timezone status, detected frequency + conformance, gap inventory. NULL for
    # tabular jobs. Kept out of profile_json because re-profiling regenerates
    # that blob wholesale and would silently wipe this.
    ts_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Dataset shape (filled in by the profiler)
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Profile result (JSON) and quality score (0-100), filled by profiler
    profile_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Undo/redo pointer: which snapshot version is "current". 0 = raw data.
    # Undo decrements, redo increments, a new stage/transform sets it to the new
    # version (and discards any forward versions, undo-tree style).
    active_version: Mapped[int] = mapped_column(Integer, default=0)

    # Free-form error message if status == FAILED
    error_message: Mapped[str | None] = mapped_column(String(2048), nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    def __repr__(self) -> str:
        return (
            f"<PipelineJob id={self.id[:8]} "
            f"file={self.original_filename!r} status={self.status.value}>"
        )
