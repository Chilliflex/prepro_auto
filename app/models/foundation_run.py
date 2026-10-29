"""
FoundationRun — one zero-shot forecast run (TimesFM) on a time-series job.

Nothing is fit, so there is no bundle to keep: the row records WHAT ran
(model id + the exact checkpoint revision + the fixed configuration), on WHICH
data (job + snapshot version + target + horizon), and where the result JSON
lives in storage. The result carries the held-back-window scores, the final
forecast and its band; the dataset itself is never touched.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _run_id() -> str:
    return "tfm_" + uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class FoundationRun(Base):
    __tablename__ = "foundation_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_run_id)
    job_id: Mapped[str] = mapped_column(String(36), index=True)
    data_version: Mapped[int] = mapped_column(Integer)          # snapshot forecast from
    target: Mapped[str] = mapped_column(String(256))
    horizon_steps: Mapped[int] = mapped_column(Integer)

    model_id: Mapped[str] = mapped_column(String(128))
    revision: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # queued | running | done | failed
    status: Mapped[str] = mapped_column(String(16), default="queued")
    progress: Mapped[str | None] = mapped_column(String(256), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_key: Mapped[str | None] = mapped_column(String(256), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return (f"<FoundationRun {self.run_id[:12]} {self.status} "
                f"{self.target} h={self.horizon_steps}>")
