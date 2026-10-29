"""
ForecastRecord — one issued prediction, keyed by WHEN it was made and WHAT
moment it describes.

The pair (issue_time, target_time) is the whole point of the store: because
scheduled runs overlap (a 2-hourly cadence forecasts each timestamp several
times at different lead times), the same target_time accumulates records at
different horizons — which is exactly the data a skill-vs-lead-time report
needs, for free.

The PERSISTENCE prediction (the source target's value at issue time) is
stored alongside the model's, captured at the same instant from the same
row — so live skill against the must-beat baseline is computable from
realized actuals, not reconstructed later from assumptions.

`actual` stays NULL until reconciliation finds the realized value in the
dataset; errors are computed at read time from stored numbers, never stored
redundantly.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Float, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ForecastRecord(Base):
    __tablename__ = "forecast_records"
    __table_args__ = (
        # One record per (job, run, issue moment, lead time): re-issuing on
        # unchanged data is an idempotent no-op, not a duplicate row. A
        # Step-7 run predicts ONE lead time, so for it this is still one
        # record per issue; a zero-shot run (TimesFM) issues every lead
        # 1..H from the same origin, which is why the lead is part of the key.
        UniqueConstraint("job_id", "run_id", "issue_time", "horizon_steps",
                         name="uq_forecast_issue"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(String(36), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    model_id: Mapped[str] = mapped_column(String(64))          # the champion
    source_target: Mapped[str] = mapped_column(String(256))    # raw target column
    horizon_steps: Mapped[int] = mapped_column(Integer)

    issue_time: Mapped[datetime] = mapped_column(DateTime())   # dataset clock
    target_time: Mapped[datetime] = mapped_column(DateTime())  # issue + H·freq

    predicted: Mapped[float] = mapped_column(Float)
    persistence: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    reconciled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return (f"<ForecastRecord {self.id[:8]} h={self.horizon_steps} "
                f"target={self.target_time} actual={'?' if self.actual is None else 'set'}>")
