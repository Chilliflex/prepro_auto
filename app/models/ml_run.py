"""
MLRun — a persisted trained-model run.

The ML training layer used to keep runs in a process-local dict, so a server
restart lost every trained model (fine for a notebook session, useless for
serving). This row + the joblib bundle in `storage` make a run survive a
restart/deploy: predict / export / drift can reload it by `run_id` even in a
fresh process.

The heavy artifact (the fitted preprocessing+model Pipeline) lives in storage at
`bundle_key`; this table holds the lightweight index + a JSON summary.
"""

from datetime import datetime, timezone

from sqlalchemy import String, Text, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MLRun(Base):
    __tablename__ = "ml_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)   # cleaning job it came from
    target: Mapped[str] = mapped_column(String(256))
    problem_type: Mapped[str] = mapped_column(String(48))
    primary_metric: Mapped[str] = mapped_column(String(48))
    best_model_id: Mapped[str] = mapped_column(String(64))

    bundle_key: Mapped[str] = mapped_column(String(256))                    # storage key: joblib bundle
    reference_key: Mapped[str | None] = mapped_column(String(256), nullable=True)  # storage key: drift reference
    summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)   # leaderboard + metrics

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    def __repr__(self) -> str:
        return f"<MLRun {self.run_id[:8]} best={self.best_model_id} target={self.target}>"
