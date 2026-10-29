"""
DecisionCard model.

A DecisionCard is the heart of the Human-in-the-Loop (HITL) system. Every
preprocessing stage that makes a non-trivial choice emits one or more
DecisionCards. The developer reviews each card and approves, modifies, or
overrides the recommendation.

This is the core product differentiator: preprocessing decisions are made
visible and controllable, not hidden inside a black box.

Reference: Architect Blueprint, Layer 4 (HITL Queue) + Section 6.
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Float, JSON, Boolean, Enum as SAEnum, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DecisionStatus(str, enum.Enum):
    PENDING = "pending"        # awaiting human review
    AUTO_APPROVED = "auto_approved"  # confidence above threshold, no human needed
    APPROVED = "approved"      # human accepted the recommendation
    OVERRIDDEN = "overridden"  # human chose a different action
    SKIPPED = "skipped"        # human chose to do nothing


class DecisionCard(Base):
    __tablename__ = "decision_cards"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("pipeline_jobs.id"))

    stage_name: Mapped[str] = mapped_column(String(64))      # e.g. "missing_values"
    column_name: Mapped[str | None] = mapped_column(String(256), nullable=True)

    confidence: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1

    # What the system found and what it recommends.
    finding: Mapped[str] = mapped_column(String(2048))
    recommendation: Mapped[str] = mapped_column(String(512))   # action key, e.g. "impute_median"
    recommendation_label: Mapped[str] = mapped_column(String(512))  # human label
    business_impact: Mapped[str | None] = mapped_column(String(2048), nullable=True)

    # Alternatives the human can pick instead: list of {action, label, risk}.
    alternatives: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Parameters needed to execute the recommended action (e.g. {"strategy": "median"}).
    params: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    status: Mapped[DecisionStatus] = mapped_column(
        SAEnum(DecisionStatus), default=DecisionStatus.PENDING
    )

    # The human's decision once made: {action, params, reason, decided_at}.
    human_decision: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return (
            f"<DecisionCard {self.id[:8]} stage={self.stage_name} "
            f"col={self.column_name} status={self.status.value}>"
        )
