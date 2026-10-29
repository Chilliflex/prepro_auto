"""
Schemas for DecisionCards and stage execution responses.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.decision import DecisionStatus


class DecisionCardOut(BaseModel):
    """A single DecisionCard returned to the developer."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str
    stage_name: str
    column_name: str | None
    confidence: float
    finding: str
    recommendation: str
    recommendation_label: str
    business_impact: str | None
    alternatives: list | None
    params: dict | None
    status: DecisionStatus
    human_decision: dict | None
    created_at: datetime
    resolved_at: datetime | None


class StageRunResponse(BaseModel):
    """Returned after running a stage."""
    job_id: str
    stage_name: str
    cards_created: int
    auto_approved: int
    pending: int
    cards: list[DecisionCardOut]


class DecisionApprove(BaseModel):
    """Body for approving a card (optionally overriding params)."""
    params: dict | None = None


class DecisionOverride(BaseModel):
    """Body for overriding a card with a different action."""
    action: str
    params: dict | None = None
    reason: str | None = None
