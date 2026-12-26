"""
Schemas for stage execution, snapshots, and the transformation audit log.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TransformationOut(BaseModel):
    column: str | None
    action: str
    decided_by: str
    before: dict
    after: dict


class StageExecuteResponse(BaseModel):
    job_id: str
    stage_name: str
    applied: int
    skipped_pending: int
    snapshot_version: int
    row_count: int
    column_count: int
    transformations: list[TransformationOut]
    # Forecasting stages (fc_*) only: what the execution recorded (the
    # description's readiness, the quality summary, the fold plan, the model).
    forecast: dict | None = None


class SnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    job_id: str
    version: int
    stage_name: str
    row_count: int
    column_count: int
    created_at: datetime


class TransformationLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    stage_name: str
    column_name: str | None
    action: str
    params: dict | None
    before_stats: dict | None
    after_stats: dict | None
    decided_by: str
    # Which version this step produced — lets a consumer of the audit trail see
    # where a step sits in the history, and which steps an undo stepped past.
    snapshot_version: int | None = None
    created_at: datetime
