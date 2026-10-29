"""
Pydantic schemas: the shapes of data going in and out of the API.

These are separate from the ORM models on purpose:
  - ORM models = how data is stored in the database
  - Schemas    = how data is validated and serialised over HTTP

This separation lets the API contract evolve independently of the DB schema.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.job import JobStatus, Domain


class JobCreateResponse(BaseModel):
    """Returned immediately after a successful upload."""
    job_id: str
    original_filename: str
    file_extension: str
    file_size_bytes: int
    status: JobStatus
    domain: Domain
    dataset_type: str = "tabular"
    message: str = "Upload received. Profiling will begin shortly."


class JobDetail(BaseModel):
    """Full job detail returned by GET /datasets/{job_id}."""
    model_config = ConfigDict(from_attributes=True)  # read from ORM objects

    id: str
    original_filename: str
    file_extension: str
    file_size_bytes: int
    status: JobStatus
    domain: Domain
    dataset_type: str = "tabular"
    # Time-index diagnosis (time-series jobs, once the stage has run).
    ts_meta: dict | None = None
    row_count: int | None
    column_count: int | None
    quality_score: float | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class ColumnInfo(BaseModel):
    name: str
    pandas_dtype: str


class DatasetPreview(BaseModel):
    """Returned by GET /datasets/{job_id}/preview."""
    job_id: str
    row_count: int
    column_count: int
    columns: list[ColumnInfo]
    preview: list[dict]


class ProfileResponse(BaseModel):
    """Returned by POST /datasets/{job_id}/profile and GET .../profile."""
    job_id: str
    status: JobStatus
    quality_score: float | None
    # Per-factor deductions behind quality_score, so the number is auditable
    # rather than a figure the user has to take on faith.
    quality_breakdown: dict | None = None
    row_count: int | None
    column_count: int | None
    type_breakdown: dict | None = None
    columns: list[dict] | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database: str
    storage_backend: str
