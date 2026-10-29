"""
Import all models here so that:
  1. SQLAlchemy's Base.metadata knows about every table
  2. Alembic autogenerate can discover them
  3. `from app.models import PipelineJob` works cleanly
"""

from app.models.job import PipelineJob, JobStatus, Domain
from app.models.decision import DecisionCard, DecisionStatus
from app.models.snapshot import PipelineSnapshot, TransformationLog
from app.models.ml_run import MLRun
from app.models.forecast import ForecastRecord
from app.models.foundation_run import FoundationRun

__all__ = [
    "PipelineJob", "JobStatus", "Domain",
    "DecisionCard", "DecisionStatus",
    "PipelineSnapshot", "TransformationLog",
    "MLRun", "ForecastRecord", "FoundationRun",
]
