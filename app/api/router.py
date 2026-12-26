"""
Aggregates all route modules into a single APIRouter that main.py mounts
under the API_PREFIX (e.g. /api/v1).
"""

from fastapi import APIRouter

from app.api.routes import health, datasets, decisions, execution, export, transform
from app.api.routes import ml, weather, forecasts, templates, foundation
from app.api.routes import forecast_stages

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(datasets.router)
api_router.include_router(forecast_stages.router)
api_router.include_router(decisions.router)
api_router.include_router(execution.router)
api_router.include_router(export.router)
api_router.include_router(transform.router)
api_router.include_router(ml.router)
api_router.include_router(weather.router)
api_router.include_router(forecasts.router)
api_router.include_router(templates.router)
api_router.include_router(foundation.router)
