"""
Deliverable-template routes (time-series jobs).

POST /datasets/{job_id}/templates                 save (validated) template
GET  /datasets/{job_id}/templates                 list saved templates
GET  /datasets/{job_id}/templates/presets         generated starting points
POST /datasets/{job_id}/templates/{name}/render   preview (JSON) or CSV file
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.template_service import (
    save_template, list_templates, preset_templates, render_template,
)

router = APIRouter(tags=["templates"])


class TemplateBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    time: dict | None = None
    aggregation: str = Field("raw", pattern="^(raw|15min|hourly|daily)$")
    columns: list[dict] = Field(min_length=1, max_length=64)
    block_column: dict | None = None


def _wrap(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/templates")
def save(job_id: str, body: TemplateBody, db: Session = Depends(get_db)):
    return _wrap(save_template, job_id, body.model_dump(exclude_none=True), db)


@router.get("/datasets/{job_id}/templates")
def list_(job_id: str, db: Session = Depends(get_db)):
    return _wrap(list_templates, job_id, db)


@router.get("/datasets/{job_id}/templates/presets")
def presets(job_id: str, db: Session = Depends(get_db)):
    return _wrap(preset_templates, job_id, db)


@router.post("/datasets/{job_id}/templates/{name}/render")
def render(job_id: str, name: str,
           preview: int | None = Query(None, ge=1, le=200),
           db: Session = Depends(get_db)):
    """preview=N returns the first N rows + the manifest as JSON; without it
    the full deliverable downloads as CSV with the manifest embedded as
    comment lines (pandas: read_csv(..., comment='#'))."""
    out = _wrap(render_template, job_id, name, db, preview_rows=preview)
    if preview is not None:
        frame = out["frame"]
        return {"manifest": out["manifest"],
                "columns": [str(c) for c in frame.columns],
                "rows": frame.astype(object).where(frame.notna(), None)
                             .to_dict(orient="records")}
    tmp = Path(tempfile.gettempdir()) / f"deliverable_{job_id[:8]}_{name}.csv"
    tmp.write_bytes(out["csv_bytes"])
    return FileResponse(str(tmp), filename=f"{name}.csv", media_type="text/csv")
