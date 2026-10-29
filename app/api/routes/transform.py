"""
Transform routes — full developer control over the dataset.

GET  /datasets/{job_id}/transform/operations
    List available preset operations and their parameters (powers the UI).

POST /datasets/{job_id}/transform/preset
    Apply a preset operation (rename, drop, math, filter, etc.).

POST /datasets/{job_id}/transform/expression
    Apply a sandboxed pandas expression (power users).

Every transform commits a new snapshot, so it is fully undoable via /undo.
"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.preprocessing.transforms import TransformError
from app.services.transform_service import run_transform, run_batch
from app.services.llm_transform_service import propose_plan, advise, ask_visual, assistant, chat_transform
from app.services import visualization_service as viz

log = get_logger(__name__)
router = APIRouter(tags=["transform"])


class PresetRequest(BaseModel):
    operation: str
    params: dict | None = None


class ExpressionRequest(BaseModel):
    expression: str
    target_column: str | None = None


class BatchRequest(BaseModel):
    steps: list[dict]


class AIProposeRequest(BaseModel):
    prompt: str


class AIAdviseRequest(BaseModel):
    goal: str | None = ""
    target_column: str | None = ""
    audience: str | None = ""


class ChartRequest(BaseModel):
    spec: dict


class MetricRequest(BaseModel):
    condition: str


class VisualAskRequest(BaseModel):
    question: str


class AssistantRequest(BaseModel):
    prompt: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatTransformRequest(BaseModel):
    messages: list[ChatMessage]


# A description of each preset so the UI can build forms dynamically.
_OPERATIONS = [
    {"op": "rename_column", "label": "Rename column", "params": ["column", "new_name"]},
    {"op": "drop_columns", "label": "Drop column(s)", "params": ["columns[]"]},
    {"op": "drop_rows", "label": "Drop rows by index", "params": ["indices[]"]},
    {"op": "create_column", "label": "Create column", "params": ["new_name", "value | copy_from"]},
    {"op": "cast_type", "label": "Change type", "params": ["column", "to_type (int/float/string/category/datetime/bool)"]},
    {"op": "fillna", "label": "Fill missing", "params": ["column", "strategy (value/mean/median/mode/ffill/bfill)", "value"]},
    {"op": "replace_values", "label": "Replace values", "params": ["column", "find", "replace"]},
    {"op": "filter_rows", "label": "Filter rows (column vs value)", "params": ["column", "op (==,!=,>,>=,<,<=,contains,isna,notna)", "value"]},
    {"op": "filter_expr", "label": "Filter/remove rows (condition)", "params": ["condition (e.g. df[\"bath\"] > df[\"bhk\"] + 1)", "mode (keep/drop)"]},
    {"op": "merge_columns", "label": "Merge columns", "params": ["columns[]", "new_name", "separator", "drop_originals"]},
    {"op": "apply_math", "label": "Math between columns", "params": ["left_column", "operator (add/subtract/multiply/divide/power/modulo)", "right_column | right_value", "new_name"]},
    {"op": "map_values", "label": "Map / remap values", "params": ["column", "mapping{}", "keep_unmapped"]},
    {"op": "string_op", "label": "String transform", "params": ["column", "string_op (upper/lower/strip/title)"]},
    {"op": "extract_number", "label": "Extract number from text", "params": ["column", "new_name (optional)", "as_int (optional)"]},
    {"op": "regex_replace", "label": "Regex find & replace", "params": ["column", "pattern", "replace"]},
    {"op": "group_aggregate", "label": "Group aggregate (feature)", "params": ["group_by[]", "value_column", "agg (mean/sum/count/min/max/median/std/var/nunique)", "new_name (optional)"]},
    {"op": "sort", "label": "Sort rows", "params": ["column", "ascending"]},
    {"op": "drop_duplicates", "label": "Drop duplicate rows", "params": ["columns[] (optional)"]},
]


@router.get("/datasets/{job_id}/transform/operations")
def list_operations(job_id: str, db: Session = Depends(get_db)):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return {"operations": _OPERATIONS}


@router.post("/datasets/{job_id}/transform/preset")
def transform_preset(job_id: str, req: PresetRequest, db: Session = Depends(get_db)):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        return run_transform(job_id, db, operation=req.operation, params=req.params)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/datasets/{job_id}/transform/expression")
def transform_expression(job_id: str, req: ExpressionRequest, db: Session = Depends(get_db)):
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        return run_transform(
            job_id, db, expression=req.expression, target_column=req.target_column,
        )
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/datasets/{job_id}/transform/expression/preview")
def transform_expression_preview(job_id: str, req: ExpressionRequest,
                                 db: Session = Depends(get_db)):
    """
    DRY-RUN an expression: evaluate it against the active data and report what
    WOULD change — shape delta, added/removed columns, dtype changes, and a
    small before/after sample — WITHOUT committing anything. This is what lets
    a developer trust an expression before running it for real.
    """
    from app.services.transform_service import preview_expression

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        return preview_expression(job_id, db, req.expression, req.target_column)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/datasets/{job_id}/transform/expression/evaluate")
def transform_expression_evaluate(job_id: str, req: ExpressionRequest,
                                  db: Session = Depends(get_db)):
    """
    READ-ONLY evaluation: answer a data question in the same sandbox apply
    uses — a scalar comes back as a value, a boolean mask as a true-count, a
    Series/frame as a summary + sample — WITHOUT touching the dataset. The
    inspect-first half of the inspect → preview → approve workflow.
    """
    from app.services.transform_service import evaluate_expression_readonly

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        return evaluate_expression_readonly(job_id, db, req.expression)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/datasets/{job_id}/transform/batch")
def transform_batch(job_id: str, req: BatchRequest, db: Session = Depends(get_db)):
    """Apply several operations (possibly multi-column) as ONE undoable version."""
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    try:
        return run_batch(job_id, db, req.steps)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/datasets/{job_id}/transform/ai-propose")
def transform_ai_propose(job_id: str, req: AIProposeRequest, db: Session = Depends(get_db)):
    """
    Translate a natural-language request into a proposed plan WITHOUT applying it.
    The UI shows the plan for approval; applying it calls /transform/batch or
    /transform/expression. The plan only ever uses our vetted safe operations.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return propose_plan(job, req.prompt, db)


@router.post("/datasets/{job_id}/transform/ai-advise")
def transform_ai_advise(job_id: str, req: AIAdviseRequest, db: Session = Depends(get_db)):
    """
    Advisory mode: given the dataset and the user's goal/target/audience, the AI
    recommends a preparation strategy (which columns to drop, combine, encode,
    etc.). Returns guidance only — nothing is applied.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return advise(job, db, goal=req.goal or "", target_column=req.target_column or "",
                  audience=req.audience or "")


# ════════════════════════════════════════════════════════════
# VISUALIZATION & METRICS (dataset-agnostic)
# ════════════════════════════════════════════════════════════
def _load_active_or_404(job_id, db):
    from app.services.versioning_service import load_active_dataframe
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return job, load_active_dataframe(job, db)


@router.get("/datasets/{job_id}/viz/columns")
def viz_columns(job_id: str, db: Session = Depends(get_db)):
    """Numeric vs categorical columns of the CURRENT data (for chart pickers)."""
    _, df = _load_active_or_404(job_id, db)
    return viz.column_options(df)


@router.post("/datasets/{job_id}/viz/chart")
def viz_chart(job_id: str, req: ChartRequest, db: Session = Depends(get_db)):
    """Compute data for a histogram/bar/scatter chart from the current data."""
    _, df = _load_active_or_404(job_id, db)
    try:
        return viz.chart_data(df, req.spec)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/viz/metric")
def viz_metric(job_id: str, req: MetricRequest, db: Session = Depends(get_db)):
    """Count rows matching a boolean condition (e.g. df["bath"] > df["bhk"] + 2)."""
    _, df = _load_active_or_404(job_id, db)
    try:
        return viz.evaluate_metric(df, req.condition)
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/viz/compare")
def viz_compare(job_id: str, req: ChartRequest, db: Session = Depends(get_db)):
    """
    Compare one column's distribution in the RAW data vs the CURRENT version.
    spec = {"column": "...", "kind": "histogram"|"bar"}.

    Returns per-side chart payloads (`raw`/`current`) AND an `overlay` computed
    with SHARED bin edges / a shared category list, so the two series are
    directly comparable bar-for-bar — per-side histograms derive their bins from
    their own min/max, which makes visual comparison between them invalid.
    """
    from app.services.versioning_service import load_active_dataframe
    from app.services.storage import storage
    from app.services.file_reader import read_dataframe

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    raw = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
    cur = load_active_dataframe(job, db)
    spec = req.spec or {}
    col = spec.get("column")
    try:
        out = {"column": col, "kind": spec.get("kind", "histogram")}
        # raw side (column may have been dropped/renamed -> guard)
        out["raw"] = viz.chart_data(raw, spec) if col in raw.columns else None
        out["current"] = viz.chart_data(cur, spec) if col in cur.columns else None
        if out["raw"] is None and out["current"] is None:
            raise TransformError(f"Column '{col}' is not present in either version.")
        out["overlay"] = viz.compare_overlay(
            raw if col in raw.columns else None,
            cur if col in cur.columns else None,
            spec,
        )
        return out
    except TransformError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/datasets/{job_id}/viz/ask")
def viz_ask(job_id: str, req: VisualAskRequest, db: Session = Depends(get_db)):
    """
    Natural-language analytics question -> validated metric/chart spec (AI).
    The result is then computed by /viz/metric or /viz/chart, so the numbers are
    always computed locally even though the AI only picks the spec.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return ask_visual(job, db, req.question)


@router.post("/datasets/{job_id}/transform/assistant")
def transform_assistant(job_id: str, req: AssistantRequest, db: Session = Depends(get_db)):
    """
    Unified AI: scans the current dataset, classifies intent, and routes to the
    right handler — transform proposal, row count, chart spec, advice, or a plain
    answer — so the UI can act on the result directly.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return assistant(job, req.prompt, db)


@router.post("/datasets/{job_id}/transform/chat")
def transform_chat(job_id: str, req: ChatTransformRequest, db: Session = Depends(get_db)):
    """
    Conversational transform: send the chat history, get back a confirmation, a real
    2-row before/after preview, and a validated plan (not applied until the user approves).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    return chat_transform(job, db, messages)


# ── Dashboard (before/after) ──────────────────────────────────────────────
@router.get("/datasets/{job_id}/viz/dashboard")
def viz_dashboard(job_id: str, db: Session = Depends(get_db)):
    """
    Side-by-side raw-vs-current dashboard payload: top-line KPIs (rows,
    columns, missing %, duplicates, memory) plus a per-column comparison table
    with added/removed columns flagged. Powers the Dashboard tab in the UI.
    """
    from app.services.versioning_service import load_active_dataframe
    from app.services.storage import storage
    from app.services.file_reader import read_dataframe
    from app.services.dashboard_service import dashboard

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    raw = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
    current = load_active_dataframe(job, db)
    return dashboard(raw, current)


# ── Data drift detection ─────────────────────────────────────────────────
@router.post("/drift/compare")
async def drift_compare(
    reference: UploadFile = File(...),
    new: UploadFile = File(...),
):
    """
    Compare TWO uploaded datasets for distribution drift. The 'reference' is
    typically the training/baseline data; 'new' is recent production data.
    Returns per-column drift verdicts (PSI, KS, severity) plus a summary.
    Standalone — does not require a job; lets users check any two datasets.
    """
    from app.services.file_reader import read_dataframe
    from app.services.drift_service import detect_drift
    from pathlib import Path

    def _ext(fn: str) -> str:
        return Path(fn or "").suffix.lstrip(".").lower() or "csv"

    try:
        ref_bytes = await reference.read()
        new_bytes = await new.read()
        ref_df = read_dataframe(ref_bytes, _ext(reference.filename))
        new_df = read_dataframe(new_bytes, _ext(new.filename))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Could not read uploaded files: {e}")
    try:
        return detect_drift(ref_df, new_df)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Drift computation failed: {e}")
