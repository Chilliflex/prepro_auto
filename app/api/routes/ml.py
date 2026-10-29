"""ML pipeline routes.

Mounted under the API prefix by app/api/router.py, giving /api/v1/ml/...:

  POST /ml/split/{job_id}              phase 1: the split preview, nothing is fit
  POST /ml/candidates/{job_id}         phase 2: catalog models scored for this dataset
  POST /ml/tuning/{job_id}             phase 3: the search plan, spaces adapted to the data
  POST /ml/runs/{run_id}/select        phase 4: evaluate the chosen champion (the single test read)
  POST /ml/ai/plan/{job_id}            C1: LLM proposes a plan; the server validates every field
  POST /ml/suggest/{job_id}            DEPRECATED: pre-phase suggestion; use /ml/candidates
  POST /ml/train/session/{job_id}      leakage-safe training from a cleaning job
  POST /ml/train/upload                training on an uploaded cleaned dataset
  GET  /ml/runs/{run_id}               full report (leaderboard, metrics, leakage)
  POST /ml/runs/{run_id}/predict       test playground (runs the full pipeline)
  GET  /ml/runs/{run_id}/export        download joblib | pipeline | onnx
  POST /ml/runs/{run_id}/drift         drift on the model's input features

To enable, add to app/api/router.py:
    from app.api.routes import ml
    api_router.include_router(ml.router)
"""
from __future__ import annotations

import io
import json
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.session import get_db
from app.models.job import PipelineJob
from app.ml.types import ProblemType, TrainSpec
from app.services import ml_service

log = get_logger(__name__)
router = APIRouter(prefix="/ml", tags=["ml"])


class SpecBody(BaseModel):
    target: str
    feature_columns: Optional[list[str]] = None
    business_goal: Optional[str] = None
    problem_type: Optional[ProblemType] = None
    primary_metric: Optional[str] = None
    models: Optional[list[str]] = None
    test_size: float = Field(0.2, gt=0.05, lt=0.6)
    cv_folds: int = Field(5, ge=2, le=10)
    refit_on_full: bool = True
    explain: bool = False
    tuning: str = Field("none", pattern="^(none|auto|random|grid|halving|optuna)$")
    tuning_iter: int = Field(25, ge=1, le=100)
    custom_models: Optional[list[dict]] = None
    # b6+ real-world rigor
    time_column: Optional[str] = None        # temporal split (no future->past leak)
    group_column: Optional[str] = None       # grouped split (no entity straddling)
    calibrate: bool = False                  # ship calibrated probabilities
    importance: bool = False                 # permutation feature importance on holdout
    tune_threshold: bool = False             # binary: F1-optimal decision threshold
    random_state: int = 42                   # same seed => same split, every time
    # Phase 1 choice. "strict" replays the cleaning recipe from the RAW upload and
    # re-fits it per fold; "trusted" trains on the prepared frame as-is. The RUN
    # honours this, not just the previews.
    training_mode: str = Field("strict", pattern="^(strict|trusted)$")
    # Phase 4 choice. "cv" auto-selects the CV winner and evaluates it in one
    # call; "manual" returns the CV-only leaderboard and waits for
    # POST /ml/runs/{run_id}/select before any test row is read.
    selection: str = Field("cv", pattern="^(cv|manual)$")
    # Forecasting (time-series, T7): predict the target `forecast_horizon`
    # steps ahead. Needs a time column (auto-filled from the Time Index stage
    # on time-series jobs). Persistence is always scored as a baseline;
    # forecast_baseline_col adds a physics-estimate column; clip_min/max
    # bound predictions inside the SHIPPED pipeline.
    forecast_horizon: Optional[int] = Field(None, ge=1, le=100_000)
    forecast_baseline_col: Optional[str] = None
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None

    def to_spec(self) -> TrainSpec:
        # training_mode and selection steer the service, not the engine's TrainSpec.
        payload = {k: v for k, v in self.model_dump().items()
                   if k not in ("training_mode", "selection")}
        return TrainSpec(**payload)


def _df_from_upload(file: UploadFile) -> pd.DataFrame:
    raw = file.file.read()
    name = (file.filename or "").lower()
    if name.endswith((".parquet", ".pq")):
        return pd.read_parquet(io.BytesIO(raw))
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        return pd.read_excel(io.BytesIO(raw))
    if name.endswith((".json", ".jsonl", ".ndjson")):
        return pd.read_json(io.BytesIO(raw), lines=name.endswith(("jsonl", "ndjson")))
    # CSV with encoding fallbacks (mirrors the product's file_reader tolerance)
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8", errors="replace")


@router.get("/catalog")
def catalog():
    """Every selectable model, grouped by category, for the searchable picker.

    Split by task (classification vs regression) because the estimators differ.
    Each model is tagged: `builtin` (a recommended default), `requires` (an
    optional pip library) and `available` (whether that library is installed).
    Also returns the hyperparameter-tuning strategies and the install hint.
    """
    from app.ml.model_zoo import ML_EXTRA_HINT, catalog_descriptors

    return {
        "classification": catalog_descriptors(ProblemType.BINARY),
        "regression": catalog_descriptors(ProblemType.REGRESSION),
        "tuning_options": [
            {"id": "none", "label": "None — model defaults (fastest)", "needs": None},
            {"id": "auto", "label": "Auto — grid when the space fits the budget, randomized otherwise", "needs": None},
            {"id": "random", "label": "Randomized search (scikit-learn)", "needs": None},
            {"id": "grid", "label": "Grid search — exhaustive (scikit-learn)", "needs": None},
            {"id": "halving", "label": "Successive halving — fast (scikit-learn)", "needs": None},
            {"id": "optuna", "label": "Bayesian / Optuna", "needs": "optuna"},
        ],
        "install_hint": ML_EXTRA_HINT,
        "tuning_note": ("Search strategies use scikit-learn, which ships with "
                        "prepro-auto — nothing extra to install. Optuna (Bayesian) "
                        "needs `pip install optuna`. The boosted-tree models "
                        f"(XGBoost/LightGBM/CatBoost) and ONNX export need `{ML_EXTRA_HINT}`."),
    }


@router.get("/estimators")
def estimator_catalog():
    """Search metadata for installed sklearn estimators and optional boosters."""
    from app.ml.estimator_catalog import custom_estimator_catalog
    return {"estimators": custom_estimator_catalog(),
            "scope": "Supervised scikit-learn estimators and supported XGBoost, LightGBM and CatBoost wrappers. Required constructor arguments must be supplied as JSON."}


class EstimatorCheckBody(BaseModel):
    estimator: str = Field(min_length=3, max_length=300)
    params: dict = Field(default_factory=dict)
    task: str | None = Field(None, pattern="^(classification|regression)$")


@router.post("/estimators/validate")
def validate_estimator(body: EstimatorCheckBody):
    from app.ml.estimator_catalog import validate_custom_estimator
    try:
        return validate_custom_estimator(body.estimator, body.params, body.task)
    except ValueError as e:
        return {"ok": False, "reason": str(e)}


@router.get("/columns/{job_id}")
def columns(job_id: str, db: Session = Depends(get_db)):
    """Columns (name + dtype) of the job's current cleaned data — for the target
    picker. Reflects the ACTIVE version, so renames/drops/encodes and undo/redo
    are already applied. Sent no-store so the picker never shows stale columns."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        cols = ml_service.current_columns(job_id)
    except Exception as e:
        raise HTTPException(400, str(e))
    return JSONResponse(content={"columns": cols}, headers={"Cache-Control": "no-store"})


@router.post("/columns/upload")
def columns_upload(file: UploadFile = File(...)):
    """Columns (name + dtype) of an uploaded cleaned file — for the target picker
    on the upload path, before training."""
    try:
        df = _df_from_upload(file)
        return {"columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns]}
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/split/{job_id}")
def split_preview(job_id: str, body: SpecBody, db: Session = Depends(get_db)):
    """Phase 1 - the split this run will use, computed without fitting anything.

    Returns the real partition (same seed, same code as training), the target
    distribution on each side, the cross-validation fold plan, the leakage scan,
    and which feature columns each training mode can actually see.
    """
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        return ml_service.split_preview_from_job(job_id, body.to_spec(), db, body.training_mode)
    except ValueError as e:
        # A configuration that cannot produce a valid split is the user's to fix,
        # and the message says how.
        raise HTTPException(422, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))


@router.post("/candidates/{job_id}")
def candidates(job_id: str, body: SpecBody, db: Session = Depends(get_db)):
    """Phase 2 - every catalog model scored against this dataset's TRAINING
    partition (the same split Phase 1 previewed), ranked, with the factor
    arithmetic behind each score. Nothing is fit."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        return ml_service.candidates_from_job(job_id, body.to_spec(), db,
                                              training_mode=body.training_mode)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))


@router.post("/tuning/{job_id}")
def tuning_plan(job_id: str, body: SpecBody, db: Session = Depends(get_db)):
    """Phase 3 - the hyperparameter search each selected model will get: spaces
    adapted to this dataset's measured training partition (every adaptation
    says why), the resolved search method, and the cost in fits. Nothing is fit;
    the trainer runs the same functions, so the plan is a promise."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        return ml_service.tuning_plan_from_job(job_id, body.to_spec(), db,
                                               training_mode=body.training_mode)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))


@router.post("/suggest/{job_id}", deprecated=True)
def suggest(job_id: str, body: SpecBody, db: Session = Depends(get_db)):
    """DEPRECATED - the pre-phase single-shot suggestion. Kept working for old
    clients; use POST /ml/candidates/{job_id} instead, which scores the whole
    catalog against the Phase-1 training partition with the factor arithmetic
    shown (this endpoint reasons about the full dataset, test rows included)."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        return ml_service.suggest_from_job(job_id, body.to_spec(), db)
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/train/session/{job_id}")
def train_session(job_id: str, body: SpecBody, db: Session = Depends(get_db)):
    """Train from the session in the chosen mode. selection="manual" returns the
    Phase-4 CV-only leaderboard (test set unread) for /ml/runs/{run_id}/select;
    the default auto-selects the CV winner and evaluates it once."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    try:
        return ml_service.train_from_session(job_id, body.to_spec(), db,
                                             training_mode=body.training_mode,
                                             selection=body.selection)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))


class AIPlanBody(BaseModel):
    instruction: str = Field(..., min_length=3, max_length=2000)
    target: str | None = Field(None, max_length=200)


@router.post("/ai/plan/{job_id}")
def ai_plan(job_id: str, body: AIPlanBody, db: Session = Depends(get_db)):
    """C1 - the AI trainer's PLANNING step. The LLM reads computed facts about
    the current dataset and proposes the same fields a person fills in by hand;
    the server validates every one against the real data (corrections are
    listed, a hallucinated column is refused with suggestions). Nothing is fit,
    no test row is read — the run happens through the ordinary phased
    endpoints after the user approves. Responds 200 with ok:false + reason when
    the LLM is unconfigured or the plan is unusable (matching the assistant's
    conventions)."""
    if db.get(PipelineJob, job_id) is None:
        raise HTTPException(404, f"Job {job_id} not found.")
    from app.services import ml_ai_service
    try:
        return ml_ai_service.propose_training_plan(job_id, db, body.instruction, body.target)
    except Exception as e:
        raise HTTPException(400, str(e))


class SelectBody(BaseModel):
    # None confirms the CV winner; an id overrides it (recorded as user-selected).
    model_id: Optional[str] = None


@router.post("/runs/{run_id}/select")
def select_champion(run_id: str, body: SelectBody):
    """Phase 4, step 2: evaluate the chosen candidate — the single read of this
    run's test partition. A second selection is refused (409): evaluating
    another model against the same rows would turn the test set into a
    validation set."""
    try:
        return ml_service.select_champion(run_id, body.model_id)
    except ml_service.RunEvaluated as e:
        raise HTTPException(409, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/train/upload")
def train_upload(file: UploadFile = File(...), spec_json: str = Body(...)):
    try:
        df = _df_from_upload(file)
        spec = SpecBody(**json.loads(spec_json)).to_spec()
        return ml_service.train_from_upload(df, spec)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    try:
        return JSONResponse(content=json.loads(ml_service.get_report_json(run_id)))
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")


@router.post("/runs/{run_id}/predict")
def predict(run_id: str, records: list[dict] = Body(..., embed=True)):
    try:
        return ml_service.predict(run_id, records)
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get("/runs/{run_id}/export")
def export(run_id: str, fmt: str = Query("joblib", pattern="^(joblib|pipeline|onnx|train_script|forecast_html)$")):
    try:
        out = ml_service.export(run_id, fmt)
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")
    except Exception as e:
        raise HTTPException(400, str(e))
    path = out["path"]
    return FileResponse(path, filename=path.split("/")[-1])


@router.get("/runs/{run_id}/contract")
def contract(run_id: str):
    """The model input contract, introspected from the SHIPPED artifact:
    exactly which raw columns the pkl requires, their dtypes, the
    preprocessing each flows through inside the pipeline, and (when the run
    computed it) each column's permutation importance normalised to 0–1."""
    try:
        return ml_service.get_contract(run_id)
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")


class PruneBody(BaseModel):
    threshold: float = Field(gt=0, lt=1)
    apply: bool = False


@router.post("/runs/{run_id}/prune")
def prune(run_id: str, body: PruneBody, db=Depends(get_db)):
    """Drop features below a normalised-importance threshold and re-run the
    champion's CV on the kept set — a CV-ONLY before/after comparison (no
    test read). apply=true trains the pruned configuration as a NEW sealed
    run and registers it."""
    try:
        return ml_service.prune_features(run_id, body.threshold, db,
                                         apply=body.apply)
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/runs/{run_id}/drift")
def drift(run_id: str, file: UploadFile = File(...)):
    try:
        new_df = _df_from_upload(file)
        return ml_service.model_input_drift(run_id, new_df)
    except ml_service.RunPending as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"Unknown run_id '{run_id}'.")
    except Exception as e:
        raise HTTPException(400, str(e))
