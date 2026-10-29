# Integrating Step 7 — exact patches

This module is wired to PrePro Auto's real interfaces and validated end-to-end
against the actual engine (recipe compiled from a live `TransformationLog`,
leakage-safe per-fold refit, training in original target units, and
chaining/service/predict/export/drift all exercised). Drop the files in and make
four small edits. Nothing in your existing code changes behaviour.

## 1. Files to copy in (all new — none overwrite yours)

```
app/ml/                       ← the engine package (new)
app/services/ml_service.py    ← orchestration + run registry (new)
app/api/routes/ml.py          ← FastAPI routes (new)
app/web/workbench_ml.html     ← the Step 7 UI (new)
prepro_auto/_ml.py            ← notebook bridge (new)
tests/test_ml_problem.py
tests/test_ml_leakage.py
tests/test_ml_recipe.py
tests/test_ml_trainer.py
```

## 2. Mount the API routes — `app/api/router.py`

```python
from app.api.routes import health, datasets, decisions, execution, export, transform
from app.api.routes import ml                      # add

api_router = APIRouter()
# ...existing includes...
api_router.include_router(ml.router)               # add  -> mounts /api/v1/ml/*
```

## 3. Serve the Step 7 page — `app/main.py`

Right beside the existing `@app.get("/workbench")`:

```python
@app.get("/train", include_in_schema=False)
def train_ui():
    """Serve the Step 7 model-training page."""
    return FileResponse(_WEB_DIR / "workbench_ml.html", headers=_NO_CACHE)
```

Open it as `/train?job=<job_id>`. (The notebook `Session.url` already carries the
job id; point the workbench's "Train" button at `/train?job=` + the same id.)

## 4. Expose `train` + attach chaining — notebook layer

At the **bottom of `app/notebook.py`** (where `Session` is
defined):

```python
from prepro_auto._ml import register_chaining
register_chaining(Session)            # adds Session.train(...)
```

In **`prepro_auto/__init__.py`**, add a thin re-export and list it in `__all__`:

```python
def train(data, target, **kwargs):
    """Train a leakage-safe model. `data` may be a Session, a
    cleaned DataFrame, or a file path. See prepro_auto._ml.train."""
    from prepro_auto._ml import train as _train
    return _train(data, target, **kwargs)

__all__ = ["launch", "launch_file", "Session", "set_api_key", "train"]
```

That is the whole wiring. `session.train(...)` defaults to trusted input.
Pass `mode="strict"` to replay the supported recipe from raw data inside each
fold; a bare DataFrame or file path is treated as trusted input.

## 5. Dependencies

The engine needs only what you already ship: `scikit-learn`, `pandas`, `numpy`,
`scipy`, plus `joblib` (bundled with scikit-learn). Optional, auto-detected:

```
# stronger tabular models (the best installed one is used; else sklearn HGB)
lightgbm>=4.0        # or xgboost>=2.0 / catboost>=1.2
# cross-runtime export (only for fmt="onnx")
skl2onnx>=1.16
```

`requirements-ml.txt` lists these (extras commented out).

## Notes

* **Run registry.** `ml_service._RUNS` is process-local for this beta. To persist
  runs across restarts, save the bundle via `app.services.storage.storage` and add
  a small `MLRun` row next to your snapshots; swap the two `_RUNS` reads/writes.
* **Exports** land in `./storage/ml_exports/`. The standalone scorer (`fmt=pipeline`)
  has no `prepro_auto` dependency — just joblib + pandas — so it deploys anywhere.
* **Two preprocessing artifacts, by design.** Your existing `export_pipeline_code`
  (transform-only, all-rows `_fitted`) stays as the faithful *cleaning* reproducer.
  The model bundle carries its own preprocessing compiled from the recipe and
  re-fit on the training data — that is the leakage-safe one used for prediction.
* **LLM.** Narration uses your `app.services.llm_client.llm.complete_json`. With no
  provider configured it falls back to a deterministic template; training never
  depends on it.
