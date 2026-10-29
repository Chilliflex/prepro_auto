# PrePro Auto — Project Reference

> Generated from the checked-in source. Refresh after changing Python code with `python scripts/generate_project_reference.py`.

## How the project works

```text
Browser / notebook / CLI
        |
FastAPI routes (app/api/routes) -> services (app/services) -> preprocessing / ML engines
        |                                  |
SQLite metadata + local storage       versioned Parquet snapshots + exported artifacts
```

### Core data contracts

- **Raw upload**: the original file, retained so strict training and reproducible exports can start from source data.
- **Active snapshot**: the current DataFrame version; the UI and `Session.df` both read this.
- **Decision / transformation log**: an approved action with its parameters and source snapshot version.
- **Recipe**: an unfitted, leakage-safe transformation plan rebuilt from the log for model training.
- **Model artifact**: one fitted sklearn pipeline plus metadata, so inference receives raw feature records and applies identical preprocessing.

## Folder map

### Repository root

- `README.md` — Public installation, quickstart, and product guide.
- `ROADMAP.md` — Delivered and planned product work.
- `CHANGELOG.md` — User-visible change history.
- `pyproject.toml` — Package metadata, dependencies, extras, console command, and bundled assets.
- `requirements.txt` — Compatibility dependency list for local development.
- `Dockerfile` — Container image build instructions.
- `docker-compose.yml` — Optional multi-container local deployment.
- `pytest.ini` — Pytest discovery and test settings.
- `MANIFEST.in` — Files included in source distributions.
- `examples/notebook_example.py` — Runnable notebook-style usage example.

### `app/`

Supporting package.

- `app/__init__.py`

### `app/api/`

HTTP boundary: validates requests and delegates to services.

- `app/api/__init__.py`
- `app/api/router.py`

### `app/api/routes/`

HTTP endpoint modules: validate request bodies, map errors to HTTP responses, and call services.

- `app/api/routes/__init__.py`
- `app/api/routes/datasets.py`
- `app/api/routes/decisions.py`
- `app/api/routes/execution.py`
- `app/api/routes/export.py`
- `app/api/routes/forecasts.py`
- `app/api/routes/foundation.py`
- `app/api/routes/health.py`
- `app/api/routes/ml.py`
- `app/api/routes/templates.py`
- `app/api/routes/transform.py`
- `app/api/routes/weather.py`

### `app/core/`

Application configuration, logging, and resource limits.

- `app/core/__init__.py`
- `app/core/config.py`
- `app/core/logging.py`
- `app/core/memory.py`

### `app/db/`

SQLAlchemy engine/session lifecycle.

- `app/db/__init__.py`
- `app/db/session.py`

### `app/foundation/`

Supporting package.

- `app/foundation/__init__.py`

### `app/foundation/fake/`

Supporting package.

- `app/foundation/fake.py`

### `app/foundation/port/`

Supporting package.

- `app/foundation/port.py`

### `app/foundation/scoring/`

Supporting package.

- `app/foundation/scoring.py`

### `app/foundation/timesfm_adapter/`

Supporting package.

- `app/foundation/timesfm_adapter.py`

### `app/foundation/windows/`

Supporting package.

- `app/foundation/windows.py`

### `app/main/`

FastAPI application assembly, lifecycle, and web-asset routes.

- `app/main.py`

### `app/ml/`

Leakage-safe training, forecasting, evaluation, and model export.

- `app/ml/__init__.py`
- `app/ml/candidates.py`
- `app/ml/contract.py`
- `app/ml/encoders.py`
- `app/ml/estimator_catalog.py`
- `app/ml/evaluation.py`
- `app/ml/export.py`
- `app/ml/forecast.py`
- `app/ml/inference.py`
- `app/ml/leakage.py`
- `app/ml/metrics.py`
- `app/ml/model_zoo.py`
- `app/ml/narrate.py`
- `app/ml/problem.py`
- `app/ml/recipe.py`
- `app/ml/split.py`
- `app/ml/train_script_export.py`
- `app/ml/trainer.py`
- `app/ml/tuning.py`
- `app/ml/types.py`

### `app/models/`

Persistent database entities and their relationships.

- `app/models/__init__.py`
- `app/models/decision.py`
- `app/models/forecast.py`
- `app/models/foundation_run.py`
- `app/models/job.py`
- `app/models/ml_run.py`
- `app/models/snapshot.py`

### `app/notebook/`

Supporting package.

- `app/notebook.py`

### `app/preprocessing/`

Pure data profiling, cleaning, type, and time-series algorithms.

- `app/preprocessing/__init__.py`
- `app/preprocessing/abbreviations.py`
- `app/preprocessing/correlation.py`
- `app/preprocessing/encoding.py`
- `app/preprocessing/imputation.py`
- `app/preprocessing/missing_values.py`
- `app/preprocessing/outliers.py`
- `app/preprocessing/profiler.py`
- `app/preprocessing/scaling.py`
- `app/preprocessing/semantics.py`
- `app/preprocessing/time_index.py`
- `app/preprocessing/transforms.py`
- `app/preprocessing/ts_cleaning.py`
- `app/preprocessing/ts_features.py`
- `app/preprocessing/ts_physics.py`
- `app/preprocessing/ts_quality.py`
- `app/preprocessing/type_inference.py`

### `app/schemas/`

Supporting package.

- `app/schemas/__init__.py`

### `app/schemas/decision/`

Supporting package.

- `app/schemas/decision.py`

### `app/schemas/execution/`

Supporting package.

- `app/schemas/execution.py`

### `app/schemas/job/`

Supporting package.

- `app/schemas/job.py`

### `app/services/`

Application workflows: storage, versions, decisions, exports, and integrations.

- `app/services/__init__.py`
- `app/services/cfsv2_source.py`
- `app/services/dashboard_service.py`
- `app/services/dataset_inspector.py`
- `app/services/decision_alternatives.py`
- `app/services/decision_evidence.py`
- `app/services/drift_service.py`
- `app/services/encoding_service.py`
- `app/services/execution_service.py`
- `app/services/export_service.py`
- `app/services/file_reader.py`
- `app/services/filter_intent.py`
- `app/services/forecast_service.py`
- `app/services/foundation_forecast_service.py`
- `app/services/llm_client.py`
- `app/services/llm_transform_service.py`
- `app/services/missing_value_service.py`
- `app/services/ml_ai_service.py`
- `app/services/ml_service.py`
- `app/services/outlier_service.py`
- `app/services/plot_html_service.py`
- `app/services/privacy.py`
- `app/services/profiling_service.py`
- `app/services/scaling_service.py`
- `app/services/storage.py`
- `app/services/template_service.py`
- `app/services/time_index_service.py`
- `app/services/transform_service.py`
- `app/services/ts_feature_service.py`
- `app/services/ts_physics_service.py`
- `app/services/versioning_service.py`
- `app/services/visualization_service.py`
- `app/services/weather_service.py`

### `app/web/`

Browser workbench assets; workbench.html is the complete UI.

- `app/web/__init__.py`

### `app/workers/`

Optional Celery background-task entry points.

- `app/workers/__init__.py`
- `app/workers/celery_app.py`
- `app/workers/tasks.py`

### `prepro_auto/`

Public Python package: CLI, notebook session and ML wrappers.

- `prepro_auto/__init__.py`
- `prepro_auto/_ml.py`
- `prepro_auto/_phases.py`
- `prepro_auto/cli.py`

### `scripts/`

Maintenance and documentation-generation utilities, not runtime package code.

- `scripts/compare_house_training.py`
- `scripts/generate_guide_pdf.py`
- `scripts/generate_models_guide_pdf.py`
- `scripts/generate_project_reference.py`
- `scripts/generate_technical_guide_pdf.py`

### `sdk/prepro_auto_client/`

Small Python client SDK for calling the REST API.

- `sdk/prepro_auto_client/__init__.py`

### `tests/`

Automated regression and safety tests; test methods specify expected behaviour.

- `tests/__init__.py`
- `tests/conftest.py`
- `tests/test_ai_transform_expression.py`
- `tests/test_debug_settings.py`
- `tests/test_decision_alternatives.py`
- `tests/test_decision_evidence.py`
- `tests/test_estimator_picker.py`
- `tests/test_eval_over_rows.py`
- `tests/test_export_fidelity.py`
- `tests/test_expression_evaluate.py`
- `tests/test_file_reader_formats.py`
- `tests/test_foundation_adapter.py`
- `tests/test_foundation_pure.py`
- `tests/test_foundation_service.py`
- `tests/test_group_aggregate.py`
- `tests/test_guided_training.py`
- `tests/test_llm_settings.py`
- `tests/test_ml_catalog.py`
- `tests/test_ml_enhancements.py`
- `tests/test_ml_leakage.py`
- `tests/test_ml_persistence.py`
- `tests/test_ml_problem.py`
- `tests/test_ml_recipe.py`
- `tests/test_ml_trainer.py`
- `tests/test_notebook_live_bridge.py`
- `tests/test_notebook_phases.py`
- `tests/test_notebook_sync.py`
- `tests/test_numeric_text_training.py`
- `tests/test_pipeline_schema_guard.py`
- `tests/test_privacy.py`
- `tests/test_reproducibility.py`
- `tests/test_time_index.py`
- `tests/test_torch_preload.py`
- `tests/test_train_ai.py`
- `tests/test_train_candidates.py`
- `tests/test_train_evaluation.py`
- `tests/test_train_script_export.py`
- `tests/test_train_selection.py`
- `tests/test_train_split.py`
- `tests/test_train_tuning.py`
- `tests/test_ts_cleaning.py`
- `tests/test_ts_eval_ui.py`
- `tests/test_ts_features.py`
- `tests/test_ts_forecast.py`
- `tests/test_ts_forecast_store.py`
- `tests/test_ts_parity.py`
- `tests/test_ts_physics.py`
- `tests/test_ts_quality.py`
- `tests/test_ts_templates.py`
- `tests/test_ts_weather.py`
- `tests/test_ui_checks.py`
- `tests/test_viz_chart_kinds.py`
- `tests/test_week1.py`
- `tests/test_week10.py`
- `tests/test_week11.py`
- `tests/test_week12.py`
- `tests/test_week13.py`
- `tests/test_week2.py`
- `tests/test_week3.py`
- `tests/test_week4.py`
- `tests/test_week5.py`
- `tests/test_week6.py`
- `tests/test_week7.py`
- `tests/test_week8.py`
- `tests/test_week9.py`
- `tests/test_workbench_quality.py`

### Supporting files and assets

#### `docs/`

User and developer documentation, reference data, screenshots, and guides.

- `docs/ARCHITECTURE.md`
- `docs/Bengaluru_House_Data_clean.csv`
- `docs/complete_workflow.gif`
- `docs/INTEGRATION.md`
- `docs/main.tex`
- `docs/PrePro_Auto_Complete_Guide.pdf`
- `docs/assets/prepro-auto-overview.png`
- `docs/PROJECT_REFERENCE.md`
- `docs/screenshots/Clean.png`
- `docs/screenshots/Profile.png`
- `docs/screenshots/Result.png`
- `docs/screenshots/Train_Data_Source.png`
- `docs/screenshots/Train_Export.png`
- `docs/screenshots/Train_Leaderboard.png`
- `docs/screenshots/Train_Setup.png`
- `docs/screenshots/Train_Test_Playground.png`
- `docs/screenshots/Transform_AI_Assistant.png`
- `docs/screenshots/Transform_Dashboard(Before and After).png`
- `docs/screenshots/Transform_Data_Drift.png`
- `docs/screenshots/Transform_Experssion(Advance).png`
- `docs/screenshots/Transform_Preset_Operation.png`
- `docs/screenshots/Transform_Visualization.png`
- `docs/screenshots/Upload.png`
- `docs/screenshots/View Dataset.png`
- `docs/STEP_7_TRAIN_GUIDE.md`
- `docs/TIMESFM_PLAN.html`

#### `examples/`

Runnable examples and demonstration notebooks/media.

- `examples/Bengaluru_House_Data.csv`
- `examples/Bengaluru_House_Prices_Workflow.mp4`
- `examples/BHP.ipynb`
- `examples/prepro_auto.db`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/012c3f18-a9e9-4a10-9afd-9ff406c7758b.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/0b1f6406-165d-435b-b4db-09f3c5b5d9e3.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/13f006c3-61b2-403a-82d0-a637470b81ed.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/1d70f620-1eb3-4123-8248-7c414c113cb2.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/2bc2a968-0363-4ea3-aa92-585639a9012a.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/2d3feb46-9da5-4cb0-add7-a73995dceff0.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/31d4d16c-6ec0-4a28-9adb-ad00d9898bf3.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/46f44434-3209-47b5-9d5a-a394af963c3a.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/772b8838-0448-4167-912a-29f7ce885311.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/7ad4116c-73eb-450b-94ce-2aebf254e5c5.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/90e27baf-dd66-4017-ba65-b0d3c50caecf.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/a72346d6-d608-42c2-93f4-e7e712872605.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/ab5b09ef-a8f3-4ffb-9551-dcbc061a0801.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/b7098907-c298-41a3-a2e0-e95874eb8ed5.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/c3fdcd96-56c3-4a24-9c55-897be61c452f.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/ddeb0c14-e872-4462-8f7d-2e14f0ab6c81.json`
- `examples/storage/decision_evidence/4b005373-8d66-47cc-85e6-74b81886aead/e1a1861e-4ac1-406f-8ce4-6b26273db90d.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/0efebe98-b82e-4593-8c0e-d760e8b48ef7.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/1955c155-643f-422d-82f6-981480d6c6fd.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/1d1e88fd-e6ef-4b52-9dda-46bb8221249f.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/4278f80b-5819-4268-bfd5-7ebbf9df9dc9.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/4d78f5be-f947-4f43-9735-e76522fa8463.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/54e98fe5-b660-42e6-a823-539e72c48951.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/7aad318b-8a57-4938-8d66-af0a8e9a19c8.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/b98c2964-a891-4515-b769-118ac1144f7f.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/d920d247-a06a-4726-a688-3a169cbce4d5.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/e52e4609-863e-47f9-a461-abda1fa4facb.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/ef0d0a7d-2bf5-4d88-bf63-a13009864fd5.json`
- `examples/storage/decision_evidence/89133a50-281f-4bd2-8cfa-235f284d09f4/f855ba47-e375-4afb-a372-2b38722bb812.json`
- `examples/storage/ml_runs/26b772fa8d32414b9a682178bb61061d/bundle.joblib`
- `examples/storage/ml_runs/26b772fa8d32414b9a682178bb61061d/reference.parquet`
- `examples/storage/ml_runs/7edbba2dfc7149faac5f776851a46d56/bundle.joblib`
- `examples/storage/ml_runs/7edbba2dfc7149faac5f776851a46d56/reference.parquet`
- `examples/storage/ml_runs/a32780c2b4044ce1a046aa31c488211a/bundle.joblib`
- `examples/storage/ml_runs/a32780c2b4044ce1a046aa31c488211a/reference.parquet`
- `examples/storage/ml_runs/d50e9a0c86fa45069a5ae918bc715142/bundle.joblib`
- `examples/storage/ml_runs/d50e9a0c86fa45069a5ae918bc715142/reference.parquet`
- `examples/storage/raw/4b005373-8d66-47cc-85e6-74b81886aead.csv`
- `examples/storage/raw/89133a50-281f-4bd2-8cfa-235f284d09f4.csv`
- `examples/storage/raw/adb274c2-7e65-469a-8f4b-7c6e800e6b64.csv`
- `examples/storage/raw/bb3a121c-a5e5-4602-af81-ca2f1793a99f.csv`
- `examples/storage/raw/be12f18c-1312-4465-9c57-cc0b14892017.csv`
- `examples/storage/raw/cc0251dc-bc88-40fa-8c03-c2e289d49ace.csv`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v1.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v2.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v3.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v4.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v5.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v6.parquet`
- `examples/storage/snapshots/4b005373-8d66-47cc-85e6-74b81886aead/v7.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v1.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v2.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v3.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v4.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v5.parquet`
- `examples/storage/snapshots/89133a50-281f-4bd2-8cfa-235f284d09f4/v6.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v1.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v10.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v11.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v12.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v13.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v2.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v3.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v4.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v5.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v6.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v7.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v8.parquet`
- `examples/storage/snapshots/cc0251dc-bc88-40fa-8c03-c2e289d49ace/v9.parquet`

#### `app/web/`

Browser UI assets. `workbench.html` contains the browser controller and `vendor/` contains the offline Plotly bundle.

- `app/web/review.html`
- `app/web/vendor/plotly-basic.min.js`
- `app/web/workbench.html`

#### `sdk/`

SDK packaging metadata and example caller.


## Module and callable reference

### app

Supporting package.

#### `app/__init__.py`

PrePro Auto application package.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_preload_msvc_runtime` | `No external arguments` | `str` | Returns what was done: 'runtime' | 'torch' | 'skipped' | 'failed'.. |

**Signatures**

- `_preload_msvc_runtime() -> str`

### app.api

HTTP boundary: validates requests and delegates to services.

#### `app/api/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/api/router.py`

Aggregates all route modules into a single APIRouter that main.py mounts under the API_PREFIX (e.g.

No functions or classes; package marker or constants only.

### app.api.routes

HTTP endpoint modules: validate request bodies, map errors to HTTP responses, and call services.

#### `app/api/routes/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/api/routes/datasets.py`

Dataset routes: upload a file and inspect a job.

**HTTP endpoints**

- `POST '/upload'` → `upload_dataset`
- `GET '/{job_id}'` → `get_dataset`
- `GET '/{job_id}/preview'` → `preview_dataset`
- `POST '/{job_id}/profile'` → `profile_dataset_endpoint`
- `GET '/{job_id}/profile'` → `get_profile`
- `GET '/{job_id}/comparison'` → `dataset_comparison`
- `GET '/{job_id}/view'` → `view_dataset`
- `GET '/{job_id}/state'` → `get_state`
- `GET '/{job_id}/history'` → `get_history`
- `POST '/{job_id}/undo'` → `undo_step`
- `POST '/{job_id}/redo'` → `redo_step`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_extract_extension` | `filename` | `str` | Private helper used by this module's workflow. |
| `upload_dataset` | `file, domain, dataset_type, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `get_dataset` | `job_id, db` | `computed value` | Retrieves a computed or stored value for the caller. |
| `preview_dataset` | `job_id, rows, db` | `constructed/called value` | Load the stored raw file, parse it into a DataFrame, and return its shape plus a preview of the first `rows` rows. |
| `profile_dataset_endpoint` | `job_id, background, db` | `constructed/called value` | Run the statistical profiler on a dataset. |
| `get_profile` | `job_id, db` | `constructed/called value` | Retrieve a previously-computed profile.. |
| `dataset_comparison` | `job_id, db` | `computed value, dict payload` | Before/after comparison for the workbench. |
| `_json_cell` | `v` | `computed value, constructed/called value` | Make a single cell JSON-safe (numpy scalars -> python).. |
| `view_dataset` | `job_id, rows, offset, db` | `dict payload` | Live view of the dataset at the job's ACTIVE version (respects undo/redo). |
| `get_state` | `job_id, db` | `computed value` | Cheap polling endpoint: which version is active right now, and has the data changed since the caller last looked? The workbench polls this a few times a minute so that edits made from the notebook (session.update) show up in the open browser tab without a manual reload, and the notebook uses it to report what the UI has done. |
| `get_history` | `job_id, db` | `constructed/called value` | Snapshot history + undo/redo availability for the job.. |
| `undo_step` | `job_id, db` | `constructed/called value` | Move the active version back one step (undo).. |
| `redo_step` | `job_id, db` | `constructed/called value` | Move the active version forward one step (redo).. |

**Signatures**

- `_extract_extension(filename: str) -> str`
- `async upload_dataset(file: UploadFile = File(...), domain: str = Form(default='general'), dataset_type: str = Form(default='tabular'), db: Session = Depends(get_db)) -> Any`
- `get_dataset(job_id: str, db: Session = Depends(get_db)) -> Any`
- `preview_dataset(job_id: str, rows: int = 10, db: Session = Depends(get_db)) -> Any`
- `profile_dataset_endpoint(job_id: str, background: bool = False, db: Session = Depends(get_db)) -> Any`
- `get_profile(job_id: str, db: Session = Depends(get_db)) -> Any`
- `dataset_comparison(job_id: str, db: Session = Depends(get_db)) -> Any`
- `_json_cell(v: Any) -> Any`
- `view_dataset(job_id: str, rows: int = 25, offset: int = 0, db: Session = Depends(get_db)) -> Any`
- `get_state(job_id: str, db: Session = Depends(get_db)) -> Any`
- `get_history(job_id: str, db: Session = Depends(get_db)) -> Any`
- `undo_step(job_id: str, db: Session = Depends(get_db)) -> Any`
- `redo_step(job_id: str, db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/decisions.py`

Decision / stage routes.

**HTTP endpoints**

- `POST '/datasets/{job_id}/stages/time_index'` → `run_time_index`
- `POST '/datasets/{job_id}/stages/missing_values'` → `run_missing_values`
- `POST '/datasets/{job_id}/stages/outliers'` → `run_outliers`
- `POST '/datasets/{job_id}/stages/scaling'` → `run_scaling`
- `POST '/datasets/{job_id}/stages/correlation'` → `run_correlation`
- `POST '/datasets/{job_id}/stages/encoding'` → `run_encoding`
- `POST '/datasets/{job_id}/stages/ts_features'` → `run_ts_features`
- `POST '/datasets/{job_id}/stages/ts_physics'` → `run_ts_physics`
- `GET '/datasets/{job_id}/decisions'` → `list_decisions`
- `GET '/decisions/{decision_id}/evidence'` → `decision_evidence`
- `POST '/decisions/{decision_id}/approve'` → `approve_decision`
- `POST '/decisions/{decision_id}/override'` → `override_decision`
- `POST '/decisions/{decision_id}/skip'` → `skip_decision`
- `POST '/decisions/{decision_id}/drop-column'` → `drop_column_decision`
- `GET '/datasets/{job_id}/queue'` → `decision_queue_summary`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_now` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_summarise` | `job_id, stage, cards` | `StageRunResponse` | Private helper used by this module's workflow. |
| `run_time_index` | `job_id, time_column, auto_approve_threshold, db` | `constructed/called value` | Time-series jobs only (422 otherwise): detect/diagnose the time index and create the repair DecisionCards (parse → sort → dedupe → grid).. |
| `run_missing_values` | `job_id, auto_approve_threshold, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run_outliers` | `job_id, auto_approve_threshold, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run_scaling` | `job_id, auto_approve_threshold, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run_correlation` | `job_id, target_column, auto_approve_threshold, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run_encoding` | `job_id, target_column, auto_approve_threshold, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run_ts_features` | `job_id, auto_approve_threshold, db` | `constructed/called value` | Time-series jobs only (422 otherwise): propose lag features (PACF/ACF evidence), shift-by-1 rolling windows, and calendar/cyclical features.. |
| `WindSpeedLevel` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `PhysicsConfig` (class) | Constructor fields / methods below | Instance | Site facts the physics stage needs — the data cannot supply these.. |
| `run_ts_physics` | `job_id, config, auto_approve_threshold, db` | `constructed/called value` | Time-series jobs only: wind/solar physics features from site facts (hub height, coordinates, rated power …). |
| `list_decisions` | `job_id, stage, status_filter, db` | `constructed/called value` | Collects and returns the available records or options. |
| `_get_card` | `decision_id, db` | `DecisionCard` | Retrieves a computed or stored value for the caller. |
| `decision_evidence` | `decision_id, db` | `constructed/called value` | Real rows captured from the dataset version this card analysed.. |
| `approve_decision` | `decision_id, body, db` | `computed value` | Supporting operation used by this module's workflow. |
| `override_decision` | `decision_id, body, db` | `computed value` | Supporting operation used by this module's workflow. |
| `skip_decision` | `decision_id, db` | `computed value` | Supporting operation used by this module's workflow. |
| `drop_column_decision` | `decision_id, db` | `computed value` | Resolve a card by dropping its column entirely, regardless of the stage's recommendation. |
| `decision_queue_summary` | `job_id, db` | `dict payload` | HITL queue summary: counts of decisions per stage and per status, plus the overall pending count. |

**Signatures**

- `_now() -> Any`
- `_summarise(job_id: str, stage: str, cards: Any) -> StageRunResponse`
- `run_time_index(job_id: str, time_column: str | None = Query(None, description='Force a specific column as the time axis instead of the detected best candidate.'), auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_missing_values(job_id: str, auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_outliers(job_id: str, auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_scaling(job_id: str, auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_correlation(job_id: str, target_column: str | None = Query(None), auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_encoding(job_id: str, target_column: str | None = Query(None), auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_ts_features(job_id: str, auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `run_ts_physics(job_id: str, config: PhysicsConfig | None = None, auto_approve_threshold: float = Query(0.9, ge=0.0, le=1.0), db: Session = Depends(get_db)) -> Any`
- `list_decisions(job_id: str, stage: str | None = None, status_filter: DecisionStatus | None = Query(None, alias='status'), db: Session = Depends(get_db)) -> Any`
- `_get_card(decision_id: str, db: Session) -> DecisionCard`
- `decision_evidence(decision_id: str, db: Session = Depends(get_db)) -> Any`
- `approve_decision(decision_id: str, body: DecisionApprove | None = None, db: Session = Depends(get_db)) -> Any`
- `override_decision(decision_id: str, body: DecisionOverride, db: Session = Depends(get_db)) -> Any`
- `skip_decision(decision_id: str, db: Session = Depends(get_db)) -> Any`
- `drop_column_decision(decision_id: str, db: Session = Depends(get_db)) -> Any`
- `decision_queue_summary(job_id: str, db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/execution.py`

Execution / snapshot / audit routes.

**HTTP endpoints**

- `POST '/datasets/{job_id}/stages/{stage_name}/execute'` → `execute_stage_endpoint`
- `GET '/datasets/{job_id}/snapshots'` → `list_snapshots`
- `GET '/datasets/{job_id}/snapshots/{version}/preview'` → `preview_snapshot`
- `GET '/datasets/{job_id}/transformations'` → `list_transformations`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `execute_stage_endpoint` | `job_id, stage_name, db` | `constructed/called value` | Runs the requested workflow stage and returns its result. |
| `list_snapshots` | `job_id, db` | `constructed/called value` | Collects and returns the available records or options. |
| `preview_snapshot` | `job_id, version, rows, db` | `dict payload` | Supporting operation used by this module's workflow. |
| `list_transformations` | `job_id, db` | `constructed/called value` | Collects and returns the available records or options. |

**Signatures**

- `execute_stage_endpoint(job_id: str, stage_name: str, db: Session = Depends(get_db)) -> Any`
- `list_snapshots(job_id: str, db: Session = Depends(get_db)) -> Any`
- `preview_snapshot(job_id: str, version: int, rows: int = Query(10, ge=1, le=100), db: Session = Depends(get_db)) -> Any`
- `list_transformations(job_id: str, db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/export.py`

Export routes.

**HTTP endpoints**

- `GET '/datasets/{job_id}/export/data'` → `export_data`
- `GET '/datasets/{job_id}/export/audit'` → `export_audit`
- `GET '/datasets/{job_id}/export/pipeline'` → `export_pipeline`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_job_or_404` | `job_id, db` | `PipelineJob` | Private helper used by this module's workflow. |
| `_download` | `data, filename, media_type` | `Response` | Private helper used by this module's workflow. |
| `export_data` | `job_id, format, db` | `constructed/called value` | Serializes the selected data or model into an export format. |
| `export_audit` | `job_id, db` | `constructed/called value` | Serializes the selected data or model into an export format. |
| `export_pipeline` | `job_id, db` | `constructed/called value` | Serializes the selected data or model into an export format. |

**Signatures**

- `_job_or_404(job_id: str, db: Session) -> PipelineJob`
- `_download(data: bytes, filename: str, media_type: str) -> Response`
- `export_data(job_id: str, format: str = Query('csv', pattern='^(csv|parquet)$'), db: Session = Depends(get_db)) -> Any`
- `export_audit(job_id: str, db: Session = Depends(get_db)) -> Any`
- `export_pipeline(job_id: str, db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/forecasts.py`

Forecast store routes (time-series jobs).

**HTTP endpoints**

- `POST '/datasets/{job_id}/forecasts/issue'` → `issue`
- `POST '/datasets/{job_id}/forecasts/reconcile'` → `reconcile`
- `GET '/datasets/{job_id}/forecasts/accuracy'` → `accuracy`
- `GET '/datasets/{job_id}/forecasts/series'` → `series`
- `GET '/datasets/{job_id}/forecasts/series/export.html'` → `series_html`
- `POST '/datasets/{job_id}/forecasts/schedule'` → `schedule_start`
- `GET '/datasets/{job_id}/forecasts/schedule'` → `schedule_get`
- `DELETE '/datasets/{job_id}/forecasts/schedule'` → `schedule_stop`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `IssueBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ScheduleBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_wrap` | `fn` | `constructed/called value` | Private helper used by this module's workflow. |
| `issue` | `job_id, body, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `reconcile` | `job_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `accuracy` | `job_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `_runs_param` | `runs` | `list[str] | None` | Private helper used by this module's workflow. |
| `series` | `job_id, runs, join, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `series_html` | `job_id, runs, join, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `schedule_start` | `job_id, body, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `schedule_get` | `job_id` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `schedule_stop` | `job_id` | `constructed/called value` | Supporting operation used by this module's workflow. |

**Signatures**

- `_wrap(fn: Any, *args: Any) -> Any`
- `issue(job_id: str, body: IssueBody, db: Session = Depends(get_db)) -> Any`
- `reconcile(job_id: str, db: Session = Depends(get_db)) -> Any`
- `accuracy(job_id: str, db: Session = Depends(get_db)) -> Any`
- `_runs_param(runs: str | None) -> list[str] | None`
- `series(job_id: str, runs: str | None = Query(None, description='comma-separated run ids; default: all'), join: str = Query('latest', pattern='^(latest|lead:\\d+)$'), db: Session = Depends(get_db)) -> Any`
- `series_html(job_id: str, runs: str | None = Query(None), join: str = Query('latest', pattern='^(latest|lead:\\d+)$'), db: Session = Depends(get_db)) -> Any`
- `schedule_start(job_id: str, body: ScheduleBody, db: Session = Depends(get_db)) -> Any`
- `schedule_get(job_id: str) -> Any`
- `schedule_stop(job_id: str) -> Any`

#### `app/api/routes/foundation.py`

Zero-shot forecasting routes (TimesFM), time-series jobs.

**HTTP endpoints**

- `GET '/foundation/timesfm/status'` → `status`
- `POST '/datasets/{job_id}/foundation/timesfm/check'` → `check`
- `POST '/datasets/{job_id}/foundation/timesfm/runs'` → `start`
- `GET '/datasets/{job_id}/foundation/timesfm/runs'` → `runs`
- `GET '/datasets/{job_id}/foundation/timesfm/runs/{run_id}'` → `run`
- `GET '/datasets/{job_id}/foundation/timesfm/runs/{run_id}/export'` → `export`
- `POST '/datasets/{job_id}/foundation/timesfm/runs/{run_id}/issue'` → `issue`
- `DELETE '/datasets/{job_id}/foundation/timesfm/runs/{run_id}'` → `discard`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `CheckBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_wrap` | `fn` | `constructed/called value` | Private helper used by this module's workflow. |
| `_own` | `job_id, run_id, db` | `None` | Private helper used by this module's workflow. |
| `status` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `check` | `job_id, body, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `start` | `job_id, body, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `runs` | `job_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `run` | `job_id, run_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `export` | `job_id, run_id, fmt, db` | `constructed/called value` | Serializes the selected data or model into an export format. |
| `issue` | `job_id, run_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `discard` | `job_id, run_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |

**Signatures**

- `_wrap(fn: Any, *args: Any, **kw: Any) -> Any`
- `_own(job_id: str, run_id: str, db: Session) -> None`
- `status() -> Any`
- `check(job_id: str, body: CheckBody, db: Session = Depends(get_db)) -> Any`
- `start(job_id: str, body: CheckBody, db: Session = Depends(get_db)) -> Any`
- `runs(job_id: str, db: Session = Depends(get_db)) -> Any`
- `run(job_id: str, run_id: str, db: Session = Depends(get_db)) -> Any`
- `export(job_id: str, run_id: str, fmt: str = Query('csv', pattern='^(csv|html)$'), db: Session = Depends(get_db)) -> Any`
- `issue(job_id: str, run_id: str, db: Session = Depends(get_db)) -> Any`
- `discard(job_id: str, run_id: str, db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/health.py`

Health check route.

**HTTP endpoints**

- `GET '/health'` → `health`
- `GET '/system/limits'` → `system_limits`
- `GET '/system/llm'` → `system_llm`
- `POST '/system/llm/configure'` → `system_llm_configure`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `health` | `db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `system_limits` | `No external arguments` | `constructed/called value` | Live, machine-specific memory limits. |
| `system_llm` | `No external arguments` | `dict payload` | Report the available LLM providers and which one is active. |
| `LLMConfigureRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `LLMConfigureRequest.normalise_model` | `value` | `NoneType, computed value` | Supporting operation used by this module's workflow. |
| `system_llm_configure` | `req` | `computed value` | Set the active LLM provider + key AT RUNTIME (no server restart). |
| `_persist_to_env` | `provider, api_key, env_key_name, env_model_name, model` | `bool` | Update the provider, key, and effective model in an existing .env file. |

**Signatures**

- `health(db: Session = Depends(get_db)) -> Any`
- `system_limits() -> Any`
- `system_llm() -> Any`
- `normalise_model(cls: Any, value: Any) -> Any`
- `system_llm_configure(req: LLMConfigureRequest) -> Any`
- `_persist_to_env(provider: str, api_key: str, env_key_name: str, env_model_name: str, model: str) -> bool`

#### `app/api/routes/ml.py`

ML pipeline routes.

**HTTP endpoints**

- `GET '/catalog'` → `catalog`
- `GET '/estimators'` → `estimator_catalog`
- `POST '/estimators/validate'` → `validate_estimator`
- `GET '/columns/{job_id}'` → `columns`
- `POST '/columns/upload'` → `columns_upload`
- `POST '/split/{job_id}'` → `split_preview`
- `POST '/candidates/{job_id}'` → `candidates`
- `POST '/tuning/{job_id}'` → `tuning_plan`
- `POST '/suggest/{job_id}'` → `suggest`
- `POST '/train/session/{job_id}'` → `train_session`
- `POST '/ai/plan/{job_id}'` → `ai_plan`
- `POST '/runs/{run_id}/select'` → `select_champion`
- `POST '/train/upload'` → `train_upload`
- `GET '/runs/{run_id}'` → `get_run`
- `POST '/runs/{run_id}/predict'` → `predict`
- `GET '/runs/{run_id}/export'` → `export`
- `GET '/runs/{run_id}/contract'` → `contract`
- `POST '/runs/{run_id}/prune'` → `prune`
- `POST '/runs/{run_id}/drift'` → `drift`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `SpecBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `SpecBody.to_spec` | `No external arguments` | `TrainSpec` | Supporting operation used by this module's workflow. |
| `_df_from_upload` | `file` | `pd.DataFrame` | Private helper used by this module's workflow. |
| `catalog` | `No external arguments` | `dict payload` | Every selectable model, grouped by category, for the searchable picker. |
| `estimator_catalog` | `No external arguments` | `dict payload` | Search metadata for installed sklearn estimators and optional boosters.. |
| `EstimatorCheckBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `validate_estimator` | `body` | `constructed/called value, dict payload` | Checks inputs and raises or returns a clear validation result. |
| `columns` | `job_id, db` | `constructed/called value` | Columns (name + dtype) of the job's current cleaned data — for the target picker. |
| `columns_upload` | `file` | `dict payload` | Columns (name + dtype) of an uploaded cleaned file — for the target picker on the upload path, before training.. |
| `split_preview` | `job_id, body, db` | `constructed/called value` | Phase 1 - the split this run will use, computed without fitting anything. |
| `candidates` | `job_id, body, db` | `constructed/called value` | Phase 2 - every catalog model scored against this dataset's TRAINING partition (the same split Phase 1 previewed), ranked, with the factor arithmetic behind each score. |
| `tuning_plan` | `job_id, body, db` | `constructed/called value` | Phase 3 - the hyperparameter search each selected model will get: spaces adapted to this dataset's measured training partition (every adaptation says why), the resolved search method, and the cost in fits. |
| `suggest` | `job_id, body, db` | `constructed/called value` | DEPRECATED - the pre-phase single-shot suggestion. |
| `train_session` | `job_id, body, db` | `constructed/called value` | Train from the session in the chosen mode. |
| `AIPlanBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ai_plan` | `job_id, body, db` | `constructed/called value` | C1 - the AI trainer's PLANNING step. |
| `SelectBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `select_champion` | `run_id, body` | `constructed/called value` | Phase 4, step 2: evaluate the chosen candidate — the single read of this run's test partition. |
| `train_upload` | `file, spec_json` | `constructed/called value` | Fits the requested model workflow on the supplied training data. |
| `get_run` | `run_id` | `constructed/called value` | Retrieves a computed or stored value for the caller. |
| `predict` | `run_id, records` | `constructed/called value` | Runs the fitted pipeline and returns predictions. |
| `export` | `run_id, fmt` | `constructed/called value` | Serializes the selected data or model into an export format. |
| `contract` | `run_id` | `constructed/called value` | The model input contract, introspected from the SHIPPED artifact: exactly which raw columns the pkl requires, their dtypes, the preprocessing each flows through inside the pipeline, and (when the run computed it) each column's permutation importance normalised to 0–1.. |
| `PruneBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `prune` | `run_id, body, db` | `constructed/called value` | Drop features below a normalised-importance threshold and re-run the champion's CV on the kept set — a CV-ONLY before/after comparison (no test read). |
| `drift` | `run_id, file` | `constructed/called value` | Supporting operation used by this module's workflow. |

**Signatures**

- `to_spec(self: Any) -> TrainSpec`
- `_df_from_upload(file: UploadFile) -> pd.DataFrame`
- `catalog() -> Any`
- `estimator_catalog() -> Any`
- `validate_estimator(body: EstimatorCheckBody) -> Any`
- `columns(job_id: str, db: Session = Depends(get_db)) -> Any`
- `columns_upload(file: UploadFile = File(...)) -> Any`
- `split_preview(job_id: str, body: SpecBody, db: Session = Depends(get_db)) -> Any`
- `candidates(job_id: str, body: SpecBody, db: Session = Depends(get_db)) -> Any`
- `tuning_plan(job_id: str, body: SpecBody, db: Session = Depends(get_db)) -> Any`
- `suggest(job_id: str, body: SpecBody, db: Session = Depends(get_db)) -> Any`
- `train_session(job_id: str, body: SpecBody, db: Session = Depends(get_db)) -> Any`
- `ai_plan(job_id: str, body: AIPlanBody, db: Session = Depends(get_db)) -> Any`
- `select_champion(run_id: str, body: SelectBody) -> Any`
- `train_upload(file: UploadFile = File(...), spec_json: str = Body(...)) -> Any`
- `get_run(run_id: str) -> Any`
- `predict(run_id: str, records: list[dict] = Body(..., embed=True)) -> Any`
- `export(run_id: str, fmt: str = Query('joblib', pattern='^(joblib|pipeline|onnx|train_script|forecast_html)$')) -> Any`
- `contract(run_id: str) -> Any`
- `prune(run_id: str, body: PruneBody, db: Any = Depends(get_db)) -> Any`
- `drift(run_id: str, file: UploadFile = File(...)) -> Any`

#### `app/api/routes/templates.py`

Deliverable-template routes (time-series jobs).

**HTTP endpoints**

- `POST '/datasets/{job_id}/templates'` → `save`
- `GET '/datasets/{job_id}/templates'` → `list_`
- `GET '/datasets/{job_id}/templates/presets'` → `presets`
- `POST '/datasets/{job_id}/templates/{name}/render'` → `render`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TemplateBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_wrap` | `fn` | `constructed/called value` | Private helper used by this module's workflow. |
| `save` | `job_id, body, db` | `constructed/called value` | Persists the supplied value or artifact. |
| `list_` | `job_id, db` | `constructed/called value` | Collects and returns the available records or options. |
| `presets` | `job_id, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `render` | `job_id, name, preview, db` | `constructed/called value, dict payload` | preview=N returns the first N rows + the manifest as JSON; without it the full deliverable downloads as CSV with the manifest embedded as comment lines (pandas: read_csv(..., comment='#')).. |

**Signatures**

- `_wrap(fn: Any, *args: Any, **kw: Any) -> Any`
- `save(job_id: str, body: TemplateBody, db: Session = Depends(get_db)) -> Any`
- `list_(job_id: str, db: Session = Depends(get_db)) -> Any`
- `presets(job_id: str, db: Session = Depends(get_db)) -> Any`
- `render(job_id: str, name: str, preview: int | None = Query(None, ge=1, le=200), db: Session = Depends(get_db)) -> Any`

#### `app/api/routes/transform.py`

Transform routes — full developer control over the dataset.

**HTTP endpoints**

- `GET '/datasets/{job_id}/transform/operations'` → `list_operations`
- `POST '/datasets/{job_id}/transform/preset'` → `transform_preset`
- `POST '/datasets/{job_id}/transform/expression'` → `transform_expression`
- `POST '/datasets/{job_id}/transform/expression/preview'` → `transform_expression_preview`
- `POST '/datasets/{job_id}/transform/expression/evaluate'` → `transform_expression_evaluate`
- `POST '/datasets/{job_id}/transform/batch'` → `transform_batch`
- `POST '/datasets/{job_id}/transform/ai-propose'` → `transform_ai_propose`
- `POST '/datasets/{job_id}/transform/ai-advise'` → `transform_ai_advise`
- `GET '/datasets/{job_id}/viz/columns'` → `viz_columns`
- `POST '/datasets/{job_id}/viz/chart'` → `viz_chart`
- `POST '/datasets/{job_id}/viz/metric'` → `viz_metric`
- `POST '/datasets/{job_id}/viz/compare'` → `viz_compare`
- `POST '/datasets/{job_id}/viz/ask'` → `viz_ask`
- `POST '/datasets/{job_id}/transform/assistant'` → `transform_assistant`
- `POST '/datasets/{job_id}/transform/chat'` → `transform_chat`
- `GET '/datasets/{job_id}/viz/dashboard'` → `viz_dashboard`
- `POST '/drift/compare'` → `drift_compare`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `PresetRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ExpressionRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `BatchRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `AIProposeRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `AIAdviseRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ChartRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `MetricRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `VisualAskRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `AssistantRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ChatMessage` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ChatTransformRequest` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `list_operations` | `job_id, db` | `dict payload` | Collects and returns the available records or options. |
| `transform_preset` | `job_id, req, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `transform_expression` | `job_id, req, db` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `transform_expression_preview` | `job_id, req, db` | `constructed/called value` | DRY-RUN an expression: evaluate it against the active data and report what WOULD change — shape delta, added/removed columns, dtype changes, and a small before/after sample — WITHOUT committing anything. |
| `transform_expression_evaluate` | `job_id, req, db` | `constructed/called value` | READ-ONLY evaluation: answer a data question in the same sandbox apply uses — a scalar comes back as a value, a boolean mask as a true-count, a Series/frame as a summary + sample — WITHOUT touching the dataset. |
| `transform_batch` | `job_id, req, db` | `constructed/called value` | Apply several operations (possibly multi-column) as ONE undoable version.. |
| `transform_ai_propose` | `job_id, req, db` | `constructed/called value` | Translate a natural-language request into a proposed plan WITHOUT applying it. |
| `transform_ai_advise` | `job_id, req, db` | `constructed/called value` | Advisory mode: given the dataset and the user's goal/target/audience, the AI recommends a preparation strategy (which columns to drop, combine, encode, etc.). |
| `_load_active_or_404` | `job_id, db` | `tuple` | Loads the required data or persisted state for this workflow. |
| `viz_columns` | `job_id, db` | `constructed/called value` | Numeric vs categorical columns of the CURRENT data (for chart pickers).. |
| `viz_chart` | `job_id, req, db` | `constructed/called value` | Compute data for a histogram/bar/scatter chart from the current data.. |
| `viz_metric` | `job_id, req, db` | `constructed/called value` | Count rows matching a boolean condition (e.g. |
| `viz_compare` | `job_id, req, db` | `computed value` | Compare one column's distribution in the RAW data vs the CURRENT version. |
| `viz_ask` | `job_id, req, db` | `constructed/called value` | Natural-language analytics question -> validated metric/chart spec (AI). |
| `transform_assistant` | `job_id, req, db` | `constructed/called value` | Unified AI: scans the current dataset, classifies intent, and routes to the right handler — transform proposal, row count, chart spec, advice, or a plain answer — so the UI can act on the result directly.. |
| `transform_chat` | `job_id, req, db` | `constructed/called value` | Conversational transform: send the chat history, get back a confirmation, a real 2-row before/after preview, and a validated plan (not applied until the user approves).. |
| `viz_dashboard` | `job_id, db` | `constructed/called value` | Side-by-side raw-vs-current dashboard payload: top-line KPIs (rows, columns, missing %, duplicates, memory) plus a per-column comparison table with added/removed columns flagged. |
| `drift_compare` | `reference, new` | `computed value, constructed/called value` | Compare TWO uploaded datasets for distribution drift. |

**Signatures**

- `list_operations(job_id: str, db: Session = Depends(get_db)) -> Any`
- `transform_preset(job_id: str, req: PresetRequest, db: Session = Depends(get_db)) -> Any`
- `transform_expression(job_id: str, req: ExpressionRequest, db: Session = Depends(get_db)) -> Any`
- `transform_expression_preview(job_id: str, req: ExpressionRequest, db: Session = Depends(get_db)) -> Any`
- `transform_expression_evaluate(job_id: str, req: ExpressionRequest, db: Session = Depends(get_db)) -> Any`
- `transform_batch(job_id: str, req: BatchRequest, db: Session = Depends(get_db)) -> Any`
- `transform_ai_propose(job_id: str, req: AIProposeRequest, db: Session = Depends(get_db)) -> Any`
- `transform_ai_advise(job_id: str, req: AIAdviseRequest, db: Session = Depends(get_db)) -> Any`
- `_load_active_or_404(job_id: Any, db: Any) -> Any`
- `viz_columns(job_id: str, db: Session = Depends(get_db)) -> Any`
- `viz_chart(job_id: str, req: ChartRequest, db: Session = Depends(get_db)) -> Any`
- `viz_metric(job_id: str, req: MetricRequest, db: Session = Depends(get_db)) -> Any`
- `viz_compare(job_id: str, req: ChartRequest, db: Session = Depends(get_db)) -> Any`
- `viz_ask(job_id: str, req: VisualAskRequest, db: Session = Depends(get_db)) -> Any`
- `transform_assistant(job_id: str, req: AssistantRequest, db: Session = Depends(get_db)) -> Any`
- `transform_chat(job_id: str, req: ChatTransformRequest, db: Session = Depends(get_db)) -> Any`
- `viz_dashboard(job_id: str, db: Session = Depends(get_db)) -> Any`
- `async drift_compare(reference: UploadFile = File(...), new: UploadFile = File(...)) -> Any`

#### `app/api/routes/weather.py`

Farm layout + weather routes (time-series jobs).

**HTTP endpoints**

- `POST '/datasets/{job_id}/farm'` → `store_farm`
- `GET '/datasets/{job_id}/farm'` → `get_farm`
- `POST '/datasets/{job_id}/weather/fetch'` → `weather_fetch`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `Asset` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `FarmBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `WeatherFetchBody` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_ts_job` | `job_id, db` | `PipelineJob` | Private helper used by this module's workflow. |
| `store_farm` | `job_id, body, db` | `computed value` | Supporting operation used by this module's workflow. |
| `get_farm` | `job_id, db` | `computed value` | Retrieves a computed or stored value for the caller. |
| `weather_fetch` | `job_id, body, db` | `computed value` | Supporting operation used by this module's workflow. |

**Signatures**

- `_ts_job(job_id: str, db: Session) -> PipelineJob`
- `store_farm(job_id: str, body: FarmBody, db: Session = Depends(get_db)) -> Any`
- `get_farm(job_id: str, db: Session = Depends(get_db)) -> Any`
- `weather_fetch(job_id: str, body: WeatherFetchBody, db: Session = Depends(get_db)) -> Any`

### app.core

Application configuration, logging, and resource limits.

#### `app/core/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/core/config.py`

Central configuration for PrePro Auto.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `Settings` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `Settings._parse_debug_mode` | `value` | `bool, computed value` | Accept conventional build-mode labels inherited from notebook hosts. |
| `Settings.allowed_extensions_set` | `No external arguments` | `set[str]` | Supporting operation used by this module's workflow. |
| `Settings.max_upload_bytes` | `No external arguments` | `int` | Supporting operation used by this module's workflow. |
| `Settings.effective_max_upload_mb` | `No external arguments` | `int` | The real, honest upload limit, computed from the machine's available RAM by app.core.memory. |
| `Settings.memory_limits` | `No external arguments` | `dict` | Full memory-aware limit breakdown (streamable vs heavy) for this machine.. |
| `Settings.effective_max_upload_bytes` | `No external arguments` | `int` | Supporting operation used by this module's workflow. |
| `get_settings` | `No external arguments` | `Settings` | Cached singleton so we parse the environment only once.. |

**Signatures**

- `_parse_debug_mode(cls: Any, value: Any) -> Any`
- `allowed_extensions_set(self: Any) -> set[str]`
- `max_upload_bytes(self: Any) -> int`
- `effective_max_upload_mb(self: Any) -> int`
- `memory_limits(self: Any) -> dict`
- `effective_max_upload_bytes(self: Any) -> int`
- `get_settings() -> Settings`

#### `app/core/logging.py`

Logging configuration.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `setup_logging` | `No external arguments` | `None` | Supporting operation used by this module's workflow. |
| `get_logger` | `name` | `logging.Logger` | Retrieves a computed or stored value for the caller. |

**Signatures**

- `setup_logging() -> None`
- `get_logger(name: str) -> logging.Logger`

#### `app/core/memory.py`

Memory capacity estimation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_available_mb` | `No external arguments` | `float | None` | Private helper used by this module's workflow. |
| `_total_mb` | `No external arguments` | `float | None` | Private helper used by this module's workflow. |
| `estimate_limits` | `No external arguments` | `dict` | Return the current memory-aware upload limits, in MB, for this machine. |
| `fits_heavy_ops` | `file_size_bytes` | `dict` | Decide whether a file of the given size can run the heavy in-memory operations (KNN/MICE/IsolationForest) on THIS machine right now. |

**Signatures**

- `_available_mb() -> float | None`
- `_total_mb() -> float | None`
- `estimate_limits() -> dict`
- `fits_heavy_ops(file_size_bytes: int) -> dict`

### app.db

SQLAlchemy engine/session lifecycle.

#### `app/db/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/db/session.py`

Database engine and session management.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `Base` (class) | Constructor fields / methods below | Instance | Base class all ORM models inherit from.. |
| `_ensure_added_columns` | `No external arguments` | `None` | Add post-release columns to an existing database, idempotently.. |
| `_ensure_forecast_unique_key` | `No external arguments` | `None` | forecast_records' unique key grew a column (horizon_steps) when zero-shot runs started issuing every lead time from one origin. |
| `init_db` | `No external arguments` | `None` | Create all tables if they don't exist, then apply any additive column migrations to databases created by an earlier version. |
| `get_db` | `No external arguments` | `Generator[Session, None, None]` | FastAPI dependency. |

**Signatures**

- `_ensure_added_columns() -> None`
- `_ensure_forecast_unique_key() -> None`
- `init_db() -> None`
- `get_db() -> Generator[Session, None, None]`

### app.foundation

Supporting package.

#### `app/foundation/__init__.py`

Foundation-model forecasting (zero-shot), kept apart from app.ml on purpose.

No functions or classes; package marker or constants only.

### app.foundation.fake

Supporting package.

#### `app/foundation/fake.py`

A stand-in ForecastModel with no dependencies: seasonal-naive point forecasts and a symmetric band around them.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `FakeModel` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `FakeModel.__init__` | `season, max_context, max_horizon` | `None / side effect` | Private helper used by this module's workflow. |
| `FakeModel.info` | `No external arguments` | `ModelInfo` | Supporting operation used by this module's workflow. |
| `FakeModel.forecast` | `contexts, horizon` | `tuple` | Supporting operation used by this module's workflow. |

**Signatures**

- `__init__(self: Any, season: int = 96, max_context: int = 4096, max_horizon: int = 1024) -> Any`
- `info(self: Any) -> ModelInfo`
- `forecast(self: Any, contexts: Any, horizon: Any) -> Any`

### app.foundation.port

Supporting package.

#### `app/foundation/port.py`

The model port.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `ModelUnavailable` (class) | Constructor fields / methods below | Instance | The model cannot be used on this machine, and the message says why — the optional extra is not installed, the weights are not cached in offline mode, RAM is short. |
| `ModelInfo` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ForecastModel` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ForecastModel.info` | `No external arguments` | `ModelInfo` | Supporting operation used by this module's workflow. |
| `ForecastModel.forecast` | `contexts, horizon` | `tuple[np.ndarray, np.ndarray]` | Forecast every context `horizon` steps ahead in ONE call. |

**Signatures**

- `info(self: Any) -> ModelInfo`
- `forecast(self: Any, contexts: list[np.ndarray], horizon: int) -> tuple[np.ndarray, np.ndarray]`

### app.foundation.scoring

Supporting package.

#### `app/foundation/scoring.py`

Scoring a zero-shot forecast against the baselines it has to beat.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `persistence_forecast` | `values, origin, horizon` | `np.ndarray` | The last observed value before the origin, held flat.. |
| `season_length` | `step_seconds, period_seconds` | `int | None` | Steps per day, or None when a day is not a whole number of steps.. |
| `seasonal_naive_forecast` | `values, origin, horizon, m` | `np.ndarray` | ŷ(t+h) = y(t+h − m·⌈h/m⌉): the value one (or more) whole seasons back, so it never reaches past the origin.. |
| `errors` | `actual, pred, mask` | `dict` | MAE / RMSE over the scored points only, plus how many that was.. |
| `skill` | `model, baseline` | `dict` | Supporting operation used by this module's workflow. |
| `errors_by_lead` | `actual, pred, mask` | `list[dict]` | actual/pred/mask are (windows, horizon); one MAE per lead time.. |
| `coverage` | `actual, lo, hi, mask` | `dict` | Share of scored actuals inside [lo, hi] — measured, next to the nominal share the band claims.. |

**Signatures**

- `persistence_forecast(values: np.ndarray, origin: int, horizon: int) -> np.ndarray`
- `season_length(step_seconds: float, period_seconds: float = 86400.0) -> int | None`
- `seasonal_naive_forecast(values: np.ndarray, origin: int, horizon: int, m: int) -> np.ndarray`
- `errors(actual: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict`
- `skill(model: dict, baseline: dict) -> dict`
- `errors_by_lead(actual: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> list[dict]`
- `coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray, mask: np.ndarray) -> dict`

### app.foundation.timesfm_adapter

Supporting package.

#### `app/foundation/timesfm_adapter.py`

The one file that imports TimesFM.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_have` | `mod` | `bool` | Private helper used by this module's workflow. |
| `status` | `No external arguments` | `dict` | Installed or not, and why; versions, device, cached weights, licence. |
| `_import_timesfm` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `_import_torch` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `_explain_import_error` | `what, e` | `str` | A failed import, in words that say what to do. |
| `_weights_cached` | `No external arguments` | `bool | None` | Private helper used by this module's workflow. |
| `default_max_context` | `No external arguments` | `int` | Fixed per installation: 16,384 on a GPU, 4,096 on a CPU (a judgement call — 4,096 points at 15 min is 42.7 days and keeps a CPU pass in minutes, not hours). |
| `TimesFMModel` (class) | Constructor fields / methods below | Instance | ForecastModel over TimesFM 2.5. |
| `TimesFMModel.__init__` | `No external arguments` | `None / side effect` | Private helper used by this module's workflow. |
| `TimesFMModel._resolve_revision` | `No external arguments` | `str` | The commit that actually loaded — the pin if one is set, else the cached snapshot's hash, so the result names a real checkpoint.. |
| `TimesFMModel._ensure_compiled` | `horizon` | `None` | Private helper used by this module's workflow. |
| `TimesFMModel.info` | `No external arguments` | `ModelInfo` | Supporting operation used by this module's workflow. |
| `TimesFMModel.forecast` | `contexts, horizon` | `tuple` | Supporting operation used by this module's workflow. |
| `get_model` | `No external arguments` | `TimesFMModel` | One model per process. |

**Signatures**

- `_have(mod: str) -> bool`
- `status() -> dict`
- `_import_timesfm() -> Any`
- `_import_torch() -> Any`
- `_explain_import_error(what: str, e: Exception) -> str`
- `_weights_cached() -> bool | None`
- `default_max_context() -> int`
- `__init__(self: Any) -> Any`
- `_resolve_revision(self: Any) -> str`
- `_ensure_compiled(self: Any, horizon: int) -> None`
- `info(self: Any) -> ModelInfo`
- `forecast(self: Any, contexts: Any, horizon: Any) -> Any`
- `get_model() -> TimesFMModel`

### app.foundation.windows

Supporting package.

#### `app/foundation/windows.py`

Held-back windows for scoring a zero-shot forecaster.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `Window` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `plan_windows` | `n_points, horizon, max_context, n_windows` | `tuple[list[Window], str | None]` | The held-back windows for a history of n_points, most recent last. |
| `context_for` | `values, w` | `np.ndarray` | The context a window is forecast from: strictly before its origin.. |
| `final_context` | `values, max_context` | `np.ndarray` | The context for the forecast beyond the end of the data.. |
| `gap_report` | `context, step_seconds` | `dict` | What the model would silently interpolate: TimesFM fills NaN inside a context by straight lines without saying so, so the caller counts first.. |
| `scoring_mask` | `flags, actual, start, end` | `np.ndarray` | True where a window point may be scored: the actual is a number and no cleaner flag marks it as filled, replaced or masked.. |
| `flag_columns` | `df, target` | `list[str]` | Supporting operation used by this module's workflow. |

**Signatures**

- `plan_windows(n_points: int, horizon: int, max_context: int, n_windows: int = N_WINDOWS) -> tuple[list[Window], str | None]`
- `context_for(values: np.ndarray, w: Window) -> np.ndarray`
- `final_context(values: np.ndarray, max_context: int) -> np.ndarray`
- `gap_report(context: np.ndarray, step_seconds: float) -> dict`
- `scoring_mask(flags: pd.DataFrame | None, actual: np.ndarray, start: int, end: int) -> np.ndarray`
- `flag_columns(df: pd.DataFrame, target: str) -> list[str]`

### app.main

FastAPI application assembly, lifecycle, and web-asset routes.

#### `app/main.py`

PrePro Auto FastAPI application entry point.

**HTTP endpoints**

- `GET '/'` → `root`
- `GET '/review'` → `review_ui`
- `GET '/workbench'` → `workbench_ui`
- `GET '/train'` → `train_ui`
- `GET '/vendor/plotly.js'` → `vendor_plotly`

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `lifespan` | `app` | `None / side effect` | Supporting operation used by this module's workflow. |
| `unhandled_exception_handler` | `request, exc` | `constructed/called value` | Catch-all so an unexpected error returns clean JSON instead of leaking a stack trace to the client. |
| `root` | `No external arguments` | `dict payload` | Supporting operation used by this module's workflow. |
| `review_ui` | `No external arguments` | `constructed/called value` | Serve the minimal human-in-the-loop decision review page (Week 10).. |
| `workbench_ui` | `No external arguments` | `constructed/called value` | Serve the full developer workbench: guided upload→profile→clean→export.. |
| `train_ui` | `job` | `constructed/called value` | The standalone training page predates the phased workflow (split -> candidates -> tuning -> selection -> evaluation) and showed the old single-shot flow — outdated numbers presented confidently are worse than a redirect. |
| `vendor_plotly` | `No external arguments` | `constructed/called value` | The vendored Plotly basic bundle (~1 MB, MIT). |

**Signatures**

- `async lifespan(app: FastAPI) -> Any`
- `async unhandled_exception_handler(request: Request, exc: Exception) -> Any`
- `root() -> Any`
- `review_ui() -> Any`
- `workbench_ui() -> Any`
- `train_ui(job: str = '') -> Any`
- `vendor_plotly() -> Any`

### app.ml

Leakage-safe training, forecasting, evaluation, and model export.

#### `app/ml/__init__.py`

PrePro Auto — ML pipeline engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `train` | `df, spec, recipe` | `TrainArtifacts` | Fits the requested model workflow on the supplied training data. |
| `suggest` | `df, spec, leakage_safe` | `dict` | Dry run for the UI: problem type, recommended metric, candidate models (ordered most-relevant-first, with the recommended one flagged and a dataset-specific fit note per model), available tuning strategies, and a leakage heads-up — WITHOUT training anything.. |

**Signatures**

- `train(df: pd.DataFrame, spec: TrainSpec, *, recipe: PreproRecipe | None = None) -> TrainArtifacts`
- `suggest(df: pd.DataFrame, spec: TrainSpec, *, leakage_safe: bool = False) -> dict`

#### `app/ml/candidates.py`

Phase 2 of training: propose candidate models, scored against THIS dataset.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `dataset_traits` | `X_train, y_train, problem` | `dict` | Everything the scoring needs, measured — no assumptions.. |
| `_profile` | `model_id` | `dict` | Known ids get their profile; unknown (custom) ids get the neutral one, so a user-supplied estimator is scored on the measurable factors only.. |
| `score_candidate` | `model_id, traits` | `dict` | Suitability of one candidate for one dataset: 5–95, with the factor arithmetic attached. |
| `estimate_cost` | `model_id, traits` | `str` | A three-level fit-cost label from the same profile knowledge.. |
| `baseline_id` | `problem` | `str` | Supporting operation used by this module's workflow. |
| `plan_candidates` | `X_train, y_train, problem` | `dict` | Score every catalog model against the training partition and rank them. |

**Signatures**

- `dataset_traits(X_train: pd.DataFrame, y_train: pd.Series, problem: ProblemType) -> dict`
- `_profile(model_id: str) -> dict`
- `score_candidate(model_id: str, traits: dict) -> dict`
- `estimate_cost(model_id: str, traits: dict) -> str`
- `baseline_id(problem: ProblemType) -> str`
- `plan_candidates(X_train: pd.DataFrame, y_train: pd.Series, problem: ProblemType) -> dict`

#### `app/ml/contract.py`

The model input contract: what the shipped artifact (pkl) actually requires.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_describe_transformer` | `trans` | `str` | Human description of one fitted branch, from its real steps.. |
| `_prep_map` | `prep` | `dict` | {column: preprocessing description} read off the FITTED transformer.. |
| `input_contract` | `art` | `dict` | The full contract for a TrainArtifacts bundle.. |

**Signatures**

- `_describe_transformer(trans: Any) -> str`
- `_prep_map(prep: Any) -> dict`
- `input_contract(art: Any) -> dict`

#### `app/ml/encoders.py`

Custom sklearn-compatible encoders.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `NumericStringEncoder` (class) | Constructor fields / methods below | Instance | Parse numeric text; unparseable values remain missing for fold-fit imputation.. |
| `NumericStringEncoder.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `NumericStringEncoder.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `NumericStringEncoder.get_feature_names_out` | `input_features` | `constructed/called value` | Retrieves a computed or stored value for the caller. |
| `finisher_layout` | `frame, high_card` | `dict` | Target-free routing from TRAIN only, with a bounded dense OHE budget. |
| `MEstimateTargetEncoder` (class) | Constructor fields / methods below | Instance | Target (mean) encoding with M-estimate smoothing. |
| `MEstimateTargetEncoder.__init__` | `m` | `None / side effect` | Private helper used by this module's workflow. |
| `MEstimateTargetEncoder.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `MEstimateTargetEncoder.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `MEstimateTargetEncoder.get_feature_names_out` | `input_features` | `constructed/called value` | Retrieves a computed or stored value for the caller. |
| `MEstimateTargetEncoder._frame` | `X` | `pd.DataFrame` | Private helper used by this module's workflow. |
| `FrequencyEncoder` (class) | Constructor fields / methods below | Instance | Replace each category with its relative frequency in the FIT data. |
| `FrequencyEncoder.__init__` | `normalize` | `None / side effect` | Private helper used by this module's workflow. |
| `FrequencyEncoder.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `FrequencyEncoder.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `FrequencyEncoder.get_feature_names_out` | `input_features` | `constructed/called value` | Retrieves a computed or stored value for the caller. |

**Signatures**

- `fit(self: Any, X: Any, y: Any = None) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `get_feature_names_out(self: Any, input_features: Any = None) -> Any`
- `finisher_layout(frame: pd.DataFrame, high_card: int = 20) -> dict`
- `__init__(self: Any, m: float = 20.0) -> Any`
- `fit(self: Any, X: Any, y: Any) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `get_feature_names_out(self: Any, input_features: Any = None) -> Any`
- `_frame(X: Any) -> pd.DataFrame`
- `__init__(self: Any, normalize: bool = True) -> Any`
- `fit(self: Any, X: Any, y: Any = None) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `get_feature_names_out(self: Any, input_features: Any = None) -> Any`

#### `app/ml/estimator_catalog.py`

Discover supported supervised estimators; validate constructors without fitting..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_public_path` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `custom_estimator_catalog` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `validate_custom_estimator` | `path, params, task` | `dict payload` | Checks inputs and raises or returns a clear validation result. |

**Signatures**

- `_public_path(cls: Any) -> Any`
- `custom_estimator_catalog() -> Any`
- `validate_custom_estimator(path: Any, params: Any, task: Any = None) -> Any`

#### `app/ml/evaluation.py`

Phase 5 of training: the champion's evaluation detail.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_round` | `arr, nd` | `list` | Private helper used by this module's workflow. |
| `_sample_idx` | `n, cap, rs` | `np.ndarray` | Private helper used by this module's workflow. |
| `_thin` | `arr, cap` | `np.ndarray` | Evenly thin a curve, always keeping both endpoints.. |
| `_event_scores` | `pipe, X, positive` | `tuple` | Scores oriented toward the event class: probabilities when available, else decision-function margins (fine for ROC/PR, which only need ranking). |
| `_forecast_series` | `forecast_ctx, y, p` | `Optional[dict]` | Actual vs predicted (vs persistence) OVER TIME — the same single test read, laid along the test window's own clock. |
| `_over_rows` | `y, p` | `dict` | Actual and predicted in test-row order, thinned evenly with the endpoints kept; the payload states the thinning. |
| `build_evaluation` | `problem, pipe, X_test, y_test, positive, decision_threshold, random_state, forecast_ctx` | `dict` | The champion's test-read detail, JSON-safe, sized for a browser.. |

**Signatures**

- `_round(arr: Any, nd: Any = 4) -> list`
- `_sample_idx(n: int, cap: int, rs: int) -> np.ndarray`
- `_thin(arr: Any, cap: int) -> np.ndarray`
- `_event_scores(pipe: Any, X: Any, positive: Any) -> Any`
- `_forecast_series(forecast_ctx: Any, y: Any, p: Any) -> Optional[dict]`
- `_over_rows(y: Any, p: Any) -> dict`
- `build_evaluation(problem: ProblemType, pipe: Any, X_test: Any, y_test: Any, positive: Any = None, decision_threshold: Optional[float] = None, random_state: int = 42, forecast_ctx: dict = None) -> dict`

#### `app/ml/export.py`

Export the trained model as a self-describing bundle.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_meta` | `art, prepro_auto_version` | `dict[str, Any]` | Private helper used by this module's workflow. |
| `save_bundle` | `art, path, prepro_auto_version` | `Path` | Persists the supplied value or artifact. |
| `load_bundle` | `path` | `dict[str, Any]` | Loads the required data or persisted state for this workflow. |
| `save_onnx` | `art, path, sample_row` | `Path` | Optional cross-runtime export. |
| `emit_scorer_script` | `art, bundle_path, out_path` | `Path` | Write a standalone scorer that loads the joblib bundle and predicts. |
| `append_estimator_stage` | `transform_pipeline_src, bundle_relpath` | `str` | Given your existing transform-only pipeline.py source string, append a prediction stage so the single script both cleans AND scores new data. |
| `report_to_json` | `art` | `str` | Supporting operation used by this module's workflow. |

**Signatures**

- `_meta(art: TrainArtifacts, prepro_auto_version: str) -> dict[str, Any]`
- `save_bundle(art: TrainArtifacts, path: str | Path, *, prepro_auto_version: str = '1.0.0b6') -> Path`
- `load_bundle(path: str | Path) -> dict[str, Any]`
- `save_onnx(art: TrainArtifacts, path: str | Path, sample_row: Any) -> Path`
- `emit_scorer_script(art: TrainArtifacts, bundle_path: str, out_path: str | Path) -> Path`
- `append_estimator_stage(transform_pipeline_src: str, bundle_relpath: str) -> str`
- `report_to_json(art: TrainArtifacts) -> str`

#### `app/ml/forecast.py`

Forecast-mode primitives: horizon targets, purge gaps, baselines, clipping.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `apply_forecast_spec` | `df, spec` | `tuple` | Returns (df2, spec2, info). |
| `ClipRegressor` (class) | Constructor fields / methods below | Instance | Clips predictions to physical bounds INSIDE the shipped pipeline, so the evaluated configuration is the shipping configuration.. |
| `ClipRegressor.__init__` | `estimator, clip_min, clip_max` | `None / side effect` | Private helper used by this module's workflow. |
| `ClipRegressor.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `ClipRegressor.predict` | `X` | `constructed/called value` | Runs the fitted pipeline and returns predictions. |
| `baseline_cv_scores` | `X_train, y_train, cv, columns` | `dict` | Per-fold RMSE/MAE of each baseline column against the shifted target, on the SAME validation windows the models were scored on. |
| `baseline_holdout_scores` | `X_test, y_test, baselines, champion_holdout` | `dict` | The baselines' SINGLE test read — the same rows, the same moment, as the champion's — plus the champion's skill against each: skill = 1 − error_model / error_baseline (positive = beats the baseline).. |

**Signatures**

- `apply_forecast_spec(df: pd.DataFrame, spec: TrainSpec) -> Any`
- `__init__(self: Any, estimator: Any = None, clip_min: Any = None, clip_max: Any = None) -> Any`
- `fit(self: Any, X: Any, y: Any = None, **kw: Any) -> Any`
- `predict(self: Any, X: Any) -> Any`
- `baseline_cv_scores(X_train: pd.DataFrame, y_train: pd.Series, cv: Any, columns: dict[str, str]) -> dict`
- `baseline_holdout_scores(X_test: pd.DataFrame, y_test: pd.Series, baselines: dict, champion_holdout: dict) -> dict`

#### `app/ml/inference.py`

Prediction / test-playground.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `predict_records` | `bundle, records` | `dict[str, Any]` | Runs the fitted pipeline and returns predictions. |
| `_native` | `v` | `computed value, constructed/called value` | Private helper used by this module's workflow. |

**Signatures**

- `predict_records(bundle: dict, records: list[dict]) -> dict[str, Any]`
- `_native(v: Any) -> Any`

#### `app/ml/leakage.py`

Leakage guard.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_numericize` | `s` | `np.ndarray` | Private helper used by this module's workflow. |
| `scan_for_leakage` | `X, y, problem, guarantee, sample_rows` | `LeakageReport` | Scan for the obvious own-goals. |

**Signatures**

- `_numericize(s: pd.Series) -> np.ndarray`
- `scan_for_leakage(X: pd.DataFrame, y: pd.Series, problem: ProblemType, guarantee: LeakageGuarantee, *, sample_rows: int | None = None) -> LeakageReport`

#### `app/ml/metrics.py`

Scorers for cross-validation and a full metric read-out on the held-out set.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_event_scorer` | `metric_fn, positive` | `computed value, constructed/called value` | A (estimator, X, y) scorer for binary ranking metrics, scored against an EXPLICIT positive class. |
| `scorer_dict` | `problem, primary, positive` | `dict` | The set of scorers cross_validate computes; always includes `primary`. |
| `_mape` | `y_true, y_pred` | `float` | Private helper used by this module's workflow. |
| `holdout_metrics` | `problem, fitted_pipe, X_test, y_test, positive` | `dict[str, float]` | Single evaluation on the untouched test split — the generalization estimate. |

**Signatures**

- `_event_scorer(metric_fn: Any, positive: Any) -> Any`
- `scorer_dict(problem: ProblemType, primary: str, positive: Any = None) -> dict`
- `_mape(y_true: Any, y_pred: Any) -> float`
- `holdout_metrics(problem: ProblemType, fitted_pipe: Any, X_test: Any, y_test: Any, positive: Any = None) -> dict[str, float]`

#### `app/ml/model_zoo.py`

The candidate model set.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_have` | `mod` | `bool` | Private helper used by this module's workflow. |
| `Candidate` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_hgb_or_booster` | `problem, random_state` | `computed value, constructed/called value` | Private helper used by this module's workflow. |
| `_booster_name` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_mlp` | `problem, rs` | `constructed/called value` | Private helper used by this module's workflow. |
| `_curated` | `problem` | `list[Candidate]` | The short, opinionated default set — a strong baseline + the usual winners. |
| `candidates_for` | `problem, requested` | `list[Candidate]` | Resolve the candidate set. |
| `_scaled` | `est` | `Pipeline` | Distance-/kernel-based models need standardised inputs; wrap them so they behave well even on frequency-encoded columns the recipe didn't scale. |
| `_booster_builder` | `lib, problem` | `Callable[[int], object]` | A builder for a specific boosting library. |
| `_extended_for` | `problem` | `list[_CatRow]` | Catalog entries beyond the curated four. |
| `full_catalog` | `problem` | `list[Candidate]` | Curated defaults first, then every other catalog model (de-duplicated).. |
| `catalog_descriptors` | `problem` | `dict` | UI metadata for the searchable model picker: every model grouped by category, each tagged with whether it's a recommended default, whether it needs an extra install, and whether that install is currently present.. |
| `recommend` | `problem, n_rows, n_features, minority_fraction` | `str` | A defensible data-aware recommendation for which model to try first. |
| `recommendation_reason` | `problem, n_rows, n_features, minority_fraction` | `str` | WHY the recommended model is recommended, computed from this dataset's actual traits — not a canned line.. |
| `fit_note` | `model_id, problem, n_rows, n_features, minority_fraction` | `str | None` | A dataset-specific caveat or endorsement for one candidate — the part of 'is this model right for MY data?' a static description cannot answer.. |
| `ranked_candidates` | `problem, n_rows, n_features, requested, minority_fraction` | `tuple[list[Candidate], str]` | Candidates ordered most-relevant-first, plus the recommended model_id.. |
| `_load_estimator_class` | `path` | `computed value` | Loads the required data or persisted state for this workflow. |
| `custom_candidates` | `specs, problem` | `list[Candidate]` | Turn user-supplied {estimator, params, family} specs into Candidates. |

**Signatures**

- `_have(mod: str) -> bool`
- `_hgb_or_booster(problem: ProblemType, random_state: int) -> Any`
- `_booster_name() -> str`
- `_mlp(problem: ProblemType, rs: int) -> Any`
- `_curated(problem: ProblemType) -> list[Candidate]`
- `candidates_for(problem: ProblemType, requested: list[str] | None = None) -> list[Candidate]`
- `_scaled(est: Any) -> Pipeline`
- `_booster_builder(lib: str, problem: ProblemType) -> Callable[[int], object]`
- `_extended_for(problem: ProblemType) -> list[_CatRow]`
- `full_catalog(problem: ProblemType) -> list[Candidate]`
- `catalog_descriptors(problem: ProblemType) -> dict`
- `recommend(problem: ProblemType, n_rows: int, n_features: int, minority_fraction: float | None = None) -> str`
- `recommendation_reason(problem: ProblemType, n_rows: int, n_features: int, minority_fraction: float | None = None) -> str`
- `fit_note(model_id: str, problem: ProblemType, n_rows: int, n_features: int, minority_fraction: float | None = None) -> str | None`
- `ranked_candidates(problem: ProblemType, n_rows: int, n_features: int, requested: list[str] | None = None, minority_fraction: float | None = None) -> tuple[list[Candidate], str]`
- `_load_estimator_class(path: str) -> Any`
- `custom_candidates(specs: list[dict] | None, problem: ProblemType) -> list[Candidate]`

#### `app/ml/narrate.py`

Plain-English narration of the leaderboard (opt-in).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `narrate` | `report` | `str` | Supporting operation used by this module's workflow. |
| `_facts` | `report` | `str` | Private helper used by this module's workflow. |
| `_call_llm` | `facts` | `str | None` | Use the product's LLM client. |
| `_template` | `report` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `narrate(report: TrainReport) -> str`
- `_facts(report: TrainReport) -> str`
- `_call_llm(facts: str) -> str | None`
- `_template(report: TrainReport) -> str`

#### `app/ml/problem.py`

Decide *what* we are predicting and *how* success is measured.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `detect_problem_type` | `y, override` | `ProblemType` | Analyzes data for the named condition and reports measured evidence. |
| `class_balance` | `y` | `dict[str, float]` | Supporting operation used by this module's workflow. |
| `is_imbalanced` | `y, threshold` | `bool` | True if the smallest class is below `threshold` of the data.. |
| `_goal_bucket` | `goal` | `Optional[str]` | Private helper used by this module's workflow. |
| `select_primary_metric` | `problem, y, business_goal, override` | `tuple[str, str]` | Return (metric_name, one-line reason).. |

**Signatures**

- `detect_problem_type(y: pd.Series, override: Optional[ProblemType] = None) -> ProblemType`
- `class_balance(y: pd.Series) -> dict[str, float]`
- `is_imbalanced(y: pd.Series, threshold: float = 0.2) -> bool`
- `_goal_bucket(goal: Optional[str]) -> Optional[str]`
- `select_primary_metric(problem: ProblemType, y: pd.Series, business_goal: Optional[str] = None, override: Optional[str] = None) -> tuple[str, str]`

#### `app/ml/recipe.py`

Replay a PrePro Auto cleaning *recipe* as a leakage-safe sklearn transformer.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_ToNumeric` (class) | Constructor fields / methods below | Instance | Coerce each column to float; unparseable values -> NaN (imputed next).. |
| `_ToNumeric.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `_ToNumeric.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `_AsStr` (class) | Constructor fields / methods below | Instance | Cast to string so encoders see a clean categorical (NaN -> '__nan__').. |
| `_AsStr.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `_AsStr.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `_Clip` (class) | Constructor fields / methods below | Instance | Winsorise to fixed [low, high] thresholds captured at clean time (feature-distribution based, not target-derived — no leakage).. |
| `_Clip.__init__` | `low, high` | `None / side effect` | Private helper used by this module's workflow. |
| `_Clip.fit` | `X, y` | `computed value` | Supporting operation used by this module's workflow. |
| `_Clip.transform` | `X` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `_np_log1p_clip` | `X` | `constructed/called value` | Module-level (picklable) log1p on non-negative values, so the fitted pipeline can be saved with joblib for persistence and the joblib/ONNX export.. |
| `_log1p_safe` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_numeric_imputer` | `action, params` | `constructed/called value` | Private helper used by this module's workflow. |
| `_scaler` | `action` | `constructed/called value` | Private helper used by this module's workflow. |
| `_encoder` | `action, params` | `constructed/called value` | Private helper used by this module's workflow. |
| `_build_for_action` | `action, params` | `NoneType, constructed/called value` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `RecipeStep` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `PreproRecipe` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `PreproRecipe.uses_target_encoding` | `No external arguments` | `bool` | Supporting operation used by this module's workflow. |
| `PreproRecipe.from_transformation_log` | `logs, target` | `'PreproRecipe'` | Supporting operation used by this module's workflow. |
| `PreproRecipe.build_preprocessor` | `frame` | `ColumnTransformer` | Compile to a fresh, unfitted ColumnTransformer that ALWAYS yields a numeric matrix (see the two guarantees in the module docstring).. |
| `_pipeline_from_steps` | `steps, series` | `Pipeline` | Private helper used by this module's workflow. |
| `_leftover_pipeline` | `series, force_categorical` | `Pipeline` | A column with no recipe step (or one that would stay non-numeric): route numeric-looking data to coerce+impute, real categoricals to an encoder.. |
| `_get` | `row, key` | `constructed/called value` | Retrieves a computed or stored value for the caller. |
| `_safe` | `name` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `fit(self: Any, X: Any, y: Any = None) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `fit(self: Any, X: Any, y: Any = None) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `__init__(self: Any, low: float | None = None, high: float | None = None) -> Any`
- `fit(self: Any, X: Any, y: Any = None) -> Any`
- `transform(self: Any, X: Any) -> Any`
- `_np_log1p_clip(X: Any) -> Any`
- `_log1p_safe() -> Any`
- `_numeric_imputer(action: str, params: dict) -> Any`
- `_scaler(action: str) -> Any`
- `_encoder(action: str, params: dict) -> Any`
- `_build_for_action(action: str, params: dict) -> Any`
- `uses_target_encoding(self: Any) -> bool`
- `from_transformation_log(cls: Any, logs: Any, target: Optional[str] = None) -> 'PreproRecipe'`
- `build_preprocessor(self: Any, frame: Optional[pd.DataFrame] = None) -> ColumnTransformer`
- `_pipeline_from_steps(steps: list[RecipeStep], series: Optional[pd.Series]) -> Pipeline`
- `_leftover_pipeline(series: Optional[pd.Series], *, force_categorical: bool = False) -> Pipeline`
- `_get(row: Any, key: str) -> Any`
- `_safe(name: str) -> str`

#### `app/ml/split.py`

Phase 1 of training: partition the rows, before anything is fit.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `choose_strategy` | `spec` | `str` | Time beats group beats random: an explicit time column is the strongest statement about how rows are ordered, so it wins.. |
| `cv_splitter` | `strategy, problem, y_train, groups_train, cv_folds, rs, gap` | `constructed/called value` | The cross-validation splitter that matches how rows are generated. |
| `time_sort_order` | `data, spec` | `constructed/called value` | The chronological row order of a time-strategy run — ONE implementation, used by the holdout split and by anyone needing the matching timestamps (e.g. |
| `holdout_split` | `X, y, groups_all, data, spec, problem, strategy` | `tuple` | Carve out the test set. |
| `resolve_frame` | `df, spec` | `tuple` | Work out what is being modelled, before any split. |
| `_target_summary` | `y, problem` | `dict` | What the target looks like on one side of the split.. |
| `_fold_sizes` | `splitter, X_train, y_train, groups_train` | `list[dict]` | The actual train/validation sizes of each CV fold — computed, not assumed.. |
| `plan_split` | `df, spec, strict_features, trusted_features` | `dict` | Compute the split the run WILL use, and everything a person needs to judge it — without fitting anything. |

**Signatures**

- `choose_strategy(spec: TrainSpec) -> str`
- `cv_splitter(strategy: Any, problem: Any, y_train: Any, groups_train: Any, cv_folds: Any, rs: Any, gap: Any = 0) -> Any`
- `time_sort_order(data: Any, spec: Any) -> Any`
- `holdout_split(X: Any, y: Any, groups_all: Any, data: Any, spec: Any, problem: Any, strategy: Any) -> Any`
- `resolve_frame(df: pd.DataFrame, spec: TrainSpec) -> Any`
- `_target_summary(y: pd.Series, problem: ProblemType) -> dict`
- `_fold_sizes(splitter: Any, X_train: Any, y_train: Any, groups_train: Any) -> list[dict]`
- `plan_split(df: pd.DataFrame, spec: TrainSpec, *, strict_features: Optional[list[str]] = None, trusted_features: Optional[list[str]] = None) -> dict`

#### `app/ml/train_script_export.py`

C2: the training-script export.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_public_module` | `No external arguments` | `str` | sklearn classes live in private submodules ('sklearn.linear_model._logistic'); import them from the public parent so the emitted code reads normally.. |
| `_estimator_imports` | `No external arguments` | `list[str]` | Import lines for every estimator class in the given configs — nested pipeline steps and wrappers included — so their reprs execute as code.. |
| `_typed_positive` | `report, classes` | `NoneType, computed value` | The positive class with its ORIGINAL type: the report stores str() for JSON, but the emitted script must compare against the real labels.. |
| `emit_train_script` | `art, path` | `Path` | Generates output code or text for an export. |

**Signatures**

- `_public_module(cls: Any) -> str`
- `_estimator_imports(*estimators: Any) -> list[str]`
- `_typed_positive(report: Any, classes: Any) -> Any`
- `emit_train_script(art: TrainArtifacts, path: str | Path) -> Path`

#### `app/ml/trainer.py`

The training engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TrainArtifacts` (class) | Constructor fields / methods below | Instance | Everything a caller needs after training.. |
| `CandidateRuns` (class) | Constructor fields / methods below | Instance | Phase 4's input: cross-validation is DONE and the test set is UNREAD. |
| `build_finisher` | `X_train, high_card` | `ColumnTransformer` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `train_candidates` | `df, spec, recipe` | `CandidateRuns` | Phase 4, step 1: split, then cross-validate every candidate on TRAIN. |
| `_positive_class` | `y_train` | `tuple` | The class binary ranking metrics treat as the event: the MINORITY of the training partition — computed, because 'which outcome is rare' is a fact of the data, where the old convention (last in sort order) was an accident of label spelling. |
| `evaluate_champion` | `runs, model_id` | `TrainArtifacts` | Phase 4, step 2 — and the ONLY step that reads the test partition. |
| `train` | `df, spec, recipe` | `TrainArtifacts` | One-shot convenience: compare on CV, auto-select the CV winner, evaluate it once. |
| `_best_threshold_oof` | `est, X_train, y_train, cv, cv_kw, positive` | `float` | The decision threshold on the positive-class probability that maximises F1 on OUT-OF-FOLD predictions over the TRAINING partition. |
| `_perm_importance` | `est, X_test, y_test, primary, rs, top_k` | `NoneType, computed value` | Permutation importance on the holdout: how much the primary metric drops when each INPUT column is shuffled. |
| `_make_search` | `pipe, param_dist, strategy, spec, primary_scorer, cv` | `constructed/called value` | Build a hyperparameter search over the estimator step. |
| `_rank` | `results, primary` | `list[ModelResult]` | Private helper used by this module's workflow. |

**Signatures**

- `build_finisher(X_train: pd.DataFrame, high_card: int = 20) -> ColumnTransformer`
- `train_candidates(df: pd.DataFrame, spec: TrainSpec, *, recipe: Optional[PreproRecipe] = None) -> CandidateRuns`
- `_positive_class(y_train: pd.Series) -> Any`
- `evaluate_champion(runs: CandidateRuns, model_id: Optional[str] = None) -> TrainArtifacts`
- `train(df: pd.DataFrame, spec: TrainSpec, *, recipe: Optional[PreproRecipe] = None) -> TrainArtifacts`
- `_best_threshold_oof(est: Any, X_train: Any, y_train: Any, cv: Any, cv_kw: Any, positive: Any = None) -> float`
- `_perm_importance(est: Any, X_test: Any, y_test: Any, primary: str, rs: int, top_k: int = 1000) -> Any`
- `_make_search(pipe: Pipeline, param_dist: dict, strategy: str, spec: TrainSpec, primary_scorer: Any, cv: Any) -> Any`
- `_rank(results: list[ModelResult], primary: str) -> list[ModelResult]`

#### `app/ml/tuning.py`

Phase 3 of training: plan the hyperparameter search, before it runs.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_optuna_available` | `No external arguments` | `bool` | Private helper used by this module's workflow. |
| `min_fold_train_size` | `splitter, X, y, groups, cv_folds` | `int` | The SMALLEST number of rows any CV fit will see. |
| `_mlp_weights` | `width, hidden` | `int` | Approximate trainable weights of an MLP: input->h1->...->output.. |
| `adapt_space` | `model_id, base_space, traits, min_fold_train` | `dict` | Reshape an algorithm's standard grid to THIS training partition. |
| `space_size` | `space` | `int` | Exhaustive combinations in a discrete space.. |
| `resolve_method` | `requested, n_combos, budget, optuna_ok` | `dict` | Map the requested strategy to the one that will actually run, with the reasoning attached. |
| `_display_value` | `v` | `str` | Private helper used by this module's workflow. |
| `plan_tuning` | `model_ids, X_train, y_train, groups_train, problem, spec` | `dict` | The search each selected model WILL get, priced in fits — computed from the same traits, the same splitter, and the same adaptation and method rules the trainer uses, without fitting anything.. |

**Signatures**

- `_optuna_available() -> bool`
- `min_fold_train_size(splitter: Any, X: Any, y: Any, groups: Any = None, cv_folds: int = 5) -> int`
- `_mlp_weights(width: int, hidden: tuple) -> int`
- `adapt_space(model_id: str, base_space: dict, traits: dict, min_fold_train: int) -> dict`
- `space_size(space: dict) -> int`
- `resolve_method(requested: str, n_combos: int, budget: int, optuna_ok: Optional[bool] = None) -> dict`
- `_display_value(v: Any) -> str`
- `plan_tuning(model_ids: list[str], X_train: pd.DataFrame, y_train: pd.Series, groups_train: Any, problem: ProblemType, spec: TrainSpec) -> dict`

#### `app/ml/types.py`

Shared types for the PrePro Auto ML pipeline.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `ProblemType` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `LeakageGuarantee` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TrainSpec` (class) | Constructor fields / methods below | Instance | What the user asked for. |
| `FoldScore` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ModelResult` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ModelResult.ok` | `No external arguments` | `bool` | Supporting operation used by this module's workflow. |
| `LeakageReport` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TrainReport` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TrainReport.best` | `No external arguments` | `ModelResult` | Supporting operation used by this module's workflow. |
| `higher_is_better` | `metric` | `bool` | Supporting operation used by this module's workflow. |

**Signatures**

- `ok(self: Any) -> bool`
- `best(self: Any) -> ModelResult`
- `higher_is_better(metric: str) -> bool`

### app.models

Persistent database entities and their relationships.

#### `app/models/__init__.py`

Import all models here so that: 1.

No functions or classes; package marker or constants only.

#### `app/models/decision.py`

DecisionCard model.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_uuid` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `DecisionStatus` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `DecisionCard` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `DecisionCard.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_uuid() -> str`
- `_now() -> datetime`
- `__repr__(self: Any) -> str`

#### `app/models/forecast.py`

ForecastRecord — one issued prediction, keyed by WHEN it was made and WHAT moment it describes.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_uuid` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `ForecastRecord` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `ForecastRecord.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_uuid() -> str`
- `_now() -> datetime`
- `__repr__(self: Any) -> str`

#### `app/models/foundation_run.py`

FoundationRun — one zero-shot forecast run (TimesFM) on a time-series job.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_run_id` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `FoundationRun` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `FoundationRun.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_run_id() -> str`
- `_now() -> datetime`
- `__repr__(self: Any) -> str`

#### `app/models/job.py`

ORM models for PrePro Auto.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_uuid` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `JobStatus` (class) | Constructor fields / methods below | Instance | Lifecycle states of a preprocessing job.. |
| `Domain` (class) | Constructor fields / methods below | Instance | Preprocessing domain — selects which method set to use.. |
| `PipelineJob` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `PipelineJob.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_uuid() -> str`
- `_now() -> datetime`
- `__repr__(self: Any) -> str`

#### `app/models/ml_run.py`

MLRun — a persisted trained-model run.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `MLRun` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `MLRun.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_now() -> datetime`
- `__repr__(self: Any) -> str`

#### `app/models/snapshot.py`

Snapshot + TransformationLog models.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_uuid` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_now` | `No external arguments` | `datetime` | Private helper used by this module's workflow. |
| `PipelineSnapshot` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `PipelineSnapshot.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `TransformationLog` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TransformationLog.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `_uuid() -> str`
- `_now() -> datetime`
- `__repr__(self: Any) -> str`
- `__repr__(self: Any) -> str`

### app.notebook

Supporting package.

#### `app/notebook.py`

Notebook bridge: use PrePro Auto directly from a Jupyter notebook with NO file upload.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_free_port` | `preferred` | `int` | Return an open localhost port, trying a preferred one first.. |
| `register_dataframe` | `df, filename, domain, dataset_type` | `str` | Register an in-memory DataFrame as a PrePro Auto job WITHOUT an HTTP upload. |
| `_start_server_background` | `port` | `None` | Run uvicorn in a daemon thread so the notebook stays interactive.. |
| `ensure_server` | `port` | `int` | Start the local server once; return the port it is listening on.. |
| `_utc_naive` | `dt` | `NoneType, computed value, constructed/called value` | Normalise a timestamp for comparison. |
| `_describe_edit` | `before, after` | `dict` | What a notebook push actually changed, in terms an exported pipeline can print: shape, columns added/removed, and dtype changes. |
| `_stages_awaiting_execution` | `job_id, job, db` | `dict[str, int]` | Stages whose decisions are settled but not yet applied to the data. |
| `_DbScope` (class) | Constructor fields / methods below | Instance | A short-lived DB session that always reads committed state. |
| `_DbScope.__enter__` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `_DbScope.__exit__` | `No external arguments` | `bool` | Private helper used by this module's workflow. |
| `Session` (class) | Constructor fields / methods below | Instance | A live, two-way link between the notebook and the locally-hosted workbench. |
| `Session.__init__` | `job_id, port` | `None / side effect` | Private helper used by this module's workflow. |
| `Session.url` | `No external arguments` | `str` | Supporting operation used by this module's workflow. |
| `Session._job` | `db` | `computed value` | Private helper used by this module's workflow. |
| `Session.version` | `No external arguments` | `int` | The active version number (0 = the raw data you launched with).. |
| `Session.farm` | `assets, name, grid_spacing_km` | `dict` | Store the per-asset farm layout (time-series jobs). |
| `Session.weather` | `start, end, source, variables, model, granularity, utc_offset_hours, merge` | `dict` | Fetch Open-Meteo weather for every farm asset and merge it into the dataset (versioned + audited; undo works). |
| `Session.issue_forecasts` | `run_ids` | `dict` | Issue one prediction per trained forecast run from the LATEST data row (issue_time = the data's own timestamp; re-issuing on unchanged data is an idempotent skip). |
| `Session.reconcile_forecasts` | `No external arguments` | `dict` | Fill actuals for stored forecasts whose target_time now exists in the data. |
| `Session.forecast_accuracy` | `No external arguments` | `dict` | Live skill per (run, horizon) from REALIZED actuals — including skill vs the persistence prediction captured at issue time.. |
| `Session.schedule_forecasts` | `run_ids, interval_minutes` | `dict` | Start the in-process issue+reconcile loop (default every 2 h). |
| `Session.stop_forecast_schedule` | `No external arguments` | `dict` | Supporting operation used by this module's workflow. |
| `Session.timesfm_status` | `No external arguments` | `dict` | Is TimesFM usable here: installed, device, cached weights, licence.. |
| `Session.timesfm_check` | `target, horizon_steps` | `dict` | Every readiness check, pass or fail with its number. |
| `Session.timesfm` | `target, horizon_steps` | `'TimesFMRun'` | Forecast `target` `horizon_steps` ahead with TimesFM 2.5, zero-shot: nothing is fit, no split, no tuning. |
| `Session.timesfm_runs` | `No external arguments` | `list` | Runs on this job, newest first — started from here or from the tab.. |
| `Session.forecast_series` | `runs, join` | `tuple` | Actual vs every issued prediction in the store on one time axis, as a DataFrame (columns: t, actual, persistence, one per run), plus the per-run errors on the SAME rows. |
| `Session.forecast_series_html` | `path, runs, join` | `str` | The comparison chart as ONE self-contained .html file (Plotly and the data embedded — opens offline in any browser). |
| `Session.contract` | `run_id` | `dict` | The model input contract of a trained run (see /ml/runs/{id}/contract).. |
| `Session.prune_run` | `run_id, threshold, apply` | `dict` | Evidence-gated pruning: drop features below a normalised-importance threshold and re-run the champion's CV on the kept set (CV-only — the test set is not read). |
| `Session.save_template` | `spec` | `dict` | Save a deliverable template (validated against the current data). |
| `Session.templates` | `No external arguments` | `dict` | The job's saved deliverable templates.. |
| `Session.template_presets` | `No external arguments` | `dict` | Starting-point specs generated from THIS job's columns.. |
| `Session.render_template` | `name_or_spec, path` | `tuple` | Render a deliverable. |
| `Session.physics` | `domain, apply` | `dict` | Run the renewables physics stage (time-series jobs only). |
| `Session.df` | `No external arguments` | `constructed/called value` | The live dataset — re-read every time you touch it. |
| `Session.state` | `No external arguments` | `dict` | Everything the UI and the notebook agree on right now: active version, its label, shape, undo/redo availability, and the decision counts. |
| `Session.status` | `No external arguments` | `dict` | Print a short human summary of the live session; also returns state().. |
| `Session.current` | `quiet` | `computed value` | Return the CURRENT (active-version) dataframe, including everything done in the browser since the last call. |
| `Session.evidence` | `decision_id` | `dict` | Up to five real rows saved when a cleaning card was analysed.. |
| `Session.update` | `df, label, reanalyze` | `computed value` | Push a notebook-edited dataframe to the UI as a new committed version. |
| `Session.__repr__` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `TimesFMRun` (class) | Constructor fields / methods below | Instance | A finished zero-shot run. |
| `TimesFMRun.__init__` | `session, payload` | `None / side effect` | Private helper used by this module's workflow. |
| `TimesFMRun.backtest` | `No external arguments` | `dict` | Scores on the held-back windows: TimesFM, persistence, seasonal-naive, skill, q10–q90 coverage, error by lead.. |
| `TimesFMRun.forecast` | `No external arguments` | `constructed/called value` | The forecast beyond the data as a DataFrame — every value column is a prediction (p50, q10, q90), none is a measurement.. |
| `TimesFMRun.export` | `path, fmt` | `str` | Write the forecast as CSV (manifest as '#' header lines) or the chart as one offline .html; fmt is taken from the extension.. |
| `TimesFMRun.issue` | `No external arguments` | `dict` | Put the forecast into the forecast store (one record per lead), so reconcile/accuracy and the comparison chart treat it like any run.. |
| `TimesFMRun.discard` | `No external arguments` | `dict` | Supporting operation used by this module's workflow. |
| `TimesFMRun.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `launch` | `df, domain, dataset_type, port, open_browser` | `Session` | Register a DataFrame, or reopen a Session's existing job with its history. |
| `connect` | `workbench_url, open_browser` | `Session` | Attach to an existing local UI job without uploading or resetting it. |
| `launch_file` | `file_path, domain, dataset_type, port, open_browser` | `Session` | Read a file from disk using PrePro Auto's encoding/delimiter-detecting reader, then launch the workbench against it. |

**Signatures**

- `_free_port(preferred: int = 8721) -> int`
- `register_dataframe(df: Any, *, filename: str = 'notebook_dataframe', domain: str = 'general', dataset_type: str = 'tabular') -> str`
- `_start_server_background(port: int) -> None`
- `ensure_server(port: int | None = None) -> int`
- `_utc_naive(dt: Any) -> Any`
- `_describe_edit(before: Any, after: Any) -> dict`
- `_stages_awaiting_execution(job_id: str, job: Any, db: Any) -> dict[str, int]`
- `__enter__(self: Any) -> Any`
- `__exit__(self: Any, *exc: Any) -> Any`
- `__init__(self: Any, job_id: str, port: int) -> Any`
- `url(self: Any) -> str`
- `_job(self: Any, db: Any) -> Any`
- `version(self: Any) -> int`
- `farm(self: Any, assets: list, *, name: str | None = None, grid_spacing_km: float | None = None) -> dict`
- `weather(self: Any, start: str, end: str, *, source: str = 'archive', variables: list | None = None, model: str | None = None, granularity: str = 'minutely_15', utc_offset_hours: float | None = None, merge: bool = True) -> dict`
- `issue_forecasts(self: Any, run_ids: list) -> dict`
- `reconcile_forecasts(self: Any) -> dict`
- `forecast_accuracy(self: Any) -> dict`
- `schedule_forecasts(self: Any, run_ids: list, interval_minutes: float = 120.0) -> dict`
- `stop_forecast_schedule(self: Any) -> dict`
- `timesfm_status(self: Any) -> dict`
- `timesfm_check(self: Any, target: str, horizon_steps: int = 96) -> dict`
- `timesfm(self: Any, target: str, horizon_steps: int = 96) -> 'TimesFMRun'`
- `timesfm_runs(self: Any) -> list`
- `forecast_series(self: Any, runs: list | None = None, join: str = 'latest') -> Any`
- `forecast_series_html(self: Any, path: str, runs: list | None = None, join: str = 'latest') -> str`
- `contract(self: Any, run_id: str) -> dict`
- `prune_run(self: Any, run_id: str, threshold: float, *, apply: bool = False) -> dict`
- `save_template(self: Any, spec: dict) -> dict`
- `templates(self: Any) -> dict`
- `template_presets(self: Any) -> dict`
- `render_template(self: Any, name_or_spec: Any, *, path: str | None = None) -> Any`
- `physics(self: Any, domain: str, *, apply: bool = False, **site: Any) -> dict`
- `df(self: Any) -> Any`
- `state(self: Any) -> dict`
- `status(self: Any) -> dict`
- `current(self: Any, *, quiet: bool = False) -> Any`
- `evidence(self: Any, decision_id: str) -> dict`
- `update(self: Any, df: Any, *, label: str = 'notebook_edit', reanalyze: bool = True) -> Any`
- `__repr__(self: Any) -> Any`
- `__init__(self: Any, session: 'Session', payload: dict) -> Any`
- `backtest(self: Any) -> dict`
- `forecast(self: Any) -> Any`
- `export(self: Any, path: str, fmt: str | None = None) -> str`
- `issue(self: Any) -> dict`
- `discard(self: Any) -> dict`
- `__repr__(self: Any) -> str`
- `launch(df: Any, *, domain: str = 'general', dataset_type: str = 'tabular', port: int | None = None, open_browser: bool = False) -> Session`
- `connect(workbench_url: str, *, open_browser: bool = False) -> Session`
- `launch_file(file_path: Any, *, domain: str = 'general', dataset_type: str = 'tabular', port: int | None = None, open_browser: bool = False) -> Session`

### app.preprocessing

Pure data profiling, cleaning, type, and time-series algorithms.

#### `app/preprocessing/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/preprocessing/abbreviations.py`

Column-name abbreviation dictionary.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_normalise` | `name` | `str` | Lowercase and strip separators/spaces for dictionary lookup.. |
| `expand_name` | `column_name` | `dict | None` | Try to expand a column name using the dictionary. |

**Signatures**

- `_normalise(name: str) -> str`
- `expand_name(column_name: str) -> dict | None`

#### `app/preprocessing/correlation.py`

Correlation + data-leakage detection engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_numeric_frame` | `df, profile_columns` | `pd.DataFrame` | Subset to numeric columns that are NOT identifiers.. |
| `find_correlated_pairs` | `df, profile_columns` | `list[dict]` | Return highly-correlated numeric column pairs (|corr| >= threshold). |
| `detect_leakage` | `df, profile_columns, target_column` | `list[dict]` | Detect potential leakage / useless columns. |

**Signatures**

- `_numeric_frame(df: pd.DataFrame, profile_columns: list[dict]) -> pd.DataFrame`
- `find_correlated_pairs(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]`
- `detect_leakage(df: pd.DataFrame, profile_columns: list[dict], target_column: str | None = None) -> list[dict]`

#### `app/preprocessing/encoding.py`

Categorical encoding selection engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `recommend_encoding` | `series, column, target_column` | `dict | None` | Recommend an encoding for one column. |
| `_rec` | `name, action, label, conf, reason, params` | `dict` | Private helper used by this module's workflow. |
| `select_encodings` | `df, profile_columns, target_column` | `list[dict]` | Recommend encodings for every categorical-like column.. |

**Signatures**

- `recommend_encoding(series: pd.Series, column: dict, target_column: str | None = None) -> dict | None`
- `_rec(name: Any, action: Any, label: Any, conf: Any, reason: Any, params: Any) -> dict`
- `select_encodings(df: pd.DataFrame, profile_columns: list[dict], target_column: str | None = None) -> list[dict]`

#### `app/preprocessing/imputation.py`

Imputation executor.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_free_memory` | `No external arguments` | `None` | Release freed objects between heavy ops so peak RAM = one model at a time.. |
| `_col_stats` | `series` | `dict` | Small stats summary used for the audit before/after record.. |
| `apply_action` | `df, column, action, params` | `tuple[pd.DataFrame, dict, dict]` | Apply one action to `column` of `df`. |
| `_simple_fill` | `df, column, how` | `pd.DataFrame` | Private helper used by this module's workflow. |
| `_numeric_matrix` | `df, target` | `list[str]` | Numeric columns used as predictors for KNN/MICE (always includes target).. |
| `_knn_impute` | `df, column, k` | `tuple[pd.DataFrame, dict]` | Private helper used by this module's workflow. |
| `_mice_impute` | `df, column` | `tuple[pd.DataFrame, dict]` | Private helper used by this module's workflow. |
| `_apply_scaling` | `df, column, action` | `tuple[pd.DataFrame, dict]` | Apply a scaler/transform to one numeric column in place (on the copy). |
| `_apply_encoding` | `df, column, action, params` | `tuple` | Apply a categorical encoding to one column (operating on the copy). |

**Signatures**

- `_free_memory() -> None`
- `_col_stats(series: pd.Series) -> dict`
- `apply_action(df: pd.DataFrame, column: str, action: str, params: dict | None = None) -> tuple[pd.DataFrame, dict, dict]`
- `_simple_fill(df: pd.DataFrame, column: str, how: str) -> pd.DataFrame`
- `_numeric_matrix(df: pd.DataFrame, target: str) -> list[str]`
- `_knn_impute(df: pd.DataFrame, column: str, k: int = 5) -> tuple[pd.DataFrame, dict]`
- `_mice_impute(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, dict]`
- `_apply_scaling(df: pd.DataFrame, column: str, action: str) -> tuple[pd.DataFrame, dict]`
- `_apply_encoding(df: pd.DataFrame, column: str, action: str, params: dict) -> Any`

#### `app/preprocessing/missing_values.py`

Missing-value analysis engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_is_numeric_type` | `refined_type` | `bool` | Answers the named yes/no condition. |
| `_is_categorical_type` | `refined_type` | `bool` | Answers the named yes/no condition. |
| `detect_mechanism` | `df, column` | `tuple[str, str]` | Classify the missingness mechanism for one column. |
| `_conf` | `x` | `float` | Clamp a computed confidence into a sane, honest band. |
| `recommend_strategy` | `df, column, refined_type, missing_rate` | `dict` | Produce a full recommendation for one column with missing values. |
| `analyze_missing` | `df, profile_columns` | `list[dict]` | Run missing-value analysis across all columns. |

**Signatures**

- `_is_numeric_type(refined_type: str) -> bool`
- `_is_categorical_type(refined_type: str) -> bool`
- `detect_mechanism(df: pd.DataFrame, column: str) -> tuple[str, str]`
- `_conf(x: float) -> float`
- `recommend_strategy(df: pd.DataFrame, column: str, refined_type: str, missing_rate: float) -> dict`
- `analyze_missing(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]`

#### `app/preprocessing/outliers.py`

Outlier detection engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_numeric_series` | `series` | `pd.Series` | Private helper used by this module's workflow. |
| `iqr_bounds` | `series, k` | `tuple[float, float]` | Supporting operation used by this module's workflow. |
| `modified_zscore` | `series` | `pd.Series` | Hampel modified Z-score: 0.6745 * (x - median) / MAD. |
| `detect_univariate` | `series, column_name` | `dict | None` | Detect univariate outliers in one numeric column. |
| `detect_multivariate` | `df` | `dict | None` | Detect multivariate outlier ROWS using Isolation Forest over all numeric columns. |
| `_py` | `v` | `computed value, constructed/called value` | Convert numpy scalar to native python for JSON safety.. |
| `detect_outliers` | `df, profile_columns` | `list[dict]` | Run univariate detection on every numeric column + one multivariate pass. |

**Signatures**

- `_numeric_series(series: pd.Series) -> pd.Series`
- `iqr_bounds(series: pd.Series, k: float = _IQR_K) -> tuple[float, float]`
- `modified_zscore(series: pd.Series) -> pd.Series`
- `detect_univariate(series: pd.Series, column_name: str) -> dict | None`
- `detect_multivariate(df: pd.DataFrame) -> dict | None`
- `_py(v: Any) -> Any`
- `detect_outliers(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]`

#### `app/preprocessing/profiler.py`

Statistical profiler.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_safe_float` | `x` | `float | None` | Private helper used by this module's workflow. |
| `_outlier_rate` | `s` | `float | None` | Share of values beyond the 1.5×IQR fence, with the fence measured on the data MINUS any dominant point mass. |
| `_numeric_stats` | `series` | `dict` | Private helper used by this module's workflow. |
| `_mixed_type_rate` | `series` | `float | None` | For object/string columns: the share of non-null values that parse as numbers. |
| `_inconsistency_rate` | `series` | `float | None` | For categorical-ish columns: how much cardinality collapses after normalising case and whitespace. |
| `_top_values` | `series, k` | `list[dict]` | Private helper used by this module's workflow. |
| `profile_column` | `series` | `dict` | Computes descriptive statistics and quality signals from the data. |
| `compute_quality_score` | `columns, n_rows, duplicate_row_rate` | `float` | A single 0-100 score summarising dataset cleanliness. |
| `quality_report` | `columns, n_rows, duplicate_row_rate` | `dict` | The quality score together with the per-dimension breakdown behind it. |
| `profile_dataframe` | `df, use_llm` | `dict` | Produce the full dataset profile. |

**Signatures**

- `_safe_float(x: Any) -> float | None`
- `_outlier_rate(s: pd.Series) -> float | None`
- `_numeric_stats(series: pd.Series) -> dict`
- `_mixed_type_rate(series: pd.Series) -> float | None`
- `_inconsistency_rate(series: pd.Series) -> float | None`
- `_top_values(series: pd.Series, k: int = 5) -> list[dict]`
- `profile_column(series: pd.Series) -> dict`
- `compute_quality_score(columns: list[dict], n_rows: int, duplicate_row_rate: float = 0.0) -> float`
- `quality_report(columns: list[dict], n_rows: int, duplicate_row_rate: float = 0.0) -> dict`
- `profile_dataframe(df: pd.DataFrame, use_llm: bool = True) -> dict`

#### `app/preprocessing/scaling.py`

Scaling / normalization selection engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_numeric` | `series` | `pd.Series` | Private helper used by this module's workflow. |
| `is_gaussian` | `s` | `tuple[bool, float, str]` | Test normality. |
| `_outlier_rate` | `s` | `float` | Private helper used by this module's workflow. |
| `select_scaler` | `series, column_name` | `dict | None` | Choose a scaler for one numeric column. |
| `_rec` | `col, action, label, conf, reason, skew, out_rate` | `dict` | Private helper used by this module's workflow. |
| `select_scalers` | `df, profile_columns` | `list[dict]` | Run scaler selection on every continuous/discrete numeric column. |

**Signatures**

- `_numeric(series: pd.Series) -> pd.Series`
- `is_gaussian(s: pd.Series) -> tuple[bool, float, str]`
- `_outlier_rate(s: pd.Series) -> float`
- `select_scaler(series: pd.Series, column_name: str) -> dict | None`
- `_rec(col: Any, action: Any, label: Any, conf: Any, reason: Any, skew: Any, out_rate: Any) -> dict`
- `select_scalers(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]`

#### `app/preprocessing/semantics.py`

Column semantics enricher.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_name_tokens` | `name` | `set[str]` | Private helper used by this module's workflow. |
| `_heuristic_refine_type` | `name, stat_type` | `tuple[str, str | None]` | Correct the statistical type using the column name. |
| `_sample_values` | `series, k` | `list[str]` | Private helper used by this module's workflow. |
| `enrich_column` | `series, profiled` | `dict` | Enrich one column's profile dict (from profiler.profile_column) with semantics. |
| `_build_llm_prompt` | `columns_for_llm` | `tuple[str, str]` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `enrich_columns_with_llm` | `df, columns` | `list[dict]` | Optional LLM batch enrichment for ALL columns in ONE call. |

**Signatures**

- `_name_tokens(name: str) -> set[str]`
- `_heuristic_refine_type(name: str, stat_type: str) -> tuple[str, str | None]`
- `_sample_values(series: pd.Series, k: int) -> list[str]`
- `enrich_column(series: pd.Series, profiled: dict) -> dict`
- `_build_llm_prompt(columns_for_llm: list[dict]) -> tuple[str, str]`
- `enrich_columns_with_llm(df: pd.DataFrame, columns: list[dict]) -> list[dict]`

#### `app/preprocessing/time_index.py`

Time-index analysis and repair (Stage 0 of the time-series pipeline).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_parse_datetime` | `series, epoch_unit` | `tuple` | Parse a series to datetimes. |
| `_epoch_unit_for` | `series` | `str | None` | Return "s"/"ms" if ≥99% of non-null numeric values sit in that epoch window (window bounds above), else None.. |
| `_sample_non_null` | `series, k` | `pd.Series` | Deterministic evenly-spaced sample of non-null values (no RNG).. |
| `detect_time_columns` | `df` | `list[dict]` | Score every column as a potential time index. |
| `_freq_label` | `seconds` | `str` | Human label for a step size, exact — '15 min', '1 h', '1 d', '90 s'.. |
| `analyze_time_series` | `df, column, epoch_unit` | `dict` | Full diagnosis of `column` as the time index. |
| `apply_ts_action` | `df, column, action, params` | `tuple[pd.DataFrame, dict, dict]` | Execute one time-index repair. |

**Signatures**

- `_parse_datetime(series: pd.Series, epoch_unit: str | None = None) -> Any`
- `_epoch_unit_for(series: pd.Series) -> str | None`
- `_sample_non_null(series: pd.Series, k: int = _DETECT_SAMPLE) -> pd.Series`
- `detect_time_columns(df: pd.DataFrame) -> list[dict]`
- `_freq_label(seconds: float) -> str`
- `analyze_time_series(df: pd.DataFrame, column: str, epoch_unit: str | None = None) -> dict`
- `apply_ts_action(df: pd.DataFrame, column: str | None, action: str, params: dict) -> tuple[pd.DataFrame, dict, dict]`

#### `app/preprocessing/transforms.py`

Transform engine — full developer control over the dataset.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TransformError` (class) | Constructor fields / methods below | Instance | Raised when a transform is invalid or unsafe.. |
| `normalize_preset_params` | `operation, params` | `dict` | Canonicalise common AI aliases before execution/code generation.. |
| `_require` | `params` | `None / side effect` | Private helper used by this module's workflow. |
| `op_rename_column` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_drop_columns` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_drop_rows` | `df, params` | `tuple` | Drop rows by index list, or by a simple condition on a column.. |
| `op_create_column` | `df, params` | `tuple` | Create a new column: constant value, or a copy of another column.. |
| `op_cast_type` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_fillna` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_replace_values` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_filter_rows` | `df, params` | `tuple` | Keep rows where column <op> value (others dropped).. |
| `op_filter_expr` | `df, params` | `tuple` | Keep or drop rows by a boolean condition over the whole dataframe, e.g. |
| `op_merge_columns` | `df, params` | `tuple` | Combine several columns into one via a separator (string join).. |
| `op_apply_math` | `df, params` | `tuple` | new = left <math> right, where left is a column and right is either another column ('right_column') or a scalar ('right_value').. |
| `op_map_values` | `df, params` | `tuple` | Remap categorical values via a dict (e.g. |
| `op_string_op` | `df, params` | `tuple` | Apply a string transform to a column: upper, lower, strip, title.. |
| `op_extract_number` | `df, params` | `tuple` | Extract the first number from each cell of a text column. |
| `op_regex_replace` | `df, params` | `tuple` | Replace text matching a regex pattern in a column (vectorised, safe).. |
| `op_group_aggregate` | `df, params` | `tuple` | Group-aggregate feature: for each row, the aggregate of `value_column` over its group (defined by `group_by`), broadcast back as a new column. |
| `op_sort` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `op_drop_duplicates` | `df, params` | `tuple` | Supporting operation used by this module's workflow. |
| `_pyrepr` | `v` | `str` | A safe literal representation for embedding user values in code.. |
| `_step_to_pandas` | `op, p` | `str` | Private helper used by this module's workflow. |
| `to_pandas_code` | `proposal` | `str` | Render a validated proposal (kind=batch steps, or kind=expression) as a runnable pandas snippet for a notebook where the dataframe is named `df`.. |
| `to_expression_code` | `proposal, frame` | `str | None` | Compile compatible notebook assignments into ONE sandbox expression. |
| `apply_preset` | `df, operation, params` | `constructed/called value` | Applies the requested transformation or state change. |
| `apply_batch` | `df, steps` | `tuple` | Apply a sequence of operations in order, returning (df, [summaries]). |
| `_SafeNamespace` (class) | Constructor fields / methods below | Instance | A tiny read-only namespace: only the names given, nothing behind them.. |
| `_SafeNamespace.__init__` | `label, members` | `None / side effect` | Private helper used by this module's workflow. |
| `_SafeNamespace.__getattr__` | `name` | `computed value` | Retrieves a computed or stored value for the caller. |
| `_SafeNamespace.__dir__` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_build_pd_namespace` | `No external arguments` | `constructed/called value` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `_build_np_namespace` | `No external arguments` | `constructed/called value` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `sandbox_globals` | `No external arguments` | `dict` | The ONLY globals an expression ever sees: no builtins, no real modules.. |
| `expression_violation` | `expr` | `str | None` | Validate a sandbox expression. |
| `_require_safe_expression` | `expr` | `None` | Private helper used by this module's workflow. |
| `normalize_expression` | `expression` | `tuple[str, str | None]` | (expression, note). |
| `_explain_expression_error` | `e, df` | `str` | A column typo is the most common failure; name the closest matches instead of echoing a bare KeyError.. |
| `_looks_like_assignment` | `expr` | `bool` | True if the text is an assignment statement rather than an expression.. |
| `evaluate_expression` | `df, expression` | `dict` | READ-ONLY evaluation: run an expression in the SAME sandbox apply uses (same safety validation, same globals) and DESCRIBE the result instead of committing anything — the data-questions mode ("how many rows have both columns at 0?") that precedes a transform. |
| `_records` | `frame` | `list[dict]` | Private helper used by this module's workflow. |
| `_native_cell` | `v` | `NoneType, computed value, constructed/called value` | Private helper used by this module's workflow. |
| `apply_expression` | `df, expression, target_column` | `tuple` | Evaluate a single pandas expression in a locked-down sandbox. |

**Signatures**

- `normalize_preset_params(operation: str, params: dict | None) -> dict`
- `_require(params: dict, *keys: Any) -> Any`
- `op_rename_column(df: Any, params: Any) -> Any`
- `op_drop_columns(df: Any, params: Any) -> Any`
- `op_drop_rows(df: Any, params: Any) -> Any`
- `op_create_column(df: Any, params: Any) -> Any`
- `op_cast_type(df: Any, params: Any) -> Any`
- `op_fillna(df: Any, params: Any) -> Any`
- `op_replace_values(df: Any, params: Any) -> Any`
- `op_filter_rows(df: Any, params: Any) -> Any`
- `op_filter_expr(df: Any, params: Any) -> Any`
- `op_merge_columns(df: Any, params: Any) -> Any`
- `op_apply_math(df: Any, params: Any) -> Any`
- `op_map_values(df: Any, params: Any) -> Any`
- `op_string_op(df: Any, params: Any) -> Any`
- `op_extract_number(df: Any, params: Any) -> Any`
- `op_regex_replace(df: Any, params: Any) -> Any`
- `op_group_aggregate(df: Any, params: Any) -> Any`
- `op_sort(df: Any, params: Any) -> Any`
- `op_drop_duplicates(df: Any, params: Any) -> Any`
- `_pyrepr(v: Any) -> str`
- `_step_to_pandas(op: str, p: dict) -> str`
- `to_pandas_code(proposal: dict) -> str`
- `to_expression_code(proposal: dict, frame: pd.DataFrame | None = None) -> str | None`
- `apply_preset(df: pd.DataFrame, operation: str, params: dict) -> Any`
- `apply_batch(df: pd.DataFrame, steps: list[dict]) -> Any`
- `__init__(self: Any, label: str, members: dict) -> Any`
- `__getattr__(self: Any, name: Any) -> Any`
- `__dir__(self: Any) -> Any`
- `_build_pd_namespace() -> Any`
- `_build_np_namespace() -> Any`
- `sandbox_globals() -> dict`
- `expression_violation(expr: str) -> str | None`
- `_require_safe_expression(expr: str) -> None`
- `normalize_expression(expression: str) -> tuple[str, str | None]`
- `_explain_expression_error(e: Exception, df: pd.DataFrame) -> str`
- `_looks_like_assignment(expr: str) -> bool`
- `evaluate_expression(df: pd.DataFrame, expression: str) -> dict`
- `_records(frame: pd.DataFrame) -> list[dict]`
- `_native_cell(v: Any) -> Any`
- `apply_expression(df: pd.DataFrame, expression: str, target_column: str | None) -> Any`

#### `app/preprocessing/ts_cleaning.py`

Time-aware cleaning: gap-structured missing values and context-aware outliers.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_missing_run_lengths` | `isna` | `pd.Series` | Length of the missing-run each cell belongs to (0 where present).. |
| `_fillable_mask` | `s, run_limit` | `pd.Series` | Cells that are missing AND inside a run of ≤ run_limit steps.. |
| `hampel_window` | `freq_seconds` | `int` | Window size (steps) from the detected frequency; see the rule above.. |
| `_true_window_mad` | `a` | `float` | MAD of one window around ITS OWN median: median(|w − median(w)|).. |
| `_hampel_scores` | `s, window` | `tuple` | (local_median, score) — score = |x−med| / (1.4826·windowed MAD). |
| `hampel_flags` | `s, window, k` | `tuple` | Boolean mask of Hampel-flagged cells plus the replacement medians.. |
| `_value_runs` | `s` | `tuple` | (run_id, run_len) over consecutive EQUAL non-null values.. |
| `stuck_threshold` | `s` | `int` | max(5, 5 × median natural run length) — see the rule above. |
| `stuck_report` | `s, threshold` | `dict` | Runs of one identical value ≥ threshold steps, grouped by value. |
| `gap_profile` | `s, run_limit` | `dict` | Missing-value structure of a series IN TIME ORDER.. |
| `_add_flag` | `df, col, suffix, mask` | `computed value` | Create/extend a 0/1 shadow column marking `mask` cells.. |
| `apply_ts_clean_action` | `df, column, action, params` | `tuple[pd.DataFrame, dict, dict]` | Same contract as apply_action: (df, before_stats, after_stats).. |

**Signatures**

- `_missing_run_lengths(isna: pd.Series) -> pd.Series`
- `_fillable_mask(s: pd.Series, run_limit: int) -> pd.Series`
- `hampel_window(freq_seconds: float | None) -> int`
- `_true_window_mad(a: np.ndarray) -> float`
- `_hampel_scores(s: pd.Series, window: int) -> Any`
- `hampel_flags(s: pd.Series, window: int, k: float = HAMPEL_K) -> Any`
- `_value_runs(s: pd.Series) -> Any`
- `stuck_threshold(s: pd.Series) -> int`
- `stuck_report(s: pd.Series, threshold: int | None = None) -> dict`
- `gap_profile(s: pd.Series, run_limit: int = SHORT_RUN) -> dict`
- `_add_flag(df: pd.DataFrame, col: str, suffix: str, mask: pd.Series) -> Any`
- `apply_ts_clean_action(df: pd.DataFrame, column: str | None, action: str, params: dict) -> tuple[pd.DataFrame, dict, dict]`

#### `app/preprocessing/ts_features.py`

Time-series feature engineering: lags, shifted rolling windows, calendar.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `seasonal_periods` | `freq_seconds, n_rows` | `dict` | Daily/weekly period lengths IN STEPS, if the frequency defines them and the data holds at least _MIN_CYCLES of each.. |
| `lag_candidates` | `freq_seconds, n_rows` | `list[int]` | Short lags + seasonal periods, capped to lags assessable in this data.. |
| `rolling_windows` | `freq_seconds, n_rows` | `list[dict]` | Windows worth summarising: ~1 hour and ~1 day of steps where the frequency defines them (else a 4-step short window), each with the label that explains it.. |
| `lag_strengths` | `s, candidates, seasonal` | `dict` | {"method": "pacf"|"acf", "strengths": {lag: coef}, "band": float, "method_note": str} — coef per candidate lag and the significance band it is measured against: ±z/√n (the white-noise bound) with z raised for the number of candidates tested (Bonferroni, family-wise 5 %). |
| `suggest_lags` | `strengths` | `list[int]` | Significant candidates (|coef| > band), strongest first, capped.. |
| `calendar_parts` | `freq_seconds, span_days` | `list[dict]` | Which calendar features this data can support, each with its reason. |
| `_existing_guard` | `df, names` | `list[str]` | Names already present are skipped, never overwritten.. |
| `apply_ts_feature_action` | `df, column, action, params` | `tuple[pd.DataFrame, dict, dict]` | Same contract as apply_action: (df, before, after).. |

**Signatures**

- `seasonal_periods(freq_seconds: float | None, n_rows: int) -> dict`
- `lag_candidates(freq_seconds: float | None, n_rows: int) -> list[int]`
- `rolling_windows(freq_seconds: float | None, n_rows: int) -> list[dict]`
- `lag_strengths(s: pd.Series, candidates: list[int], seasonal: 'list[int] | set[int] | None' = None) -> dict`
- `suggest_lags(strengths: dict) -> list[int]`
- `calendar_parts(freq_seconds: float | None, span_days: float) -> list[dict]`
- `_existing_guard(df: pd.DataFrame, names: list[str]) -> list[str]`
- `apply_ts_feature_action(df: pd.DataFrame, column: str | None, action: str, params: dict) -> tuple[pd.DataFrame, dict, dict]`

#### `app/preprocessing/ts_physics.py`

Renewables physics pack: wind and solar features from first principles.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `temperature_to_kelvin` | `t` | `tuple[pd.Series, str]` | °C or K by magnitude: median in [-60, 80] reads as °C.. |
| `pressure_to_pa` | `p` | `tuple[pd.Series, str]` | hPa or Pa by magnitude: median in [800, 1100] reads as hPa.. |
| `solar_position` | `utc, lat_deg, lon_deg` | `tuple` | (elevation_deg, cos_zenith) for tz-naive UTC timestamps.. |
| `to_utc_naive` | `t, utc_offset_hours` | `tuple` | Normalise a datetime series to tz-naive UTC. |
| `haurwitz_ghi` | `cos_zenith` | `np.ndarray` | Haurwitz clear-sky GHI [W/m²]: 1098·cosZ·exp(−0.057/cosZ), 0 at night.. |
| `hub_wind_speed` | `v_low, h_low, v_high, h_high, hub_height, alpha_fallback` | `tuple` | (ws_hub, alpha_used, method) — per-row values; `method` names how each row was computed (no silent fallbacks): fitted_power_law α fit from the two heights, extrapolated to hub log_interp hub lies BETWEEN the heights → log-height interp fixed_alpha_from_low degenerate shear layer (h_high ≤ h_low + 2 m) fixed_alpha_calm near-calm lower anemometer (< 0.1 m/s) fixed_alpha_single only one measurement height available at_hub_height the measurement IS at hub height (±1 m). |
| `_flag` | `df, col, mask` | `pd.DataFrame` | Private helper used by this module's workflow. |
| `apply_ts_physics_action` | `df, column, action, params` | `tuple[pd.DataFrame, dict, dict]` | Same contract as apply_action: (df, before, after).. |

**Signatures**

- `temperature_to_kelvin(t: pd.Series) -> tuple[pd.Series, str]`
- `pressure_to_pa(p: pd.Series) -> tuple[pd.Series, str]`
- `solar_position(utc: pd.Series, lat_deg: float, lon_deg: float) -> Any`
- `to_utc_naive(t: pd.Series, utc_offset_hours: float | None) -> Any`
- `haurwitz_ghi(cos_zenith: np.ndarray) -> np.ndarray`
- `hub_wind_speed(v_low: pd.Series, h_low: float, v_high: pd.Series | None, h_high: float | None, hub_height: float, alpha_fallback: float = ALPHA_DEFAULT) -> Any`
- `_flag(df: pd.DataFrame, col: str, mask: pd.Series) -> pd.DataFrame`
- `apply_ts_physics_action(df: pd.DataFrame, column: str | None, action: str, params: dict) -> tuple[pd.DataFrame, dict, dict]`

#### `app/preprocessing/ts_quality.py`

Time-series quality score: 7 dimensions, weights fixed, arithmetic visible.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_dim` | `dimension, severity, detail` | `dict` | Private helper used by this module's workflow. |
| `compute_ts_quality` | `df, time_column, epoch_unit` | `dict` | Score `df` as a time series. |

**Signatures**

- `_dim(dimension: str, severity: float, detail: str) -> dict`
- `compute_ts_quality(df: pd.DataFrame, time_column: str | None = None, epoch_unit: str | None = None) -> dict`

#### `app/preprocessing/type_inference.py`

Type inference engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `SemanticType` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `_sample_non_null` | `series, n` | `pd.Series` | Take up to n non-null values to test patterns against (keeps it fast).. |
| `_match_rate` | `values, pattern` | `float` | Fraction of string values matching a regex pattern.. |
| `_try_datetime_rate` | `values` | `float` | Fraction of values that parse as dates. |
| `_scaled` | `floor, ceiling, value, at_floor, at_ceiling` | `float` | Map an observed statistic onto a confidence band. |
| `infer_column_type` | `series` | `dict` | Infer the semantic type of a single column. |

**Signatures**

- `_sample_non_null(series: pd.Series, n: int = 200) -> pd.Series`
- `_match_rate(values: pd.Series, pattern: re.Pattern) -> float`
- `_try_datetime_rate(values: pd.Series) -> float`
- `_scaled(floor: float, ceiling: float, value: float, at_floor: float, at_ceiling: float) -> float`
- `infer_column_type(series: pd.Series) -> dict`

### app.schemas

Supporting package.

#### `app/schemas/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

### app.schemas.decision

Supporting package.

#### `app/schemas/decision.py`

Schemas for DecisionCards and stage execution responses..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `DecisionCardOut` (class) | Constructor fields / methods below | Instance | A single DecisionCard returned to the developer.. |
| `StageRunResponse` (class) | Constructor fields / methods below | Instance | Returned after running a stage.. |
| `DecisionApprove` (class) | Constructor fields / methods below | Instance | Body for approving a card (optionally overriding params).. |
| `DecisionOverride` (class) | Constructor fields / methods below | Instance | Body for overriding a card with a different action.. |

**Signatures**


### app.schemas.execution

Supporting package.

#### `app/schemas/execution.py`

Schemas for stage execution, snapshots, and the transformation audit log..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TransformationOut` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `StageExecuteResponse` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `SnapshotOut` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TransformationLogOut` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |

**Signatures**


### app.schemas.job

Supporting package.

#### `app/schemas/job.py`

Pydantic schemas: the shapes of data going in and out of the API.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `JobCreateResponse` (class) | Constructor fields / methods below | Instance | Returned immediately after a successful upload.. |
| `JobDetail` (class) | Constructor fields / methods below | Instance | Full job detail returned by GET /datasets/{job_id}.. |
| `ColumnInfo` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `DatasetPreview` (class) | Constructor fields / methods below | Instance | Returned by GET /datasets/{job_id}/preview.. |
| `ProfileResponse` (class) | Constructor fields / methods below | Instance | Returned by POST /datasets/{job_id}/profile and GET .../profile.. |
| `HealthResponse` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |

**Signatures**


### app.services

Application workflows: storage, versions, decisions, exports, and integrations.

#### `app/services/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/services/cfsv2_source.py`

CFSv2 long-range wind source (16–30 day horizons) — optional extra.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `bilinear_weights` | `lat, lon, grid_lats, grid_lons` | `tuple` | (indices, weights) of the 4 grid nodes surrounding (lat, lon) on a regular grid, for bilinear interpolation. |
| `interpolate_field` | `values_2d, grid_lats, grid_lons, lat, lon` | `float` | Bilinear value of a 2-D field (lat × lon) at one point.. |
| `_require_eccodes` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `flxf_url` | `valid_time, member, init_time` | `str` | URL of one 6-hourly flxf GRIB2 file on NOMADS.. |
| `fetch_cfsv2_wind` | `points, init_time, forecast_days, member, hub_height, alpha_fallback` | `computed value` | Download CFSv2 flxf files and return per-point hub-height wind speed via the two-height shear fit (10 m U + lowest-model-level U/height), one row per (valid_time, point id). |
| `_extract_fields` | `grib_bytes, targets` | `dict` | Decode the target fields of one GRIB2 file into 2-D grids.. |

**Signatures**

- `bilinear_weights(lat: float, lon: float, grid_lats: np.ndarray, grid_lons: np.ndarray) -> Any`
- `interpolate_field(values_2d: np.ndarray, grid_lats: np.ndarray, grid_lons: np.ndarray, lat: float, lon: float) -> float`
- `_require_eccodes() -> Any`
- `flxf_url(valid_time: str, member: str, init_time: str) -> str`
- `fetch_cfsv2_wind(points: list[dict], init_time: str, forecast_days: int, member: str = '01', hub_height: float = 120.0, alpha_fallback: float = 0.14) -> Any`
- `_extract_fields(grib_bytes: bytes, targets: dict) -> dict`

#### `app/services/dashboard_service.py`

Dashboard service: computes side-by-side raw-vs-current summaries.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_safe` | `v` | `Any` | Convert numpy scalars / NaN to JSON-safe values.. |
| `_summary` | `df` | `dict` | One-shot summary stats for a dataframe (cheap; runs in-memory).. |
| `_column_stats` | `s` | `dict` | Per-column stats: dtype, missing, unique, plus min/mean/max for numerics.. |
| `dashboard` | `raw, current` | `dict` | Build the full before/after dashboard payload. |

**Signatures**

- `_safe(v: Any) -> Any`
- `_summary(df: pd.DataFrame) -> dict`
- `_column_stats(s: pd.Series) -> dict`
- `dashboard(raw: pd.DataFrame, current: pd.DataFrame) -> dict`

#### `app/services/dataset_inspector.py`

Dataset inspector.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_json_safe` | `value` | `Any` | Convert a single cell value into something json.dumps can handle. |
| `inspect_dataframe` | `df, preview_rows` | `dict` | Return a JSON-safe summary dict of the DataFrame.. |

**Signatures**

- `_json_safe(value: Any) -> Any`
- `inspect_dataframe(df: pd.DataFrame, preview_rows: int = 10) -> dict`

#### `app/services/decision_alternatives.py`

Contextual decision-card alternatives.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_clamp` | `x, lo, hi` | `float` | Private helper used by this module's workflow. |
| `_pin_recommended` | `cands, recommendation, rec_confidence` | `list[dict]` | Ensure the recommended action is present, carries the engine confidence, and is the most confident option shown (so the human can trust it is the best pick). |
| `missing_alternatives` | `refined_type, missing_rate, recommendation, rec_confidence` | `list[dict]` | Supporting operation used by this module's workflow. |
| `outlier_alternatives` | `classification, flag_rate, recommendation, rec_confidence` | `list[dict]` | Supporting operation used by this module's workflow. |
| `multivariate_outlier_alternatives` | `flag_rate, rec_confidence` | `list[dict]` | Supporting operation used by this module's workflow. |
| `scaling_alternatives` | `skew, outlier_rate, recommendation, rec_confidence` | `list[dict]` | Supporting operation used by this module's workflow. |
| `encoding_alternatives` | `n_unique, is_ordinal, has_target, recommendation, rec_confidence` | `list[dict]` | Supporting operation used by this module's workflow. |
| `drop_only_alternatives` | `why, confidence` | `list[dict]` | Correlation/leakage cards: the one actionable choice is to drop the column.. |
| `_cap_below` | `cands, rec_confidence` | `list[dict]` | Private helper used by this module's workflow. |
| `time_column_alternatives` | `candidates, chosen, rec_confidence` | `list[dict]` | One entry per detected time-column candidate; the chosen one is pinned first. |
| `dedupe_alternatives` | `n_conflicting, n_identical, recommended_keep, rec_confidence` | `list[dict]` | Three ways to resolve duplicate timestamps; recommended keep pinned first.. |
| `ts_missing_alternatives` | `is_numeric, missing_rate, share_short, run_limit, time_column, recommendation, rec_confidence` | `list[dict]` | Fill choices for a time-series column. |
| `ts_outlier_alternatives` | `window, flag_rate, rec_confidence` | `list[dict]` | Hampel card choices. |
| `ts_stuck_alternatives` | `min_run, is_mode_value, rec_confidence` | `list[dict]` | Stuck-sensor card choices.. |
| `ts_lag_alternatives` | `suggested, all_significant, seasonal, rec_confidence` | `list[dict]` | Lag-set choices: the evidence-suggested set pinned first, then smaller conservative sets. |
| `ts_rolling_alternatives` | `windows, rec_confidence` | `list[dict]` | Rolling-window choices; every option keeps the shift-by-1 guard.. |
| `time_grid_alternatives` | `freq_label, total_missing_steps, freq_seconds, recommendation, rec_confidence` | `list[dict]` | The one actionable choice is reindexing to the detected grid; when it IS the recommendation the dropdown pins it, otherwise it's offered below the engine's (lower) confidence in it.. |

**Signatures**

- `_clamp(x: float, lo: float = 0.3, hi: float = 0.95) -> float`
- `_pin_recommended(cands: list[dict], recommendation: str, rec_confidence: float) -> list[dict]`
- `missing_alternatives(refined_type: str, missing_rate: float, recommendation: str, rec_confidence: float) -> list[dict]`
- `outlier_alternatives(classification: str, flag_rate: float, recommendation: str, rec_confidence: float) -> list[dict]`
- `multivariate_outlier_alternatives(flag_rate: float, rec_confidence: float) -> list[dict]`
- `scaling_alternatives(skew: float, outlier_rate: float, recommendation: str, rec_confidence: float) -> list[dict]`
- `encoding_alternatives(n_unique: int, is_ordinal: bool, has_target: bool, recommendation: str, rec_confidence: float) -> list[dict]`
- `drop_only_alternatives(why: str, confidence: float) -> list[dict]`
- `_cap_below(cands: list[dict], rec_confidence: float) -> list[dict]`
- `time_column_alternatives(candidates: list[dict], chosen: dict, rec_confidence: float) -> list[dict]`
- `dedupe_alternatives(n_conflicting: int, n_identical: int, recommended_keep: str, rec_confidence: float) -> list[dict]`
- `ts_missing_alternatives(is_numeric: bool, missing_rate: float, share_short: float, run_limit: int, time_column: str, recommendation: str, rec_confidence: float) -> list[dict]`
- `ts_outlier_alternatives(window: int, flag_rate: float, rec_confidence: float) -> list[dict]`
- `ts_stuck_alternatives(min_run: int, is_mode_value: bool, rec_confidence: float) -> list[dict]`
- `ts_lag_alternatives(suggested: list[int], all_significant: dict, seasonal: dict, rec_confidence: float) -> list[dict]`
- `ts_rolling_alternatives(windows: list[dict], rec_confidence: float) -> list[dict]`
- `time_grid_alternatives(freq_label: str, total_missing_steps: int, freq_seconds: float, recommendation: str, rec_confidence: float) -> list[dict]`

#### `app/services/decision_evidence.py`

Small, immutable samples of the actual frame each decision analysed.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_key` | `card` | `computed value` | Private helper used by this module's workflow. |
| `_value` | `v` | `NoneType, computed value, constructed/called value` | Private helper used by this module's workflow. |
| `_selection` | `card, df, time_col` | `tuple` | Return positions, issue/context label, criterion and full-frame facts.. |
| `build_evidence` | `card, job, df` | `dict payload` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `capture_card_evidence` | `job, df, cards, db` | `None / side effect` | Supporting operation used by this module's workflow. |
| `delete_card_evidence` | `card` | `None / side effect` | Remove a sample when its owning card is discarded or re-analysed.. |
| `get_card_evidence` | `card, job` | `computed value, dict payload` | Retrieves a computed or stored value for the caller. |

**Signatures**

- `_key(card: Any) -> Any`
- `_value(v: Any) -> Any`
- `_selection(card: Any, df: Any, time_col: Any) -> Any`
- `build_evidence(card: Any, job: Any, df: Any) -> Any`
- `capture_card_evidence(job: Any, df: Any, cards: Any, db: Any) -> Any`
- `delete_card_evidence(card: Any) -> Any`
- `get_card_evidence(card: Any, job: Any) -> Any`

#### `app/services/drift_service.py`

Data drift detection.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_severity` | `psi` | `str` | Private helper used by this module's workflow. |
| `_safe` | `v` | `Any` | Private helper used by this module's workflow. |
| `_psi_numeric` | `ref, new, n_bins` | `float` | Population Stability Index over equal-width bins of the reference range. |
| `_psi_categorical` | `ref, new` | `dict` | PSI on value frequencies, plus the new-category share.. |
| `_column_drift` | `ref, new` | `dict` | Drift result for one column. |
| `detect_drift` | `reference, new` | `dict` | Compare two datasets and return a per-column drift report plus a summary. |

**Signatures**

- `_severity(psi: float) -> str`
- `_safe(v: Any) -> Any`
- `_psi_numeric(ref: pd.Series, new: pd.Series, n_bins: int = 10) -> float`
- `_psi_categorical(ref: pd.Series, new: pd.Series) -> dict`
- `_column_drift(ref: pd.Series, new: pd.Series) -> dict`
- `detect_drift(reference: pd.DataFrame, new: pd.DataFrame) -> dict`

#### `app/services/encoding_service.py`

Encoding stage service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_load_working_df` | `job, db` | `constructed/called value` | Load the dataset at the job's ACTIVE version (respects undo/redo) and refresh job.profile_json to describe THAT frame — the analysis below reads column types and stats straight out of the profile, so a stale one would reason about a dataset that no longer exists.. |
| `run_encoding_stage` | `job_id, db, auto_approve_threshold, target_column` | `list[DecisionCard]` | Supporting operation used by this module's workflow. |

**Signatures**

- `_load_working_df(job: PipelineJob, db: Session) -> Any`
- `run_encoding_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9, target_column: str | None = None) -> list[DecisionCard]`

#### `app/services/execution_service.py`

Stage execution service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_latest_snapshot` | `job_id, db` | `PipelineSnapshot | None` | Private helper used by this module's workflow. |
| `_load_working_df` | `job, db` | `pd.DataFrame` | Load the most recent snapshot, or the raw file if none exists yet.. |
| `_save_snapshot` | `job_id, df, stage_name, db` | `PipelineSnapshot` | Persists the supplied value or artifact. |
| `execute_stage` | `job_id, stage_name, db` | `dict` | Apply all resolved decisions for a stage and produce a new snapshot. |

**Signatures**

- `_latest_snapshot(job_id: str, db: Session) -> PipelineSnapshot | None`
- `_load_working_df(job: PipelineJob, db: Session) -> pd.DataFrame`
- `_save_snapshot(job_id: str, df: pd.DataFrame, stage_name: str, db: Session) -> PipelineSnapshot`
- `execute_stage(job_id: str, stage_name: str, db: Session) -> dict`

#### `app/services/export_service.py`

Export engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_latest_snapshot` | `job_id, db` | `PipelineSnapshot | None` | Private helper used by this module's workflow. |
| `load_clean_dataframe` | `job, db` | `pd.DataFrame` | Return the dataset at the job's ACTIVE version (respects undo/redo).. |
| `export_clean_data` | `job, db, fmt` | `tuple[bytes, str, str]` | Export the cleaned dataset. |
| `_gather_transformations` | `job_id, db, active_version` | `list[TransformationLog]` | The steps that actually built the CURRENT dataset, in the order they were applied. |
| `export_audit_pdf` | `job, db` | `tuple[bytes, str, str]` | Build a human-readable audit report of every transformation. |
| `_audit_text_fallback` | `job, logs, generated` | `tuple[bytes, str, str]` | Private helper used by this module's workflow. |
| `_indent` | `code, spaces` | `str` | Private helper used by this module's workflow. |
| `_render_run_body` | `logs` | `tuple[str, int]` | Turn the ordered audit trail into the body of run(), and report how many steps could not be reproduced. |
| `export_pipeline_code` | `job, db` | `tuple[bytes, str, str]` | Generate a runnable Python script that reproduces the applied preprocessing using pandas + scikit-learn. |

**Signatures**

- `_latest_snapshot(job_id: str, db: Session) -> PipelineSnapshot | None`
- `load_clean_dataframe(job: PipelineJob, db: Session) -> pd.DataFrame`
- `export_clean_data(job: PipelineJob, db: Session, fmt: str = 'csv') -> tuple[bytes, str, str]`
- `_gather_transformations(job_id: str, db: Session, active_version: int | None = None) -> list[TransformationLog]`
- `export_audit_pdf(job: PipelineJob, db: Session) -> tuple[bytes, str, str]`
- `_audit_text_fallback(job: Any, logs: Any, generated: Any) -> tuple[bytes, str, str]`
- `_indent(code: str, spaces: int = 4) -> str`
- `_render_run_body(logs: Any) -> tuple[str, int]`
- `export_pipeline_code(job: PipelineJob, db: Session) -> tuple[bytes, str, str]`

#### `app/services/file_reader.py`

File reader: turns stored raw bytes into a pandas DataFrame.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `FileReadError` (class) | Constructor fields / methods below | Instance | Raised when a file cannot be parsed into a DataFrame.. |
| `_read_csv` | `data` | `pd.DataFrame` | Read CSV with fallbacks for the two things that break real-world CSVs: encoding and delimiter.. |
| `_read_parquet` | `data` | `pd.DataFrame` | Reads and normalizes input data or persisted state. |
| `_read_excel` | `data` | `pd.DataFrame` | Reads and normalizes input data or persisted state. |
| `_read_json` | `data` | `pd.DataFrame` | Accepts two shapes: 1. |
| `_read_feather` | `data` | `pd.DataFrame` | Reads and normalizes input data or persisted state. |
| `read_dataframe` | `data, extension` | `pd.DataFrame` | Convert raw file bytes into a pandas DataFrame. |

**Signatures**

- `_read_csv(data: bytes) -> pd.DataFrame`
- `_read_parquet(data: bytes) -> pd.DataFrame`
- `_read_excel(data: bytes) -> pd.DataFrame`
- `_read_json(data: bytes) -> pd.DataFrame`
- `_read_feather(data: bytes) -> pd.DataFrame`
- `read_dataframe(data: bytes, extension: str) -> pd.DataFrame`

#### `app/services/filter_intent.py`

Resolve a small, explicit subset of row rules before trusting an AI plan.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `numeric_row_rule` | `prompt, frame` | `dict | None` | Supporting operation used by this module's workflow. |

**Signatures**

- `numeric_row_rule(prompt: str, frame: pd.DataFrame) -> dict | None`

#### `app/services/forecast_service.py`

Forecast store: issue → reconcile → accuracy, plus an in-process scheduler.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_ts_job` | `job_id, db` | `tuple[PipelineJob, str, float]` | Private helper used by this module's workflow. |
| `_forecast_art` | `run_id, job_id, db` | `computed value` | The trained artifact, verified to be THIS job's forecast run.. |
| `issue_forecasts` | `job_id, run_ids, db` | `dict` | One prediction per run from the latest feature row. |
| `reconcile_forecasts` | `job_id, db` | `dict` | Fill actuals for records whose target_time now exists in the data.. |
| `forecast_accuracy` | `job_id, db` | `dict` | Live operational accuracy per (run, horizon), from realized actuals.. |
| `_run_labels` | `job_id, run_ids, db` | `dict` | Human labels for runs of either kind (trained or zero-shot).. |
| `forecast_series` | `job_id, db, run_ids, join` | `dict` | Every selected run's predictions and the realized actuals on ONE time axis, plus per-run error on the SAME rows — the chart's numbers, computed here and never re-derived from drawn points. |
| `forecast_series_html` | `job_id, db, run_ids, join` | `tuple[bytes, str]` | The comparison chart as one self-contained .html file.. |
| `_tick` | `job_id` | `dict` | One scheduler beat: issue + reconcile in a fresh DB session.. |
| `_loop` | `job_id` | `None` | Private helper used by this module's workflow. |
| `start_schedule` | `job_id, run_ids, interval_minutes, db` | `dict` | Start (or replace) the job's schedule; the first tick runs immediately.. |
| `stop_schedule` | `job_id` | `dict` | Supporting operation used by this module's workflow. |
| `schedule_status` | `job_id` | `dict` | Supporting operation used by this module's workflow. |

**Signatures**

- `_ts_job(job_id: str, db: Session) -> tuple[PipelineJob, str, float]`
- `_forecast_art(run_id: str, job_id: str, db: Session) -> Any`
- `issue_forecasts(job_id: str, run_ids: list[str], db: Session) -> dict`
- `reconcile_forecasts(job_id: str, db: Session) -> dict`
- `forecast_accuracy(job_id: str, db: Session) -> dict`
- `_run_labels(job_id: str, run_ids: list[str], db: Session) -> dict`
- `forecast_series(job_id: str, db: Session, run_ids: list[str] | None = None, join: str = 'latest') -> dict`
- `forecast_series_html(job_id: str, db: Session, run_ids: list[str] | None = None, join: str = 'latest') -> tuple[bytes, str]`
- `_tick(job_id: str) -> dict`
- `_loop(job_id: str) -> None`
- `start_schedule(job_id: str, run_ids: list[str], interval_minutes: float, db: Session) -> dict`
- `stop_schedule(job_id: str) -> dict`
- `schedule_status(job_id: str) -> dict`

#### `app/services/foundation_forecast_service.py`

Zero-shot forecasts with a foundation model, on the cleaned time series.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `use_model` | `model` | `None` | Route every run through `model` instead of TimesFM (tests, dry runs). |
| `_resolve_model` | `No external arguments` | `ForecastModel` | Resolves configuration or a reference to its concrete value. |
| `model_status` | `No external arguments` | `dict` | Supporting operation used by this module's workflow. |
| `_max_context` | `No external arguments` | `int` | Private helper used by this module's workflow. |
| `_job` | `job_id, db` | `PipelineJob` | Private helper used by this module's workflow. |
| `_frame_at` | `job, version, db` | `pd.DataFrame` | Private helper used by this module's workflow. |
| `_units_guard` | `job, target, db` | `tuple[int, str | None]` | The snapshot version to forecast from, and why. |
| `time_axis` | `job, df` | `dict` | Which column is the clock and how long a step is. |
| `_series` | `job, db, target` | `dict` | The target as a clean float array in time order, with everything the checks and the result need to say about it.. |
| `_fill_context` | `ctx` | `tuple[np.ndarray, int]` | Strip leading NaN and straight-line-fill the rest — what TimesFM would do on its own — but counted, so the result can say how many points.. |
| `_label_steps` | `steps, freq` | `str` | Private helper used by this module's workflow. |
| `readiness` | `job_id, db, target, horizon` | `dict` | Every check, pass or fail with its number. |
| `_row` | `r` | `dict` | Private helper used by this module's workflow. |
| `start_run` | `job_id, db, target, horizon, background` | `dict` | Check readiness, record the run, and execute it — on a worker thread by default so the request returns at once and the tab polls; inline for the notebook, which then gets the finished result back.. |
| `_progress` | `run_id, text` | `None` | Private helper used by this module's workflow. |
| `execute_run` | `run_id` | `None` | The whole run, on its own DB session. |
| `_forecast_job` | `job, db, target, horizon, model, progress` | `dict` | Private helper used by this module's workflow. |
| `_list` | `a` | `list` | Collects and returns the available records or options. |
| `_load_result` | `row` | `dict | None` | Loads the required data or persisted state for this workflow. |
| `get_run` | `run_id, db` | `dict` | Retrieves a computed or stored value for the caller. |
| `list_runs` | `job_id, db` | `dict` | Collects and returns the available records or options. |
| `discard_run` | `run_id, db` | `dict` | Supporting operation used by this module's workflow. |
| `_done` | `run_id, db` | `tuple[FoundationRun, dict]` | Private helper used by this module's workflow. |
| `export_csv` | `run_id, db` | `tuple[bytes, str]` | The final forecast, every value column marked PREDICTED, with a manifest as # header lines — the same convention as deliverable templates.. |
| `export_html` | `run_id, db` | `tuple[bytes, str]` | A self-contained chart file of the backtest windows and the final forecast — opens offline in any browser.. |
| `issue_run` | `run_id, db` | `dict` | The final forecast into the forecast store: one ForecastRecord per lead 1..H from the run's origin, persistence captured alongside. |

**Signatures**

- `use_model(model: ForecastModel | None) -> None`
- `_resolve_model() -> ForecastModel`
- `model_status() -> dict`
- `_max_context() -> int`
- `_job(job_id: str, db: Session) -> PipelineJob`
- `_frame_at(job: PipelineJob, version: int, db: Session) -> pd.DataFrame`
- `_units_guard(job: PipelineJob, target: str, db: Session) -> tuple[int, str | None]`
- `time_axis(job: PipelineJob, df: pd.DataFrame) -> dict`
- `_series(job: PipelineJob, db: Session, target: str) -> dict`
- `_fill_context(ctx: np.ndarray) -> tuple[np.ndarray, int]`
- `_label_steps(steps: int, freq: float | None) -> str`
- `readiness(job_id: str, db: Session, target: str, horizon: int) -> dict`
- `_row(r: FoundationRun) -> dict`
- `start_run(job_id: str, db: Session, target: str, horizon: int, background: bool = True) -> dict`
- `_progress(run_id: str, text: str) -> None`
- `execute_run(run_id: str) -> None`
- `_forecast_job(job: PipelineJob, db: Session, target: str, horizon: int, model: ForecastModel, progress: Any = None) -> dict`
- `_list(a: Any) -> list`
- `_load_result(row: FoundationRun) -> dict | None`
- `get_run(run_id: str, db: Session) -> dict`
- `list_runs(job_id: str, db: Session) -> dict`
- `discard_run(run_id: str, db: Session) -> dict`
- `_done(run_id: str, db: Session) -> tuple[FoundationRun, dict]`
- `export_csv(run_id: str, db: Session) -> tuple[bytes, str]`
- `export_html(run_id: str, db: Session) -> tuple[bytes, str]`
- `issue_run(run_id: str, db: Session) -> dict`

#### `app/services/llm_client.py`

LLM client.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `LLMClient` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `LLMClient.__init__` | `No external arguments` | `None / side effect` | Private helper used by this module's workflow. |
| `LLMClient.is_enabled` | `No external arguments` | `bool` | Answers the named yes/no condition. |
| `LLMClient.provider` | `No external arguments` | `str` | Supporting operation used by this module's workflow. |
| `LLMClient.model` | `No external arguments` | `str` | Supporting operation used by this module's workflow. |
| `LLMClient.reconfigure` | `provider, api_key, model` | `dict` | Set the active provider and key AT RUNTIME (no restart needed). |
| `LLMClient.verify` | `No external arguments` | `dict` | Make a tiny, cheap test call to confirm the key actually works.. |
| `LLMClient.complete_json` | `system, user, max_tokens` | `dict | list | None` | Send a prompt and parse the response as JSON; None on any failure.. |
| `LLMClient._request_json` | `system, user, max_tokens` | `dict | list` | Request JSON without swallowing provider errors during verification.. |
| `LLMClient._key` | `env_name` | `str` | Read a key from runtime override first, then settings.. |
| `LLMClient._init_client` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._init_groq` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._init_openai` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._init_anthropic` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._init_gemini` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._init_mistral` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `LLMClient._call_openai_compatible` | `system, user, max_tokens` | `str` | Private helper used by this module's workflow. |
| `LLMClient._call_anthropic` | `system, user, max_tokens` | `str` | Private helper used by this module's workflow. |
| `LLMClient._call_gemini` | `system, user, max_tokens` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `__init__(self: Any) -> Any`
- `is_enabled(self: Any) -> bool`
- `provider(self: Any) -> str`
- `model(self: Any) -> str`
- `reconfigure(self: Any, provider: str, api_key: str, model: str | None = None) -> dict`
- `verify(self: Any) -> dict`
- `complete_json(self: Any, system: str, user: str, max_tokens: int = 2000) -> dict | list | None`
- `_request_json(self: Any, system: str, user: str, max_tokens: int) -> dict | list`
- `_key(self: Any, env_name: str) -> str`
- `_init_client(self: Any) -> None`
- `_init_groq(self: Any) -> None`
- `_init_openai(self: Any) -> None`
- `_init_anthropic(self: Any) -> None`
- `_init_gemini(self: Any) -> None`
- `_init_mistral(self: Any) -> None`
- `_call_openai_compatible(self: Any, system: str, user: str, max_tokens: int) -> str`
- `_call_anthropic(self: Any, system: str, user: str, max_tokens: int) -> str`
- `_call_gemini(self: Any, system: str, user: str, max_tokens: int) -> str`

#### `app/services/llm_transform_service.py`

LLM-assisted transform.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_normalize_ai_steps` | `steps` | `list[dict]` | Normalizes input into the representation expected downstream. |
| `_schema_brief` | `df, max_cols, sample_n` | `str` | Private helper used by this module's workflow. |
| `propose_plan` | `job, prompt, db` | `dict` | Supporting operation used by this module's workflow. |
| `advise` | `job, db, goal, target_column, audience` | `dict` | Advisory mode: recommend a preparation strategy for the dataset given the user's goal/target/audience. |
| `ask_visual` | `job, db, question` | `dict` | Turn a natural-language analytics question into a validated metric/chart spec.. |
| `assistant` | `job, prompt, db` | `dict` | Single entry point: scan the dataset, classify what the user wants, and route to the right handler so the UI can act on it directly (apply a transform, show a count, render a chart, or display advice) — like a normal AI chat that has the live dataset in context.. |
| `_preview_frame` | `df` | `tuple[pd.DataFrame, bool]` | The frame the proposal is simulated on: the FULL data when small enough (so filters/sorts/dedups preview honestly — a 2-row slice shows no change when the affected rows are further down), else a capped head slice.. |
| `_apply_proposal_to` | `df, proposal` | `computed value` | Run a validated proposal on a dataframe copy; return the new df (no commit).. |
| `_rows_to_records` | `df, cols` | `list[dict]` | Private helper used by this module's workflow. |
| `chat_transform` | `job, db, messages` | `dict` | Conversational transform. |

**Signatures**

- `_normalize_ai_steps(steps: list) -> list[dict]`
- `_schema_brief(df: pd.DataFrame, max_cols: int = 60, sample_n: int = 3) -> str`
- `propose_plan(job: PipelineJob, prompt: str, db: Any) -> dict`
- `advise(job: PipelineJob, db: Any, *, goal: str = '', target_column: str = '', audience: str = '') -> dict`
- `ask_visual(job: PipelineJob, db: Any, question: str) -> dict`
- `assistant(job: PipelineJob, prompt: str, db: Any) -> dict`
- `_preview_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]`
- `_apply_proposal_to(df: pd.DataFrame, proposal: dict) -> Any`
- `_rows_to_records(df: pd.DataFrame, cols: Any = None) -> list[dict]`
- `chat_transform(job: PipelineJob, db: Any, messages: list[dict]) -> dict`

#### `app/services/missing_value_service.py`

Missing-value stage service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_ts_conf` | `x` | `float` | Clamp a computed confidence into this stage's honest band.. |
| `_require_ts_ready` | `job, df` | `str` | Time-series jobs must have run AND executed the time-index stage before time-aware cleaning: gap runs are measured in time order, which only exists once the time column is parsed. |
| `_run_ts_missing_stage` | `job, df, db, auto_approve_threshold` | `list[DecisionCard]` | Time-aware missing-value cards: a gap's LENGTH decides its treatment.. |
| `_load_working_df` | `job, db` | `constructed/called value` | Load the dataset at the job's ACTIVE version (respects undo/redo) and refresh job.profile_json to describe THAT frame — the analysis below reads missing rates and types straight out of the profile, so a stale one would report issues the current data no longer has (and miss columns the notebook just added).. |
| `run_missing_value_stage` | `job_id, db, auto_approve_threshold` | `list[DecisionCard]` | Analyse missing values for a job and create DecisionCards. |

**Signatures**

- `_ts_conf(x: float) -> float`
- `_require_ts_ready(job: PipelineJob, df: Any) -> str`
- `_run_ts_missing_stage(job: PipelineJob, df: Any, db: Session, auto_approve_threshold: float) -> list[DecisionCard]`
- `_load_working_df(job: PipelineJob, db: Session) -> Any`
- `run_missing_value_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9) -> list[DecisionCard]`

#### `app/services/ml_ai_service.py`

C1: the AI trainer — an LLM plans, the sealed engine runs.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_dataset_brief` | `df, max_cols` | `str` | The privacy-filtered schema brief the chat assistant already uses, plus COMPUTED column facts the plan rules refer to (distinct counts, missing shares, datetime-parseability, repeat structure). |
| `_catalog_brief` | `No external arguments` | `str` | Valid model ids per task, with availability — so the LLM cannot 'know' a model this install does not have.. |
| `_match_column` | `name, df` | `tuple` | Exact, else case/whitespace-insensitive. |
| `_clamp` | `value, lo, hi, default, cast, name, adjustments` | `computed value` | Private helper used by this module's workflow. |
| `validate_plan` | `raw, df, job_id, db` | `dict` | Turn the LLM's proposal into a plan the engine will actually accept — or a refusal that says why. |
| `propose_training_plan` | `job_id, db, instruction, target_column` | `dict` | Instruction -> validated plan. |

**Signatures**

- `_dataset_brief(df: pd.DataFrame, max_cols: int = 60) -> str`
- `_catalog_brief() -> str`
- `_match_column(name: Any, df: pd.DataFrame) -> Any`
- `_clamp(value: Any, lo: Any, hi: Any, default: Any, cast: Any, name: Any, adjustments: Any) -> Any`
- `validate_plan(raw: dict, df: pd.DataFrame, job_id: str, db: Session) -> dict`
- `propose_training_plan(job_id: str, db: Session, instruction: str, target_column: str | None = None) -> dict`

#### `app/services/ml_service.py`

ML pipeline service — orchestration wired to PrePro Auto's real store.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_bundle_key` | `run_id` | `str` | Private helper used by this module's workflow. |
| `_reference_key` | `run_id` | `str` | Private helper used by this module's workflow. |
| `_short_db` | `No external arguments` | `tuple` | A short-lived DB session (tables ensured). |
| `load_raw_dataframe` | `job_id, db` | `pd.DataFrame` | The RAW (version-0) dataframe for a job, in original units.. |
| `load_current_dataframe` | `job_id, db` | `pd.DataFrame` | The CURRENT (active-version) dataframe for a job — what the user sees in View/Train after every stage, transform, and undo/redo. |
| `load_recipe` | `job_id, db, target` | `PreproRecipe` | Compile the job's TransformationLog into an UNFITTED training recipe.. |
| `_fill_ts_time_column` | `job_id, spec, db` | `TrainSpec` | Forecast runs on time-series jobs: default spec.time_column from the Time Index stage's designated column, so "H steps ahead" needs no extra configuration. |
| `split_preview_from_job` | `job_id, spec, db, training_mode` | `dict` | Phase 1: show the split that WOULD be used, fitting nothing. |
| `_mode_frame` | `job_id, db, training_mode, target` | `pd.DataFrame` | The dataframe the chosen training mode actually fits on. |
| `candidates_from_job` | `job_id, spec, db, training_mode` | `dict` | Phase 2: every catalog model scored against THIS dataset's training partition, using the same split (same primitives, same seed) Phase 1 previewed — so the rows the scores describe are the rows Phase 4 will fit on, and the test partition influences nothing, including this ranking.. |
| `tuning_plan_from_job` | `job_id, spec, db, training_mode` | `dict` | Phase 3: the hyperparameter search each selected model WILL get — spaces adapted to the measured training partition, methods resolved from the requested strategy, everything priced in fits. |
| `suggest_from_job` | `job_id, spec, db` | `dict` | Derives data-informed recommendations without changing data. |
| `RunPending` (class) | Constructor fields / methods below | Instance | The run's champion has not been selected yet — no test number exists.. |
| `RunEvaluated` (class) | Constructor fields / methods below | Instance | The run's test set has already been read; a second read is refused.. |
| `_session_frame_and_recipe` | `job_id, spec, db, training_mode` | `tuple` | What the chosen training mode ACTUALLY trains on — the same resolution the Phase-1/2/3 previews used, now honoured by the run itself. |
| `train_from_session` | `job_id, spec, db, training_mode, selection` | `dict` | Train from the session's data in the requested mode (strict replays the cleaning recipe from the raw upload inside every fold — the toggle now changes the RUN, not just the previews). |
| `select_champion` | `run_id, model_id` | `dict` | Phase 4, step 2: evaluate the chosen candidate — the single read of this run's test partition. |
| `_ensure_not_pending` | `run_id` | `None` | Private helper used by this module's workflow. |
| `train_from_upload` | `df, spec` | `dict` | Fits the requested model workflow on the supplied training data. |
| `get_run` | `run_id` | `TrainArtifacts` | Retrieves a computed or stored value for the caller. |
| `get_contract` | `run_id` | `dict` | The model input contract, introspected from the shipped artifact.. |
| `_original_spec` | `rep` | `TrainSpec` | The spec as the USER gave it. |
| `prune_features` | `run_id, threshold, db, apply` | `dict` | Drop features whose NORMALISED permutation importance falls below `threshold`, then re-run the champion's cross-validation on the kept set — a CV-ONLY before/after comparison (the test partition is not read). |
| `get_report_json` | `run_id` | `str` | Retrieves a computed or stored value for the caller. |
| `predict` | `run_id, records` | `dict` | Runs the fitted pipeline and returns predictions. |
| `export` | `run_id, fmt, prepro_auto_version` | `dict[str, str]` | Serializes the selected data or model into an export format. |
| `forecast_chart_html` | `run_id` | `bytes` | The champion's actual-vs-predicted-over-time chart (its SINGLE test read, thinned as the report states) as one self-contained .html file.. |
| `model_input_drift` | `run_id, new_df` | `dict` | Drift on the MODEL'S input features, via the product's own drift engine. |
| `_register` | `art, df, target, job_id` | `None` | Private helper used by this module's workflow. |
| `_persist` | `art, ref, target, job_id` | `None` | Save the fitted bundle + drift reference to storage and index it in the DB.. |
| `_load_entry` | `run_id` | `dict[str, Any]` | Return the run from the in-process cache, lazily reloading the persisted bundle from storage (by DB row) if this process never trained it.. |
| `_row_summary` | `m, primary` | `dict` | One leaderboard row's CV-side numbers — shared by the pending (Phase-4) and evaluated payloads so the two views cannot disagree.. |
| `_cv_summary` | `runs` | `dict` | The Phase-4 selection payload: everything a person needs to choose a champion, and nothing from the test partition — it is still unread.. |
| `_summary` | `art` | `dict` | Private helper used by this module's workflow. |
| `current_columns` | `job_id` | `list[dict[str, str]]` | Columns (name + dtype) of a job's ACTIVE version — for the target picker.. |

**Signatures**

- `_bundle_key(run_id: str) -> str`
- `_reference_key(run_id: str) -> str`
- `_short_db() -> Any`
- `load_raw_dataframe(job_id: str, db: Session) -> pd.DataFrame`
- `load_current_dataframe(job_id: str, db: Session) -> pd.DataFrame`
- `load_recipe(job_id: str, db: Session, target: Optional[str]) -> PreproRecipe`
- `_fill_ts_time_column(job_id: str, spec: TrainSpec, db: Session) -> TrainSpec`
- `split_preview_from_job(job_id: str, spec: TrainSpec, db: Session, training_mode: str = 'trusted') -> dict`
- `_mode_frame(job_id: str, db: Session, training_mode: str, target: str) -> pd.DataFrame`
- `candidates_from_job(job_id: str, spec: TrainSpec, db: Session, training_mode: str = 'strict') -> dict`
- `tuning_plan_from_job(job_id: str, spec: TrainSpec, db: Session, training_mode: str = 'strict') -> dict`
- `suggest_from_job(job_id: str, spec: TrainSpec, db: Session) -> dict`
- `_session_frame_and_recipe(job_id: str, spec: TrainSpec, db: Session, training_mode: str) -> Any`
- `train_from_session(job_id: str, spec: TrainSpec, db: Session, training_mode: str = 'trusted', selection: str = 'cv') -> dict`
- `select_champion(run_id: str, model_id: Optional[str] = None) -> dict`
- `_ensure_not_pending(run_id: str) -> None`
- `train_from_upload(df: pd.DataFrame, spec: TrainSpec) -> dict`
- `get_run(run_id: str) -> TrainArtifacts`
- `get_contract(run_id: str) -> dict`
- `_original_spec(rep: Any) -> TrainSpec`
- `prune_features(run_id: str, threshold: float, db: Session, apply: bool = False) -> dict`
- `get_report_json(run_id: str) -> str`
- `predict(run_id: str, records: list[dict]) -> dict`
- `export(run_id: str, fmt: str, *, prepro_auto_version: str = settings.APP_VERSION) -> dict[str, str]`
- `forecast_chart_html(run_id: str) -> bytes`
- `model_input_drift(run_id: str, new_df: pd.DataFrame) -> dict`
- `_register(art: TrainArtifacts, df: pd.DataFrame, target: str, job_id: Optional[str] = None) -> None`
- `_persist(art: TrainArtifacts, ref: Optional[pd.DataFrame], target: str, job_id: Optional[str]) -> None`
- `_load_entry(run_id: str) -> dict[str, Any]`
- `_row_summary(m: Any, primary: str) -> dict`
- `_cv_summary(runs: Any) -> dict`
- `_summary(art: TrainArtifacts) -> dict`
- `current_columns(job_id: str) -> list[dict[str, str]]`

#### `app/services/outlier_service.py`

Outlier stage service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_load_working_df` | `job, db` | `constructed/called value` | Load the dataset at the job's ACTIVE version (respects undo/redo) and refresh job.profile_json to describe THAT frame — the analysis below reads column types and stats straight out of the profile, so a stale one would reason about a dataset that no longer exists.. |
| `_conf` | `x` | `float` | Clamp rule confidence to an honest band (never certain, never a coin flip). |
| `_card_from_univariate` | `job_id, f, threshold` | `DecisionCard` | Private helper used by this module's workflow. |
| `_card_from_multivariate` | `job_id, f, threshold` | `DecisionCard` | Private helper used by this module's workflow. |
| `_run_ts_outlier_stage` | `job, df, db, auto_approve_threshold` | `list[DecisionCard]` | Time-aware outlier cards: Hampel (rolling median ± k·MAD — each value is judged against its OWN neighbourhood, so daily peaks aren't 'outliers' against the global distribution) and stuck-sensor runs. |
| `run_outlier_stage` | `job_id, db, auto_approve_threshold` | `list[DecisionCard]` | Supporting operation used by this module's workflow. |

**Signatures**

- `_load_working_df(job: PipelineJob, db: Session) -> Any`
- `_conf(x: float) -> float`
- `_card_from_univariate(job_id: str, f: dict, threshold: float) -> DecisionCard`
- `_card_from_multivariate(job_id: str, f: dict, threshold: float) -> DecisionCard`
- `_run_ts_outlier_stage(job: PipelineJob, df: Any, db: Session, auto_approve_threshold: float) -> list[DecisionCard]`
- `run_outlier_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9) -> list[DecisionCard]`

#### `app/services/plot_html_service.py`

Standalone, offline chart files.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_axis` | `title` | `dict` | Private helper used by this module's workflow. |
| `actual_vs_predicted_figure` | `t, actual, series, persistence, y_title, headline, band, open_last_share` | `tuple[list, dict]` | The operations chart: actual in slate, each prediction in its own fixed hue, persistence dotted underneath, one unified hover, a rangeslider that opens on the most recent stretch, and the headline numbers as an annotation — never recomputed from the drawn points. |
| `standalone_html` | `title, subtitle, traces, layout, manifest` | `bytes` | One self-contained page: inline Plotly, the figure, and its provenance.. |

**Signatures**

- `_axis(title: str) -> dict`
- `actual_vs_predicted_figure(t: list, actual: list, series: list[dict], persistence: list | None, y_title: str, headline: str, band: dict | None = None, open_last_share: float = 0.25) -> tuple[list, dict]`
- `standalone_html(title: str, subtitle: str, traces: list, layout: dict, manifest: dict | None = None) -> bytes`

#### `app/services/privacy.py`

Privacy / PII redaction for the optional AI layer.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `looks_like_pii_column` | `column_name` | `bool` | Supporting operation used by this module's workflow. |
| `mask_value` | `value` | `str` | Redact obvious PII inside a single string value.. |
| `mask_column_sample` | `column_name, values` | `list[str]` | Mask a column's sample values for safe transmission to an LLM. |

**Signatures**

- `looks_like_pii_column(column_name: str) -> bool`
- `mask_value(value: str) -> str`
- `mask_column_sample(column_name: str, values: list[str]) -> list[str]`

#### `app/services/profiling_service.py`

Profiling service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `ts_quality_for` | `job, df` | `dict` | Time-series quality for a job's frame, using the stage-0 diagnosis as the time-column hint when it exists (detection otherwise).. |
| `quality_for` | `job, df` | `tuple[float, dict]` | (score, breakdown) for `df` under the job's dataset type — the single quality entry point for routes, so a time-series job is never scored with the tabular dimensions anywhere in the app.. |
| `_apply_ts_quality` | `job, df, profile` | `dict` | Swap the tabular score/breakdown for the time-series ones in-place.. |
| `run_profiling_sync` | `job_id, db` | `PipelineJob` | Profile a job's dataset using the provided DB session. |
| `_carry_over_semantics` | `previous, fresh_columns` | `list[dict]` | Copy LLM-derived semantics from the previous profile onto a fresh one.. |
| `sync_profile_to_dataframe` | `job, df, db, use_llm` | `dict` | Re-profile `df` and store it as the job's working profile. |
| `load_active_and_sync_profile` | `job, db, use_llm` | `pd.DataFrame` | Load the dataset at the job's ACTIVE version and re-profile it in one step. |

**Signatures**

- `ts_quality_for(job: PipelineJob, df: pd.DataFrame) -> dict`
- `quality_for(job: PipelineJob, df: pd.DataFrame) -> tuple[float, dict]`
- `_apply_ts_quality(job: PipelineJob, df: pd.DataFrame, profile: dict) -> dict`
- `run_profiling_sync(job_id: str, db: Session) -> PipelineJob`
- `_carry_over_semantics(previous: dict | None, fresh_columns: list[dict]) -> list[dict]`
- `sync_profile_to_dataframe(job: PipelineJob, df: pd.DataFrame, db: Session, *, use_llm: bool = False) -> dict`
- `load_active_and_sync_profile(job: PipelineJob, db: Session, *, use_llm: bool = False) -> pd.DataFrame`

#### `app/services/scaling_service.py`

Scaling + correlation/leakage stage services.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_load_working_df` | `job, db` | `constructed/called value` | Load the dataset at the job's ACTIVE version (respects undo/redo) and refresh job.profile_json to describe THAT frame — the analysis below reads column types and stats straight out of the profile, so a stale one would reason about a dataset that no longer exists.. |
| `_clear_stage` | `job_id, stage, db` | `None` | Private helper used by this module's workflow. |
| `run_scaling_stage` | `job_id, db, auto_approve_threshold` | `list[DecisionCard]` | Supporting operation used by this module's workflow. |
| `run_correlation_stage` | `job_id, db, auto_approve_threshold, target_column` | `list[DecisionCard]` | Supporting operation used by this module's workflow. |

**Signatures**

- `_load_working_df(job: PipelineJob, db: Session) -> Any`
- `_clear_stage(job_id: str, stage: str, db: Session) -> None`
- `run_scaling_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9) -> list[DecisionCard]`
- `run_correlation_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9, target_column: str | None = None) -> list[DecisionCard]`

#### `app/services/storage.py`

Storage service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `StorageBackend` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `StorageBackend.save_bytes` | `key, data` | `str` | Persists the supplied value or artifact. |
| `StorageBackend.load_bytes` | `key` | `bytes` | Loads the required data or persisted state for this workflow. |
| `StorageBackend.exists` | `key` | `bool` | Supporting operation used by this module's workflow. |
| `StorageBackend.delete` | `key` | `None` | Removes the requested persisted object or record. |
| `LocalStorage` (class) | Constructor fields / methods below | Instance | Stores files under settings.LOCAL_STORAGE_DIR. |
| `LocalStorage.__init__` | `base_dir` | `None / side effect` | Private helper used by this module's workflow. |
| `LocalStorage._path` | `key` | `Path` | Private helper used by this module's workflow. |
| `LocalStorage.save_bytes` | `key, data` | `str` | Persists the supplied value or artifact. |
| `LocalStorage.load_bytes` | `key` | `bytes` | Loads the required data or persisted state for this workflow. |
| `LocalStorage.exists` | `key` | `bool` | Supporting operation used by this module's workflow. |
| `LocalStorage.delete` | `key` | `None` | Removes the requested persisted object or record. |
| `S3Storage` (class) | Constructor fields / methods below | Instance | Stores files in a MinIO/AWS S3 bucket. |
| `S3Storage.__init__` | `No external arguments` | `None / side effect` | Private helper used by this module's workflow. |
| `S3Storage._ensure_bucket` | `No external arguments` | `None` | Private helper used by this module's workflow. |
| `S3Storage.save_bytes` | `key, data` | `str` | Persists the supplied value or artifact. |
| `S3Storage.load_bytes` | `key` | `bytes` | Loads the required data or persisted state for this workflow. |
| `S3Storage.exists` | `key` | `bool` | Supporting operation used by this module's workflow. |
| `S3Storage.delete` | `key` | `None` | Removes the requested persisted object or record. |
| `_build_storage` | `No external arguments` | `StorageBackend` | Builds the payload, transformer, chart, or artifact used by the next layer. |

**Signatures**

- `save_bytes(self: Any, key: str, data: bytes) -> str`
- `load_bytes(self: Any, key: str) -> bytes`
- `exists(self: Any, key: str) -> bool`
- `delete(self: Any, key: str) -> None`
- `__init__(self: Any, base_dir: str) -> Any`
- `_path(self: Any, key: str) -> Path`
- `save_bytes(self: Any, key: str, data: bytes) -> str`
- `load_bytes(self: Any, key: str) -> bytes`
- `exists(self: Any, key: str) -> bool`
- `delete(self: Any, key: str) -> None`
- `__init__(self: Any) -> Any`
- `_ensure_bucket(self: Any) -> None`
- `save_bytes(self: Any, key: str, data: bytes) -> str`
- `load_bytes(self: Any, key: str) -> bytes`
- `exists(self: Any, key: str) -> bool`
- `delete(self: Any, key: str) -> None`
- `_build_storage() -> StorageBackend`

#### `app/services/template_service.py`

Deliverable templates: the dataset (and the forecast store) in the exact shape an offtaker/SLDC/report expects — columns picked, renamed, aggregated, scaled — with every column's recipe disclosed in a manifest that travels WITH the file (CSV comment header; JSON meta object).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_ts_job` | `job_id, db` | `PipelineJob` | Private helper used by this module's workflow. |
| `_resolve_forecast_run` | `job_id, ref, db` | `str` | 'forecast:<run_id>' or 'forecast:latest' → a run id with records.. |
| `validate_template` | `job, spec, db` | `dict` | Normalise + validate a template spec against the CURRENT dataset.. |
| `save_template` | `job_id, spec, db` | `dict` | Persists the supplied value or artifact. |
| `list_templates` | `job_id, db` | `dict` | Collects and returns the available records or options. |
| `_forecast_column` | `job_id, run_id, db` | `tuple[pd.Series, dict]` | Predictions per target_time — the LATEST issue wins (the freshest forecast for each moment), and the rule is disclosed in the manifest.. |
| `render_template` | `job_id, name_or_spec, db, preview_rows` | `dict` | Build the deliverable. |
| `_agg_scale_text` | `tpl, c` | `str` | Private helper used by this module's workflow. |
| `preset_templates` | `job_id, db` | `dict` | Starting-point specs generated from THIS job's columns — edit and save.. |

**Signatures**

- `_ts_job(job_id: str, db: Session) -> PipelineJob`
- `_resolve_forecast_run(job_id: str, ref: str, db: Session) -> str`
- `validate_template(job: PipelineJob, spec: dict, db: Session) -> dict`
- `save_template(job_id: str, spec: dict, db: Session) -> dict`
- `list_templates(job_id: str, db: Session) -> dict`
- `_forecast_column(job_id: str, run_id: str, db: Session) -> tuple[pd.Series, dict]`
- `render_template(job_id: str, name_or_spec: Any, db: Session, preview_rows: int | None = None) -> dict`
- `_agg_scale_text(tpl: dict, c: dict) -> str`
- `preset_templates(job_id: str, db: Session) -> dict`

#### `app/services/time_index_service.py`

Time-index stage service (Stage 0 — time-series jobs only).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_conf` | `x` | `float` | Clamp a computed confidence into this stage's honest band.. |
| `run_time_index_stage` | `job_id, db, auto_approve_threshold, time_column` | `list[DecisionCard]` | Analyse the time index and create DecisionCards. |

**Signatures**

- `_conf(x: float) -> float`
- `run_time_index_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9, time_column: str | None = None) -> list[DecisionCard]`

#### `app/services/transform_service.py`

Transform service.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `run_batch` | `job_id, db, steps` | `dict` | Apply a sequence of operations (possibly multi-column) as ONE undoable version. |
| `_sample_records` | `df, cols, n` | `computed value` | First n rows of the chosen columns, JSON-safe.. |
| `evaluate_expression_readonly` | `job_id, db, expression` | `dict` | Answer a data question WITHOUT touching the dataset: run the expression in the SAME sandbox apply uses and describe the result (scalar value, Series summary with true-counts for masks, frame shape + sample). |
| `preview_expression` | `job_id, db, expression, target_column` | `dict` | Evaluate an expression against the ACTIVE data and describe the outcome WITHOUT committing: shape delta, added/removed columns, dtype changes, and a 3-row before/after sample focused on the affected columns.. |
| `run_transform` | `job_id, db, operation, params, expression, target_column` | `dict` | Supporting operation used by this module's workflow. |

**Signatures**

- `run_batch(job_id: str, db: Session, steps: list[dict]) -> dict`
- `_sample_records(df: Any, cols: Any, n: Any = 3) -> Any`
- `evaluate_expression_readonly(job_id: str, db: Session, expression: str) -> dict`
- `preview_expression(job_id: str, db: Session, expression: str, target_column: str | None) -> dict`
- `run_transform(job_id: str, db: Session, *, operation: str | None = None, params: dict | None = None, expression: str | None = None, target_column: str | None = None) -> dict`

#### `app/services/ts_feature_service.py`

Time-series feature-engineering stage (runs LAST in the time-series flow).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_conf` | `x` | `float` | Clamp a computed confidence into this stage's honest band.. |
| `run_ts_feature_stage` | `job_id, db, auto_approve_threshold` | `list[DecisionCard]` | Analyse lag/rolling/calendar potential and create DecisionCards.. |

**Signatures**

- `_conf(x: float) -> float`
- `run_ts_feature_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.9) -> list[DecisionCard]`

#### `app/services/ts_physics_service.py`

Physics stage service (time-series jobs; wind or solar domain).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_conf` | `x` | `float` | Private helper used by this module's workflow. |
| `detect_role_columns` | `df, tcol` | `dict` | {role: {column, name_hit, in_range_share}} — best candidate per role.. |
| `_evidence` | `role, m, overridden` | `str` | Private helper used by this module's workflow. |
| `run_ts_physics_stage` | `job_id, db, config, auto_approve_threshold` | `list[DecisionCard]` | Validate the site config, map columns, create physics cards.. |
| `_wind_cards` | `job, df, tcol, mapping, overridden, config, add` | `list` | Wind-domain cards. |
| `_solar_cards` | `job, df, tcol, mapping, overridden, config, add` | `list` | Solar-domain cards. |

**Signatures**

- `_conf(x: float) -> float`
- `detect_role_columns(df: pd.DataFrame, tcol: str) -> dict`
- `_evidence(role: str, m: dict | None, overridden: bool) -> str`
- `run_ts_physics_stage(job_id: str, db: Session, config: dict, auto_approve_threshold: float = 0.9) -> list[DecisionCard]`
- `_wind_cards(job: Any, df: Any, tcol: Any, mapping: Any, overridden: Any, config: Any, add: Any) -> list`
- `_solar_cards(job: Any, df: Any, tcol: Any, mapping: Any, overridden: Any, config: Any, add: Any) -> list`

#### `app/services/versioning_service.py`

Versioning service — the single source of truth for snapshot history and the undo/redo pointer.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_snapshot_at` | `job_id, version, db` | `PipelineSnapshot | None` | Private helper used by this module's workflow. |
| `_max_version` | `job_id, db` | `int` | Private helper used by this module's workflow. |
| `load_active_dataframe` | `job, db` | `pd.DataFrame` | Load the dataset at the job's ACTIVE version (raw file if version 0).. |
| `commit_dataframe` | `job, df, stage_name, db` | `PipelineSnapshot` | Save df as the next snapshot AFTER the active version, discarding any forward (redo) history, and advance the active pointer to it.. |
| `undo` | `job, db` | `dict` | Supporting operation used by this module's workflow. |
| `redo` | `job, db` | `dict` | Supporting operation used by this module's workflow. |
| `history` | `job, db` | `dict` | Supporting operation used by this module's workflow. |
| `_state` | `job, db, moved, note` | `dict` | Private helper used by this module's workflow. |
| `data_revision` | `job, db` | `str` | An opaque token that changes exactly when the ACTIVE dataset content changes. |
| `sync_state` | `job, db` | `dict` | A cheap "which version am I looking at?" payload. |

**Signatures**

- `_snapshot_at(job_id: str, version: int, db: Session) -> PipelineSnapshot | None`
- `_max_version(job_id: str, db: Session) -> int`
- `load_active_dataframe(job: PipelineJob, db: Session) -> pd.DataFrame`
- `commit_dataframe(job: PipelineJob, df: pd.DataFrame, stage_name: str, db: Session) -> PipelineSnapshot`
- `undo(job: PipelineJob, db: Session) -> dict`
- `redo(job: PipelineJob, db: Session) -> dict`
- `history(job: PipelineJob, db: Session) -> dict`
- `_state(job: PipelineJob, db: Session, moved: bool, note: str | None = None) -> dict`
- `data_revision(job: PipelineJob, db: Session) -> str`
- `sync_state(job: PipelineJob, db: Session) -> dict`

#### `app/services/visualization_service.py`

Visualization & metrics engine.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `column_options` | `df` | `dict` | Supporting operation used by this module's workflow. |
| `_clean_numeric` | `series` | `pd.Series` | Coerce to a plain float series and drop NaN AND ±inf. |
| `_int_opt` | `spec, key, default` | `int` | Read a whole-number spec field. |
| `_finite` | `x` | `float | None` | A float safe for JSON: NaN/inf become None instead of a 500.. |
| `_fmt_edge` | `v, width` | `str` | Format a bin edge with precision that matches the bin width, so narrow bins (scaled features, rates) don't collapse into identical labels.. |
| `chart_data` | `df, spec` | `dict` | Supporting operation used by this module's workflow. |
| `_need_col` | `df, col` | `None / side effect` | Private helper used by this module's workflow. |
| `_histogram` | `df, spec` | `dict payload` | Private helper used by this module's workflow. |
| `_histogram_counts` | `vals, bins` | `constructed/called value, tuple` | np.histogram fails on ranges float64 cannot bin — a constant column of very large integers (an account id, an epoch-nanosecond stamp), or ±1e308 extremes whose span overflows to infinity. |
| `_bar` | `df, spec` | `dict payload` | Private helper used by this module's workflow. |
| `_scatter` | `df, spec` | `dict payload` | Private helper used by this module's workflow. |
| `_box_stats` | `vals` | `dict | None` | Five-number summary + IQR-fence outlier count for one group.. |
| `_box` | `df, spec` | `dict payload` | Box plot of one numeric column, optionally one box per category.. |
| `_corr_matrix` | `df, spec` | `dict payload` | Correlation matrix over all numeric columns (Pearson or Spearman).. |
| `_missing_overview` | `df, spec` | `dict payload` | Per-column missing %, sorted worst-first — the canonical first EDA look.. |
| `_grouped_bar` | `df, spec` | `dict payload` | Aggregate of a numeric column per category: mean(price) by location.. |
| `_line` | `df, spec` | `dict payload` | A numeric column over a datetime column, aggregated by an auto period.. |
| `_period_for` | `frame_t` | `tuple` | The aggregation period that keeps a time chart readable — shared by the single- and multi-series line charts so they never disagree.. |
| `_multi_line` | `df, spec` | `dict payload` | Several numeric columns over ONE datetime axis — the honest way to compare series that share a unit (available vs injected energy, forecast vs actual). |
| `_share` | `df, spec` | `dict payload` | Parts of a whole for one categorical column. |
| `_cdf` | `df, spec` | `dict payload` | Cumulative distribution: 'what share of rows sit at or below X'. |
| `compare_overlay` | `raw_df, cur_df, spec` | `dict` | One chart, two series. |
| `evaluate_metric` | `df, condition` | `dict` | Count rows where a boolean condition holds. |

**Signatures**

- `column_options(df: pd.DataFrame) -> dict`
- `_clean_numeric(series: pd.Series) -> pd.Series`
- `_int_opt(spec: dict, key: str, default: int) -> int`
- `_finite(x: Any) -> float | None`
- `_fmt_edge(v: float, width: float) -> str`
- `chart_data(df: pd.DataFrame, spec: dict) -> dict`
- `_need_col(df: Any, col: Any) -> Any`
- `_histogram(df: Any, spec: Any) -> Any`
- `_histogram_counts(vals: pd.Series, bins: Any) -> Any`
- `_bar(df: Any, spec: Any) -> Any`
- `_scatter(df: Any, spec: Any) -> Any`
- `_box_stats(vals: pd.Series) -> dict | None`
- `_box(df: Any, spec: Any) -> Any`
- `_corr_matrix(df: Any, spec: Any) -> Any`
- `_missing_overview(df: Any, spec: Any) -> Any`
- `_grouped_bar(df: Any, spec: Any) -> Any`
- `_line(df: Any, spec: Any) -> Any`
- `_period_for(frame_t: pd.Series) -> Any`
- `_multi_line(df: Any, spec: Any) -> Any`
- `_share(df: Any, spec: Any) -> Any`
- `_cdf(df: Any, spec: Any) -> Any`
- `compare_overlay(raw_df: pd.DataFrame | None, cur_df: pd.DataFrame | None, spec: dict) -> dict`
- `evaluate_metric(df: pd.DataFrame, condition: str) -> dict`

#### `app/services/weather_service.py`

Farm layout + weather connectors (Open-Meteo).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_http_get_json` | `url, params` | `dict` | The single network touchpoint (tests monkeypatch this).. |
| `_haversine_km` | `lat1, lon1, lat2, lon2` | `float` | Private helper used by this module's workflow. |
| `farm_summary` | `assets, grid_km` | `dict` | Computed farm facts, including how many weather-model grid cells (at a STATED spacing, default 9 km) the assets span — >1 cell is the measured argument for per-asset weather.. |
| `set_farm` | `job, db, farm` | `dict` | Validate and store the farm layout; returns the stored record.. |
| `_fetch_point` | `host, lat, lon, start, end, variables, model, granularity` | `dict` | Private helper used by this module's workflow. |
| `fetch_farm_weather` | `job, db, start, end, source, variables, model, granularity, per_asset, utc_offset_hours, merge` | `dict` | Fetch weather for every farm asset and (by default) merge it into the working dataset as a versioned, audited transformation. |

**Signatures**

- `_http_get_json(url: str, params: dict) -> dict`
- `_haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> float`
- `farm_summary(assets: list[dict], grid_km: float = 9.0) -> dict`
- `set_farm(job: PipelineJob, db: Session, farm: dict) -> dict`
- `_fetch_point(host: str, lat: float, lon: float, start: str, end: str, variables: list[str], model: str, granularity: str) -> dict`
- `fetch_farm_weather(job: PipelineJob, db: Session, *, start: str, end: str, source: str = 'archive', variables: list[str] | None = None, model: str = DEFAULT_MODEL, granularity: str = 'minutely_15', per_asset: bool | None = None, utc_offset_hours: float | None = None, merge: bool = True) -> dict`

### app.web

Browser workbench assets; workbench.html is the complete UI.

#### `app/web/__init__.py`

Web UI assets (workbench.html, review.html) served by app.main..

No functions or classes; package marker or constants only.

### app.workers

Optional Celery background-task entry points.

#### `app/workers/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `app/workers/celery_app.py`

Celery application.

No functions or classes; package marker or constants only.

#### `app/workers/tasks.py`

Celery tasks.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `ping` | `No external arguments` | `str` | Trivial task to confirm the worker is alive and reachable.. |
| `profile_dataset` | `job_id` | `dict` | Profile an uploaded dataset in the background.. |

**Signatures**

- `ping() -> str`
- `profile_dataset(job_id: str) -> dict`

### prepro_auto

Public Python package: CLI, notebook session and ML wrappers.

#### `prepro_auto/__init__.py`

prepro_auto — notebook-native entry point.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `launch` | `df, domain, dataset_type, port, open_browser` | `constructed/called value` | Open a DataFrame or existing Session in the workbench. |
| `launch_file` | `file_path, domain, dataset_type, port, open_browser` | `constructed/called value` | Read a file from disk with auto-encoding-detection, then open the workbench. |
| `connect` | `workbench_url, open_browser` | `constructed/called value` | Reconnect to an existing local UI dataset using its full ?job=... |
| `train` | `data, target` | `constructed/called value` | Train a model on top of your cleaning pipeline (one-shot: candidates are compared on CV, the winner is evaluated once on the held-out test rows). |
| `train_horizons` | `data, target, horizons` | `constructed/called value` | Skill-vs-lead-time: one SEALED training run per horizon, returning a DataFrame of the champion's holdout metrics and its skill against the persistence baseline at each horizon (each run reads its own test partition exactly once). |
| `list_models` | `task` | `constructed/called value` | List every model id you can pass to ``train(..., models=[...])``. |
| `Session` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `set_api_key` | `provider, api_key, model` | `dict` | Configure the AI provider AND key for this notebook session. |

**Signatures**

- `launch(df: Any, *, domain: str = 'general', dataset_type: str = 'tabular', port: Any = None, open_browser: bool = False) -> Any`
- `launch_file(file_path: Any, *, domain: str = 'general', dataset_type: str = 'tabular', port: Any = None, open_browser: bool = False) -> Any`
- `connect(workbench_url: str, *, open_browser: bool = False) -> Any`
- `train(data: Any, target: Any, **kwargs: Any) -> Any`
- `train_horizons(data: Any, target: Any, horizons: Any, **kwargs: Any) -> Any`
- `list_models(task: Any = 'classification') -> Any`
- `Session(*args: Any, **kwargs: Any) -> Any`
- `set_api_key(provider: str, api_key: str, *, model: str | None = None) -> dict`

#### `prepro_auto/_ml.py`

Notebook bridge for the ML pipeline.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TrainResult` (class) | Constructor fields / methods below | Instance | Friendly wrapper around the trained artifacts.. |
| `TrainResult.__init__` | `art` | `None / side effect` | Private helper used by this module's workflow. |
| `TrainResult.best` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `TrainResult.leakage` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `TrainResult.contract` | `No external arguments` | `dict` | The model input contract, introspected from the SHIPPED artifact: every required raw column with dtype, the preprocessing branch it flows through inside the pipeline, and (when the run computed it) each column's permutation importance normalised 0–1.. |
| `TrainResult.leaderboard` | `No external arguments` | `pd.DataFrame` | Supporting operation used by this module's workflow. |
| `TrainResult.predict` | `data` | `Any` | Runs the fitted pipeline and returns predictions. |
| `TrainResult.export` | `path, fmt` | `Path` | Serializes the selected data or model into an export format. |
| `TrainResult.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_resolve` | `data, target, mode` | `tuple` | Return (dataframe, recipe_or_None) for the chosen training mode. |
| `_read_any` | `path` | `pd.DataFrame` | Use the product's tolerant reader so encodings 'just work'.. |
| `train` | `data, target, business_goal, problem, metric, models, features, test_size, cv, explain, refit_on_full, tuning, tuning_iter, time_column, group_column, calibrate, importance, tune_threshold, mode, forecast_horizon, forecast_baseline_col, clip_min, clip_max` | `TrainResult` | Fits the requested model workflow on the supplied training data. |
| `train_horizons` | `data, target, horizons` | `pd.DataFrame` | Skill-vs-lead-time: one SEALED run per horizon (same spec otherwise), returning a frame of the champion's holdout metrics and its skill against persistence at each horizon. |
| `list_models` | `task` | `pd.DataFrame` | Every model id you can pass to ``train(..., models=[...])``, grouped by category — the notebook equivalent of the workbench's searchable picker. |
| `register_chaining` | `No external arguments` | `None` | Attach `.train(target=..., ...)` to Session. |

**Signatures**

- `__init__(self: Any, art: Any) -> Any`
- `best(self: Any) -> Any`
- `leakage(self: Any) -> Any`
- `contract(self: Any) -> dict`
- `leaderboard(self: Any) -> pd.DataFrame`
- `predict(self: Any, data: Union[dict, list[dict], pd.DataFrame]) -> Any`
- `export(self: Any, path: Union[str, Path], fmt: str = 'joblib') -> Path`
- `__repr__(self: Any) -> str`
- `_resolve(data: DataLike, target: str, mode: str = 'trusted') -> Any`
- `_read_any(path: Path) -> pd.DataFrame`
- `train(data: DataLike, target: str, *, business_goal: Optional[str] = None, problem: Optional[str] = None, metric: Optional[str] = None, models: Optional[list[str]] = None, features: Optional[list[str]] = None, test_size: float = 0.2, cv: int = 5, explain: bool = False, refit_on_full: bool = True, tuning: str = 'none', tuning_iter: int = 25, time_column: Optional[str] = None, group_column: Optional[str] = None, calibrate: bool = False, importance: bool = False, tune_threshold: bool = False, mode: str = 'trusted', forecast_horizon: Optional[int] = None, forecast_baseline_col: Optional[str] = None, clip_min: Optional[float] = None, clip_max: Optional[float] = None) -> TrainResult`
- `train_horizons(data: DataLike, target: str, horizons: list[int], **kwargs: Any) -> pd.DataFrame`
- `list_models(task: str = 'classification') -> pd.DataFrame`
- `register_chaining(*classes: type) -> None`

#### `prepro_auto/_phases.py`

Notebook bridge for the PHASED training workflow — the web workbench's five phases and the AI planner, callable from a session: session = prepro_auto.launch_file("data.csv") session.plan_split("churned") # Phase 1: the exact split, nothing fit session.candidates("churned") # Phase 2: catalog scored for THIS data session.plan_tuning("churned", models=["gradient_boosting", "logistic"]) # Phase 3 cmp = session.compare("churned", models=["gradient_boosting", "logistic"]) # Phase 4: CV only cmp.leaderboard # no test numbers exist yet res = cmp.select() # Phase 5: the SINGLE test read res.predict({...}); res.export("model.joblib") plan = session.ai_plan("catch the rare churners") # C1: LLM plans, engine runs cmp = plan.compare() # ...through the same phases Everything calls the same service layer the web UI calls — same guards, same seals: the comparison is cross-validation only, the champion's evaluation is the one read of the test partition, and a second `select()` on the same comparison is refused because the test set has been spent..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_db_scope` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_spec` | `target` | `constructed/called value` | Private helper used by this module's workflow. |
| `SplitPlan` (class) | Constructor fields / methods below | Instance | Phase 1: the split the run will use. |
| `SplitPlan.__init__` | `data` | `None / side effect` | Private helper used by this module's workflow. |
| `SplitPlan.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `Candidates` (class) | Constructor fields / methods below | Instance | Phase 2: the catalog scored against the TRAINING partition.. |
| `Candidates.__init__` | `data` | `None / side effect` | Private helper used by this module's workflow. |
| `Candidates.df` | `No external arguments` | `pd.DataFrame` | Supporting operation used by this module's workflow. |
| `Candidates.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `TuningPlan` (class) | Constructor fields / methods below | Instance | Phase 3: the search each model gets, priced in fits.. |
| `TuningPlan.__init__` | `data` | `None / side effect` | Private helper used by this module's workflow. |
| `TuningPlan.df` | `No external arguments` | `pd.DataFrame` | Supporting operation used by this module's workflow. |
| `TuningPlan.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `Comparison` (class) | Constructor fields / methods below | Instance | Phase 4: candidates compared by CROSS-VALIDATION ONLY. |
| `Comparison.__init__` | `summary` | `None / side effect` | Private helper used by this module's workflow. |
| `Comparison.leaderboard` | `No external arguments` | `pd.DataFrame` | Supporting operation used by this module's workflow. |
| `Comparison.select` | `model_id` | `constructed/called value` | Evaluate the champion — the single read of this run's test rows.. |
| `Comparison.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `AIPlan` (class) | Constructor fields / methods below | Instance | C1: the AI's proposal, validated field-by-field by the server. |
| `AIPlan.__init__` | `payload, session` | `None / side effect` | Private helper used by this module's workflow. |
| `AIPlan.ok` | `No external arguments` | `bool` | Supporting operation used by this module's workflow. |
| `AIPlan._kwargs` | `No external arguments` | `dict` | Private helper used by this module's workflow. |
| `AIPlan.compare` | `No external arguments` | `'Comparison'` | Supporting operation used by this module's workflow. |
| `AIPlan.train` | `No external arguments` | `constructed/called value` | Fits the requested model workflow on the supplied training data. |
| `AIPlan.__repr__` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_plan_split` | `target, mode, time_column, group_column, test_size, cv_folds, seed, goal` | `SplitPlan` | Phase 1: preview the exact split a run would use — nothing is fit.. |
| `_candidates` | `target, mode, goal, time_column, group_column, test_size, cv_folds, seed` | `Candidates` | Phase 2: every catalog model scored against the training partition.. |
| `_plan_tuning` | `target, models, tuning, budget, mode, goal, time_column, group_column, test_size, cv_folds, seed` | `TuningPlan` | Phase 3: the search each selected model gets, priced in fits.. |
| `_compare` | `target, models, mode, goal, time_column, group_column, test_size, cv_folds, seed, tuning, tuning_iter, calibrate, tune_threshold, importance, refit_on_full, selection` | `constructed/called value` | Phase 4: train the candidates and compare on CROSS-VALIDATION ONLY. |
| `_ai_plan` | `instruction, target` | `AIPlan` | C1: describe the goal; the AI plans, the server validates every field, and the plan runs through the ordinary phases only when YOU call `.compare()` or `.train()` on it.. |
| `register_phases` | `No external arguments` | `None` | Attach the phased training methods to Session (and anything job-backed).. |

**Signatures**

- `_db_scope() -> Any`
- `_spec(target: str, **kw: Any) -> Any`
- `__init__(self: Any, data: dict) -> Any`
- `__repr__(self: Any) -> str`
- `__init__(self: Any, data: dict) -> Any`
- `df(self: Any) -> pd.DataFrame`
- `__repr__(self: Any) -> str`
- `__init__(self: Any, data: dict) -> Any`
- `df(self: Any) -> pd.DataFrame`
- `__repr__(self: Any) -> str`
- `__init__(self: Any, summary: dict) -> Any`
- `leaderboard(self: Any) -> pd.DataFrame`
- `select(self: Any, model_id: Optional[str] = None) -> Any`
- `__repr__(self: Any) -> str`
- `__init__(self: Any, payload: dict, session: Any) -> Any`
- `ok(self: Any) -> bool`
- `_kwargs(self: Any) -> dict`
- `compare(self: Any) -> 'Comparison'`
- `train(self: Any) -> Any`
- `__repr__(self: Any) -> str`
- `_plan_split(self: Any, target: str, *, mode: str = 'trusted', time_column: Optional[str] = None, group_column: Optional[str] = None, test_size: float = 0.2, cv_folds: int = 5, seed: int = 42, goal: Optional[str] = None) -> SplitPlan`
- `_candidates(self: Any, target: str, *, mode: str = 'trusted', goal: Optional[str] = None, time_column: Optional[str] = None, group_column: Optional[str] = None, test_size: float = 0.2, cv_folds: int = 5, seed: int = 42) -> Candidates`
- `_plan_tuning(self: Any, target: str, *, models: Optional[list[str]] = None, tuning: str = 'auto', budget: int = 25, mode: str = 'trusted', goal: Optional[str] = None, time_column: Optional[str] = None, group_column: Optional[str] = None, test_size: float = 0.2, cv_folds: int = 5, seed: int = 42) -> TuningPlan`
- `_compare(self: Any, target: str, *, models: Optional[list[str]] = None, mode: str = 'trusted', goal: Optional[str] = None, time_column: Optional[str] = None, group_column: Optional[str] = None, test_size: float = 0.2, cv_folds: int = 5, seed: int = 42, tuning: str = 'none', tuning_iter: int = 25, calibrate: bool = False, tune_threshold: bool = False, importance: bool = False, refit_on_full: bool = True, selection: str = 'manual') -> Any`
- `_ai_plan(self: Any, instruction: str, *, target: str | None = None) -> AIPlan`
- `register_phases(*classes: type) -> None`

#### `prepro_auto/cli.py`

Command-line entry point for PrePro Auto.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `main` | `No external arguments` | `None` | Supporting operation used by this module's workflow. |

**Signatures**

- `main() -> None`

### scripts

Maintenance and documentation-generation utilities, not runtime package code.

#### `scripts/compare_house_training.py`

Diagnose the supplied house-price run with fixed-model, TRAIN-only CV.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `reference_frame` | `raw` | `computed value, constructed/called value` | Supporting operation used by this module's workflow. |
| `main` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `reference_frame(raw: Any) -> Any`
- `main() -> Any`

#### `scripts/generate_guide_pdf.py`

Generates the PrePro Auto Complete Guide PDF.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `img` | `filename, width_cm, caption` | `computed value` | Embed a screenshot with optional caption, scaled to width.. |
| `make_styles` | `No external arguments` | `computed value` | Constructs a configured value for the surrounding workflow. |
| `p` | `text, style` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `sp` | `h` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `hr` | `color, w` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `banner` | `title, sub, bg` | `computed value` | Supporting operation used by this module's workflow. |
| `h_table` | `headers, rows, col_widths` | `computed value` | Supporting operation used by this module's workflow. |
| `kpi_row` | `items` | `computed value` | items = list of (label, value, color). |
| `code_block` | `text` | `computed value` | Supporting operation used by this module's workflow. |
| `on_page` | `canvas, doc` | `None / side effect` | Supporting operation used by this module's workflow. |
| `cover` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `toc` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `section1` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `section2` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `build` | `No external arguments` | `None / side effect` | Builds the payload, transformer, chart, or artifact used by the next layer. |

**Signatures**

- `img(filename: Any, width_cm: Any = 16.5, caption: Any = None) -> Any`
- `make_styles() -> Any`
- `p(text: Any, style: Any = 'Body') -> Any`
- `sp(h: Any = 0.3) -> Any`
- `hr(color: Any = C_ORANGE, w: Any = 1.5) -> Any`
- `banner(title: Any, sub: Any = '', bg: Any = C_DARK) -> Any`
- `h_table(headers: Any, rows: Any, col_widths: Any = None) -> Any`
- `kpi_row(items: Any) -> Any`
- `code_block(text: Any) -> Any`
- `on_page(canvas: Any, doc: Any) -> Any`
- `cover() -> Any`
- `toc() -> Any`
- `section1() -> Any`
- `section2() -> Any`
- `build() -> Any`

#### `scripts/generate_models_guide_pdf.py`

Generates the PrePro Auto "Models, Honesty & Phases" guide in TWO formats: - PC (A4) -> PrePro_Auto_Models_Guide_PC.pdf - Mobile (narrow phone) -> PrePro_Auto_Models_Guide_Mobile.pdf Content: 1.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `styles` | `sc` | `constructed/called value, dict payload` | Build a style sheet scaled by sc (1.0 PC, ~1.08 mobile for readability).. |
| `method_card` | `S, CW, name, mtype, type_color, stage, why, verdict, better, when` | `constructed/called value, list` | Supporting operation used by this module's workflow. |
| `banner` | `S, CW, title` | `computed value` | Supporting operation used by this module's workflow. |
| `box` | `S, CW, para` | `computed value` | Supporting operation used by this module's workflow. |
| `warnbox` | `S, CW, para` | `computed value` | Supporting operation used by this module's workflow. |
| `content` | `S, CW` | `computed value` | Supporting operation used by this module's workflow. |
| `footer` | `c, doc, label` | `None / side effect` | Supporting operation used by this module's workflow. |
| `build` | `out, page, margin, sc, label` | `None / side effect` | Builds the payload, transformer, chart, or artifact used by the next layer. |

**Signatures**

- `styles(sc: Any) -> Any`
- `method_card(S: Any, CW: Any, name: Any, mtype: Any, type_color: Any, stage: Any, why: Any, verdict: Any, better: Any, when: Any) -> Any`
- `banner(S: Any, CW: Any, title: Any) -> Any`
- `box(S: Any, CW: Any, para: Any) -> Any`
- `warnbox(S: Any, CW: Any, para: Any) -> Any`
- `content(S: Any, CW: Any) -> Any`
- `footer(c: Any, doc: Any, label: Any) -> Any`
- `build(out: Any, page: Any, margin: Any, sc: Any, label: Any) -> Any`

#### `scripts/generate_project_reference.py`

Build docs/PROJECT_REFERENCE.md from the checked-in Python source.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `annotation` | `node` | `str` | Supporting operation used by this module's workflow. |
| `signature` | `node` | `str` | Supporting operation used by this module's workflow. |
| `inferred_output` | `node` | `str` | Supporting operation used by this module's workflow. |
| `process_summary` | `node, fallback` | `str` | Supporting operation used by this module's workflow. |
| `role_from_name` | `name, private` | `str` | Give undocumented helpers a useful, intentionally conservative role.. |
| `module_name` | `path` | `str` | Supporting operation used by this module's workflow. |
| `input_summary` | `node` | `str` | Supporting operation used by this module's workflow. |
| `walk_defs` | `tree` | `None / side effect` | Supporting operation used by this module's workflow. |
| `route_lines` | `tree` | `list[str]` | Supporting operation used by this module's workflow. |
| `main` | `No external arguments` | `None` | Supporting operation used by this module's workflow. |

**Signatures**

- `annotation(node: ast.AST | None) -> str`
- `signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str`
- `inferred_output(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str`
- `process_summary(node: ast.AST, fallback: str) -> str`
- `role_from_name(name: str, *, private: bool = False) -> str`
- `module_name(path: Path) -> str`
- `input_summary(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str`
- `walk_defs(tree: ast.Module) -> Any`
- `route_lines(tree: ast.Module) -> list[str]`
- `main() -> None`

#### `scripts/generate_technical_guide_pdf.py`

Generates the PrePro Auto TECHNICAL guide PDF: A.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `add` | `name` | `None / side effect` | Supporting operation used by this module's workflow. |
| `P` | `t, s` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `sp` | `h` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `hr` | `c, w` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `banner` | `title, sub` | `computed value` | Supporting operation used by this module's workflow. |
| `table` | `headers, rows, widths, fs` | `computed value` | Supporting operation used by this module's workflow. |
| `code` | `text` | `computed value` | Supporting operation used by this module's workflow. |
| `model_card` | `name, kind, what, why, example` | `list` | A model entry: title bar + What / Why best / Example.. |
| `on_page` | `c, doc` | `None / side effect` | Supporting operation used by this module's workflow. |
| `folder` | `title, intro, rows` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `add(name: Any, **kw: Any) -> Any`
- `P(t: Any, s: Any = 'Body') -> Any`
- `sp(h: Any = 0.25) -> Any`
- `hr(c: Any = C_ORANGE, w: Any = 1.4) -> Any`
- `banner(title: Any, sub: Any = '') -> Any`
- `table(headers: Any, rows: Any, widths: Any = None, fs: Any = 8.8) -> Any`
- `code(text: Any) -> Any`
- `model_card(name: Any, kind: Any, what: Any, why: Any, example: Any) -> Any`
- `on_page(c: Any, doc: Any) -> Any`
- `folder(title: Any, intro: Any, rows: Any) -> Any`

### sdk.prepro_auto_client

Small Python client SDK for calling the REST API.

#### `sdk/prepro_auto_client/__init__.py`

**Maintenance warning:** this file could not be parsed as Python: `invalid syntax` at line 31. Its callable inventory is unavailable until that syntax error is fixed.

### tests

Automated regression and safety tests; test methods specify expected behaviour.

#### `tests/__init__.py`

Module implementation.

No functions or classes; package marker or constants only.

#### `tests/conftest.py`

Pytest configuration shared by all test modules.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_ensure_database_tables` | `No external arguments` | `None / side effect` | Create all tables once before the test session starts.. |
| `_force_llm_disabled` | `monkeypatch` | `None / side effect` | Make the test suite deterministic regardless of what LLM_PROVIDER / API key is configured in the developer's .env. |

**Signatures**

- `_ensure_database_tables() -> Any`
- `_force_llm_disabled(monkeypatch: Any) -> Any`

#### `tests/test_ai_transform_expression.py`

AI filtering plans must preview, apply, and copy with the same semantics..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `plan` | `prepare, condition` | `dict payload` | Derives a data-informed plan without applying it. |
| `test_notebook_code_and_expression_match_the_preset_for_bath_rule` | `size, prepare` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_drop_expression_preserves_rows_with_unknown_values` | `nullable` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_invalid_mode_is_rejected_instead_of_silently_keeping_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expression_conversion_never_exports_an_unsafe_condition` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_chat` | `frame, reply, monkeypatch, prompt` | `computed value, tuple` | Private helper used by this module's workflow. |
| `test_chat_normalizes_reported_aliases_and_expression_is_previewable` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_chat_simple_numeric_filter_returns_requested_dataframe_expression` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_chat_text_size_extracts_number_before_filtering` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_malformed_ai_filter_does_not_offer_comment_only_code` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_concrete_example_corrects_inverted_ai_rule_and_redundant_cast` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_inconsistent_numeric_examples_ask_for_clarification` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_numeric_rule_is_generic_and_does_not_change_text_or_unknown_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expression_column_assignment_keeps_its_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `plan(prepare: Any = None, condition: Any = CONDITION) -> Any`
- `test_notebook_code_and_expression_match_the_preset_for_bath_rule(size: Any, prepare: Any) -> Any`
- `test_drop_expression_preserves_rows_with_unknown_values(nullable: Any) -> Any`
- `test_invalid_mode_is_rejected_instead_of_silently_keeping_rows() -> Any`
- `test_expression_conversion_never_exports_an_unsafe_condition() -> Any`
- `_chat(frame: Any, reply: Any, monkeypatch: Any, prompt: Any = 'Remove rows where bath is greater than size plus 1') -> Any`
- `test_chat_normalizes_reported_aliases_and_expression_is_previewable(monkeypatch: Any) -> Any`
- `test_chat_simple_numeric_filter_returns_requested_dataframe_expression(monkeypatch: Any) -> Any`
- `test_chat_text_size_extracts_number_before_filtering(monkeypatch: Any) -> Any`
- `test_malformed_ai_filter_does_not_offer_comment_only_code(monkeypatch: Any) -> Any`
- `test_concrete_example_corrects_inverted_ai_rule_and_redundant_cast(monkeypatch: Any) -> Any`
- `test_inconsistent_numeric_examples_ask_for_clarification(monkeypatch: Any) -> Any`
- `test_numeric_rule_is_generic_and_does_not_change_text_or_unknown_values() -> Any`
- `test_expression_column_assignment_keeps_its_target() -> Any`

#### `tests/test_debug_settings.py`

Configuration imports must work in notebook hosts with DEBUG=release..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_debug_is_off_without_any_notebook_workaround` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_legacy_debug_labels_and_booleans` | `monkeypatch, value, expected` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_prefixed_debug_overrides_inherited_release` | `monkeypatch, value, expected` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unknown_value_still_fails_validation` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_dotenv_and_constructor_priority` | `monkeypatch, tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_public_file_launch_with_release_in_fresh_process` | `tmp_path` | `None / side effect` | Exercise the user's exact import path without starting a second server.. |

**Signatures**

- `test_debug_is_off_without_any_notebook_workaround(monkeypatch: Any) -> Any`
- `test_legacy_debug_labels_and_booleans(monkeypatch: Any, value: Any, expected: Any) -> Any`
- `test_prefixed_debug_overrides_inherited_release(monkeypatch: Any, value: Any, expected: Any) -> Any`
- `test_unknown_value_still_fails_validation(monkeypatch: Any) -> Any`
- `test_dotenv_and_constructor_priority(monkeypatch: Any, tmp_path: Any) -> Any`
- `test_public_file_launch_with_release_in_fresh_process(tmp_path: Any) -> Any`

#### `tests/test_decision_alternatives.py`

Tests for contextual decision-card alternatives (app.services.decision_alternatives).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_assert_well_formed` | `alts, recommendation, rec_conf` | `None / side effect` | Private helper used by this module's workflow. |
| `test_missing_numeric_offers_imputers_not_none` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_missing_categorical_offers_mode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_outlier_alternatives_cap_and_drop_only` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_multivariate_outlier_offers_drop_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_scaling_confidence_varies_with_skew` | `No external arguments` | `None / side effect` | A symmetric column should favour 'standard'; a skewed one should not.. |
| `test_encoding_high_cardinality_excludes_onehot` | `No external arguments` | `None / side effect` | (1) The core fix: a 81-category column must NOT offer one-hot.. |
| `test_encoding_low_cardinality_offers_onehot` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_encoding_target_only_when_target_present` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recommended_is_always_the_most_confident` | `No external arguments` | `None / side effect` | A skewed column: yeo-johnson scores high, but the recommended scaler must still lead.. |
| `test_drop_only_alternatives_shape` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_assert_well_formed(alts: Any, recommendation: Any = None, rec_conf: Any = None) -> Any`
- `test_missing_numeric_offers_imputers_not_none() -> Any`
- `test_missing_categorical_offers_mode() -> Any`
- `test_outlier_alternatives_cap_and_drop_only() -> Any`
- `test_multivariate_outlier_offers_drop_rows() -> Any`
- `test_scaling_confidence_varies_with_skew() -> Any`
- `test_encoding_high_cardinality_excludes_onehot() -> Any`
- `test_encoding_low_cardinality_offers_onehot() -> Any`
- `test_encoding_target_only_when_target_present() -> Any`
- `test_recommended_is_always_the_most_confident() -> Any`
- `test_drop_only_alternatives_shape() -> Any`

#### `tests/test_decision_evidence.py`

Module implementation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `_card` | `stage, col` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_missing_evidence_is_actual_data_and_survives_execution_and_notebook_edits` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_fewer_than_five_problems_does_not_invent_rows_and_context_is_explicit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_evidence_from_an_older_card_is_not_fabricated_from_current_data` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_outlier_rows_use_the_same_detector_and_preserve_nonconsecutive_index` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_long_integer_identifiers_remain_exact_when_displayed_in_browser` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_missing_card_returns_404_and_session_rejects_another_jobs_card` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_job(df: Any) -> Any`
- `_card(stage: Any, col: Any, **params: Any) -> Any`
- `test_missing_evidence_is_actual_data_and_survives_execution_and_notebook_edits() -> Any`
- `test_fewer_than_five_problems_does_not_invent_rows_and_context_is_explicit() -> Any`
- `test_evidence_from_an_older_card_is_not_fabricated_from_current_data() -> Any`
- `test_outlier_rows_use_the_same_detector_and_preserve_nonconsecutive_index() -> Any`
- `test_long_integer_identifiers_remain_exact_when_displayed_in_browser() -> Any`
- `test_missing_card_returns_404_and_session_rejects_another_jobs_card() -> Any`

#### `tests/test_estimator_picker.py`

Module implementation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_catalog_discovers_sklearn_models_and_lists_optional_install_requirements` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_picker_checks_parameters_and_tasks_without_fitting` | `monkeypatch` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `test_custom_model_trains_and_tuning_preview_discloses_fixed_configuration` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_installed_optional_boosters_do_not_require_sklearn_parameter_constraints` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_catalog_discovers_sklearn_models_and_lists_optional_install_requirements() -> Any`
- `test_picker_checks_parameters_and_tasks_without_fitting(monkeypatch: Any) -> Any`
- `test_custom_model_trains_and_tuning_preview_discloses_fixed_configuration() -> Any`
- `test_installed_optional_boosters_do_not_require_sklearn_parameter_constraints() -> Any`

#### `tests/test_eval_over_rows.py`

Every regression run now carries actual-vs-predicted ALONG the test rows (`evaluation.over_rows`) — thinned as stated, metrics computed elsewhere on all rows — and exports the chart as one offline .html even when it is not a forecast run..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_job` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `test_regression_run_carries_over_rows_and_exports_html` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_job() -> Any`
- `test_regression_run_carries_over_rows_and_exports_html() -> Any`

#### `tests/test_export_fidelity.py`

The exported pipeline must reproduce what the workbench actually did.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_raw` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `_clean_missing` | `job_id` | `None / side effect` | Private helper used by this module's workflow. |
| `_preset` | `job_id, operation, params` | `computed value` | Private helper used by this module's workflow. |
| `_pipeline` | `job_id` | `computed value` | Private helper used by this module's workflow. |
| `_exec` | `code` | `computed value` | Private helper used by this module's workflow. |
| `_run_body` | `code` | `computed value` | Private helper used by this module's workflow. |
| `TestGeneratedScriptIsValidPython` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestGeneratedScriptIsValidPython.test_column_less_steps_do_not_emit_json_null` | `No external arguments` | `None / side effect` | STEPS used to be written with json.dumps, so `null`/`true` landed in a .py file. |
| `TestGeneratedScriptIsValidPython.test_batch_transform_script_imports` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTransformsAreActuallyReplayed` (class) | Constructor fields / methods below | Instance | Transform-section work used to be written into STEPS and then silently ignored at run time, so the script quietly returned a different dataset.. |
| `TestTransformsAreActuallyReplayed.test_preset_transform_is_reproduced` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTransformsAreActuallyReplayed.test_expression_is_reproduced` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTransformsAreActuallyReplayed.test_full_clean_plus_transform_matches_the_workbench` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUndoneStepsAreNotExported` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestUndoneStepsAreNotExported.test_an_undone_transform_is_left_out` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUndoneStepsAreNotExported.test_redo_restores_the_step_in_the_export` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUndoneStepsAreNotExported.test_a_new_change_after_undo_discards_the_abandoned_branch` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookEditsAreRecordedAndMarked` (class) | Constructor fields / methods below | Instance | An arbitrary notebook edit cannot be replayed from a recipe. |
| `TestNotebookEditsAreRecordedAndMarked.test_notebook_edit_is_written_to_the_audit_trail` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookEditsAreRecordedAndMarked.test_pipeline_marks_the_gap_instead_of_skipping_it` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookEditsAreRecordedAndMarked.test_strict_mode_refuses_an_incomplete_pipeline` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookEditsAreRecordedAndMarked.test_sequence_is_preserved_around_a_notebook_edit` | `No external arguments` | `None / side effect` | Work done AFTER a notebook push must appear after it, not before.. |
| `TestAuditReportFollowsTheSameHistory` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestAuditReportFollowsTheSameHistory.test_audit_excludes_undone_steps_and_includes_notebook_edits` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScriptStatesItsOwnCompleteness` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestScriptStatesItsOwnCompleteness.test_says_complete_when_it_is` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScriptStatesItsOwnCompleteness.test_says_incomplete_when_a_step_cannot_be_replayed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportHasNoHardcodedDatasetAssumptions` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportHasNoHardcodedDatasetAssumptions.test_original_columns_come_from_the_raw_upload` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportHasNoHardcodedDatasetAssumptions.test_works_on_a_dataset_with_unusual_column_names` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_raw() -> Any`
- `_job(df: Any = None) -> Any`
- `_clean_missing(job_id: Any) -> Any`
- `_preset(job_id: Any, operation: Any, params: Any) -> Any`
- `_pipeline(job_id: Any) -> Any`
- `_exec(code: Any) -> Any`
- `_run_body(code: Any) -> Any`
- `test_column_less_steps_do_not_emit_json_null(self: Any) -> Any`
- `test_batch_transform_script_imports(self: Any) -> Any`
- `test_preset_transform_is_reproduced(self: Any) -> Any`
- `test_expression_is_reproduced(self: Any) -> Any`
- `test_full_clean_plus_transform_matches_the_workbench(self: Any) -> Any`
- `test_an_undone_transform_is_left_out(self: Any) -> Any`
- `test_redo_restores_the_step_in_the_export(self: Any) -> Any`
- `test_a_new_change_after_undo_discards_the_abandoned_branch(self: Any) -> Any`
- `test_notebook_edit_is_written_to_the_audit_trail(self: Any) -> Any`
- `test_pipeline_marks_the_gap_instead_of_skipping_it(self: Any) -> Any`
- `test_strict_mode_refuses_an_incomplete_pipeline(self: Any) -> Any`
- `test_sequence_is_preserved_around_a_notebook_edit(self: Any) -> Any`
- `test_audit_excludes_undone_steps_and_includes_notebook_edits(self: Any) -> Any`
- `test_says_complete_when_it_is(self: Any) -> Any`
- `test_says_incomplete_when_a_step_cannot_be_replayed(self: Any) -> Any`
- `test_original_columns_come_from_the_raw_upload(self: Any) -> Any`
- `test_works_on_a_dataset_with_unusual_column_names(self: Any) -> Any`

#### `tests/test_expression_evaluate.py`

Expression read-only evaluate (+ the inspect → preview → approve flow).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `jid` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `ev` | `jid_, expression` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestEvaluate` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestEvaluate.test_scalar_answer` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_boolean_mask_reports_true_count` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_numeric_series_stats` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_string_series` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_dataframe_answer_never_touches_data` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_no_transformation_logged` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_sandbox_enforced` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_broken_expression_is_422` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluate.test_non_column_error_still_explains_itself` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput` (class) | Constructor fields / methods below | Instance | Real inputs from the workbench: notebook-style `df = ...`, and column names typed with a typo or the wrong case.. |
| `TestForgivingInput.test_df_assignment_prefix_accepted_and_disclosed` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput.test_df_assignment_works_through_preview_and_apply` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput.test_preview_discloses_the_rewrite_it_ran` | `jid` | `None / side effect` | The preview is the screen that carries the approve button, so a rewritten expression has to be visible there. |
| `TestForgivingInput.test_preview_claims_no_rewrite_when_there_was_none` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput.test_column_typo_suggests_the_real_name` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput.test_unknown_column_lists_what_exists` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForgivingInput.test_column_assignment_still_guided_to_the_target_box` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestInspectThenApprove` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestInspectThenApprove.test_full_workflow` | `jid` | `None / side effect` | Count the matching rows, preview the drop, apply only then.. |

**Signatures**

- `jid() -> Any`
- `ev(jid_: Any, expression: Any) -> Any`
- `test_scalar_answer(self: Any, jid: Any) -> Any`
- `test_boolean_mask_reports_true_count(self: Any, jid: Any) -> Any`
- `test_numeric_series_stats(self: Any, jid: Any) -> Any`
- `test_string_series(self: Any, jid: Any) -> Any`
- `test_dataframe_answer_never_touches_data(self: Any, jid: Any) -> Any`
- `test_no_transformation_logged(self: Any, jid: Any) -> Any`
- `test_sandbox_enforced(self: Any, jid: Any) -> Any`
- `test_broken_expression_is_422(self: Any, jid: Any) -> Any`
- `test_non_column_error_still_explains_itself(self: Any, jid: Any) -> Any`
- `test_df_assignment_prefix_accepted_and_disclosed(self: Any, jid: Any) -> Any`
- `test_df_assignment_works_through_preview_and_apply(self: Any, jid: Any) -> Any`
- `test_preview_discloses_the_rewrite_it_ran(self: Any, jid: Any) -> Any`
- `test_preview_claims_no_rewrite_when_there_was_none(self: Any, jid: Any) -> Any`
- `test_column_typo_suggests_the_real_name(self: Any, jid: Any) -> Any`
- `test_unknown_column_lists_what_exists(self: Any, jid: Any) -> Any`
- `test_column_assignment_still_guided_to_the_target_box(self: Any, jid: Any) -> Any`
- `test_full_workflow(self: Any, jid: Any) -> Any`

#### `tests/test_file_reader_formats.py`

Read real workbook bytes and every documented extension through public APIs..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_payload` | `ext` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_launch_file_documented_formats` | `ext, tmp_path, monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_empty_file_explains_actual_problem` | `ext` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_empty_excel_error_in_public_api` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_csv_renamed_to_excel_is_not_silently_loaded` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unrelated_zip_is_not_an_excel_workbook` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_excel_reader_dependency_error_names_notebook_fix` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_json_columns_are_rows_not_nested_lists` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unequal_json_columns_raise_file_read_error` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_payload(ext: Any) -> Any`
- `test_launch_file_documented_formats(ext: Any, tmp_path: Any, monkeypatch: Any) -> Any`
- `test_empty_file_explains_actual_problem(ext: Any) -> Any`
- `test_empty_excel_error_in_public_api(tmp_path: Any) -> Any`
- `test_csv_renamed_to_excel_is_not_silently_loaded() -> Any`
- `test_unrelated_zip_is_not_an_excel_workbook() -> Any`
- `test_excel_reader_dependency_error_names_notebook_fix(monkeypatch: Any) -> Any`
- `test_json_columns_are_rows_not_nested_lists() -> Any`
- `test_unequal_json_columns_raise_file_read_error() -> Any`

#### `tests/test_foundation_adapter.py`

The TimesFM adapter: status is honest without the extra, and the live model (only when installed AND PREPRO_RUN_TIMESFM=1) returns the port's shapes with an ordered band and no NaN.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TestStatus` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStatus.test_status_never_loads_and_names_the_install_hint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStatus.test_status_without_the_package_says_so` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStatus.test_default_context_is_a_stated_judgement_call` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLive` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestLive.test_real_model_returns_port_shapes` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLive.test_short_context_and_nan_are_refused_before_the_model` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_status_never_loads_and_names_the_install_hint(self: Any) -> Any`
- `test_status_without_the_package_says_so(self: Any, monkeypatch: Any) -> Any`
- `test_default_context_is_a_stated_judgement_call(self: Any, monkeypatch: Any) -> Any`
- `test_real_model_returns_port_shapes(self: Any) -> Any`
- `test_short_context_and_nan_are_refused_before_the_model(self: Any) -> Any`

#### `tests/test_foundation_pure.py`

app.foundation, pure: held-back windows, the baselines, skill, coverage.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TestWindows` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestWindows.test_eight_windows_tile_the_end_of_the_history` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_context_ends_at_the_origin_and_never_after` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_thin_history_uses_fewer_windows_and_says_so` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_too_little_history_is_refused_with_the_numbers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_gap_report_counts_what_the_model_would_interpolate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_scoring_mask_drops_flagged_and_missing_cells` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindows.test_flag_columns_only_match_the_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestBaselines.test_persistence_holds_the_last_observed_value` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_season_length_is_steps_per_day_or_none` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_seasonal_naive_reads_one_whole_season_back_never_past_the_origin` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_errors_and_skill_match_the_step7_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_negative_skill_is_reported_as_negative` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_coverage_is_measured_not_assumed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_errors_by_lead_shapes` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFakeModel` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestFakeModel.test_fake_returns_port_shapes_and_records_contexts` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_eight_windows_tile_the_end_of_the_history(self: Any) -> Any`
- `test_context_ends_at_the_origin_and_never_after(self: Any) -> Any`
- `test_thin_history_uses_fewer_windows_and_says_so(self: Any) -> Any`
- `test_too_little_history_is_refused_with_the_numbers(self: Any) -> Any`
- `test_gap_report_counts_what_the_model_would_interpolate(self: Any) -> Any`
- `test_scoring_mask_drops_flagged_and_missing_cells(self: Any) -> Any`
- `test_flag_columns_only_match_the_target(self: Any) -> Any`
- `test_persistence_holds_the_last_observed_value(self: Any) -> Any`
- `test_season_length_is_steps_per_day_or_none(self: Any) -> Any`
- `test_seasonal_naive_reads_one_whole_season_back_never_past_the_origin(self: Any) -> Any`
- `test_errors_and_skill_match_the_step7_arithmetic(self: Any) -> Any`
- `test_negative_skill_is_reported_as_negative(self: Any) -> Any`
- `test_coverage_is_measured_not_assumed(self: Any) -> Any`
- `test_errors_by_lead_shapes(self: Any) -> Any`
- `test_fake_returns_port_shapes_and_records_contexts(self: Any) -> Any`

#### `tests/test_foundation_service.py`

Zero-shot forecasting end to end, through the API and the notebook, with the fake model standing in for TimesFM (no torch needed): readiness refuses with numbers · units guard forecasts the pre-scaling snapshot · a run scores the held-back windows without reading past any origin · exports are marked PREDICTED · issue → reconcile → accuracy by lead · the comparison series scores every run on the SAME rows · the dataset is never written · templates see the run as forecast:latest · the store's key migration rebuilds an old table..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `RecordingFake` (class) | Constructor fields / methods below | Instance | Also records the raw values it was handed, so a test can prove no context reached its window's origin.. |
| `_frame` | `n, start` | `constructed/called value` | Private helper used by this module's workflow. |
| `_ts_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `fake` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `env` | `fake` | `dict payload` | Supporting operation used by this module's workflow. |
| `TestReadiness` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestReadiness.test_tabular_job_is_refused_with_the_reason` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReadiness.test_every_check_passes_with_its_number` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReadiness.test_non_numeric_target_lists_what_qualifies` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReadiness.test_too_little_history_names_the_numbers` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReadiness.test_a_long_gap_warns_and_the_run_still_proceeds` | `fake` | `None / side effect` | A warning never stops a run: the gap is straight-line filled for the model's input, counted, and printed on the result.. |
| `TestReadiness.test_without_the_time_index_stage_the_axis_is_detected_and_the_run_proceeds` | `fake` | `None / side effect` | The stage is not a gate. |
| `TestReadiness.test_no_parseable_clock_blocks` | `fake` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestRun.test_run_finished_and_scored_eight_windows` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun.test_no_context_reached_past_its_origin` | `env, fake` | `None / side effect` | The property the whole design protects, proven on the recorded inputs: every held-back window's context stops before the window.. |
| `TestRun.test_skill_matches_the_step7_formula` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun.test_result_names_model_revision_config_and_data_version` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun.test_runs_are_listed_with_a_summary` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun.test_run_from_another_job_is_refused` | `env, fake` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRun.test_dataset_was_never_written` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUnitsGuard` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestUnitsGuard.test_scaled_target_is_forecast_from_the_snapshot_before_scaling` | `fake` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestOutputs.test_csv_is_marked_predicted_with_a_manifest` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs.test_html_is_self_contained` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs.test_issue_reconcile_accuracy_by_lead_and_the_series` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs.test_template_latest_resolves_the_zero_shot_run` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs.test_notebook_parity` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestOutputs.test_discard_keeps_issued_records_and_says_so` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStoreMigration` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStoreMigration.test_old_three_column_key_is_rebuilt_once` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_frame(n: Any = N, start: Any = '2024-03-01') -> Any`
- `_ts_job(df: Any) -> Any`
- `fake() -> Any`
- `env(fake: Any) -> Any`
- `test_tabular_job_is_refused_with_the_reason(self: Any) -> Any`
- `test_every_check_passes_with_its_number(self: Any, env: Any) -> Any`
- `test_non_numeric_target_lists_what_qualifies(self: Any, env: Any) -> Any`
- `test_too_little_history_names_the_numbers(self: Any, env: Any) -> Any`
- `test_a_long_gap_warns_and_the_run_still_proceeds(self: Any, fake: Any) -> Any`
- `test_without_the_time_index_stage_the_axis_is_detected_and_the_run_proceeds(self: Any, fake: Any) -> Any`
- `test_no_parseable_clock_blocks(self: Any, fake: Any) -> Any`
- `test_run_finished_and_scored_eight_windows(self: Any, env: Any) -> Any`
- `test_no_context_reached_past_its_origin(self: Any, env: Any, fake: Any) -> Any`
- `test_skill_matches_the_step7_formula(self: Any, env: Any) -> Any`
- `test_result_names_model_revision_config_and_data_version(self: Any, env: Any) -> Any`
- `test_runs_are_listed_with_a_summary(self: Any, env: Any) -> Any`
- `test_run_from_another_job_is_refused(self: Any, env: Any, fake: Any) -> Any`
- `test_dataset_was_never_written(self: Any, env: Any) -> Any`
- `test_scaled_target_is_forecast_from_the_snapshot_before_scaling(self: Any, fake: Any) -> Any`
- `test_csv_is_marked_predicted_with_a_manifest(self: Any, env: Any) -> Any`
- `test_html_is_self_contained(self: Any, env: Any) -> Any`
- `test_issue_reconcile_accuracy_by_lead_and_the_series(self: Any, env: Any) -> Any`
- `test_template_latest_resolves_the_zero_shot_run(self: Any, env: Any) -> Any`
- `test_notebook_parity(self: Any, env: Any) -> Any`
- `test_discard_keeps_issued_records_and_says_so(self: Any, env: Any) -> Any`
- `test_old_three_column_key_is_rebuilt_once(self: Any, tmp_path: Any) -> Any`

#### `tests/test_group_aggregate.py`

Tests for the group-aggregate feature preset (op_group_aggregate).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_df` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_group_mean_broadcasts_back` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_group_count_and_custom_name` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_multi_column_group_by_via_comma_string` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unknown_agg_rejected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_missing_column_rejected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_works_through_batch_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_df() -> Any`
- `test_group_mean_broadcasts_back() -> Any`
- `test_group_count_and_custom_name() -> Any`
- `test_multi_column_group_by_via_comma_string() -> Any`
- `test_unknown_agg_rejected() -> Any`
- `test_missing_column_rejected() -> Any`
- `test_works_through_batch_endpoint() -> Any`

#### `tests/test_guided_training.py`

Module implementation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_multivariate_imputation_changes_only_selected_missing_cells` | `action` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_multivariate_imputation_handles_nullable_counts` | `action` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_predicts_from_original_house_units` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_multivariate_imputation_changes_only_selected_missing_cells(action: Any) -> Any`
- `test_multivariate_imputation_handles_nullable_counts(action: Any) -> Any`
- `test_export_predicts_from_original_house_units(tmp_path: Any) -> Any`

#### `tests/test_llm_settings.py`

Custom model configuration, provider switching, and truthful verification..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `sdk_stubs` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_each_provider_uses_the_custom_model_and_resets_to_its_own_default` | `provider, sdk_stubs, monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_switching_provider_does_not_keep_the_previous_model` | `sdk_stubs, monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `fake_configuration` | `monkeypatch` | `computed value, dict payload` | Supporting operation used by this module's workflow. |
| `test_api_passes_ui_model_to_provider_without_writing_env` | `provider, monkeypatch, tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_verified_persistence_saves_effective_model_and_preserves_other_settings` | `monkeypatch, tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_absent_env_is_not_reported_as_saved` | `monkeypatch, tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_failed_verification_does_not_persist` | `monkeypatch, tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_invalid_model_cannot_inject_env_lines` | `model` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_verification_client` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `test_verify_preserves_provider_failure_and_redacts_key` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_verification_budget_allows_more_than_twenty_tokens` | `monkeypatch` | `str` | Supporting operation used by this module's workflow. |
| `test_verify_distinguishes_malformed_json_from_api_failure` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `sdk_stubs(monkeypatch: Any) -> Any`
- `test_each_provider_uses_the_custom_model_and_resets_to_its_own_default(provider: Any, sdk_stubs: Any, monkeypatch: Any) -> Any`
- `test_switching_provider_does_not_keep_the_previous_model(sdk_stubs: Any, monkeypatch: Any) -> Any`
- `fake_configuration(monkeypatch: Any) -> Any`
- `test_api_passes_ui_model_to_provider_without_writing_env(provider: Any, monkeypatch: Any, tmp_path: Any) -> Any`
- `test_verified_persistence_saves_effective_model_and_preserves_other_settings(monkeypatch: Any, tmp_path: Any) -> Any`
- `test_absent_env_is_not_reported_as_saved(monkeypatch: Any, tmp_path: Any) -> Any`
- `test_failed_verification_does_not_persist(monkeypatch: Any, tmp_path: Any) -> Any`
- `test_invalid_model_cannot_inject_env_lines(model: Any) -> Any`
- `_verification_client() -> Any`
- `test_verify_preserves_provider_failure_and_redacts_key(monkeypatch: Any) -> Any`
- `test_verification_budget_allows_more_than_twenty_tokens(monkeypatch: Any) -> Any`
- `test_verify_distinguishes_malformed_json_from_api_failure(monkeypatch: Any) -> Any`

#### `tests/test_ml_catalog.py`

The model catalog: the searchable, categorized picker that backs Step 7.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_clf` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_catalog_groups_and_ml_flags` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_catalog_regression_has_regressors` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_candidates_for_resolves_catalog_ids` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_full_catalog_dedupes_curated` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_train_a_catalog_model_reports_accuracy` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_empty_model_selection_is_rejected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_clf(n: Any = 300, seed: Any = 0) -> Any`
- `test_catalog_groups_and_ml_flags() -> Any`
- `test_catalog_regression_has_regressors() -> Any`
- `test_candidates_for_resolves_catalog_ids() -> Any`
- `test_full_catalog_dedupes_curated() -> Any`
- `test_train_a_catalog_model_reports_accuracy() -> Any`
- `test_empty_model_selection_is_rejected() -> Any`

#### `tests/test_ml_enhancements.py`

Tests for the b6+ real-world rigor add-ons: #1 time- and group-aware splitting (no future->past, no entity straddling) #2 probability calibration #3 permutation feature importance on the holdout #4 F1-optimal decision-threshold tuning for binary classification.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_binary_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_regression_time_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_time_split_is_flagged_and_trains` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_group_holdout_keeps_groups_disjoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_group_split_is_flagged_and_trains` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_calibration_wraps_model_and_predicts_proba` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_permutation_importance_returned_and_ranked` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_threshold_tuning_binary` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_threshold_is_none_without_opt_in` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_binary_df(n: Any = 160, seed: Any = 0) -> Any`
- `_regression_time_df(n: Any = 200, seed: Any = 1) -> Any`
- `test_time_split_is_flagged_and_trains() -> Any`
- `test_group_holdout_keeps_groups_disjoint() -> Any`
- `test_group_split_is_flagged_and_trains() -> Any`
- `test_calibration_wraps_model_and_predicts_proba() -> Any`
- `test_permutation_importance_returned_and_ranked() -> Any`
- `test_threshold_tuning_binary() -> Any`
- `test_threshold_is_none_without_opt_in() -> Any`

#### `tests/test_ml_leakage.py`

The test that justifies the whole architecture.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_noise_dataset` | `n, seed` | `tuple` | Private helper used by this module's workflow. |
| `test_target_encoding_leaks_when_fit_on_all_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recipe_path_is_strict_and_unleaked` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_trusted_input_path_warns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_leak_scanner_flags_target_copy` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_noise_dataset(n: Any = 900, seed: Any = 0) -> Any`
- `test_target_encoding_leaks_when_fit_on_all_rows() -> Any`
- `test_recipe_path_is_strict_and_unleaked() -> Any`
- `test_trusted_input_path_warns() -> Any`
- `test_leak_scanner_flags_target_copy() -> Any`

#### `tests/test_ml_persistence.py`

A trained run must survive a process restart.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_binary_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_run_survives_cache_clear` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unknown_run_id_raises` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_binary_df(n: Any = 160, seed: Any = 0) -> Any`
- `test_run_survives_cache_clear() -> Any`
- `test_unknown_run_id_raises() -> Any`

#### `tests/test_ml_problem.py`

Module implementation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_detect_binary_numeric` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_multiclass_small_ints` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_regression_continuous` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_string_target_is_classification` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_metric_regression_is_rmse` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_metric_imbalanced_binary_is_pr_auc` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_metric_balanced_binary_is_roc_auc` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_goal_overrides_to_recall_pr_for_fraud` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_detect_binary_numeric() -> Any`
- `test_detect_multiclass_small_ints() -> Any`
- `test_detect_regression_continuous() -> Any`
- `test_detect_string_target_is_classification() -> Any`
- `test_metric_regression_is_rmse() -> Any`
- `test_metric_imbalanced_binary_is_pr_auc() -> Any`
- `test_metric_balanced_binary_is_roc_auc() -> Any`
- `test_goal_overrides_to_recall_pr_for_fraud() -> Any`

#### `tests/test_ml_recipe.py`

Locks PreproRecipe.from_transformation_log against the REAL TransformationLog shapes observed from a reviewed stage execution, without needing the DB.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_from_transformation_log_filters_correctly` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recipe_from_real_logs_trains_in_original_units` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_from_transformation_log_filters_correctly() -> Any`
- `test_recipe_from_real_logs_trains_in_original_units() -> Any`

#### `tests/test_ml_trainer.py`

Module implementation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_clf_data` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_suggest_no_training` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_leaderboard_sorted_by_primary_metric` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_predict_and_export_roundtrip` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_trusted_input_numeric_only_runs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unknown_extra_column_ignored_at_predict` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_hyperparameter_search_sets_best_params` | `No external arguments` | `None / side effect` | Tuning runs a search and records the chosen params on the winning model.. |

**Signatures**

- `_clf_data(n: Any = 800, seed: Any = 0) -> Any`
- `test_suggest_no_training() -> Any`
- `test_leaderboard_sorted_by_primary_metric() -> Any`
- `test_predict_and_export_roundtrip(tmp_path: Any) -> Any`
- `test_trusted_input_numeric_only_runs() -> Any`
- `test_unknown_extra_column_ignored_at_predict(tmp_path: Any) -> Any`
- `test_hyperparameter_search_sets_best_params() -> Any`

#### `tests/test_notebook_live_bridge.py`

Public notebook APIs and a real HTTP workbench need no DEBUG workaround..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_live_notebook_ui_roundtrip_without_environment_setup_in_notebook` | `tmp_path, debug` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_live_notebook_ui_roundtrip_without_environment_setup_in_notebook(tmp_path: Any, debug: Any) -> Any`

#### `tests/test_notebook_phases.py`

Notebook parity for the phased training workflow.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_session` | `df` | `Session` | Private helper used by this module's workflow. |
| `TestPhasePreviews` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPhasePreviews.test_plan_split_previews_without_fitting` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPhasePreviews.test_candidates_scored_on_the_training_partition` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPhasePreviews.test_plan_tuning_prices_the_search` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareAndSelect` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCompareAndSelect.test_comparison_is_cv_only_until_selected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareAndSelect.test_second_select_is_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareAndSelect.test_override_records_the_user` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareAndSelect.test_one_shot_selection_cv_returns_a_train_result` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestHonestModes` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestHonestModes.test_session_train_mode_strict_replays_from_raw` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestHonestModes.test_default_mode_stays_trusted` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAIPlanFromTheNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestAIPlanFromTheNotebook._mock` | `monkeypatch, payload` | `None / side effect` | Private helper used by this module's workflow. |
| `TestAIPlanFromTheNotebook.test_disabled_llm_reads_as_a_plain_answer` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAIPlanFromTheNotebook.test_plan_flows_into_the_phases` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLegacySurfacesRetired` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestLegacySurfacesRetired.test_train_page_redirects_to_the_workbench` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLegacySurfacesRetired.test_suggest_endpoint_still_works_but_is_marked_deprecated` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_frame(n: Any = 700, seed: Any = 0) -> Any`
- `_session(df: Any = None) -> Session`
- `test_plan_split_previews_without_fitting(self: Any) -> Any`
- `test_candidates_scored_on_the_training_partition(self: Any) -> Any`
- `test_plan_tuning_prices_the_search(self: Any) -> Any`
- `test_comparison_is_cv_only_until_selected(self: Any) -> Any`
- `test_second_select_is_refused(self: Any) -> Any`
- `test_override_records_the_user(self: Any) -> Any`
- `test_one_shot_selection_cv_returns_a_train_result(self: Any) -> Any`
- `test_session_train_mode_strict_replays_from_raw(self: Any) -> Any`
- `test_default_mode_stays_trusted(self: Any) -> Any`
- `_mock(self: Any, monkeypatch: Any, payload: Any) -> Any`
- `test_disabled_llm_reads_as_a_plain_answer(self: Any) -> Any`
- `test_plan_flows_into_the_phases(self: Any, monkeypatch: Any) -> Any`
- `test_train_page_redirects_to_the_workbench(self: Any) -> Any`
- `test_suggest_endpoint_still_works_but_is_marked_deprecated(self: Any) -> Any`

#### `tests/test_notebook_sync.py`

Notebook <-> workbench synchronisation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_connect_existing_ui_job_keeps_latest_shape_and_history` | `monkeypatch` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `test_connect_rejects_an_unrelated_server_and_invalid_urls` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_connect_restarts_a_stopped_notebook_server_without_resetting_job` | `monkeypatch` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `test_old_notebook_frame_cannot_overwrite_a_new_ui_commit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_frame` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `_launched_session` | `No external arguments` | `tuple` | A job registered exactly as prepro_auto.launch(df) would, plus its Session.. |
| `_clean_in_the_ui` | `job_id, stage` | `constructed/called value` | Drive the same calls the workbench makes: analyse, approve, execute.. |
| `test_state_reports_a_revision_that_only_moves_with_the_data` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_undo_and_redo_move_the_revision` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_view_and_history_expose_the_same_revision` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_current_returns_what_the_ui_executed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_approved_but_unexecuted_decisions_are_reported_not_silently_dropped` | `No external arguments` | `None / side effect` | The classic 'I cleaned it but the notebook says otherwise' case.. |
| `TestSnapshotVersusLiveView` (class) | Constructor fields / methods below | Instance | The distinction people trip over: `df = session.current()` hands back an ordinary DataFrame. |
| `TestSnapshotVersusLiveView.test_an_assigned_frame_is_a_snapshot` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSnapshotVersusLiveView.test_session_df_is_always_live` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSnapshotVersusLiveView.test_session_df_follows_column_changes` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSnapshotVersusLiveView.test_session_df_does_not_nag_on_every_access` | `capsys` | `None / side effect` | It is read in a loop; the pending-decisions warning would be noise.. |
| `test_notebook_push_is_immediately_visible_to_the_ui` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_push_clears_decisions_computed_against_the_old_data` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_push_keeps_its_cards_when_reanalyze_is_off` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_stage_reanalysis_reflects_the_cleaned_data_not_the_raw_profile` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_stages_see_columns_the_notebook_added` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_raw_quality_baseline_survives_a_stage_reprofile` | `No external arguments` | `None / side effect` | The View section shows "quality improved by N" against the RAW score, so a mid-pipeline re-profile must not overwrite that baseline with a later one.. |

**Signatures**

- `test_connect_existing_ui_job_keeps_latest_shape_and_history(monkeypatch: Any) -> Any`
- `test_connect_rejects_an_unrelated_server_and_invalid_urls(monkeypatch: Any) -> Any`
- `test_connect_restarts_a_stopped_notebook_server_without_resetting_job(monkeypatch: Any) -> Any`
- `test_old_notebook_frame_cannot_overwrite_a_new_ui_commit() -> Any`
- `_frame() -> Any`
- `_launched_session() -> Any`
- `_clean_in_the_ui(job_id: Any, stage: Any = 'missing_values') -> Any`
- `test_state_reports_a_revision_that_only_moves_with_the_data() -> Any`
- `test_undo_and_redo_move_the_revision() -> Any`
- `test_view_and_history_expose_the_same_revision() -> Any`
- `test_notebook_current_returns_what_the_ui_executed() -> Any`
- `test_approved_but_unexecuted_decisions_are_reported_not_silently_dropped() -> Any`
- `test_an_assigned_frame_is_a_snapshot(self: Any) -> Any`
- `test_session_df_is_always_live(self: Any) -> Any`
- `test_session_df_follows_column_changes(self: Any) -> Any`
- `test_session_df_does_not_nag_on_every_access(self: Any, capsys: Any) -> Any`
- `test_notebook_push_is_immediately_visible_to_the_ui() -> Any`
- `test_notebook_push_clears_decisions_computed_against_the_old_data() -> Any`
- `test_notebook_push_keeps_its_cards_when_reanalyze_is_off() -> Any`
- `test_stage_reanalysis_reflects_the_cleaned_data_not_the_raw_profile() -> Any`
- `test_stages_see_columns_the_notebook_added() -> Any`
- `test_raw_quality_baseline_survives_a_stage_reprofile() -> Any`

#### `tests/test_numeric_text_training.py`

Regression tests for the square-footage/category information loss..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_numeric_text_uses_magnitude_and_training_only_imputation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_repeated_categories_preserve_identity_and_near_unique_text_stays_bounded` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_category_expansion_caps_rare_levels_and_respects_memory_budget` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_numeric_text_uses_magnitude_and_training_only_imputation() -> Any`
- `test_repeated_categories_preserve_identity_and_near_unique_text_stays_bounded() -> Any`
- `test_category_expansion_caps_rare_levels_and_respects_memory_budget() -> Any`

#### `tests/test_pipeline_schema_guard.py`

The exported pipeline.py must be schema-aware: when a FUTURE dataset adds columns (passed through uncleaned) or drops some, the generated script should WARN rather than silently mislead — and it must never crash on the schema change..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_build_pipeline_code` | `No external arguments` | `tuple` | Upload -> profile -> run+execute a stage -> fetch the generated pipeline.py text.. |
| `_exec_pipeline` | `code` | `computed value` | Private helper used by this module's workflow. |
| `test_generated_code_embeds_original_columns_and_guard` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_new_column_triggers_warning_and_passes_through` | `capsys` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_removed_column_is_skipped_without_crashing` | `capsys` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_build_pipeline_code() -> Any`
- `_exec_pipeline(code: Any) -> Any`
- `test_generated_code_embeds_original_columns_and_guard() -> Any`
- `test_new_column_triggers_warning_and_passes_through(capsys: Any) -> Any`
- `test_removed_column_is_skipped_without_crashing(capsys: Any) -> Any`

#### `tests/test_privacy.py`

Privacy / PII-masking tests for the optional AI layer.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_email_is_masked` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_long_id_is_masked` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_card_like_is_masked` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_pii_named_column_redacts_all_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_pii_named_column_variants_detected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_non_pii_column_passes_clean_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_non_pii_column_still_scrubs_value_level_pii` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_email_is_masked() -> Any`
- `test_long_id_is_masked() -> Any`
- `test_card_like_is_masked() -> Any`
- `test_pii_named_column_redacts_all_values() -> Any`
- `test_pii_named_column_variants_detected() -> Any`
- `test_non_pii_column_passes_clean_values() -> Any`
- `test_non_pii_column_still_scrubs_value_level_pii() -> Any`

#### `tests/test_reproducibility.py`

Reproducibility & no-leakage tests for the exported pipeline.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_fitted` | `after` | `dict` | Pull the captured fitted state out of the after-stats dict.. |
| `test_standard_scaler_persists_train_statistics` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_standard_scaler_single_row_does_not_blow_up` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_minmax_persists_bounds` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_median_impute_persists_fill_value` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_onehot_freezes_category_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_target_encoding_is_smoothed_and_not_recomputed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_target_encoding_inplace_column_reproducible_from_map` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_frequency_encoding_persists_map` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_label_encoding_persists_mapping` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_fitted(after: dict) -> dict`
- `test_standard_scaler_persists_train_statistics() -> Any`
- `test_standard_scaler_single_row_does_not_blow_up() -> Any`
- `test_minmax_persists_bounds() -> Any`
- `test_median_impute_persists_fill_value() -> Any`
- `test_onehot_freezes_category_columns() -> Any`
- `test_target_encoding_is_smoothed_and_not_recomputed() -> Any`
- `test_target_encoding_inplace_column_reproducible_from_map() -> Any`
- `test_frequency_encoding_persists_map() -> Any`
- `test_label_encoding_persists_mapping() -> Any`

#### `tests/test_time_index.py`

Time-index stage (T1): detection, analysis, repair actions, service cards, routes, and export fidelity.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `messy_frame` | `No external arguments` | `computed value` | 15-min series, 200 grid slots: 12 dropped (6 gap groups), 5 duplicate timestamps added (3 exact repeats + 2 conflicting), one slice reversed.. |
| `upload` | `df, dataset_type` | `computed value` | Supporting operation used by this module's workflow. |
| `TestDetection` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestDetection.test_string_timestamp_detected_first` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_datetime_dtype_detected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_epoch_seconds_detected_with_unit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_epoch_millis_detected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_small_ints_not_epoch` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_bare_year_strings_excluded` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_unparseable_text_excluded` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_evidence_fields_present` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDetection.test_name_hint_matches_time_names` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestAnalysis.test_counts_match_planted_defects` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_frequency_and_gaps` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_gap_entries_cite_positions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_clean_series_reports_no_defects` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_unparseable_counted_not_hidden` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_too_few_timestamps_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestAnalysis.test_freq_labels` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestApply.test_parse_then_sort_then_dedupe_then_grid` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_dedupe_mean_averages_conflicts` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_dedupe_never_merges_nat_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_sort_works_without_prior_parse` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_reindex_keeps_off_grid_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_reindex_skips_with_reason_when_dups_remain` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_epoch_parse` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStageRoutes.test_tabular_job_refused_with_reason` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_invalid_dataset_type_rejected_at_upload` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_cards_cite_planted_numbers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_dedupe_alternatives_carry_params` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_forced_time_column_must_qualify` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_no_time_column_found_is_explained` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_execute_repairs_and_ts_meta` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_queue_lists_time_index_first` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStageRoutes.test_correlation_stage_never_flags_time_column` | `No external arguments` | `None / side effect` | A time index is unique BY DESIGN — the correlation stage's id-like leak scan must not recommend dropping it.. |
| `TestStageRoutes.test_override_with_params_flows_to_execution` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebook.test_register_dataframe_validates_type` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportFidelity` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportFidelity.test_pipeline_script_reproduces_engine_output` | `tmp_path` | `None / side effect` | The exported pipeline.py's apply_step must produce the SAME frame as the engine did — differential test on the ts_ actions.. |

**Signatures**

- `messy_frame() -> Any`
- `upload(df: Any, dataset_type: Any = 'time_series') -> Any`
- `test_string_timestamp_detected_first(self: Any) -> Any`
- `test_datetime_dtype_detected(self: Any) -> Any`
- `test_epoch_seconds_detected_with_unit(self: Any) -> Any`
- `test_epoch_millis_detected(self: Any) -> Any`
- `test_small_ints_not_epoch(self: Any) -> Any`
- `test_bare_year_strings_excluded(self: Any) -> Any`
- `test_unparseable_text_excluded(self: Any) -> Any`
- `test_evidence_fields_present(self: Any) -> Any`
- `test_name_hint_matches_time_names(self: Any) -> Any`
- `test_counts_match_planted_defects(self: Any) -> Any`
- `test_frequency_and_gaps(self: Any) -> Any`
- `test_gap_entries_cite_positions(self: Any) -> Any`
- `test_clean_series_reports_no_defects(self: Any) -> Any`
- `test_unparseable_counted_not_hidden(self: Any) -> Any`
- `test_too_few_timestamps_refused(self: Any) -> Any`
- `test_freq_labels(self: Any) -> Any`
- `test_parse_then_sort_then_dedupe_then_grid(self: Any) -> Any`
- `test_dedupe_mean_averages_conflicts(self: Any) -> Any`
- `test_dedupe_never_merges_nat_rows(self: Any) -> Any`
- `test_sort_works_without_prior_parse(self: Any) -> Any`
- `test_reindex_keeps_off_grid_rows(self: Any) -> Any`
- `test_reindex_skips_with_reason_when_dups_remain(self: Any) -> Any`
- `test_epoch_parse(self: Any) -> Any`
- `test_tabular_job_refused_with_reason(self: Any) -> Any`
- `test_invalid_dataset_type_rejected_at_upload(self: Any) -> Any`
- `test_cards_cite_planted_numbers(self: Any) -> Any`
- `test_dedupe_alternatives_carry_params(self: Any) -> Any`
- `test_forced_time_column_must_qualify(self: Any) -> Any`
- `test_no_time_column_found_is_explained(self: Any) -> Any`
- `test_execute_repairs_and_ts_meta(self: Any) -> Any`
- `test_queue_lists_time_index_first(self: Any) -> Any`
- `test_correlation_stage_never_flags_time_column(self: Any) -> Any`
- `test_override_with_params_flows_to_execution(self: Any) -> Any`
- `test_register_dataframe_validates_type(self: Any) -> Any`
- `test_pipeline_script_reproduces_engine_output(self: Any, tmp_path: Any) -> Any`

#### `tests/test_torch_preload.py`

The Windows DLL clash between pyarrow's bundled msvcp140.dll (14.28) and PyTorch's c10.dll (WinError 1114): the package loads the system's newer C++ runtime before pandas can pull pyarrow in, and the adapter's status names the clash and the fix instead of "reinstall the package"..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TestPreload` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPreload.test_guards` | `monkeypatch` | `None / side effect` | Nothing happens off Windows, without torch, or when switched off.. |
| `TestPreload.test_loads_the_system_runtime_by_name_first` | `monkeypatch` | `None / side effect` | On Windows with torch present, the FIRST thing loaded is the system's msvcp140.dll — not torch, which would cost ~250 MB.. |
| `TestPreload.test_falls_back_to_importing_torch_when_the_runtime_is_missing` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreload.test_preload_runs_before_any_submodule` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreload.test_on_this_machine_the_runtime_path_was_taken` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStatusExplainsTheClash` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStatusExplainsTheClash.test_winerror_1114_names_pyarrow_and_the_fix` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStatusExplainsTheClash.test_other_import_errors_stay_plain` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_guards(self: Any, monkeypatch: Any) -> Any`
- `test_loads_the_system_runtime_by_name_first(self: Any, monkeypatch: Any) -> Any`
- `test_falls_back_to_importing_torch_when_the_runtime_is_missing(self: Any, monkeypatch: Any) -> Any`
- `test_preload_runs_before_any_submodule(self: Any) -> Any`
- `test_on_this_machine_the_runtime_path_was_taken(self: Any) -> Any`
- `test_winerror_1114_names_pyarrow_and_the_fix(self: Any, monkeypatch: Any) -> Any`
- `test_other_import_errors_stay_plain(self: Any, monkeypatch: Any) -> Any`

#### `tests/test_train_ai.py`

C1: the AI trainer.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `_raw` | `No external arguments` | `computed value` | A well-formed LLM proposal; tests override single fields to attack it.. |
| `_mock` | `monkeypatch, payload` | `None / side effect` | Private helper used by this module's workflow. |
| `_plan` | `monkeypatch, payload, job_id, instruction` | `constructed/called value` | Derives a data-informed plan without applying it. |
| `TestGuards` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestGuards.test_no_llm_configured_is_a_plain_answer_not_an_error` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGuards.test_unknown_job_404s` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGuards.test_too_short_instruction_is_rejected_by_validation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGuards.test_non_dict_llm_reply_is_graceful` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGuards.test_llm_returning_none_is_graceful` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestValidPlan.test_explicit_target_overrides_ai_and_rich_advice_survives` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_invalid_explicit_target_does_not_call_provider` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_aligned_sample_obeys_value_and_pii_privacy` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_plan_passes_and_the_engine_derives_the_metric` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_planning_fits_nothing` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_grouped_plan_with_missing_keys_runs_and_discloses_handling` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidPlan.test_the_approved_plan_runs_through_the_phased_engine` | `monkeypatch` | `None / side effect` | Plan -> ordinary manual train -> select: the AI's output is runnable by the same sealed flow, with no private path.. |
| `TestValidator` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestValidator.test_hallucinated_target_is_refused_with_suggestions` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_target_case_slip_is_rescued_and_disclosed` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_unknown_model_dropped_and_baseline_restored` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_no_usable_models_falls_back_to_curated_defaults` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_both_split_keys_keeps_time_and_says_so` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_unorderable_time_column_is_removed` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_all_unique_group_column_is_removed` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_target_as_split_key_is_removed` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_out_of_range_numbers_are_clamped_and_disclosed` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_regression_target_switches_off_classification_extras` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_classification_models_dropped_for_a_regression_target` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_impossible_strict_mode_downgrades_to_trusted` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidator.test_a_plan_the_engine_cannot_run_is_refused_with_the_reason` | `monkeypatch` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_frame(n: Any = 600, seed: Any = 0) -> Any`
- `_job(df: Any = None) -> Any`
- `_raw(**over: Any) -> Any`
- `_mock(monkeypatch: Any, payload: Any) -> Any`
- `_plan(monkeypatch: Any, payload: Any, job_id: Any = None, instruction: Any = 'predict churn') -> Any`
- `test_no_llm_configured_is_a_plain_answer_not_an_error(self: Any) -> Any`
- `test_unknown_job_404s(self: Any) -> Any`
- `test_too_short_instruction_is_rejected_by_validation(self: Any) -> Any`
- `test_non_dict_llm_reply_is_graceful(self: Any, monkeypatch: Any) -> Any`
- `test_llm_returning_none_is_graceful(self: Any, monkeypatch: Any) -> Any`
- `test_explicit_target_overrides_ai_and_rich_advice_survives(self: Any, monkeypatch: Any) -> Any`
- `test_invalid_explicit_target_does_not_call_provider(self: Any, monkeypatch: Any) -> Any`
- `test_aligned_sample_obeys_value_and_pii_privacy(self: Any, monkeypatch: Any) -> Any`
- `test_plan_passes_and_the_engine_derives_the_metric(self: Any, monkeypatch: Any) -> Any`
- `test_planning_fits_nothing(self: Any, monkeypatch: Any) -> Any`
- `test_grouped_plan_with_missing_keys_runs_and_discloses_handling(self: Any, monkeypatch: Any) -> Any`
- `test_the_approved_plan_runs_through_the_phased_engine(self: Any, monkeypatch: Any) -> Any`
- `test_hallucinated_target_is_refused_with_suggestions(self: Any, monkeypatch: Any) -> Any`
- `test_target_case_slip_is_rescued_and_disclosed(self: Any, monkeypatch: Any) -> Any`
- `test_unknown_model_dropped_and_baseline_restored(self: Any, monkeypatch: Any) -> Any`
- `test_no_usable_models_falls_back_to_curated_defaults(self: Any, monkeypatch: Any) -> Any`
- `test_both_split_keys_keeps_time_and_says_so(self: Any, monkeypatch: Any) -> Any`
- `test_unorderable_time_column_is_removed(self: Any, monkeypatch: Any) -> Any`
- `test_all_unique_group_column_is_removed(self: Any, monkeypatch: Any) -> Any`
- `test_target_as_split_key_is_removed(self: Any, monkeypatch: Any) -> Any`
- `test_out_of_range_numbers_are_clamped_and_disclosed(self: Any, monkeypatch: Any) -> Any`
- `test_regression_target_switches_off_classification_extras(self: Any, monkeypatch: Any) -> Any`
- `test_classification_models_dropped_for_a_regression_target(self: Any, monkeypatch: Any) -> Any`
- `test_impossible_strict_mode_downgrades_to_trusted(self: Any, monkeypatch: Any) -> Any`
- `test_a_plan_the_engine_cannot_run_is_refused_with_the_reason(self: Any, monkeypatch: Any) -> Any`

#### `tests/test_train_candidates.py`

Phase 2 of training: candidates.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_traits` | `n, width, minority, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestScoringArithmetic` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestScoringArithmetic.test_score_equals_base_plus_factors` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoringArithmetic.test_scores_stay_in_range` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoringArithmetic.test_every_factor_carries_its_numbers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoringArithmetic.test_unknown_model_gets_the_neutral_profile` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoringArithmetic.test_every_catalog_model_has_a_profile` | `No external arguments` | `None / side effect` | A catalog entry without a profile would be silently scored as neutral — for built-ins that is a lie of omission, so it is a test failure.. |
| `TestScoresMoveWithTheData` (class) | Constructor fields / methods below | Instance | The point of the whole phase: opposite datasets, opposite rankings.. |
| `TestScoresMoveWithTheData.test_small_wide_data_favours_regularised_linear` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoresMoveWithTheData.test_large_data_favours_boosting` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoresMoveWithTheData.test_imbalance_penalises_knn_and_credits_weighted_models` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoresMoveWithTheData.test_mlp_is_penalised_on_small_data_with_the_row_count_cited` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoresMoveWithTheData.test_kernel_svm_pays_for_scale` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScoresMoveWithTheData.test_determinism` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTraitsMeasureTheEncodedReality` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTraitsMeasureTheEncodedReality.test_expanded_width_counts_onehot_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTraitsMeasureTheEncodedReality.test_minority_is_measured_not_assumed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreselectionPolicy` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPreselectionPolicy._out` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestPreselectionPolicy.test_one_model_per_family` | `No external arguments` | `None / side effect` | Three flavours of boosting agree by construction; a useful comparison needs candidates that can disagree.. |
| `TestPreselectionPolicy.test_baseline_is_always_preselected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreselectionPolicy.test_recommended_is_the_top_available_scorer` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreselectionPolicy.test_unavailable_models_are_listed_but_never_preselected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreselectionPolicy.test_the_rule_is_stated` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `TestCandidatesEndpoint` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCandidatesEndpoint.test_returns_scored_ranked_candidates` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesEndpoint.test_scored_on_the_training_partition_of_the_phase1_split` | `No external arguments` | `None / side effect` | The seal applies to model selection too: candidate scores must come from the same train rows the Phase-1 preview reported — never the full dataset, which would let test rows influence a modelling decision.. |
| `TestCandidatesEndpoint.test_mode_changes_the_feature_set` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesEndpoint.test_engineered_target_in_strict_mode_is_refused_with_a_reason` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesEndpoint.test_selected_candidates_actually_train` | `No external arguments` | `None / side effect` | The Phase-2 handoff: the approved id list drives the run.. |
| `TestCandidatesEndpoint.test_bad_configuration_propagates_as_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesEndpoint.test_unknown_job_is_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesEndpoint.test_fits_nothing_and_changes_nothing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_traits(n: Any = 5000, width: Any = 6, minority: Any = 0.5, seed: Any = 0) -> Any`
- `test_score_equals_base_plus_factors(self: Any) -> Any`
- `test_scores_stay_in_range(self: Any) -> Any`
- `test_every_factor_carries_its_numbers(self: Any) -> Any`
- `test_unknown_model_gets_the_neutral_profile(self: Any) -> Any`
- `test_every_catalog_model_has_a_profile(self: Any) -> Any`
- `test_small_wide_data_favours_regularised_linear(self: Any) -> Any`
- `test_large_data_favours_boosting(self: Any) -> Any`
- `test_imbalance_penalises_knn_and_credits_weighted_models(self: Any) -> Any`
- `test_mlp_is_penalised_on_small_data_with_the_row_count_cited(self: Any) -> Any`
- `test_kernel_svm_pays_for_scale(self: Any) -> Any`
- `test_determinism(self: Any) -> Any`
- `test_expanded_width_counts_onehot_columns(self: Any) -> Any`
- `test_minority_is_measured_not_assumed(self: Any) -> Any`
- `_out(self: Any) -> Any`
- `test_one_model_per_family(self: Any) -> Any`
- `test_baseline_is_always_preselected(self: Any) -> Any`
- `test_recommended_is_the_top_available_scorer(self: Any) -> Any`
- `test_unavailable_models_are_listed_but_never_preselected(self: Any) -> Any`
- `test_the_rule_is_stated(self: Any) -> Any`
- `_frame(n: Any = 2000, seed: Any = 0) -> Any`
- `_job(df: Any = None) -> Any`
- `test_returns_scored_ranked_candidates(self: Any) -> Any`
- `test_scored_on_the_training_partition_of_the_phase1_split(self: Any) -> Any`
- `test_mode_changes_the_feature_set(self: Any) -> Any`
- `test_engineered_target_in_strict_mode_is_refused_with_a_reason(self: Any) -> Any`
- `test_selected_candidates_actually_train(self: Any) -> Any`
- `test_bad_configuration_propagates_as_422(self: Any) -> Any`
- `test_unknown_job_is_404(self: Any) -> Any`
- `test_fits_nothing_and_changes_nothing(self: Any) -> Any`

#### `tests/test_train_evaluation.py`

Phase 5 of training: evaluation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_reg_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_bin_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestRegressionEvaluation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestRegressionEvaluation.test_exported_row_chart_keeps_stored_points_without_implying_time` | `monkeypatch` | `bytes` | Supporting operation used by this module's workflow. |
| `TestRegressionEvaluation.test_points_are_the_shipped_models_predictions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRegressionEvaluation.test_residual_quantiles_are_ordered_and_computed_on_all_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRegressionEvaluation.test_identity_range_covers_both_series` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRegressionEvaluation.test_large_test_sets_are_sampled_and_disclosed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRegressionEvaluation.test_sampling_is_deterministic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestClassificationEvaluation.test_confusion_matrix_is_the_shipped_models_on_all_test_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation.test_per_class_support_sums_to_the_test_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation.test_curves_describe_the_declared_event_class` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation.test_tuned_threshold_is_echoed_with_its_provenance` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation.test_score_models_without_probabilities_still_get_curves` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClassificationEvaluation.test_multiclass_gets_matrix_and_table_not_curves` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `TestEvaluationSurfaces` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestEvaluationSurfaces.test_pending_runs_carry_no_evaluation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluationSurfaces.test_select_response_carries_the_evaluation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluationSurfaces.test_one_shot_response_carries_the_evaluation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluationSurfaces.test_report_and_persistence_keep_the_evaluation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEvaluationSurfaces.test_the_plotly_bundle_is_served_locally` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_reg_df(n: Any = 1200, seed: Any = 0) -> Any`
- `_bin_df(n: Any = 1500, seed: Any = 0) -> Any`
- `test_exported_row_chart_keeps_stored_points_without_implying_time(self: Any, monkeypatch: Any) -> Any`
- `test_points_are_the_shipped_models_predictions(self: Any) -> Any`
- `test_residual_quantiles_are_ordered_and_computed_on_all_rows(self: Any) -> Any`
- `test_identity_range_covers_both_series(self: Any) -> Any`
- `test_large_test_sets_are_sampled_and_disclosed(self: Any) -> Any`
- `test_sampling_is_deterministic(self: Any) -> Any`
- `test_confusion_matrix_is_the_shipped_models_on_all_test_rows(self: Any) -> Any`
- `test_per_class_support_sums_to_the_test_rows(self: Any) -> Any`
- `test_curves_describe_the_declared_event_class(self: Any) -> Any`
- `test_tuned_threshold_is_echoed_with_its_provenance(self: Any) -> Any`
- `test_score_models_without_probabilities_still_get_curves(self: Any) -> Any`
- `test_multiclass_gets_matrix_and_table_not_curves(self: Any) -> Any`
- `_frame(n: Any = 900, seed: Any = 0) -> Any`
- `_job(df: Any = None) -> Any`
- `test_pending_runs_carry_no_evaluation(self: Any) -> Any`
- `test_select_response_carries_the_evaluation(self: Any) -> Any`
- `test_one_shot_response_carries_the_evaluation(self: Any) -> Any`
- `test_report_and_persistence_keep_the_evaluation(self: Any) -> Any`
- `test_the_plotly_bundle_is_served_locally(self: Any) -> Any`

#### `tests/test_train_script_export.py`

C2: the training-script export.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_run` | `script, data, tmp, strict, timeout` | `constructed/called value` | Execute an emitted script. |
| `_bin_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestTrustedReproduction` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTrustedReproduction.test_numeric_text_and_repeated_categories_reproduce_standalone` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_historical_frequency_routing_is_preserved` | `tmp_path, monkeypatch` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_grouped_run_with_missing_keys_reproduces` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_binary_tuned_calibrated_threshold_reproduces` | `tmp_path` | `None / side effect` | The hardest configuration: tuned params, calibration (candidate and champion are different models), an OOF threshold, string labels with a minority event class, a high-cardinality categorical.. |
| `TestTrustedReproduction.test_tampered_data_fails_loudly` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_regression_with_refit_on_full_reproduces` | `tmp_path` | `None / side effect` | refit_on_full changes the SHIPPED artifact, not the recorded metrics — the script must still reproduce them (config cloned, fit on train).. |
| `TestTrustedReproduction.test_group_split_reproduces` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_time_split_reproduces` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrustedReproduction.test_trusted_script_is_standalone` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStrictReproduction` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStrictReproduction.test_strict_run_reproduces_from_the_raw_upload` | `tmp_path` | `None / side effect` | A strict run replays the recipe from raw inside every fold; the script embeds that recipe and rebuilds it via prepro-auto.. |
| `_db` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestExportSurface` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportSurface._run_id` | `No external arguments` | `computed value` | Private helper used by this module's workflow. |
| `TestExportSurface.test_endpoint_serves_the_script` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportSurface.test_pending_runs_cannot_export_a_script` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportSurface.test_unknown_format_is_rejected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_run(script: Any, data: Any, *, tmp: Any, strict: Any = False, timeout: Any = 300) -> Any`
- `_bin_df(n: Any = 900, seed: Any = 0) -> Any`
- `test_numeric_text_and_repeated_categories_reproduce_standalone(self: Any, tmp_path: Any) -> Any`
- `test_historical_frequency_routing_is_preserved(self: Any, tmp_path: Any, monkeypatch: Any) -> Any`
- `test_grouped_run_with_missing_keys_reproduces(self: Any, tmp_path: Any) -> Any`
- `test_binary_tuned_calibrated_threshold_reproduces(self: Any, tmp_path: Any) -> Any`
- `test_tampered_data_fails_loudly(self: Any, tmp_path: Any) -> Any`
- `test_regression_with_refit_on_full_reproduces(self: Any, tmp_path: Any) -> Any`
- `test_group_split_reproduces(self: Any, tmp_path: Any) -> Any`
- `test_time_split_reproduces(self: Any, tmp_path: Any) -> Any`
- `test_trusted_script_is_standalone(self: Any, tmp_path: Any) -> Any`
- `test_strict_run_reproduces_from_the_raw_upload(self: Any, tmp_path: Any) -> Any`
- `_db() -> Any`
- `_run_id(self: Any) -> Any`
- `test_endpoint_serves_the_script(self: Any) -> Any`
- `test_pending_runs_cannot_export_a_script(self: Any) -> Any`
- `test_unknown_format_is_rejected(self: Any) -> Any`

#### `tests/test_train_selection.py`

Phase 4 of training: selection.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestCandidatesAreSealed` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCandidatesAreSealed.test_no_candidate_carries_holdout_numbers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesAreSealed.test_results_are_ranked_by_cv_primary` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesAreSealed.test_evaluation_fills_the_champion_only` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesAreSealed.test_user_override_is_recorded_and_evaluated_instead` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesAreSealed.test_choosing_a_model_not_in_the_run_is_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidatesAreSealed.test_one_shot_train_is_candidates_plus_cv_winner` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestChampionConfigIsWhatShips` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestChampionConfigIsWhatShips.test_holdout_metrics_come_from_the_shipped_pipeline` | `No external arguments` | `None / side effect` | Identity check: recomputing the metrics from the shipped artifact on the run's own test partition reproduces the report exactly. |
| `TestChampionConfigIsWhatShips.test_uncalibrated_champion_reuses_the_cv_fit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPositiveClass` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPositiveClass.test_minority_wins_over_sort_order` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPositiveClass.test_balanced_classes_fall_back_to_sort_order_and_say_so` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPositiveClass.test_report_states_the_positive_class_with_its_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPositiveClass.test_metrics_score_the_stated_positive_class` | `No external arguments` | `None / side effect` | average_precision must move with the declared event class: scored against the minority it is far above the minority base rate for a good model; against sort order it would silently describe the majority.. |
| `TestGroupedCV` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestGroupedCV.test_classification_uses_stratified_group_kfold` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupedCV.test_regression_keeps_plain_group_kfold` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `TestSelectionEndpoint` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSelectionEndpoint.test_manual_training_returns_a_cv_only_board` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_select_confirms_the_winner_and_reveals_it_alone` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_select_with_an_override_records_the_user` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_a_second_selection_is_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_acting_on_a_pending_run_is_refused_not_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_selecting_an_unknown_run_404s` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_selecting_a_model_outside_the_run_422s` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSelectionEndpoint.test_default_one_shot_stays_one_shot` | `No external arguments` | `None / side effect` | The notebook/upload contract: no selection field -> train, auto-pick the CV winner, evaluate once, full summary.. |
| `TestSelectionEndpoint.test_predict_works_after_selection` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStrictModeTrainsStrict` (class) | Constructor fields / methods below | Instance | A2: the toggle changes the run, not just the previews.. |
| `TestStrictModeTrainsStrict.test_strict_replays_from_raw_and_says_so` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStrictModeTrainsStrict.test_engineered_target_in_strict_mode_is_a_422_at_train_time` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_df(n: Any = 400, seed: Any = 0) -> Any`
- `test_no_candidate_carries_holdout_numbers(self: Any) -> Any`
- `test_results_are_ranked_by_cv_primary(self: Any) -> Any`
- `test_evaluation_fills_the_champion_only(self: Any) -> Any`
- `test_user_override_is_recorded_and_evaluated_instead(self: Any) -> Any`
- `test_choosing_a_model_not_in_the_run_is_refused(self: Any) -> Any`
- `test_one_shot_train_is_candidates_plus_cv_winner(self: Any) -> Any`
- `test_holdout_metrics_come_from_the_shipped_pipeline(self: Any) -> Any`
- `test_uncalibrated_champion_reuses_the_cv_fit(self: Any) -> Any`
- `test_minority_wins_over_sort_order(self: Any) -> Any`
- `test_balanced_classes_fall_back_to_sort_order_and_say_so(self: Any) -> Any`
- `test_report_states_the_positive_class_with_its_arithmetic(self: Any) -> Any`
- `test_metrics_score_the_stated_positive_class(self: Any) -> Any`
- `test_classification_uses_stratified_group_kfold(self: Any) -> Any`
- `test_regression_keeps_plain_group_kfold(self: Any) -> Any`
- `_frame(n: Any = 900, seed: Any = 0) -> Any`
- `_job(df: Any = None) -> Any`
- `test_manual_training_returns_a_cv_only_board(self: Any) -> Any`
- `test_select_confirms_the_winner_and_reveals_it_alone(self: Any) -> Any`
- `test_select_with_an_override_records_the_user(self: Any) -> Any`
- `test_a_second_selection_is_refused(self: Any) -> Any`
- `test_acting_on_a_pending_run_is_refused_not_404(self: Any) -> Any`
- `test_selecting_an_unknown_run_404s(self: Any) -> Any`
- `test_selecting_a_model_outside_the_run_422s(self: Any) -> Any`
- `test_default_one_shot_stays_one_shot(self: Any) -> Any`
- `test_predict_works_after_selection(self: Any) -> Any`
- `test_strict_replays_from_raw_and_says_so(self: Any) -> Any`
- `test_engineered_target_in_strict_mode_is_a_422_at_train_time(self: Any) -> Any`

#### `tests/test_train_split.py`

Phase 1 of training: the split.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_actual_split` | `df, spec` | `tuple` | Exactly what trainer.train() computes, via the shared primitives.. |
| `TestPreviewIsTheRealSplit` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPreviewIsTheRealSplit.test_preview_matches_what_training_would_do` | `kw` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewIsTheRealSplit.test_same_seed_is_the_same_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewIsTheRealSplit.test_a_different_seed_is_a_different_split` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewIsTheRealSplit.test_every_row_lands_on_exactly_one_side` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRandomStrategy` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestRandomStrategy.test_class_proportions_survive_the_split` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRandomStrategy.test_uses_a_stratified_cv_splitter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRandomStrategy.test_regression_uses_plain_kfold` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTimeStrategy` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTimeStrategy.test_the_test_set_is_the_most_recent_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTimeStrategy.test_no_future_row_is_in_train` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTimeStrategy.test_the_time_column_is_not_a_feature` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTimeStrategy.test_uses_a_forward_only_cv_splitter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTimeStrategy.test_an_unorderable_time_column_is_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestGroupStrategy.test_no_group_appears_on_both_sides` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_the_group_column_is_not_a_feature` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_uses_a_group_aware_cv_splitter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_grouped_regression_uses_plain_group_kfold` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_a_single_group_cannot_be_split` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_fewer_groups_than_folds_is_a_warning_not_a_crash` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_missing_group_keys_are_finite_and_stay_together_in_every_split` | `kind` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_multiple_null_representations_cannot_fake_several_groups` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_missing_target_exclusion_does_not_misalign_group_keys` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGroupStrategy.test_trainer_uses_the_same_missing_group_partition_as_preview` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFoldPlan` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestFoldPlan.test_fold_sizes_sum_to_the_training_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFoldPlan.test_folds_never_include_test_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestBlockers.test_missing_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_missing_split_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_all_null_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_test_split_rounding_to_zero_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_too_few_training_rows_for_the_folds` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_single_valued_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBlockers.test_rows_with_a_missing_target_are_reported_not_silently_dropped` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewCost` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPreviewCost.test_large_frame_previews_quickly` | `No external arguments` | `None / side effect` | A preview nobody waits for is a preview nobody reads.. |
| `TestPreviewCost.test_sampling_still_catches_a_target_copy` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewCost.test_the_sample_is_disclosed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewCost.test_small_frames_are_not_sampled` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPreviewCost.test_training_never_samples_the_scan` | `No external arguments` | `None / side effect` | Sampling is a preview affordance; the run scans every row.. |
| `TestPreviewCost.test_id_detection_uses_the_full_column_not_the_sample` | `No external arguments` | `None / side effect` | Uniqueness ratio rises as you sample, so sampling it would invent IDs.. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `_preview` | `job_id` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestSplitEndpoint` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSplitEndpoint.test_returns_the_plan` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_fits_nothing` | `No external arguments` | `None / side effect` | A preview must not create a run or change the dataset.. |
| `TestSplitEndpoint.test_bad_configuration_is_422_with_a_reason` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_unknown_job_is_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_reports_what_each_training_mode_can_see` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_preview_and_training_use_the_same_frame_after_notebook_row_filter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_nothing_is_lost_when_no_columns_were_engineered` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSplitEndpoint.test_repeated_previews_are_identical` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_frame(n: Any = 400, seed: Any = 0) -> Any`
- `_actual_split(df: Any, spec: Any) -> Any`
- `test_preview_matches_what_training_would_do(self: Any, kw: Any) -> Any`
- `test_same_seed_is_the_same_rows(self: Any) -> Any`
- `test_a_different_seed_is_a_different_split(self: Any) -> Any`
- `test_every_row_lands_on_exactly_one_side(self: Any) -> Any`
- `test_class_proportions_survive_the_split(self: Any) -> Any`
- `test_uses_a_stratified_cv_splitter(self: Any) -> Any`
- `test_regression_uses_plain_kfold(self: Any) -> Any`
- `test_the_test_set_is_the_most_recent_rows(self: Any) -> Any`
- `test_no_future_row_is_in_train(self: Any) -> Any`
- `test_the_time_column_is_not_a_feature(self: Any) -> Any`
- `test_uses_a_forward_only_cv_splitter(self: Any) -> Any`
- `test_an_unorderable_time_column_is_refused(self: Any) -> Any`
- `test_no_group_appears_on_both_sides(self: Any) -> Any`
- `test_the_group_column_is_not_a_feature(self: Any) -> Any`
- `test_uses_a_group_aware_cv_splitter(self: Any) -> Any`
- `test_grouped_regression_uses_plain_group_kfold(self: Any) -> Any`
- `test_a_single_group_cannot_be_split(self: Any) -> Any`
- `test_fewer_groups_than_folds_is_a_warning_not_a_crash(self: Any) -> Any`
- `test_missing_group_keys_are_finite_and_stay_together_in_every_split(self: Any, kind: Any) -> Any`
- `test_multiple_null_representations_cannot_fake_several_groups(self: Any) -> Any`
- `test_missing_target_exclusion_does_not_misalign_group_keys(self: Any) -> Any`
- `test_trainer_uses_the_same_missing_group_partition_as_preview(self: Any) -> Any`
- `test_fold_sizes_sum_to_the_training_rows(self: Any) -> Any`
- `test_folds_never_include_test_rows(self: Any) -> Any`
- `test_missing_target(self: Any) -> Any`
- `test_missing_split_column(self: Any) -> Any`
- `test_all_null_target(self: Any) -> Any`
- `test_test_split_rounding_to_zero_rows(self: Any) -> Any`
- `test_too_few_training_rows_for_the_folds(self: Any) -> Any`
- `test_single_valued_target(self: Any) -> Any`
- `test_rows_with_a_missing_target_are_reported_not_silently_dropped(self: Any) -> Any`
- `test_large_frame_previews_quickly(self: Any) -> Any`
- `test_sampling_still_catches_a_target_copy(self: Any) -> Any`
- `test_the_sample_is_disclosed(self: Any) -> Any`
- `test_small_frames_are_not_sampled(self: Any) -> Any`
- `test_training_never_samples_the_scan(self: Any) -> Any`
- `test_id_detection_uses_the_full_column_not_the_sample(self: Any) -> Any`
- `_job(df: Any = None) -> Any`
- `_preview(job_id: Any, **kw: Any) -> Any`
- `test_returns_the_plan(self: Any) -> Any`
- `test_fits_nothing(self: Any) -> Any`
- `test_bad_configuration_is_422_with_a_reason(self: Any) -> Any`
- `test_unknown_job_is_404(self: Any) -> Any`
- `test_reports_what_each_training_mode_can_see(self: Any) -> Any`
- `test_preview_and_training_use_the_same_frame_after_notebook_row_filter(self: Any) -> Any`
- `test_nothing_is_lost_when_no_columns_were_engineered(self: Any) -> Any`
- `test_repeated_previews_are_identical(self: Any) -> Any`

#### `tests/test_train_tuning.py`

Phase 3 of training: tuning.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_traits` | `n, width, problem, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestSpaceAdaptation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSpaceAdaptation.test_knn_k_bounded_by_the_smallest_fold` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_knn_grows_with_sqrt_of_n` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_knn_never_empties` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_mlp_architectures_bounded_by_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_mlp_keeps_the_smallest_when_all_are_too_big` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_boosting_loses_unlimited_depth_on_small_folds` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_boosting_keeps_unlimited_depth_on_big_folds` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_single_tree_depths_redundant_with_none_are_removed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_wide_data_extends_regularisation_both_directions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_wide_data_drops_full_feature_bagging` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_comfortable_data_is_left_alone` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_every_note_cites_a_measured_number` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSpaceAdaptation.test_adaptation_is_deterministic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestMethodResolution.test_auto_prefers_grid_when_the_space_fits_the_budget` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_auto_samples_when_the_space_exceeds_the_budget` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_explicit_grid_is_exhaustive` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_random_with_a_covering_budget_says_so` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_optuna_falls_back_when_not_installed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_none_prices_zero` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMethodResolution.test_halving_declares_an_adaptive_schedule` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPlanArithmetic._plan` | `ids, n, tuning, budget` | `constructed/called value` | Derives a data-informed plan without applying it. |
| `TestPlanArithmetic.test_fits_are_settings_times_folds_and_totals_sum` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_a_model_without_a_grid_is_reported_not_hidden` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_an_unknown_id_is_reported_as_custom` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_booster_availability_is_measured_not_assumed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_baseline_is_flagged` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_min_fold_matches_the_real_splitter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPlanArithmetic.test_the_seal_is_stated_with_the_training_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrainerSeal` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTrainerSeal.test_trainer_shares_the_plan_functions` | `No external arguments` | `None / side effect` | Identity, not equivalence: the run uses THE functions the plan used, so the two cannot disagree without a test failing here.. |
| `TestTrainerSeal._df` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestTrainerSeal.test_auto_resolves_to_grid_and_the_chosen_params_come_from_the_space` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrainerSeal.test_random_respects_the_budget` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTrainerSeal.test_no_tuning_records_no_method` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestThresholdSeal` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestThresholdSeal._grouped_df` | `n_groups, per, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestThresholdSeal.test_threshold_is_in_range_and_reported` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestThresholdSeal.test_threshold_never_reads_the_test_rows` | `No external arguments` | `None / side effect` | Corrupt ONLY the test partition's labels: the holdout metrics must move (the corruption reached the test side) while the threshold must not (it is chosen out-of-fold on train). |
| `TestThresholdSeal.test_no_probability_model_defaults_to_half` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_frame` | `n, seed` | `constructed/called value` | Private helper used by this module's workflow. |
| `_job` | `df` | `computed value` | Private helper used by this module's workflow. |
| `TestTuningEndpoint` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTuningEndpoint.test_plans_the_selected_models_in_order` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_defaults_to_the_phase2_preselection` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_plan_prices_the_phase1_training_partition` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_explicit_grid_applies_to_every_tunable_model` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_none_prices_zero_fits` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_bad_target_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_bogus_strategy_is_rejected_by_validation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_the_plan_fits_nothing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTuningEndpoint.test_catalog_offers_auto` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestTunedTrainingEndToEnd` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestTunedTrainingEndToEnd.test_selected_models_train_with_the_planned_method` | `No external arguments` | `None / side effect` | Phase 2 selection -> Phase 3 plan -> train: the leaderboard records the method the plan resolved, and the chosen params come from a space the plan showed.. |

**Signatures**

- `_traits(n: Any = 5000, width: Any = 6, problem: Any = ProblemType.BINARY, seed: Any = 0) -> Any`
- `test_knn_k_bounded_by_the_smallest_fold(self: Any) -> Any`
- `test_knn_grows_with_sqrt_of_n(self: Any) -> Any`
- `test_knn_never_empties(self: Any) -> Any`
- `test_mlp_architectures_bounded_by_rows(self: Any) -> Any`
- `test_mlp_keeps_the_smallest_when_all_are_too_big(self: Any) -> Any`
- `test_boosting_loses_unlimited_depth_on_small_folds(self: Any) -> Any`
- `test_boosting_keeps_unlimited_depth_on_big_folds(self: Any) -> Any`
- `test_single_tree_depths_redundant_with_none_are_removed(self: Any) -> Any`
- `test_wide_data_extends_regularisation_both_directions(self: Any) -> Any`
- `test_wide_data_drops_full_feature_bagging(self: Any) -> Any`
- `test_comfortable_data_is_left_alone(self: Any) -> Any`
- `test_every_note_cites_a_measured_number(self: Any) -> Any`
- `test_adaptation_is_deterministic(self: Any) -> Any`
- `test_auto_prefers_grid_when_the_space_fits_the_budget(self: Any) -> Any`
- `test_auto_samples_when_the_space_exceeds_the_budget(self: Any) -> Any`
- `test_explicit_grid_is_exhaustive(self: Any) -> Any`
- `test_random_with_a_covering_budget_says_so(self: Any) -> Any`
- `test_optuna_falls_back_when_not_installed(self: Any) -> Any`
- `test_none_prices_zero(self: Any) -> Any`
- `test_halving_declares_an_adaptive_schedule(self: Any) -> Any`
- `_plan(self: Any, ids: Any, n: Any = 2000, tuning: Any = 'auto', budget: Any = 25) -> Any`
- `test_fits_are_settings_times_folds_and_totals_sum(self: Any) -> Any`
- `test_a_model_without_a_grid_is_reported_not_hidden(self: Any) -> Any`
- `test_an_unknown_id_is_reported_as_custom(self: Any) -> Any`
- `test_booster_availability_is_measured_not_assumed(self: Any) -> Any`
- `test_baseline_is_flagged(self: Any) -> Any`
- `test_min_fold_matches_the_real_splitter(self: Any) -> Any`
- `test_the_seal_is_stated_with_the_training_rows(self: Any) -> Any`
- `test_trainer_shares_the_plan_functions(self: Any) -> Any`
- `_df(n: Any = 300, seed: Any = 0) -> Any`
- `test_auto_resolves_to_grid_and_the_chosen_params_come_from_the_space(self: Any) -> Any`
- `test_random_respects_the_budget(self: Any) -> Any`
- `test_no_tuning_records_no_method(self: Any) -> Any`
- `_grouped_df(n_groups: Any = 30, per: Any = 10, seed: Any = 3) -> Any`
- `test_threshold_is_in_range_and_reported(self: Any) -> Any`
- `test_threshold_never_reads_the_test_rows(self: Any) -> Any`
- `test_no_probability_model_defaults_to_half(self: Any) -> Any`
- `_frame(n: Any = 2000, seed: Any = 0) -> Any`
- `_job(df: Any = None) -> Any`
- `test_plans_the_selected_models_in_order(self: Any) -> Any`
- `test_defaults_to_the_phase2_preselection(self: Any) -> Any`
- `test_plan_prices_the_phase1_training_partition(self: Any) -> Any`
- `test_explicit_grid_applies_to_every_tunable_model(self: Any) -> Any`
- `test_none_prices_zero_fits(self: Any) -> Any`
- `test_unknown_job_404(self: Any) -> Any`
- `test_bad_target_422(self: Any) -> Any`
- `test_bogus_strategy_is_rejected_by_validation(self: Any) -> Any`
- `test_the_plan_fits_nothing(self: Any) -> Any`
- `test_catalog_offers_auto(self: Any) -> Any`
- `test_selected_models_train_with_the_planned_method(self: Any) -> Any`

#### `tests/test_ts_cleaning.py`

Time-aware cleaning (T2): gap-structured fills, Hampel + stuck-sensor outliers, disclosed suppressions, differenced-correlation evidence, and export fidelity.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `plant_frame` | `n` | `computed value` | 4 days of 15-min data: daily cycle + noise, 2 spikes, a 12-step stuck run, 7 short-gap missing cells + one 20-step outage.. |
| `upload_ts` | `df, run_stage0` | `computed value` | Supporting operation used by this module's workflow. |
| `approve_and_execute` | `jid, stage` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `active_frame` | `jid` | `computed value` | Supporting operation used by this module's workflow. |
| `TestGapProfile` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestGapProfile.test_counts_planted_runs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestGapProfile.test_clean_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestFills.test_ffill_fills_short_runs_only_and_flags` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills.test_interpolation_is_time_weighted_not_positional` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills.test_interpolation_leaves_leading_trailing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills.test_interpolation_fallback_disclosed_on_duplicate_times` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills.test_flag_missing_leaves_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFills.test_flag_columns_accumulate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestHampel` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestHampel.test_planted_spikes_flagged_smooth_signal_not` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestHampel.test_replace_action_uses_local_median_and_flags` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestHampel.test_window_from_frequency` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStuck` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStuck.test_threshold_scales_with_natural_repeats` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStuck.test_report_separates_mode_runs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStuck.test_mask_action_excludes_value` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStages.test_missing_requires_time_index_first` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_missing_requires_stage0_executed_not_just_run` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_missing_cards_cite_gap_structure` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_missing_execution_fills_short_flags_leaves_long` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_outlier_cards_and_execution` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_mode_dominant_stuck_is_review_not_repair` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_tabular_jobs_unchanged` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_correlation_diff_evidence_lowers_trend_pairs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStages.test_correlation_tabular_pairs_have_no_diff_claim` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIdentifierFix` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestIdentifierFix.test_noisy_float_is_continuous_not_identifier` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIdentifierFix.test_integer_id_still_identifier` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportFidelity` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportFidelity.test_pipeline_script_reproduces_ts_cleaning` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `plant_frame(n: Any = 384) -> Any`
- `upload_ts(df: Any, run_stage0: Any = True) -> Any`
- `approve_and_execute(jid: Any, stage: Any) -> Any`
- `active_frame(jid: Any) -> Any`
- `test_counts_planted_runs(self: Any) -> Any`
- `test_clean_column(self: Any) -> Any`
- `test_ffill_fills_short_runs_only_and_flags(self: Any) -> Any`
- `test_interpolation_is_time_weighted_not_positional(self: Any) -> Any`
- `test_interpolation_leaves_leading_trailing(self: Any) -> Any`
- `test_interpolation_fallback_disclosed_on_duplicate_times(self: Any) -> Any`
- `test_flag_missing_leaves_values(self: Any) -> Any`
- `test_flag_columns_accumulate(self: Any) -> Any`
- `test_planted_spikes_flagged_smooth_signal_not(self: Any) -> Any`
- `test_replace_action_uses_local_median_and_flags(self: Any) -> Any`
- `test_window_from_frequency(self: Any) -> Any`
- `test_threshold_scales_with_natural_repeats(self: Any) -> Any`
- `test_report_separates_mode_runs(self: Any) -> Any`
- `test_mask_action_excludes_value(self: Any) -> Any`
- `test_missing_requires_time_index_first(self: Any) -> Any`
- `test_missing_requires_stage0_executed_not_just_run(self: Any) -> Any`
- `test_missing_cards_cite_gap_structure(self: Any) -> Any`
- `test_missing_execution_fills_short_flags_leaves_long(self: Any) -> Any`
- `test_outlier_cards_and_execution(self: Any) -> Any`
- `test_mode_dominant_stuck_is_review_not_repair(self: Any) -> Any`
- `test_tabular_jobs_unchanged(self: Any) -> Any`
- `test_correlation_diff_evidence_lowers_trend_pairs(self: Any) -> Any`
- `test_correlation_tabular_pairs_have_no_diff_claim(self: Any) -> Any`
- `test_noisy_float_is_continuous_not_identifier(self: Any) -> Any`
- `test_integer_id_still_identifier(self: Any) -> Any`
- `test_pipeline_script_reproduces_ts_cleaning(self: Any, tmp_path: Any) -> Any`

#### `tests/test_ts_eval_ui.py`

T9: forecast series in the evaluation payload, the introspected input contract, and evidence-gated pruning.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_frame` | `n` | `constructed/called value` | Private helper used by this module's workflow. |
| `env` | `No external arguments` | `dict payload` | Supporting operation used by this module's workflow. |
| `TestForecastSeries` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestForecastSeries.test_series_in_evaluation` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastSeries.test_series_absent_without_forecast` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastSeries.test_thinning_keeps_endpoints` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestContract` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestContract.test_columns_dtypes_prep_importance` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestContract.test_contract_without_importance_says_how_to_get_it` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestContract.test_unknown_run_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPrune` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPrune.test_preview_is_cv_only_and_names_the_referee` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPrune.test_apply_trains_a_new_sealed_run` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPrune.test_guards` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPrune.test_unmeasured_features_never_dropped` | `No external arguments` | `None / side effect` | A feature missing from the importance list must survive pruning.. |

**Signatures**

- `_frame(n: Any = 600) -> Any`
- `env() -> Any`
- `test_series_in_evaluation(self: Any, env: Any) -> Any`
- `test_series_absent_without_forecast(self: Any, env: Any) -> Any`
- `test_thinning_keeps_endpoints(self: Any) -> Any`
- `test_columns_dtypes_prep_importance(self: Any, env: Any) -> Any`
- `test_contract_without_importance_says_how_to_get_it(self: Any, env: Any) -> Any`
- `test_unknown_run_404(self: Any) -> Any`
- `test_preview_is_cv_only_and_names_the_referee(self: Any, env: Any) -> Any`
- `test_apply_trains_a_new_sealed_run(self: Any, env: Any) -> Any`
- `test_guards(self: Any, env: Any) -> Any`
- `test_unmeasured_features_never_dropped(self: Any) -> Any`

#### `tests/test_ts_features.py`

Feature-engineering stage (T3): lag/rolling/calendar analysis, leakage-safe execution, disclosed method fallback, and export fidelity..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `cyclic_frame` | `n` | `constructed/called value` | 8 days of 15-min data: strong daily cycle + a pure-noise column.. |
| `upload_ts` | `df, run_stage0` | `computed value` | Supporting operation used by this module's workflow. |
| `approve_and_execute` | `jid, stage` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `active_frame` | `jid` | `computed value` | Supporting operation used by this module's workflow. |
| `TestCandidates` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCandidates.test_lag_candidates_include_daily_at_15min` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidates.test_weekly_needs_three_weeks` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidates.test_no_frequency_short_lags_only` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidates.test_rolling_windows_from_frequency` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCandidates.test_hourly_data_gets_daily_window_only` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLagEvidence` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestLagEvidence.test_fallback_method_is_disclosed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLagEvidence.test_band_widens_with_the_number_of_candidates` | `No external arguments` | `None / side effect` | Five candidates against a single-lag 95 % band would hand a pure-noise column a spurious lag card about one time in four.. |
| `TestLagEvidence.test_noise_yields_no_suggestions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLagEvidence.test_cyclic_signal_finds_daily_lag` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLagEvidence.test_seasonal_lag_is_not_judged_by_pacf` | `No external arguments` | `None / side effect` | Under PACF a strongly daily series scores ~0.03 at lag 96 (every intermediate lag is conditioned on), so the daily lag would never be offered — the seasonal lag must be judged by plain autocorrelation.. |
| `TestLagEvidence.test_too_short_series_says_so` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestLagEvidence.test_suggestions_capped_at_five` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCalendarParts` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCalendarParts.test_short_subdaily_span_hour_only` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCalendarParts.test_longer_spans_unlock_more` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCalendarParts.test_daily_data_gets_no_hour` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestApply.test_lags_shift_and_leading_nan` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_existing_columns_never_overwritten` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_rolling_never_sees_current_row` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_calendar_cyclical_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_calendar_requires_datetime` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApply.test_bad_params_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStage.test_requires_time_index_executed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_tabular_job_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_cards_cite_measured_evidence` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_execution_adds_columns_and_audit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_queue_lists_features_last` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportFidelity` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportFidelity.test_pipeline_script_reproduces_features` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `cyclic_frame(n: Any = 768) -> Any`
- `upload_ts(df: Any, run_stage0: Any = True) -> Any`
- `approve_and_execute(jid: Any, stage: Any) -> Any`
- `active_frame(jid: Any) -> Any`
- `test_lag_candidates_include_daily_at_15min(self: Any) -> Any`
- `test_weekly_needs_three_weeks(self: Any) -> Any`
- `test_no_frequency_short_lags_only(self: Any) -> Any`
- `test_rolling_windows_from_frequency(self: Any) -> Any`
- `test_hourly_data_gets_daily_window_only(self: Any) -> Any`
- `test_fallback_method_is_disclosed(self: Any) -> Any`
- `test_band_widens_with_the_number_of_candidates(self: Any) -> Any`
- `test_noise_yields_no_suggestions(self: Any) -> Any`
- `test_cyclic_signal_finds_daily_lag(self: Any) -> Any`
- `test_seasonal_lag_is_not_judged_by_pacf(self: Any) -> Any`
- `test_too_short_series_says_so(self: Any) -> Any`
- `test_suggestions_capped_at_five(self: Any) -> Any`
- `test_short_subdaily_span_hour_only(self: Any) -> Any`
- `test_longer_spans_unlock_more(self: Any) -> Any`
- `test_daily_data_gets_no_hour(self: Any) -> Any`
- `test_lags_shift_and_leading_nan(self: Any) -> Any`
- `test_existing_columns_never_overwritten(self: Any) -> Any`
- `test_rolling_never_sees_current_row(self: Any) -> Any`
- `test_calendar_cyclical_values(self: Any) -> Any`
- `test_calendar_requires_datetime(self: Any) -> Any`
- `test_bad_params_refused(self: Any) -> Any`
- `test_requires_time_index_executed(self: Any) -> Any`
- `test_tabular_job_refused(self: Any) -> Any`
- `test_cards_cite_measured_evidence(self: Any) -> Any`
- `test_execution_adds_columns_and_audit(self: Any) -> Any`
- `test_queue_lists_features_last(self: Any) -> Any`
- `test_pipeline_script_reproduces_features(self: Any, tmp_path: Any) -> Any`

#### `tests/test_ts_forecast.py`

Forecast mode (T7): horizon labels, purge gaps, baselines, clipping — and the seal: the preview, the tuning plan, and the run share one transform by identity, so they cannot disagree about the label or the purge..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `frame` | `n` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `spec` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestApplyForecastSpec` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestApplyForecastSpec.test_label_is_the_future_value` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApplyForecastSpec.test_unsorted_input_is_sorted_first` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApplyForecastSpec.test_noop_without_horizon` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApplyForecastSpec.test_guards` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestApplyForecastSpec.test_original_target_stays_a_feature` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPurge` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPurge.test_holdout_gap_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPurge.test_cv_folds_keep_the_gap` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPurge.test_seal_identity` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPurge.test_preview_equals_run_partitions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClipRegressor` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestClipRegressor.test_bounds_predictions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestClipRegressor.test_sklearn_clone_compatible` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestBaselines.test_cv_arithmetic_by_hand` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBaselines.test_holdout_skill_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEndToEnd` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestEndToEnd.test_report_carries_everything` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEndToEnd.test_clip_is_in_the_shipped_pipeline` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEndToEnd.test_manual_selection_keeps_baselines_sealed_then_reveals` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestEndToEnd.test_no_baselines_without_forecast` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestService` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestService.test_time_column_autofilled_for_ts_jobs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestService.test_spec_body_passthrough` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebook.test_train_horizons_curve` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `frame(n: Any = 400) -> Any`
- `spec(**kw: Any) -> Any`
- `test_label_is_the_future_value(self: Any) -> Any`
- `test_unsorted_input_is_sorted_first(self: Any) -> Any`
- `test_noop_without_horizon(self: Any) -> Any`
- `test_guards(self: Any) -> Any`
- `test_original_target_stays_a_feature(self: Any) -> Any`
- `test_holdout_gap_arithmetic(self: Any) -> Any`
- `test_cv_folds_keep_the_gap(self: Any) -> Any`
- `test_seal_identity(self: Any) -> Any`
- `test_preview_equals_run_partitions(self: Any) -> Any`
- `test_bounds_predictions(self: Any) -> Any`
- `test_sklearn_clone_compatible(self: Any) -> Any`
- `test_cv_arithmetic_by_hand(self: Any) -> Any`
- `test_holdout_skill_arithmetic(self: Any) -> Any`
- `test_report_carries_everything(self: Any) -> Any`
- `test_clip_is_in_the_shipped_pipeline(self: Any) -> Any`
- `test_manual_selection_keeps_baselines_sealed_then_reveals(self: Any) -> Any`
- `test_no_baselines_without_forecast(self: Any) -> Any`
- `test_time_column_autofilled_for_ts_jobs(self: Any) -> Any`
- `test_spec_body_passthrough(self: Any) -> Any`
- `test_train_horizons_curve(self: Any) -> Any`

#### `tests/test_ts_forecast_store.py`

Forecast store + scheduler (T8): issue/reconcile/accuracy arithmetic and the in-process loop.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_build_frame` | `n` | `constructed/called value` | Builds the payload, transformer, chart, or artifact used by the next layer. |
| `env` | `No external arguments` | `dict payload` | One TS job + forecast runs at h=1 and h=4 + a non-forecast run.. |
| `TestIssue` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestIssue.test_arithmetic_and_persistence` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIssue.test_reissue_is_idempotent` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIssue.test_non_forecast_run_refused` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIssue.test_unknown_run_404` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIssue.test_foreign_job_run_refused` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIssue.test_tabular_job_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReconcileAndAccuracy` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestReconcileAndAccuracy.test_unrealized_targets_stay_open` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReconcileAndAccuracy.test_arrival_reconciles_and_scores` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestReconcileAndAccuracy.test_trend_rule_flags_degradation` | `env` | `None / side effect` | 24 synthetic reconciled records: 18 with error 1, then 6 with error 5 → the recent-quarter rule must flag degrading.. |
| `TestReconcileAndAccuracy.test_second_issue_accumulates_lead_times` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScheduler` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestScheduler.test_lifecycle_and_honest_note` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScheduler.test_bad_runs_fail_loudly_at_start` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestScheduler.test_tick_never_raises` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebook.test_session_methods` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_build_frame(n: Any = N) -> Any`
- `env() -> Any`
- `test_arithmetic_and_persistence(self: Any, env: Any) -> Any`
- `test_reissue_is_idempotent(self: Any, env: Any) -> Any`
- `test_non_forecast_run_refused(self: Any, env: Any) -> Any`
- `test_unknown_run_404(self: Any, env: Any) -> Any`
- `test_foreign_job_run_refused(self: Any, env: Any) -> Any`
- `test_tabular_job_refused(self: Any) -> Any`
- `test_unrealized_targets_stay_open(self: Any, env: Any) -> Any`
- `test_arrival_reconciles_and_scores(self: Any, env: Any) -> Any`
- `test_trend_rule_flags_degradation(self: Any, env: Any) -> Any`
- `test_second_issue_accumulates_lead_times(self: Any, env: Any) -> Any`
- `test_lifecycle_and_honest_note(self: Any, env: Any) -> Any`
- `test_bad_runs_fail_loudly_at_start(self: Any, env: Any) -> Any`
- `test_tick_never_raises(self: Any, env: Any) -> Any`
- `test_session_methods(self: Any, env: Any) -> Any`

#### `tests/test_ts_parity.py`

T11: notebook parity wrap-up + the train-script export for FORECAST runs.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_frame` | `n` | `constructed/called value` | Private helper used by this module's workflow. |
| `env` | `tmp_path_factory` | `dict payload` | Supporting operation used by this module's workflow. |
| `TestForecastScript` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestForecastScript.test_script_is_standalone_and_forecast_aware` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastScript.test_every_number_reproduces_in_a_subprocess` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastScript.test_tampered_data_trips_the_checks` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastScript.test_missing_source_target_fails_loudly` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestForecastScript.test_non_forecast_script_unchanged` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestParity` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestParity.test_train_result_contract` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestParity.test_session_contract_and_prune` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestParity.test_phase_wrappers_pass_forecast_fields` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_frame(n: Any = 600) -> Any`
- `env(tmp_path_factory: Any) -> Any`
- `test_script_is_standalone_and_forecast_aware(self: Any, env: Any) -> Any`
- `test_every_number_reproduces_in_a_subprocess(self: Any, env: Any) -> Any`
- `test_tampered_data_trips_the_checks(self: Any, env: Any) -> Any`
- `test_missing_source_target_fails_loudly(self: Any, env: Any) -> Any`
- `test_non_forecast_script_unchanged(self: Any, env: Any) -> Any`
- `test_train_result_contract(self: Any, env: Any) -> Any`
- `test_session_contract_and_prune(self: Any, env: Any) -> Any`
- `test_phase_wrappers_pass_forecast_fields(self: Any) -> Any`

#### `tests/test_ts_physics.py`

Renewables physics pack (T5): wind shear fit + fallbacks, solar geometry, clear-sky/kt, cell temperature, QC flags, quality integration, and export fidelity.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `TestWindShear` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestWindShear.test_two_height_fit_recovers_planted_alpha` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_alpha_clamped_to_physical_band` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_calm_rows_fall_back_with_method` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_degenerate_layer_falls_back` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_hub_between_heights_log_interp` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_single_height_fixed_alpha` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindShear.test_measurement_at_hub_passthrough` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindFeatures` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestWindFeatures.test_density_and_specific_power` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestWindFeatures.test_region_flags` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSolar.test_equator_equinox_noon_is_overhead` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar.test_midnight_is_below_horizon` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar.test_naive_timestamps_require_offset` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar.test_haurwitz_zero_at_night_positive_at_day` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar.test_kt_only_defined_with_sun_up` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSolar.test_cell_temp_noct_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUnits` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestUnits.test_temperature_magnitude_detection` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestUnits.test_pressure_magnitude_detection` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQC` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestQC.test_flags_never_alter_values` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQC.test_missing_prerequisite_degrades_with_reason` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `wind_frame` | `n` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `upload_ts` | `df` | `computed value` | Supporting operation used by this module's workflow. |
| `approve_execute` | `jid, stage` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestStage` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestStage.test_unconfigured_and_bad_domain_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_solar_needs_coordinates_and_clock` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_wind_cards_and_execution` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_stored_config_reused_on_empty_body` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_column_override_validated` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestStage.test_tabular_job_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookAndQuality` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebookAndQuality.test_session_physics_apply` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebookAndQuality.test_quality_counts_implausible_flags` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExportFidelity` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExportFidelity.test_pipeline_script_reproduces_physics` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_two_height_fit_recovers_planted_alpha(self: Any) -> Any`
- `test_alpha_clamped_to_physical_band(self: Any) -> Any`
- `test_calm_rows_fall_back_with_method(self: Any) -> Any`
- `test_degenerate_layer_falls_back(self: Any) -> Any`
- `test_hub_between_heights_log_interp(self: Any) -> Any`
- `test_single_height_fixed_alpha(self: Any) -> Any`
- `test_measurement_at_hub_passthrough(self: Any) -> Any`
- `test_density_and_specific_power(self: Any) -> Any`
- `test_region_flags(self: Any) -> Any`
- `test_equator_equinox_noon_is_overhead(self: Any) -> Any`
- `test_midnight_is_below_horizon(self: Any) -> Any`
- `test_naive_timestamps_require_offset(self: Any) -> Any`
- `test_haurwitz_zero_at_night_positive_at_day(self: Any) -> Any`
- `test_kt_only_defined_with_sun_up(self: Any) -> Any`
- `test_cell_temp_noct_arithmetic(self: Any) -> Any`
- `test_temperature_magnitude_detection(self: Any) -> Any`
- `test_pressure_magnitude_detection(self: Any) -> Any`
- `test_flags_never_alter_values(self: Any) -> Any`
- `test_missing_prerequisite_degrades_with_reason(self: Any) -> Any`
- `wind_frame(n: Any = 384) -> Any`
- `upload_ts(df: Any) -> Any`
- `approve_execute(jid: Any, stage: Any = 'ts_physics') -> Any`
- `test_unconfigured_and_bad_domain_refused(self: Any) -> Any`
- `test_solar_needs_coordinates_and_clock(self: Any) -> Any`
- `test_wind_cards_and_execution(self: Any) -> Any`
- `test_stored_config_reused_on_empty_body(self: Any) -> Any`
- `test_column_override_validated(self: Any) -> Any`
- `test_tabular_job_refused(self: Any) -> Any`
- `test_session_physics_apply(self: Any) -> Any`
- `test_quality_counts_implausible_flags(self: Any) -> Any`
- `test_pipeline_script_reproduces_physics(self: Any, tmp_path: Any) -> Any`

#### `tests/test_ts_quality.py`

Time-series quality score (T4): 7 fixed-weight dimensions, arithmetic visible and exact.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_points` | `q, prefix` | `constructed/called value` | Private helper used by this module's workflow. |
| `clean_frame` | `n` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestWeights` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestWeights.test_weights_are_the_locked_design` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestDimensions.test_clean_series_scores_100_with_all_dims_listed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_arithmetic_always_adds_up` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_gap_deduction_matches_hand_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_outage_rows_count_as_time_steps_not_cells` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_partial_nan_rows_count_as_cells` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_integrity_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_engineered_columns_are_excluded_and_disclosed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_spike_raises_outlier_dim_and_repair_clears_it` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_mode_value_runs_not_counted_as_stuck` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_irregular_series_loses_frequency_not_completeness` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_short_span_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_type_mismatch_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_no_time_axis_fails_the_temporal_dimensions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDimensions.test_score_never_negative` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIntegration` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestIntegration._upload` | `df, dataset_type` | `computed value` | Private helper used by this module's workflow. |
| `TestIntegration.test_profile_uses_ts_scoring` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIntegration.test_tabular_profile_untouched` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIntegration.test_view_and_baseline_track_cleaning` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestIntegration.test_comparison_scores_both_sides_ts` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_points(q: Any, prefix: Any) -> Any`
- `clean_frame(n: Any = 384) -> Any`
- `test_weights_are_the_locked_design(self: Any) -> Any`
- `test_clean_series_scores_100_with_all_dims_listed(self: Any) -> Any`
- `test_arithmetic_always_adds_up(self: Any) -> Any`
- `test_gap_deduction_matches_hand_arithmetic(self: Any) -> Any`
- `test_outage_rows_count_as_time_steps_not_cells(self: Any) -> Any`
- `test_partial_nan_rows_count_as_cells(self: Any) -> Any`
- `test_integrity_arithmetic(self: Any) -> Any`
- `test_engineered_columns_are_excluded_and_disclosed(self: Any) -> Any`
- `test_spike_raises_outlier_dim_and_repair_clears_it(self: Any) -> Any`
- `test_mode_value_runs_not_counted_as_stuck(self: Any) -> Any`
- `test_irregular_series_loses_frequency_not_completeness(self: Any) -> Any`
- `test_short_span_arithmetic(self: Any) -> Any`
- `test_type_mismatch_arithmetic(self: Any) -> Any`
- `test_no_time_axis_fails_the_temporal_dimensions(self: Any) -> Any`
- `test_score_never_negative(self: Any) -> Any`
- `_upload(df: Any, dataset_type: Any = 'time_series') -> Any`
- `test_profile_uses_ts_scoring(self: Any) -> Any`
- `test_tabular_profile_untouched(self: Any) -> Any`
- `test_view_and_baseline_track_cleaning(self: Any) -> Any`
- `test_comparison_scores_both_sides_ts(self: Any) -> Any`

#### `tests/test_ts_templates.py`

Deliverable templates (T10): validation, rendering arithmetic, forecast joins with permanent PREDICTED marking, future-row appending, presets..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `env` | `No external arguments` | `dict payload` | Supporting operation used by this module's workflow. |
| `TestValidation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestValidation.test_unknown_source_refused` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidation.test_block_needs_15min_output` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidation.test_duplicate_output_names_refused` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidation.test_unknown_forecast_run_refused` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidation.test_tabular_job_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestValidation.test_forecast_latest_resolves_to_run_with_records` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestRender.test_sldc_schedule_shape_and_arithmetic` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_predicted_marking_is_permanent` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_future_rows_appended_and_disclosed` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_csv_manifest_readable_by_pandas` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_hourly_mean_arithmetic` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_daily_sum_method` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_tz_offset_shifts_and_discloses` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestRender.test_unknown_template_404` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPresets` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPresets.test_presets_generated_from_this_jobs_columns` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPresets.test_presets_are_valid_templates` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebook.test_session_roundtrip` | `env` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `env() -> Any`
- `test_unknown_source_refused(self: Any, env: Any) -> Any`
- `test_block_needs_15min_output(self: Any, env: Any) -> Any`
- `test_duplicate_output_names_refused(self: Any, env: Any) -> Any`
- `test_unknown_forecast_run_refused(self: Any, env: Any) -> Any`
- `test_tabular_job_refused(self: Any) -> Any`
- `test_forecast_latest_resolves_to_run_with_records(self: Any, env: Any) -> Any`
- `test_sldc_schedule_shape_and_arithmetic(self: Any, env: Any) -> Any`
- `test_predicted_marking_is_permanent(self: Any, env: Any) -> Any`
- `test_future_rows_appended_and_disclosed(self: Any, env: Any) -> Any`
- `test_csv_manifest_readable_by_pandas(self: Any, env: Any) -> Any`
- `test_hourly_mean_arithmetic(self: Any, env: Any) -> Any`
- `test_daily_sum_method(self: Any, env: Any) -> Any`
- `test_tz_offset_shifts_and_discloses(self: Any, env: Any) -> Any`
- `test_unknown_template_404(self: Any, env: Any) -> Any`
- `test_presets_generated_from_this_jobs_columns(self: Any, env: Any) -> Any`
- `test_presets_are_valid_templates(self: Any, env: Any) -> Any`
- `test_session_roundtrip(self: Any, env: Any) -> Any`

#### `tests/test_ts_weather.py`

Farm layout + weather connectors (T6).

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `stub_http` | `monkeypatch` | `computed value, dict payload` | Supporting operation used by this module's workflow. |
| `ts_job` | `n` | `computed value` | Supporting operation used by this module's workflow. |
| `TestFarm` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestFarm.test_summary_arithmetic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFarm.test_validation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFarm.test_store_and_get` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFarm.test_get_without_farm_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFarm.test_tabular_job_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestFetch.test_archive_is_default_host` | `stub_http` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_live_host_on_request` | `stub_http` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_capacity_weighted_aggregate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_clock_conversion_and_match_rate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_naive_clock_requires_offset` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_snapped_coordinates_disclosed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_interpolation_note_recorded` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_duplicate_fetch_refused` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_undo_removes_weather` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_single_site_fallback_from_physics` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_no_farm_no_physics_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_many_assets_suppress_per_asset_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestFetch.test_audit_log_and_export_gap` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBilinear` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestBilinear.test_center_and_corners` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBilinear.test_outside_grid_clamps` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBilinear.test_nan_corner_renormalises` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestBilinear.test_eccodes_guard_names_the_extra` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestNotebook.test_session_farm_and_weather` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestNotebook.test_session_weather_merge_false_returns_frame` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `stub_http(monkeypatch: Any) -> Any`
- `ts_job(n: Any = 96) -> Any`
- `test_summary_arithmetic(self: Any) -> Any`
- `test_validation(self: Any) -> Any`
- `test_store_and_get(self: Any) -> Any`
- `test_get_without_farm_404(self: Any) -> Any`
- `test_tabular_job_refused(self: Any) -> Any`
- `test_archive_is_default_host(self: Any, stub_http: Any) -> Any`
- `test_live_host_on_request(self: Any, stub_http: Any) -> Any`
- `test_capacity_weighted_aggregate(self: Any) -> Any`
- `test_clock_conversion_and_match_rate(self: Any) -> Any`
- `test_naive_clock_requires_offset(self: Any) -> Any`
- `test_snapped_coordinates_disclosed(self: Any) -> Any`
- `test_interpolation_note_recorded(self: Any) -> Any`
- `test_duplicate_fetch_refused(self: Any) -> Any`
- `test_undo_removes_weather(self: Any) -> Any`
- `test_single_site_fallback_from_physics(self: Any) -> Any`
- `test_no_farm_no_physics_422(self: Any) -> Any`
- `test_many_assets_suppress_per_asset_columns(self: Any) -> Any`
- `test_audit_log_and_export_gap(self: Any) -> Any`
- `test_center_and_corners(self: Any) -> Any`
- `test_outside_grid_clamps(self: Any) -> Any`
- `test_nan_corner_renormalises(self: Any) -> Any`
- `test_eccodes_guard_names_the_extra(self: Any) -> Any`
- `test_session_farm_and_weather(self: Any) -> Any`
- `test_session_weather_merge_false_returns_frame(self: Any) -> Any`

#### `tests/test_ui_checks.py`

Run the Node-based workbench UI checks as part of the suite.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_run` | `script` | `None / side effect` | Private helper used by this module's workflow. |
| `test_workbench_ui_checks` | `No external arguments` | `None / side effect` | Time-series panels + the expression tab's inspect→approve flow.. |
| `test_visualize_chart_checks` | `No external arguments` | `None / side effect` | The Visualize/metrics chart code, executed against a stubbed Plotly — plus a parse check over the whole page script.. |
| `test_theme_contrast_checks` | `No external arguments` | `None / side effect` | WCAG contrast for every token pair the page paints, in both themes, plus adjacent-pair separation for the two categorical chart palettes.. |
| `test_expression_decision_checks` | `No external arguments` | `None / side effect` | The Expression tab's real renderers: every result ends with an explicit approve-or-decline, and approval only sits next to a visible before/after.. |
| `test_timesfm_ui_checks` | `No external arguments` | `None / side effect` | The Forecast · TimesFM tab and the store comparison chart: real renderers against fixtures — every result ends with export/issue/discard, the dataset is never a destination, negative skill stays negative.. |

**Signatures**

- `_run(script: Path) -> Any`
- `test_workbench_ui_checks() -> Any`
- `test_visualize_chart_checks() -> Any`
- `test_theme_contrast_checks() -> Any`
- `test_expression_decision_checks() -> Any`
- `test_timesfm_ui_checks() -> Any`

#### `tests/test_viz_chart_kinds.py`

The chart kinds behind the Visualize & metrics section: multi-series time line, share (donut) and cumulative distribution — including the guards that keep each one honest..

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `jid` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `chart` | `j, spec` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestMultiLine` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestMultiLine.test_several_series_share_one_axis` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMultiLine.test_incomparable_scales_are_called_out` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMultiLine.test_comparable_scales_get_no_warning` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMultiLine.test_guards` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestShare` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestShare.test_tail_is_folded_not_dropped` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestShare.test_no_fold_when_everything_fits` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCdf` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCdf.test_reads_real_quantiles` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCdf.test_non_numeric_refused` | `jid` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `jid() -> Any`
- `chart(j: Any, spec: Any) -> Any`
- `test_several_series_share_one_axis(self: Any, jid: Any) -> Any`
- `test_incomparable_scales_are_called_out(self: Any, jid: Any) -> Any`
- `test_comparable_scales_get_no_warning(self: Any, jid: Any) -> Any`
- `test_guards(self: Any, jid: Any) -> Any`
- `test_tail_is_folded_not_dropped(self: Any, jid: Any) -> Any`
- `test_no_fold_when_everything_fits(self: Any, jid: Any) -> Any`
- `test_reads_real_quantiles(self: Any, jid: Any) -> Any`
- `test_non_numeric_refused(self: Any, jid: Any) -> Any`

#### `tests/test_week1.py`

Week 1 tests: verify the app boots, health works, and upload works.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_root` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_health` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_upload_csv_success` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_upload_finance_domain` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_upload_rejects_bad_extension` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_upload_rejects_empty_file` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_get_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_root() -> Any`
- `test_health() -> Any`
- `test_upload_csv_success() -> Any`
- `test_upload_finance_domain() -> Any`
- `test_upload_rejects_bad_extension() -> Any`
- `test_upload_rejects_empty_file() -> Any`
- `test_get_unknown_job_404() -> Any`

#### `tests/test_week10.py`

Week 10 tests: the HITL queue summary endpoint and the review UI route.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_upload_profile` | `csv` | `str` | Private helper used by this module's workflow. |
| `test_review_ui_served` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_workbench_ui_served` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_root_advertises_workbench_ui` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_root_advertises_review_ui` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_queue_summary_empty` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_queue_summary_after_stage` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_queue_summary_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_queue_counts_reflect_resolution` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_upload_profile(csv: bytes) -> str`
- `test_review_ui_served() -> Any`
- `test_workbench_ui_served() -> Any`
- `test_root_advertises_workbench_ui() -> Any`
- `test_root_advertises_review_ui() -> Any`
- `test_queue_summary_empty() -> Any`
- `test_queue_summary_after_stage() -> Any`
- `test_queue_summary_unknown_job_404() -> Any`
- `test_queue_counts_reflect_resolution() -> Any`

#### `tests/test_week11.py`

Week 11 tests: the export engine (clean data, audit report, pipeline code) and that the generated pipeline script actually reproduces the cleaning.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_run_full_missing_value_flow` | `No external arguments` | `str` | Upload a CSV with missing values, profile, run + execute missing_values.. |
| `test_export_clean_csv` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_clean_parquet` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_data_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_audit_report` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_pipeline_code` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_generated_pipeline_reproduces_cleaning` | `No external arguments` | `None / side effect` | Execute the generated script's logic on fresh data and verify it cleans.. |

**Signatures**

- `_run_full_missing_value_flow() -> str`
- `test_export_clean_csv() -> Any`
- `test_export_clean_parquet() -> Any`
- `test_export_data_unknown_job_404() -> Any`
- `test_export_audit_report() -> Any`
- `test_export_pipeline_code() -> Any`
- `test_generated_pipeline_reproduces_cleaning() -> Any`

#### `tests/test_week12.py`

Week 12 tests: hardening + integration.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_upload` | `csv, name, domain` | `str` | Private helper used by this module's workflow. |
| `_resolve_all_pending` | `job_id, stage` | `None / side effect` | Resolves configuration or a reference to its concrete value. |
| `_realistic_csv` | `No external arguments` | `bytes` | A small but varied dataset: numeric, categorical, ordinal, missing, outlier.. |
| `test_full_pipeline_end_to_end` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_pipeline_with_overrides_and_skips` | `No external arguments` | `None / side effect` | The pipeline must also hold together when the human overrides/skips.. |
| `test_single_column_file` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_single_row_file` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_all_missing_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_before_upload_is_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_stage_before_profile_fails_cleanly` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_execute_unknown_stage_or_job` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_export_before_cleaning_returns_raw` | `No external arguments` | `None / side effect` | Exporting before any stage runs should give back the raw data, not crash.. |
| `test_bad_format_param_rejected` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_duplicate_upload_gets_distinct_jobs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_unknown_decision_action_is_safe` | `No external arguments` | `None / side effect` | Overriding with a nonsense action must not crash execution.. |
| `test_version_is_stable` | `No external arguments` | `None / side effect` | The API reports the version the package is built with — one number, stated once in pyproject.toml and once in settings, and they must agree — and a stable release carries no beta/rc suffix.. |
| `test_health_ok` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_root_reports_max_upload_mb` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_comparison_before_cleaning` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_comparison_after_cleaning_shows_changes` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_comparison_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_root_reports_effective_upload_limit` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_system_limits_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_root_reports_memory_limits` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_register_dataframe_no_upload` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_session_current_round_trips` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_system_llm_endpoint_lists_five_providers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_llm_configure_rejects_unknown_provider` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_llm_configure_rejects_empty_key` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_llm_configure_disable_succeeds` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_notebook_set_api_key_helper_exists` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_upload(csv: bytes, name: str = 'data.csv', domain: str = 'general') -> str`
- `_resolve_all_pending(job_id: str, stage: str) -> Any`
- `_realistic_csv() -> bytes`
- `test_full_pipeline_end_to_end() -> Any`
- `test_pipeline_with_overrides_and_skips() -> Any`
- `test_single_column_file() -> Any`
- `test_single_row_file() -> Any`
- `test_all_missing_column() -> Any`
- `test_profile_before_upload_is_404() -> Any`
- `test_stage_before_profile_fails_cleanly() -> Any`
- `test_execute_unknown_stage_or_job() -> Any`
- `test_export_before_cleaning_returns_raw() -> Any`
- `test_bad_format_param_rejected() -> Any`
- `test_duplicate_upload_gets_distinct_jobs() -> Any`
- `test_unknown_decision_action_is_safe() -> Any`
- `test_version_is_stable() -> Any`
- `test_health_ok() -> Any`
- `test_root_reports_max_upload_mb() -> Any`
- `test_comparison_before_cleaning() -> Any`
- `test_comparison_after_cleaning_shows_changes() -> Any`
- `test_comparison_unknown_job_404() -> Any`
- `test_root_reports_effective_upload_limit() -> Any`
- `test_system_limits_endpoint() -> Any`
- `test_root_reports_memory_limits() -> Any`
- `test_notebook_register_dataframe_no_upload() -> Any`
- `test_notebook_session_current_round_trips() -> Any`
- `test_system_llm_endpoint_lists_five_providers() -> Any`
- `test_llm_configure_rejects_unknown_provider() -> Any`
- `test_llm_configure_rejects_empty_key() -> Any`
- `test_llm_configure_disable_succeeds() -> Any`
- `test_notebook_set_api_key_helper_exists() -> Any`

#### `tests/test_week13.py`

Week 13 (Part A) tests: live dataset view + undo/redo versioning.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `_upload` | `csv, name` | `str` | Private helper used by this module's workflow. |
| `_csv_with_missing` | `No external arguments` | `bytes` | Private helper used by this module's workflow. |
| `_run_execute` | `job_id, stage` | `constructed/called value` | Private helper used by this module's workflow. |
| `test_view_returns_raw_at_version_zero` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_view_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_view_paging_window_and_load_more` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_execute_advances_active_version` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_undo_redo_moves_pointer_and_view` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_undo_at_origin_is_safe` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_redo_with_nothing_ahead_is_safe` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_new_change_after_undo_discards_forward_history` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_forward_discard_with_two_reliable_commits` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_numeric_csv` | `No external arguments` | `bytes` | Private helper used by this module's workflow. |
| `_ready_job` | `No external arguments` | `str` | Reads and normalizes input data or persisted state. |
| `test_transform_operations_listed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_preset_math_creates_column_and_version` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_rename_then_undo` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_filter_rows_changes_rowcount` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_expression_valid` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_expression_blocks_malicious` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_unknown_operation_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_transform_then_export_reflects_change` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_drop_column_decision_on_card` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_batch_transform_multi_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_batch_is_single_undoable_version` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_batch_unknown_op_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_ai_propose_graceful_without_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_ai_propose_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_view_includes_quality_fields` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_ai_advise_graceful_without_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_ai_advise_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_extract_number_from_text_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expression_rejects_assignment_with_hint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_regex_replace_operation` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_dataframe_can_skip_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_house_csv` | `No external arguments` | `bytes` | Private helper used by this module's workflow. |
| `_viz_job` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `test_viz_columns_splits_numeric_categorical` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_metric_counts_condition` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_metric_blocks_malicious` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_chart_histogram` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_chart_bar` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_chart_scatter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_chart_unknown_column_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_compare_raw_vs_current` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_ask_graceful_without_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_viz_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_filter_expr_removes_rows_by_condition` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_filter_expr_keep_mode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_filter_expr_blocks_malicious` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_assistant_graceful_without_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_assistant_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_chat_transform_graceful_without_llm` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_chat_transform_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_chat_preview_helpers_produce_before_after` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_dashboard_endpoint_returns_kpis_and_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_dashboard_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_drift_compare_endpoint_detects_shift` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_launch_file_reads_csv_with_non_utf8_encoding` | `tmp_path` | `None / side effect` | Regression: prepro_auto.launch_file must handle Latin-1 / cp1252 CSVs that pd.read_csv() would crash on by default. |
| `test_launch_file_rejects_pdf_with_clear_message` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_launch_file_rejects_missing_file` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_launch_file_rejects_unknown_extension` | `tmp_path` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_upload_pdf_gives_helpful_error_message` | `No external arguments` | `None / side effect` | Regression: uploading a PDF should return a clear, actionable message pointing the user at pdfplumber/camelot, not just 'unsupported type'.. |
| `test_upload_docx_gives_helpful_error_message` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `_upload(csv: bytes, name: Any = 'data.csv') -> str`
- `_csv_with_missing() -> bytes`
- `_run_execute(job_id: Any, stage: Any) -> Any`
- `test_view_returns_raw_at_version_zero() -> Any`
- `test_view_unknown_job_404() -> Any`
- `test_view_paging_window_and_load_more() -> Any`
- `test_execute_advances_active_version() -> Any`
- `test_undo_redo_moves_pointer_and_view() -> Any`
- `test_undo_at_origin_is_safe() -> Any`
- `test_redo_with_nothing_ahead_is_safe() -> Any`
- `test_new_change_after_undo_discards_forward_history() -> Any`
- `test_forward_discard_with_two_reliable_commits() -> Any`
- `_numeric_csv() -> bytes`
- `_ready_job() -> str`
- `test_transform_operations_listed() -> Any`
- `test_transform_preset_math_creates_column_and_version() -> Any`
- `test_transform_rename_then_undo() -> Any`
- `test_transform_filter_rows_changes_rowcount() -> Any`
- `test_transform_expression_valid() -> Any`
- `test_transform_expression_blocks_malicious() -> Any`
- `test_transform_unknown_operation_422() -> Any`
- `test_transform_then_export_reflects_change() -> Any`
- `test_drop_column_decision_on_card() -> Any`
- `test_batch_transform_multi_column() -> Any`
- `test_batch_is_single_undoable_version() -> Any`
- `test_batch_unknown_op_422() -> Any`
- `test_ai_propose_graceful_without_llm() -> Any`
- `test_ai_propose_unknown_job_404() -> Any`
- `test_view_includes_quality_fields() -> Any`
- `test_ai_advise_graceful_without_llm() -> Any`
- `test_ai_advise_unknown_job_404() -> Any`
- `test_extract_number_from_text_column() -> Any`
- `test_expression_rejects_assignment_with_hint() -> Any`
- `test_regex_replace_operation() -> Any`
- `test_profile_dataframe_can_skip_llm() -> Any`
- `_house_csv() -> bytes`
- `_viz_job() -> str`
- `test_viz_columns_splits_numeric_categorical() -> Any`
- `test_viz_metric_counts_condition() -> Any`
- `test_viz_metric_blocks_malicious() -> Any`
- `test_viz_chart_histogram() -> Any`
- `test_viz_chart_bar() -> Any`
- `test_viz_chart_scatter() -> Any`
- `test_viz_chart_unknown_column_422() -> Any`
- `test_viz_compare_raw_vs_current() -> Any`
- `test_viz_ask_graceful_without_llm() -> Any`
- `test_viz_unknown_job_404() -> Any`
- `test_filter_expr_removes_rows_by_condition() -> Any`
- `test_filter_expr_keep_mode() -> Any`
- `test_filter_expr_blocks_malicious() -> Any`
- `test_assistant_graceful_without_llm() -> Any`
- `test_assistant_unknown_job_404() -> Any`
- `test_chat_transform_graceful_without_llm() -> Any`
- `test_chat_transform_unknown_job_404() -> Any`
- `test_chat_preview_helpers_produce_before_after() -> Any`
- `test_dashboard_endpoint_returns_kpis_and_columns() -> Any`
- `test_dashboard_unknown_job_404() -> Any`
- `test_drift_compare_endpoint_detects_shift() -> Any`
- `test_launch_file_reads_csv_with_non_utf8_encoding(tmp_path: Any) -> Any`
- `test_launch_file_rejects_pdf_with_clear_message(tmp_path: Any) -> Any`
- `test_launch_file_rejects_missing_file() -> Any`
- `test_launch_file_rejects_unknown_extension(tmp_path: Any) -> Any`
- `test_upload_pdf_gives_helpful_error_message() -> Any`
- `test_upload_docx_gives_helpful_error_message() -> Any`

#### `tests/test_week2.py`

Week 2 tests: file reading, dataset inspection, and the preview endpoint.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_read_csv_basic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_csv_semicolon_delimiter` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_csv_single_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_csv_single_column_preserves_missing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_csv_strips_column_whitespace` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_json_array` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_json_lines` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_parquet_roundtrip` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_unsupported_extension_raises` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_read_empty_rows_raises` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_inspect_handles_nan_and_numpy_types` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_preview_endpoint_end_to_end` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_preview_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_read_csv_basic() -> Any`
- `test_read_csv_semicolon_delimiter() -> Any`
- `test_read_csv_single_column() -> Any`
- `test_read_csv_single_column_preserves_missing() -> Any`
- `test_read_csv_strips_column_whitespace() -> Any`
- `test_read_json_array() -> Any`
- `test_read_json_lines() -> Any`
- `test_read_parquet_roundtrip() -> Any`
- `test_read_unsupported_extension_raises() -> Any`
- `test_read_empty_rows_raises() -> Any`
- `test_inspect_handles_nan_and_numpy_types() -> Any`
- `test_preview_endpoint_end_to_end() -> Any`
- `test_preview_unknown_job_404() -> Any`

#### `tests/test_week3.py`

Week 3 tests: type inference, profiler, quality score, and profile endpoint.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_infer_boolean` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_numeric_continuous` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_numeric_discrete` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_email` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_datetime` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_identifier_string` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_free_text` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_categorical` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_infer_empty_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_column_missing_rate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_numeric_stats_present` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_dataframe_full` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_quality_score_penalises_missing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_quality_score_penalises_empty_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_endpoint_sync` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_unknown_job_404` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_infer_boolean() -> Any`
- `test_infer_numeric_continuous() -> Any`
- `test_infer_numeric_discrete() -> Any`
- `test_infer_email() -> Any`
- `test_infer_datetime() -> Any`
- `test_infer_identifier_string() -> Any`
- `test_infer_free_text() -> Any`
- `test_infer_categorical() -> Any`
- `test_infer_empty_column() -> Any`
- `test_profile_column_missing_rate() -> Any`
- `test_profile_numeric_stats_present() -> Any`
- `test_profile_dataframe_full() -> Any`
- `test_quality_score_penalises_missing() -> Any`
- `test_quality_score_penalises_empty_columns() -> Any`
- `test_profile_endpoint_sync() -> Any`
- `test_profile_unknown_job_404() -> Any`

#### `tests/test_week4.py`

Week 4 tests: column-name expansion, semantic enrichment, type correction.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_expand_exact_dob` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expand_handles_separators_and_case` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expand_token_wise` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_expand_unknown_returns_none` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_enrich_adds_expanded_name` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_votes_not_misclassified_as_id` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_numeric_named_id_becomes_identifier` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_enrich_sets_ordinal_defaults` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_breakdown_uses_refined_types` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_profile_endpoint_includes_expanded_names` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_expand_exact_dob() -> Any`
- `test_expand_handles_separators_and_case() -> Any`
- `test_expand_token_wise() -> Any`
- `test_expand_unknown_returns_none() -> Any`
- `test_enrich_adds_expanded_name() -> Any`
- `test_votes_not_misclassified_as_id() -> Any`
- `test_numeric_named_id_becomes_identifier() -> Any`
- `test_enrich_sets_ordinal_defaults() -> Any`
- `test_profile_breakdown_uses_refined_types() -> Any`
- `test_profile_endpoint_includes_expanded_names() -> Any`

#### `tests/test_week5.py`

Week 5 tests: missing-value mechanism detection, strategy recommendation, DecisionCard creation, and the approve/override/skip endpoints.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_detect_no_missing_is_mcar` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_mar_when_correlated` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_mcar_random` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recommend_drop_for_high_missing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recommend_knn_for_low_missing_numeric` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recommend_mode_for_categorical` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_recommendation_has_alternatives_and_impact` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_analyze_skips_complete_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_upload_and_profile` | `csv` | `str` | Private helper used by this module's workflow. |
| `test_missing_value_stage_creates_cards` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_decision_approve_override_skip` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_list_decisions_filter_by_status` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_detect_no_missing_is_mcar() -> Any`
- `test_detect_mar_when_correlated() -> Any`
- `test_detect_mcar_random() -> Any`
- `test_recommend_drop_for_high_missing() -> Any`
- `test_recommend_knn_for_low_missing_numeric() -> Any`
- `test_recommend_mode_for_categorical() -> Any`
- `test_recommendation_has_alternatives_and_impact() -> Any`
- `test_analyze_skips_complete_columns() -> Any`
- `_upload_and_profile(csv: bytes) -> str`
- `test_missing_value_stage_creates_cards() -> Any`
- `test_decision_approve_override_skip() -> Any`
- `test_list_decisions_filter_by_status() -> Any`

#### `tests/test_week6.py`

Week 6 tests: imputation execution, snapshots, and the audit log.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_apply_median_fill` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_mode_fill` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_drop_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_indicator_plus_fill` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_knn_fills_numeric` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_mice_fills_numeric` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_action_on_missing_column_is_safe` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_upload_profile_stage` | `csv` | `str` | Private helper used by this module's workflow. |
| `test_execute_stage_end_to_end` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_execute_without_decisions_fails_cleanly` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_apply_median_fill() -> Any`
- `test_apply_mode_fill() -> Any`
- `test_apply_drop_column() -> Any`
- `test_apply_indicator_plus_fill() -> Any`
- `test_apply_knn_fills_numeric() -> Any`
- `test_apply_mice_fills_numeric() -> Any`
- `test_apply_action_on_missing_column_is_safe() -> Any`
- `_upload_profile_stage(csv: bytes) -> str`
- `test_execute_stage_end_to_end() -> Any`
- `test_execute_without_decisions_fails_cleanly() -> Any`

#### `tests/test_week7.py`

Week 7 tests: univariate + multivariate outlier detection, classification, the cap_outliers / drop_outlier_rows actions, and the outlier stage endpoint.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_iqr_bounds_basic` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_modified_zscore_flags_extreme` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_univariate_finds_outlier` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_univariate_clean_column_returns_none` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_extreme_typo_classified_data_error` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_multivariate_flags_weird_combo` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_multivariate_too_few_columns_none` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_cap_outliers_action` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_drop_outlier_rows_action` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_outlier_stage_creates_cards` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_outlier_stage_without_profile_fails` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_iqr_bounds_basic() -> Any`
- `test_modified_zscore_flags_extreme() -> Any`
- `test_detect_univariate_finds_outlier() -> Any`
- `test_detect_univariate_clean_column_returns_none() -> Any`
- `test_extreme_typo_classified_data_error() -> Any`
- `test_detect_multivariate_flags_weird_combo() -> Any`
- `test_detect_multivariate_too_few_columns_none() -> Any`
- `test_cap_outliers_action() -> Any`
- `test_drop_outlier_rows_action() -> Any`
- `test_outlier_stage_creates_cards() -> Any`
- `test_outlier_stage_without_profile_fails() -> Any`

#### `tests/test_week8.py`

Week 8 tests: scaler selection (normality-driven), scaling execution, correlation pairs, and leakage detection.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_gaussian_detection_on_normal` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_gaussian_detection_on_skewed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_select_standard_for_gaussian` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_select_boxcox_for_positive_skewed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_select_none_for_binary` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_select_robust_for_outlier_heavy` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_standard_scaling` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_minmax_scaling` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_log1p_scaling` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_find_correlated_pairs` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_constant_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_detect_target_leak` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_upload_profile` | `csv` | `str` | Private helper used by this module's workflow. |
| `test_scaling_stage_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_correlation_stage_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_gaussian_detection_on_normal() -> Any`
- `test_gaussian_detection_on_skewed() -> Any`
- `test_select_standard_for_gaussian() -> Any`
- `test_select_boxcox_for_positive_skewed() -> Any`
- `test_select_none_for_binary() -> Any`
- `test_select_robust_for_outlier_heavy() -> Any`
- `test_apply_standard_scaling() -> Any`
- `test_apply_minmax_scaling() -> Any`
- `test_apply_log1p_scaling() -> Any`
- `test_find_correlated_pairs() -> Any`
- `test_detect_constant_column() -> Any`
- `test_detect_target_leak() -> Any`
- `_upload_profile(csv: bytes) -> str`
- `test_scaling_stage_endpoint() -> Any`
- `test_correlation_stage_endpoint() -> Any`

#### `tests/test_week9.py`

Week 9 tests: encoding selection (cardinality routing + ordinal), encoding execution (label/ordinal/one-hot/frequency/target), and the stage endpoint.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `test_boolean_gets_label` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_ordinal_gets_ordinal_encoding` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_low_cardinality_gets_onehot` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_medium_cardinality_gets_frequency_without_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_medium_cardinality_gets_target_with_target` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_high_cardinality_gets_frequency` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_free_text_skipped` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_label_encode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_ordinal_encode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_onehot_encode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_frequency_encode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_apply_target_encode` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `test_encoding_stage_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |

**Signatures**

- `test_boolean_gets_label() -> Any`
- `test_ordinal_gets_ordinal_encoding() -> Any`
- `test_low_cardinality_gets_onehot() -> Any`
- `test_medium_cardinality_gets_frequency_without_target() -> Any`
- `test_medium_cardinality_gets_target_with_target() -> Any`
- `test_high_cardinality_gets_frequency() -> Any`
- `test_free_text_skipped() -> Any`
- `test_apply_label_encode() -> Any`
- `test_apply_ordinal_encode() -> Any`
- `test_apply_onehot_encode() -> Any`
- `test_apply_frequency_encode() -> Any`
- `test_apply_target_encode() -> Any`
- `test_encoding_stage_endpoint() -> Any`

#### `tests/test_workbench_quality.py`

The developer-facing surfaces: the expression sandbox, the visualization toolkit, decision-card confidence, the quality score, and the model recommendation.

| Callable | Inputs | Output | Processing responsibility |
|---|---|---|---|
| `frame` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas` (class) | Constructor fields / methods below | Instance | The blacklist used to reject ordinary, safe pandas. |
| `TestSandboxAcceptsRealPandas.test_keyword_arguments_are_allowed` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas.test_clip_with_kwargs` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas.test_column_names_containing_blocked_words` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas.test_string_methods_work_as_documented` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas.test_groupby_transform_broadcasts` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxAcceptsRealPandas.test_np_functions` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxStillBlocksEscapes` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSandboxStillBlocksEscapes.test_blocked` | `bad` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxStillBlocksEscapes.test_route_rejects_with_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxModuleTraversal` (class) | Constructor fields / methods below | Instance | An attribute-name denylist alone is not a sandbox: `pd` and `np` are module objects whose submodules carry their own imports as ordinary attributes, so `pd.compat.os` IS the os module and `pd.compat.os.spawnv(...)` is arbitrary code execution — no matter how many method names are blocked. |
| `TestSandboxModuleTraversal.test_escape_is_rejected` | `escape` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxModuleTraversal.test_namespace_alone_blocks_traversal` | `No external arguments` | `None / side effect` | Defence in depth: even with the AST check bypassed, there is no module behind `pd`/`np` to walk into.. |
| `TestSandboxModuleTraversal.test_curated_namespace_still_covers_everyday_work` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxResultHandling` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestSandboxResultHandling.test_reordered_series_realigns_by_index` | `frame` | `None / side effect` | A sorted result assigned positionally silently corrupts the frame.. |
| `TestSandboxResultHandling.test_dataframe_result_with_target_is_refused` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxResultHandling.test_wrong_length_gives_a_clear_error` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxResultHandling.test_wrong_length_is_422_not_404` | `No external arguments` | `None / side effect` | A bare ValueError used to escape and be mapped to 'job not found'.. |
| `TestSandboxResultHandling.test_overwrite_is_reported` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestSandboxResultHandling.test_assignment_gets_a_pointed_hint` | `frame` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExpressionPreview` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestExpressionPreview.test_dry_run_reports_changes_without_committing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExpressionPreview.test_dry_run_reports_row_removal` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestExpressionPreview.test_dry_run_surfaces_errors_as_422` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPandasCodegen` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestPandasCodegen.test_batch_becomes_runnable_pandas` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestPandasCodegen.test_generated_code_actually_runs_and_matches_the_engine` | `No external arguments` | `None / side effect` | The snippet handed to the user must reproduce what Approve does.. |
| `TestPandasCodegen.test_expression_proposal_becomes_an_assignment` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_differential` | `df, step` | `tuple` | Run one step through the engine and through the generated snippet.. |
| `test_generated_code_matches_the_engine` | `name, frame, params` | `None / side effect` | The snippet handed to the user must reproduce what Approve did. |
| `test_per_column_fanout_matches_the_engine` | `No external arguments` | `None / side effect` | A step targeting several columns fans out; the snippet must too.. |
| `test_codegen_refuses_to_emit_a_rejected_condition` | `No external arguments` | `None / side effect` | The condition is spliced into source; an unsafe one must never appear.. |
| `_viz_frame` | `No external arguments` | `constructed/called value` | Private helper used by this module's workflow. |
| `TestVizNewChartKinds` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestVizNewChartKinds.test_box_plot_reports_quartiles_and_outliers` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_box_plot_splits_by_category` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_correlation_matrix_is_square_and_json_safe` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_correlation_matrix_needs_two_numeric_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_missing_overview_sorted_worst_first` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_grouped_bar_aggregates_per_category` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_line_chart_aggregates_over_time` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_line_chart_picks_a_coarser_period_for_long_spans` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNewChartKinds.test_column_options_separates_datetime` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestVizCorrectnessFixes.test_constant_column_scatter_returns_null_corr_not_a_crash` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes.test_infinities_do_not_break_the_histogram` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes.test_scatter_max_points_is_clamped` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes.test_bar_chart_accounts_for_the_tail` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes.test_narrow_bins_get_distinguishable_labels` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizCorrectnessFixes.test_metric_rejects_a_non_boolean_condition` | `No external arguments` | `None / side effect` | A missing comparison used to count every nonzero row as a match.. |
| `TestVizCorrectnessFixes.test_metric_still_counts_real_conditions` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNeverReturns500` (class) | Constructor fields / methods below | Instance | A chart route must answer with a chart (200) or an explanation (422). |
| `TestVizNeverReturns500.jobs` | `No external arguments` | `computed value` | Supporting operation used by this module's workflow. |
| `TestVizNeverReturns500.test_chart_route_never_500s` | `jobs, which, spec` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNeverReturns500.test_compare_route_never_500s` | `jobs, which, column` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestVizNeverReturns500.test_undefined_aggregate_is_null_not_zero` | `No external arguments` | `None / side effect` | std over single-row groups is undefined; a bar at 0 is a wrong answer.. |
| `TestVizNeverReturns500.test_complex_column_still_profiles` | `No external arguments` | `None / side effect` | The new quantile call must not cost a column its existing stats.. |
| `TestCompareOverlay` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestCompareOverlay.test_overlay_shares_bin_edges` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareOverlay.test_overlay_bar_shares_categories` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareOverlay.test_overlay_flags_a_dropped_column` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestCompareOverlay.test_route_returns_the_overlay` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestQualityScore.test_stays_in_range` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_penalises_duplicate_rows` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_penalises_constant_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_penalises_mixed_type_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_penalises_inconsistent_categories` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_penalises_outlier_prevalence` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_missing_and_empty_penalties_still_hold` | `No external arguments` | `None / side effect` | The original contract must survive the new factors.. |
| `TestQualityScore.test_breakdown_explains_the_score` | `No external arguments` | `None / side effect` | The number must be auditable: deductions sum to 100 - score.. |
| `TestQualityScore.test_breakdown_is_exposed_by_the_profile_endpoint` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_report_is_empty_and_safe_for_no_columns` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_duplicate_rate_is_reported_in_the_profile` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestQualityScore.test_cleaning_missing_values_raises_the_score` | `seed, missing` | `None / side effect` | The headline contract: run the pipeline's own recommendation and the score must go UP. |
| `TestQualityScore.test_outlier_measure_ignores_a_point_mass_at_the_centre` | `No external arguments` | `None / side effect` | Adding copies of the median must not manufacture outliers.. |
| `TestConfidenceTracksTheData` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestConfidenceTracksTheData.test_missing_value_confidence_moves_with_the_missing_rate` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_knn_confidence_decays_as_more_is_missing` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_encoding_confidence_decays_with_cardinality` | `No external arguments` | `constructed/called value` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_scaling_confidence_moves_with_skew` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_all_confidences_stay_in_a_sane_band` | `No external arguments` | `None / side effect` | Nothing may claim certainty or drop to a coin flip.. |
| `TestConfidenceTracksTheData.test_data_driven_scores_did_not_widen_auto_approval` | `No external arguments` | `None / side effect` | Confidence drives auto-approval (>= 0.90 by default). |
| `TestConfidenceTracksTheData.test_outlier_cards_are_always_reviewed` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_type_inference_confidence_tracks_the_rate_it_reports` | `No external arguments` | `None / side effect` | Each branch fires on a threshold but prints the ACTUAL rate. |
| `TestConfidenceTracksTheData.test_type_inference_confidence_stays_in_range` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestConfidenceTracksTheData.test_correlation_card_confidence_matches_the_correlation_it_reports` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestProblemDetection` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestProblemDetection.test_numeric_target_stored_as_strings_is_regression` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestProblemDetection.test_high_cardinality_text_target_is_refused_clearly` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestProblemDetection.test_ordinary_detection_is_unchanged` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMetricValidation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestMetricValidation.test_unsupported_metric_override_fails_loudly` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestMetricValidation.test_supported_override_passes` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDatasetAwareRecommendation` (class) | Constructor fields / methods below | Instance | Groups related data and behaviour. |
| `TestDatasetAwareRecommendation.test_wide_data_prefers_the_regularised_baseline` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDatasetAwareRecommendation.test_small_data_prefers_the_baseline` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDatasetAwareRecommendation.test_reason_cites_this_dataset` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDatasetAwareRecommendation.test_fit_notes_are_dataset_specific` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `TestDatasetAwareRecommendation.test_suggest_endpoint_exposes_the_reasoning` | `No external arguments` | `None / side effect` | Supporting operation used by this module's workflow. |
| `_upload` | `df` | `str` | Private helper used by this module's workflow. |
| `_upload_and_profile` | `df` | `str` | Private helper used by this module's workflow. |
| `_ready_job` | `No external arguments` | `str` | Reads and normalizes input data or persisted state. |
| `_viz_job` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_correlated_job` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_outlier_job` | `No external arguments` | `str` | Private helper used by this module's workflow. |
| `_ml_job` | `No external arguments` | `str` | Private helper used by this module's workflow. |

**Signatures**

- `frame() -> Any`
- `test_keyword_arguments_are_allowed(self: Any, frame: Any) -> Any`
- `test_clip_with_kwargs(self: Any, frame: Any) -> Any`
- `test_column_names_containing_blocked_words(self: Any, frame: Any) -> Any`
- `test_string_methods_work_as_documented(self: Any, frame: Any) -> Any`
- `test_groupby_transform_broadcasts(self: Any, frame: Any) -> Any`
- `test_np_functions(self: Any, frame: Any) -> Any`
- `test_blocked(self: Any, bad: Any) -> Any`
- `test_route_rejects_with_422(self: Any) -> Any`
- `test_escape_is_rejected(self: Any, escape: Any) -> Any`
- `test_namespace_alone_blocks_traversal(self: Any) -> Any`
- `test_curated_namespace_still_covers_everyday_work(self: Any) -> Any`
- `test_reordered_series_realigns_by_index(self: Any, frame: Any) -> Any`
- `test_dataframe_result_with_target_is_refused(self: Any, frame: Any) -> Any`
- `test_wrong_length_gives_a_clear_error(self: Any, frame: Any) -> Any`
- `test_wrong_length_is_422_not_404(self: Any) -> Any`
- `test_overwrite_is_reported(self: Any, frame: Any) -> Any`
- `test_assignment_gets_a_pointed_hint(self: Any, frame: Any) -> Any`
- `test_dry_run_reports_changes_without_committing(self: Any) -> Any`
- `test_dry_run_reports_row_removal(self: Any) -> Any`
- `test_dry_run_surfaces_errors_as_422(self: Any) -> Any`
- `test_batch_becomes_runnable_pandas(self: Any) -> Any`
- `test_generated_code_actually_runs_and_matches_the_engine(self: Any) -> Any`
- `test_expression_proposal_becomes_an_assignment(self: Any) -> Any`
- `_differential(df: pd.DataFrame, step: dict) -> Any`
- `test_generated_code_matches_the_engine(name: Any, frame: Any, params: Any) -> Any`
- `test_per_column_fanout_matches_the_engine() -> Any`
- `test_codegen_refuses_to_emit_a_rejected_condition() -> Any`
- `_viz_frame() -> Any`
- `test_box_plot_reports_quartiles_and_outliers(self: Any) -> Any`
- `test_box_plot_splits_by_category(self: Any) -> Any`
- `test_correlation_matrix_is_square_and_json_safe(self: Any) -> Any`
- `test_correlation_matrix_needs_two_numeric_columns(self: Any) -> Any`
- `test_missing_overview_sorted_worst_first(self: Any) -> Any`
- `test_grouped_bar_aggregates_per_category(self: Any) -> Any`
- `test_line_chart_aggregates_over_time(self: Any) -> Any`
- `test_line_chart_picks_a_coarser_period_for_long_spans(self: Any) -> Any`
- `test_column_options_separates_datetime(self: Any) -> Any`
- `test_constant_column_scatter_returns_null_corr_not_a_crash(self: Any) -> Any`
- `test_infinities_do_not_break_the_histogram(self: Any) -> Any`
- `test_scatter_max_points_is_clamped(self: Any) -> Any`
- `test_bar_chart_accounts_for_the_tail(self: Any) -> Any`
- `test_narrow_bins_get_distinguishable_labels(self: Any) -> Any`
- `test_metric_rejects_a_non_boolean_condition(self: Any) -> Any`
- `test_metric_still_counts_real_conditions(self: Any) -> Any`
- `jobs(self: Any) -> Any`
- `test_chart_route_never_500s(self: Any, jobs: Any, which: Any, spec: Any) -> Any`
- `test_compare_route_never_500s(self: Any, jobs: Any, which: Any, column: Any) -> Any`
- `test_undefined_aggregate_is_null_not_zero(self: Any) -> Any`
- `test_complex_column_still_profiles(self: Any) -> Any`
- `test_overlay_shares_bin_edges(self: Any) -> Any`
- `test_overlay_bar_shares_categories(self: Any) -> Any`
- `test_overlay_flags_a_dropped_column(self: Any) -> Any`
- `test_route_returns_the_overlay(self: Any) -> Any`
- `test_stays_in_range(self: Any) -> Any`
- `test_penalises_duplicate_rows(self: Any) -> Any`
- `test_penalises_constant_columns(self: Any) -> Any`
- `test_penalises_mixed_type_columns(self: Any) -> Any`
- `test_penalises_inconsistent_categories(self: Any) -> Any`
- `test_penalises_outlier_prevalence(self: Any) -> Any`
- `test_missing_and_empty_penalties_still_hold(self: Any) -> Any`
- `test_breakdown_explains_the_score(self: Any) -> Any`
- `test_breakdown_is_exposed_by_the_profile_endpoint(self: Any) -> Any`
- `test_report_is_empty_and_safe_for_no_columns(self: Any) -> Any`
- `test_duplicate_rate_is_reported_in_the_profile(self: Any) -> Any`
- `test_cleaning_missing_values_raises_the_score(self: Any, seed: Any, missing: Any) -> Any`
- `test_outlier_measure_ignores_a_point_mass_at_the_centre(self: Any) -> Any`
- `test_missing_value_confidence_moves_with_the_missing_rate(self: Any) -> Any`
- `test_knn_confidence_decays_as_more_is_missing(self: Any) -> Any`
- `test_encoding_confidence_decays_with_cardinality(self: Any) -> Any`
- `test_scaling_confidence_moves_with_skew(self: Any) -> Any`
- `test_all_confidences_stay_in_a_sane_band(self: Any) -> Any`
- `test_data_driven_scores_did_not_widen_auto_approval(self: Any) -> Any`
- `test_outlier_cards_are_always_reviewed(self: Any) -> Any`
- `test_type_inference_confidence_tracks_the_rate_it_reports(self: Any) -> Any`
- `test_type_inference_confidence_stays_in_range(self: Any) -> Any`
- `test_correlation_card_confidence_matches_the_correlation_it_reports(self: Any) -> Any`
- `test_numeric_target_stored_as_strings_is_regression(self: Any) -> Any`
- `test_high_cardinality_text_target_is_refused_clearly(self: Any) -> Any`
- `test_ordinary_detection_is_unchanged(self: Any) -> Any`
- `test_unsupported_metric_override_fails_loudly(self: Any) -> Any`
- `test_supported_override_passes(self: Any) -> Any`
- `test_wide_data_prefers_the_regularised_baseline(self: Any) -> Any`
- `test_small_data_prefers_the_baseline(self: Any) -> Any`
- `test_reason_cites_this_dataset(self: Any) -> Any`
- `test_fit_notes_are_dataset_specific(self: Any) -> Any`
- `test_suggest_endpoint_exposes_the_reasoning(self: Any) -> Any`
- `_upload(df: pd.DataFrame) -> str`
- `_upload_and_profile(df: pd.DataFrame) -> str`
- `_ready_job() -> str`
- `_viz_job() -> str`
- `_correlated_job() -> str`
- `_outlier_job() -> str`
- `_ml_job() -> str`

## Updating safely

1. Keep routes thin: validation and HTTP status codes belong in `app/api/routes`; workflows belong in `app/services`; algorithms belong in `app/preprocessing` or `app/ml`.
2. Write a new active snapshot after any DataFrame mutation. Do not mutate an old snapshot in place.
3. Record every executable UI action in the transformation log; strict training and pipeline export depend on its order.
4. For model work, derive all decisions from the training partition. Keep preprocessing inside the sklearn pipeline and touch the held-out test partition only for the selected champion.
5. Add or update tests beside the affected behaviour under `tests/`, then regenerate this reference.
