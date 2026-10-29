# PrePro Auto — ML Pipeline (Step 7) · Architecture

This adds **leakage-safe model training** on top of PrePro Auto's six-step
cleaning workbench. It is wired to the product's real interfaces — `PipelineJob`,
`TransformationLog`, `storage`, `versioning_service`, `llm_client`,
`drift_service` — and was validated end-to-end against the actual engine
(recipe compiled from a live `TransformationLog`, leakage-safe per-fold refit,
training in original target units, chaining/service/predict/export/drift all
exercised). Version target: **`1.0.0b6`**.

See `INTEGRATION.md` for the four edits that turn it on.

---

## 1. Positioning — what this is, and is not

PrePro Auto's defensible wedge is **reproducible, auditable preprocessing**. The
model layer inherits that property rather than competing with AutoML platforms
on model search.

> A model is only as trustworthy as the preprocessing fused to it. PrePro Auto
> ships **one artifact that both cleans and predicts**, with a recorded recipe,
> an honest metric, and a stated leakage guarantee.

No giant model zoo, no neural architecture search, no hyper-parameter tournament.
A small honest set of candidates, a metric chosen for the stated goal,
cross-validation that cannot leak, and an exportable bundle whose provenance you
can audit — the part incumbents do badly and the part your users trust you for.

A training UI is an *experimentation front-end*, not MLOps. The genuinely hard
pieces — reproducible preprocessing, versioning, an audit trail, drift detection
— you already have. Describe Step 7 as "reproducible, auditable
preprocessing-to-model lineage," not "we do MLOps now."

---

## 2. Where it sits in the real system

```
 Step 1   Step 2   Step 3    Step 4   Step 5    Step 6            Step 7  ◄── new
 Profile  Missing  Outliers  Scale    Encode    Review & Export   Train
   │         │        │         │        │           │               │
   └─────────┴────────┴─────────┴────────┴───────────┘               │
        approved DecisionCards ─► execute_stage ─► TransformationLog  │
                                                   (action,col,params)│
                                       ┌────────────┴───────────────┐ │
                                       ▼ params._fitted (all rows)   ▼ params, _fitted STRIPPED
                              export_pipeline_code (transform-only)  Step 7 recipe replay
                              = faithful CLEANING reproducer (SERVE)  = leakage-safe TRAIN
```

The same `TransformationLog` feeds two consumers with opposite needs. Your
`export_pipeline_code` bakes the fitted params in as literals so cleaning
reproduces exactly at serve time — correct. Training must do the opposite (§4).

### Layers

| Layer | File | Responsibility |
|---|---|---|
| Engine | `app/ml/` | Pure ML: problem/metric, model zoo, recipe replay, leakage scan, trainer, export, inference, narration. No web, no DB. |
| Service | `app/services/ml_service.py` | Loads raw data + the recipe from the store; owns the run registry; drift via `detect_drift`. |
| API | `app/api/routes/ml.py` | FastAPI routes mounted under `/api/v1/ml`. |
| Notebook | `prepro_auto/_ml.py` | `prepro_auto.train(...)`, `TrainResult`, `.train()` chaining on `Session`. |
| UI | `app/web/workbench_ml.html` | Reference "Step 7 · Train" page, served at `/train?job=`. |

---

## 3. Two entry points (the user's requirement, made first-class)

| | STRICT — from a session/job | TRUSTED_INPUT — uploaded clean file |
|---|---|---|
| Inputs | RAW dataframe **+** the recipe (`TransformationLog`) | a dataframe the user calls "clean" |
| Preprocessing | recipe replayed, re-fit per fold | a target-free finisher (impute + OHE + frequency) |
| Target encoding | yes, re-fit inside each fold | **never added by us** |
| Leakage | safe **by construction** | cannot be verified; we scan + warn |
| Metric honesty | matches serve-time | may be optimistic |

`load_raw_dataframe` reads version 0 via
`read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)`;
`load_recipe` reads the ordered `TransformationLog`.

Session training defaults to `mode="trusted"`, using the current prepared frame.
Use `mode="strict"` to replay supported preparation from the raw upload inside
folds. Manually engineered features must be considered when choosing the mode.

---

## 4. The leakage design (the heart of the module)

Two distinct failures; PrePro Auto must avoid both:

1. **Train/serve skew** — preprocessing re-fits on serve data, so production
   differs from training. Your `pipeline.py` prevents this by baking `_fitted`
   params in. ✔
2. **Train-time leakage** — preprocessing fit on *all* rows before the split, so
   test information bleeds into features. The classic offender is **target (mean)
   encoding**: a category's value is computed from target values that include the
   held-out rows. Reusing the all-rows `_fitted` maps from cleaning would *cause*
   this. So training takes the same steps with **`_fitted` stripped** and re-fits
   them per fold.

### Split first, then replay the recipe per fold

```
  raw df + UNFITTED recipe (TransformationLog, _fitted stripped)
        │
        ▼
  train_test_split  ── stratified for classification ──►  TRAIN          TEST
        │   build ColumnTransformer from the recipe         │              │
        │   (encoders re-fit; never the baked maps) ───────►│              │
        ▼                                                    ▼              │
  cross_validate(Pipeline([recipe_prep, model]), TRAIN)   refit on TRAIN    │
        │   each fold: prep.fit(train_fold) only            │              ▼
        ▼                                                    ▼     score ONCE on held-out TEST
  rank by the primary metric ─► refit best on ALL rows ─► one Pipeline ─► export bundle
```

Preprocessing lives **inside** the sklearn `Pipeline`, so `cross_validate`
re-fits it per training fold automatically. The leakage-critical encoders
(`MEstimateTargetEncoder`, `FrequencyEncoder` in `app/ml/encoders.py`) implement
the sklearn `fit`/`transform` contract precisely so this "just works."

### Mapping the real recipe (`app/ml/recipe.py`)

`PreproRecipe.from_transformation_log(logs, target)` consumes the real ORM rows
(or dicts) and:

* **strips `params["_fitted"]`** (never reuse all-rows fits for training);
* **skips** `action == "none"`, row-level entries (`row_indices`) and any step
  whose column **is the target** — so e.g. the target's own `scale_standard` is
  dropped and you train on the raw target in original units;
* maps the full action vocabulary to leakage-safe transformers —
  `impute_median|mean|mode|knn|mice|indicator_plus_fill` → `SimpleImputer`
  (knn/mice via median, matching your `pipeline.py` fallback), `cap_outliers` →
  fixed clip (feature-only, no leak), `scale_standard|minmax|robust|log1p|
  boxcox|yeojohnson` → the matching scaler / `PowerTransformer`, `encode_onehot|
  ordinal|label|frequency` → stock sklearn, `encode_target` →
  `MEstimateTargetEncoder(m=smoothing)` using the recipe's own `smoothing` (10).
* Columns with no recipe step are routed by dtype: numeric → median-impute
  passthrough; non-numeric → dropped (the cleaner leaves un-encoded object
  columns out of the feature set).

### Enforced by a test

`tests/test_ml_leakage.py` builds a high-cardinality categorical against a
pure-noise target: target-encoding on all rows gives cross-validated AUC > 0.65
(entirely leakage); the same encoder re-fit per fold collapses to ≈ 0.5.
`tests/test_ml_recipe.py` locks `from_transformation_log` against the real
`TransformationLog` shapes. If leakage protection regresses, these fail.

---

## 5. Metric selection — accuracy is not the default

`app/ml/problem.py` derives the metric from the problem and the business goal:
regression → RMSE (with MAE/R²/MAPE); imbalanced binary or a *fraud/churn/detect*
goal → PR-AUC; a *rank/score* goal → ROC-AUC; balanced binary → ROC-AUC;
multiclass → macro-F1. The chosen metric and a one-line reason surface in
`/suggest` before any training.

## 6. Model zoo — small, honest, no deep learning

`app/ml/model_zoo.py`: an interpretable **baseline** (Logistic/Ridge), a
**Random Forest**, and **Gradient Boosting** (best installed of LightGBM /
XGBoost / CatBoost, else sklearn `HistGradientBoosting`). Deep learning is
intentionally excluded — it rarely beats boosting on tabular data and would
contradict the product's "no needless black boxes" stance. The **LLM never
selects** the model; `app/ml/narrate.py` only explains the leaderboard (via your
`llm.complete_json`) and degrades to a deterministic template.

## 7. Export — the model is never shipped naked

`app/ml/export.py`. Every export is a **single `Pipeline` (preprocessing +
estimator)** plus metadata (versions, problem type, primary metric, held-out
metrics, feature schema, leakage guarantee): `joblib` bundle, a standalone
scorer `.py` (joblib + pandas only, no `prepro_auto` dependency), or `onnx`.
`append_estimator_stage()` is the seam to extend your transform-only
`pipeline.py` codegen into one file that both cleans and predicts.

## 8. Test playground & drift

`app/ml/inference.py` (`/runs/{id}/predict`) runs raw inputs through the **whole**
pipeline — what production does; unknown extra columns are dropped and reported.
`ml_service.model_input_drift` restricts your existing `detect_drift` (PSI + KS)
to the model's feature columns plus the new data, reusing the exact methodology.

---

## 9. Build order (ship in this sequence)

1. **MVP** — fixed candidates, leakage-safe split, honest metric, leaderboard +
   held-out score. *(All present.)* Ship behind one "Train a baseline" button.
2. **Narration** — turn on `explain=True` once the MVP is used.
3. **Playground** — the input/output test window.
4. **Drift on model inputs** — reuse `detect_drift`.

Resist hyper-parameter search or DL until step 1 shows real, repeated use.

## 10. File map

```
app/ml/
  types.py        dataclasses/enums shared by every layer (the contract)
  problem.py      problem-type detection + metric selection
  model_zoo.py    candidate registry (graceful boosters, no DL)
  encoders.py     MEstimateTargetEncoder, FrequencyEncoder (leakage-critical)
  recipe.py       TransformationLog -> sklearn ColumnTransformer (refits per fold)
  leakage.py      target-leak / identifier scan + guarantee messages
  trainer.py      split-first, CV rank, honest holdout, refit best, bundle
  metrics.py      scorer sets + held-out metric read-out
  export.py       joblib / onnx / standalone scorer + pipeline.py hook
  inference.py    predict_records — runs the full pipeline
  narrate.py      optional LLM explanation via llm.complete_json (never selects)
  __init__.py     public: train(), suggest()
app/services/ml_service.py   real loaders, run registry, drift bridge
app/api/routes/ml.py         FastAPI routes (/api/v1/ml)
app/web/workbench_ml.html    reference Step 7 UI
prepro_auto/_ml.py           notebook bridge: train(), TrainResult, chaining
tests/                       problem / leakage / recipe / trainer
```
