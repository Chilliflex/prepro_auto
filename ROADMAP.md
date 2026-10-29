# Roadmap

## Released

### 1.0.0b1 — 2026-05-29
- Core preprocessing engine (5 cleaning stages)
- Notebook bridge: `launch(df)`
- Web workbench (6-step guided flow)
- Before/after dashboard
- Drift detection (PSI + KS)
- Three exports: CSV/Parquet, audit PDF, pipeline.py
- 196 tests

### 1.0.0b2 — 2026-05-30
- `launch_file(path)` with auto-encoding detection
- Restructured README with full API reference
- Clarified CLI vs notebook usage
- 200 tests

### 1.0.0b3 — 2026-05-30
- Drift detection UI in workbench
- Live RAM panel in sidebar
- Cache-busting for static assets
- Helpful error messages for common mistakes
- Domain-agnostic engine

### 1.0.0b6+ — 2026-08 (unreleased)
- Two-way notebook↔workbench sync: one dataset, live in both (`session.df`,
  `session.update()`, revision-token polling)
- Auditable scoring everywhere: quality score (ISO/IEC 25012 dimensions),
  type confidence, candidate scores — computed from the data, arithmetic shown
- Export fidelity: pipeline.py replays the run in sequence, notebook edits
  marked as explicit manual gaps
- The phased training workflow, sealed end to end:
  - Phase 1 split preview (the preview IS the split: shared primitives, same seed)
  - Phase 2 candidates scored against the training partition (base + cited factors)
  - Phase 3 tuning plans with data-adapted search spaces (every adaptation explained)
  - Phase 4 selection on a CV-only leaderboard; the champion gets the SINGLE
    test read, in the configuration that ships; second reads refused
  - Phase 5 evaluation report (confusion/ROC/PR/predicted-vs-actual) captured
    during that read, rendered offline with a vendored Plotly
- Correctness fixes: out-of-fold decision threshold, strict mode actually
  training from raw + recipe, minority-class positive labels, StratifiedGroupKFold
- AI trainer: an LLM plans from computed dataset facts; the server validates
  every field (corrections disclosed); the engine runs and derives the metric
- Training-script export: a standalone .py that re-runs the training and
  checks every reproduced metric against the recorded ones (exit 0 = reproduces)
- Notebook parity for all of it: `session.plan_split / .candidates /
  .plan_tuning / .compare(+.select) / .ai_plan`, and `train(mode="strict")`
- 700+ tests

---

### 2.0.0 — 2026-09-17
- Time-series dataset type: Time Index, time-aware cleaning with change flags,
  renewables Physics, leakage-safe Features, TS quality score
- Farm layout + Open-Meteo / CFSv2 weather connectors (versioned, audited merges)
- Step 7 as five sealed phases; forecast training with persistence/physics
  baselines and skill; forecast store (issue → reconcile → live accuracy);
  deliverable templates with PREDICTED marking; AI trainer; training-script export
- Zero-shot forecasting with TimesFM 2.5 as a Step 7 card (`[timesfm]` extra);
  actual-vs-predicted comparison across trained and zero-shot runs; offline
  HTML chart files
- Expression tab: evaluate → preview → approve or decline; interactive Plotly
  charts; dark mode with computed contrast; two-way notebook sync
- 1,000+ tests

## In progress

### 1.0.0 (stable release)
- [ ] CI green across Python 3.10 / 3.11 / 3.12
- [ ] Read-the-Docs site
- [ ] Hosted live demo
- [ ] Performance benchmarks on 3 public datasets

---

## Planned

### 1.1.0 — Time-series dataset type + renewables (wind/solar) forecasting

One package (`prepro-auto`, required install unchanged at ~490 MB); optional
extras `[timeseries]` (statsmodels ~35 MB), `[solar]` (pvlib ~10 MB),
`[cfsv2]` (eccodes/cfgrib ~30 MB). Same engine throughout: the dataset type
is a filter on the method catalog plus a swap of the CV splitter — cards,
tuning, selection, evaluation, and export stay on the sealed shared code path.

- **T1 — TS type core** ✅ *(shipped, unreleased)*: `dataset_type`
  tabular/time_series on upload + notebook (`launch/launch_file`);
  time-index stage with evidence-scored column detection, parse (timezone
  status disclosed), sort, duplicate-timestamp resolution, frequency detection
  with % conformance, gap inventory, optional grid reindex; `ts_meta` on the
  job; pipeline.py export replays it (differential-tested); correlation stage
  no longer flags the designated time column as id-like.
- **T2 — Time-aware cleaning** ✅ *(shipped, unreleased)*: gap-structured
  missing values (run lengths decide: time-weighted interpolation / ffill for
  short runs, long outages left NaN; `__was_imputed` flags); KNN/MICE as
  disclosed greyed-out suppressions; Hampel (true windowed MAD) + stuck-sensor
  outliers, replace/mask-never-drop with `__was_replaced`/`__was_masked`
  flags; mode-value runs (night zeros) review-only; differenced-correlation
  evidence on pair cards; ordering guard vs stage 0; `[timeseries]` extra
  declared (statsmodels used from T3 — STL kept out of the sealed cleaning
  path so reproduction never needs an optional dependency).
- **T3 — Feature engineering** ✅ *(shipped, unreleased)*: `ts_features` stage
  (runs last) — lags guided by PACF/ACF coefficients vs the ±1.96/√n band
  (method disclosed; noise columns get no card), shift-by-1 rolling mean/std
  over ~1 h/~1 day windows, span-gated calendar features with cyclical
  sin/cos; additive-only with skip disclosure; pipeline.py replay
  differential-tested. Horizon column deferred to T7 (needs a forecast
  target to describe).
- **T4 — TS quality score** ✅ *(shipped, unreleased)*: 7 fixed-weight
  dimensions (25/20/15/15/10/10/5), weight × severity with the rule printed
  beside the measured numbers, all dimensions always listed; wired through
  one `quality_for()` entry point into profile, live View, and comparison;
  outage rows counted as time steps not cells, engineered columns excluded
  with disclosure, mode-value runs not stuck; no-time-axis datasets cap ≤ 40.
- **T5 — Renewables physics pack** ✅ *(shipped, unreleased)*: `ts_physics`
  stage with stored site config; wind — per-timestep two-height shear fit
  (α clamped [0, 0.5], full fallback hierarchy, per-row `method` column),
  ρ = p/(R·T) with disclosed unit detection, v³, ½ρv³, power-curve regions;
  solar — NOAA sun position (naive timestamps require utc_offset_hours),
  Haurwitz clear-sky + kt (sun ≥ 5° only), NOCT cell temperature; QC flags
  (`__was_implausible`) counted by the T4 score; all closed-form numpy,
  export differential-tested. POA/pvlib and the train-fit empirical power
  curve move to T6/T7 where farm layout and training folds exist.
- **T6 — Farm layout + weather connectors** ✅ *(shipped, unreleased)*:
  per-asset farm config with computed span/grid-cell summary; Open-Meteo
  connector (archive = historical forecasts for training, live for ops;
  model id parameterised and recorded; 15-min interpolation disclosed;
  requested-vs-returned coordinates per asset; capacity-weighted aggregate;
  versioned + audited merge with match-rate arithmetic and utc-offset
  enforcement; export marks the step as a loud network gap); CFSv2 16–30 d
  helper with bilinear multi-asset extraction behind `[cfsv2]` (eccodes).
  POA transposition (closed-form Erbs + isotropic) lands with a later slice.
- **T7 — Forecast training** ✅ *(shipped, unreleased)*: `forecast_horizon`
  through the sealed engine — shifted label via ONE shared transform
  (identity-asserted with the previews), H-row purge between train/test and
  `gap=H` in every walk-forward fold (counts disclosed), persistence +
  physics baselines on the same folds and same single test read with exact
  skill arithmetic, serve-time clipping inside the shipped pipeline,
  time-column auto-fill for TS jobs, `train_horizons` skill-vs-lead-time
  curve (one sealed run per horizon), workbench Forecast panel + baseline
  table. Deferred with disclosure: a dedicated train/val/test block variant
  (walk-forward CV is the shipped validation; a fixed val block can come
  when a client protocol demands it) and multi-output 16-step batching
  (the per-horizon loop covers it honestly at N× cost).
- *(original T7 sketch)*: 16 × 15-min operational target;
  7/10/15-day hourly/daily specs. Chronological splits only, user choice of
  train/test (walk-forward CV as validation, default) or train/val/test;
  target purge at every boundary (disclosed count). Physics baseline +
  persistence on the leaderboard; optional residual / clear-sky-index target
  transform; serve-time clipping; per-horizon-step metrics and skill scores.
  Tuning reuses adapt_space/resolve_method unchanged — walk-forward fold
  sizes feed the same arithmetic.
- **T8 — Scheduler + forecast store** ✅ *(shipped, unreleased)*:
  `forecast_records` keyed (issue_time, target_time) with persistence
  captured at issue; deterministic idempotent issuing from the latest data
  row; reconcile fills realized actuals only; accuracy = live MAE/RMSE +
  skill vs persistence per (run, horizon) — overlapping runs give the
  skill-vs-lead-time curve; in-process interval scheduler with its
  process-bound scope stated in the status payload (OS cron for production).
- **T9 — Evaluation UI + model card** ✅ *(shipped, unreleased)*:
  forecast_series (actual/predicted/persistence on the test window's own
  timestamps, captured in the single test read) drawn first in Phase 5;
  introspected input contract (`/contract` + panel + pkl link) with real
  preprocessing branches and 0–1 importance; evidence-gated pruning
  (CV-only compare → apply trains a new sealed run); importance now covers
  every input column. Cross-horizon comparison lives in `train_horizons`
  and the forecast store's accuracy endpoint (per-run charts carry their
  own horizon label).
- **T10 — Output schema designer** ✅ *(shipped, unreleased)*: deliverable
  templates — explicit per-column recipes (source/rename/agg/scale+reason),
  raw/15-min/hourly/daily aggregation, tz shift, 96-block column gated on a
  true 15-min output step, manifest embedded as CSV `#` header lines;
  forecast-sourced columns permanently marked PREDICTED with run/model/
  horizon/join-rule; future target times appended as rows with disclosure;
  presets generated from the job's own columns; REST + notebook + Export-
  step panel.
- **Post-1.1.0 polish** ✅ *(shipped, unreleased)*: Operational Forecasts
  workbench panel (issue/reconcile/accuracy + live skill-vs-lead-time chart
  + scheduler controls); degradation trend flag on the accuracy endpoint
  (stated rule: recent quarter vs earlier three-quarters, 1.5× = degrading,
  ≥ 20 records required); shared clean form/bar/chip styling across every
  time-series panel; UI checks moved into the repo and run under pytest.
  Still open by choice: POA transposition (Erbs + isotropic, pvlib-free),
  STL under `[timeseries]`, fixed val-block variant, CFSv2 live-network
  first run.
- **F1–F5 — Zero-shot forecasting with TimesFM** ✅ *(shipped, unreleased)*:
  `prepro-auto[timesfm]` (TimesFM 2.5, Apache-2.0; 3.0 not used — non-commercial
  weights); a Transform tab that holds back the 8 most recent windows and scores
  against persistence and seasonal-naive, readiness with numbers, a units guard,
  PREDICTED-marked CSV + offline HTML + forecast-store outputs, one actual-vs-predicted
  chart across trained and zero-shot runs, notebook parity. Plan: `docs/TIMESFM_PLAN.html`.
  Not done: **F6** (TimesFM as a Step-7 CV candidate) and weather covariates.
- **T11 — Notebook parity + sync** ✅ *(shipped, unreleased — completes 1.1.0)*:
  train-script export reproduces forecast runs standalone (in-script label
  build, purge + gapped CV, inlined ClipRegressor, baseline verification;
  10/10 numbers reproduce, tampering trips exit 1); `result.contract()`,
  `session.contract` / `.prune_run` close the parity gaps; phase wrappers
  pass forecast fields through; dataset sync unchanged, configs shared via
  the job record.

### 1.2.0 — Multi-table support
- Visual join UI (merge two datasets before cleaning)
- Foreign-key detection
- Join quality check (row count before vs after, null rate in join key)

### 1.3.0 — Large-file support
- Dask backend for datasets > 2 GB
- Streaming profiler (no full load needed)
- Chunked export

### 2.0.0 — Collaborative mode
- Multiple users review decisions on a shared session
- Comment threads on individual decision cards
- Role-based approval (reviewer / approver)

---

## How to suggest a feature

Open an issue with the label `enhancement`. Describe the use case, not just the feature — "I want X so that Y" is much more useful than "add X."
