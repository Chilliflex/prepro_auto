# Changelog

## [4.1.1] - 2026-12-27

### Fixed
- `launch()` and `launch_file()` now work in a notebook on Python 3.14. The
  `nest-asyncio` package, which breaks that version, is no longer used or installed.

### Documentation
- The README lists what is needed before installing, and how to fix Windows'
  "An Application Control policy has blocked this file" error.

## [4.1.0] - 2026-12-26

### Added - forecasting stages for time series (beta)
- Guided stages, each proposing cards with a confidence, a reason and real rows:
  Describe, Quality flags, Plant settings, Weather, Known-ahead inputs, Split
  plan, Model steps, After the model, Hold-out. Readings are flagged, never edited.
- Every forecast is trained and tested only on what had arrived by its run time.
  Models are tested on calendar windows with a sealed hold-out, and a change is
  recommended only when it beats fold noise and a day-by-day resampling test.
- Weather from Open-Meteo without an API key: published runs, day-old values or
  both; a choice of variables with suggestions measured on the data; background
  download. Coordinates are sent to Open-Meteo. Check its terms: the free service
  is for non-commercial use.
- Wind and solar plug-ins (fixed panels and single-axis trackers), training on
  several series together, bias correction and P10-P90 ranges.
- A report page at `/forecast-report?job=<id>`, and shadow-mode live forecasts
  through the API, kept in the application's own storage.
- Optional extras: `prepro-auto[forecast]` (LightGBM) and `prepro-auto[solar]` (pvlib).

### Changed
- The Train step's row-shift forecast horizon is marked as legacy.

### Fixed
- Switching tabs while a stage is still running no longer lets its late answer replace the
  open tab or clear a form being filled in.
- Exporting a training script no longer fails with a syntax error on Python 3.10 and 3.11.
- An environment `DEBUG` value now overrides `.env` when the two use different
  names (`DEBUG` / `PREPRO_AUTO_DEBUG`).

## [4.0.0]

### Breaking changes
- Removed the one-call automatic cleaning API, its result wrapper, and the
  workbench's bulk automatic-cleaning button. Use the workbench Clean stages
  to inspect column findings, review decisions and execute selected stages.
- Notebook workflows now use `launch_file()` / `launch()`, `connect()` and
  `session.current()`. Training accepts sessions, DataFrames and supported paths.
- Updated documentation and the house-price example for the guided workflow.
  Existing stage-level decision and auto-approval rules remain unchanged.

### Fixed
- KNN and MICE imputation fill only missing cells in the selected column,
  preserving observed values and other columns, including missing labels.
  All-empty predictors and nullable integer columns are handled.
- Notebook model exports record the current application version instead of an
  obsolete hard-coded version. Exports retain their fitted preprocessing.

## [2.0.0] - 2026-09-17
Everything below shipped together as **2.0.0**: the time-series dataset type and
renewables stages (T1–T11), the phased Step 7, the forecast store and deliverable
templates, zero-shot forecasting with TimesFM, the inspect→approve Expression tab,
interactive charts with dark mode, and the two-way notebook link.

### Fixed — Time-series lag suggestions with statsmodels installed
- **The daily lag was never suggested once `[timeseries]` was installed.** Under
  PACF a strongly daily series scores ~0.03 at its daily lag — a partial measure
  conditions on every intermediate lag (95 of them at 15 min), none of which the
  feature set includes — so the "(daily)" lag fell under the band on every
  daily shape tried (pure sine, noisy sine, per-day amplitude, solar-clipped;
  autocorrelation 0.54–0.87 on the same series). The seasonal lags (daily,
  weekly) are now judged by plain autocorrelation — the question for them is
  whether the series repeats at that period — and the card's method note says
  so; short lags keep PACF when statsmodels is present.
- **A pure-noise column could earn a lag card.** Five candidates against a
  single-lag 95 % band is a ~23 % family-wise false-positive rate (the test
  fixture's noise column crossed at lag 4, −0.0717 vs ±0.0707). The band is now
  Bonferroni-adjusted for the number of candidates tested (z = 2.58 for five)
  and printed on the card with its arithmetic.
- Both were hidden until statsmodels was present: the suite had only ever
  exercised the autocorrelation fallback. `tests/test_ts_features.py` now
  covers the PACF path explicitly.

### Added — Zero-shot forecasting with TimesFM (Step 7 · Train, its own card)
- **A card of its own in Step 7**, before the custom-model card, forecasts a time-series target with TimesFM 2.5
  (200M, Apache-2.0) — **nothing is fit, no training split, nothing to
  tune**. One configuration, fixed per installation and printed on every
  result. `pip install "prepro-auto[timesfm]"`; the first run fetches the
  ~800 MB checkpoint into the Hugging Face cache.
- **Scored anyway.** The 8 most recent windows of H steps are held back and
  each is forecast from a context that ends at its own origin — proven by a
  recording model in the tests. Every result reports MAE/RMSE pooled and by
  lead time, **persistence and seasonal-naive on the same windows**, skill
  with the Step-7 formula (negative reported as negative), and the q10–q90
  band's coverage **measured** beside its nominal 80 %.
- **Readiness blocks only what makes a forecast impossible; everything else
  warns and the run proceeds.** Blocks: not a time-series job, no column that
  parses as timestamps, no regular step, a non-numeric target, too little
  history (< 3 windows), a context with fewer than 32 real points, the model
  not installed. Warnings (printed on the result): the Time Index stage not
  executed — the clock is **detected for the run only** with the stage's own
  detector and nothing is committed; gaps beyond the 5 % / 60-min guide
  (straight-line filled, counted as distinct points); a rescaled target; a
  thin history. Issuing to the forecast store still needs the stage (the
  store reconciles against the designated column); CSV and HTML exports do not.
- **Readiness before the model loads**, every check with its number:
  dataset type, time column, step size, numeric target, history
  (≥ 3 × H + 32 points; 3–7 windows labelled thin), gaps (refused above 5 %
  missing or a single gap over 60 min), filled cells (kept in the context,
  left out of the scoring), and the model itself. TimesFM straight-line
  fills missing values silently; here the count is on the result.
- **Units guard.** If a cleaning stage rescaled the target (z-score, min–max,
  robust, log1p, Box-Cox, Yeo-Johnson), the run forecasts the snapshot from
  just before that step and says which — a forecast in z-units is useless
  for a schedule.
- **The dataset is never written.** Forecast rows are future timestamps with
  no measurement behind them; merged into the table, a later Step-7 run
  would train on them. Outputs are a **PREDICTED-marked CSV** with a `#`
  manifest, a **self-contained HTML chart**, and the **forecast store**
  (one record per lead 1..H from the run's origin, so live accuracy by lead
  time comes for free; reconcile/accuracy unchanged).
- **Why 2.5, not 3.0.** TimesFM 3.0 (31 Aug 2026) is stronger and takes
  covariates, but its weights are under the TimesFM Non-Commercial License
  (non-commercial, non-production). The extra pins `timesfm[torch]>=2.0.2,<4`
  and the adapter checks the 2.5 class is present rather than loading
  whatever is there. The pinned checkpoint revision is recorded on every
  result, export and store record.
- **Notebook parity, both directions:** `session.timesfm_status()`,
  `.timesfm_check(target, h)`, `.timesfm(target, h)` → a `TimesFMRun` with
  `.backtest`, `.forecast()`, `.export(path)`, `.issue()`, `.discard()`;
  `.timesfm_runs()` lists runs started from either side, and a run started
  in the notebook appears in the tab's list (and vice versa).
- Measured on this machine (6-thread CPU, no GPU): model ready in 2–6 s,
  8 windows + final at H=96 over ≤ 4,096-point contexts in one batched call
  in ~9 s. GPU not measured.
- `app/foundation/` (port, windows, scoring, fake, timesfm_adapter),
  `app/services/foundation_forecast_service.py`, `app/models/foundation_run.py`,
  `app/api/routes/foundation.py`, settings `TIMESFM_*`. 60 new tests, 34 UI
  checks; the live-model test runs only with `PREPRO_RUN_TIMESFM=1`.

### Fixed — Windows: PyTorch failed to load after the app (WinError 1114, `c10.dll`)
- pyarrow ships its own `msvcp140.dll`; once pandas had loaded pyarrow, PyTorch's
  `c10.dll` could not initialise and the TimesFM card reported a bare DLL error
  (pyarrow 18.1.0 bundles runtime 14.28; the system has 14.51; pyarrow 25 is
  unaffected). On Windows, when torch is installed, `app/__init__.py` now
  loads the system's own msvcp140.dll before anything else — one ctypes
  call, no cost — so both libraries share the newer runtime; importing torch
  first is the fallback, and `PREPRO_NO_TORCH_PRELOAD=1` turns both off. The
  status message names the clash and both remedies — import `prepro_auto`
  before pandas, or upgrade pyarrow — instead of "reinstall the package".

### Added — Every regression run shows its numbers and its actual-vs-predicted line
- The Evaluation panel opens with **MAE / RMSE / R² / MAPE tiles** from the
  champion's single test read, and every regression run — not only forecast
  runs — draws **actual vs predicted along the test rows** for the best model
  (`evaluation.over_rows`, thinned as the payload states, metrics computed on
  all rows), with its own "Open as HTML" file. The TimesFM card's result
  opens the same way: metric tiles, then the chart, then the baseline table.

### Added — Actual vs predicted, every run in the store, as one chart (and one file)
- **`GET /datasets/{id}/forecasts/series`** puts the target's realized
  actuals and every run's issued forecasts — trained Step-7 runs and
  TimesFM alike — on ONE time axis, persistence dotted underneath. The
  headline MAE is each run's error on the **same rows** (the moments every
  selected run predicted and that have an actual), so "A vs B" is like for
  like; each run's own-row MAE is reported separately. A dropdown picks
  **as issued (latest run)** or **one lead time only**.
- **Open as HTML.** The comparison chart, the TimesFM result chart and the
  Step-7 actual-vs-predicted chart each export as **one self-contained
  .html** — Plotly and the data embedded, a provenance manifest under the
  chart — that opens offline in any browser
  (`…/forecasts/series/export.html`, `…/timesfm/runs/{id}/export?fmt=html`,
  `/ml/runs/{id}/export?fmt=forecast_html`; `session.forecast_series()` /
  `.forecast_series_html(path)` in the notebook).
- `forecast_records` uniqueness now includes the lead time
  (`job, run, issue_time, horizon_steps`) — a Step-7 run has one lead per
  run, so its one-record-per-issue rule is unchanged. An existing SQLite
  database is rebuilt once on startup (`_ensure_forecast_unique_key`, every
  row kept; tested against an old-schema file).

### Changed — Every expression result now ends with approve or decline
- **The decision lives on the result card.** Each card the Expression tab
  renders finishes with its own decision row: the preview carries
  `✓ Approve — apply to the dataset` and `✕ Don't apply`, and an answer card
  carries `Apply this — show me the exact change first` and `✕ Clear`.
- **Declining is a real action, not a no-op.** It clears the card and says
  what happened ("Not applied — the dataset is unchanged"), so a stale result
  can never be left on screen and mistaken for something that was applied.
- **Approval stays next to the before/after.** An answer card never applies
  anything: approving something you have not seen the effect of is not
  approval, so the approve button exists only on the preview, one click away.
  Each button also names its own consequence — approving runs it on the full
  dataset as one undoable step; declining leaves the dataset exactly as it is.
- **An answer that produces a column of values, with no column named to hold
  it, now points at the field** instead of failing into a server error.

### Fixed — A rewritten expression was disclosed on the answer but not the preview
- Typing `df = df[...]` is accepted and the leading `df = ` is stripped. The
  read-only evaluate said so; the **preview did not** — which is the one
  screen that carries the approve button. `/transform/expression/preview` now
  returns `rewritten`, and the preview shows `Read as: …` above the
  before/after. Approving a silently altered expression is not approval.

### Added — Raw vs current, as charts
- The **before/after Dashboard** (Transform → Dashboard) and the **Export
  step's "Before & after" panel** now draw the comparison, not only tabulate
  it. Both read the same `/viz/dashboard` payload the tables are built from,
  so a bar and its table row cannot disagree.
- **Change from raw** — rows, columns, missing cells and duplicate rows as
  percent change. Percent is what lets four KPIs of wildly different
  magnitude share ONE axis; the absolute before → after counts ride along in
  the hover so the percentage never has to be taken on trust. A KPI whose raw
  value was 0 has no denominator: it is **named underneath with its real
  numbers** rather than drawn as a meaningless bar or quietly dropped.
- **Missing values by column — raw vs current** — two bars per column on one
  percent axis, never a second scale. Sorted worst-first, capped at 15
  columns with the remainder disclosed, and columns that exist on only one
  side (added or dropped) are counted out loud since they have no pair.
- Only KPIs with a defined "better" direction (missing cells, duplicates) get
  a verdict colour. Rows and columns moving is neither good nor bad on its
  own, so those bars stay the neutral data hue.

### Fixed — Dark mode contrast
- **Table heads, active tabs, the primary button and the user chat bubble
  were white-on-white in dark mode.** They painted `var(--ink)` and lettered
  it `#fff`; in dark `--ink` is near-white. They now use `--solid` /
  `--on-solid`, which stay a raised dark surface and legible text in dark.
- **White text on the light dark-mode accents** (buttons, badges, step dots,
  the split bar, selected column chips) sat at ~2:1. `--on-accent` /
  `--on-accent2` flip with the theme.
- **Hardcoded light surfaces** — inputs, ghost buttons, stage tabs, the drift
  file pickers, the AI-settings panels and two table headers — were `#fff` /
  `#fafafa` / `#f0ede4` and stayed light under a dark theme with light text
  on them. All now sit on `--card` / `--paper` / `--tint`.
- **Status tag pastels** (`#dbeafe`, `#dcfce7`, `#fef3c7`, `#e7e5e4`) became
  `--tint-info/good/warn/mute`, with dark counterparts.
- **Black-alpha washes** (`rgba(0,0,0,.03–.05)` behind code, chips, impact
  notes and bar tracks) are invisible on a dark surface; they are now
  `--wash`, which inverts to a white-alpha in dark.
- **Faint secondary text** (`#4a463d`, 11 sites) became `--ink-2`, and the
  `#3f6212` / `#9b1c1c` verdict colours became `--ok` / `--crit`, so all
  three follow the theme.
- **The correlation heatmap's neutral midpoint is now the card surface**
  instead of white, so a zero correlation reads as "nothing here" in either
  theme rather than a white block punched into a dark page; the number
  printed in each cell picks black or white from its own fill's luminance.
- **`tests/ui/theme_contrast.js` (72 checks)** parses the real token blocks
  and computes WCAG contrast for every pair the page paints, in both themes,
  and fails below the floor. Readability is now arithmetic, not opinion.

### Changed — Chart series colours are a validated, theme-aware set
- Six categorical slots (`--chart-c1…c6`) replace the four inline hexes the
  multi-line and donut charts used. Both the light and the dark set clear all
  six palette checks — lightness band, chroma floor, adjacent-pair CVD
  separation, normal-vision floor and contrast against their own surface.
  The old set had `#15803d` next to `#be123c`: ΔE 1.4 under deuteranopia,
  i.e. one colour to a red-green colourblind reader.
- `--chart-ref` in light mode was `#98a2b3` — 2.13:1 against a panel, below
  the 3:1 floor for a graphical mark. It is now `#6b7280` (4.50:1).

### Added — Three more chart options in Visualize & metrics
- **Time series — compare several columns**: 2–6 numeric columns over one
  datetime axis, one trace each, fixed hue order, legend always on. It stays
  on ONE shared axis (a second y-axis can make any two shapes agree), and
  when the selected series differ in magnitude by more than 50× the chart
  says so outright instead of drawing one of them as a flat line.
- **Share (donut)** for a categorical column: the tail beyond N slices is
  FOLDED into one "other" slice server-side — never dropped — so the whole
  still sums to every row (asserted in tests).
- **Cumulative distribution** for a numeric column: read off the column's
  real quantiles (no binning, nothing smoothed), drawn as the step function
  a CDF actually is, with the y axis pinned to 0–100%.

### Added — Dark mode
- **A theme toggle in the rail** (remembered per browser; the first visit
  follows the OS `prefers-color-scheme`). Dark mode re-points the SAME token
  names, so every surface, border, input and chart follows without any
  per-component restyling.
- **Charts follow the theme.** The chart palette now READS the CSS tokens at
  draw time instead of hardcoding hex, and switching the theme repaints the
  plots already on screen through a redraw registry — including the forecast
  chart's "actual" line, which was a hardcoded slate that would have
  disappeared against a dark surface.

### Changed — Forecast and time-series charts read like an operations chart
- The actual-vs-predicted chart now uses **one unified hover** (all three
  series in a single readout), a **rangeslider** that opens on the last
  quarter of the test window and reaches the rest, persistence as a dotted
  reference line under the two real series, and a headline annotation:
  `16 step(s) ahead · model MAE 0.412 · persistence 0.480 · skill +14.2%`.
  Those numbers come from the run's SINGLE test read over all test rows —
  never recomputed from the thinned chart points, which would quietly
  disagree with the leaderboard.
- The Visualize time-series chart gets the same rangeslider + unified hover:
  a month of 15-minute blocks is unreadable at full width.

### Added — Interactive charts in Visualize and the metric counter
- **The Visualize section's charts are now interactive** (hover readouts,
  zoom, pan, box-select) via the already-vendored Plotly bundle — histogram,
  categorical bar, aggregate-by-category, missing-by-column (horizontal,
  sorted worst-first, with the row count in the hover), scatter, and time
  series. Same computed numbers as before; only the rendering changed.
- **Box plots keep their five-number summary** but are drawn as shapes with
  the quartiles, whiskers and outlier count in the hover — the basic bundle
  has no box trace, so the summary is drawn rather than faked.
- **The metric counter and "Ask (AI)" answers get a chart**: matches vs
  non-matches, matches in the data hue and the remainder in reference grey.
- **Raw vs current** is now a grouped bar on ONE axis with shared bins and a
  legend — the comparison is only honest when both versions are measured on
  the same scale (the per-version panels below keep their own scales, as
  before).
- **Nothing breaks if the bundle can't load.** Every chart falls back to the
  existing inline SVG renderer — which also remains the renderer for the
  correlation heatmap, since the basic bundle registers only bar/scatter/pie.
  `withPlotly` now takes a per-caller fallback instead of a hardcoded one.
- New `tests/ui/viz_plotly_checks.js` (35 assertions, run under pytest)
  executes the real chart code against a stubbed Plotly: every trace type is
  one the vendored bundle actually registers, every chart has a hover layer,
  line gaps stay gaps, and the whole page script is parse-checked.

### Fixed — Expression tab: broken examples, rejected `df = …`, silent typos
- **Click-to-try examples and history were visibly corrupted.** They inlined
  JSON-quoted expressions into `onclick="…"`, so any example containing a
  quote (i.e. every one that names a column) truncated the HTML attribute
  and leaked its tail onto the page as text. Both lists now stash the
  expression and reference it by index — quote-safe by construction, with a
  UI check that fails if an expression is ever inlined into an attribute
  again.
- **`df = df[…]` is accepted.** Writing the filter the way it reads in a
  notebook was refused over its punctuation; the leading `df = ` is now
  stripped when the right-hand side is a valid expression, and the rewrite
  is DISCLOSED in the response note and recorded in the audit log — never
  silent. `df["col"] = …` still asks for the target box, because that one is
  genuinely ambiguous.
- **Column typos name the closest match** instead of echoing a bare
  KeyError: `No column named "Avc)". Did you mean "Avc"? Column names are
  case- and space-sensitive.` — with the dataset's actual columns listed
  when nothing is close. Applies to evaluate, preview and apply alike.

### Added — Expression tab: inspect → preview → approve (no direct apply)
- **A read-only Evaluate mode**
  (`POST /datasets/{id}/transform/expression/evaluate`, the "Evaluate —
  answer only" button): run an expression in the SAME sandbox apply uses and
  get the ANSWER, never a mutation — a scalar shows its value
  (`((df["a"]==0) & (df["b"]==0)).sum()` → the count), a boolean mask shows
  its true-count and share, a numeric Series its sum/mean/min/max and first
  values, a frame its shape + sample with an explicit "applying this would
  REPLACE the dataset" note. Nothing is committed, nothing is logged; every
  answer card says "read-only — dataset untouched".
- **Mask answers offer the follow-up**: one click writes the
  `df[~(...)]` / `df[(...)]` drop/keep filter into the editor (quote-safe),
  ready for Preview change.
- **No more direct apply.** The "Run expression" button is gone: the flow is
  Evaluate (question) or Preview change (exact before/after diff — shape
  delta, columns, dtype changes, samples), and the change is applied ONLY
  from the preview's "Looks right — apply it". Each applied change remains
  one undoable version; the sandbox rules are identical across all three
  endpoints.

### Added — Post-1.1.0 polish: operational-forecast UI, trend flag, UI cleanup
- **An Operational Forecasts panel in the workbench** (forecast runs): issue
  from the latest row, reconcile actuals, and a live accuracy table per
  (run, horizon) with skill vs persistence — plus the **skill-vs-lead-time
  chart** ("live, from realized actuals") once two or more horizons hold
  reconciled records, and start/stop controls for the interval scheduler
  with its process-bound scope shown in the status chips.
- **A degradation trend on the accuracy endpoint**, rule stated beside the
  numbers: with ≥ 20 reconciled records per (run, horizon), the most recent
  quarter's RMSE is compared against the earlier three-quarters'; recent
  > 1.5× earlier flags "degrading" (chip in the UI, numbers in the payload);
  fewer records says "needs ≥ 20 to assess", never a guess.
- **UI cleanup:** one shared form language for every time-series panel
  (labelled fields in a responsive grid instead of placeholder-only inputs —
  physics site facts, weather fetch, farm/template JSON editors), shared
  bar/chip styles for the importance panel and status lines, consistent
  actions rows. No behaviour changes — the Node checks that pin the
  behaviour all pass unchanged.
- **The workbench UI checks moved into the repo** (`tests/ui/ts_ui_checks.js`,
  56 assertions incl. executing the real stage-list JS under Node) and run
  as part of pytest via `tests/test_ui_checks.py` — skipped visibly when
  Node is not installed, never silently.
- `examples/notebook_example.py` now documents the full time-series workflow
  (launch → physics → farm → weather → forecast training → store →
  deliverable template).

### Added — Time series T11: parity wrap-up + the forecast train-script export
- **The training-script export now reproduces FORECAST runs.** The emitted
  standalone script builds the shifted label in-script (same sort rule, same
  tail drop), applies the H-row purge between train and test and
  `gap=H` in every walk-forward fold, inlines the ClipRegressor wrapper
  (pandas + scikit-learn only — no app import), and verifies the
  persistence AND physics baselines on the same test rows alongside the
  champion's numbers. On the reference run all 10 recorded numbers
  reproduce to 10 decimals in a subprocess; shuffled-target data trips a
  MISMATCH exit 1 — the seal now covers the full renewable-forecasting
  pipeline end to end.
- **Notebook parity closed:** `result.contract()` on any TrainResult,
  `session.contract(run_id)` and `session.prune_run(run_id, threshold,
  apply=...)` join the T5–T10 session methods (physics, farm, weather,
  forecasts, templates); the phased wrappers (`session.plan_split /
  .candidates / .plan_tuning / .compare / .ai_plan`) pass the forecast
  fields through unchanged. The bidirectional dataset sync is untouched —
  configs (farm, physics, templates) live on the job and both surfaces
  read the same record.

### Added — Time series T10: deliverable templates (the output schema designer)
- **The dataset in the exact shape an offtaker/SLDC expects.** A template is
  an explicit recipe — per column: source, output name, aggregation method
  (mean/sum/first/last/min/max), and a scale factor WITH the user's stated
  reason ("kW over 15 min → MWh") — validated against the current data,
  saved on the job, rendered as CSV or JSON preview
  (`POST/GET /datasets/{id}/templates`, `.../templates/{name}/render`, the
  Export step's Deliverables panel, `session.save_template/.render_template`).
  The tool supplies arithmetic; the user supplies semantics; the manifest
  repeats every recipe so the reader can check it.
- **The manifest travels WITH the file**: CSV deliverables carry it as `#`
  comment lines (pandas reads the table back with `comment='#'`), naming
  each column's kind and recipe, the aggregation, the timezone note, and
  the rendering moment.
- **Predicted ≠ measured, permanently.** A column sourced from the forecast
  store (`"source": "forecast:latest"` or `forecast:<run_id>`) is ALWAYS
  marked PREDICTED in the manifest — with the run id, model, horizon(s),
  and the join rule (latest issue per target time) — and the manifest says
  the marking cannot be turned off. Forecast target times beyond the
  dataset are APPENDED as future rows (a schedule file's whole point),
  with actual columns empty there and the count disclosed.
- **India 96-block scheduling**: an optional block column (block 1 =
  00:00–00:15), offered only when the OUTPUT step really is 15 minutes —
  the exact `date, block, avcmwh, injmwh, predicted_inj_mwh` deliverable
  renders end-to-end in the tests, arithmetic hand-checked.
- **Presets are starting points generated from THIS job's columns** (raw /
  hourly / daily / india_96_block, the last only on 15-min series; the
  forecast column appears only when the store holds records) — ordinary,
  fully-editable templates the moment they're saved.

### Added — Time series T9: evaluation UI + the model card
- **Actual vs predicted OVER TIME.** Forecast runs' Phase-5 evaluation now
  carries a `forecast_series` block — actual, predicted, and the persistence
  baseline laid along the test window's OWN timestamps (captured during the
  same single test read, via the same ordering function the split used) —
  and the workbench draws it as the first chart, persistence dashed, with
  the thinning and time-axis notes printed under the panel.
- **The model input contract** (`GET /ml/runs/{id}/contract`, plus a panel
  with the pkl download): generated by INTROSPECTING the fitted artifact —
  each required raw column with its dtype, the preprocessing branch it
  actually flows through (read off the fitted ColumnTransformer, e.g.
  "SimpleImputer → StandardScaler"), and its permutation importance
  normalised 0–1. The behaviour notes state what predict really does
  (missing column → NaN for the imputer; extra column → ignored and
  reported), and forecast runs carry their semantics ("a prediction from a
  row at time t describes the target at t + H") and the clip bounds.
- **Evidence-gated pruning** (`POST /ml/runs/{id}/prune`, plus the
  importance panel's dropdown): drop features below a normalised-importance
  threshold, then re-run the champion's cross-validation on the kept set —
  a CV-ONLY before/after comparison; the test set is not read, and the
  payload says so. The UI states the caveat that gates everything: a
  near-zero bar can mean redundant-with-a-correlated-twin, not useless —
  the CV comparison, never the bar, is the referee. `apply=true` trains the
  pruned configuration as a NEW sealed run (its own single test read),
  preserving forecast semantics, baselines, and the clip. Features with no
  recorded importance are never dropped; runs without importance get a 422
  naming the fix (train with importance=True).
- Permutation importance now records EVERY input column (the old top-20 cut
  would have hidden exactly the weak tail pruning needs); forecast-run
  re-runs restore the SOURCE target first, so the label is never shifted
  twice.

### Added — Time series T8: forecast store + scheduler
- **A persistent forecast store** (`forecast_records`): every issued
  prediction is keyed (issue_time, target_time) with the horizon, the
  champion's value AND the persistence prediction captured from the same
  row at the same instant — so live skill against the must-beat baseline is
  computed from what was actually known at issue time, never reconstructed.
- **Issue** (`POST /datasets/{id}/forecasts/issue`,
  `session.issue_forecasts([...])`): one prediction per trained forecast
  run from the LATEST data row. issue_time is the data's own timestamp, not
  the wall clock — deterministic, and re-issuing on unchanged data is an
  idempotent skip, so a scheduler tick can never spam duplicates.
  target_time = issue_time + horizon × the detected step. Guards: forecast
  runs only, this job's runs only, time-series jobs only, each with the
  reason in the 422.
- **Reconcile** fills actuals only from REALIZED rows — a target_time with
  no data row (or a NaN) stays open; nothing is interpolated. **Accuracy**
  groups reconciled records by (run, horizon): MAE/RMSE of the model and of
  persistence over the same records, live skill = 1 − rmse_model/rmse_pers.
  Overlapping scheduled runs populate several horizons per target_time —
  the skill-vs-lead-time curve falls out of the store's key design.
- **An in-process scheduler with its scope stated, not implied**
  (`POST/GET/DELETE .../forecasts/schedule`): a daemon-thread loop running
  issue + reconcile at the chosen interval (default 2 h), first tick
  immediate, bad runs refused loudly at start, a failing tick recorded in
  the status rather than raised. The status payload says it plainly: the
  loop lives with the server process; production cadence belongs to OS
  cron / Task Scheduler hitting the issue endpoint — records land in the
  DB either way.

### Added — Time series T7: forecast training (horizon, purge, baselines, clip)
- **The sealed training engine can now forecast.** `forecast_horizon=H` on
  the spec (workbench Forecast panel, REST, or `prepro_auto.train(...)`)
  makes the label the target's value H steps AHEAD: rows are sorted by the
  time column, `target__hH = target.shift(-H)` is built, the last H
  unlabelable rows are dropped, and the CURRENT value stays a feature (lag-0
  autoregression). One shared function does this for the Phase-1 preview,
  the Phase-2/3 plans, and the run — identity-asserted in tests, so the
  preview and the training can never disagree about the label.
- **Purge gaps, disclosed.** A training row's label lives H steps in its
  future, so H rows are removed between train and test (they belong to
  neither side) and every walk-forward fold keeps a `gap=H` before its
  validation window — no training label may come from inside the rows that
  judge it. The preview prints the counts; a test proves each fold's gap.
- **Baselines the forecast must beat.** Persistence (predict y(t+H) = y(t))
  is always scored — on the SAME validation folds during selection and the
  SAME single test read as the champion; `forecast_baseline_col` adds a
  physics estimate alongside it. The champion's skill
  (1 − error_model/error_baseline) is computed at the moment of the test
  read, never from a second look; during manual selection the baselines'
  CV numbers are visible while the test side stays sealed. On the reference
  fixture the leaderboard tells the honest story: the champion beats
  persistence by 6.8% at 4 steps and ties the true-signal physics baseline
  (skill −0.007 — you cannot beat knowing the answer plus noise).
- **Skill decays with lead time, and the tooling shows it:**
  `prepro_auto.train_horizons(df, target, horizons=[1, 4, 16, 96], ...)`
  runs one SEALED run per horizon (each reads its own test partition once)
  and returns the skill-vs-lead-time curve — +0.196 at 1 step, +0.068 at 4
  on the fixture.
- **Serve-time clipping inside the shipped pipeline.** `clip_min`/`clip_max`
  wrap the champion in a ClipRegressor INSIDE the evaluated pipeline —
  physical outputs live in [0, rated], and the configuration the test read
  judges is the configuration that ships (pkl included).
- Time-series jobs auto-fill `time_column` from the Time Index stage's
  designated column; the workbench Train tab shows the Forecast panel for
  time-series jobs and renders the baseline/skill table under the
  leaderboard with the formula stated.

### Added — Time series T6: farm layout + weather connectors
- **Per-asset farm layout** (`POST /datasets/{id}/farm`, `session.farm(...)`,
  or the Physics tab's Farm panel): asset id, coordinates, rated capacity,
  hub height / tilt / azimuth — validated (unique ids, plausible coordinates,
  a > 500 km span is refused as a coordinate typo) and summarised with
  computed facts: span in km and how many weather-model grid cells the
  assets cover at a stated spacing (default 9 km). More than one cell is the
  measured reason per-asset weather exists at all.
- **Open-Meteo connector with the train/serve-skew rule built in.**
  `source="archive"` (the default) fetches from the HISTORICAL FORECAST
  archive — past forecasts, never reanalysis — because a model trained on
  cleaned reanalysis sees better inputs in training than production will
  ever provide; `source="live"` is for operations. The model id is a
  parameter (Open-Meteo's catalog names change), recorded in the audit log,
  never assumed.
- **Per-asset fetch, honest aggregation, honest merge.** Each asset is
  fetched at its own coordinates; the report shows requested vs returned
  coordinates (and the km moved) per asset. Up to 8 assets get per-asset
  columns; a capacity-weighted farm aggregate is always emitted (arithmetic
  verified against hand computation in tests). The merge into the dataset is
  a versioned snapshot + TransformationLog row carrying the full request and
  the match-rate arithmetic; naive timestamps REQUIRE utc_offset_hours —
  off-by-hours joins look plausible and are silently wrong. Duplicate
  fetches are refused; undo removes the columns.
- **Disclosures preserved end to end:** 15-minutely values of hourly-native
  models (ECMWF) are labeled as the provider's temporal interpolation in the
  report, the audit log, and the UI; the pipeline.py export marks the
  weather step as a LOUD network-dependent gap (provider, model, source,
  added columns) instead of silently dropping it.
- **CFSv2 long-range source** (16–30 day horizons, where the ECMWF feed
  ends) as an operational helper generalised from a production script:
  multi-asset BILINEAR grid extraction (the script used nearest-point),
  the same two-height shear fit with per-row method column, and permanent
  honesty labels (~100 km effective resolution, 6-hourly, |U|-only lower
  bound). GRIB decoding needs the new optional extra
  `pip install prepro-auto[cfsv2]` (~30 MB); everything else imports without
  it and the guard names the extra.
- Plane-of-array transposition for tilted panels moves to a later slice —
  closed-form Erbs + isotropic transposition keeps it pvlib-free when it
  lands; the farm config already stores tilt/azimuth per asset.

### Added — Time series T5: the renewables physics pack
- **A Physics stage for wind and solar plants** (`ts_physics`, the "Physics"
  tab). Site facts the data cannot supply — hub height, coordinates, rated
  power, which clock the timestamps are on — are configured once (workbench
  form, request body, or `session.physics(...)`), stored on the job, and
  reused by every later run.
- **Wind:** hub-height wind speed via the per-timestep TWO-HEIGHT shear fit
  (Hellmann α from the measured profile, clamped to [0, 0.5]) with an
  explicit fallback hierarchy — degenerate layer → fixed α from the low
  level, near-calm → fixed α from the high level, hub between the heights →
  log-height interpolation, single height → fixed-α power law — and a
  per-row `method` column, so no row's provenance is ever silent. Plus air
  density p/(R·T) (hPa/Pa and °C/K auto-detected by magnitude, conversion
  disclosed), v³, specific power ½ρv³ (the actual kinetic flux through the
  rotor), and power-curve region flags whose cut-in/rated/cut-out are shown
  as typical-turbine defaults to replace with the datasheet's. On a fixture
  built from a planted α = 0.30 profile the fit recovers 0.300.
- **Solar:** sun position via the NOAA closed-form algorithm (Delhi noon
  checks out at 52.9°); timezone honesty is enforced — timestamps without a
  zone REQUIRE utc_offset_hours, because sun angles on an unknown clock are
  confidently wrong. Clear-sky GHI (Haurwitz) and clear-sky index
  kt = GHI/GHI_clear, defined only with the sun ≥ 5° up (grazing-angle
  ratios are meaningless and left NaN, disclosed); NOCT cell temperature.
- **Physics QC:** night production, power above 105% of rated, and
  production below cut-in are flagged in `{power}__was_implausible` —
  values never altered — and the time-series quality score now counts these
  flags in its outliers dimension ("+ N physics-implausible value(s)
  flagged by the physics stage").
- **Column mapping is evidence-based:** a role maps only when the column
  NAME matches its pattern AND ≥ 70% of values sit in the physically
  plausible range (both cited on the card); odd names use explicit
  `columns` overrides, validated against the current frame.
- Everything in the executable path is closed-form numpy — the exported
  pipeline.py replays the shear fit, sun position, clear-sky, and QC with a
  differential test proving script == engine including the per-row method
  column. pvlib (plane-of-array transposition, Ineichen clear-sky) arrives
  with T6's farm layout as the optional `[solar]` extra.

### Added — Time series T4: the time-series quality score
- **Time-series jobs are now scored with 7 time-aware dimensions**
  (temporal completeness 25 · timestamp integrity 20 · cell completeness 15
  · outliers+stuck 15 · frequency regularity 10 · type mismatch 10 · span
  sufficiency 5) everywhere quality appears — profile, live View score,
  before/after comparison — through one `quality_for()` entry point, so a
  time-series job is never judged by tabular dimensions anywhere in the app.
- **Every deduction is weight × severity with the rule printed beside the
  measured numbers** ("0 unparseable + 0 null + 3 duplicate + 10 backward =
  13 of 387 rows (3.4%); rule: 33% damaged = full loss"). All 7 dimensions
  are always listed, zero-point ones included, so the arithmetic is complete
  on screen; the breakdown's own note replaces the tabular footer in the UI.
- **No defect is counted twice, and no artifact is counted at all:** a grid
  row whose raw data columns are ALL NaN is a missing time step (dim 1), not
  a pile of missing cells (dim 3); engineered feature columns are excluded
  from cell completeness and the outlier scan (a lag column's NaN head is by
  construction, and its values copy the base column's spikes) with the
  exclusion disclosed; runs of a column's dominant value (night zeros) are
  not counted as stuck — the same rule the outlier stage applies.
- **The score reflects cleaning:** on the reference fixture the score improves,
  and the remaining deduction is exactly the 20-step outage left NaN by
  design plus the masked invalid readings — real absence stays visible, and
  a dataset with no usable time axis caps at ≤ 40 with the reason on each
  failed dimension.
- Cost-capped for live use (the View panel recomputes it per refresh): the
  outlier scan assesses at most 10 raw numeric columns on an evenly-spaced
  ≤10k sample — both caps disclosed in the dimension detail when they bite.

### Added — Time series T3: the feature-engineering stage
- **A new final stage for time-series jobs** (`ts_features`, the "Features"
  tab): lag features, rolling windows, and calendar features as decision
  cards — every suggestion computed from this dataset, leakage-safety stated
  on the card rather than assumed.
- **Lags are evidence-guided.** Candidates are the short lags plus the
  daily/weekly periods the detected frequency defines (96 steps = 1 day at
  15-min); each candidate's coefficient is measured against the ±1.96/√n
  significance band and only lags that clear it are suggested (capped at 5,
  strongest first). With `prepro-auto[timeseries]` installed the evidence is
  PACF (each lag's DIRECT contribution); without it, plain ACF — and the card
  says which method produced its numbers and why PACF is sharper. A
  pure-noise column earns no lag card at all. Alternatives carry their own
  lag sets (suggested / lag-1-only / lag-1+seasonal).
- **Rolling windows cannot leak.** Mean/std over ~1 h and ~1 day of steps,
  computed on the series SHIFTED BY ONE — the window at time t summarises
  rows up to t−1 and never contains the row it describes (a test spikes the
  current row and asserts its own rolling value doesn't move).
- **Calendar features are span-gated.** Time-of-day only for sub-daily data,
  day-of-week only when the span covers ≥ 2 weeks, seasonality only past a
  year — an 8-day file is never offered "seasonal position". Circular
  quantities get sin/cos pairs (23:45 sits next to 00:00 on a circle, not
  across a cliff at 0).
- Additive and idempotent: rows untouched, existing columns never
  overwritten (skips disclosed in the audit trail), lag/rolling heads left
  NaN with the count recorded. The exported pipeline.py replays all three
  actions, differential-tested against the engine.

### Added — Time series T2: time-aware cleaning
- **Missing values become gap-structured on time-series jobs.** Each column's
  card cites its measured gap anatomy (cells, runs, longest run, share in
  short runs, lag-1 autocorrelation of the observed values) and recommends by
  it: time-weighted interpolation for smooth signals, forward-fill for
  state-like ones — both fill ONLY runs ≤ 4 steps and leave longer outages
  NaN, because filling an outage invents data. Every filled cell is flagged
  in a `{col}__was_imputed` shadow column. Interpolation weights by the
  actual time axis (a 15-min neighbour counts more than an hour-away one)
  and discloses when it must fall back to positional.
- **Suppressed methods are disclosed, not silently missing.** KNN and MICE
  appear greyed-out in the dropdown with the reason (they borrow from
  "similar" rows regardless of WHEN they happened — leakage across time);
  the global median stays available but demoted, with its failure mode
  stated on the option.
- **Outliers: Hampel + stuck-sensor, replace-never-drop.** Values are judged
  against their rolling window (≈2 h of context, ≥25 points, 3×true-windowed-
  MAD) so daily peaks aren't "outliers" against the global distribution;
  flagged values are replaced with the local median and marked in
  `__was_replaced`. Frozen sensors (runs of one identical value ≥ 5× the
  column's median natural run length) are masked to flagged NaNs. Long runs
  of the DOMINANT value (night zeros, "off") are review-only cards — often a
  legitimate state. Row-dropping is a disclosed suppression: deleting a row
  deletes a timestamp. All repair cards cap below auto-approve (0.88).
- **Correlation stops trusting shared trends.** On time-series jobs every
  correlated-pair card also shows the DIFFERENCED correlation (step-to-step
  changes); when the changes barely co-move, the card says the raw number is
  likely shared trend and the drop-confidence follows the differenced one.
- **Two real bugs found by building this, both fixed globally:**
  numeric-identifier typing required only >95% uniqueness, so every noisy
  continuous float (~100% unique by nature) was typed "identifier" and
  silently excluded from scaling/correlation — it now also requires
  integer values; and the Hampel MAD was a rolling-median-of-deviations,
  which collapses to ~0 on monotone segments (the centered window median IS
  a data point there) and flagged ordinary values at absurd scores — it is
  now the true windowed MAD, with a differential export test proving the
  standalone pipeline.py reproduces the engine bit-for-bit.
- **Ordering guard:** time-aware cleaning refuses to run before the Time
  Index stage has been run AND executed, with the reason in the 422.
- New optional extra `prepro-auto[timeseries]` (statsmodels, ~35 MB) is
  declared for the upcoming feature-engineering stage (STL, PACF); the T2
  cleaning path deliberately uses none of it — STL-based outlier detection
  would make a 35 MB optional dependency load-bearing for reproducing a
  cleaning run, so it arrives with T3 where it is analysis-only.

### Added — Time series T1: dataset type + the time-index stage
- **A dataset is now either `tabular` (default, unchanged) or `time_series`** —
  chosen at upload (workbench radio), in `launch(df, dataset_type=...)`,
  or `launch_file(...)`. Existing databases migrate additively (new columns
  only); nothing changes for tabular users.
- **Stage 0 for time-series jobs: the time index.**
  `POST /datasets/{job_id}/stages/time_index` (or the workbench's Time Index
  tab) detects the time column — every candidate scored by measured evidence
  (parse rate, monotonic fraction, uniqueness; Unix-epoch numbers auto-detected
  by unit; bare "2021"-style integers excluded, with the rule stated) — then
  creates ordered repair cards: parse (timezone status disclosed: naive kept
  as written, zoned/mixed-offset normalised to UTC), chronological sort,
  duplicate timestamps (keep last/first/average; exact repeats may
  auto-approve because dropping them is lossless, conflicting values are
  capped below auto-approve so a human always reviews), and detected
  frequency + gap inventory (mode step, % conformance, every gap counted)
  with an optional reindex to the grid that inserts countable NaN rows —
  off-grid timestamps are kept, never snapped, and irregular series are
  recorded as irregular rather than forced onto a grid.
- **The diagnosis is saved on the job** (`ts_meta`: column, timezone status,
  frequency, conformance, gaps, coverage) and returned by
  `GET /datasets/{job_id}` for later stages and the notebook.
- **Honesty guards that came out of building this:** the correlation stage no
  longer flags a time-series job's designated time column as an id-like leak
  (unique timestamps are the definition of a time index); skipped repair
  steps degrade with a stated reason instead of failing (reindex on
  still-duplicated timestamps says why it did nothing); overriding the time
  column re-runs the whole analysis so no card cites numbers from the old
  column; and the exported pipeline.py replays every ts_ step with a
  differential test proving script == engine.
- Card alternatives can now carry `params` end-to-end (dropdown → override →
  execution) — needed for keep-last/first/average and use-column-X choices.

### Added — Notebook parity for the phased workflow, and honest legacy cleanup
- **The five phases and the AI planner are now first-class from a notebook.**
  `session.plan_split(...)` previews the exact split; `session.candidates(...)`
  returns the scored catalog as a DataFrame (factor arithmetic included);
  `session.plan_tuning(...)` prices the search; `session.compare(...)` trains
  and returns a CV-ONLY leaderboard — no test number exists to leak — and
  `.select()` performs the single test read (a second select raises, with the
  reason); `session.ai_plan("goal")` returns the validated plan with the AI's
  reasons and the validator's corrections, and `.compare()` runs it through
  the same phases. Everything calls the same service layer the web UI calls —
  same guards, same seals, printable objects with the full payload attached.
- **`prepro_auto.train(...)` now does what its docstring claimed.** The
  docstring promised strict (raw + recipe) training for session inputs while
  the code silently trained trusted. It now takes `mode="trusted"|"strict"`:
  the default stays trusted (no silent behavior change for existing users),
  strict genuinely replays the recipe from the raw upload per fold, and the
  docstrings say exactly that.
- **The pre-phase standalone `/train` page is retired.** It presented the old
  single-shot flow — including per-model test scores the engine no longer
  computes — with full confidence. Old links now redirect (job preserved) to
  the workbench's phased Train step. `POST /ml/suggest` remains for old
  clients but is marked deprecated in OpenAPI, pointing at `/ml/candidates`.
- ROADMAP.md caught up with everything shipped since b3.

### Added — Training, C2: the training-script export
- **A run can now prove itself outside the app.** `GET /ml/runs/{run_id}/export
  ?fmt=train_script` emits a Python script that re-runs the training — pinned
  columns, same split and seed (only this run's strategy is emitted, spelled
  out), same preprocessing, the champion in its shipping configuration with
  tuned parameters baked in — and then compares every reproduced number
  (champion CV mean/std, each holdout metric, the tuned decision threshold)
  against the values recorded in the run. Exit 0 = the report reproduces;
  a mismatch names the numbers that moved and exits 1. The tests execute the
  emitted scripts in a subprocess and a shuffled-target dataset trips every
  check — the script's self-verification demonstrably bites.
- **Trusted runs emit fully standalone code** (pandas + scikit-learn only, the
  finisher and frequency encoder spelled out line by line — a reviewer reads
  every step that touches data, and the tests run it from a bare directory to
  prove there is no hidden dependency). **Strict runs embed the exact recipe
  the run trained with** — captured on the artifact at training time, not
  recompiled later — and rebuild it via `prepro_auto`, declared in the header.
- **Calibrated runs carry both configurations**, because they are two
  different models with different jobs: the uncalibrated candidate (what CV
  compared) and the calibrated champion (what the single test read evaluated).
  The champion code is emitted from `clone()` of the shipped pipeline's model
  step — the configuration that actually shipped, not a reconstruction.
- The script states its provenance: recorded scikit-learn version, which data
  file it expects (the prepared export for trusted, the raw upload for
  strict), and a `--tol` flag for cross-version drift. The Export panel gained
  the "Training script (.py)" card; a pending (unselected) run refuses the
  export with a 409 like every other read.

### Added — Training, C1: the AI trainer
- **The LLM plans; the sealed engine runs.** `POST /ml/ai/plan/{job_id}` sends
  the LLM COMPUTED FACTS about the current dataset (the same privacy-filtered
  schema brief the chat assistant uses, plus measured distinct counts, missing
  shares, datetime-parseability and repeat structure) with the user's goal, and
  gets back the same plan a person fills in by hand — target, split, candidates,
  tuning, mode — each field with a stated reason. The AI computes none of the
  numbers: approval fills the ordinary phase controls and runs the ordinary
  endpoints (CV-only comparison, champion pick, single test read).
- **Every field is validated against the real data, and every correction is
  disclosed.** A hallucinated target is refused with the closest real columns;
  a case slip is rescued and noted; unknown or uninstalled models are dropped
  and the honest baseline restored; a time column that cannot be ordered, a
  group column that never repeats, or a split key that is the target are
  removed with the measured reason; ranges are clamped; classification-only
  extras are switched off for numeric targets; strict mode downgrades to
  trusted only when strict provably cannot see the target. The validated plan
  is then run through the engine's own Phase-1 guards (`plan_split`) before it
  is shown — a plan the engine cannot run is refused with the engine's message.
- **The metric stays the engine's decision.** The plan carries the user's goal
  as text; `select_primary_metric` derives the metric exactly as a manual run
  does, and the UI credits it: "derived by the engine, not the AI".
- The AI panel sits above Phase 1: describe the goal, read the plan (reasons,
  validator corrections, engine-derived metric and real row counts), then
  "Apply & compare on CV" or apply-only to review each phase first. A notebook
  push invalidates a displayed plan loudly. Works with any configured provider
  (Groq/OpenAI/Anthropic/Gemini/Mistral); without one it explains how to enable
  it — and the phases remain fully usable by hand.

### Added — Training, Phase 5: evaluation
- **The champion's evaluation detail is captured during the single test read
  and stored with the run.** `evaluate_champion` now records, alongside the
  headline metrics: predicted-vs-actual points, residual quantiles (regression);
  confusion matrix, per-class precision/recall/F1/support, ROC and PR curves
  oriented to the declared event class (classification). Rendering is a replay
  of stored numbers — nothing re-reads the test partition — and the payload
  survives a restart with the persisted run.
- **Sampling is disclosed, aggregates are not sampled.** Point clouds beyond
  2,000 points ship a seeded sample with both counts stated; every matrix,
  curve, quantile and table is computed on ALL test rows first. Curves are
  thinned to ≤256 evenly-spaced points (endpoints kept).
- **The Phase-5 panel renders the report with a vendored Plotly** (basic
  bundle, ~1 MB, MIT, served at `/vendor/plotly.js` — fully offline, loaded
  lazily on first render): predicted-vs-actual with the y = x identity line and
  residuals-vs-predicted for regression; ROC (with AUC) and precision–recall
  (with the prevalence no-skill line) for binary. The confusion matrix is a
  color-scaled table, per-class detail beside it. Models without
  `predict_proba` still get curves from decision scores — labelled as such,
  with no threshold claimed. Chart colors were validated with a palette
  checker (the workbench teal failed the chroma floor as a data mark and was
  snapped one step to `#0d9488`; CVD separation and contrast pass).
- The decision-threshold note states its provenance ("F1-optimal, chosen
  out-of-fold on TRAIN — the test set had no say"); run reports
  (`GET /ml/runs/{run_id}`) now include the selection fields and the
  evaluation payload.

### Added — Training, Phase 4: selection
- **The leaderboard you choose from is now cross-validation only.** Previously
  every candidate was scored on the test set and those scores were displayed —
  which spends the test set on the comparison and lets it shape the choice.
  `train_candidates()` runs the comparison with the test partition unread;
  `evaluate_champion()` then reads it exactly once, for the one model that
  ships. `POST /ml/train/session/{job_id}` with `selection: "manual"` returns
  the CV-only board (no holdout numbers exist to leak);
  `POST /ml/runs/{run_id}/select` evaluates the chosen champion. A second
  selection on the same run is refused with a 409 — evaluating another model
  against the same rows would turn the test set into a validation set — and
  predict/export/report on a pending run get a 409, not a confusing 404. The
  one-shot path (notebook, upload, `selection: "cv"`) keeps working: it
  auto-selects the CV winner and evaluates it once.
- **Strict mode now trains strict (A2).** The strict/trusted toggle previously
  changed only what the previews reported; the run always trained on the
  prepared frame. `train_from_session` now resolves the same frame the
  previews described: strict replays the cleaning recipe from the RAW upload,
  re-fit inside every CV fold — the STRICT guarantee is earned, not asserted.
  An engineered target in strict mode fails at train time with the same
  explanation the previews give.
- **The model that is evaluated is the model that ships (A3).** With
  calibration on, the holdout metrics used to come from the uncalibrated CV
  fit while a calibrated artifact shipped — two different models, one number
  claimed for both. The champion is now evaluated in its shipping
  configuration (tuned parameters + calibration wrapper, fit on train), the
  decision threshold is chosen out-of-fold on the same probability scale, and
  refit-on-full happens only after evaluation. A test recomputes the metrics
  from the shipped pipeline and asserts identity with the report.
- **The positive class is computed, not alphabetical (A3).** Binary ranking
  metrics (ROC-AUC, average precision, the decision threshold) now treat the
  TRAINING partition's minority class as the event, with the counts stated in
  the report — the old convention (last in sort order) scored whatever label
  happened to sort last, and crashed outright on string labels
  (`pos_label=1 is not a valid label`). CV scorers, the threshold, and the
  holdout all describe the same declared event class now.
- **Grouped classification stratifies its folds (A3).** `cv_splitter` uses
  StratifiedGroupKFold for grouped classification (GroupKFold stays for
  regression): groups stay whole AND each fold keeps the class proportions,
  so a rare class cannot vanish from a fold and turn its score into noise.
  The Phase-1 preview reports the new splitter.
- The Phase-4 panel renders the CV board (mean ± std, tuned params, fit time),
  preselects the CV winner, records whether the champion was user-chosen or
  auto-confirmed, freezes the board after the single evaluation, and the final
  leaderboard marks runner-ups "sealed" instead of inventing test numbers.

### Added — Training, Phase 3: tuning
- **Hyperparameter search is now planned before it runs, and the plan is a
  promise.** `POST /ml/tuning/{job_id}` returns, per selected model, the search
  space, the resolved method, and the price in fits (settings × folds, summed
  into a total). `trainer.train()` imports the same `adapt_space` /
  `resolve_method` functions the plan calls — an identity a test asserts — so
  the spaces and methods shown are the ones that execute.
- **Search spaces are the algorithm's standard ranges reshaped by MEASUREMENTS
  of the training partition**, every reshape citing its arithmetic: k-neighbour
  values that exceed the smallest CV fold's rows are dropped (and ≈√n is added
  on large data); MLP architectures with more weights than training rows are
  dropped; boosted trees lose unlimited depth when a fold holds under 1,000
  rows; single/bagged-tree depths whose balanced tree could not be filled are
  removed as redundant with `None`; wide data (<10 rows per encoded feature —
  the same threshold Phase 2 uses) gets one extra decade of stronger
  regularisation and loses all-features bagging. A parameter never comes back
  empty; the nearest feasible value is substituted and the substitution noted.
- **"Auto" is arithmetic, not taste**: exhaustive grid when the space fits the
  tuning budget (a grid over the same space costs no more fits than sampling
  and misses nothing), randomized sampling otherwise — resolved per model, with
  both numbers in the stated reason. Optuna falls back to randomized search
  with an explicit note when it is not installed, instead of silently.
- **The decision threshold no longer reads the test set.** It was tuned on
  holdout probabilities — a hyperparameter chosen by test rows, contradicting
  the seal the Split panel promises. It is now chosen on out-of-fold
  predictions over the training partition (same CV folds, one extra fit of the
  best model per fold). A test corrupts ONLY the test partition's labels and
  asserts the holdout metrics move while the threshold does not.
- The Phase-3 panel sits between Candidates and training: method + budget
  controls, per-model cards showing the fit arithmetic, the method's reason,
  and the space table with adaptation notes inline. The leaderboard records
  which search each model actually got (`tuning_method`). A notebook push
  invalidates the plan and re-prices it after candidates refresh.
- `SpecBody.tuning` is validated against the six strategies; `/ml/catalog`
  lists `auto`; the legacy Setup select gained it too.

### Fixed — histogram binning at float64's edges
- Charting a column of ±1.8e308 extremes (or comparing versions of one)
  returned a 500: the value span overflows to infinity and numpy surfaces that
  as an IndexError (the overflowed bin index), which the ValueError-only
  handler missed. Both chart and compare routes now guard the degenerate range
  before binning — constant columns get a single honest bucket, unbinnable
  spans get a clean 422 with advice — and catch both error types.

### Added — Training, Phase 2: candidates
- **Every catalog model is now scored against YOUR dataset, with the arithmetic
  shown.** `POST /ml/candidates/{job_id}` combines two kinds of knowledge and
  keeps them separate on purpose: `MODEL_PROFILES` documents each ALGORITHM's
  operating envelope (how much data it needs, how it behaves when features rival
  rows, how its cost scales, whether it can weight a rare class — properties of
  the algorithms, cited per entry), while `dataset_traits()` MEASURES this
  dataset. A candidate's score is a base from its tabular track record plus a
  signed adjustment per matched factor, each carrying the numbers that produced
  it ("needs roughly 2,000+ training rows; this split provides 176"). The
  recommended model is simply the top scorer — there is no hand-picked default
  left anywhere in the path.
- **The scores demonstrably move with the data** (pinned by tests): 180 rows ×
  70 features ranks regularised linear above boosting and the MLP; 30k rows
  ranks boosting first; a 4% minority class credits class-weighted models and
  penalises KNN; kernel SVMs get slower-and-lower past ~20k rows.
- **Traits come from the TRAINING partition of the Phase-1 split** — the same
  shared primitives, same seed — because choosing models by looking at full-
  dataset statistics lets the test rows influence a modelling decision. A test
  asserts the scored row count equals the split preview's train count.
- **Rows-per-feature is computed against the post-encoding width** (mirroring
  the trainer's own preprocessing: one-hot ≤20 categories, frequency above), so
  a 25-category column counts as the 25 columns the model actually sees.
- **Preselection is one model per family** — three flavours of boosting agree
  with each other by construction, so a useful comparison needs candidates that
  can disagree — plus the regularised linear baseline, always: if nothing beats
  the baseline, that is the most important thing the leaderboard can say.
  Removing the baseline warns. The policy itself is returned in the payload.
- The Phase-2 panel replaces the old single-select "Choose a model" cards:
  multi-select, factor arithmetic per card, cost chips (fast/moderate/slow),
  install-needed flags, and a show-all toggle over the whole scored catalog.
  The approved set flows directly into training as its model list.
- Strict/trusted mode changes the scored feature set; an engineered target in
  strict mode is refused with an explanation (and a plain typo is told it is a
  typo, not sent to a mode where it also fails).

### Added — `session.df`, and a Train-step sync gap closed
- **`session.df`** returns the live dataset, re-read on every access, so
  `session.df.head()` is never stale. `session.current()` still returns a
  snapshot — an ordinary DataFrame that later browser edits cannot reach into.
  That distinction surprises people (`cleaned = session.current()` then editing
  in the UI leaves `cleaned` unchanged, as any Python variable would), so it is
  now named in the API rather than left to be discovered.
- **The Train step was not refreshing on external changes.** `view-train` was
  missing from the sync's refresh list, so a push from the notebook left the
  split panel's target and split-key dropdowns listing columns that no longer
  existed, and any split summary on screen described a replaced version. It now
  re-fetches its columns and re-runs the preview if one was displayed.

### Added — Training, Phase 1: the split
- **The Train step now starts with the split**, previewed before anything is fit.
  `POST /ml/split/{job_id}` returns the partition the run will actually use: train
  and test row counts, the target's distribution on each side, the exact
  cross-validation fold sizes, the leakage scan, and — for a time or group split —
  proof it did what it claims (the train/test time boundary, or the count of
  groups appearing on both sides, which must be zero).
- **The preview is the split, not an estimate.** `holdout_split`, `cv_splitter`
  and `resolve_frame` moved into a new `app/ml/split.py` and the trainer now
  imports them from there, so the preview and the run are literally the same
  functions with the same seed. A test asserts the partitions match across every
  strategy, test size and fold count — approving a preview means something only
  if it binds.
- **Choosing strict or trusted now shows its cost up front.** The preview lists
  which feature columns each mode can see, and names the engineered columns that
  strict cannot rebuild from the raw upload. That trade-off used to be
  discoverable only by training twice and comparing scores.
- **Configurations that cannot produce a valid split are refused with a reason** —
  a test size that rounds to zero rows, fewer training rows than folds, a time
  column that is not orderable, a group column with one value, an all-null or
  single-valued target. Previously several of these surfaced deep inside sklearn.
- Split keys are excluded from the feature matrix even when named explicitly, so
  a timestamp or a customer id can no longer end up as a model input.
- The Train step's opening claim was rewritten: it previously stated that
  preprocessing is re-fit from raw data inside every fold, which is true only on
  the notebook path.

### Fixed (critical) — the exported pipeline did not match the workbench
- **Every Transform-section step was silently dropped from the exported
  pipeline.** All 18 presets, batch transforms and sandboxed expressions were
  written into the script's `STEPS` list — so they *looked* handled — but
  `apply_step()` only ever knew the fitted cleaning actions (impute/scale/
  encode/outliers) and returned the frame untouched for everything else. A
  pipeline that dropped a column, renamed one, filtered rows or added a computed
  feature reproduced none of it, and said nothing. Each of those steps now emits
  the real pandas that reproduces it, generated by the same routine the AI chat
  uses and covered by a differential test against the engine.
- **Notebook edits never reached the export at all.** `session.update(df)`
  committed a snapshot but wrote no audit entry, so the generated script skipped
  it silently and produced a different dataset than the workbench held. A
  notebook edit is arbitrary user code and genuinely cannot be replayed from a
  recipe — so it is now recorded (with the shape delta, columns added/removed
  and dtype changes) and the script emits a clearly-marked gap *at the right
  point in the sequence*, warning on stderr and reporting the count at the end.
  Set `STRICT_MANUAL_GAPS = True` to make it raise instead — worth doing in CI,
  where a silently incomplete pipeline is worse than a failure.
- **Undone steps were still exported.** Undo moves the job's active pointer but
  leaves the audit rows in place, and the export read all of them, so a step the
  user had stepped back past was still replayed. `TransformationLog` now carries
  the `snapshot_version` it produced; the export replays only the active chain,
  and a discarded redo branch takes its audit rows with it.
- **The generated script could not even be imported.** `STEPS` was written with
  `json.dumps`, which emits `null`/`true`/`false` — `NameError`s in a `.py`
  file. Any job containing a column-less step (a batch transform, `drop_columns`,
  a notebook edit) produced a script that died before processing a row. Now
  emitted as Python literals.
- Steps are ordered by version rather than wall-clock timestamp, so the replay
  sequence is the real one, and the audit report follows the same history.

### Fixed (critical) — analysis quality
- **Every decision-card confidence was a hardcoded constant.** Each stage returned a
  fixed number per branch regardless of the data, so a pair correlated at 0.999 and
  one at 0.851 both showed 0.72 — and that card contradicted its own dropdown, which
  used `|corr|`. Confidences are now computed from the evidence that drove the
  recommendation (missing rate, modified-Z and flag rate, normality p-value, skew,
  outlier share, cardinality, `|corr|`), clamped to an honest 0.50–0.95 band so
  nothing claims certainty or reads as a coin flip.
- **The expression sandbox rejected most real pandas.** The assignment detector was a
  regex for `=`, so ANY keyword argument was refused — `pd.to_numeric(df["x"],
  errors="coerce")` and `.clip(lower=0)` were both "assignments". The token filter was
  a case-insensitive substring match, so columns named `important_flag`,
  `opening_price` or `cost_input` were rejected as containing `import`/`open`/`input`.
  Meanwhile it failed OPEN on unlisted file I/O (`pd.read_fwf`, `pd.read_xml`,
  `np.loadtxt`, `np.save`, `df.to_markdown` all passed). Validation now runs on the
  parsed syntax tree: keyword arguments and any column name are legal by construction,
  `.str`/`.map`/`.groupby(...).transform(...)` work as documented, and every
  `read_*`/`to_*`/`.apply`/`.eval`/`.query`/lambda/comprehension path is blocked.
- **A reordered Series was assigned positionally**, silently writing values against the
  wrong rows (`df["x"].sort_values()` with a target column). Results are now realigned
  by index; a length mismatch raises a clear 422 instead of a bare `ValueError` that
  the route reported as "job not found"; a DataFrame result with a target column is
  refused rather than replacing the whole table unannounced.
- **The quality score only looked at missing values**, so cleaning duplicates,
  outliers, constants, or inconsistent categories moved it not at all. It now also
  weighs duplicate rows, constant columns, mixed numeric/text columns, case and
  whitespace fragmentation in categoricals, and IQR-outlier prevalence — the same
  formula on both sides of every before/after comparison.
- **`viz/compare` histograms used independent bin edges per side**, so the raw and
  current panels had non-comparable x-axes — exactly the comparison the feature
  exists to make. The response now carries an `overlay` computed with shared bin
  edges / a shared category list, rendered as one paired-bar chart.
- **Chart endpoints returned 500s on ordinary data**: a NaN Pearson correlation (any
  constant column) broke JSON serialization, and ±inf values (trivially produced by
  the divide preset) crashed `np.histogram`. Both are now finite-guarded. The metric
  counter no longer accepts a non-boolean condition — `df["a"] - df["b"]` used to
  count every nonzero row and present the wrong number as an answer.
- **Chart labels were injected into `innerHTML` unescaped**, so a column name or CSV
  cell containing `<`, `&` or `"` broke the SVG (and was a stored-XSS vector). Every
  label, column name and stat now goes through `escapeHtml`/`attrEsc`.
- **A numeric target stored as text became a thousand-class classification**, which
  crashed inside `StratifiedKFold` on singleton classes. Text targets are now coerced
  to numbers when they parse; a genuinely high-cardinality text target is refused with
  an explanation instead. An unsupported `primary_metric` override was silently
  dropped by the scorer map, leaving the leaderboard ranking every model as a tie — it
  now fails loudly with the supported list.

### Fixed (critical) — found by adversarial review of the above
- **The expression sandbox was escapable to full RCE.** Denying attribute
  *names* does not restrict attribute *traversal*: `pd` and `np` are real
  modules whose submodules carry their own imports as ordinary attributes, so
  `pd.compat.os` **is** the `os` module — `pd.compat.os.spawnv(...)` launched a
  shell, and `os.remove` deleted a file, both through the normal Expression box.
  `np.savez_compressed`, `pd.ExcelWriter`, `pd.HDFStore` and
  `np.DataSource(...).open(url)` wrote files or fetched URLs without needing the
  trick at all. The expression now sees curated `pd`/`np` namespaces containing
  only vetted callables — there is no module to traverse — backed by AST rules
  that also refuse module-like names and file-API prefixes.
- **The generated notebook code disagreed with the engine in 10 ways**, two of
  them silent wrong answers: `filter_rows` with `>`/`>=`/`<`/`<=` and
  `group_aggregate` with `sum`/`min`/`max` dropped the `pd.to_numeric`
  coercions the engine performs, so on a text column (what `read_csv` gives for
  anything non-numeric) the snippet kept different rows and computed different
  numbers than Approve did. `filter_expr` spliced its condition into source
  unvalidated, so a condition the engine *rejected* still produced a runnable
  snippet. The rest crashed in the user's notebook on inputs the engine handles
  (categorical replace, all-null mode fill, unknown drop index, NA masks). Every
  preset is now covered by a differential test that runs both paths and compares
  the frames.
- **The quality score dropped after successful cleaning.** Imputation piles the
  fill value onto a large share of rows, which collapses the IQR, which made
  every untouched tail value look like a new outlier — the fence became an
  artifact of the cleaning rather than a property of the data. Reproduced in 11
  of 12 configurations, with the UI's own "improved" flag reading false. Spread
  is now measured with any dominant point mass excluded, so the measure stays
  comparable across versions while a genuine outlier population still counts.
- **Six chart 500s**, all on data a real CSV can contain: a null or a word in
  `bins`/`top`/`max_points`, a bool column (which the picker itself offers as
  numeric), ±inf reaching the JSON encoder from the box plot, and a constant
  column of very large integers that numpy refuses to bin. All now answer 200 or
  a clean 422. An undefined aggregate (std over single-row groups) reported a
  confident `0.0`; it now reports null and the chart draws a gap.

### Added — the quality score is now auditable
- `profile_dataframe` returns a **`quality_breakdown`**: every factor, what it
  measured, how many points it cost, its dimension (ISO/IEC 25012 vocabulary —
  completeness, validity, consistency, uniqueness, distribution, sufficiency),
  and whether it hit its cap. Surfaced on `GET/POST /datasets/{id}/profile` and
  under the Profile step, so a 72 can be read as "entirely duplicates" instead
  of taken on faith. Weights live in one named `QUALITY_WEIGHTS` table.
- The score is documented for what it is: **a progress indicator for one
  dataset's cleaning session, not a cross-dataset measurement.** The weights are
  considered judgements, not empirically calibrated constants, and caps create
  plateaus where further damage costs nothing — both now stated in the UI, the
  docstring, and the README rather than implied away by a confident number.

### Fixed — remaining hardcoded values
- **Semantic type-inference confidence was a constant per branch** while the
  reason beside it quoted the real measured rate: "92% of values match an email
  pattern" and "100% match" both reported the same certainty, and a column 96%
  unique scored the same "identifier" confidence as one 100% unique. Each branch
  now scales its confidence across the evidence it already measures (match rate,
  uniqueness, distinct count, average word length). Dictionary name-expansion
  does the same — expanding 2 of 2 name tokens now outranks expanding 1 of 5.
- Audited every remaining hardcoded number. The ones left are deliberate and
  documented: the PSI drift bands (0.10 / 0.25) are the standard published
  thresholds, `scale_none` at 0.95 for a binary column is definitional, and the
  "unknown type" 0.50 is an honest statement of ignorance.

### Added — visualization, expression, model guidance
- Five chart kinds covering the standard tabular-EDA toolkit: **box plot** (optionally
  split by category, with IQR-fence outlier counts), **correlation heatmap** (Pearson
  or Spearman, with the strongest pairs called out), **missing-value overview** (the
  canonical first look, sorted worst-first), **grouped aggregate** (mean/median/sum/…
  of a numeric column per category), and **time series** (auto-aggregated by
  day/month/year from the span). Datetime columns are now their own bucket instead of
  being lumped in with categoricals.
- **Expression dry run** (`POST /transform/expression/preview`): evaluates against the
  active data and reports the shape delta, added/removed columns, dtype changes, and a
  before/after sample — committing nothing. Plus a reference of what actually works,
  examples generated from *your* columns (the old ones hardcoded `revenue`/`Votes` and
  raised `KeyError` on every other dataset), and a click-to-reuse history of applied
  expressions read from the audit log.
- **Notebook-ready code from the AI chat**: proposals now carry `code_pandas`, a
  runnable snippet for a notebook where the dataframe is `df` — with a Copy button.
  Previously only single-expression proposals could be copied; multi-step plans showed
  non-runnable `op({params})` pseudo-code. Chat previews also simulate on the full
  frame (capped for large data) instead of a 2-row slice, so filters and dedups no
  longer preview as "nothing changed", and the reply reports the true shape delta.
- **Dataset-aware model recommendation**: `/ml/suggest` returns `recommendation_reason`
  and `dataset_traits`, and each candidate carries a `fit_note` written from this
  dataset's shape and class balance ("More features (400) than rows (2,000): trees
  fragment on wide data"). The recommendation itself now accounts for rows-per-feature,
  not just row count.
- Dashboard column status distinguishes **type changed** and **missing filled** from
  genuinely unchanged — a cast used to be labelled "unchanged schema".

### Fixed (critical)
- **The notebook and the workbench now stay in sync in both directions.**
  Launching the workbench from a notebook created two views of one dataset that
  could silently disagree:
  - Changes pushed with `session.update(df)` never reached an open browser tab.
    The page only re-read the dataset when you navigated between sections, so
    the section you were looking at kept showing the version it had loaded.
    A new `GET /datasets/{id}/state` endpoint carries a revision token that
    changes exactly when the active data changes; the workbench polls it (only
    while the tab is visible, and never during your own in-flight edits) and
    rebuilds the visible section, dropping the client-side caches — stage
    badges, decision cards, column chips, chart columns — that belonged to the
    replaced version.
  - `session.current()` now reads through a fresh session every time, and says
    so when the UI is holding decisions you approved but whose stage has not
    been executed — previously it just returned a frame that looked unchanged.
- **Cleaning stages analysed the current data through the RAW profile.**
  `job.profile_json` was written once from the uploaded file and never updated,
  yet every stage reads column types and missing rates out of it. So a stage
  re-run after cleaning still reported issues that were already fixed (the
  "missing 1223 → 0" badge never actually reached 0), columns added from the
  notebook were invisible to every stage, and dropped columns still produced
  decision cards. Stages now load their working frame through
  `load_active_and_sync_profile()`, which re-profiles the active version first;
  LLM-derived semantics carry over so the cheap re-profile costs no quality,
  and the raw quality score is preserved as the View section's baseline.
### Added
- `session.state()`, `session.status()` and `session.version` — the live
  version, its shape, undo/redo availability, open decisions, and anything
  approved in the UI but not yet executed.
- A sync indicator under the Undo/Redo bar showing the live version and whether
  the tab is still talking to the server.
- `revision` on the `/view` and `/history` responses.
### Changed
- `session.update(df)` re-profiles against the pushed frame and clears the
  decision cards computed against the frame it replaced (pass `reanalyze=False`
  to keep them); the transformation audit log is untouched.
- The generated `pipeline.py` reads `ORIGINAL_COLUMNS` from the raw upload
  rather than the job profile, so its schema guard keeps describing the input
  the script actually expects.

## [1.0.0] — 2026-07-04
First stable release. Everything developed under the `1.0.0b5`/`b6` internal betas
(never published to PyPI) ships here as the jump from the last public release,
`1.0.0b4`.
### Added
- **`app/ml` — the Step 7 model-training layer.** Leakage-safe: preprocessing is
  replayed from the cleaning recipe and re-fit inside every cross-validation
  fold, so target encoding can't leak. A ranked model zoo (gradient boosting,
  random forest, linear/logistic, MLP, plus custom scikit-learn/XGBoost/LightGBM/
  CatBoost estimators via an allowlisted import path), automated hyperparameter
  search (Grid/Randomized/Halving/Optuna), drift detection (PSI/KS), and
  reproducible pipeline/joblib/ONNX export. Reachable from the workbench's new
  "7 · Train" step or `/train?job=<job_id>` directly.
- New `group_aggregate` transform preset — group-by feature engineering (e.g.
  mean price per location) without leaving the browser.
- Contextual decision-card alternatives: per-column options with their own
  confidence score and a one-line explanation; one-hot is no longer offered
  for high-cardinality columns.
- Live issue-count badges on each Clean stage tab that update after execution
  (e.g. missing 1223 → 0 ✓).
- README "See it in action" demo-GIF section.
### Fixed (critical)
- **The recipe-replay preprocessor now guarantees a fully numeric training
  matrix.** Previously a categorical column with only an impute step (no
  encoder) reached the model as raw strings, failing every candidate model on
  real messy data; numeric-looking string columns (e.g. `"1843"`) were dropped
  instead of used. Both are now coerced/encoded automatically.
### Changed
- Executing a stage now auto-runs the next stage and shows its cards (no
  manual "Run stage" click).
- Decision-card dropdown shows each option's confidence and reason, updates
  live on selection, and keeps your choice after Override.
- Removed the redundant "keep as-is" dropdown option (the Skip button already
  covers it).
- Exported `pipeline.py` is now schema-aware: it embeds the original column
  list and **warns** when a future dataset adds columns (passed through
  uncleaned) or drops expected ones — instead of silently misleading. Never
  crashes on schema drift.
- Version bumped to `1.0.0`; `Development Status` classifier moved from
  `4 - Beta` to `5 - Production/Stable`.

## [1.0.0b5] — 2026-06-08
### Fixed (critical)
- **Exported `pipeline.py` is now transform-only and reproducible.** Previously the generated script re-`fit`'d scalers, imputers and encoders on whatever data it was given at run time, which caused train/serve skew and leaked test-set statistics (and target-encoding leaked the target). The engine now **persists the fitted state** (means, medians, scaler stats, category maps, target means, learned fill values) at clean time, and the exported script **only transforms** using those stored values. Verified by `tests/test_reproducibility.py` and an end-to-end run on held-out data.
- **One-hot encoding in the exported pipeline is now deterministic.** The category set and output columns are frozen at clean time, so new data always yields the identical columns in the identical order (missing categories → 0, unseen categories → `__other__`), instead of a column set that depended on the incoming data.
- **Target encoding no longer leaks.** Per-category means and the global mean are computed once on the training data and reused; unseen categories fall back to the stored global mean.

### Added
- **AI privacy controls.** New `app/services/privacy.py` masks PII (emails, phones, long IDs, card-like numbers, and all values from PII-named columns) before any sample is sent to an LLM provider. Two settings: `LLM_MASK_PII` (default on) and `LLM_SEND_VALUES` (set off to send no raw values at all). Covered by `tests/test_privacy.py`.
- **`SECURITY.md`** documenting the expression-evaluator mechanism, its honest limitations, the single-user/local trust boundary, and the AI data-privacy posture.
- Format-aware input loading in the exported pipeline (CSV / Parquet / Excel / JSON auto-detected) and Parquet output support — previously hardcoded to `pd.read_csv`/`to_csv`.
- 15 new tests (242 total).

### Changed
- README: corrected the data-privacy section to state exactly what the optional AI layer sends (it does **not** claim "no upload to any server" once AI is enabled); added the reproducibility guarantee to the Export step; described the expression evaluator honestly and linked `SECURITY.md`.
- Version bumped to `1.0.0b5`; the app version string is now `1.0.0b5`.

## [1.0.0b4] — 2026-05-31
### Fixed
- All README screenshot paths converted to absolute GitHub raw URLs — images now render on PyPI
- PDF documentation link converted to absolute GitHub URL — works on PyPI
- Removed three broken PDF links that returned 404

### Added
- Complete Guide PDF (docs/PrePro_Auto_Complete_Guide.pdf) — 13-page guide with all 11 workflow screenshots
- ROADMAP.md — released versions, in-progress, and planned features
- CONTRIBUTING.md — setup instructions and PR guidelines
- GitHub Actions CI workflow (pytest on Python 3.10/3.11/3.12)
- 11 workflow screenshots in README (all 6 steps + 6 transform sub-sections)

---

## [1.0.0b3] — 2026-05-30
### Added
- Drift detection UI in workbench
- Live RAM panel in sidebar (shows upload limits based on available memory)
- Cache-busting for static assets
- Helpful error messages for common mistakes (CLI vs notebook confusion)

### Changed
- Domain-agnostic engine (removed finance-specific presets)

---

## [1.0.0b2] — 2026-05-30
### Added
- `launch_file(path)` — load any file directly, auto-detects encoding (UTF-8/Latin-1/cp1252/BOM)
- Restructured README with full API reference table
- Explicit note clarifying CLI vs notebook usage

### Changed
- Test count: 196 → 200

---

## [1.0.0b1] — 2026-05-29
### Initial public release
- Notebook bridge: `prepro_auto.launch(df)` opens workbench against an in-memory DataFrame
- Web workbench with 6-step guided flow (Upload → Profile → View → Clean → Transform → Export)
- 5 cleaning stages: missing values (MCAR/MAR/MNAR), outliers (IQR + Hampel + Isolation Forest), scaling (normality-driven), correlation/leakage, encoding (cardinality-routed)
- 17 preset transforms + sandboxed pandas expression evaluator
- AI assistance via 5 providers (Groq, OpenAI, Anthropic, Gemini, Mistral)
- Before/after dashboard with KPI tiles
- Drift detection (PSI + KS)
- Three exports: cleaned data (CSV/Parquet), audit PDF, runnable pipeline script
- 196 tests
