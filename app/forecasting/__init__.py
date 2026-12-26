"""
Run-table forecasting engine (time-series jobs).

Pure code: no web, no database. Every module takes frames and a
`Description` and returns frames, so the same functions build the training
rows, the backtest and the live inputs.

  description.py  what the series is and how it is delivered (confirmed by a person)
  profile.py      measured proposals for the description, each with its evidence
  quality.py      flags, never edits: clean_target (hindsight) and clean_input (causal)
  run_table.py    one row per (forecast time, block): only what was known at that time
  features.py     model inputs from a run table, in named groups
  folds.py        calendar walk-forward folds with a time embargo, hold-out
  baselines.py    persistence, seasonal naive, climatology
  learner.py      LightGBM (or the sklearn fallback) behind one small interface
  backtest.py     out-of-sample forecasts per delivered block, fold tables
  compare.py      keep rule and day resampling

The rule behind every function: a run at time T may use only what a live run
at T would have had.
"""
