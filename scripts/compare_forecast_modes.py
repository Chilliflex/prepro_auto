"""
Run-table mode against the row-shift mode, on the same periods.

Both modes get the same readings, the same learner and settings, the same
walk-forward test windows, and are scored on the same delivered periods.
Without --weather-cache neither mode uses weather; with it both do (below).

Row-shift mode is rebuilt here from what app/ml/forecast.py and the
ts_features stage do: for a horizon of H steps the label is the target H rows
later, the inputs are the row's own value plus its lags, shifted rolling
statistics and calendar parts, and one model is trained per horizon. It is
scored two ways:

  as it runs today     the inputs at time T include the reading labelled T,
                       which has not arrived when a run starts at T. This
                       score cannot be reached live.
  delay respected      the same recipe with the inputs taken at the last
                       reading a run at T really has (T - arrival delay).

With weather (--weather-cache and the site facts):

  run-table mode       reads, for a run at T, the newest weather run PUBLISHED
                       by T, and the domain module's inputs (wind: hub wind
                       through a power curve fitted per fold).
  row-shift,           the same published runs, joined to the label's period as
  delay respected      plain weather columns (what a per-row join can offer).
  row-shift, as it     the weather the older mode joins: a stitched archive, in
  runs today           which every hour comes from the newest run STARTED
                       before it. It is rebuilt here from the single runs. A
                       live forecast never has those runs yet, so this score
                       cannot be reached live either.

Usage:
  python scripts/compare_forecast_modes.py <readings.csv> --time ts --value v
         --period 900 --delay 1800 --every 7200 --horizon 16 --delivered 8 16
         [--capacity 100] [--placeholder 0] [--folds 2026-07-01 ... 2026-11-01]
         [--weather-cache DIR --domain wind --lat 18.8 --lon 75.6 --utc-offset 5.5
          --hub-height 120 --models ecmwf gfs --site-name NAME --offline]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402,F401  (loads the C++ runtime before pandas; see app/__init__.py)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.forecasting import backtest as BT  # noqa: E402
from app.forecasting import compare as CP  # noqa: E402
from app.forecasting import drivers as DR  # noqa: E402
from app.forecasting import folds as FD  # noqa: E402
from app.forecasting import learner as LN  # noqa: E402
from app.forecasting import quality as QL  # noqa: E402
from app.forecasting import run_table as RT  # noqa: E402
from app.forecasting.description import Description  # noqa: E402
from app.forecasting.modules import get as get_module  # noqa: E402

LAGS = [1, 2, 3, 4]


def row_shift_inputs(q: pd.DataFrame, d: Description) -> pd.DataFrame:
    """Per-row inputs as the ts_features stage builds them: the row's value,
    its lags, rolling mean/std over about 1 hour and 1 day (shifted by one
    row), and the hour as sine/cosine. Built on the cleaned input series."""
    v = q["clean_input"]
    hour_steps = max(2, int(round(3600 / d.period_seconds)))
    F = pd.DataFrame({"value": v}, index=q.index)
    for lag in LAGS:
        F[f"lag{lag}"] = v.shift(lag)
    base = v.shift(1)
    for w in (hour_steps, d.steps_per_day):
        r = base.rolling(w, min_periods=max(2, w // 2))
        F[f"roll{w}_mean"], F[f"roll{w}_std"] = r.mean(), r.std()
    return F


def weather_columns(ds, blocks: pd.DatetimeIndex, issue: pd.DatetimeIndex | None) -> pd.DataFrame:
    """Plain weather columns for `blocks`, one set per model.

    issue given: from the newest run published by each row's forecast time.
    issue None : stitched, from the newest run STARTED at or before each period
                 (what a historical-forecast archive returns)."""
    out = {}
    for name, model in ds.models.items():
        if issue is not None:
            runs = pd.DatetimeIndex(DR.run_for_issue(model, issue, ds.off))
        else:
            every = pd.Timedelta(hours=float(model.get("every_h", 6)))
            runs = pd.DatetimeIndex(DR.to_utc(blocks, ds.off)).floor(every)
        ds.store.ensure(name, model, runs.unique())
        vals = None
        for r in runs.unique():
            t = ds.table(name, r)
            if t is None:
                continue
            if vals is None:
                cols = list(t.columns)
                vals = np.full((len(blocks), len(cols)), np.nan)
            sel = np.flatnonzero(runs == r)
            vals[sel] = t.reindex(blocks[sel])[cols].to_numpy(dtype=float)
        if vals is not None:
            for j, c in enumerate(cols):
                out[f"{name}_{c}"] = vals[:, j]
    return pd.DataFrame(out, index=blocks)


def row_shift_forecasts(q: pd.DataFrame, d: Description, fr: BT.Frames,
                        respect_delay: bool, params: dict, ds=None) -> np.ndarray:
    """Out-of-sample row-shift forecasts for the scored rows of `fr`."""
    F = row_shift_inputs(q, d)
    cols = list(F.columns)
    target = q["clean_target"]
    delay_steps = int(round(d.arrival_delay_seconds / d.period_seconds)) if respect_delay else 0
    out = np.full(len(fr.y), np.nan)
    issue = pd.DatetimeIndex(fr.X["issue"])
    for k in d.delivered:
        H = k + delay_steps                     # steps from the input row to the period
        origin_of = lambda blocks: blocks - d.period * H
        # training rows: every grid row whose label is known, labelled H rows later
        y_all = target.shift(-H)
        blk = pd.DatetimeIndex(q.index) + d.period * H
        hour = blk.hour + blk.minute / 60.0
        A = F.copy()
        A["hour_sin"], A["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        acols = cols + ["hour_sin", "hour_cos"]
        if ds is not None:
            # delay respected: the run a forecast made at (period start - k periods) had;
            # as it runs today: the stitched archive
            W = weather_columns(ds, blk, blk - d.period * k if respect_delay else None)
            W.index = A.index
            A = pd.concat([A, W], axis=1)
            acols = acols + list(W.columns)
        for f, (train_end, a, b) in enumerate(fr.folds):
            te = (fr.fold_id == f) & (fr.k == k)
            if not te.any():
                continue
            # the same information boundary as the run-table mode: input rows up
            # to the last training run time, labels before the test window
            tr = (pd.DatetimeIndex(q.index) <= train_end) & (blk < a) & y_all.notna().to_numpy()
            m = LN.fit(params, A.loc[tr, acols].to_numpy(float), y_all[tr].to_numpy(float))
            rows = A.reindex(origin_of(fr.X.index[te]))[acols].to_numpy(float)
            out[te] = BT.clip(m.predict(rows), d)
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--time", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--period", type=float, required=True)
    ap.add_argument("--delay", type=float, required=True)
    ap.add_argument("--every", type=float, required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--delivered", type=int, nargs=2, required=True)
    ap.add_argument("--capacity", type=float)
    ap.add_argument("--placeholder", type=float)
    ap.add_argument("--folds", nargs="+", help="fold edges; the last one is the hold-out start")
    ap.add_argument("--weather-cache", help="folder of cached weather runs (enables weather)")
    ap.add_argument("--domain", default="wind", choices=["wind", "solar"])
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--utc-offset", type=float)
    ap.add_argument("--hub-height", type=float)
    ap.add_argument("--tilt", type=float)
    ap.add_argument("--azimuth", type=float)
    ap.add_argument("--models", nargs="+", default=["ecmwf", "gfs"])
    ap.add_argument("--site-name")
    ap.add_argument("--offline", action="store_true", help="read the cache only, never download")
    ap.add_argument("--out", help="write the result as JSON here")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.csv, parse_dates=[a.time])
    d = Description(target_column=a.value, time_column=a.time, period_seconds=a.period,
                    arrival_delay_seconds=a.delay, bound_min=0.0 if a.capacity else None,
                    bound_max=a.capacity, schedule_every_seconds=a.every,
                    horizon_steps=a.horizon, delivered_from=a.delivered[0],
                    delivered_to=a.delivered[1])
    rules = QL.default_rules(d)
    if a.placeholder is not None:
        rules.append({"rule": "placeholder", "value": a.placeholder, "run": 4})
    q = QL.clean_series(df[a.time], df[a.value], d, rules)
    if a.folds:
        plan = {"edges": a.folds, "holdout_start": a.folds[-1], "holdout_end": None,
                "embargo_seconds": d.horizon.total_seconds(), "inner_days": FD.INNER_DAYS}
    else:
        plan = FD.propose(q, d)
    ds = None
    if a.weather_cache:
        cfg = {"domain": a.domain, "latitude": a.lat, "longitude": a.lon,
               "utc_offset_hours": a.utc_offset, "hub_height_m": a.hub_height, "tilt": a.tilt,
               "azimuth": a.azimuth, "models": {m: dict(DR.CATALOG[m]) for m in a.models}}
        module = get_module(a.domain)
        need = ["latitude", "longitude", "utc_offset_hours"] + module.required_settings()
        if any(cfg[k] is None for k in need):
            ap.error("with --weather-cache give: " + ", ".join(need))
        store_ = DR.RunStore(a.weather_cache, a.lat, a.lon, a.utc_offset, DR.VARIABLES[a.domain],
                             fetch=not a.offline, site_name=a.site_name)
        ds = DR.DriverSet(cfg, store_, module, d.period)
    X = FD.before_holdout(RT.training_table(q, d), plan)
    if ds is not None:
        ds.ensure(pd.DatetimeIndex(X["issue"].unique()))
        X = RT.attach_drivers(X, ds, q, d)
    fr = BT.Frames(X, d, plan, ds)

    params = dict(LN.DEFAULT)
    store: dict = {}
    wx = {"drivers": list(a.models)} if ds is not None else {}
    tag = " + weather" if ds is not None else ""
    run_table = {f"run-table{tag}: value": {"target": "direct", "lead": "delivered", **wx},
                 f"run-table{tag}: change from last reading":
                     {"target": "resid_persist", "lead": "delivered", **wx}}
    if ds is not None:
        run_table[f"run-table{tag}: correction to the weather forecast"] = \
            {"target": "resid_weather", "lead": "delivered", **wx}
    preds = {"persistence": BT.predict({"baseline": "persistence"}, fr, store)}
    if ds is not None:
        preds["weather model alone"] = BT.predict({"baseline": "weather"}, fr, store)
    for n, spec in run_table.items():
        preds[n] = BT.predict(spec, fr, store)
    preds[f"row-shift{tag}, delay respected"] = row_shift_forecasts(q, d, fr, True, params, ds)
    preds[f"row-shift{tag}, as it runs today (not reachable live)"] = \
        row_shift_forecasts(q, d, fr, False, params, ds)
    t = BT.fold_table(preds, fr)
    rows = BT.same_rows(preds, fr)
    best_rt = min(run_table, key=lambda n: t.loc[n, "MAE"])
    v = CP.verdict(t, f"row-shift{tag}, delay respected", best_rt, fr.y[rows],
                   {n: p[rows] for n, p in preds.items()}, fr.X.index[rows], fr.fold_id[rows])
    pd.set_option("display.width", 200)
    print(f"Learner: {LN.backend()}, settings {json.dumps(params)}")
    print(f"Test windows: {plan['edges']}; scored on the same {int(t['n'].iloc[0]):,} periods\n")
    print(t[[c for c in t.columns if c.startswith("F")] + ["MAE", "RMSE", "bias"]]
          .round(3).to_string())
    r, b = v["rule"], v["resampling"]
    print(f"\n{best_rt} against row-shift (delay respected): wins {r['wins']} of {r['folds']} "
          f"folds, gain {r['gain']:.3f} vs fold noise {r['noise']:.3f} "
          f"({r['gain_share']:.1%} of the error); better in {b['win_share']:.1%} of "
          f"{b['n_boot']:,} day redraws ({b['days']} days). "
          f"{'Passes' if v['keep'] else 'Does not pass'} the keep rule.")
    result = {"table": json.loads(t.round(4).to_json(orient="index")), "plan_edges": plan["edges"],
              "best_run_table": best_rt, "keep": v["keep"], "rule": r, "resampling": b}
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
