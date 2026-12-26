"""
The backtest: out-of-sample forecasts for every delivered period.

A "spec" describes one candidate:

  {"baseline": "persistence" | "day_ago" | "week_ago" | "climatology" | "weather"}
  {"target": "direct" | "resid_persist" | "resid_weather" | "share",   what the model predicts
   "drivers": [weather models the model reads],  (absent: no weather inputs)
   "lead": "delivered" | "all",              which periods one model is trained on
   "drop": [feature groups],
   "loss": "l2" | "l1" | "huber",
   "params": {...},                          learner settings
   "tune": bool,                             grid on the last days of each training window
   "pool": [partner keys]}                   train together with other series (see below)

For each fold the model is trained on runs before the test window (minus the
embargo) and forecasts the window's delivered periods. Every candidate is then
scored on exactly the same periods: the ones where all compared forecasts and
the clean target exist.

Baselines:
  persistence   the newest usable reading, held forward
  day_ago       the reading one day before the period (seasonal naive)
  week_ago      the reading one week before the period
  climatology   the training window's mean by period of the day, fitted per fold
  weather       the primary weather model's forecast in the target's unit, with
                no learning on top (wind: its hub wind through the power curve
                fitted on the fold's training rows)

Target "share" (modules that name a SCALE_COLUMN; solar: clear-sky power): the
model predicts the value as a share of that column and the forecast is the
share times the column. Rows are weighted by the column squared, so the loss
is still measured in the target's unit. It takes the part that is known by
physics (the sun's path) out of what has to be learned.

Pooling ("pool"): other series (Frames in `Frames.partners`, built with the
same plan) add TRAINING rows only. Every series is divided by its own size
(capacity), target and target-unit inputs alike, and a `series` column tells
them apart; forecasts are scaled back by this series' size. Partner rows obey
the same time cut as this series' rows in every split, and only this series is
scored.

With drivers, whatever the domain module fits (a power curve, ...) is fitted
again for every split on that split's training rows only, so no test data
shapes an input.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from . import features as FT
from . import folds as FD
from . import learner as L
from .description import Description

BASELINES = ("persistence", "day_ago", "week_ago", "climatology")
SHARE_MIN = 0.03        # "share" target: rows below this part of the largest scale are not learned from
BASELINE_LABELS = {"persistence": "Persistence (last reading held)",
                   "day_ago": "Same time yesterday",
                   "week_ago": "Same time last week",
                   "climatology": "Average by time of day",
                   "weather": "Primary weather model alone"}
GRID = {"num_leaves": [7, 15, 31, 63], "min_data_in_leaf": [20, 100], "lambda_l2": [0.0, 10.0]}
TUNE_LR, TUNE_ROUNDS = 0.1, [50, 100, 200, 400]


def key(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True)


def block_hours(d: Description) -> float:
    return d.period_seconds / 3600.0


def clip(p: np.ndarray, d: Description) -> np.ndarray:
    lo = -np.inf if d.bound_min is None else d.bound_min
    hi = np.inf if d.bound_max is None else d.bound_max
    return np.clip(p, lo, hi)


class Frames:
    """Model inputs computed once per run table and shared by every candidate."""

    def __init__(self, X: pd.DataFrame, d: Description, plan: dict, drivers=None):
        self.X, self.d, self.plan = X, d, plan
        self.F, persist = FT.model_frame(X, d)
        self.persist = persist.to_numpy(dtype=float)
        # drivers: a drivers.DriverSet whose columns are already in X (nwp_*)
        self.module = drivers.module if drivers is not None else None
        self.driver_cfg = drivers.cfg if self.module else {}
        self.active = (X["fc_active"].to_numpy(dtype=bool) if "fc_active" in X.columns else None)
        self.models = [m for m in (drivers.names if self.module else [])
                       if f"nwp_{m}_run_age_h" in X.columns]
        self._frames: dict = {}
        self.y = X["target"].to_numpy(dtype=float)
        self.k = X["k"].to_numpy()
        self.folds = FD.folds(plan)
        self.fold_id = FD.fold_ids(X, d, plan)
        self._split: dict = {}
        self.tuned: dict = {}            # spec key -> {fold: tuned settings}
        self.seasons = [FD.season_split(X, d, w) for w in plan.get("season_checks") or []]
        blk = pd.DatetimeIndex(X.index)
        self.slot = ((blk.hour * 3600 + blk.minute * 60 + blk.second)
                     // d.period_seconds).astype(int).to_numpy()
        self.partners: dict = {}         # key -> Frames of another series (same plan)
        self.partner_names: dict = {}    # key -> how a person knows that series
        tgt = X["target"].to_numpy(dtype=float)
        self.scale = float(d.bound_max) if d.bound_max else (
            float(np.nanmax(tgt)) if np.isfinite(tgt).any() else 1.0)

    def train_mask(self, frame_key) -> np.ndarray:
        """This series' training rows for a split named like the own split
        (("fold", f, inner) or ("season", i))."""
        if frame_key[0] == "fold":
            return self.split(frame_key[1], frame_key[2])[0]
        if frame_key[0] == "season":
            return self.seasons[frame_key[1]][0]
        raise ValueError(f"Unknown split {frame_key!r}.")

    def split(self, f: int, inner: bool):
        if (f, inner) not in self._split:
            self._split[(f, inner)] = FD.split(self.X, self.folds[f], self.plan, inner)
        return self._split[(f, inner)]

    def frame(self, key, tr: np.ndarray):
        """(model inputs, weather forecast or None, the module's persistence
        forecast or None) for one split. Whatever the module fits is fitted on
        `tr`, the split's training rows, only."""
        if self.module is None:
            return self.F, None, None
        if key not in self._frames:
            fitted = self.module.fit(self.X, tr, self.d, self.driver_cfg, self.models)
            Fm, weather, persist = self.module.features(self.X, self.d, self.driver_cfg,
                                                        self.models, fitted)
            extra = {f"{m}_{c[len(f'nwp_{m}_'):]}": self.X[c].to_numpy(dtype=float)
                     for m in self.models for c in self.X.columns
                     if c.startswith(f"nwp_{m}_x_") or c == f"nwp_{m}_day_old"}
            if extra:
                Fm = pd.concat([Fm, pd.DataFrame(extra, index=self.X.index)], axis=1)
            ens = FT.ensemble(Fm, self.module, self.models)
            if len(ens.columns):
                Fm = pd.concat([Fm, ens], axis=1)
            self._frames[key] = (pd.concat([self.F, Fm], axis=1), weather, persist, fitted)
        F, weather, persist, _ = self._frames[key]
        return F, weather, persist

    def columns(self, spec: dict, F: pd.DataFrame | None = None) -> list[str]:
        F = self.F if F is None else F
        return FT.columns(F, spec.get("drop", []), self.module, self.models, spec.get("drivers"),
                          spec.get("add", []))


def _baseline(name: str, fr: Frames, tr: np.ndarray, weather=None, persist=None) -> np.ndarray:
    if name == "persistence":
        return fr.persist if persist is None else persist
    if name == "weather":
        if weather is None:
            raise ValueError("The 'weather' forecast needs a weather model: none is configured.")
        return weather
    if name in ("day_ago", "week_ago"):
        return fr.X[name].to_numpy(dtype=float)
    if name == "climatology":
        ok = tr & np.isfinite(fr.y)
        mean = pd.Series(fr.y[ok]).groupby(fr.slot[ok]).mean()
        return pd.Series(fr.slot).map(mean).to_numpy(dtype=float)
    raise ValueError(f"Unknown baseline '{name}'.")


def _lead_groups(spec: dict, d: Description) -> list[list[int]]:
    lead = spec.get("lead", "delivered")
    if lead == "delivered":
        return [d.delivered]
    if lead == "all":
        return [list(range(int(d.horizon_steps)))]
    raise ValueError(f"Unknown lead structure '{lead}'.")


def _run_split(spec: dict, fr: Frames, f: int, inner: bool, variants: list[tuple]) -> dict:
    """Forecasts on a fold's delivered test rows (see _fit_forecast)."""
    tr, te = fr.split(f, inner)
    return _fit_forecast(spec, fr, tr, te, variants, ("fold", f, inner))


def _fit_forecast(spec: dict, fr: Frames, tr: np.ndarray, te: np.ndarray,
                  variants: list[tuple], frame_key=None) -> dict:
    """Train on the rows of `tr`, forecast the delivered rows of `te`; one
    array per variant (params as JSON, rounds). Variants with the same params
    share one fit and are read at different numbers of trees."""
    d = fr.d
    test = te & np.isin(fr.k, d.delivered)
    out = {v: np.full(len(fr.y), np.nan) for v in variants}
    F, weather, own_persist = fr.frame(frame_key, tr)
    persist = fr.persist if own_persist is None else own_persist
    if weather is not None:
        # each simple forecast stands in where the other has no value
        persist = np.where(np.isfinite(persist), persist, weather)
        weather = np.where(np.isfinite(weather), weather, persist)
    if spec.get("baseline"):
        p = _baseline(spec["baseline"], fr, tr, weather, persist)
        for v in variants:
            out[v][test] = p[test]
    else:
        cols = fr.columns(spec, F)
        pool = [k for k in (spec.get("pool") or [])]
        missing = [k for k in pool if k not in fr.partners]
        if missing:
            raise ValueError(f"Series to train with are not loaded: {missing}.")
        scale = fr.scale if pool else 1.0
        Fv, z, base, mult, weight, rows = _training_parts(spec, fr, F, weather, persist, tr, cols, scale)
        if pool:
            Fv = np.column_stack([Fv, np.zeros(len(Fv))])          # series 0: this one
            parts = []
            for i, pk in enumerate(sorted(pool), start=1):
                pf = fr.partners[pk]
                ptr = pf.train_mask(frame_key)
                pF, pw, pp = pf.frame(frame_key, ptr)
                ppersist = pf.persist if pp is None else pp
                if pw is not None:
                    ppersist = np.where(np.isfinite(ppersist), ppersist, pw)
                    pw = np.where(np.isfinite(pw), pw, ppersist)
                pv, pz, _, _, pwt, prow = _training_parts(spec, pf, pF.reindex(columns=pF.columns.union(cols)),
                                                          pw, ppersist, ptr, cols, pf.scale)
                parts.append((np.column_stack([pv, np.full(len(pv), float(i))]), pz, pwt, prow, pf.k))
        for ks in _lead_groups(spec, d):
            mtr, mte = rows & np.isin(fr.k, ks), test & np.isin(fr.k, ks)
            if not mte.any() or not mtr.any():
                continue
            A, b, w = Fv[mtr], z[mtr], (None if weight is None else weight[mtr])
            if pool:
                for pv, pz, pwt, prow, pk_ in parts:
                    sel = prow & np.isin(pk_, ks)
                    A, b = np.vstack([A, pv[sel]]), np.concatenate([b, pz[sel]])
                    if w is not None:
                        w = np.concatenate([w, pwt[sel]])
            fits: dict = {}
            for v in variants:
                pj, n = v
                if pj not in fits:
                    rounds = max(r for p_, r in variants if p_ == pj)
                    fits[pj] = L.fit({**json.loads(pj), "num_rounds": rounds}, A, b, w)
                m = fits[pj]
                pred = (m.predict(Fv[mte], num_iteration=n) if L.backend() == "lightgbm"
                        else m.predict(Fv[mte]))
                out[v][mte] = (base[mte] + (pred if mult is None else pred * mult[mte])) * scale
    out = {v: clip(p, d) for v, p in out.items()}
    if fr.active is not None:            # inactive periods (night) are 0 by physics
        out = {v: np.where(fr.active | ~np.isfinite(p), p, 0.0) for v, p in out.items()}
    return out


def _training_parts(spec: dict, fr: Frames, F: pd.DataFrame, weather, persist,
                    tr: np.ndarray, cols: list[str], scale: float = 1.0):
    """(inputs, what the model learns, what it is added to, what it is
    multiplied by, row weights, training rows) for one series. With scale != 1
    every value in the target's unit is divided by it (pooled series)."""
    y = fr.y / scale
    target = spec.get("target", "direct")
    mult, weight = None, None
    if target == "direct":
        z, base = y, np.zeros(len(y))
    elif target == "resid_persist":
        z, base = y - persist / scale, persist / scale
    elif target == "resid_weather":
        if weather is None:
            raise ValueError("The 'resid_weather' target needs a weather model.")
        z, base = y - weather / scale, weather / scale
    elif target == "share":
        col = getattr(fr.module, "SCALE_COLUMN", None)
        if col is None or col not in F:
            raise ValueError("The 'share' target needs a module with a physical scale "
                             "(solar: clear-sky power).")
        mult = F[col].to_numpy(dtype=float) / scale
        big = mult > SHARE_MIN * np.nanmax(mult[tr]) if tr.any() else mult > 0
        z, base = np.where(big, y / np.where(big, mult, 1.0), np.nan), np.zeros(len(y))
        weight = mult ** 2
    else:
        raise ValueError(f"Unknown target '{target}'.")
    G = F[cols]
    if scale != 1.0:
        G = G.copy()
        for c in FT.unit_columns(cols, fr.module):
            G[c] = G[c] / scale
    rows = tr & np.isfinite(z)
    if "train_ok" in fr.X.columns:  # days left out of training (never out of scoring)
        rows &= fr.X["train_ok"].to_numpy(dtype=float) > 0.5
    if fr.active is not None:
        rows &= fr.active            # nothing is learned from periods that are 0 by physics
    used = [m for m in (spec.get("drivers") or []) if m in fr.models]
    if used:        # a model that reads weather is trained on rows that have some
        rows &= np.any([fr.X[f"nwp_{m}_run_age_h"].notna().to_numpy() for m in used], axis=0)
    return G.to_numpy(dtype=float), z, base, mult, weight, rows


def _inner_mae(p: np.ndarray, fr: Frames, f: int) -> float:
    _, te = fr.split(f, True)
    m = te & FD.scored(fr.X, fr.d) & np.isfinite(p)
    return float(np.mean(np.abs(p[m] - fr.y[m]))) if m.any() else np.inf


def predict_fold(spec: dict, fr: Frames, f: int, tuned: dict | None = None) -> np.ndarray:
    """Test-window forecasts of one fold, with nested tuning when the spec asks."""
    if spec.get("baseline"):
        v = ("", 0)
        return _run_split(spec, fr, f, False, [v])[v]
    params = {**L.DEFAULT, "loss": spec.get("loss", "l2"), **spec.get("params", {})}
    if spec.get("tune"):
        best = None
        sklearn = L.backend() != "lightgbm"
        for combo in itertools.product(*GRID.values()):
            pp = {**params, **dict(zip(GRID, combo)), "learning_rate": TUNE_LR}
            # LightGBM reads one fit at several tree counts; the fallback refits.
            sets = ([[(json.dumps({**pp, "num_rounds": n}, sort_keys=True), n)] for n in TUNE_ROUNDS]
                    if sklearn else
                    [[(json.dumps({**pp, "num_rounds": max(TUNE_ROUNDS)}, sort_keys=True), n)
                      for n in TUNE_ROUNDS]])
            for variants in sets:
                o = _run_split(spec, fr, f, True, variants)
                for (pj, n) in variants:
                    s = _inner_mae(o[(pj, n)], fr, f)
                    if best is None or s < best[0]:
                        best = (s, {**pp, "num_rounds": n})
        params = best[1]
        fr.tuned.setdefault(key(spec), {})[f] = params
        if tuned is not None:
            tuned[f] = params
    v = (json.dumps(params, sort_keys=True), int(params["num_rounds"]))
    return _run_split(spec, fr, f, False, [v])[v]


def predict(spec: dict, fr: Frames, store: dict | None = None) -> np.ndarray:
    """Out-of-sample forecast of every scored test row (NaN elsewhere)."""
    store = {} if store is None else store
    kk = key(spec)
    if kk not in store:
        p = np.full(len(fr.y), np.nan)
        for f in range(len(fr.folds)):
            pf = predict_fold(spec, fr, f)
            m = fr.fold_id == f
            p[m] = pf[m]
        store[kk] = p
    return store[kk]


def _fixed_params(spec: dict, fr: Frames) -> dict:
    """Settings for a fit outside the folds (season check, hold-out). A tuned
    spec uses the settings chosen for its LAST fold: tuning again here would
    need a validation window of its own."""
    params = {**L.DEFAULT, "loss": spec.get("loss", "l2"), **spec.get("params", {})}
    if spec.get("tune"):
        if key(spec) not in fr.tuned:
            predict(spec, fr)
        t = fr.tuned.get(key(spec)) or {}
        if t:
            params = t[max(t)]
    return params


def predict_season(spec: dict, fr: Frames, i: int, store: dict | None = None) -> np.ndarray:
    """Forecast of season check `i`: the season is held out with a buffer on
    each side and the model is trained on the rest of the data. This is not a
    chronological test; it answers one question: does a change lose in a
    season the folds do not cover?"""
    store = {} if store is None else store
    kk = ("season", i, key(spec))
    if kk not in store:
        tr, te = fr.seasons[i]
        if spec.get("baseline"):
            v = ("", 0)
        else:
            params = _fixed_params(spec, fr)
            v = (json.dumps(params, sort_keys=True), int(params["num_rounds"]))
        p = _fit_forecast(spec, fr, tr, te, [v], ("season", i))[v]
        store[kk] = np.where(te & FD.scored(fr.X, fr.d), p, np.nan)
    return store[kk]


def season_scores(specs: dict, fr: Frames, store: dict | None = None) -> list[dict]:
    """Per season check: MAE of every named spec on the same periods."""
    out = []
    for i, w in enumerate(fr.plan.get("season_checks") or []):
        preds = {n: predict_season(s, fr, i, store) for n, s in specs.items()}
        rows = np.all([np.isfinite(p) for p in preds.values()], axis=0)
        out.append({"name": w.get("name", f"season {i + 1}"), "start": w["start"],
                    "end": w["end"], "n": int(rows.sum()),
                    "MAE": {n: (float(np.mean(np.abs(p[rows] - fr.y[rows]))) if rows.any()
                                else None) for n, p in preds.items()}})
    return out


def holdout_frames(X_all: pd.DataFrame, d: Description, plan: dict, drivers=None) -> "Frames":
    """Frames whose single test window is the hold-out. Training is every run
    before it, minus the embargo. Called only for the final read."""
    if not plan.get("holdout_start"):
        raise ValueError("This plan has no hold-out.")
    a, b = pd.Timestamp(plan["holdout_start"]), pd.Timestamp(plan["holdout_end"])
    hp = {"edges": [a.isoformat(), b.isoformat()], "holdout_start": None, "holdout_end": None,
          "embargo_seconds": plan["embargo_seconds"],
          "inner_days": plan.get("inner_days", FD.INNER_DAYS)}
    return Frames(X_all[X_all.index < b], d, hp, drivers)


# ── scoring ──────────────────────────────────────────────────────────────────
def score(y, p, hours: float) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"n": int(len(y)), "MAE": float(np.mean(np.abs(e))),
            "RMSE": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e)),
            "energy_error": float(e.sum() * hours), "actual_energy": float(y.sum() * hours)}


def same_rows(preds: dict, fr: Frames) -> np.ndarray:
    """The periods every compared forecast is scored on."""
    return (fr.fold_id >= 0) & np.all([np.isfinite(p) for p in preds.values()], axis=0)


def fold_table(preds: dict, fr: Frames) -> pd.DataFrame:
    """MAE per fold (F1, F2, ...) and overall scores per candidate, all on the
    same periods."""
    rows = same_rows(preds, fr)
    y, fid = fr.y[rows], fr.fold_id[rows]
    out = {}
    for name, p in preds.items():
        q = p[rows]
        r = {f"F{f + 1}": float(np.mean(np.abs(q[fid == f] - y[fid == f])))
             for f in np.unique(fid)}
        r.update(score(y, q, block_hours(fr.d)))
        out[name] = r
    return pd.DataFrame(out).T


def evaluate(specs: dict, fr: Frames, store: dict | None = None):
    """(fold table, {name: forecasts}) for named specs."""
    store = {} if store is None else store
    preds = {n: predict(s, fr, store) for n, s in specs.items()}
    return fold_table(preds, fr), preds


def forecast_table(preds: dict, fr: Frames) -> pd.DataFrame:
    """One row per scored period with every forecast: the table charts and the
    day resampling read."""
    rows = fr.fold_id >= 0
    t = pd.DataFrame({"issue": fr.X["issue"].to_numpy()[rows], "k": fr.k[rows],
                      "fold": fr.fold_id[rows], "target": fr.y[rows]},
                     index=fr.X.index[rows])
    for n, p in preds.items():
        t[n] = p[rows]
    t["scored"] = np.all([np.isfinite(p[rows]) for p in preds.values()], axis=0).astype(int)
    return t


def best_baseline(fr: Frames, store: dict | None = None) -> tuple[str, pd.DataFrame]:
    """The strongest simple forecast on the folds: the bar every model must clear.
    Baselines with no forecasts at all (too little history) are left out."""
    store = {} if store is None else store
    preds = {}
    for b in BASELINES + (("weather",) if fr.models and getattr(fr.module, "WEATHER_FORECAST", True) else ()):
        p = predict({"baseline": b}, fr, store)
        if np.isfinite(p[fr.fold_id >= 0]).mean() >= 0.5:
            preds[b] = p
    t = fold_table(preds, fr)
    return str(t["MAE"].astype(float).idxmin()), t
