"""A synthetic weather world for the driver tests: a "true" hourly wind (or
cloud) series, a plant that follows it, and a fake Single Runs service that
answers like Open-Meteo, with forecast error that grows with lead time.

Clock: the dataset is on UTC + OFFSET hours; runs are in UTC, as in the real
service."""

import json
import zlib

import numpy as np
import pandas as pd

from app.forecasting import drivers as DR

OFFSET = 5.5
CAPACITY = 100.0
START = pd.Timestamp("2024-01-01")              # dataset clock
# model -> (error at issue, growth with lead, bias). "icon" is pure noise.
SKILL = {"ecmwf": (0.4, 0.5, 0.0), "gfs": (0.8, 0.9, 0.3), "icon": None}


def power_curve(ws):
    return CAPACITY * np.clip((np.asarray(ws, float) - 3.0) / 9.0, 0, 1) ** 1.5


class WindWorld:
    def __init__(self, days=120, seed=11, archive_start=None):
        n = days * 24 + 96
        rng = np.random.default_rng(seed)
        x = np.zeros(n)
        e = rng.normal(0, 1, n)
        for i in range(1, n):                              # slow, weather-like
            x[i] = 0.985 * x[i - 1] + e[i]
        utc = pd.date_range(DR.to_utc(START, OFFSET).floor("h") - pd.Timedelta(hours=48),
                            periods=n, freq="1h")
        self.ws = pd.Series(np.clip(7.5 + 0.55 * x, 0.2, 25), index=utc)   # truth, UTC, on the hour
        self.days = days
        self.archive_start = pd.Timestamp(archive_start) if archive_start else None
        self.calls = 0
        self.rate_limit_next = 0

    def truth(self, t_utc):
        return np.interp(pd.DatetimeIndex(t_utc).asi8.astype(float),
                         self.ws.index.asi8.astype(float), self.ws.to_numpy())

    def frame(self) -> pd.DataFrame:
        """Hourly plant readings on the dataset clock (period start labels)."""
        t = pd.date_range(START, periods=self.days * 24, freq="1h")
        mid = DR.to_utc(t, OFFSET) + pd.Timedelta(minutes=30)
        rng = np.random.default_rng(5)
        # What no weather model sees: a local, slowly changing departure of the
        # site's wind from the large-scale wind, and a day-night cycle. The
        # plant's own recent readings carry both.
        local = np.zeros(len(t))
        e = rng.normal(0, 0.45, len(t))
        for i in range(1, len(t)):
            local[i] = 0.93 * local[i - 1] + e[i]
        cycle = 1.0 + 0.18 * np.sin(2 * np.pi * (t.hour.to_numpy() - 1) / 24)
        p = power_curve((self.truth(mid) + local) * cycle) + rng.normal(0, 2.0, len(t))
        return pd.DataFrame({"ts": t, "power": np.clip(p, 0.3, CAPACITY - 0.3).round(3)})

    def run(self, om_name: str, run_utc: pd.Timestamp, variables: list[str], hours: int) -> dict:
        name = next(k for k, v in DR.CATALOG.items() if v["om_name"] == om_name)
        t = pd.date_range(run_utc, periods=hours, freq="1h")
        # a fixed seed per (model, run): Python's own hash() of a string changes per process
        rng = np.random.default_rng(zlib.crc32(f"{name}{run_utc.value}".encode()))
        skill = SKILL.get(name, (0.6, 0.7, 0.1))         # models outside the table: a middling one
        if skill is None:
            ws = rng.uniform(1, 14, hours)
        else:
            s0, grow, bias = skill
            lead = np.arange(hours)
            ws = np.clip(self.truth(t) + bias + rng.normal(0, 1, hours) * (s0 + grow * lead / 12), 0, None)
        cols = {"wind_speed_10m": 0.7 * ws, "wind_speed_100m": ws, "wind_speed_120m": 1.02 * ws,
                "wind_direction_100m": rng.uniform(0, 360, hours), "temperature_2m": 20 + 0 * ws}
        return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                           **{v: [round(float(a), 3) for a in (cols[v] if v in cols else
                                                               10 + rng.normal(0, 1, hours))]
                              for v in variables}}}

    # ── the fake service ─────────────────────────────────────────────────────
    def http_get(self, url: str, params: dict):
        assert url in (DR.SINGLE_RUNS_URL, DR.PREVIOUS_RUNS_URL), "only run-exact services may be called"
        self.calls += 1
        if url == DR.PREVIOUS_RUNS_URL:
            return previous_runs(self, params)
        if self.rate_limit_next:
            self.rate_limit_next -= 1
            return 429, "Too Many Requests", {"Retry-After": "0"}
        run = pd.Timestamp(params["run"])
        last = DR.to_utc(START, OFFSET) + pd.Timedelta(days=self.days + 2)
        if (self.archive_start is not None and run < self.archive_start) or run > last:
            return 400, json.dumps({"error": True, "reason": "run not available"}), {}
        return 200, json.dumps(self.run(params["models"], run, params["hourly"].split(","),
                                        int(params["forecast_hours"]))), {}


def site(tmp_path, models=("ecmwf", "gfs"), **over) -> dict:
    return {"domain": "wind", "latitude": 18.8, "longitude": 75.6, "utc_offset_hours": OFFSET,
            "hub_height_m": 100, "models": list(models), "cache_dir": str(tmp_path / "runs"), **over}


def driver_set(world: WindWorld, monkeypatch, tmp_path, d, models=("ecmwf", "gfs"), **cfg_over):
    from app.forecasting.modules import wind
    monkeypatch.setattr(DR, "_http_get", world.http_get)
    monkeypatch.setattr(DR.time, "sleep", lambda s: None)
    cfg = {**{k: v for k, v in site(tmp_path).items() if k != "models"}, **cfg_over,
           "models": {m: dict(DR.CATALOG[m]) for m in models}}
    store = DR.RunStore(cfg["cache_dir"], cfg["latitude"], cfg["longitude"], OFFSET,
                        DR.VARIABLES["wind"])
    return DR.DriverSet(cfg, store, wind, d.period)


def previous_runs(world, params: dict):
    """Answer like the Previous Runs API: for each UTC hour, the value of the
    newest run started at least N x 24 h before it (as checked on the real service)."""
    hourly = params["hourly"].split(",")
    day = int(hourly[0].rsplit("_previous_day", 1)[1])
    base = [h.rsplit("_previous_day", 1)[0] for h in hourly]
    hours = pd.date_range(pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"]) +
                          pd.Timedelta(hours=23), freq="1h")
    runs = (hours - pd.Timedelta(hours=24 * day)).floor("6h")
    out = {h: [None] * len(hours) for h in hourly}
    for r in runs.unique():
        sel = np.flatnonzero(runs == r)
        n = int((hours[sel[-1]] - r) / pd.Timedelta(hours=1)) + 1
        js = world.run(params["models"], r, base, n)["hourly"]
        at = {t: i for i, t in enumerate(js["time"])}
        for i in sel:
            j = at[hours[i].strftime("%Y-%m-%dT%H:%M")]
            for h, b in zip(hourly, base):
                out[h][i] = js[b][j]
    return 200, json.dumps({"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in hours], **out}}), {}
