"""
Outside forecasts ("drivers"): weather model runs, used only once published.

The rule: a run counts as available at time T only if its start plus its
publication delay is at or before T. Training and live pick runs with the same
function (`run_for_issue`), so a backtest never reads a run that a live run at
that time could not have had.

Sources (both free on Open-Meteo, chosen per model in the Weather stage):

  single runs   (Single Runs API) one named model run exactly as it was issued.
                Freshest, but archived only for recent months.
  day-old       (Previous Runs API, `<variable>_previous_day<N>`) for each valid
                hour, the newest run started at least N x 24 h before it (checked
                against single runs: lead 24-29 h for N = 1). Archived for about
                two years. Safe for a forecast made at T when
                horizon + 1 h + publication delay <= N x 24 h: every value it
                reads was then published by T. `previous_day_for` picks N.

The Forecast, Historical Forecast and Archive services are NOT offered: they
stitch every hour from the newest run available for it, which is fresher than
anything a run at T could have (or is not a forecast at all).

Every run is cached on disk, one file per (model, run): a backtest never
downloads a run twice and is reproducible. A run the archive does not have is
remembered as missing.

Clocks: runs are in UTC; the dataset has its own wall clock. `utc_offset_hours`
(the dataset clock minus UTC, e.g. 5.5 for IST) converts between them.
"""

from __future__ import annotations

import gzip
import io
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MAX_PREVIOUS_DAY = 7
# Hours fetched per run: publication delay + two runs back + the horizon + spare.
RUN_HOURS = 36
MAX_RUNS_BACK = 2
RATE_WAIT_S = 5

# Known models. `delay_h` is the publication delay used (measured on the
# reference project plus a margin); a person confirms each one in the Drivers
# stage and can change it.
CATALOG: dict[str, dict] = {
    "ecmwf": {"om_name": "ecmwf_ifs025", "delay_h": 8.0, "every_h": 6, "label": "ECMWF IFS 0.25°"},
    "gfs": {"om_name": "gfs_global", "delay_h": 7.0, "every_h": 6, "label": "NOAA GFS"},
    "ifs9": {"om_name": "ecmwf_ifs", "delay_h": 8.0, "every_h": 6, "label": "ECMWF IFS 9 km"},
    "icon": {"om_name": "icon_global", "delay_h": 6.0, "every_h": 6, "label": "DWD ICON"},
    "aifs": {"om_name": "ecmwf_aifs025_single", "delay_h": 6.0, "every_h": 6, "label": "ECMWF AIFS"},
    # Offered as day-old values only: their publication delays have not been measured,
    # so they are not read as fresh runs (12 h is assumed when the day offset is chosen).
    "gem": {"om_name": "gem_seamless", "delay_h": 12.0, "every_h": 6, "label": "Canada GEM", "day_old_only": True},
    "meteofrance": {"om_name": "meteofrance_seamless", "delay_h": 12.0, "every_h": 6, "label": "Météo-France",
                    "day_old_only": True},
    "cma": {"om_name": "cma_grapes_global", "delay_h": 12.0, "every_h": 6, "label": "CMA GRAPES", "day_old_only": True},
    "ukmo": {"om_name": "ukmo_seamless", "delay_h": 12.0, "every_h": 6, "label": "UK Met Office", "day_old_only": True},
}
DEFAULT_MODELS = [n for n, m in CATALOG.items() if not m.get("day_old_only")]
# Hourly Open-Meteo variables a person can choose. hour_mean: the value is the
# mean (or sum) of the hour BEFORE its stamp. day_old: available as day-old
# values for most models (checked on the live services; cloud layers are not).
VARIABLE_CATALOG: dict[str, dict] = {
    "temperature_2m": {"label": "Temperature (2 m)", "unit": "°C", "family": "temperature", "day_old": True},
    "apparent_temperature": {"label": "Feels-like temperature", "unit": "°C", "family": "temperature", "day_old": True},
    "dew_point_2m": {"label": "Dew point (2 m)", "unit": "°C", "family": "humidity", "day_old": True},
    "relative_humidity_2m": {"label": "Relative humidity (2 m)", "unit": "%", "family": "humidity", "day_old": True},
    "precipitation": {"label": "Precipitation", "unit": "mm", "family": "rain", "hour_mean": True, "day_old": True},
    "rain": {"label": "Rain", "unit": "mm", "family": "rain", "hour_mean": True, "day_old": False},
    "snowfall": {"label": "Snowfall", "unit": "cm", "family": "rain", "hour_mean": True, "day_old": False},
    "cloud_cover": {"label": "Cloud cover", "unit": "%", "family": "cloud", "day_old": True},
    "cloud_cover_low": {"label": "Low cloud cover", "unit": "%", "family": "cloud", "day_old": False},
    "cloud_cover_mid": {"label": "Mid cloud cover", "unit": "%", "family": "cloud", "day_old": False},
    "cloud_cover_high": {"label": "High cloud cover", "unit": "%", "family": "cloud", "day_old": False},
    "shortwave_radiation": {"label": "Sunlight on flat ground (GHI)", "unit": "W/m²", "family": "sun", "hour_mean": True, "day_old": True},
    "direct_radiation": {"label": "Direct sunlight on flat ground", "unit": "W/m²", "family": "sun", "hour_mean": True, "day_old": True},
    "diffuse_radiation": {"label": "Diffuse sunlight", "unit": "W/m²", "family": "sun", "hour_mean": True, "day_old": True},
    "direct_normal_irradiance": {"label": "Direct sunlight (DNI)", "unit": "W/m²", "family": "sun", "hour_mean": True, "day_old": True},
    "wind_speed_10m": {"label": "Wind speed (10 m)", "unit": "m/s", "family": "wind", "day_old": True},
    "wind_speed_80m": {"label": "Wind speed (80 m)", "unit": "m/s", "family": "wind", "day_old": True},
    "wind_speed_100m": {"label": "Wind speed (100 m)", "unit": "m/s", "family": "wind", "day_old": True},
    "wind_speed_120m": {"label": "Wind speed (120 m)", "unit": "m/s", "family": "wind", "day_old": True},
    "wind_direction_10m": {"label": "Wind direction (10 m)", "unit": "°", "family": "wind", "day_old": True},
    "wind_direction_100m": {"label": "Wind direction (100 m)", "unit": "°", "family": "wind", "day_old": True},
    "wind_gusts_10m": {"label": "Wind gusts (10 m)", "unit": "m/s", "family": "wind", "day_old": False},
    "surface_pressure": {"label": "Surface pressure", "unit": "hPa", "family": "pressure", "day_old": True},
    "pressure_msl": {"label": "Sea-level pressure", "unit": "hPa", "family": "pressure", "day_old": True},
    "cape": {"label": "Convective energy (CAPE)", "unit": "J/kg", "family": "storm", "day_old": False},
}
# What each plug-in cannot work without, and what it suggests before anything is measured.
DOMAIN_REQUIRED = {
    "wind": ["wind_speed_10m", "wind_speed_100m", "wind_speed_120m", "wind_direction_100m"],
    "solar": ["shortwave_radiation"],
    "general": [],
}
DOMAIN_SUGGESTED = {
    "wind": ["temperature_2m"],
    "solar": ["direct_normal_irradiance", "diffuse_radiation", "cloud_cover", "cloud_cover_low",
              "cloud_cover_mid", "cloud_cover_high", "temperature_2m"],
    "general": ["temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover",
                "shortwave_radiation", "wind_speed_10m"],
}


def variables_for(domain: str, chosen=None) -> list[str]:
    """The variables downloaded for a plug-in: what it needs, plus what was
    chosen (or, when nothing was chosen, what it suggests)."""
    extra = DOMAIN_SUGGESTED.get(domain, []) if chosen is None else list(chosen)
    unknown = [v for v in extra if v not in VARIABLE_CATALOG]
    if unknown:
        raise ValueError(f"Unknown weather variable(s) {unknown}. Known: {list(VARIABLE_CATALOG)}.")
    return list(dict.fromkeys(DOMAIN_REQUIRED.get(domain, []) + extra))


VARIABLES = {d: variables_for(d) for d in ("wind", "solar", "general")}   # the defaults


# ── which run may a forecast at T use ────────────────────────────────────────
def to_utc(t_local, utc_offset_hours: float):
    return pd.to_datetime(t_local) - pd.Timedelta(hours=float(utc_offset_hours))


def to_local(t_utc, utc_offset_hours: float):
    return pd.to_datetime(t_utc) + pd.Timedelta(hours=float(utc_offset_hours))


def previous_day_for(horizon_hours: float, delay_h: float) -> int:
    """The smallest day offset N whose values were all published before a
    forecast with this horizon is made (N x 24 h >= horizon + 1 h + delay)."""
    n = int(np.ceil((float(horizon_hours) + 1.0 + float(delay_h)) / 24.0))
    if n > MAX_PREVIOUS_DAY:
        raise ValueError(f"A {horizon_hours:g} h horizon is longer than day-old forecasts reach "
                         f"(at most {MAX_PREVIOUS_DAY} days).")
    return max(n, 1)


def day_old(name: str, horizon_hours: float) -> tuple[str, dict]:
    """(job-level name, settings) of the day-old version of a catalog model."""
    m = CATALOG[name]
    n = previous_day_for(horizon_hours, m["delay_h"])
    return f"{name}_day{n}", {**m, "source": "previous_day", "day": n, "base": name,
                               "label": f"{m['label']}, day-old (issued {n} x 24 h before)"}


def is_day_old(model: dict) -> bool:
    return model.get("source") == "previous_day"


def fill_model(name: str, model: dict) -> dict | None:
    """The day-old model that fills the forecast times a published-runs model
    has no run for ("fill_day_old": N), or None."""
    n = model.get("fill_day_old")
    if not n or is_day_old(model):
        return None
    return {**model, "source": "previous_day", "day": int(n), "base": model.get("base") or name}


def run_for_issue(model: dict, issue_local, utc_offset_hours: float, back: int = 0):
    """Start (UTC) of the newest run of `model` published at or before the
    forecast time. back=1 is the run before that. Works on one time or many."""
    every = pd.Timedelta(hours=float(model.get("every_h", 6)))
    newest = (to_utc(issue_local, utc_offset_hours)
              - pd.Timedelta(hours=float(model["delay_h"]))).floor(every)
    return newest - every * back


def published_at(model: dict, run_utc, utc_offset_hours: float):
    """When a run counts as available, on the dataset clock."""
    return to_local(pd.Timestamp(run_utc) + pd.Timedelta(hours=float(model["delay_h"])),
                    utc_offset_hours)


# ── download ─────────────────────────────────────────────────────────────────
class NotArchived(Exception):
    """The service does not have this run."""


def _http_get(url: str, params: dict) -> tuple[int, str, dict]:
    """The single network touchpoint (tests replace it). Returns
    (status, body text, headers)."""
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "prepro-auto"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode("utf-8"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), dict(e.headers or {})


def fetch_run(model: dict, run_utc, latitude: float, longitude: float, variables: list[str],
              utc_offset_hours: float, retries: int = 6) -> pd.DataFrame:
    """One run for one point: `time` (dataset clock, hourly) plus one column per
    variable. Raises NotArchived when the service does not hold the run."""
    params = {"latitude": latitude, "longitude": longitude,
              "run": pd.Timestamp(run_utc).strftime("%Y-%m-%dT%H:%M"),
              "models": model["om_name"], "hourly": ",".join(variables),
              "forecast_hours": RUN_HOURS, "wind_speed_unit": "ms", "timezone": "GMT"}
    for attempt in range(retries):
        status, body, headers = _http_get(SINGLE_RUNS_URL, params)
        if status == 400 and "not available" in body:
            raise NotArchived(f"{model['om_name']} run {params['run']} is not archived")
        if status == 429 and attempt < retries - 1:        # rate limit: wait and retry
            ra = str(headers.get("Retry-After", ""))
            wait = min(float(ra), 60.0) if ra.replace(".", "", 1).isdigit() else RATE_WAIT_S * 2 ** attempt
            time.sleep(wait + random.uniform(0, 1))
            continue
        if status != 200:
            if attempt == retries - 1:
                raise RuntimeError(f"Open-Meteo returned HTTP {status}: {body[:200]}")
            time.sleep(2 ** attempt)
            continue
        js = json.loads(body)
        js = js[0] if isinstance(js, list) else js
        df = pd.DataFrame(js["hourly"])
        df["time"] = to_local(pd.to_datetime(df["time"]), utc_offset_hours)
        num = df.columns.drop("time")
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        return df
    raise RuntimeError("Open-Meteo: retries exhausted")


def fetch_previous(model: dict, day: int, start, end, latitude: float, longitude: float,
                   variables: list[str], utc_offset_hours: float, retries: int = 6) -> pd.DataFrame:
    """Day-old values for UTC dates start..end (inclusive): `time` (dataset
    clock, hourly) plus one column per variable (suffix removed)."""
    suffix = f"_previous_day{int(day)}"
    variables = [v for v in variables if VARIABLE_CATALOG.get(v, {}).get("day_old", True)]
    params = {"latitude": latitude, "longitude": longitude, "models": model["om_name"],
              "hourly": ",".join(v + suffix for v in variables), "timezone": "GMT",
              "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
              "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"), "wind_speed_unit": "ms"}
    for attempt in range(retries):
        status, body, headers = _http_get(PREVIOUS_RUNS_URL, params)
        if status == 400:
            raise NotArchived(f"{model['om_name']} day-old values for {params['start_date']}: {body[:120]}")
        if status == 429 and attempt < retries - 1:
            ra = str(headers.get("Retry-After", ""))
            wait = min(float(ra), 60.0) if ra.replace(".", "", 1).isdigit() else RATE_WAIT_S * 2 ** attempt
            time.sleep(wait + random.uniform(0, 1))
            continue
        if status != 200:
            if attempt == retries - 1:
                raise RuntimeError(f"Open-Meteo returned HTTP {status}: {body[:200]}")
            time.sleep(2 ** attempt)
            continue
        js = json.loads(body)
        js = js[0] if isinstance(js, list) else js
        df = pd.DataFrame(js["hourly"])
        df.columns = [c[:-len(suffix)] if c.endswith(suffix) else c for c in df.columns]
        df["time"] = to_local(pd.to_datetime(df["time"]), utc_offset_hours)
        num = df.columns.drop("time")
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        return df
    raise RuntimeError("Open-Meteo: retries exhausted")


# ── cache ────────────────────────────────────────────────────────────────────
class RunStore:
    """Disk cache of runs: <dir>/<model>/<YYYYMMDDHH>.csv.gz.

    `site_name`: some caches hold several sites per file in a `site` column
    (the layout of the reference project); only that site's rows are read.
    `fetch`: set False to read the cache only (tests, offline work)."""

    def __init__(self, cache_dir, latitude: float, longitude: float, utc_offset_hours: float,
                 variables: list[str], fetch: bool = True, site_name: str | None = None):
        self.dir = Path(cache_dir)
        self.lat, self.lon, self.off = float(latitude), float(longitude), float(utc_offset_hours)
        self.variables, self.fetch, self.site_name = list(variables), fetch, site_name
        self.downloaded = 0

    def path(self, name: str, run_utc) -> Path:
        return self.dir / name / (pd.Timestamp(run_utc).strftime("%Y%m%d%H") + ".csv.gz")

    def has(self, name: str, run_utc) -> bool:
        return self.path(name, run_utc).exists()

    def known_missing(self, name: str, run_utc) -> bool:
        return self.path(name, run_utc).with_suffix(".missing").exists()

    def hourly(self, name: str, model: dict, run_utc) -> pd.DataFrame | None:
        """The run's hourly values, or None when it is not archived."""
        p = self.path(name, run_utc)
        if p.exists():
            df = pd.read_csv(p, parse_dates=["time"])
            if "site" in df.columns:
                if self.site_name is not None:
                    df = df[df["site"] == self.site_name]
                df = df.drop(columns=[c for c in ("site", "run") if c in df.columns])
            if not (self.fetch and [v for v in self.variables if v not in df.columns]):
                return df.reset_index(drop=True) if len(df) else None
            p.unlink()                         # a newly chosen variable: fetch the run again
        if not self.fetch or self.known_missing(name, run_utc):
            return None
        try:
            df = fetch_run(model, run_utc, self.lat, self.lon, self.variables, self.off)
        except NotArchived:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.with_suffix(".missing").write_text("not archived", encoding="utf-8")
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            gz.write(df.to_csv(index=False).encode("utf-8"))
        p.write_bytes(buf.getvalue())
        self.downloaded += 1
        return df

    def ensure(self, name: str, model: dict, runs, workers: int = 2) -> dict:
        """Make sure every run is cached (or known missing). Returns counts."""
        runs = list(pd.DatetimeIndex(runs).unique())
        todo = [r for r in runs if not self.has(name, r) and not self.known_missing(name, r)]
        if todo and self.fetch:
            # The archive has a first run; do not ask for every run before it.
            first = self._first_archived(name, model, todo)
            todo = [r for r in todo if first is not None and r >= first]
            with ThreadPoolExecutor(max(1, workers)) as ex:
                list(ex.map(lambda r: self.hourly(name, model, r), todo))
        have = sum(self.has(name, r) for r in runs)
        return {"runs": len(runs), "cached": have, "missing": len(runs) - have}

    # ── day-old values: one file per (model, day offset, UTC month) ────────────
    def month_path(self, model: dict, month) -> Path:
        base = model.get("base") or model["om_name"]
        return self.dir / base / f"previous_day{int(model['day'])}" / (pd.Period(month, "M").strftime("%Y%m") + ".csv.gz")

    def month(self, model: dict, month) -> pd.DataFrame | None:
        """One UTC month of day-old hourly values (None when not archived)."""
        p = self.month_path(model, month)
        per = pd.Period(month, "M")
        if p.exists():
            df = pd.read_csv(p, parse_dates=["time"])
            if not (self.fetch and [v for v in self.variables if v not in df.columns
                                    and VARIABLE_CATALOG.get(v, {}).get("day_old", True)]):
                return df if len(df) else None
            p.unlink()                         # a newly chosen variable: fetch the month again
        if not self.fetch or p.with_suffix(".missing").exists():
            return None
        end = min(per.end_time.normalize(), pd.Timestamp.now("UTC").tz_localize(None).normalize())
        try:
            df = fetch_previous(model, model["day"], per.start_time, end, self.lat, self.lon,
                                self.variables, self.off)
        except NotArchived:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.with_suffix(".missing").write_text("not archived", encoding="utf-8")
            return None
        df = df[df.drop(columns="time").notna().any(axis=1)]
        p.parent.mkdir(parents=True, exist_ok=True)
        complete = per.end_time < pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=2)
        if df.empty:
            if complete:
                p.with_suffix(".missing").write_text("no values", encoding="utf-8")
            return None
        if complete:                          # the current month is fetched again next time
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
                gz.write(df.to_csv(index=False).encode("utf-8"))
            p.write_bytes(buf.getvalue())
        self.downloaded += 1
        return df

    def ensure_months(self, model: dict, start, end) -> dict:
        months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
        have = sum(self.month(model, m) is not None for m in months)
        return {"runs": len(months), "cached": have, "missing": len(months) - have}

    def downloads_needed(self, name: str, model: dict, runs) -> list:
        """Runs `ensure` would download: not cached, not known missing, and not
        older than the first run the service holds (found by bisection)."""
        runs = sorted(pd.DatetimeIndex(runs).unique())
        todo = [r for r in runs if not self.has(name, r) and not self.known_missing(name, r)]
        if not todo or not self.fetch:
            return []
        first = self._first_archived(name, model, todo)
        return [r for r in todo if first is not None and r >= first and not self.has(name, r)]

    def _first_archived(self, name: str, model: dict, todo: list):
        """Earliest run of `todo` the service holds (bisection), or None."""
        todo = sorted(todo)
        if self.hourly(name, model, todo[0]) is not None:
            return todo[0]
        if self.hourly(name, model, todo[-1]) is None:
            return None
        lo, hi = 0, len(todo) - 1                 # todo[lo] missing, todo[hi] present
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.hourly(name, model, todo[mid]) is not None:
                hi = mid
            else:
                lo = mid
        return todo[hi]


# ── a configured set of drivers ──────────────────────────────────────────────
class DriverSet:
    """The weather models a job uses, their run store, and the domain module
    that turns hourly weather into values per period.

    cfg: {"domain": "wind" | "solar", "latitude", "longitude", "utc_offset_hours",
          "models": {name: {"om_name", "delay_h", "every_h"}},     (order matters: first = primary)
          ... module settings (hub_height_m, tilt, ...)}
    """

    def __init__(self, cfg: dict, store: RunStore, module, period: pd.Timedelta):
        self.cfg, self.store, self.module, self.period = cfg, store, module, period
        self.off = float(cfg["utc_offset_hours"])
        self.models: dict[str, dict] = dict(cfg["models"])
        self._tables: dict = {}

    @property
    def names(self) -> list[str]:
        return list(self.models)

    @property
    def primary(self) -> str | None:
        return self.names[0] if self.models else None

    def _blocks(self, hourly: pd.DataFrame) -> pd.DataFrame:
        """The module's values per period, plus every chosen variable it does
        not use itself, as x_<variable>."""
        from .modules.general import extra_blocks
        t = self.module.blocks(hourly, self.cfg, self.period)
        if getattr(self.module, "NAME", "") == "general":
            return t
        consumed = set(getattr(self.module, "CONSUMES", ()))
        extra = [v for v in (self.cfg.get("variables") or []) if v not in consumed]
        if not extra:
            return t
        return pd.concat([t, extra_blocks(hourly, extra, self.period, t.index)], axis=1)

    def day_old_table(self, name: str, start, end, model: dict | None = None) -> pd.DataFrame | None:
        """Values per period from the day-old series of `name` (or of the given
        day-old `model`) between two dataset-clock times (None when nothing is
        archived)."""
        model = model or self.models[name]
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        key = (name, "day_old", model.get("day"))
        have = self._tables.get(key)
        if have is None or have[0] > s or have[1] < e:
            u0, u1 = to_utc(s, self.off) - pd.Timedelta(days=1), to_utc(e, self.off) + pd.Timedelta(days=1)
            parts = [self.store.month(model, m) for m in pd.period_range(u0, u1, freq="M")]
            parts = [p for p in parts if p is not None]
            if not parts:
                self._tables[key] = (s, e, None)
                return None
            h = pd.concat(parts).drop_duplicates("time").sort_values("time").reset_index(drop=True)
            self._tables[key] = (s, e, self._blocks(h))
            have = self._tables[key]
        return have[2]

    def table(self, name: str, run_utc) -> pd.DataFrame | None:
        """Values per period from one run (None when the run is not archived)."""
        key = (name, pd.Timestamp(run_utc))
        if key not in self._tables:
            h = self.store.hourly(name, self.models[name], run_utc)
            self._tables[key] = None if h is None else self._blocks(h)
        return self._tables[key]

    def runs_needed(self, name: str, issues) -> pd.DatetimeIndex:
        """Every run a forecast at one of `issues` could read (newest plus the
        fall-backs)."""
        issues = pd.DatetimeIndex(issues)
        out = [run_for_issue(self.models[name], issues, self.off, b) for b in range(MAX_RUNS_BACK + 1)]
        return pd.DatetimeIndex(np.unique(np.concatenate([o.to_numpy() for o in out])))

    def ensure(self, issues) -> dict:
        issues = pd.DatetimeIndex(issues)
        out = {}
        for n in self.names:
            m = self.models[n]
            if is_day_old(m):
                if len(issues):
                    out[n] = self.store.ensure_months(m, to_utc(issues.min(), self.off) - pd.Timedelta(days=1),
                                                      to_utc(issues.max(), self.off) + pd.Timedelta(days=2))
                else:
                    out[n] = {"runs": 0, "cached": 0, "missing": 0}
            else:
                out[n] = self.store.ensure(n, m, self.runs_needed(n, issues))
                fm = fill_model(n, m)
                if fm is not None and len(issues):
                    out[f"{n}_fill"] = self.store.ensure_months(
                        fm, to_utc(issues.min(), self.off) - pd.Timedelta(days=1),
                        to_utc(issues.max(), self.off) + pd.Timedelta(days=2))
        return out
