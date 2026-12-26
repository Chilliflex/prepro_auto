"""A synthetic solar plant for the solar-module tests: a "true" hourly
clear-sky index (cloud), a fixed-panel plant that follows it with inverter
clipping, and a fake Single Runs service whose radiation follows Open-Meteo's
convention (the value stamped t is the mean of the hour before t).

Planted, with positions kept on the object:
  stale_night   a value repeated into the night after one sunset
  curtailed     midday output cut to 30 % on three cloudless days
"""

import json
import zlib

import numpy as np
import pandas as pd

from app.forecasting import drivers as DR
from app.forecasting.modules import solar

OFFSET = 5.5
CAPACITY = 50.0
K, CAP = 52.0, 45.0                  # MW per kW/m2 on the panels; AC limit
START = pd.Timestamp("2024-01-01")
SITE = {"domain": "solar", "latitude": 17.7, "longitude": 75.9, "utc_offset_hours": OFFSET,
        "tilt": 20.0, "azimuth": 180.0}
SKILL = {"ecmwf": (0.04, 0.05), "gfs": (0.10, 0.10)}     # error at issue, growth per 12 h
CLEAR_DAYS = (30, 45, 60)
DELIVERY = {"schedule_every_seconds": 6 * 3600, "schedule_offset_seconds": 0,
            "horizon_steps": 12, "delivered_from": 6, "delivered_to": 12}


class SolarWorld:
    def __init__(self, days=120, seed=4):
        self.days = days
        n = days * 24 + 120
        rng = np.random.default_rng(seed)
        x = np.zeros(n)
        e = rng.normal(0, 1, n)
        for i in range(1, n):
            x[i] = 0.95 * x[i - 1] + e[i]
        kt = 0.15 + 0.85 / (1 + np.exp(-(0.6 * x + 1.0)))
        utc = pd.date_range(DR.to_utc(START, OFFSET).floor("h") - pd.Timedelta(hours=48),
                            periods=n, freq="1h")
        self.kt = pd.Series(kt, index=utc)                 # truth, UTC, on the hour
        for day in CLEAR_DAYS:                             # cloudless days
            a = DR.to_utc(START + pd.Timedelta(days=day), OFFSET)
            self.kt[(self.kt.index >= a - pd.Timedelta(hours=1))
                    & (self.kt.index <= a + pd.Timedelta(hours=25))] = 1.0
        self.stale_night: list[pd.Timestamp] = []
        self.curtailed: list[pd.Timestamp] = []

    def truth(self, t_utc) -> np.ndarray:
        return np.interp(pd.DatetimeIndex(t_utc).asi8.astype(float),
                         self.kt.index.asi8.astype(float), self.kt.to_numpy())

    def frame(self) -> pd.DataFrame:
        """Hourly plant readings on the dataset clock (period start labels)."""
        t = pd.date_range(START, periods=self.days * 24, freq="1h")
        step = pd.Timedelta(hours=1)
        cs = solar.clearsky(t, SITE, step)
        rng = np.random.default_rng(9)
        kt = self.truth(DR.to_utc(t, OFFSET) + step / 2)
        local = np.zeros(len(t))                           # what no weather model sees
        e = rng.normal(0, 0.03, len(t))
        for i in range(1, len(t)):
            local[i] = 0.9 * local[i - 1] + e[i]
        p = np.minimum(K * np.clip(kt + local, 0.05, 1.05) * cs["cs_poa"].to_numpy() / 1000.0, CAP)
        # a hill shades the panels late in the day: no weather model knows it, and
        # the clear-sky fit (an upper envelope) does not see it either
        p = np.where(t.hour.to_numpy() >= 15, 0.8 * p, p)
        p = np.clip(p + rng.normal(0, 0.15, len(t)) * (p > 0), 0, None)
        p[cs["elevation"].to_numpy() <= 0] = 0.0
        s = pd.Series(p, index=t)
        # a value repeated into the night
        dusk = START + pd.Timedelta(days=20, hours=17)
        self.stale_night = list(pd.date_range(dusk + pd.Timedelta(hours=3), periods=5, freq="1h"))
        s[self.stale_night] = round(float(s[dusk]), 3) or 9.0
        # cut-backs on the cloudless days
        self.curtailed = []
        for day in CLEAR_DAYS:
            hrs = pd.date_range(START + pd.Timedelta(days=day, hours=11), periods=4, freq="1h")
            s[hrs] = 0.3 * s[hrs]
            self.curtailed += list(hrs)
        return pd.DataFrame({"ts": t, "power": s.round(3).to_numpy()})

    def run(self, om_name: str, run_utc: pd.Timestamp, variables: list[str], hours: int) -> dict:
        name = next(k for k, v in DR.CATALOG.items() if v["om_name"] == om_name)
        t = pd.date_range(run_utc, periods=hours, freq="1h")
        rng = np.random.default_rng(zlib.crc32(f"{name}{run_utc.value}".encode()))
        s0, grow = SKILL[name]
        mid = t - pd.Timedelta(minutes=30)                 # the hour before each stamp
        # the model's radiation is too bright under cloud (a common bias), which a
        # model trained on the plant's own output can learn; clear skies stay clear
        seen = 0.30 + 0.68 * self.truth(mid)
        kt = np.clip(seen + rng.normal(0, 1, hours) * (s0 + grow * np.arange(hours) / 12), 0.05, 1.1)
        fine = pd.date_range(DR.to_local(t[0], OFFSET) - pd.Timedelta(hours=1),
                             periods=hours * 4, freq="15min")
        cs = solar.clearsky(fine, SITE, pd.Timedelta(minutes=15))["cs_ghi"].to_numpy() \
            .reshape(hours, 4).mean(axis=1)
        ghi = kt * cs
        cloud = 100 * np.clip(1.05 - kt, 0, 1)
        cols = {"shortwave_radiation": ghi, "direct_normal_irradiance": 0.9 * ghi * kt,
                "diffuse_radiation": ghi * (1 - 0.7 * kt), "cloud_cover": cloud,
                "cloud_cover_low": 0.5 * cloud, "cloud_cover_mid": 0.3 * cloud,
                "cloud_cover_high": 0.2 * cloud, "temperature_2m": 25 + 0 * kt}
        return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                           **{v: [round(float(a), 3) for a in cols[v]] for v in variables}}}

    def http_get(self, url: str, params: dict):
        assert url in (DR.SINGLE_RUNS_URL, DR.PREVIOUS_RUNS_URL), "only run-exact services may be called"
        if url == DR.PREVIOUS_RUNS_URL:
            from tests.fc_weather import previous_runs
            return previous_runs(self, params)
        run = pd.Timestamp(params["run"])
        if run > DR.to_utc(START, OFFSET) + pd.Timedelta(days=self.days + 2):
            return 400, json.dumps({"error": True, "reason": "run not available"}), {}
        return 200, json.dumps(self.run(params["models"], run, params["hourly"].split(","),
                                        int(params["forecast_hours"]))), {}


def site(tmp_path, models=("ecmwf", "gfs"), **over) -> dict:
    return {**SITE, "models": list(models), "cache_dir": str(tmp_path / "runs"), **over}
