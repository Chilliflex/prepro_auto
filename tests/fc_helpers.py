"""Shared fixtures for the forecasting-stage tests: a synthetic hourly series
with planted defects, and the API calls that walk a job through the stages."""

import io

import numpy as np
import pandas as pd

from app.forecasting.description import Description

CAPACITY = 100.0
DELIVERY = {"schedule_every_seconds": 6 * 3600, "schedule_offset_seconds": 0,
            "horizon_steps": 12, "delivered_from": 6, "delivered_to": 12}


def description(**over) -> Description:
    base = dict(target_column="power", time_column="ts", period_seconds=3600.0,
                arrival_delay_seconds=3600.0, bound_min=0.0, bound_max=CAPACITY,
                **DELIVERY)
    base.update(over)
    d = Description(**base)
    d.confirmed = {f: {"by": "test"} for f in d.unconfirmed()}
    return d


RULES = [{"rule": "missing"}, {"rule": "frozen", "run": 4, "ignore_below": 0.5},
         {"rule": "placeholder", "value": 0.0, "run": 4}, {"rule": "bounds", "tolerance": 0.02}]


def series(days=200, seed=3, start="2024-01-01") -> pd.DataFrame:
    """Hourly 'plant output' with a daily cycle, a slow weather-like component
    and noise, between about 5 and 95. No defects."""
    n = days * 24
    t = pd.date_range(start, periods=n, freq="1h")
    rng = np.random.default_rng(seed)
    slow = np.zeros(n)
    e = rng.normal(0, 1, n)
    for i in range(1, n):                      # AR(1): persistence carries information
        slow[i] = 0.97 * slow[i - 1] + e[i]
    daily = 18 * np.sin(2 * np.pi * (t.hour.to_numpy() - 3) / 24)
    v = 50 + daily + 4 * slow + rng.normal(0, 2, n)
    v = 50 + 45 * np.tanh((v - 50) / 45)       # stays inside (5, 95) without flat tops
    return pd.DataFrame({"ts": t, "power": v.round(3)})


def with_defects(df: pd.DataFrame) -> pd.DataFrame:
    """Plant known defects (returned frame; positions documented here):
       rows 100-111   placeholder zeros (12 in a row)
       rows 300-301   two zeros (too short to be a placeholder as a target)
       rows 500-505   frozen feed (6 identical values)
       rows 700-709   gap (rows removed)
       row  900       value above capacity (150)
       row  1000      small negative (-0.4): clipped, kept"""
    d = df.copy()
    d.loc[100:111, "power"] = 0.0
    d.loc[300:301, "power"] = 0.0
    d.loc[500:505, "power"] = 41.5
    d.loc[900, "power"] = 150.0
    d.loc[1000, "power"] = -0.4
    return d.drop(index=range(700, 710)).reset_index(drop=True)


# ── API walk-through ─────────────────────────────────────────────────────────
def upload(client, df) -> str:
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("s.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "time_series"})
    assert r.status_code in (200, 201), r.text
    jid = r.json()["job_id"]
    client.post(f"/api/v1/datasets/{jid}/profile")
    client.post(f"/api/v1/datasets/{jid}/stages/time_index")
    approve_all(client, jid, "time_index")
    r = client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")
    assert r.status_code == 200, r.text
    return jid


def cards(client, jid, stage):
    return client.get(f"/api/v1/datasets/{jid}/decisions?stage={stage}").json()


def approve_all(client, jid, stage):
    for c in cards(client, jid, stage):
        if c["status"] == "pending":
            assert client.post(f"/api/v1/decisions/{c['id']}/approve").status_code == 200


def execute(client, jid, stage):
    return client.post(f"/api/v1/datasets/{jid}/stages/{stage}/execute")


def describe(client, jid, **body):
    payload = {"target": "power", "capacity": CAPACITY, "delivery": DELIVERY, **body}
    return client.post(f"/api/v1/datasets/{jid}/stages/fc_describe", json=payload)


def through_quality(client, df) -> str:
    """Upload, describe and flag: every card approved as recommended."""
    jid = upload(client, df)
    assert describe(client, jid).status_code == 200
    approve_all(client, jid, "fc_describe")
    assert execute(client, jid, "fc_describe").status_code == 200
    r = client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
    assert r.status_code == 200, r.text
    approve_all(client, jid, "fc_quality")
    r = execute(client, jid, "fc_quality")
    assert r.status_code == 200, r.text
    return jid


def through_split(client, df) -> str:
    jid = through_quality(client, df)
    r = client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
    assert r.status_code == 200, r.text
    approve_all(client, jid, "fc_split")
    assert execute(client, jid, "fc_split").status_code == 200
    return jid


def state(client, jid) -> dict:
    return client.get(f"/api/v1/datasets/{jid}/forecasting").json()
