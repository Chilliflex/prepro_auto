"""Live forecasts in shadow mode: the kept model, inputs known at the run time
only, corrections from errors verified by then, written to this app's storage."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests import fc_helpers as H

client = TestClient(app)
FULL = H.series(days=240, seed=12)
CUT = pd.Timestamp("2024-08-20")                 # the uploaded file ends here; later readings arrive live


@pytest.fixture(scope="module")
def job():
    jid = H.through_split(client, FULL[FULL["ts"] < CUT].reset_index(drop=True))
    client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
    H.approve_all(client, jid, "fc_exp_target")
    H.execute(client, jid, "fc_exp_target")
    client.post(f"/api/v1/datasets/{jid}/stages/fc_after")
    for c in H.cards(client, jid, "fc_after"):
        alt = next(a for a in c["alternatives"] if (a["params"].get("bias") or {}).get("method") == "offset"
                   or a["params"].get("ranges")) if any(
            (a["params"].get("bias") or {}).get("method") == "offset" or a["params"].get("ranges")
            for a in c["alternatives"]) else None
        if alt:
            client.post(f"/api/v1/decisions/{c['id']}/override", json={"action": alt["action"], "params": alt["params"]})
        else:
            client.post(f"/api/v1/decisions/{c['id']}/reject")
    assert H.execute(client, jid, "fc_after").status_code == 200
    return jid


def rows(a, b):
    part = FULL[(FULL["ts"] >= a) & (FULL["ts"] < b)]
    return [{"time": str(t), "value": float(v)} for t, v in zip(part["ts"], part["power"])]


class TestLive:
    def test_a_run_uses_only_what_had_arrived(self, job):
        r = client.post(f"/api/v1/datasets/{job}/forecasting/live/readings", json={"rows": rows(CUT, "2024-08-21")})
        assert r.status_code == 200 and r.json()["received"] == 24
        T = "2024-08-21 00:00"
        a = client.post(f"/api/v1/datasets/{job}/forecasting/live/run", json={"issue": T})
        assert a.status_code == 200, a.text
        out = a.json()
        assert out["periods"] == 12 and out["delivered"] == 6
        assert pd.Timestamp(out["readings_until"]) < pd.Timestamp(T)
        delivered = [r for r in out["forecast"] if r["delivered"]]
        assert all(r["forecast"] is not None for r in delivered)          # the model forecasts what is delivered
        assert all("p10" in r and r["p10"] <= r["forecast"] <= r["p90"] for r in delivered)
        # readings after the run time arrive: the run at T is the same
        client.post(f"/api/v1/datasets/{job}/forecasting/live/readings", json={"rows": rows("2024-08-21", "2024-08-23")})
        b = client.post(f"/api/v1/datasets/{job}/forecasting/live/run", json={"issue": T}).json()
        assert [r["forecast"] for r in a.json()["forecast"]] == [r["forecast"] for r in b["forecast"]]

    def test_only_readings_that_had_arrived_are_read(self, job):
        """Hourly periods, 1 h arrival delay: the period starting at T arrives after T and
        must not change the run; the period starting 1 h before T has just arrived and does."""
        T = pd.Timestamp("2024-08-22 06:00")
        fc = lambda: [r["forecast"] for r in client.post(f"/api/v1/datasets/{job}/forecasting/live/run",
                                                         json={"issue": str(T)}).json()["forecast"]]
        put = lambda t, v: client.post(f"/api/v1/datasets/{job}/forecasting/live/readings",
                                       json={"rows": [{"time": str(t), "value": v}]})
        a = fc()
        put(T, 99.0)
        assert fc() == a
        put(T - pd.Timedelta(hours=1), 99.0)
        assert fc() != a                                                    # control
        client.post(f"/api/v1/datasets/{job}/forecasting/live/readings",  # the real values back
                    json={"rows": rows(T - pd.Timedelta(hours=1), T + pd.Timedelta(hours=1))})

    def test_runs_are_scored_once_their_readings_arrive(self, job):
        for t in pd.date_range("2024-08-21 06:00", "2024-08-22 12:00", freq="6h"):
            assert client.post(f"/api/v1/datasets/{job}/forecasting/live/run", json={"issue": str(t)}).status_code == 200
        s = client.get(f"/api/v1/datasets/{job}/forecasting/live").json()
        assert len(s["runs"]) >= 6 and s["scored"] > 20
        assert s["MAE"] is not None and s["MAE"] < s["MAE_baseline"] * 1.5
        assert "storage only" in s["note"]

    def test_a_time_off_the_schedule_is_refused(self, job):
        r = client.post(f"/api/v1/datasets/{job}/forecasting/live/run", json={"issue": "2024-08-21 05:00"})
        assert r.status_code == 422 and "schedule" in r.json()["detail"]

    def test_the_command_line_runner(self, job):
        import sys
        sys.path.insert(0, "scripts")
        import live_forecast
        out = live_forecast.once(job, "2024-08-22 18:00")
        assert out["file"].endswith("20240822T1800.csv")
