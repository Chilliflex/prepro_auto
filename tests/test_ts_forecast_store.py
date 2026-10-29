"""
Forecast store + scheduler (T8): issue/reconcile/accuracy arithmetic and the
in-process loop. Training runs are expensive, so one module-scoped fixture
builds the job and two forecast runs (h=1, h=4) that every test shares.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.db.session import SessionLocal

client = TestClient(app)

N = 500
FREQ_MIN = 15
LAST_TS = pd.Timestamp("2024-03-01") + pd.Timedelta(minutes=FREQ_MIN * (N - 1))


def _build_frame(n=N):
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    r7 = np.random.default_rng(7)
    signal = 200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
    return pd.DataFrame({
        "ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
        "power": (signal + r7.normal(0, 8, n)).round(2),
        "temp": (15 + 8 * np.sin(np.arange(n) * 2 * np.pi / 96)
                 + r7.normal(0, .5, n)).round(2),
    })


@pytest.fixture(scope="module")
def env():
    """One TS job + forecast runs at h=1 and h=4 + a non-forecast run."""
    df = _build_frame()
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "time_series"})
    jid = r.json()["job_id"]
    client.post(f"/api/v1/datasets/{jid}/profile")
    client.post(f"/api/v1/datasets/{jid}/stages/time_index")
    for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve")
    client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")

    from app.ml.types import TrainSpec
    from app.services.ml_service import train_from_session
    runs = {}
    db = SessionLocal()
    for h in (1, 4):
        out = train_from_session(
            jid, TrainSpec(target="power", forecast_horizon=h,
                           models=["linear"]), db, training_mode="trusted")
        runs[h] = out["run_id"]
    plain = train_from_session(
        jid, TrainSpec(target="power", time_column="ts", models=["linear"]),
        db, training_mode="trusted")["run_id"]
    db.close()
    return {"jid": jid, "runs": runs, "plain": plain,
            "power": df["power"].to_numpy()}


class TestIssue:
    def test_arithmetic_and_persistence(self, env):
        jid = env["jid"]
        r = client.post(f"/api/v1/datasets/{jid}/forecasts/issue",
                        json={"run_ids": [env["runs"][4], env["runs"][1]]})
        assert r.status_code == 200, r.text
        by_h = {i["horizon_steps"]: i for i in r.json()["issued"]}
        assert set(by_h) == {1, 4}
        for h, rec in by_h.items():
            assert rec["issue_time"] == LAST_TS.isoformat()
            assert (pd.Timestamp(rec["target_time"])
                    == LAST_TS + pd.Timedelta(minutes=FREQ_MIN * h))
            assert rec["persistence"] == float(env["power"][-1])

    def test_reissue_is_idempotent(self, env):
        jid = env["jid"]
        r = client.post(f"/api/v1/datasets/{jid}/forecasts/issue",
                        json={"run_ids": [env["runs"][4]]})
        assert r.json()["issued"] == []
        assert "idempotent" in r.json()["skipped"][0]["reason"]

    def test_non_forecast_run_refused(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/forecasts/issue",
                        json={"run_ids": [env["plain"]]})
        assert r.status_code == 422
        assert "not a forecast run" in r.json()["detail"]

    def test_unknown_run_404(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/forecasts/issue",
                        json={"run_ids": ["deadbeef" * 4]})
        assert r.status_code == 404

    def test_foreign_job_run_refused(self, env):
        df = _build_frame(400)
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("q.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                        data={"dataset_type": "time_series"})
        jid2 = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid2}/profile")
        client.post(f"/api/v1/datasets/{jid2}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid2}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid2}/stages/time_index/execute")
        r = client.post(f"/api/v1/datasets/{jid2}/forecasts/issue",
                        json={"run_ids": [env["runs"][4]]})
        assert r.status_code == 422 and "belongs to job" in r.json()["detail"]

    def test_tabular_job_refused(self):
        df = _build_frame(100).drop(columns=["ts"])
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        r = client.post(f"/api/v1/datasets/{jid}/forecasts/issue",
                        json={"run_ids": ["x" * 32]})
        assert r.status_code == 422 and "time-series" in r.json()["detail"]


class TestReconcileAndAccuracy:
    def test_unrealized_targets_stay_open(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/forecasts/reconcile")
        assert r.json()["reconciled_now"] == 0
        assert r.json()["still_open"] >= 2

    def test_arrival_reconciles_and_scores(self, env):
        jid = env["jid"]
        # 8 new rows arrive.
        db = SessionLocal()
        from app.models.job import PipelineJob
        from app.services.versioning_service import (load_active_dataframe,
                                                     commit_dataframe)
        job = db.get(PipelineJob, jid)
        cur = load_active_dataframe(job, db)
        idx = np.arange(N, N + 8)
        new_rng = pd.date_range(LAST_TS + pd.Timedelta(minutes=FREQ_MIN),
                                periods=8, freq="15min")
        new_power = (200 + 80 * np.sin(idx * 2 * np.pi / 96)
                     + np.random.default_rng(9).normal(0, 8, 8)).round(2)
        ext = pd.concat([cur, pd.DataFrame({
            "power": new_power,
            "temp": (15 + 8 * np.sin(idx * 2 * np.pi / 96)).round(2),
            "ts": new_rng})], ignore_index=True)
        commit_dataframe(job, ext, "notebook_edit", db)
        db.commit()
        db.close()

        r = client.post(f"/api/v1/datasets/{jid}/forecasts/reconcile")
        assert r.json()["reconciled_now"] == 2      # h=1 and h=4 realized

        acc = client.get(f"/api/v1/datasets/{jid}/forecasts/accuracy").json()
        assert acc["n_reconciled"] == 2
        rows = {row["horizon_steps"]: row for row in acc["by_horizon"]}
        assert set(rows) == {1, 4}
        # Hand-check h=4: actual is the 4th arriving value.
        h4 = rows[4]
        assert h4["n"] == 1
        actual4 = float(new_power[3])
        assert h4["persistence_mae"] == pytest.approx(
            abs(float(env["power"][-1]) - actual4), abs=1e-4)
        assert "skill_vs_persistence_rmse" in h4
        assert "REALIZED actuals" in acc["note"]
        # Trend needs ≥ 20 records; with 1 it must say so, not guess.
        assert "needs ≥ 20" in h4["trend"]["note"]

    def test_trend_rule_flags_degradation(self, env):
        """24 synthetic reconciled records: 18 with error 1, then 6 with
        error 5 → the recent-quarter rule must flag degrading."""
        from datetime import datetime, timedelta
        from app.models.forecast import ForecastRecord
        db = SessionLocal()
        base = datetime(2030, 1, 1)
        for i in range(24):
            err = 1.0 if i < 18 else 5.0
            db.add(ForecastRecord(
                job_id=env["jid"], run_id="synthetic_run",
                model_id="linear", source_target="power", horizon_steps=99,
                issue_time=base + timedelta(minutes=15 * i),
                target_time=base + timedelta(minutes=15 * (i + 99)),
                predicted=100.0 + err, persistence=100.0 + 2 * err,
                actual=100.0))
        db.commit()
        db.close()
        acc = client.get(f"/api/v1/datasets/{env['jid']}/forecasts/accuracy").json()
        row = next(r for r in acc["by_horizon"] if r["horizon_steps"] == 99)
        assert row["trend"]["degrading"] is True
        assert row["trend"]["earlier_rmse"] == pytest.approx(1.0)
        assert row["trend"]["recent_rmse"] == pytest.approx(5.0)
        assert "1.5×" in row["trend"]["rule"]

    def test_second_issue_accumulates_lead_times(self, env):
        jid = env["jid"]
        r = client.post(f"/api/v1/datasets/{jid}/forecasts/issue",
                        json={"run_ids": [env["runs"][4]]})
        assert len(r.json()["issued"]) == 1          # new latest row → new issue
        acc = client.get(f"/api/v1/datasets/{jid}/forecasts/accuracy").json()
        assert acc["n_open"] >= 1                    # the fresh one is unrealized


class TestScheduler:
    def test_lifecycle_and_honest_note(self, env):
        jid = env["jid"]
        r = client.post(f"/api/v1/datasets/{jid}/forecasts/schedule",
                        json={"run_ids": [env["runs"][4]],
                              "interval_minutes": 120})
        s = r.json()
        assert s["running"] and s["ticks"] >= 1      # first tick is immediate
        assert "server process" in s["note"]         # scope stated, not implied
        assert s["last_tick"] is not None
        r = client.delete(f"/api/v1/datasets/{jid}/forecasts/schedule")
        assert r.json()["running"] is False
        assert client.get(f"/api/v1/datasets/{jid}/forecasts/schedule"
                          ).json()["running"] is False

    def test_bad_runs_fail_loudly_at_start(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/forecasts/schedule",
                        json={"run_ids": [env["plain"]],
                              "interval_minutes": 120})
        assert r.status_code == 422
        assert client.get(f"/api/v1/datasets/{env['jid']}/forecasts/schedule"
                          ).json()["running"] is False

    def test_tick_never_raises(self, env):
        from app.services.forecast_service import _tick, _SCHEDULES
        _SCHEDULES[env["jid"]] = {"run_ids": ["nonsense"],
                                  "interval_minutes": 120}
        out = _tick(env["jid"])
        assert "error" in out                        # captured, not raised
        _SCHEDULES.pop(env["jid"], None)


class TestNotebook:
    def test_session_methods(self, env):
        from app.notebook import Session as NbSession
        s = NbSession(env["jid"], 1)
        rep = s.issue_forecasts([env["runs"][1]])
        assert rep["issued"] or rep["skipped"]
        rec = s.reconcile_forecasts()
        assert "reconciled_now" in rec
        acc = s.forecast_accuracy()
        assert acc["n_reconciled"] >= 2
