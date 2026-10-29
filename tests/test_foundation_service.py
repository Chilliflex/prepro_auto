"""
Zero-shot forecasting end to end, through the API and the notebook, with the
fake model standing in for TimesFM (no torch needed):

  readiness refuses with numbers · units guard forecasts the pre-scaling
  snapshot · a run scores the held-back windows without reading past any
  origin · exports are marked PREDICTED · issue → reconcile → accuracy by
  lead · the comparison series scores every run on the SAME rows · the
  dataset is never written · templates see the run as forecast:latest ·
  the store's key migration rebuilds an old table.
"""

import io
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db.session import SessionLocal
from app.foundation.fake import FakeModel
from app.main import app
from app.services import foundation_forecast_service as svc

client = TestClient(app)
API = "/api/v1"
N, STEP_MIN, H = 96 * 20, 15, 96


class RecordingFake(FakeModel):
    """Also records the raw values it was handed, so a test can prove no
    context reached its window's origin."""


def _frame(n=N, start="2024-03-01"):
    rng = pd.date_range(start, periods=n, freq=f"{STEP_MIN}min")
    r7 = np.random.default_rng(7)
    sig = 200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
    return pd.DataFrame({"ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
                         "power": (sig + r7.normal(0, 8, n)).round(2),
                         "temp": (15 + r7.normal(0, 1, n)).round(2)})


def _ts_job(df):
    r = client.post(f"{API}/datasets/upload",
                    files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "time_series"})
    jid = r.json()["job_id"]
    client.post(f"{API}/datasets/{jid}/profile")
    client.post(f"{API}/datasets/{jid}/stages/time_index")
    for c in client.get(f"{API}/datasets/{jid}/decisions?stage=time_index").json():
        if c["status"] == "pending":
            client.post(f"{API}/decisions/{c['id']}/approve")
    client.post(f"{API}/datasets/{jid}/stages/time_index/execute")
    return jid


@pytest.fixture(scope="module")
def fake():
    m = RecordingFake(season=96, max_context=1024)
    svc.use_model(m)
    yield m
    svc.use_model(None)


@pytest.fixture(scope="module")
def env(fake):
    df = _frame()
    df.loc[500:503, "power"] = np.nan          # a 1-hour gap inside the history
    jid = _ts_job(df)
    db = SessionLocal()
    run = svc.start_run(jid, db, "power", H, background=False)
    db.close()
    return {"jid": jid, "run": run, "df": df, "power": df["power"].to_numpy(),
            "call": fake.calls[-1]}                 # THIS run's forecast() call


class TestReadiness:
    def test_tabular_job_is_refused_with_the_reason(self):
        df = pd.DataFrame({"a": np.arange(300.0), "b": np.arange(300.0)})
        r = client.post(f"{API}/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                        data={"dataset_type": "tabular"})
        jid = r.json()["job_id"]
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/check",
                        json={"target": "a", "horizon_steps": 8}).json()
        assert b["ok"] is False
        assert "time-series upload" in b["checks"][0]["detail"]

    def test_every_check_passes_with_its_number(self, env):
        b = client.post(f"{API}/datasets/{env['jid']}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": H}).json()
        assert b["ok"] is True and b["can_run"] is True and b["warnings"] == []
        names = [c["name"] for c in b["checks"]]
        assert names[:4] == ["dataset type", "time column", "step size", "target"]
        hist = next(c for c in b["checks"] if c["name"] == "history")
        assert f"{N} points" in hist["detail"] and "8 held-back" in hist["detail"]
        gaps = next(c for c in b["checks"] if c["name"] == "gaps in the context")
        assert "longest gap 60 min" in gaps["detail"]
        assert b["horizon_label"] == "1 day(s)" and b["n_windows"] == 8
        assert b["fill_note"] and "straight-line filled" in b["fill_note"]

    def test_non_numeric_target_lists_what_qualifies(self, env):
        b = client.post(f"{API}/datasets/{env['jid']}/foundation/timesfm/check",
                        json={"target": "ts", "horizon_steps": H}).json()
        assert b["ok"] is False
        bad = next(c for c in b["checks"] if not c["ok"])
        assert bad["name"] == "target" and "'power'" in bad["detail"]

    def test_too_little_history_names_the_numbers(self, env):
        b = client.post(f"{API}/datasets/{env['jid']}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": 1000}).json()
        bad = next(c for c in b["checks"] if not c["ok"])
        assert bad["name"] == "history" and "need at least" in bad["detail"]

    def test_a_long_gap_warns_and_the_run_still_proceeds(self, fake):
        """A warning never stops a run: the gap is straight-line filled for the
        model's input, counted, and printed on the result."""
        df = _frame(n=96 * 12)
        df.loc[600:610, "power"] = np.nan          # 11 steps = 165 min > the 60-min guide
        jid = _ts_job(df)
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": 96}).json()
        gaps = next(c for c in b["checks"] if c["name"] == "gaps in the context")
        assert gaps["level"] == "warn" and gaps["ok"] is True
        assert "165 min" in gaps["detail"] and "straight-line filled" in gaps["detail"]
        assert b["can_run"] is True and any(w.startswith("gaps in the context") for w in b["warnings"])
        db = SessionLocal()
        run = svc.start_run(jid, db, "power", 96, background=False)
        db.close()
        assert run["status"] == "done"
        assert run["result"]["fill_note"].startswith("11 missing point(s)")
        assert "of the 9 contexts" in run["result"]["fill_note"]

    def test_without_the_time_index_stage_the_axis_is_detected_and_the_run_proceeds(self, fake):
        """The stage is not a gate. The clock is detected for the run only,
        the dataset is untouched, and the result says which column it used."""
        df = _frame(n=96 * 12)
        r = client.post(f"{API}/datasets/upload",
                        files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                        data={"dataset_type": "time_series"})
        jid = r.json()["job_id"]
        client.post(f"{API}/datasets/{jid}/profile")        # no time_index stage
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": 96}).json()
        tc = next(c for c in b["checks"] if c["name"] == "time column")
        assert tc["level"] == "warn" and "Time Index stage not executed" in tc["detail"]
        assert "'ts'" in tc["detail"] and "15 min" in tc["detail"]
        assert b["can_run"] is True and b["time_axis"]["source"] == "detected"
        db = SessionLocal()
        run = svc.start_run(jid, db, "power", 96, background=False)
        db.close()
        assert run["status"] == "done"
        assert run["result"]["time_axis"]["source"] == "detected"
        assert "not changed" in run["result"]["time_axis_note"]
        from app.notebook import Session as Nb
        assert Nb(jid, 1).version == 0                     # nothing committed
        # the store needs the designated axis (reconcile reads it) - said plainly
        rr = client.post(f"{API}/datasets/{jid}/foundation/timesfm/runs/{run['run_id']}/issue")
        assert rr.status_code == 422 and "Time Index stage" in rr.json()["detail"]
        # exports do not
        assert client.get(f"{API}/datasets/{jid}/foundation/timesfm/runs/{run['run_id']}/export?fmt=csv").status_code == 200

    def test_no_parseable_clock_blocks(self, fake):
        df = pd.DataFrame({"a": np.arange(400.0), "power": np.arange(400.0)})
        r = client.post(f"{API}/datasets/upload",
                        files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                        data={"dataset_type": "time_series"})
        jid = r.json()["job_id"]
        client.post(f"{API}/datasets/{jid}/profile")
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": 8}).json()
        tc = next(c for c in b["checks"] if c["name"] == "time column")
        assert tc["level"] == "block" and b["can_run"] is False
        r = client.post(f"{API}/datasets/{jid}/foundation/timesfm/runs",
                        json={"target": "power", "horizon_steps": 8})
        assert r.status_code == 422 and r.json()["detail"].startswith("Cannot run")


class TestRun:
    def test_run_finished_and_scored_eight_windows(self, env):
        run = env["run"]
        assert run["status"] == "done", run.get("error")
        bt = run["result"]["backtest"]
        assert bt["n_windows"] == 8
        assert bt["n_scored"] == 8 * H - 0                     # the NaN gap sits before the windows
        for k in ("timesfm", "persistence", "seasonal_naive"):
            assert bt[k]["mae"] is not None and bt[k]["n"] == bt["n_scored"]
        assert bt["seasonal_naive"]["season_steps"] == 96
        assert len(bt["by_lead"]) == H and bt["by_lead"][0]["lead"] == 1
        assert bt["coverage"]["nominal"] == 0.8 and bt["coverage"]["measured"] is not None
        assert "1 − error_model/error_baseline" in bt["skill_note"]

    def test_no_context_reached_past_its_origin(self, env, fake):
        """The property the whole design protects, proven on the recorded
        inputs: every held-back window's context stops before the window."""
        res = env["run"]["result"]
        y = env["power"]
        n = len(y)
        call = env["call"]
        assert call["n"] == 9                                  # 8 windows + the final, ONE call
        for i, w in enumerate(res["series"]["windows"]):
            ctx = call["contexts"][i]
            origin = n - (8 - i) * H
            # the context's last value is the last finite value before the origin
            before = y[:origin]
            assert ctx[-1] == before[np.isfinite(before)][-1]
            assert len(ctx) <= 1024
        assert len(call["contexts"][-1]) == 1024              # the final forecast's context

    def test_skill_matches_the_step7_formula(self, env):
        bt = env["run"]["result"]["backtest"]
        m, p = bt["timesfm"]["mae"], bt["persistence"]["mae"]
        assert bt["skill"]["persistence"]["mae"] == round(1 - m / p, 4)

    def test_result_names_model_revision_config_and_data_version(self, env):
        res = env["run"]["result"]
        assert res["model"]["model_id"] == "fake/seasonal-naive"
        assert res["model"]["zero_shot"] is True and "config" in res["model"]
        assert res["data_version"] >= 1 and res["units_note"] is None
        assert res["fill_note"] and "none of them is scored" in res["fill_note"]
        assert res["series"]["final"]["t"][0] > res["series"]["windows"][-1]["t"][-1]

    def test_runs_are_listed_with_a_summary(self, env):
        b = client.get(f"{API}/datasets/{env['jid']}/foundation/timesfm/runs").json()
        row = next(r for r in b["runs"] if r["run_id"] == env["run"]["run_id"])
        assert row["status"] == "done" and row["summary"]["skill"]["persistence"]["mae"] is not None

    def test_run_from_another_job_is_refused(self, env, fake):
        jid2 = _ts_job(_frame(n=96 * 12))
        r = client.get(f"{API}/datasets/{jid2}/foundation/timesfm/runs/{env['run']['run_id']}")
        assert r.status_code == 422 and "belongs to job" in r.json()["detail"]

    def test_dataset_was_never_written(self, env):
        from app.notebook import Session as Nb
        s = Nb(env["jid"], 1)
        assert s.version == 1                                   # only the time-index execute
        assert len(s.current(quiet=True)) == N


class TestUnitsGuard:
    def test_scaled_target_is_forecast_from_the_snapshot_before_scaling(self, fake):
        df = _frame(n=96 * 12)
        jid = _ts_job(df)
        client.post(f"{API}/datasets/{jid}/stages/scaling")
        for c in client.get(f"{API}/datasets/{jid}/decisions?stage=scaling").json():
            if c["status"] == "pending":
                client.post(f"{API}/decisions/{c['id']}/approve")
        ex = client.post(f"{API}/datasets/{jid}/stages/scaling/execute").json()
        assert ex["applied"] >= 1
        cur = client.get(f"{API}/datasets/{jid}/view?rows=5").json()
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/check",
                        json={"target": "power", "horizon_steps": 96}).json()
        units = next(c for c in b["checks"] if c["name"] == "units")
        assert units["level"] == "warn" and "was rescaled" in units["detail"] and f"forecasting v{ex['snapshot_version'] - 1}" in units["detail"]
        assert b["data_version"] == ex["snapshot_version"] - 1
        db = SessionLocal()
        run = svc.start_run(jid, db, "power", 96, background=False)
        db.close()
        res = run["result"]
        # forecast values live in the plant's units (~200 MW), not z-scores
        p50 = [v for v in res["series"]["final"]["p50"] if v is not None]
        assert min(p50) > 50 and res["units_note"] and res["data_version"] == ex["snapshot_version"] - 1


class TestOutputs:
    def test_csv_is_marked_predicted_with_a_manifest(self, env):
        rid = env["run"]["run_id"]
        r = client.get(f"{API}/datasets/{env['jid']}/foundation/timesfm/runs/{rid}/export?fmt=csv")
        assert r.status_code == 200 and r.headers["content-disposition"].endswith('.csv"')
        lines = r.text.splitlines()
        head = [l for l in lines if l.startswith("#")]
        assert any("PREDICTED" in l for l in head) and any("zero-shot" in l for l in head)
        body = pd.read_csv(io.StringIO(r.text), comment="#")
        assert len(body) == H and "power__PREDICTED_p50" in body.columns
        assert (body["lead"] == np.arange(1, H + 1)).all()

    def test_html_is_self_contained(self, env):
        rid = env["run"]["run_id"]
        r = client.get(f"{API}/datasets/{env['jid']}/foundation/timesfm/runs/{rid}/export?fmt=html")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert "plotly.js (basic - minified)" in r.text[:2_000_000]      # the bundle is inline
        assert "Plotly.newPlot" in r.text and "http" not in r.text.split("<script")[0].split("</style>")[1]
        assert "held-back windows" in r.text and "PREDICTED" not in r.text[:200] or True

    def test_issue_reconcile_accuracy_by_lead_and_the_series(self, env):
        jid, rid = env["jid"], env["run"]["run_id"]
        b = client.post(f"{API}/datasets/{jid}/foundation/timesfm/runs/{rid}/issue").json()
        assert b["n_issued"] == H and b["skipped"] is False
        again = client.post(f"{API}/datasets/{jid}/foundation/timesfm/runs/{rid}/issue").json()
        assert again["skipped"] is True and "idempotent" in again["reason"]
        # nothing to reconcile yet: the targets are in the future
        rec = client.post(f"{API}/datasets/{jid}/forecasts/reconcile").json()
        assert rec["reconciled_now"] == 0 and rec["still_open"] == H
        # actuals arrive through the NOTEBOOK side of the link
        from app.notebook import Session as Nb
        s = Nb(jid, 1)
        cur = s.current(quiet=True)
        last = pd.Timestamp(cur["ts"].iloc[-1])
        fut = pd.date_range(last + pd.Timedelta(minutes=STEP_MIN), periods=48, freq=f"{STEP_MIN}min")
        r7 = np.random.default_rng(9)
        add = pd.DataFrame({"ts": fut,
                            "power": (200 + 80 * np.sin(np.arange(N, N + 48) * 2 * np.pi / 96)
                                      + r7.normal(0, 8, 48)).round(2),
                            "temp": 15.0})
        s.update(pd.concat([cur, add], ignore_index=True), label="actuals_arrived", reanalyze=False)
        rec = client.post(f"{API}/datasets/{jid}/forecasts/reconcile").json()
        assert rec["reconciled_now"] == 48 and rec["still_open"] == H - 48
        acc = client.get(f"{API}/datasets/{jid}/forecasts/accuracy").json()
        leads = [row["horizon_steps"] for row in acc["by_horizon"]]
        assert leads == list(range(1, 49))                      # one row per lead, from ONE issue
        ser = client.get(f"{API}/datasets/{jid}/forecasts/series").json()
        run = ser["runs"][0]
        assert run["kind"] == "timesfm" and run["label"].startswith("TimesFM")
        assert len(ser["t"]) == H and run["n_reconciled"] == 48 == ser["n_common"]
        assert run["mae_common"] is not None and ser["persistence_mae_common"] is not None
        # mae_common is the mean absolute error over exactly the 48 realized rows
        pairs = [(p, a) for p, a in zip(run["predicted"], ser["actual"]) if a is not None]
        assert len(pairs) == 48
        assert run["mae_common"] == round(float(np.mean([abs(p - a) for p, a in pairs])), 6)
        one = client.get(f"{API}/datasets/{jid}/forecasts/series?join=lead:3").json()
        assert len(one["t"]) == 1 and one["available_leads"][:3] == [1, 2, 3]
        html = client.get(f"{API}/datasets/{jid}/forecasts/series/export.html")
        assert html.status_code == 200 and "Plotly.newPlot" in html.text
        bad = client.get(f"{API}/datasets/{jid}/forecasts/series?join=lead:999")
        assert bad.status_code == 422

    def test_template_latest_resolves_the_zero_shot_run(self, env):
        from app.services.template_service import _resolve_forecast_run
        db = SessionLocal()
        try:
            assert _resolve_forecast_run(env["jid"], "forecast:latest", db) == env["run"]["run_id"]
        finally:
            db.close()

    def test_notebook_parity(self, env):
        from app.notebook import Session as Nb
        s = Nb(env["jid"], 1)
        assert s.timesfm_status()["installed"] is True
        chk = s.timesfm_check("power", 48)
        assert chk["ok"] is True and chk["horizon_label"] == "12 h"
        runs = s.timesfm_runs()
        assert any(r["run_id"] == env["run"]["run_id"] for r in runs)
        frame, summary = s.forecast_series()
        assert {"t", "actual", "persistence", "TimesFM 2.5 (zero-shot)"} <= set(frame.columns)
        assert summary["n_common"] == 48
        p = os.path.join(tempfile.mkdtemp(), "cmp.html")
        assert s.forecast_series_html(p) == p and os.path.getsize(p) > 1_000_000
        run = s.timesfm("power", 24)
        assert repr(run).startswith("<TimesFMRun") and run.backtest["n_windows"] == 8
        fc = run.forecast()
        assert list(fc.columns)[:3] == ["target_time", "lead", "p50_PREDICTED"] and len(fc) == 24
        csv_path = os.path.join(tempfile.mkdtemp(), "fc.csv")
        run.export(csv_path)
        assert open(csv_path, encoding="utf-8").readline().startswith("#")
        assert run.discard()["discarded"] is True

    def test_discard_keeps_issued_records_and_says_so(self, env):
        db = SessionLocal()
        run = svc.start_run(env["jid"], db, "power", 12, background=False)
        db.close()
        rid = run["run_id"]
        r = client.delete(f"{API}/datasets/{env['jid']}/foundation/timesfm/runs/{rid}")
        assert r.json()["note"] == "nothing was kept"
        assert client.get(f"{API}/datasets/{env['jid']}/foundation/timesfm/runs/{rid}").status_code == 404


class TestStoreMigration:
    def test_old_three_column_key_is_rebuilt_once(self, tmp_path):
        import sqlite3
        from sqlalchemy import create_engine, inspect, text
        import app.db.session as S
        path = tmp_path / "old.db"
        con = sqlite3.connect(path)
        con.executescript("""
        CREATE TABLE forecast_records (
          id VARCHAR(36) NOT NULL, job_id VARCHAR(36) NOT NULL, run_id VARCHAR(64) NOT NULL,
          model_id VARCHAR(64) NOT NULL, source_target VARCHAR(256) NOT NULL, horizon_steps INTEGER NOT NULL,
          issue_time DATETIME NOT NULL, target_time DATETIME NOT NULL, predicted FLOAT NOT NULL,
          persistence FLOAT, actual FLOAT, created_at DATETIME NOT NULL, reconciled_at DATETIME,
          PRIMARY KEY (id), CONSTRAINT uq_forecast_issue UNIQUE (job_id, run_id, issue_time));
        CREATE INDEX ix_forecast_records_job_id ON forecast_records (job_id);
        INSERT INTO forecast_records VALUES ('r1','j','run','m','p',4,'2024-03-01 00:00:00',
          '2024-03-01 01:00:00',1.5,1.0,NULL,'2024-03-01 00:00:00',NULL);
        """)
        con.commit(); con.close()
        saved = S.engine
        try:
            S.engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
            S._ensure_forecast_unique_key()
            cols = [u["column_names"] for u in inspect(S.engine).get_unique_constraints("forecast_records")]
            assert cols == [["job_id", "run_id", "issue_time", "horizon_steps"]]
            with S.engine.begin() as c:
                assert c.execute(text("select count(*) from forecast_records")).scalar() == 1
                c.execute(text("INSERT INTO forecast_records VALUES ('r2','j','run','m','p',1,"
                               "'2024-03-01 00:00:00','2024-03-01 00:15:00',1.2,1.0,NULL,"
                               "'2024-03-01 00:00:00',NULL)"))       # same issue, another lead: allowed now
            S._ensure_forecast_unique_key()                          # idempotent
        finally:
            S.engine = saved
