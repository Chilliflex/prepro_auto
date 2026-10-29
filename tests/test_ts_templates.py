"""
Deliverable templates (T10): validation, rendering arithmetic, forecast
joins with permanent PREDICTED marking, future-row appending, presets.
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
INJ = None   # filled by the fixture


@pytest.fixture(scope="module")
def env():
    global INJ
    rng = pd.date_range("2024-03-01", periods=N, freq="15min")
    r7 = np.random.default_rng(7)
    INJ = (2000 + 800 * np.sin(np.arange(N) * 2 * np.pi / 96)
           + r7.normal(0, 80, N)).round(1)
    up = pd.DataFrame({"ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
                       "inj_kw": INJ, "avc_kw": np.full(N, 5000.0),
                       "temp": (15 + r7.normal(0, 1, N)).round(2)})
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("p.csv", io.BytesIO(up.to_csv(index=False).encode()), "text/csv")},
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
    db = SessionLocal()
    out = train_from_session(jid, TrainSpec(target="inj_kw",
                                            forecast_horizon=4,
                                            models=["linear"]),
                             db, training_mode="trusted")
    db.close()
    client.post(f"/api/v1/datasets/{jid}/forecasts/issue",
                json={"run_ids": [out["run_id"]]})
    return {"jid": jid, "rid": out["run_id"]}


SLDC = {
    "name": "sldc", "aggregation": "raw",
    "time": {"source": "ts", "as": "date"},
    "block_column": {"as": "block"},
    "columns": [
        {"source": "avc_kw", "as": "avcmwh", "scale": 0.00025,
         "scale_note": "kW over 15 min → MWh"},
        {"source": "inj_kw", "as": "injmwh", "scale": 0.00025},
        {"source": "forecast:latest", "as": "predicted_inj_mwh",
         "scale": 0.00025},
    ],
}


class TestValidation:
    def test_unknown_source_refused(self, env):
        bad = dict(SLDC, name="b1",
                   columns=[{"source": "nope", "as": "x"}])
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates", json=bad)
        assert r.status_code == 422 and "not a column" in r.json()["detail"]

    def test_block_needs_15min_output(self, env):
        bad = dict(SLDC, name="b2", aggregation="hourly")
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates", json=bad)
        assert r.status_code == 422 and "15 minutes" in r.json()["detail"]

    def test_duplicate_output_names_refused(self, env):
        bad = dict(SLDC, name="b3", columns=[
            {"source": "inj_kw", "as": "x"}, {"source": "avc_kw", "as": "x"}])
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates", json=bad)
        assert r.status_code == 422 and "duplicated" in r.json()["detail"]

    def test_unknown_forecast_run_refused(self, env):
        bad = dict(SLDC, name="b4", block_column=None, columns=[
            {"source": "forecast:deadbeef", "as": "p"}])
        bad.pop("block_column")
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates", json=bad)
        assert r.status_code == 422 and "no forecast records" in r.json()["detail"]

    def test_tabular_job_refused(self):
        df = pd.DataFrame({"a": range(50)})
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        r = client.get(f"/api/v1/datasets/{jid}/templates")
        assert r.status_code == 422 and "time-series" in r.json()["detail"]

    def test_forecast_latest_resolves_to_run_with_records(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates", json=SLDC)
        assert r.status_code == 200
        assert r.json()["columns"][2]["run_id"] == env["rid"]


class TestRender:
    def test_sldc_schedule_shape_and_arithmetic(self, env):
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=SLDC)
        r = client.post(
            f"/api/v1/datasets/{env['jid']}/templates/sldc/render?preview=5")
        p = r.json()
        assert p["columns"] == ["date", "block", "avcmwh", "injmwh",
                                "predicted_inj_mwh"]
        row0 = p["rows"][0]
        assert row0["block"] == 1                       # 00:00 → block 1
        assert row0["avcmwh"] == pytest.approx(5000 * 0.00025)
        assert row0["injmwh"] == pytest.approx(float(INJ[0]) * 0.00025)

    def test_predicted_marking_is_permanent(self, env):
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=SLDC)
        r = client.post(
            f"/api/v1/datasets/{env['jid']}/templates/sldc/render?preview=2")
        m = r.json()["manifest"]
        kinds = {c["column"]: c["kind"] for c in m["columns"]}
        assert kinds["predicted_inj_mwh"] == "PREDICTED"
        assert kinds["injmwh"] == "actual"
        assert "cannot be turned off" in m["provenance_note"]

    def test_future_rows_appended_and_disclosed(self, env):
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=SLDC)
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates/sldc/render")
        text = r.content.decode("utf-8")
        back = pd.read_csv(io.StringIO(text), comment="#")
        assert len(back) == N + 1                       # the forecast's future row
        last = back.iloc[-1]
        assert pd.notna(last["predicted_inj_mwh"]) and pd.isna(last["injmwh"])
        assert "appended for forecast target times beyond" in text
        assert "# column predicted_inj_mwh: PREDICTED" in text

    def test_csv_manifest_readable_by_pandas(self, env):
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=SLDC)
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates/sldc/render")
        back = pd.read_csv(io.BytesIO(r.content), comment="#")
        assert list(back.columns)[0] == "date"

    def test_hourly_mean_arithmetic(self, env):
        tpl = {"name": "hr", "aggregation": "hourly",
               "columns": [{"source": "inj_kw", "as": "inj_mw",
                            "agg": "mean", "scale": 0.001}]}
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=tpl)
        r = client.post(
            f"/api/v1/datasets/{env['jid']}/templates/hr/render?preview=2")
        got = r.json()["rows"][0]["inj_mw"]
        assert got == pytest.approx(float(np.mean(INJ[:4])) * 0.001, rel=1e-9)

    def test_daily_sum_method(self, env):
        tpl = {"name": "dsum", "aggregation": "daily",
               "columns": [{"source": "inj_kw", "as": "kw_sum", "agg": "sum"}]}
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=tpl)
        r = client.post(
            f"/api/v1/datasets/{env['jid']}/templates/dsum/render?preview=1")
        assert r.json()["rows"][0]["kw_sum"] == pytest.approx(
            float(np.sum(INJ[:96])), rel=1e-9)

    def test_tz_offset_shifts_and_discloses(self, env):
        tpl = {"name": "ist", "aggregation": "raw",
               "time": {"source": "ts", "as": "date", "tz_offset_hours": 5.5},
               "columns": [{"source": "inj_kw", "as": "inj"}]}
        client.post(f"/api/v1/datasets/{env['jid']}/templates", json=tpl)
        r = client.post(
            f"/api/v1/datasets/{env['jid']}/templates/ist/render?preview=1")
        p = r.json()
        assert p["rows"][0]["date"].startswith("2024-03-01T05:30")
        assert "+5.5 h" in p["manifest"]["time"]["note"]

    def test_unknown_template_404(self, env):
        r = client.post(f"/api/v1/datasets/{env['jid']}/templates/nope/render")
        assert r.status_code == 404


class TestPresets:
    def test_presets_generated_from_this_jobs_columns(self, env):
        r = client.get(f"/api/v1/datasets/{env['jid']}/templates/presets")
        pre = r.json()["presets"]
        assert "india_96_block" in pre                  # 15-min series
        srcs = {c["source"] for c in pre["raw"]["columns"]}
        assert "inj_kw" in srcs and "forecast:latest" in srcs
        assert "starting points" in r.json()["note"]

    def test_presets_are_valid_templates(self, env):
        pre = client.get(
            f"/api/v1/datasets/{env['jid']}/templates/presets").json()["presets"]
        for name, spec in pre.items():
            r = client.post(f"/api/v1/datasets/{env['jid']}/templates",
                            json=spec)
            assert r.status_code == 200, (name, r.text)


class TestNotebook:
    def test_session_roundtrip(self, env):
        from app.notebook import Session as NbSession
        s = NbSession(env["jid"], 1)
        s.save_template(SLDC)
        frame, manifest = s.render_template("sldc")
        assert list(frame.columns) == ["date", "block", "avcmwh", "injmwh",
                                       "predicted_inj_mwh"]
        assert manifest["columns"][2]["kind"] == "PREDICTED"
        assert "sldc" in s.templates()["templates"]
