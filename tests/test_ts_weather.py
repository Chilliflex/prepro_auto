"""
Farm layout + weather connectors (T6). All network calls go through the
stubbed `weather_service._http_get_json`; stub values are functions of the
requested coordinates so every aggregate is hand-checkable.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import weather_service
from app.services.weather_service import farm_summary

client = TestClient(app)


@pytest.fixture(autouse=True)
def stub_http(monkeypatch):
    calls = []

    def fake(url, params):
        calls.append({"url": url, "params": dict(params)})
        gran = "minutely_15" if "minutely_15" in params else "hourly"
        freq = "15min" if gran == "minutely_15" else "h"
        times = pd.date_range(f"{params['start_date']} 00:00",
                              f"{params['end_date']} 23:45", freq=freq)
        lat = float(params["latitude"])
        block = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
        for v in params[gran].split(","):
            block[v] = list(np.full(len(times), round(lat * 10, 2)))
        return {"latitude": round(lat, 2) + 0.01,
                "longitude": float(params["longitude"]) - 0.01,
                "elevation": 123.0, gran: block}

    monkeypatch.setattr(weather_service, "_http_get_json", fake)
    return calls


def ts_job(n=96):
    rng = pd.date_range("2024-03-01 00:00", periods=n, freq="15min")
    df = pd.DataFrame({"ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
                       "power_kw": np.linspace(100, 500, n).round(1)})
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
    return jid


FARM = {"assets": [
    {"id": "T1", "latitude": 26.90, "longitude": 70.90, "rated_kw": 2000},
    {"id": "T2", "latitude": 26.98, "longitude": 70.98, "rated_kw": 1000}]}
FETCH = {"start": "2024-02-29", "end": "2024-03-01", "utc_offset_hours": 5.5}


class TestFarm:
    def test_summary_arithmetic(self):
        s = farm_summary(FARM["assets"], grid_km=9.0)
        assert s["n_assets"] == 2
        assert s["total_rated_kw"] == 3000.0
        assert 10 < s["span_km"] < 14           # ~12 km by haversine
        assert s["grid_cells_at_spacing"] == 2  # different 9-km cells

    def test_validation(self):
        jid = ts_job()
        r = client.post(f"/api/v1/datasets/{jid}/farm", json={"assets": []})
        assert r.status_code == 422
        r = client.post(f"/api/v1/datasets/{jid}/farm", json={"assets": [
            {"id": "A", "latitude": 10.0, "longitude": 70.0},
            {"id": "B", "latitude": 40.0, "longitude": 100.0}]})
        assert r.status_code == 422 and "typo" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{jid}/farm", json={"assets": [
            {"id": "A", "latitude": 10.0, "longitude": 70.0},
            {"id": "A", "latitude": 10.1, "longitude": 70.1}]})
        assert r.status_code == 422 and "Duplicate" in r.json()["detail"]

    def test_store_and_get(self):
        jid = ts_job()
        r = client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        assert r.status_code == 200
        got = client.get(f"/api/v1/datasets/{jid}/farm").json()
        assert [a["id"] for a in got["assets"]] == ["T1", "T2"]
        assert got["summary"]["grid_cells_at_spacing"] == 2

    def test_get_without_farm_404(self):
        jid = ts_job()
        assert client.get(f"/api/v1/datasets/{jid}/farm").status_code == 404

    def test_tabular_job_refused(self):
        df = pd.DataFrame({"a": range(50)})
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        r = client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        assert r.status_code == 422 and "time-series" in r.json()["detail"]


class TestFetch:
    def test_archive_is_default_host(self, stub_http):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert r.status_code == 200, r.text
        assert "historical-forecast-api" in r.json()["host"]
        assert all("historical-forecast-api" in c["url"] for c in stub_http)
        assert "training source" in r.json()["source_note"]

    def test_live_host_on_request(self, stub_http):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch",
                        json={**FETCH, "source": "live"})
        assert "api.open-meteo.com" in r.json()["host"]
        assert all("api.open-meteo.com" in c["url"] for c in stub_http)

    def test_capacity_weighted_aggregate(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.versioning_service import load_active_dataframe
        db = SessionLocal()
        out = load_active_dataframe(db.get(PipelineJob, jid), db)
        db.close()
        expect = 269.0 * (2000 / 3000) + 269.8 * (1000 / 3000)
        got = float(out["wx_wind_speed_10m"].dropna().iloc[0])
        assert got == pytest.approx(expect, abs=0.01)
        assert "wx_wind_speed_10m__T1" in out.columns   # per-asset ≤ 8

    def test_clock_conversion_and_match_rate(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        m = r.json()["merge"]
        assert m["match_rate"] == 1.0                   # IST day covered by 2 UTC days
        assert "5.5 h" in m["clock"]

    def test_naive_clock_requires_offset(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch",
                        json={"start": "2024-02-29", "end": "2024-03-01"})
        assert r.status_code == 422
        assert "utc_offset_hours" in r.json()["detail"]

    def test_snapped_coordinates_disclosed(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        for a in r.json()["assets"]:
            assert a["moved_km"] is not None and a["moved_km"] > 0
            assert a["requested"] != a["returned"]

    def test_interpolation_note_recorded(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert "TEMPORAL INTERPOLATIONS" in r.json()["granularity_note"]
        r2 = client.post(f"/api/v1/datasets/{jid}/undo")
        r3 = client.post(f"/api/v1/datasets/{jid}/weather/fetch",
                         json={**FETCH, "granularity": "hourly"})
        assert "hourly model output" in r3.json()["granularity_note"]

    def test_duplicate_fetch_refused(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert r.status_code == 422 and "already present" in r.json()["detail"]

    def test_undo_removes_weather(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        client.post(f"/api/v1/datasets/{jid}/undo")
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert not any(c["name"].startswith("wx_") for c in v["columns"])

    def test_single_site_fallback_from_physics(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                    json={"domain": "solar", "latitude": 26.9,
                          "longitude": 70.9, "utc_offset_hours": 5.5,
                          "rated_kw": 5000})
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert r.status_code == 200, r.text
        assert r.json()["assets"][0]["id"] == "site"
        # solar domain -> solar default variables
        assert "shortwave_radiation" in r.json()["variables"]

    def test_no_farm_no_physics_422(self):
        jid = ts_job()
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert r.status_code == 422 and "farm" in r.json()["detail"].lower()

    def test_many_assets_suppress_per_asset_columns(self):
        jid = ts_job()
        assets = [{"id": f"T{i}", "latitude": 26.9 + i * 0.005,
                   "longitude": 70.9, "rated_kw": 100} for i in range(10)]
        client.post(f"/api/v1/datasets/{jid}/farm", json={"assets": assets})
        r = client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        assert r.status_code == 200
        assert r.json()["per_asset_columns"] is False
        assert not any("__T0" in c for c in r.json()["columns"])

    def test_audit_log_and_export_gap(self):
        jid = ts_job()
        client.post(f"/api/v1/datasets/{jid}/farm", json=FARM)
        client.post(f"/api/v1/datasets/{jid}/weather/fetch", json=FETCH)
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.models.snapshot import TransformationLog
        from app.services.export_service import export_pipeline_code
        from sqlalchemy import select
        db = SessionLocal()
        job = db.get(PipelineJob, jid)
        logs = db.scalars(select(TransformationLog).where(
            TransformationLog.job_id == jid,
            TransformationLog.action == "weather_fetch")).all()
        assert len(logs) == 1
        assert logs[0].after_stats["match_rate"] == 1.0
        code, _, _ = export_pipeline_code(job, db)
        db.close()
        text = code.decode("utf-8")
        assert "WEATHER FETCH (network)" in text
        assert "_manual_gap" in text


class TestBilinear:
    def test_center_and_corners(self):
        from app.services.cfsv2_source import interpolate_field
        glats = np.array([26.0, 27.0])
        glons = np.array([70.0, 71.0])
        field = np.array([[10.0, 20.0], [30.0, 40.0]])
        assert interpolate_field(field, glats, glons, 26.5, 70.5) == pytest.approx(25.0)
        assert interpolate_field(field, glats, glons, 26.0, 70.0) == 10.0
        assert interpolate_field(field, glats, glons, 27.0, 71.0) == 40.0

    def test_outside_grid_clamps(self):
        from app.services.cfsv2_source import interpolate_field
        glats = np.array([26.0, 27.0])
        glons = np.array([70.0, 71.0])
        field = np.array([[10.0, 20.0], [30.0, 40.0]])
        assert interpolate_field(field, glats, glons, 25.0, 69.0) == 10.0

    def test_nan_corner_renormalises(self):
        from app.services.cfsv2_source import interpolate_field
        glats = np.array([26.0, 27.0])
        glons = np.array([70.0, 71.0])
        field = np.array([[10.0, np.nan], [30.0, 40.0]])
        v = interpolate_field(field, glats, glons, 26.5, 70.5)
        assert 10.0 < v < 40.0 and not np.isnan(v)

    def test_eccodes_guard_names_the_extra(self):
        from app.services.cfsv2_source import _require_eccodes
        with pytest.raises(ImportError, match=r"prepro-auto\[cfsv2\]"):
            _require_eccodes()


class TestNotebook:
    def test_session_farm_and_weather(self):
        from app.notebook import Session as NbSession
        jid = ts_job()
        s = NbSession(jid, 1)
        rec = s.farm(FARM["assets"])
        assert rec["summary"]["n_assets"] == 2
        rep = s.weather("2024-02-29", "2024-03-01", utc_offset_hours=5.5)
        assert rep["merge"]["match_rate"] == 1.0
        assert rep["snapshot_version"] >= 1

    def test_session_weather_merge_false_returns_frame(self):
        from app.notebook import Session as NbSession
        jid = ts_job()
        s = NbSession(jid, 1)
        s.farm(FARM["assets"])
        rep = s.weather("2024-02-29", "2024-03-01", merge=False)
        assert "frame" in rep and len(rep["frame"]) > 0
        assert "snapshot_version" not in rep
