"""
Renewables physics pack (T5): wind shear fit + fallbacks, solar geometry,
clear-sky/kt, cell temperature, QC flags, quality integration, and export
fidelity. Physics fixtures are constructed from known laws so expected
values are computable by hand.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.ts_physics import (
    hub_wind_speed, solar_position, haurwitz_ghi, to_utc_naive,
    temperature_to_kelvin, pressure_to_pa, apply_ts_physics_action,
)

client = TestClient(app)


# ── wind: shear fit + fallback hierarchy ─────────────────────────────────────
class TestWindShear:
    def test_two_height_fit_recovers_planted_alpha(self):
        v10 = pd.Series(np.linspace(3, 15, 50))
        v100 = v10 * (100 / 10) ** 0.3
        ws, alpha, method = hub_wind_speed(v10, 10, v100, 100, 120)
        assert float(alpha.median()) == pytest.approx(0.3, abs=1e-9)
        assert (method == "fitted_power_law").all()
        expect = v100 * (120 / 100) ** 0.3
        assert np.allclose(ws, expect)

    def test_alpha_clamped_to_physical_band(self):
        v10 = pd.Series([2.0] * 10)
        v100 = pd.Series([40.0] * 10)          # absurd shear -> α would be ~1.3
        _ws, alpha, _m = hub_wind_speed(v10, 10, v100, 100, 120)
        assert float(alpha.max()) == 0.5

    def test_calm_rows_fall_back_with_method(self):
        v10 = pd.Series([0.05, 5.0])
        v100 = pd.Series([1.0, 8.0])
        ws, alpha, method = hub_wind_speed(v10, 10, v100, 100, 120)
        assert method.iloc[0] == "fixed_alpha_calm"
        assert method.iloc[1] == "fitted_power_law"
        assert float(ws.iloc[0]) == pytest.approx(1.0 * (120 / 100) ** 0.14)

    def test_degenerate_layer_falls_back(self):
        v10 = pd.Series([5.0])
        v11 = pd.Series([5.2])
        _ws, alpha, method = hub_wind_speed(v10, 10, v11, 11.5, 120)
        assert method.iloc[0] == "fixed_alpha_from_low"
        assert float(alpha.iloc[0]) == 0.14

    def test_hub_between_heights_log_interp(self):
        v10 = pd.Series([5.0])
        v100 = pd.Series([8.0])
        ws, _a, method = hub_wind_speed(v10, 10, v100, 100, 50)
        assert method.iloc[0] == "log_interp"
        frac = (np.log(50) - np.log(10)) / (np.log(100) - np.log(10))
        assert float(ws.iloc[0]) == pytest.approx(5 + frac * 3)

    def test_single_height_fixed_alpha(self):
        v = pd.Series([6.0])
        ws, _a, method = hub_wind_speed(v, 10, None, None, 120,
                                        alpha_fallback=0.2)
        assert method.iloc[0] == "fixed_alpha_single"
        assert float(ws.iloc[0]) == pytest.approx(6 * 12 ** 0.2)

    def test_measurement_at_hub_passthrough(self):
        v = pd.Series([7.3])
        ws, _a, method = hub_wind_speed(v, 120, None, None, 120)
        assert method.iloc[0] == "at_hub_height"
        assert float(ws.iloc[0]) == 7.3


class TestWindFeatures:
    def test_density_and_specific_power(self):
        df = pd.DataFrame({"ws": [10.0], "t": [15.0], "p": [1013.25]})
        out, _, _ = apply_ts_physics_action(
            df, None, "ts_wind_features",
            {"wind_speed_col": "ws", "temperature_col": "t",
             "pressure_col": "p"})
        rho = 101325.0 / (287.05 * 288.15)     # ≈ 1.225 at ISA
        assert float(out["ws_rho"].iloc[0]) == pytest.approx(rho, rel=1e-6)
        assert float(out["ws_cubed"].iloc[0]) == 1000.0
        assert float(out["ws_specific_power"].iloc[0]) == pytest.approx(
            0.5 * rho * 1000.0, rel=1e-6)

    def test_region_flags(self):
        df = pd.DataFrame({"ws": [1.0, 8.0, 20.0, 30.0]})
        out, _, after = apply_ts_physics_action(
            df, None, "ts_wind_features", {"wind_speed_col": "ws"})
        assert list(out["ws_region"]) == ["below_cut_in", "partial",
                                          "rated", "above_cut_out"]
        assert "1.225" in after["note"]       # no temp mapped -> ISA disclosed


# ── solar ────────────────────────────────────────────────────────────────────
class TestSolar:
    def test_equator_equinox_noon_is_overhead(self):
        t = pd.Series(pd.to_datetime(["2024-03-20 12:00:00"]))
        elev, cos_z = solar_position(t, 0.0, 0.0)
        assert elev[0] > 85.0                   # sun nearly overhead

    def test_midnight_is_below_horizon(self):
        t = pd.Series(pd.to_datetime(["2024-03-20 00:00:00"]))
        elev, _ = solar_position(t, 0.0, 0.0)
        assert elev[0] < -60.0

    def test_naive_timestamps_require_offset(self):
        t = pd.Series(pd.to_datetime(["2024-03-20 12:00:00"]))
        with pytest.raises(ValueError, match="utc_offset_hours"):
            to_utc_naive(t, None)
        utc, note = to_utc_naive(t, 5.5)
        assert utc.iloc[0] == pd.Timestamp("2024-03-20 06:30:00")
        assert "5.5" in note

    def test_haurwitz_zero_at_night_positive_at_day(self):
        ghi = haurwitz_ghi(np.array([-0.2, 0.0, 0.5, 1.0]))
        assert ghi[0] == 0.0 and ghi[1] == 0.0
        assert 0 < ghi[2] < ghi[3] < 1100

    def test_kt_only_defined_with_sun_up(self):
        df = pd.DataFrame({
            "ghi": [0.0, 400.0], "elev": [-30.0, 45.0],
            "cosz": [0.0, np.cos(np.deg2rad(45))],
        })
        out, _, after = apply_ts_physics_action(
            df, None, "ts_solar_clearsky",
            {"ghi_col": "ghi", "elevation_col": "elev",
             "cos_zenith_col": "cosz"})
        assert pd.isna(out["ghi_kt"].iloc[0])
        assert out["ghi_kt"].iloc[1] > 0
        assert after["n_kt_defined"] == 1

    def test_cell_temp_noct_arithmetic(self):
        df = pd.DataFrame({"t": [25.0], "g": [800.0]})
        out, _, _ = apply_ts_physics_action(
            df, None, "ts_solar_cell_temp",
            {"temperature_col": "t", "ghi_col": "g", "noct_c": 45.0})
        # T_cell = 25 + (45-20)/800*800 = 50
        assert float(out["t_cell"].iloc[0]) == pytest.approx(50.0)


class TestUnits:
    def test_temperature_magnitude_detection(self):
        k, note = temperature_to_kelvin(pd.Series([15.0, 20.0]))
        assert float(k.iloc[0]) == pytest.approx(288.15) and "°C" in note
        k2, note2 = temperature_to_kelvin(pd.Series([288.0, 290.0]))
        assert float(k2.iloc[0]) == 288.0 and "already K" in note2

    def test_pressure_magnitude_detection(self):
        pa, note = pressure_to_pa(pd.Series([1013.0]))
        assert float(pa.iloc[0]) == 101300.0 and "hPa" in note
        pa2, _ = pressure_to_pa(pd.Series([101300.0]))
        assert float(pa2.iloc[0]) == 101300.0


class TestQC:
    def test_flags_never_alter_values(self):
        df = pd.DataFrame({"power": [500.0, 2500.0], "elev": [-10.0, 40.0]})
        out, _, after = apply_ts_physics_action(
            df, None, "ts_physics_qc",
            {"power_col": "power", "elevation_col": "elev",
             "rated_kw": 2000.0})
        assert list(out["power"]) == [500.0, 2500.0]
        assert list(out["power__was_implausible"]) == [1, 1]
        assert after["checks"]["night_production"] == 1
        assert after["checks"]["above_rated"] == 1

    def test_missing_prerequisite_degrades_with_reason(self):
        df = pd.DataFrame({"power": [500.0]})
        out, _, after = apply_ts_physics_action(
            df, None, "ts_physics_qc",
            {"power_col": "power", "elevation_col": "not_there"})
        assert "skipped_reason" in after
        assert "geometry" in after["skipped_reason"]


# ── service + routes ─────────────────────────────────────────────────────────
def wind_frame(n=384):
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    r7 = np.random.default_rng(7)
    ws10 = np.clip(6 + 2.5 * np.sin(np.arange(n) * 2 * np.pi / 96)
                   + r7.normal(0, 1, n), 0.05, None)
    ws100 = ws10 * 10 ** 0.3
    return pd.DataFrame({
        "ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
        "ws10": ws10.round(3), "ws100": ws100.round(3),
        "temp_c": (15 + r7.normal(0, 1, n)).round(2),
        "power_kw": np.clip(ws10 ** 3 * 1.2, 0, 2000).round(1),
    })


def upload_ts(df):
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


def approve_execute(jid, stage="ts_physics"):
    for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage={stage}").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve")
    return client.post(f"/api/v1/datasets/{jid}/stages/{stage}/execute")


WIND_CFG = {"domain": "wind", "hub_height": 120, "rated_kw": 2000,
            "wind_speeds": [{"column": "ws10", "height_m": 10},
                            {"column": "ws100", "height_m": 100}]}


class TestStage:
    def test_unconfigured_and_bad_domain_refused(self):
        jid = upload_ts(wind_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics")
        assert r.status_code == 422 and "configuration" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json={"domain": "nuclear"})
        assert r.status_code == 422

    def test_solar_needs_coordinates_and_clock(self):
        jid = upload_ts(wind_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json={"domain": "solar"})
        assert r.status_code == 422 and "latitude" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json={"domain": "solar", "latitude": 28.6,
                              "longitude": 77.2})
        assert r.status_code == 422 and "utc_offset_hours" in r.json()["detail"]

    def test_wind_cards_and_execution(self):
        jid = upload_ts(wind_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json=WIND_CFG)
        assert r.status_code == 200, r.text
        recs = {c["recommendation"] for c in r.json()["cards"]}
        assert recs == {"ts_wind_hub_speed", "ts_wind_features",
                        "ts_physics_qc"}
        qc = next(c for c in r.json()["cards"]
                  if c["recommendation"] == "ts_physics_qc")
        assert qc["status"] == "pending"       # QC never auto-approves

        approve_execute(jid)
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.versioning_service import load_active_dataframe
        db = SessionLocal()
        job = db.get(PipelineJob, jid)
        out = load_active_dataframe(job, db)
        meta = job.ts_meta
        db.close()
        assert float(out["ws120_alpha"].median()) == pytest.approx(0.3, abs=0.02)
        assert "ws120_method" in out.columns
        assert meta["physics"]["domain"] == "wind"
        assert meta["physics"]["columns"]["wind_speed"] in ("ws10", "ws100")

    def test_stored_config_reused_on_empty_body(self):
        jid = upload_ts(wind_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/ts_physics", json=WIND_CFG)
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics")
        assert r.status_code == 200, r.text

    def test_column_override_validated(self):
        jid = upload_ts(wind_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json={**WIND_CFG, "columns": {"wind_speed": "nope"}})
        assert r.status_code == 422 and "not a column" in r.json()["detail"]

    def test_tabular_job_refused(self):
        df = wind_frame().drop(columns=["ts"])
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid}/profile")
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_physics",
                        json=WIND_CFG)
        assert r.status_code == 422 and "time-series" in r.json()["detail"]


class TestNotebookAndQuality:
    def test_session_physics_apply(self):
        import prepro_auto
        from app.notebook import register_dataframe, Session as NbSession
        jid = register_dataframe(wind_frame(), dataset_type="time_series")
        client.post(f"/api/v1/datasets/{jid}/profile")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")

        s = NbSession(jid, 1)     # port unused for direct-DB work
        rep = s.physics("wind", apply=True, **{k: v for k, v in WIND_CFG.items()
                                               if k != "domain"})
        assert rep["applied"] == 3
        assert any(c.startswith("ws120") for c in rep["added_columns"])

    def test_quality_counts_implausible_flags(self):
        from app.preprocessing.ts_quality import compute_ts_quality
        df = wind_frame(200)
        df["power_kw__was_implausible"] = 0
        df.loc[:29, "power_kw__was_implausible"] = 1    # 30 flags
        q = compute_ts_quality(df)
        d = next(x for x in q["quality_breakdown"]["deductions"]
                 if x["dimension"].startswith("outliers"))
        assert "30 physics-implausible" in d["detail"]
        assert d["points"] > 0


class TestExportFidelity:
    def test_pipeline_script_reproduces_physics(self, tmp_path):
        jid = upload_ts(wind_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/ts_physics", json=WIND_CFG)
        approve_execute(jid)

        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.export_service import export_pipeline_code
        from app.services.versioning_service import load_active_dataframe
        db = SessionLocal()
        job = db.get(PipelineJob, jid)
        engine_df = load_active_dataframe(job, db)
        code, _, _ = export_pipeline_code(job, db)
        db.close()

        script = tmp_path / "pipeline.py"
        script.write_bytes(code)
        ns: dict = {}
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), ns)
        out = wind_frame()
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)

        assert list(out.columns) == list(engine_df.columns)
        for colname in ("ws120", "ws120_alpha", "ws10_specific_power",
                        "power_kw__was_implausible"):
            pd.testing.assert_series_equal(
                out[colname].astype(float).reset_index(drop=True),
                engine_df[colname].astype(float).reset_index(drop=True),
                check_dtype=False, check_names=False)
        assert (out["ws120_method"].reset_index(drop=True)
                == engine_df["ws120_method"].reset_index(drop=True)).all()
