"""
Feature-engineering stage (T3): lag/rolling/calendar analysis, leakage-safe
execution, disclosed method fallback, and export fidelity.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.ts_features import (
    lag_candidates, seasonal_periods, rolling_windows, lag_strengths,
    suggest_lags, calendar_parts, apply_ts_feature_action,
)

client = TestClient(app)


def cyclic_frame(n=768):
    """8 days of 15-min data: strong daily cycle + a pure-noise column."""
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    t = np.arange(n)
    power = (200 + 80 * np.sin(t * 2 * np.pi / 96)
             + np.random.default_rng(7).normal(0, 5, n))
    return pd.DataFrame({
        "ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
        "power_kw": power,
        "sensor_noise": np.random.default_rng(11).normal(0, 1, n),
    })


def upload_ts(df, run_stage0=True):
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "time_series"})
    jid = r.json()["job_id"]
    client.post(f"/api/v1/datasets/{jid}/profile")
    if run_stage0:
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")
    return jid


def approve_and_execute(jid, stage):
    for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage={stage}").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve")
    return client.post(f"/api/v1/datasets/{jid}/stages/{stage}/execute")


def active_frame(jid):
    from app.db.session import SessionLocal
    from app.models.job import PipelineJob
    from app.services.versioning_service import load_active_dataframe
    db = SessionLocal()
    out = load_active_dataframe(db.get(PipelineJob, jid), db)
    db.close()
    return out


# ── candidates from frequency + span ─────────────────────────────────────────
class TestCandidates:
    def test_lag_candidates_include_daily_at_15min(self):
        assert lag_candidates(900.0, 768) == [1, 2, 3, 4, 96]

    def test_weekly_needs_three_weeks(self):
        assert "weekly" not in seasonal_periods(900.0, 768)      # 8 days
        per = seasonal_periods(900.0, 3 * 672 + 10)              # >3 weeks
        assert per == {"daily": 96, "weekly": 672}

    def test_no_frequency_short_lags_only(self):
        assert lag_candidates(None, 500) == [1, 2, 3, 4]

    def test_rolling_windows_from_frequency(self):
        wins = [w["window"] for w in rolling_windows(900.0, 768)]
        assert wins == [4, 96]
        assert [w["window"] for w in rolling_windows(None, 500)] == [4]

    def test_hourly_data_gets_daily_window_only(self):
        wins = [w["window"] for w in rolling_windows(3600.0, 200)]
        assert wins == [24]                # a "1-hour window" would be 1 step


class TestLagEvidence:
    def test_fallback_method_is_disclosed(self):
        s = pd.Series(np.sin(np.arange(500) / 5.0))
        st = lag_strengths(s, [1, 2])
        assert st["method"] in ("acf", "pacf")
        if st["method"] == "acf":          # statsmodels absent in CI
            assert "autocorrelation" in st["method_note"]
        # the band is z/sqrt(n) with z raised for the two candidates tested
        from scipy.stats import norm
        assert st["band"] == round(float(norm.ppf(1 - 0.025 / 2)) / np.sqrt(500), 4)
        assert "adjusted for the 2 candidate lag(s) tested (Bonferroni)" in st["method_note"]

    def test_band_widens_with_the_number_of_candidates(self):
        """Five candidates against a single-lag 95 % band would hand a pure-noise
        column a spurious lag card about one time in four."""
        s = pd.Series(np.random.default_rng(3).normal(0, 1, 800))
        two = lag_strengths(s, [1, 2])["band"]
        five = lag_strengths(s, [1, 2, 3, 4, 96])["band"]
        assert five > two
        assert round(five / two, 2) == round(2.576 / 2.241, 2)      # z(5) / z(2)

    def test_noise_yields_no_suggestions(self):
        s = pd.Series(np.random.default_rng(3).normal(0, 1, 800))
        assert suggest_lags(lag_strengths(s, [1, 2, 3, 4, 96])) == []

    def test_cyclic_signal_finds_daily_lag(self):
        df = cyclic_frame()
        st = lag_strengths(df["power_kw"], [1, 2, 3, 4, 96], seasonal=[96])
        lags = suggest_lags(st)
        assert 96 in lags and 1 in lags
        assert "seasonal lag(s) [96] by plain autocorrelation" in st["method_note"]

    def test_seasonal_lag_is_not_judged_by_pacf(self):
        """Under PACF a strongly daily series scores ~0.03 at lag 96 (every
        intermediate lag is conditioned on), so the daily lag would never be
        offered — the seasonal lag must be judged by plain autocorrelation."""
        df = cyclic_frame()
        st = lag_strengths(df["power_kw"], [1, 2, 3, 4, 96], seasonal=[96])
        assert st["strengths"][96] > 0.5                  # the series repeats daily
        st_no = lag_strengths(df["power_kw"], [1, 2, 3, 4, 96])
        if st_no["method"] == "pacf":                       # statsmodels installed
            assert abs(st_no["strengths"][96]) < st_no["band"]

    def test_too_short_series_says_so(self):
        st = lag_strengths(pd.Series(np.arange(10.0)), [1])
        assert st["method"] == "none" and "too few" in st["method_note"]

    def test_suggestions_capped_at_five(self):
        strengths = {"strengths": {l: 0.9 - 0.01 * l for l in range(1, 10)},
                     "band": 0.05, "method": "acf"}
        assert len(suggest_lags(strengths)) == 5


class TestCalendarParts:
    def test_short_subdaily_span_hour_only(self):
        parts = calendar_parts(900.0, 8.0)
        assert [p["part"] for p in parts] == ["hour"]
        assert parts[0]["kind"] == "cyclical"

    def test_longer_spans_unlock_more(self):
        assert [p["part"] for p in calendar_parts(900.0, 20.0)] == ["hour", "dayofweek"]
        assert "dayofyear" in [p["part"] for p in calendar_parts(900.0, 400.0)]

    def test_daily_data_gets_no_hour(self):
        assert "hour" not in [p["part"] for p in calendar_parts(86400.0, 100.0)]


# ── apply ────────────────────────────────────────────────────────────────────
class TestApply:
    def test_lags_shift_and_leading_nan(self):
        df = pd.DataFrame({"v": [10.0, 20.0, 30.0, 40.0]})
        out, _, after = apply_ts_feature_action(df, "v", "ts_add_lags",
                                                {"lags": [1, 2]})
        assert list(out["v_lag1"].iloc[1:]) == [10.0, 20.0, 30.0]
        assert pd.isna(out["v_lag1"].iloc[0])
        assert pd.isna(out["v_lag2"].iloc[1])
        assert after["added"] == ["v_lag1", "v_lag2"]

    def test_existing_columns_never_overwritten(self):
        df = pd.DataFrame({"v": [1.0, 2.0], "v_lag1": [99.0, 99.0]})
        out, _, after = apply_ts_feature_action(df, "v", "ts_add_lags",
                                                {"lags": [1]})
        assert list(out["v_lag1"]) == [99.0, 99.0]
        assert after["skipped_existing"] == ["v_lag1"]

    def test_rolling_never_sees_current_row(self):
        df = pd.DataFrame({"v": np.arange(30, dtype=float)})
        out, _, _ = apply_ts_feature_action(df, "v", "ts_add_rolling",
                                            {"windows": [4], "stats": ["mean"]})
        i = 10   # window at i must be mean of rows i-4 .. i-1
        assert float(out["v_roll4_mean"].iloc[i]) == pytest.approx(
            float(df["v"].iloc[i - 4:i].mean()))
        # spike the current row: its own rolling value must not move
        df2 = df.copy()
        df2.loc[i, "v"] = 10_000.0
        out2, _, _ = apply_ts_feature_action(df2, "v", "ts_add_rolling",
                                             {"windows": [4], "stats": ["mean"]})
        assert float(out2["v_roll4_mean"].iloc[i]) == float(out["v_roll4_mean"].iloc[i])

    def test_calendar_cyclical_values(self):
        df = pd.DataFrame({"t": pd.to_datetime(
            ["2024-03-01 00:00", "2024-03-01 06:00", "2024-03-01 12:00"])})
        out, _, _ = apply_ts_feature_action(
            df, "t", "ts_add_calendar",
            {"parts": [{"part": "hour", "kind": "cyclical"}]})
        assert float(out["t_hour_sin"].iloc[0]) == pytest.approx(0.0, abs=1e-9)
        assert float(out["t_hour_cos"].iloc[0]) == pytest.approx(1.0)
        assert float(out["t_hour_sin"].iloc[1]) == pytest.approx(1.0)   # 06:00
        assert float(out["t_hour_cos"].iloc[2]) == pytest.approx(-1.0)  # 12:00

    def test_calendar_requires_datetime(self):
        df = pd.DataFrame({"t": ["2024-01-01", "2024-01-02"]})
        with pytest.raises(ValueError, match="Time Index"):
            apply_ts_feature_action(df, "t", "ts_add_calendar",
                                    {"parts": [{"part": "hour"}]})

    def test_bad_params_refused(self):
        df = pd.DataFrame({"v": [1.0, 2.0]})
        with pytest.raises(ValueError, match="lags"):
            apply_ts_feature_action(df, "v", "ts_add_lags", {"lags": []})
        with pytest.raises(ValueError, match="windows"):
            apply_ts_feature_action(df, "v", "ts_add_rolling", {"windows": []})


# ── service + routes ─────────────────────────────────────────────────────────
class TestStage:
    def test_requires_time_index_executed(self):
        jid = upload_ts(cyclic_frame(), run_stage0=False)
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_features")
        assert r.status_code == 422 and "Time Index" in r.json()["detail"]

    def test_tabular_job_refused(self):
        df = cyclic_frame().drop(columns=["ts"])
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid}/profile")
        r = client.post(f"/api/v1/datasets/{jid}/stages/ts_features")
        assert r.status_code == 422 and "time-series" in r.json()["detail"]

    def test_cards_cite_measured_evidence(self):
        jid = upload_ts(cyclic_frame())
        cards = client.post(f"/api/v1/datasets/{jid}/stages/ts_features").json()["cards"]

        lag = next(c for c in cards if c["column_name"] == "power_kw"
                   and c["recommendation"] == "ts_add_lags")
        assert 96 in lag["params"]["lags"] and 1 in lag["params"]["lags"]
        assert "significance band" in lag["finding"]
        assert "(daily)" in lag["finding"]
        # the alternatives carry their own lag sets
        alt_sets = [a["params"]["lags"] for a in lag["alternatives"]]
        assert [1] in alt_sets

        cal = next(c for c in cards if c["recommendation"] == "ts_add_calendar")
        assert [p["part"] for p in cal["params"]["parts"]] == ["hour"]

        # a pure-noise column earns NO lag card
        assert not any(c["column_name"] == "sensor_noise"
                       and c["recommendation"] == "ts_add_lags" for c in cards)

    def test_execution_adds_columns_and_audit(self):
        jid = upload_ts(cyclic_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/ts_features")
        r = approve_and_execute(jid, "ts_features")
        assert r.status_code == 200
        out = active_frame(jid)
        for name in ("ts_hour_sin", "ts_hour_cos", "power_kw_lag1",
                     "power_kw_lag96", "power_kw_roll4_mean",
                     "power_kw_roll96_std"):
            assert name in out.columns, name
        assert len(out) == 768                     # rows untouched
        # leakage spot-checks on the materialised frame
        assert float(out["power_kw_lag1"].iloc[5]) == float(out["power_kw"].iloc[4])
        i = 200
        assert float(out["power_kw_roll4_mean"].iloc[i]) == pytest.approx(
            float(out["power_kw"].iloc[i - 4:i].mean()))

    def test_queue_lists_features_last(self):
        jid = upload_ts(cyclic_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/ts_features")
        q = client.get(f"/api/v1/datasets/{jid}/queue").json()
        assert [s["stage"] for s in q["stages"]][-1] == "ts_features"


# ── export fidelity ──────────────────────────────────────────────────────────
class TestExportFidelity:
    def test_pipeline_script_reproduces_features(self, tmp_path):
        jid = upload_ts(cyclic_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/ts_features")
        approve_and_execute(jid, "ts_features")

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
        out = cyclic_frame()
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)

        assert list(out.columns) == list(engine_df.columns)
        for colname in ("power_kw_lag96", "power_kw_roll96_std", "ts_hour_sin"):
            pd.testing.assert_series_equal(
                out[colname].astype(float).reset_index(drop=True),
                engine_df[colname].astype(float).reset_index(drop=True),
                check_dtype=False, check_names=False)


# ── notebook ─────────────────────────────────────────────────────────────────
