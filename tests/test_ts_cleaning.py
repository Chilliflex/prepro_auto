"""
Time-aware cleaning (T2): gap-structured fills, Hampel + stuck-sensor
outliers, disclosed suppressions, differenced-correlation evidence, and
export fidelity. Fixtures plant known defects; assertions check the stage
reports exactly those.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.ts_cleaning import (
    gap_profile, apply_ts_clean_action, hampel_flags, hampel_window,
    stuck_threshold, stuck_report, SHORT_RUN,
)

client = TestClient(app)


def plant_frame(n=384):
    """4 days of 15-min data: daily cycle + noise, 2 spikes, a 12-step stuck
    run, 7 short-gap missing cells + one 20-step outage."""
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    power = (200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
             + np.random.default_rng(7).normal(0, 3, n))
    power[100] = 900.0
    power[250] = -400.0
    power[300:312] = power[299]
    df = pd.DataFrame({"ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
                       "power_kw": power})
    for i in (40, 41, 90, 91, 92, 160, 161):
        df.loc[i, "power_kw"] = np.nan
    df.loc[200:219, "power_kw"] = np.nan
    return df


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


# ── gap profile ──────────────────────────────────────────────────────────────
class TestGapProfile:
    def test_counts_planted_runs(self):
        s = pd.Series(np.sin(np.arange(100) / 5.0))
        s.iloc[[10, 11, 30, 31, 32]] = np.nan     # two short runs (2+3)
        s.iloc[60:80] = np.nan                     # one 20-step outage
        p = gap_profile(s)
        assert p["n_missing"] == 25
        assert p["n_runs"] == 3
        assert p["max_run"] == 20
        assert p["share_short"] == round(5 / 25, 4)
        assert p["autocorr1"] is not None and p["autocorr1"] > 0.9

    def test_clean_column(self):
        p = gap_profile(pd.Series([1.0, 2.0, 3.0]))
        assert p["n_missing"] == 0 and p["share_short"] == 1.0


# ── fills ────────────────────────────────────────────────────────────────────
class TestFills:
    def test_ffill_fills_short_runs_only_and_flags(self):
        s = pd.Series([1.0, np.nan, np.nan, 4.0] + [np.nan] * 6 + [11.0])
        df = pd.DataFrame({"v": s})
        out, before, after = apply_ts_clean_action(df, "v", "ts_ffill",
                                                  {"run_limit": 4})
        assert before["n_missing"] == 8
        assert after["n_filled"] == 2 and after["n_left_nan"] == 6
        assert list(out["v"][:4]) == [1.0, 1.0, 1.0, 4.0]
        assert out["v"][4:10].isna().all()
        assert list(out["v__was_imputed"]) == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

    def test_interpolation_is_time_weighted_not_positional(self):
        # Points at t=0 (v=0) and t=60 min (v=60); the missing t=15 must get 15
        # (time-weighted), NOT 30 (positional midpoint).
        df = pd.DataFrame({
            "t": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:15",
                                 "2024-01-01 01:00"]),
            "v": [0.0, np.nan, 60.0],
        })
        out, _, after = apply_ts_clean_action(
            df, "v", "ts_interpolate_time",
            {"run_limit": 4, "time_column": "t"})
        assert float(out["v"].iloc[1]) == pytest.approx(15.0)
        assert after["n_filled"] == 1

    def test_interpolation_leaves_leading_trailing(self):
        df = pd.DataFrame({
            "t": pd.date_range("2024-01-01", periods=5, freq="15min"),
            "v": [np.nan, 2.0, np.nan, 4.0, np.nan],
        })
        out, _, after = apply_ts_clean_action(
            df, "v", "ts_interpolate_time", {"run_limit": 4, "time_column": "t"})
        assert pd.isna(out["v"].iloc[0]) and pd.isna(out["v"].iloc[4])
        assert float(out["v"].iloc[2]) == pytest.approx(3.0)
        assert after["n_filled"] == 1

    def test_interpolation_fallback_disclosed_on_duplicate_times(self):
        df = pd.DataFrame({
            "t": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"]),
            "v": [1.0, np.nan, 3.0],
        })
        _out, _, after = apply_ts_clean_action(
            df, "v", "ts_interpolate_time", {"run_limit": 4, "time_column": "t"})
        assert "positionally" in after.get("note", "")

    def test_flag_missing_leaves_values(self):
        df = pd.DataFrame({"v": [1.0, np.nan, 3.0]})
        out, _, after = apply_ts_clean_action(df, "v", "ts_flag_missing", {})
        assert pd.isna(out["v"].iloc[1])
        assert list(out["v__was_missing"]) == [0, 1, 0]
        assert after["n_filled"] == 0

    def test_flag_columns_accumulate(self):
        df = pd.DataFrame({"v": [np.nan, 2.0, np.nan]})
        out, _, _ = apply_ts_clean_action(df, "v", "ts_ffill", {"run_limit": 1})
        out, _, _ = apply_ts_clean_action(out, "v", "ts_ffill", {"run_limit": 1})
        assert list(out["v__was_imputed"]) == [0, 0, 1]   # leading NaN unfillable


# ── outliers ─────────────────────────────────────────────────────────────────
class TestHampel:
    def test_planted_spikes_flagged_smooth_signal_not(self):
        n = 384
        x = (200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
             + np.random.default_rng(3).normal(0, 3, n))
        clean_flags, _, _ = hampel_flags(pd.Series(x.copy()), 25)
        x[100], x[250] = 900.0, -400.0
        mask, med, score = hampel_flags(pd.Series(x), 25)
        assert bool(mask[100]) and bool(mask[250])
        # A statistically honest detector barely flags the clean signal.
        assert int(clean_flags.sum()) <= 2

    def test_replace_action_uses_local_median_and_flags(self):
        n = 200
        x = np.linspace(0, 100, n) + np.random.default_rng(4).normal(0, 1, n)
        x[50] = 500.0
        df = pd.DataFrame({"v": x})
        out, _, after = apply_ts_clean_action(df, "v", "ts_hampel_replace",
                                              {"window": 25})
        assert after["n_replaced"] >= 1
        assert abs(float(out["v"].iloc[50]) - 26.0) < 5   # near local level
        assert out["v__was_replaced"].iloc[50] == 1
        assert len(out) == n                               # nothing dropped

    def test_window_from_frequency(self):
        assert hampel_window(900) == 25       # 15-min: floor dominates
        assert hampel_window(60) == 97        # 1-min: 120 capped to 97
        assert hampel_window(None) == 25      # irregular: fallback


class TestStuck:
    def test_threshold_scales_with_natural_repeats(self):
        cont = pd.Series(np.random.default_rng(5).normal(0, 1, 500))
        assert stuck_threshold(cont) == 5     # continuous: median run 1
        chunky = pd.Series(np.repeat(np.arange(50), 4).astype(float))
        assert stuck_threshold(chunky) == 20  # median natural run 4 -> 5x4

    def test_report_separates_mode_runs(self):
        v = np.random.default_rng(6).normal(50, 5, 300)
        v[:150] = 0.0                          # dominant "night zero" state
        v[200:215] = 42.0                      # frozen at a non-mode value
        rep = stuck_report(pd.Series(v))
        assert rep["mode_value"] == 0.0 and rep["mode_share"] >= 0.15
        vals = {e["value"]: e for e in rep["values"]}
        assert vals[0.0]["is_mode"] is True
        assert vals[42.0]["is_mode"] is False and vals[42.0]["longest_run"] == 15

    def test_mask_action_excludes_value(self):
        v = [0.0] * 10 + [5.0] * 8 + [1.0, 2.0]
        df = pd.DataFrame({"v": [float(x) for x in v]})
        out, _, after = apply_ts_clean_action(
            df, "v", "ts_mask_stuck", {"min_run": 5, "exclude_value": 0.0})
        assert out["v"][:10].notna().all()      # excluded value untouched
        assert out["v"][10:18].isna().all()     # frozen run masked
        assert after["n_masked"] == 8


# ── service + routes ─────────────────────────────────────────────────────────
class TestStages:
    def test_missing_requires_time_index_first(self):
        jid = upload_ts(plant_frame(), run_stage0=False)
        r = client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        assert r.status_code == 422 and "Time Index" in r.json()["detail"]

    def test_missing_requires_stage0_executed_not_just_run(self):
        jid = upload_ts(plant_frame(), run_stage0=False)
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")  # no execute
        r = client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        assert r.status_code == 422 and "EXECUTE" in r.json()["detail"]

    def test_missing_cards_cite_gap_structure(self):
        jid = upload_ts(plant_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        cards = r.json()["cards"]
        mv = next(c for c in cards if c["column_name"] == "power_kw")
        assert mv["recommendation"] in ("ts_ffill", "ts_interpolate_time")
        assert "27 cells" in mv["finding"]
        assert "longest 20 step(s)" in mv["finding"]
        labels = {a["label"] for a in mv["alternatives"] if a.get("disabled")}
        assert any("KNN" in l for l in labels)
        assert any("MICE" in l for l in labels)
        demoted = next(a for a in mv["alternatives"]
                       if a["action"] == "impute_median")
        assert not demoted.get("disabled") and "local level" in demoted["why"]

    def test_missing_execution_fills_short_flags_leaves_long(self):
        jid = upload_ts(plant_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        r = approve_and_execute(jid, "missing_values")
        after = next(t for t in r.json()["transformations"]
                     if t["column"] == "power_kw")["after"]
        assert after["n_filled"] == 7 and after["n_left_nan"] == 20
        out = active_frame(jid)
        assert int(out["power_kw__was_imputed"].sum()) == 7
        assert int(out["power_kw"].isna().sum()) == 20

    def test_outlier_cards_and_execution(self):
        jid = upload_ts(plant_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        approve_and_execute(jid, "missing_values")
        r = client.post(f"/api/v1/datasets/{jid}/stages/outliers")
        cards = r.json()["cards"]
        recs = {c["recommendation"] for c in cards}
        assert "ts_hampel_replace" in recs and "ts_mask_stuck" in recs
        assert all(c["confidence"] <= 0.88 for c in cards
                   if c["recommendation"] != "none")
        assert all(c["status"] == "pending" for c in cards)
        hample = next(c for c in cards if c["recommendation"] == "ts_hampel_replace")
        assert "900.0" in hample["finding"]
        sup = [a for a in hample["alternatives"] if a.get("disabled")]
        assert any("not offered" in a["label"] for a in sup)

        approve_and_execute(jid, "outliers")
        out = active_frame(jid)
        assert float(out["power_kw"].max()) < 900.0
        assert float(out["power_kw"].min()) > -400.0
        assert int(out["power_kw__was_masked"].sum()) == 13
        assert len(out) == 384                    # no rows dropped

    def test_mode_dominant_stuck_is_review_not_repair(self):
        n = 384
        rng = pd.date_range("2024-03-01", periods=n, freq="15min")
        solar = np.abs(np.sin(np.arange(n) * 2 * np.pi / 96)) * 100
        solar[solar < 30] = 0.0                   # long legitimate night runs
        solar += np.where(solar > 0, np.random.default_rng(2).normal(0, 1, n), 0)
        df = pd.DataFrame({"ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
                           "gen_kw": solar})
        jid = upload_ts(df)
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        r = client.post(f"/api/v1/datasets/{jid}/stages/outliers")
        stuck = [c for c in r.json()["cards"] if "identical" in (c["finding"] or "")]
        assert stuck, "night-zero runs should surface a card"
        assert stuck[0]["recommendation"] == "none"
        assert "legitimate state" in stuck[0]["recommendation_label"]

    def test_tabular_jobs_unchanged(self):
        df = plant_frame().drop(columns=["ts"])
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid}/profile")
        cards = client.post(f"/api/v1/datasets/{jid}/stages/missing_values").json()["cards"]
        assert cards and not any(c["recommendation"].startswith("ts_") for c in cards)

    def test_correlation_diff_evidence_lowers_trend_pairs(self):
        n = 384
        rng = pd.date_range("2024-03-01", periods=n, freq="15min")
        df = pd.DataFrame({
            "ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
            "a": np.linspace(0, 100, n) + np.random.default_rng(1).normal(0, 1, n),
            "b": np.linspace(50, 250, n) + np.random.default_rng(2).normal(0, 1, n),
        })
        jid = upload_ts(df)
        r = client.post(f"/api/v1/datasets/{jid}/stages/correlation")
        pair = next(c for c in r.json()["cards"] if "Differenced" in (c["finding"] or ""))
        assert "shared trend" in pair["finding"]
        assert pair["confidence"] < 0.6

    def test_correlation_tabular_pairs_have_no_diff_claim(self):
        n = 300
        base = np.random.default_rng(3).normal(0, 1, n)
        df = pd.DataFrame({"a": base, "b": base * 2 + 0.01 * np.random.default_rng(4).normal(0, 1, n)})
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        jid = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid}/profile")
        cards = client.post(f"/api/v1/datasets/{jid}/stages/correlation").json()["cards"]
        pair = next(c for c in cards if "correlated" in (c["finding"] or ""))
        assert "Differenced" not in pair["finding"]


# ── type-inference fix exposed by this stage ─────────────────────────────────
class TestIdentifierFix:
    def test_noisy_float_is_continuous_not_identifier(self):
        from app.preprocessing.type_inference import infer_column_type as infer_semantic_type
        s = pd.Series(np.linspace(0, 100, 300) + np.random.default_rng(5).normal(0, 1, 300))
        assert infer_semantic_type(s)["semantic_type"] == "numeric_continuous"

    def test_integer_id_still_identifier(self):
        from app.preprocessing.type_inference import infer_column_type as infer_semantic_type
        s = pd.Series(np.arange(1000, 1300))
        assert infer_semantic_type(s)["semantic_type"] == "identifier"


# ── export fidelity ──────────────────────────────────────────────────────────
class TestExportFidelity:
    def test_pipeline_script_reproduces_ts_cleaning(self, tmp_path):
        jid = upload_ts(plant_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        approve_and_execute(jid, "missing_values")
        client.post(f"/api/v1/datasets/{jid}/stages/outliers")
        approve_and_execute(jid, "outliers")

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
        out = plant_frame()
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)

        assert list(out.columns) == list(engine_df.columns)
        for col in ("power_kw", "power_kw__was_imputed",
                    "power_kw__was_replaced", "power_kw__was_masked"):
            pd.testing.assert_series_equal(
                out[col].astype(float).reset_index(drop=True),
                engine_df[col].astype(float).reset_index(drop=True),
                check_dtype=False, check_names=False)


# ── notebook ─────────────────────────────────────────────────────────────────
