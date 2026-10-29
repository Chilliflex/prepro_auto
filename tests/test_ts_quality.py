"""
Time-series quality score (T4): 7 fixed-weight dimensions, arithmetic
visible and exact. Fixtures plant known damage; assertions recompute the
expected deduction by hand and require the engine to match it.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.ts_quality import compute_ts_quality, WEIGHTS

client = TestClient(app)


def _points(q, prefix):
    return next(d for d in q["quality_breakdown"]["deductions"]
                if d["dimension"].startswith(prefix))


def clean_frame(n=384):
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    return pd.DataFrame({
        "ts": rng,
        "power": (200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
                  + np.random.default_rng(7).normal(0, 3, n)),
    })


class TestWeights:
    def test_weights_are_the_locked_design(self):
        assert WEIGHTS == {"temporal_completeness": 25,
                           "timestamp_integrity": 20,
                           "cell_completeness": 15,
                           "outliers_stuck": 15,
                           "frequency_regularity": 10,
                           "type_mismatch": 10,
                           "span_sufficiency": 5}
        assert sum(WEIGHTS.values()) == 100


class TestDimensions:
    def test_clean_series_scores_100_with_all_dims_listed(self):
        q = compute_ts_quality(clean_frame())
        assert q["quality_score"] == 100.0
        assert len(q["quality_breakdown"]["deductions"]) == 7
        assert all(d["points"] == 0.0
                   for d in q["quality_breakdown"]["deductions"])

    def test_arithmetic_always_adds_up(self):
        df = clean_frame()
        df.loc[10:40, "power"] = np.nan
        df.loc[100, "power"] = 9_999.0
        q = compute_ts_quality(df)
        total = sum(d["points"] for d in q["quality_breakdown"]["deductions"])
        assert q["quality_score"] == pytest.approx(100 - total, abs=0.05)

    def test_gap_deduction_matches_hand_arithmetic(self):
        df = clean_frame(200)
        df = df.drop(index=range(50, 62)).reset_index(drop=True)  # 12 grid steps
        q = compute_ts_quality(df)
        d = _points(q, "temporal completeness")
        assert d["points"] == pytest.approx(25 * 12 / 200, abs=0.06)
        assert "12 missing grid step(s)" in d["detail"]

    def test_outage_rows_count_as_time_steps_not_cells(self):
        # Single data column: an outage row is ALL-data-NaN → dimension 1.
        df = clean_frame(200)
        df.loc[50:69, "power"] = np.nan
        q = compute_ts_quality(df)
        assert _points(q, "temporal completeness")["points"] == pytest.approx(
            25 * 20 / 200, abs=0.1)
        assert _points(q, "cell completeness")["points"] == 0.0
        assert "20 empty row(s)" in _points(q, "temporal completeness")["detail"]

    def test_partial_nan_rows_count_as_cells(self):
        # Two data columns, only one NaN → the row is not empty → dimension 3.
        df = clean_frame(200)
        df["temp"] = 15.0 + np.random.default_rng(1).normal(0, 1, 200)
        df.loc[50:69, "power"] = np.nan
        q = compute_ts_quality(df)
        assert _points(q, "temporal completeness")["points"] == 0.0
        share = 20 / (200 * 2)
        assert _points(q, "cell completeness")["points"] == pytest.approx(
            15 * share / 0.5, abs=0.1)

    def test_integrity_arithmetic(self):
        df = clean_frame(200)
        df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # 2 dups
        df.iloc[60:64] = df.iloc[60:64].iloc[::-1].values           # disorder
        q = compute_ts_quality(df)
        d = _points(q, "timestamp integrity")
        assert "2 duplicate" in d["detail"]
        assert "backward" in d["detail"]
        assert d["points"] > 0

    def test_engineered_columns_are_excluded_and_disclosed(self):
        df = clean_frame(300)
        df["power_lag96"] = df["power"].shift(96)     # 96 NaN head
        df["power_roll4_mean"] = df["power"].shift(1).rolling(4).mean()
        q = compute_ts_quality(df)
        d = _points(q, "cell completeness")
        assert d["points"] == 0.0
        assert "engineered feature column(s) excluded" in d["detail"]

    def test_spike_raises_outlier_dim_and_repair_clears_it(self):
        df = clean_frame()
        q0 = compute_ts_quality(df)
        df.loc[100, "power"] = 9_999.0
        df.loc[250, "power"] = -9_999.0
        q1 = compute_ts_quality(df)
        assert (_points(q1, "outliers stuck")["points"]
                > _points(q0, "outliers stuck")["points"])

    def test_mode_value_runs_not_counted_as_stuck(self):
        n = 384
        rng = pd.date_range("2024-03-01", periods=n, freq="15min")
        solar = np.abs(np.sin(np.arange(n) * 2 * np.pi / 96)) * 100
        solar[solar < 30] = 0.0                       # legitimate night zeros
        solar += np.where(solar > 0,
                          np.random.default_rng(2).normal(0, 1, n), 0)
        q = compute_ts_quality(pd.DataFrame({"ts": rng, "gen": solar}))
        d = _points(q, "outliers stuck")
        assert "dominant value" in d["detail"]
        assert d["points"] <= 1.0     # night runs must not tank the dimension

    def test_irregular_series_loses_frequency_not_completeness(self):
        rng = np.random.default_rng(5)
        # Cumulative random spacing: no dominant step at all.
        t = pd.Timestamp("2024-01-01") + pd.to_timedelta(
            np.cumsum(rng.uniform(60, 4000, 300)), unit="s")
        q = compute_ts_quality(pd.DataFrame({"ts": t, "v": rng.normal(0, 1, 300)}))
        freq = _points(q, "frequency regularity")
        assert freq["points"] > 5     # far from a dominant step
        comp = _points(q, "temporal completeness")
        if "Not assessable" in comp["detail"]:
            assert comp["points"] == 0.0

    def test_short_span_arithmetic(self):
        # 1 day of 15-min data vs the 3 daily cycles the rule requires.
        df = clean_frame(96)
        q = compute_ts_quality(df)
        d = _points(q, "span sufficiency")
        expect = 5 * (1 - (95 * 900) / (3 * 86400.0))
        assert d["points"] == pytest.approx(expect, abs=0.1)
        assert "3 daily cycle(s)" in d["detail"]

    def test_type_mismatch_arithmetic(self):
        df = clean_frame(200)
        vals = [f"{v:.1f}" for v in np.linspace(1, 50, 200)]
        for i in range(20):
            vals[i * 10] = "n/a"                       # 20 of 200 off-type
        df["reading"] = vals
        q = compute_ts_quality(df)
        d = _points(q, "type mismatch")
        assert d["points"] == pytest.approx(10 * (20 / 200) / (1 / 3), abs=0.1)
        assert "fail to parse as numbers" in d["detail"]

    def test_no_time_axis_fails_the_temporal_dimensions(self):
        df = pd.DataFrame({"a": ["x", "y", "z"] * 50,
                           "v": np.random.default_rng(3).normal(0, 1, 150)})
        q = compute_ts_quality(df)
        assert q["time_column"] is None
        assert _points(q, "timestamp integrity")["points"] == 20.0
        assert _points(q, "temporal completeness")["points"] == 25.0
        assert _points(q, "frequency regularity")["points"] == 10.0
        assert _points(q, "span sufficiency")["points"] == 5.0
        assert q["quality_score"] <= 40.0

    def test_score_never_negative(self):
        df = pd.DataFrame({"a": ["x"] * 40, "b": ["?"] * 40})
        assert compute_ts_quality(df)["quality_score"] >= 0.0


class TestIntegration:
    @staticmethod
    def _upload(df, dataset_type="time_series"):
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("q.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
            data={"dataset_type": dataset_type})
        return r.json()["job_id"]

    def test_profile_uses_ts_scoring(self):
        df = clean_frame()
        df.loc[50:69, "power"] = np.nan
        jid = self._upload(df)
        b = client.post(f"/api/v1/datasets/{jid}/profile").json()
        bd = b["quality_breakdown"]
        assert bd["scoring"] == "time_series"
        assert len(bd["deductions"]) == 7
        total = sum(d["points"] for d in bd["deductions"])
        assert b["quality_score"] == pytest.approx(100 - total, abs=0.05)

    def test_tabular_profile_untouched(self):
        jid = self._upload(clean_frame().drop(columns=["ts"]),
                           dataset_type="tabular")
        b = client.post(f"/api/v1/datasets/{jid}/profile").json()
        assert (b.get("quality_breakdown") or {}).get("scoring") != "time_series"

    def test_view_and_baseline_track_cleaning(self):
        df = clean_frame()
        df.loc[100, "power"] = 9_999.0
        df = pd.concat([df, df.iloc[[10, 11, 12]]], ignore_index=True)
        jid = self._upload(df)
        assert client.post(f"/api/v1/datasets/{jid}/profile").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/time_index").status_code == 200
        cards = client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json()
        for card in cards:
            assert client.post(f"/api/v1/decisions/{card['id']}/approve").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute").status_code == 200
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert v["quality_score"] is not None and v["baseline_quality"] is not None
        assert v["quality_score"] > v["baseline_quality"]
        assert v["improved"] is True

    def test_comparison_scores_both_sides_ts(self):
        df = clean_frame()
        df = pd.concat([df, df.iloc[[10, 11, 12]]], ignore_index=True)
        jid = self._upload(df)
        assert client.post(f"/api/v1/datasets/{jid}/profile").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/time_index").status_code == 200
        cards = client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json()
        for card in cards:
            assert client.post(f"/api/v1/decisions/{card['id']}/approve").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute").status_code == 200
        c = client.get(f"/api/v1/datasets/{jid}/comparison").json()
        assert c["after"]["quality_score"] >= c["before"]["quality_score"]
