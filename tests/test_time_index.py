"""
Time-index stage (T1): detection, analysis, repair actions, service cards,
routes, and export fidelity.

Fixture data is CONSTRUCTED with known defects (n gaps, n duplicates, a shuffled
slice), and every assertion checks the stage reports exactly those numbers —
nothing is asserted that the fixture didn't deliberately plant.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.time_index import (
    detect_time_columns, analyze_time_series, apply_ts_action, _freq_label,
)

client = TestClient(app)


# ── fixture builders ─────────────────────────────────────────────────────────
def messy_frame():
    """15-min series, 200 grid slots: 12 dropped (6 gap groups), 5 duplicate
    timestamps added (3 exact repeats + 2 conflicting), one slice reversed."""
    rng = pd.date_range("2024-03-01 00:00", periods=200, freq="15min")
    keep = np.ones(200, dtype=bool)
    keep[[50, 51, 52, 120, 121, 122, 123, 130, 140, 141, 160, 190]] = False
    ts = rng[keep]
    df = pd.DataFrame({
        "reading_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "power_kw": np.linspace(100, 500, len(ts)).round(2),
        "status": ["ok"] * len(ts),
    })
    dups = df.iloc[[10, 11, 12]].copy()                      # exact repeats
    conf = df.iloc[[20, 21]].copy()
    conf["power_kw"] = conf["power_kw"] + 999                # conflicting
    df = pd.concat([df, dups, conf], ignore_index=True)
    df.iloc[60:70] = df.iloc[60:70].iloc[::-1].values        # out of order
    return df


def upload(df, dataset_type="time_series"):
    csv = df.to_csv(index=False).encode()
    r = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("ts.csv", io.BytesIO(csv), "text/csv")},
        data={"dataset_type": dataset_type},
    )
    assert r.status_code == 201, r.text
    jid = r.json()["job_id"]
    assert client.post(f"/api/v1/datasets/{jid}/profile").status_code == 200
    return jid


# ── detection ────────────────────────────────────────────────────────────────
class TestDetection:
    def test_string_timestamp_detected_first(self):
        cands = detect_time_columns(messy_frame())
        assert cands and cands[0]["column"] == "reading_time"
        assert cands[0]["parse_rate"] == 1.0
        assert cands[0]["kind"] == "string"

    def test_datetime_dtype_detected(self):
        df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=50, freq="h"),
                           "v": range(50)})
        cands = detect_time_columns(df)
        assert cands[0]["column"] == "t" and cands[0]["kind"] == "datetime"

    def test_epoch_seconds_detected_with_unit(self):
        epochs = 1_700_000_000 + np.arange(100) * 900
        df = pd.DataFrame({"ts": epochs, "v": range(100)})
        cands = detect_time_columns(df)
        assert cands[0]["column"] == "ts"
        assert cands[0]["epoch_unit"] == "s"

    def test_epoch_millis_detected(self):
        epochs = 1_700_000_000_000 + np.arange(100) * 900_000
        df = pd.DataFrame({"ts": epochs})
        assert detect_time_columns(df)[0]["epoch_unit"] == "ms"

    def test_small_ints_not_epoch(self):
        df = pd.DataFrame({"id": range(1000), "v": np.arange(1000) * 1.5})
        assert detect_time_columns(df) == []

    def test_bare_year_strings_excluded(self):
        df = pd.DataFrame({"year": [str(y) for y in range(1990, 2040)]})
        assert detect_time_columns(df) == []

    def test_unparseable_text_excluded(self):
        df = pd.DataFrame({"name": ["alpha", "beta", "gamma"] * 20})
        assert detect_time_columns(df) == []

    def test_evidence_fields_present(self):
        c = detect_time_columns(messy_frame())[0]
        for k in ("parse_rate", "monotonic_frac", "uniqueness", "score",
                  "name_hint", "kind"):
            assert k in c

    def test_name_hint_matches_time_names(self):
        c = detect_time_columns(messy_frame())[0]
        assert c["name_hint"] is True     # "reading_time"


# ── analysis ─────────────────────────────────────────────────────────────────
class TestAnalysis:
    def test_counts_match_planted_defects(self):
        a = analyze_time_series(messy_frame(), "reading_time")
        assert a["n_rows"] == 193          # 188 kept + 3 + 2 dup rows
        assert a["n_duplicate_rows"] == 5
        assert a["n_identical_groups"] == 3
        assert a["n_conflicting_groups"] == 2
        assert a["n_backward"] > 0         # reversed slice
        assert a["n_unparseable"] == 0

    def test_frequency_and_gaps(self):
        a = analyze_time_series(messy_frame(), "reading_time")
        assert a["freq_seconds"] == 900.0
        assert a["freq_label"] == "15 min"
        assert a["n_gaps"] == 6
        assert a["total_missing_steps"] == 12
        assert a["expected_rows"] == 200
        assert 0.9 < a["conformance"] < 1.0

    def test_gap_entries_cite_positions(self):
        a = analyze_time_series(messy_frame(), "reading_time")
        top = a["gaps"][0]                 # largest: 4 consecutive missing
        assert top["missing_steps"] == 4
        assert top["gap_seconds"] == 900.0 * 5
        assert not top["off_grid"]

    def test_clean_series_reports_no_defects(self):
        df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=96, freq="15min"),
                           "v": range(96)})
        a = analyze_time_series(df, "t")
        assert a["is_sorted"] and a["n_duplicate_rows"] == 0
        assert a["n_gaps"] == 0 and a["conformance"] == 1.0
        assert a["coverage"] == 1.0

    def test_unparseable_counted_not_hidden(self):
        df = messy_frame()
        df.loc[5, "reading_time"] = "not a date"
        a = analyze_time_series(df, "reading_time")
        assert a["n_unparseable"] == 1

    def test_too_few_timestamps_refused(self):
        df = pd.DataFrame({"t": ["2024-01-01", "bad", "worse"], "v": [1, 2, 3]})
        with pytest.raises(ValueError, match="too few"):
            analyze_time_series(df, "t")

    def test_freq_labels(self):
        assert _freq_label(900) == "15 min"
        assert _freq_label(3600) == "1 h"
        assert _freq_label(86400) == "1 d"
        assert _freq_label(90) == "1.5 min"


# ── apply actions ────────────────────────────────────────────────────────────
class TestApply:
    def test_parse_then_sort_then_dedupe_then_grid(self):
        df = messy_frame()
        df, _, after = apply_ts_action(df, "reading_time", "ts_set_time_column", {})
        assert str(df["reading_time"].dtype).startswith("datetime64")
        assert after["n_unparseable_to_nat"] == 0

        df, before, _ = apply_ts_action(df, "reading_time", "ts_sort_by_time", {})
        assert before["n_backward_steps"] > 0
        assert df["reading_time"].is_monotonic_increasing

        df, before, after = apply_ts_action(df, "reading_time",
                                            "ts_dedupe_timestamps", {"keep": "last"})
        assert before["duplicate_timestamps"] == 5 and after["removed"] == 5

        df, _, after = apply_ts_action(df, "reading_time", "ts_reindex_to_grid",
                                       {"freq_seconds": 900.0})
        assert after["inserted_rows"] == 12
        assert len(df) == 200
        assert int(df["power_kw"].isna().sum()) == 12

    def test_dedupe_mean_averages_conflicts(self):
        df = pd.DataFrame({
            "t": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:00",
                                 "2024-01-01 00:15"]),
            "v": [10.0, 30.0, 5.0],
            "s": ["a", "b", "c"],
        })
        out, _, after = apply_ts_action(df, "t", "ts_dedupe_timestamps",
                                        {"keep": "mean"})
        assert len(out) == 2
        assert float(out.loc[out["t"] == "2024-01-01 00:00", "v"].iloc[0]) == 20.0
        assert out.loc[out["t"] == "2024-01-01 00:00", "s"].iloc[0] == "a"

    def test_dedupe_never_merges_nat_rows(self):
        df = pd.DataFrame({
            "t": pd.to_datetime(["2024-01-01", None, None, "2024-01-02"]),
            "v": [1, 2, 3, 4],
        })
        out, _, _ = apply_ts_action(df, "t", "ts_dedupe_timestamps", {"keep": "last"})
        assert len(out) == 4               # the two NaT rows are distinct events

    def test_sort_works_without_prior_parse(self):
        # User skipped the parse card: sorting uses a temporary parsed key and
        # leaves the column's dtype untouched.
        df = pd.DataFrame({"t": ["2024-01-02", "2024-01-01", "2024-01-03"],
                           "v": [2, 1, 3]})
        out, _, after = apply_ts_action(df, "t", "ts_sort_by_time", {})
        assert list(out["v"]) == [1, 2, 3]
        # dtype must remain a string type (object or pandas StringDtype),
        # NOT datetime — the user declined the parse.
        assert not str(out["t"].dtype).startswith("datetime64")
        assert "temporary parse" in after["note"]

    def test_reindex_keeps_off_grid_rows(self):
        t = list(pd.date_range("2024-01-01", periods=5, freq="15min"))
        t.insert(3, pd.Timestamp("2024-01-01 00:37:30"))     # off-grid
        df = pd.DataFrame({"t": t, "v": range(6)})
        out, _, after = apply_ts_action(df, "t", "ts_reindex_to_grid",
                                        {"freq_seconds": 900.0})
        assert after["off_grid_timestamps_kept"] == 1
        assert len(out) == 6               # 5 grid slots + 1 off-grid, no gaps

    def test_reindex_skips_with_reason_when_dups_remain(self):
        df = pd.DataFrame({
            "t": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            "v": [1, 2, 3],
        })
        out, _, after = apply_ts_action(df, "t", "ts_reindex_to_grid",
                                        {"freq_seconds": 86400.0})
        assert len(out) == 3 and "dedupe" in after["skipped_reason"]

    def test_epoch_parse(self):
        df = pd.DataFrame({"ts": 1_700_000_000 + np.arange(4) * 900})
        out, _, _ = apply_ts_action(df, "ts", "ts_set_time_column",
                                    {"epoch_unit": "s"})
        assert str(out["ts"].dtype).startswith("datetime64")
        assert out["ts"].iloc[1] - out["ts"].iloc[0] == pd.Timedelta(minutes=15)


# ── service + routes ─────────────────────────────────────────────────────────
class TestStageRoutes:
    def test_tabular_job_refused_with_reason(self):
        jid = upload(messy_frame(), dataset_type="tabular")
        r = client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        assert r.status_code == 422
        assert "time-series" in r.json()["detail"]

    def test_invalid_dataset_type_rejected_at_upload(self):
        csv = messy_frame().to_csv(index=False).encode()
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("x.csv", io.BytesIO(csv), "text/csv")},
                        data={"dataset_type": "banana"})
        assert r.status_code == 400 and "dataset_type" in r.json()["detail"]

    def test_cards_cite_planted_numbers(self):
        jid = upload(messy_frame())
        r = client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        assert r.status_code == 200, r.text
        cards = {c["recommendation"]: c for c in r.json()["cards"]}

        assert set(cards) == {"ts_set_time_column", "ts_sort_by_time",
                              "ts_dedupe_timestamps", "ts_reindex_to_grid"}
        assert "reading_time" in cards["ts_set_time_column"]["finding"]
        assert "5 extra row(s)" in cards["ts_dedupe_timestamps"]["finding"]
        assert "3 exact repeat(s)" in cards["ts_dedupe_timestamps"]["finding"]
        assert "15 min" in cards["ts_reindex_to_grid"]["finding"]
        assert "12 missing" in cards["ts_reindex_to_grid"]["finding"]
        # Dedupe edits real observations here (2 conflicting groups) — it must
        # NOT auto-approve.
        assert cards["ts_dedupe_timestamps"]["confidence"] < 0.90
        assert cards["ts_dedupe_timestamps"]["status"] == "pending"

    def test_dedupe_alternatives_carry_params(self):
        jid = upload(messy_frame())
        cards = client.post(f"/api/v1/datasets/{jid}/stages/time_index").json()["cards"]
        dedupe = next(c for c in cards if c["recommendation"] == "ts_dedupe_timestamps")
        keeps = {a["params"]["keep"] for a in dedupe["alternatives"]}
        assert keeps == {"last", "first", "mean"}

    def test_forced_time_column_must_qualify(self):
        jid = upload(messy_frame())
        r = client.post(
            f"/api/v1/datasets/{jid}/stages/time_index?time_column=status")
        assert r.status_code == 422
        assert "did not qualify" in r.json()["detail"]

    def test_no_time_column_found_is_explained(self):
        df = pd.DataFrame({"a": ["x", "y", "z"] * 30, "b": range(90)})
        jid = upload(df)
        r = client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        assert r.status_code == 422
        assert "No time column found" in r.json()["detail"]

    def test_execute_repairs_and_ts_meta(self):
        jid = upload(messy_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        r = client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")
        assert r.status_code == 200, r.text
        assert r.json()["applied"] == 4
        assert r.json()["row_count"] == 200

        detail = client.get(f"/api/v1/datasets/{jid}").json()
        tm = detail["ts_meta"]
        assert tm["time_column"] == "reading_time"
        assert tm["freq_label"] == "15 min"
        assert tm["total_missing_steps"] == 12

    def test_queue_lists_time_index_first(self):
        jid = upload(messy_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        q = client.get(f"/api/v1/datasets/{jid}/queue").json()
        assert [s["stage"] for s in q["stages"]][0] == "time_index"

    def test_correlation_stage_never_flags_time_column(self):
        """A time index is unique BY DESIGN — the correlation stage's id-like
        leak scan must not recommend dropping it."""
        jid = upload(messy_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")
        r = client.post(f"/api/v1/datasets/{jid}/stages/correlation")
        assert r.status_code == 200
        flagged = [c["column_name"] for c in r.json()["cards"]]
        assert "reading_time" not in flagged

    def test_override_with_params_flows_to_execution(self):
        jid = upload(messy_frame())
        cards = client.post(f"/api/v1/datasets/{jid}/stages/time_index").json()["cards"]
        dedupe = next(c for c in cards if c["recommendation"] == "ts_dedupe_timestamps")
        r = client.post(f"/api/v1/decisions/{dedupe['id']}/override",
                        json={"action": "ts_dedupe_timestamps",
                              "params": {"keep": "mean"},
                              "reason": "test"})
        assert r.status_code == 200
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        r = client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")
        tx = {t["action"]: t for t in r.json()["transformations"]}
        assert "averaged" in tx["ts_dedupe_timestamps"]["after"]["note"]


# ── notebook bridge ──────────────────────────────────────────────────────────
class TestNotebook:
    def test_register_dataframe_validates_type(self):
        from app.notebook import register_dataframe
        with pytest.raises(ValueError, match="dataset_type"):
            register_dataframe(messy_frame(), dataset_type="nope")




# ── export fidelity ──────────────────────────────────────────────────────────
class TestExportFidelity:
    def test_pipeline_script_reproduces_engine_output(self, tmp_path):
        """The exported pipeline.py's apply_step must produce the SAME frame as
        the engine did — differential test on the ts_ actions."""
        jid = upload(messy_frame())
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")

        # Engine result
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.versioning_service import load_active_dataframe
        db = SessionLocal()
        job = db.get(PipelineJob, jid)
        engine_df = load_active_dataframe(job, db)

        # Exported script result
        from app.services.export_service import export_pipeline_code
        code, _, _ = export_pipeline_code(job, db)
        db.close()
        script = tmp_path / "pipeline.py"
        script.write_bytes(code)
        ns: dict = {}
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"),
             ns)
        out = messy_frame()
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)

        assert list(out.columns) == list(engine_df.columns)
        assert len(out) == len(engine_df)
        pd.testing.assert_series_equal(
            pd.to_datetime(out["reading_time"]).reset_index(drop=True),
            pd.to_datetime(engine_df["reading_time"]).reset_index(drop=True),
            check_dtype=False,
        )
        pd.testing.assert_series_equal(
            out["power_kw"].astype(float).reset_index(drop=True),
            engine_df["power_kw"].astype(float).reset_index(drop=True),
            check_dtype=False,
        )
