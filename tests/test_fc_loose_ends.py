"""
Forecasting steps 1-3, the parts added after the first pass:

  * season check       a change must not lose in a season the folds miss
  * hold-out read      sealed until a person reads it; the first read is the
                       result, later reads are information only
  * lead structure     one model for every period of a run, as a tested choice
  * cleaning           the forecast target is flagged, never filled or
                       replaced: the older repair cards step aside for it and
                       the forecasting stages refuse an edited target
  * export             the pipeline script rebuilds the flag columns
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import backtest as BT
from app.forecasting import compare as CP
from app.forecasting import folds as FD
from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from app.main import app
from tests import fc_helpers as H
from tests.test_ts_cleaning import active_frame

client = TestClient(app)
D = H.description()


@pytest.fixture(scope="module")
def readings():
    df = H.with_defects(H.series(days=230))
    return QL.clean_series(df["ts"], df["power"], D, H.RULES)


@pytest.fixture(scope="module")
def plan(readings):
    p = FD.propose(readings, D)
    return FD.with_season(p, FD.propose_season(readings, D, p))


@pytest.fixture(scope="module")
def frames(readings, plan):
    return BT.Frames(FD.before_holdout(RT.training_table(readings, D), plan), D, plan)


# ── season check (engine) ────────────────────────────────────────────────────
class TestSeasonCheck:
    def test_proposal_is_whole_months_before_the_folds(self, readings):
        p = FD.propose(readings, D)
        s = FD.propose_season(readings, D, p)
        a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
        assert a.day == 1 and b.day == 1 and a < b
        assert b + pd.Timedelta(days=FD.SEASON_BUFFER_DAYS) <= pd.Timestamp(p["edges"][0])
        assert s["usable_share"] >= FD.MIN_SEASON_USABLE and s["training_periods_left"] > 0

    def test_no_season_when_history_has_no_whole_month(self):
        df = H.series(days=75)
        q = QL.clean_series(df["ts"], df["power"], D, H.RULES)
        p = FD.propose(q, D)                                     # 14-day windows
        assert FD.propose_season(q, D, p) is None

    def test_training_never_touches_the_season_or_its_buffers(self, frames, plan):
        (tr, te), w = frames.seasons[0], plan["season_checks"][0]
        a, b = pd.Timestamp(w["start"]), pd.Timestamp(w["end"])
        buf = pd.Timedelta(days=FD.SEASON_BUFFER_DAYS)
        X = frames.X
        blocks_of_training_runs = X.index[tr]
        inside = (blocks_of_training_runs >= a - buf) & (blocks_of_training_runs < b + buf)
        assert not inside.any()
        assert X.index[te].min() >= a and X.index[te].max() < b
        assert not (tr & te).any()

    def test_season_window_must_precede_the_folds(self, plan):
        with pytest.raises(ValueError, match="before the first test window"):
            FD.with_season(plan, {"name": "x", "start": plan["edges"][1], "end": plan["edges"][2]})

    def test_a_change_that_loses_in_the_season_is_not_kept(self):
        t = pd.DataFrame({"a": {"F1": 10, "F2": 11, "F3": 12, "F4": 10, "MAE": 10.75},
                          "b": {"F1": 9.5, "F2": 10.4, "F3": 11.5, "F4": 9.6, "MAE": 10.25}}).T
        rng = np.random.default_rng(0)
        blocks = pd.date_range("2024-01-01", periods=120 * 24, freq="1h")
        fold = np.repeat(np.arange(4), 30 * 24)
        y = rng.normal(50, 10, len(blocks))
        inc = y + rng.normal(0, 5, len(blocks))
        preds = {"a": inc, "b": y + (inc - y) * 0.9}
        win = [{"name": "winter", "n": 500, "MAE": {"a": 8.0, "b": 7.9}}]
        lose = [{"name": "winter", "n": 500, "MAE": {"a": 8.0, "b": 8.4}}]
        assert CP.verdict(t, "a", "b", y, preds, blocks, fold, win)["keep"]
        v = CP.verdict(t, "a", "b", y, preds, blocks, fold, lose)
        assert v["rule"]["accepted"] and v["resampling"]["accepted"]      # wins on the folds ...
        assert not v["keep"] and not v["season"]["accepted"]              # ... and still is not kept
        assert CP.verdict(t, "a", "b", y, preds, blocks, fold, None)["keep"]   # no check = nothing to fail

    def test_scores_are_on_the_same_periods(self, frames):
        s = BT.season_scores({"persistence": {"baseline": "persistence"},
                              "model": {"target": "resid_persist", "lead": "delivered"}}, frames)
        assert len(s) == 1 and s[0]["n"] > 100
        assert s[0]["MAE"]["model"] < s[0]["MAE"]["persistence"]


# ── hold-out and lead structure (engine) ─────────────────────────────────────
class TestHoldoutEngine:
    def test_holdout_frames_test_only_the_holdout(self, readings, plan):
        hf = BT.holdout_frames(RT.training_table(readings, D), D, plan)
        a, b = pd.Timestamp(plan["holdout_start"]), pd.Timestamp(plan["holdout_end"])
        scored = hf.fold_id >= 0
        assert hf.X.index[scored].min() >= a and hf.X.index[scored].max() < b
        tr, _ = hf.split(0, False)
        assert (hf.X["issue"][tr] + D.horizon - D.period).max() < a       # the embargo holds here too

    def test_experiment_frames_never_contain_the_holdout(self, frames, plan):
        assert frames.X.index.max() < pd.Timestamp(plan["holdout_start"])

    def test_lead_all_trains_on_more_rows_and_is_scored_alike(self, frames):
        t, preds = BT.evaluate({"delivered": {"target": "resid_persist", "lead": "delivered"},
                                "all": {"target": "resid_persist", "lead": "all"}}, frames)
        assert t.loc["all", "n"] == t.loc["delivered", "n"]
        assert not np.array_equal(preds["all"], preds["delivered"], equal_nan=True)


# ── the stages through the API ───────────────────────────────────────────────
@pytest.fixture(scope="module")
def job():
    return H.through_quality(client, H.with_defects(H.series(days=230)))


def run_and_approve(jid, stage, **params):
    r = client.post(f"/api/v1/datasets/{jid}/stages/{stage}", params=params)
    assert r.status_code == 200, r.text
    H.approve_all(client, jid, stage)
    r2 = H.execute(client, jid, stage)
    assert r2.status_code == 200, r2.text
    return r.json()["cards"], r2.json()


class TestStages:
    def test_season_card_then_experiments_report_the_season(self, job):
        cards, res = run_and_approve(job, "fc_split")
        season = next(c for c in cards if c["recommendation"] == "fc_set_season")
        assert "No season check" in [a["label"] for a in season["alternatives"]]
        assert "not a forecast test" in season["business_impact"]
        checks = res["forecast"]["plan"]["season_checks"]
        assert len(checks) == 1 and checks[0]["end"] <= res["forecast"]["plan"]["edges"][0]

        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_target")
        assert r.status_code == 200, r.text
        for c in r.json()["cards"]:
            sn = c["params"]["numbers"]["season"]
            assert sn["checked"] == 1 and "Season check" in c["finding"]
            if c["recommendation"] == "fc_keep_change":
                assert sn["accepted"]
            ev = client.get(f"/api/v1/decisions/{c['id']}/evidence").json()
            assert ev["tables"]["season_check"][0]["name"] == checks[0]["name"]
        H.approve_all(client, job, "fc_exp_target")
        assert H.execute(client, job, "fc_exp_target").status_code == 200

    def test_lead_structure_is_a_tested_choice(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_lead")
        assert r.status_code == 200, r.text
        (card,) = r.json()["cards"]
        assert card["params"]["change"]["spec"]["lead"] == "all"
        assert card["recommendation"] in ("fc_keep_change", "fc_reject_change")
        H.approve_all(client, job, "fc_exp_lead")
        assert H.execute(client, job, "fc_exp_lead").status_code == 200

    def test_holdout_is_sealed_until_a_person_reads_it(self, job):
        assert H.state(client, job)["holdout"] is None
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_holdout", params={"auto_approve_threshold": 0.0})
        assert r.status_code == 200, r.text
        (card,) = r.json()["cards"]
        assert card["status"] == "pending"                     # never auto-approved
        assert "first read" in card["finding"] and "has not been loaded" in \
            client.get(f"/api/v1/decisions/{card['id']}/evidence").json()["sample_note"]
        # "not yet" leaves it sealed
        wait = next(a for a in card["alternatives"] if a["action"] == "fc_wait")
        client.post(f"/api/v1/decisions/{card['id']}/override", json={"action": wait["action"]})
        assert H.execute(client, job, "fc_holdout").status_code == 200
        assert H.state(client, job)["holdout"] is None

    def test_first_read_is_the_result_later_reads_are_information_only(self, job):
        _, res = run_and_approve(job, "fc_holdout")
        h = res["forecast"]["holdout"]
        assert h["reads"] == 1 and h["information_only"] is False
        rows = {r["name"]: r for r in h["first"]["table"]}
        plan = H.state(client, job)["plan"]
        hold = next(r for r in plan["summary"] if r["window"] == "hold-out")
        assert 0 < rows["model"]["n"] <= hold["usable"] and rows["model"]["n"] == rows["baseline"]["n"]
        assert rows["model"]["MAE"] < rows["baseline"]["MAE"]

        r = client.post(f"/api/v1/datasets/{job}/stages/fc_holdout")
        assert "information only" in r.json()["cards"][0]["finding"]
        H.approve_all(client, job, "fc_holdout")
        h2 = H.execute(client, job, "fc_holdout").json()["forecast"]["holdout"]
        assert h2["reads"] == 2 and h2["information_only"] is True
        assert h2["first"] == h["first"]                       # the first read is kept as the result
        events = [e for e in H.state(client, job)["log"] if e.get("event") == "hold-out read"]
        assert [e["information_only"] for e in events] == [False, True]

    def test_no_holdout_plan_has_no_holdout_stage(self):
        jid = H.through_quality(client, H.with_defects(H.series(days=230)))
        client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        for c in H.cards(client, jid, "fc_split"):
            if c["recommendation"] == "fc_set_plan":
                alt = next(a for a in c["alternatives"] if not a["params"]["plan"]["holdout"])
                client.post(f"/api/v1/decisions/{c['id']}/override",
                            json={"action": alt["action"], "params": alt["params"]})
            else:
                client.post(f"/api/v1/decisions/{c['id']}/skip")
        assert H.execute(client, jid, "fc_split").status_code == 200
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_holdout")
        assert r.status_code == 422 and "no hold-out" in r.json()["detail"]


# ── cleaning: flag, never edit ───────────────────────────────────────────────
def two_columns(days=60):
    df = H.with_defects(H.series(days=days))
    rng = np.random.default_rng(5)
    df["temp"] = 20 + rng.normal(0, 2, len(df)).cumsum() * 0.05
    df.loc[[50, 51, 400], "temp"] = np.nan                     # a covariate with short gaps
    df.loc[800, "temp"] = 400.0                                # and a spike
    return df


def described(df):
    jid = H.upload(client, df)
    assert H.describe(client, jid).status_code == 200
    H.approve_all(client, jid, "fc_describe")
    assert H.execute(client, jid, "fc_describe").status_code == 200
    return jid


class TestTargetIsNeverRepaired:
    def test_missing_values_stage_leaves_the_target_and_still_fills_covariates(self):
        jid = described(two_columns())
        r = client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        assert r.status_code == 200, r.text
        by_col = {c["column_name"]: c for c in r.json()["cards"]}
        t = by_col["power"]
        assert t["recommendation"] == "none" and t["status"] == "auto_approved"
        assert "Forecast · Quality flags" in t["recommendation_label"]
        assert [a["action"] for a in t["alternatives"]] == ["none"]     # no way to fill it here
        assert by_col["temp"]["recommendation"] in ("ts_interpolate_time", "ts_ffill")
        before = active_frame(jid)
        H.approve_all(client, jid, "missing_values")
        assert H.execute(client, jid, "missing_values").status_code == 200
        after = active_frame(jid)
        assert np.array_equal(after["power"].to_numpy(), before["power"].to_numpy(), equal_nan=True)
        assert "power__was_imputed" not in after.columns
        assert after["temp"].isna().sum() < before["temp"].isna().sum()

    def test_outlier_stage_leaves_the_target(self):
        jid = described(two_columns())
        r = client.post(f"/api/v1/datasets/{jid}/stages/outliers")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        mine = [c for c in cards if c["column_name"] == "power"]
        assert len(mine) == 1 and mine[0]["recommendation"] == "none"
        assert any(c["column_name"] == "temp" and c["recommendation"] == "ts_hampel_replace"
                   for c in cards)

    def test_flag_columns_are_not_offered_for_cleaning(self):
        jid = H.through_quality(client, two_columns())
        for stage in ("missing_values", "outliers"):
            r = client.post(f"/api/v1/datasets/{jid}/stages/{stage}")
            assert r.status_code == 200, r.text
            assert not [c for c in r.json()["cards"] if "__fc_" in (c["column_name"] or "")]

    def test_without_a_description_the_old_cards_are_unchanged(self):
        jid = H.upload(client, two_columns())
        r = client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        by_col = {c["column_name"]: c for c in r.json()["cards"]}
        assert by_col["power"]["recommendation"] != "none"      # not a forecasting job (yet)

    def test_a_target_filled_earlier_is_refused_with_the_way_out(self):
        df = two_columns()
        df.loc[[60, 61], "power"] = np.nan                      # a short gap the old card fills
        jid = H.upload(client, df)                              # fill first, describe later
        client.post(f"/api/v1/datasets/{jid}/stages/missing_values")
        H.approve_all(client, jid, "missing_values")
        assert H.execute(client, jid, "missing_values").status_code == 200
        assert H.describe(client, jid).status_code == 200
        H.approve_all(client, jid, "fc_describe")
        assert H.execute(client, jid, "fc_describe").status_code == 200
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
        assert r.status_code == 422
        msg = r.json()["detail"]
        assert "missing values were filled" in msg and "Undo" in msg
        # undoing the fill makes the target usable again
        assert client.post(f"/api/v1/datasets/{jid}/undo").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/fc_quality").status_code == 200

    def test_a_rescaled_target_is_refused(self):
        jid = H.through_quality(client, two_columns())
        r = client.post(f"/api/v1/datasets/{jid}/transform/expression",
                        json={"expression": "df['power'] * 2", "target_column": "power"})
        assert r.status_code == 200, r.text
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        assert r.status_code == 422, r.text
        detail = r.json()["detail"]             # named from the audit trail, or found by value
        assert ("expression" in detail or "differ from the uploaded file" in detail) and "Undo" in detail
        assert client.post(f"/api/v1/datasets/{jid}/undo").status_code == 200
        assert client.post(f"/api/v1/datasets/{jid}/stages/fc_split").status_code == 200


# ── export ───────────────────────────────────────────────────────────────────
class TestExport:
    def test_pipeline_script_rebuilds_the_flag_columns(self, tmp_path):
        raw = two_columns()
        jid = H.through_quality(client, raw)
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.export_service import export_pipeline_code
        db = SessionLocal()
        job = db.get(PipelineJob, jid)
        code, _, _ = export_pipeline_code(job, db)
        db.close()
        engine_df = active_frame(jid)
        text = code.decode("utf-8")
        assert "fc_set_units" in text and "no change to the data" in text

        script = tmp_path / "pipeline.py"
        script.write_bytes(code)
        ns: dict = {}
        exec(compile(text, str(script), "exec"), ns)
        out = raw.copy()
        out["ts"] = out["ts"].astype(str)                       # as a fresh CSV read would give
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)

        assert list(out.columns) == list(engine_df.columns)
        assert np.allclose(out["power"].astype(float), engine_df["power"].astype(float),
                           equal_nan=True)                      # the target itself is untouched
        fc = [c for c in engine_df.columns if "__fc_" in c]
        assert len(fc) == 9
        for c in fc:
            pd.testing.assert_series_equal(out[c].astype(float).reset_index(drop=True),
                                           engine_df[c].astype(float).reset_index(drop=True),
                                           check_names=False, check_dtype=False, obj=c)
