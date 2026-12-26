"""
Forecasting step 3: folds, baselines, the backtest, the keep rule, and the
experiment cards.

What must hold:
  * no training run reaches into a test window (time embargo >= horizon);
  * the hold-out is never loaded by an experiment;
  * every compared forecast is scored on the same periods;
  * the keep rule and the day resampling decide the recommendation, and a
    change that is pure noise is not recommended;
  * a person can keep a rejected change, and the log says so.
"""

import re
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

client = TestClient(app)
D = H.description()


@pytest.fixture(scope="module")
def readings():
    df = H.with_defects(H.series(days=230))
    return QL.clean_series(df["ts"], df["power"], D, H.RULES)


@pytest.fixture(scope="module")
def plan(readings):
    return FD.propose(readings, D)


@pytest.fixture(scope="module")
def frames(readings, plan):
    X = FD.before_holdout(RT.training_table(readings, D), plan)
    return BT.Frames(X, D, plan)


# ── folds ────────────────────────────────────────────────────────────────────
class TestFolds:
    def test_monthly_plan_with_holdout(self, plan):
        assert plan["unit"] == "month" and len(plan["edges"]) == 5
        assert plan["edges"][-1] == plan["holdout_start"]
        assert plan["embargo_seconds"] == D.horizon.total_seconds()
        names = [r["window"] for r in plan["summary"]]
        assert names[0].startswith("training") and names[-1] == "hold-out"

    def test_no_training_run_reaches_into_a_test_window(self, frames):
        X = frames.X
        for f, (train_end, a, b) in enumerate(frames.folds):
            tr, te = frames.split(f, False)
            last_block_of_training = (X["issue"][tr] + D.horizon - D.period).max()
            assert last_block_of_training < a                # the embargo
            assert X.index[te].min() >= a and X.index[te].max() < b
            assert not (tr & te).any()
            assert X["issue"][tr].max() < X["issue"][te].min()

    def test_inner_tuning_window_lies_inside_training(self, frames):
        for f, (train_end, a, b) in enumerate(frames.folds):
            tr_i, te_i = frames.split(f, True)
            tr, _ = frames.split(f, False)
            assert frames.X.index[te_i].max() < a            # never the test window
            assert not (tr_i & te_i).any()
            assert (tr_i <= tr).all()                        # a subset of the fold's training

    def test_embargo_is_never_shorter_than_the_horizon(self):
        assert FD.embargo(D, 60.0) == D.horizon
        assert FD.embargo(D, 10 * 86400.0) == pd.Timedelta(days=10)

    def test_holdout_is_not_loaded(self, readings, plan):
        X = FD.before_holdout(RT.training_table(readings, D), plan)
        assert X.index.max() < pd.Timestamp(plan["holdout_start"])
        bad = dict(plan, edges=plan["edges"][:-1] + ["2030-01-01T00:00:00"])
        with pytest.raises(ValueError, match="hold-out"):
            FD.folds(bad)

    def test_short_series_falls_back_then_refuses(self):
        df = H.series(days=75)
        q = QL.clean_series(df["ts"], df["power"], D, H.RULES)
        p = FD.propose(q, D)
        assert p["unit"] == "days" and len(p["edges"]) - 1 >= FD.MIN_FOLDS
        tiny = H.series(days=12)
        q = QL.clean_series(tiny["ts"], tiny["power"], D, H.RULES)
        with pytest.raises(ValueError, match="too short"):
            FD.propose(q, D)

    def test_there_is_no_random_split(self):
        assert not [n for n in dir(FD) if "random" in n.lower() or "shuffle" in n.lower()]


# ── keep rule and day resampling ─────────────────────────────────────────────
def table(inc, cand):
    rows = {"a": {f"F{i + 1}": v for i, v in enumerate(inc)},
            "b": {f"F{i + 1}": v for i, v in enumerate(cand)}}
    for r, vals in (("a", inc), ("b", cand)):
        rows[r]["MAE"] = float(np.mean(vals))
    return pd.DataFrame(rows).T


class TestKeepRule:
    def test_accepts_a_clear_consistent_gain(self):
        r = CP.decide(table([10, 11, 12, 10], [9.5, 10.4, 11.5, 9.6]), "a", "b")
        assert r["accepted"] and r["wins"] == 4

    def test_rejects_a_gain_below_one_percent(self):
        r = CP.decide(table([10, 11, 12, 10], [9.95, 10.95, 11.95, 9.95]), "a", "b")
        assert not r["accepted"] and r["checks"] == {"wins": True, "above_noise": True,
                                                     "min_gain": False}

    def test_rejects_a_gain_from_one_lucky_fold(self):
        r = CP.decide(table([10, 11, 12, 10], [10.2, 11.1, 9.0, 10.1]), "a", "b")
        assert not r["accepted"] and r["wins"] == 1

    def test_rejects_a_gain_inside_the_fold_noise(self):
        r = CP.decide(table([10, 11, 12, 10], [9.9, 10.9, 10.0, 10.3]), "a", "b")
        assert r["wins"] == 3 and not r["checks"]["above_noise"] and not r["accepted"]

    def test_day_resampling_separates_signal_from_noise(self):
        rng = np.random.default_rng(0)
        blocks = pd.date_range("2024-01-01", periods=120 * 24, freq="1h")
        fold = np.repeat(np.arange(4), 30 * 24)
        y = rng.normal(50, 10, len(blocks))
        inc = y + rng.normal(0, 5, len(blocks))
        better = y + (inc - y) * 0.9                          # 10 % smaller errors
        noise = y + rng.permutation(inc - y)                  # same error sizes, reshuffled
        good = CP.day_bootstrap(y, inc, better, blocks, fold, n_boot=2000)
        none = CP.day_bootstrap(y, inc, noise, blocks, fold, n_boot=2000)
        assert good["accepted"] and good["win_share"] > 0.99 and good["days"] == 120
        assert not none["accepted"]
        again = CP.day_bootstrap(y, inc, better, blocks, fold, n_boot=2000)
        assert again == good                                  # fixed seed


# ── backtest ─────────────────────────────────────────────────────────────────
class TestBacktest:
    def test_baselines_and_same_periods(self, frames):
        name, t = BT.best_baseline(frames)
        assert set(t.index) == set(BT.BASELINES)
        assert t["n"].nunique() == 1                          # scored on the same periods
        assert name == t["MAE"].astype(float).idxmin()

    def test_persistence_is_the_last_reading(self, frames):
        p = BT.predict({"baseline": "persistence"}, frames)
        m = frames.fold_id >= 0
        assert np.array_equal(p[m], frames.X["last_value"].to_numpy()[m], equal_nan=True)

    def test_climatology_is_fitted_on_training_only(self, frames):
        """Changing the TEST targets must not change the climatology forecast."""
        p = BT.predict({"baseline": "climatology"}, frames)
        X2 = frames.X.copy()
        test = frames.fold_id >= 0
        X2["target"] = np.where(test, X2["target"].to_numpy() + 1000.0, X2["target"].to_numpy())
        fr2 = BT.Frames(X2, D, frames.plan)
        f = 0                                                 # fold 1 trains on rows no fold tests
        m = frames.fold_id == f
        assert np.allclose(BT.predict({"baseline": "climatology"}, fr2)[m], p[m])

    def test_model_beats_persistence_and_is_out_of_sample(self, frames):
        t, preds = BT.evaluate({"persistence": {"baseline": "persistence"},
                                "model": {"target": "resid_persist", "lead": "delivered"}}, frames)
        assert t.loc["model", "MAE"] < 0.9 * t.loc["persistence", "MAE"]
        scored = frames.fold_id >= 0
        assert np.isfinite(preds["model"][scored]).all()
        assert np.isnan(preds["model"][~scored]).all()        # nothing outside the test windows
        lo, hi = D.bound_min, D.bound_max
        assert preds["model"][scored].min() >= lo and preds["model"][scored].max() <= hi

    def test_forecast_does_not_depend_on_later_folds(self, frames, readings, plan):
        """Fold 1's forecasts must be identical when every later period's target
        is changed: a model trained before its window cannot have seen them."""
        spec = {"target": "resid_persist", "lead": "delivered"}
        base = BT.predict(spec, frames)
        a = pd.Timestamp(plan["edges"][0])
        X2 = frames.X.copy()
        later = X2.index >= a           # a period appears in two runs: assign by position
        X2["target"] = np.where(later, X2["target"].to_numpy() * 0.3 + 40, X2["target"].to_numpy())
        p2 = BT.predict(spec, BT.Frames(X2, D, plan))
        m = frames.fold_id == 0
        assert np.array_equal(base[m], p2[m])

    def test_rerun_gives_the_same_forecasts(self, frames):
        spec = {"target": "direct", "lead": "delivered", "loss": "l1"}
        assert np.array_equal(BT.predict(spec, frames, {}), BT.predict(spec, frames, {}),
                              equal_nan=True)

    def test_forecast_table_has_one_row_per_scored_period(self, frames):
        _, preds = BT.evaluate({"persistence": {"baseline": "persistence"}}, frames)
        ft = BT.forecast_table(preds, frames)
        assert len(ft) == int((frames.fold_id >= 0).sum())
        assert ft["k"].between(D.delivered_from, D.delivered_to - 1).all()
        assert not ft.index.duplicated().any()                # one delivering run per period


# ── stages through the API ───────────────────────────────────────────────────
@pytest.fixture(scope="module")
def job():
    return H.through_quality(client, H.with_defects(H.series(days=230)))


class TestSplitStage:
    def test_order_is_enforced(self):
        jid = H.upload(client, H.series(days=40))
        assert client.post(f"/api/v1/datasets/{jid}/stages/fc_split").status_code == 422
        H.describe(client, jid)
        H.approve_all(client, jid, "fc_describe")
        H.execute(client, jid, "fc_describe")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        assert r.status_code == 422 and "Quality" in r.json()["detail"]

    def test_plan_card_and_execution(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_target")
        assert r.status_code == 422 and "Split plan" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_split")
        assert r.status_code == 200, r.text
        card, season = r.json()["cards"]
        assert season["recommendation"] == "fc_set_season" and season["status"] == "pending"
        assert card["status"] == "pending" and card["recommendation"] == "fc_set_plan"
        assert "random split is not offered" in card["business_impact"]
        labels = [a["label"] for a in card["alternatives"]]
        assert any("no hold-out" in l for l in labels) and not any("random" in l.lower() for l in labels)
        ev = client.get(f"/api/v1/decisions/{card['id']}/evidence").json()
        assert [r["index_label"] for r in ev["rows"]][-1] == "hold-out"
        H.approve_all(client, job, "fc_split")
        assert H.execute(client, job, "fc_split").status_code == 200
        p = H.state(client, job)["plan"]
        assert len(p["edges"]) == 5 and p["embargo_seconds"] == 12 * 3600


class TestExperimentStages:
    def test_target_step_recommends_by_the_rule(self, job):
        if not H.state(client, job).get("plan"):
            client.post(f"/api/v1/datasets/{job}/stages/fc_split")
            H.approve_all(client, job, "fc_split")
            H.execute(client, job, "fc_split")
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_target")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert len(cards) == 2
        keeps = [c for c in cards if c["recommendation"] == "fc_keep_change"]
        assert len(keeps) == 1                               # the best passing candidate only
        k = keeps[0]
        n = k["params"]["numbers"]
        assert n["passes_rule"] and n["mae_candidate"] < n["mae_incumbent"]
        assert abs(k["confidence"] - min(0.95, n["resampling"]["win_share"])) < 0.011
        assert "day redraws" in k["finding"] and "folds" in k["finding"]
        ev = client.get(f"/api/v1/decisions/{k['id']}/evidence").json()
        assert {"actual", "incumbent", "candidate"} <= set(ev["rows"][0]["values"])
        assert ev["tables"]["fold_table"][0]["name"] == "incumbent"
        s = H.state(client, job)
        assert s["baseline"] in BT.BASELINES and len(s["log"]) >= 2
        assert all(e["decision"] is None for e in s["log"] if e.get("step") == "target")

    def test_keeping_a_change_updates_the_model_and_the_log(self, job):
        H.approve_all(client, job, "fc_exp_target")
        r = H.execute(client, job, "fc_exp_target")
        assert r.status_code == 200, r.text
        s = H.state(client, job)
        assert s["spec"]["target"] in ("direct", "resid_persist")
        rows = {r["name"]: r for r in s["model_table"]}
        assert rows["model"]["MAE"] < rows["baseline"]["MAE"]
        assert rows["model"]["n"] == rows["baseline"]["n"]   # same periods
        done = [e for e in s["log"] if e.get("step") == "target"]
        assert all(e["decision"] for e in done)
        assert sum(e["decision"]["action"] == "fc_keep_change" for e in done) == 1

    def test_feature_step_keeps_what_earns_its_place(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_features")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert len(cards) == 8                               # every group except the lead
        for c in cards:
            n = c["params"]["numbers"]
            removing = c["recommendation"] == "fc_keep_change"
            # a group is only proposed for removal when it failed to prove itself, and
            # only while all removals together cost at most 1 % of the starting error
            allowed = (not n["passes_rule"] and n["season"]["accepted"] and
                       n["mae_candidate"] - n["mae_incumbent"] <= 0.01 * n["mae_incumbent"])
            rise = re.search(r"error would rise from ([\d.]+) to ([\d.]+)", c["finding"])
            if rise:                                         # the reason given must be true
                start, after = map(float, rise.groups())
                assert after >= 1.01 * start - 0.002         # printed with three decimals
            assert removing == (allowed and not rise)

    def test_a_person_can_keep_a_rejected_change_and_it_is_logged(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_settings")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        names = [c["params"]["change"]["name"] for c in cards]
        assert "bigger" in names and any(n.startswith("together_") for n in names)   # combinations too
        card = cards[names.index("bigger")]
        if card["recommendation"] == "fc_reject_change":
            keep = next(a for a in card["alternatives"] if a["action"] == "fc_keep_change")
            client.post(f"/api/v1/decisions/{card['id']}/override",
                        json={"action": keep["action"], "params": keep["params"]})
            against = True
        else:
            client.post(f"/api/v1/decisions/{card['id']}/approve")
            against = False
        for other in cards:                       # the candidates exclude each other: keep only this one
            if other["id"] != card["id"]:
                no = next(a for a in other["alternatives"] if a["action"] == "fc_reject_change")
                client.post(f"/api/v1/decisions/{other['id']}/override",
                            json={"action": no["action"], "params": no["params"]})
        r = H.execute(client, job, "fc_exp_settings")
        assert r.status_code == 200, r.text
        s = H.state(client, job)
        assert s["spec"]["params"]["num_leaves"] == 31
        entry = [e for e in s["log"] if e.get("step") == "settings" and e.get("name") == "bigger"][-1]
        assert entry["decision"]["against_the_rule"] is against

    def test_two_exclusive_changes_cannot_both_be_kept(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_loss")
        assert r.status_code == 200, r.text
        for c in r.json()["cards"]:
            keep = next(a for a in c["alternatives"] if a["action"] == "fc_keep_change")
            client.post(f"/api/v1/decisions/{c['id']}/override",
                        json={"action": keep["action"], "params": keep["params"]})
        r = H.execute(client, job, "fc_exp_loss")
        assert r.status_code == 422 and "exclude each other" in r.json()["detail"]

    def test_description_change_resets_later_stages(self, job):
        H.describe(client, job, delivery={**H.DELIVERY, "delivered_from": 4})
        H.approve_all(client, job, "fc_describe")
        assert H.execute(client, job, "fc_describe").status_code == 200
        s = H.state(client, job)
        assert s["description"]["delivered_from"] == 4
        assert s["plan"] is None and s["spec"] is None and not s["quality_executed"]
