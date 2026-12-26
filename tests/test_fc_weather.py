"""
Forecasting step 4: weather models (drivers) and the wind module.

What must hold:
  * a run is read only after its publication delay, in training exactly as live;
  * every run is downloaded once, cached, and a missing run is remembered;
  * only the Single Runs service is ever called (no stitched archive);
  * poisoning every run published after T leaves the inputs of the run at T
    unchanged, and a planted "no delay" leak is caught;
  * the power curve is fitted on a fold's training rows only;
  * a weather model is kept only when the fold test says it helps, and
    removals are tested one after another, not each against the full model.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import backtest as BT
from app.forecasting import drivers as DR
from app.forecasting import folds as FD
from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from app.forecasting.modules import wind
from app.main import app
from tests import fc_helpers as H
from tests import fc_weather as W

client = TestClient(app)
D = H.description(bound_max=W.CAPACITY)
RULES = [{"rule": "missing"}, {"rule": "bounds", "tolerance": 0.02}]


@pytest.fixture(scope="module")
def world():
    return W.WindWorld(days=120)


@pytest.fixture(scope="module")
def readings(world):
    df = world.frame()
    return QL.clean_series(df["ts"], df["power"], D, RULES)


@pytest.fixture()
def ds(world, monkeypatch, tmp_path):
    return W.driver_set(world, monkeypatch, tmp_path, D)


# ── the publication rule ─────────────────────────────────────────────────────
class TestPublication:
    @pytest.mark.parametrize("offset", [0.0, 5.5, -8.0])
    def test_newest_run_is_published_and_the_next_is_not(self, offset):
        for name, model in DR.CATALOG.items():
            for issue in pd.date_range("2026-10-01", periods=48, freq="1h"):
                run = DR.run_for_issue(model, issue, offset)
                assert DR.published_at(model, run, offset) <= issue, name
                nxt = run + pd.Timedelta(hours=model["every_h"])
                assert DR.published_at(model, nxt, offset) > issue, name

    def test_vectorised_matches_one_by_one(self):
        m = DR.CATALOG["ecmwf"]
        issues = pd.date_range("2026-10-01", periods=30, freq="2h")
        many = DR.run_for_issue(m, issues, 5.5, back=1)
        assert list(many) == [DR.run_for_issue(m, i, 5.5, back=1) for i in issues]

    def test_at_ten_the_newest_ecmwf_run_is_8_5_to_14_5_hours_old(self):
        m = DR.CATALOG["ecmwf"]
        ages = [(DR.to_utc(i, 5.5) - DR.run_for_issue(m, i, 5.5)).total_seconds() / 3600
                for i in pd.date_range("2026-10-01", periods=12, freq="2h")]
        assert min(ages) >= 8.0 and max(ages) < 14.5 + 1e-9

    def test_only_run_exact_services_exist(self):
        """Single runs, and day-old values whose run is fixed by their age. Never the
        stitched forecast or archive services."""
        src = inspect.getsource(DR)
        urls = [w for w in src.split('"') if w.startswith("https://")]
        assert urls == [DR.SINGLE_RUNS_URL, DR.PREVIOUS_RUNS_URL]
        assert "single-runs-api" in urls[0] and "previous-runs-api" in urls[1]


class TestDayOld:
    @pytest.mark.parametrize("horizon,delay,day", [(4, 8, 1), (15, 8, 1), (16, 8, 2), (40, 6, 2), (60, 8, 3)])
    def test_the_day_offset_covers_horizon_and_publication(self, horizon, delay, day):
        assert DR.previous_day_for(horizon, delay) == day

    def test_too_long_a_horizon_is_refused(self):
        with pytest.raises(ValueError, match="longer than day-old"):
            DR.previous_day_for(24 * 7, 8)

    def test_values_come_from_runs_published_before_every_forecast(self, world, monkeypatch, tmp_path):
        """Every day-old value a run reads equals the value of a single run that was
        published by the forecast time."""
        d = H.description()
        name, m = DR.day_old("ecmwf", d.horizon.total_seconds() / 3600)
        assert name == "ecmwf_day1" and m["day"] == 1
        ds = W.driver_set(world, monkeypatch, tmp_path, d, models=())
        ds.models[name] = m
        q = QL.quality_flags(QL.to_grid(world.frame()["ts"], world.frame()["power"], d), d, H.RULES)
        X = RT.training_table(q, d, start="2024-02-01", end="2024-02-04", drivers=ds)
        assert X[f"nwp_{name}_ws_hub"].notna().mean() > 0.95
        assert set(X[f"nwp_{name}_run_age_h"].dropna().unique()) == {24.0}
        row = X.dropna(subset=[f"nwp_{name}_ws_hub"]).iloc[-1]
        valid_utc = DR.to_utc(row.name, W.OFFSET)
        run = (valid_utc.ceil("1h") - pd.Timedelta(hours=24)).floor("6h")     # the hour after the period middle
        published = DR.to_local(run + pd.Timedelta(hours=m["delay_h"]), W.OFFSET)
        assert published <= row["issue"]

    def test_runs_are_read_monthly_and_cached(self, world, monkeypatch, tmp_path):
        d = H.description()
        name, m = DR.day_old("gfs", 4)
        ds = W.driver_set(world, monkeypatch, tmp_path, d, models=())
        ds.models[name] = m
        before = world.calls
        c = ds.ensure(pd.date_range("2024-01-10", "2024-03-20", freq="6h"))
        assert c[name]["cached"] == c[name]["runs"] == 3 and world.calls - before == 3
        ds.ensure(pd.date_range("2024-01-10", "2024-03-20", freq="6h"))
        assert world.calls - before == 3                       # read from the cache


# ── download and cache ───────────────────────────────────────────────────────
class TestCache:
    def test_each_run_is_downloaded_once(self, world, ds, readings):
        issues = RT.issue_times(readings.index[0] + pd.Timedelta(days=30),
                                readings.index[0] + pd.Timedelta(days=40), D)
        before = world.calls
        counts = ds.ensure(issues)
        first = world.calls - before
        assert first > 0 and all(c["missing"] == 0 for c in counts.values())
        ds.ensure(issues)
        assert world.calls - before == first                    # nothing asked twice
        t = ds.table("ecmwf", DR.run_for_issue(ds.models["ecmwf"], issues[5], W.OFFSET))
        assert list(t.columns) == wind.BLOCK_COLUMNS and t["ws_hub"].notna().any()

    def test_missing_run_is_remembered_and_archive_start_is_found_by_bisection(
            self, monkeypatch, tmp_path, readings):
        w = W.WindWorld(days=120, archive_start="2024-02-20")
        d = W.driver_set(w, monkeypatch, tmp_path, D, models=("ecmwf",))
        issues = RT.issue_times(readings.index[0] + pd.Timedelta(days=2), readings.index[-1] - D.horizon, D)
        runs = d.runs_needed("ecmwf", issues)
        before_start = int((runs < w.archive_start).sum())
        counts = d.ensure(issues)["ecmwf"]
        assert counts["missing"] == before_start > 100
        # the runs before the archive start were not asked for one by one
        assert w.calls < (len(runs) - before_start) + 20
        calls = w.calls
        assert d.store.hourly("ecmwf", d.models["ecmwf"], runs[0]) is None      # known missing
        d.ensure(issues)
        assert w.calls <= calls + 12                                             # only the bisection again

    def test_rate_limit_is_retried(self, world, ds):
        world.rate_limit_next = 2
        run = DR.run_for_issue(ds.models["gfs"], pd.Timestamp("2024-03-15 12:00"), W.OFFSET)
        assert ds.store.hourly("gfs", ds.models["gfs"], run) is not None
        assert world.rate_limit_next == 0

    def test_offline_store_never_calls_the_service(self, world, monkeypatch, tmp_path):
        monkeypatch.setattr(DR, "_http_get", lambda *a: pytest.fail("the service was called"))
        store = DR.RunStore(tmp_path / "empty", 1, 2, 0, DR.VARIABLES["wind"], fetch=False)
        assert store.hourly("ecmwf", DR.CATALOG["ecmwf"], pd.Timestamp("2024-03-01")) is None


# ── weather per period, and the run table ────────────────────────────────────
class TestWindInputs:
    def test_hourly_values_are_read_at_the_period_middle(self):
        t = pd.date_range("2024-03-01 00:00", periods=6, freq="1h")
        h = pd.DataFrame({"time": t, "wind_speed_10m": 1.0, "wind_speed_100m": [0, 4, 8, 12, 16, 20.0],
                          "wind_speed_120m": [0, 4, 8, 12, 16, 20.0], "wind_direction_100m": 90.0})
        b = wind.blocks(h, {"hub_height_m": 100}, pd.Timedelta(minutes=15))
        assert b.loc["2024-03-01 01:00", "ws_hub"] == pytest.approx(4 + 4 * 7.5 / 60)
        assert b.loc["2024-03-01 01:45", "ws_hub"] == pytest.approx(4 + 4 * 52.5 / 60)
        assert np.isnan(b.loc["2024-02-29 23:00", "ws_hub"])            # before the run: no value
        assert b.loc["2024-03-01 02:00", "wd_sin"] == pytest.approx(1.0)

    def test_hub_height_between_and_beyond_the_levels(self):
        h = pd.DataFrame({"wind_speed_100m": [8.0], "wind_speed_120m": [8.4]})
        assert wind.hub_speed(h, 100).iloc[0] == 8.0 and wind.hub_speed(h, 120).iloc[0] == 8.4
        assert 8.4 < wind.hub_speed(h, 140).iloc[0] < 9.0               # the model's own shear, extended

    def test_rows_read_the_newest_published_run(self, ds, readings):
        issue = pd.Timestamp("2024-03-10 12:00")
        ds.ensure([issue])
        x = RT.inputs_for_issue(issue, readings, D, ds)
        for name, model in ds.models.items():
            run = DR.run_for_issue(model, issue, W.OFFSET)
            assert (x[f"nwp_{name}_run_age_h"] ==
                    (DR.to_utc(issue, W.OFFSET) - run).total_seconds() / 3600).all()
            want = ds.table(name, run)["ws_hub"].reindex(x.index)
            assert np.allclose(x[f"nwp_{name}_ws_hub"], want)
        assert (x["degraded"] == "").all() and x.columns[-1] == "target"

    def test_older_run_is_the_fallback_and_is_reported(self, ds, readings):
        issue = pd.Timestamp("2024-03-12 06:00")
        ds.ensure([issue])
        newest = DR.run_for_issue(ds.models["ecmwf"], issue, W.OFFSET)
        ds.store.path("ecmwf", newest).unlink()                          # the newest run is not there
        ds.store.fetch = False
        ds._tables.clear()
        x = RT.inputs_for_issue(issue, readings, D, ds)
        assert (x["degraded"] == "ecmwf_old_run").all()
        assert (x["nwp_ecmwf_run_age_h"] == (DR.to_utc(issue, W.OFFSET) - newest).total_seconds() / 3600 + 6).all()

    def test_no_run_at_all_is_reported(self, readings, monkeypatch, tmp_path):
        w = W.WindWorld(days=120, archive_start="2030-01-01")
        d = W.driver_set(w, monkeypatch, tmp_path, D, models=("ecmwf",))
        x = RT.inputs_for_issue(pd.Timestamp("2024-03-12 06:00"), readings, D, d)
        assert (x["degraded"] == "no_ecmwf").all() and x["nwp_ecmwf_run_age_h"].isna().all()


# ── leakage: runs published after T must not reach the run at T ──────────────
class PoisonStore(DR.RunStore):
    """Every run published after `issue` comes back as absurd values."""

    def __init__(self, base: DR.RunStore, models: dict, issue):
        self.__dict__.update(base.__dict__)
        self.models_, self.issue = models, issue

    def hourly(self, name, model, run_utc):
        h = super().hourly(name, model, run_utc)
        if h is not None and DR.published_at(self.models_[name], run_utc, self.off) > self.issue:
            h = h.copy()
            h[h.columns.drop("time")] = 1e6
        return h


ISSUES = [pd.Timestamp(t) for t in ("2024-03-10 00:00", "2024-03-10 06:00", "2024-03-10 12:00",
                                    "2024-03-10 18:00", "2024-03-11 12:00")]


def leaks(ds, readings, issue, models=None) -> bool:
    """True if poisoning every run published after `issue` changes its inputs."""
    ds.ensure(pd.date_range(issue - pd.Timedelta(days=1), issue + pd.Timedelta(days=2), freq="6h"))
    cfg = ds.cfg if models is None else {**ds.cfg, "models": models}
    base = RT.inputs_for_issue(issue, readings, D, DR.DriverSet(cfg, ds.store, wind, D.period))
    bad = DR.DriverSet(cfg, PoisonStore(ds.store, ds.models, issue), wind, D.period)
    other = RT.inputs_for_issue(issue, readings, D, bad)
    return not base.equals(other)


class TestNoWeatherLeakage:
    def test_runs_published_later_do_not_change_the_inputs(self, ds, readings):
        assert not any(leaks(ds, readings, i) for i in ISSUES)

    def test_control_the_run_that_is_read_does_change_them(self, ds, readings):
        issue = ISSUES[2]
        ds.ensure([issue])
        base = RT.inputs_for_issue(issue, readings, D, ds)
        run = DR.run_for_issue(ds.models["ecmwf"], issue, W.OFFSET)
        t = ds.table("ecmwf", run)
        ds._tables[("ecmwf", pd.Timestamp(run))] = t * 2
        assert not base["nwp_ecmwf_ws_hub"].equals(RT.inputs_for_issue(issue, readings, D, ds)["nwp_ecmwf_ws_hub"])

    def test_planted_leak_ignoring_the_publication_delay(self, ds, readings):
        """Reading a run as soon as it starts: the check above must catch it."""
        eager = {n: {**m, "delay_h": 0.0} for n, m in ds.models.items()}
        assert any(leaks(ds, readings, i, eager) for i in ISSUES)

    def test_live_inputs_equal_the_training_rows(self, ds, readings):
        issues = RT.issue_times("2024-03-05", "2024-03-12", D)
        ds.ensure(issues)
        table = RT.attach_drivers(RT.build_run_table(readings, D, issues), ds, readings, D)
        for issue in issues[::3]:
            arrived = readings.loc[:issue - D.arrival_delay]             # what a live run holds
            live = RT.inputs_for_issue(issue, arrived, D, ds).drop(columns=["target"])
            pd.testing.assert_frame_equal(live, table[table["issue"] == issue].drop(columns=["target"]),
                                          check_exact=True, obj=str(issue))


# ── backtest with weather ────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def frames(world, readings, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    ds = W.driver_set(world, mp, tmp_path_factory.mktemp("wx"), D, models=("ecmwf", "gfs", "icon"))
    plan = FD.propose(readings, D)
    X = FD.before_holdout(RT.training_table(readings, D), plan)
    ds.ensure(pd.DatetimeIndex(X["issue"].unique()))
    fr = BT.Frames(RT.attach_drivers(X, ds, readings, D), D, plan, ds)
    yield fr
    mp.undo()


class TestBacktestWithWeather:
    def test_power_curve_is_monotone_and_fitted_on_training_only(self, frames):
        tr, _ = frames.split(0, False)
        frames.frame(("fold", 0, False), tr)
        curve = np.array(frames._frames[("fold", 0, False)][3]["curve"])
        assert len(curve) > 5 and (np.diff(curve[:, 1]) >= 0).all() and curve[:, 1].max() <= 1
        # changing every target from the first test window on must not move it
        X2 = frames.X.copy()
        later = X2.index >= frames.folds[0][1]
        X2["target"] = np.where(later, 5.0, X2["target"].to_numpy())
        fr2 = BT.Frames(X2, D, frames.plan)
        fr2.module, fr2.driver_cfg, fr2.models = frames.module, frames.driver_cfg, frames.models
        fr2.frame(("fold", 0, False), fr2.split(0, False)[0])
        assert fr2._frames[("fold", 0, False)][3]["curve"] == curve.tolist()

    def test_weather_alone_and_weather_models(self, frames):
        wx = ["ecmwf", "gfs"]
        t, preds = BT.evaluate({
            "persistence": {"baseline": "persistence"}, "weather": {"baseline": "weather"},
            "no weather": {"target": "resid_persist", "lead": "delivered"},
            "with weather": {"target": "resid_persist", "lead": "delivered", "drivers": wx},
            "correcting weather": {"target": "resid_weather", "lead": "delivered", "drivers": wx}}, frames)
        assert t["n"].nunique() == 1                                    # the same periods for all
        assert t.loc["weather", "MAE"] < t.loc["persistence", "MAE"]    # 6-12 h ahead, weather matters
        assert t.loc["with weather", "MAE"] < 0.8 * t.loc["no weather", "MAE"]
        assert t.loc["with weather", "MAE"] < t.loc["weather", "MAE"]

    def test_a_spec_reads_only_its_own_weather_models(self, frames):
        F, _, _ = frames.frame(("fold", 0, False), frames.split(0, False)[0])
        none = frames.columns({"target": "direct"}, F)
        one = frames.columns({"target": "direct", "drivers": ["gfs"]}, F)
        two = frames.columns({"target": "direct", "drivers": ["ecmwf", "gfs"]}, F)
        assert not [c for c in none if c.startswith(("ecmwf_", "gfs_", "icon_"))] and "ws_spread" not in none
        assert [c for c in one if c.startswith("gfs_")] and not [c for c in one if c.startswith("ecmwf_")]
        assert "ws_spread" in two and "ws_spread" not in one
        assert "run_age" in __import__("app.forecasting.features", fromlist=["x"]).groups(two, wind)

    def test_best_baseline_considers_the_weather_model(self, frames):
        name, t = BT.best_baseline(frames)
        assert "weather" in t.index and name == t["MAE"].astype(float).idxmin()


# ── the Weather stage through the API ────────────────────────────────────────
@pytest.fixture(scope="module")
def job(world, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(DR, "_http_get", world.http_get)
    mp.setattr(DR.time, "sleep", lambda s: None)
    tmp = tmp_path_factory.mktemp("stage")
    jid = H.upload(client, world.frame())
    assert H.describe(client, jid).status_code == 200
    H.approve_all(client, jid, "fc_describe")
    H.execute(client, jid, "fc_describe")
    client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
    H.approve_all(client, jid, "fc_quality")
    assert H.execute(client, jid, "fc_quality").status_code == 200
    yield jid, tmp
    mp.undo()


class TestWeatherStage:
    def test_site_facts_are_required(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers", json={"domain": "wind"})
        assert r.status_code == 422 and "latitude" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers",
                        json={k: v for k, v in W.site(tmp).items() if k != "hub_height_m"})
        assert r.status_code == 422 and "hub_height_m" in r.json()["detail"]

    def test_cards_measure_each_model_against_the_plant(self, job, world):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers",
                        json=W.site(tmp, models=("ecmwf", "gfs", "icon")))
        assert r.status_code == 200, r.text
        cards = {c["params"]["model"]: c for c in r.json()["cards"]}
        assert set(cards) == {"ecmwf", "gfs", "icon"}
        assert all(c["status"] == "pending" for c in cards.values())          # a person decides
        n = {m: c["params"]["numbers"] for m, c in cards.items()}
        assert n["ecmwf"]["rank_correlation"] > n["gfs"]["rank_correlation"] > 0.3
        assert abs(n["icon"]["rank_correlation"]) < 0.15                      # noise does not move with the plant
        assert cards["ecmwf"]["recommendation"] == "fc_use_driver"
        assert cards["icon"]["recommendation"] == "fc_skip_driver"
        assert "published" in cards["ecmwf"]["finding"].lower() and "8 h" in cards["ecmwf"]["finding"]
        assert cards["ecmwf"]["params"]["numbers"]["recommended_source"] == "runs"     # runs cover it all
        assert any("day-old" in a["label"] for a in cards["ecmwf"]["alternatives"])
        ev = client.get(f"/api/v1/decisions/{cards['ecmwf']['id']}/evidence").json()
        assert {"target", "nwp_ecmwf_ws_hub", "nwp_ecmwf_run_age_h"} <= set(ev["rows"][0]["values"])
        labels = [a["label"] for a in cards["ecmwf"]["alternatives"]]
        assert any("longer publication delay" in l for l in labels) and any("Do not use" in l for l in labels)

    def test_evidence_does_not_use_the_late_data(self, job):
        jid, _ = job
        c = next(c for c in H.cards(client, jid, "fc_drivers") if c["params"]["model"] == "ecmwf")
        ev = client.get(f"/api/v1/decisions/{c['id']}/evidence").json()
        assert max(r["index_label"] for r in ev["rows"]) < ev["statistics"]["evidence_ends"]

    def test_approved_models_reach_the_model_step(self, job):
        jid, _ = job
        H.approve_all(client, jid, "fc_drivers")
        r = H.execute(client, jid, "fc_drivers")
        assert r.status_code == 200, r.text
        assert r.json()["forecast"]["primary"] == "ecmwf"
        s = H.state(client, jid)
        assert list(s["drivers"]["models"]) == ["ecmwf", "gfs"]               # the noise model was not used
        client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        H.approve_all(client, jid, "fc_split")
        H.execute(client, jid, "fc_split")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
        assert r.status_code == 200, r.text
        names = {c["params"]["change"]["name"]: c for c in r.json()["cards"]}
        assert set(names) == {"direct", "resid_persist", "resid_weather"}
        assert all(c["params"]["change"]["spec"]["drivers"] == ["ecmwf", "gfs"] for c in names.values())
        H.approve_all(client, jid, "fc_exp_target")
        res = H.execute(client, jid, "fc_exp_target").json()["forecast"]
        rows = {r["name"]: r for r in res["model_table"]}
        assert rows["model"]["MAE"] < 0.9 * rows["baseline"]["MAE"]
        assert H.state(client, jid)["baseline"] == "weather"                  # the bar is the best simple forecast

    def test_weather_models_are_tested_one_after_another(self, job):
        jid, _ = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_drivers")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert [c["params"]["change"]["item"] for c in cards] == ["ecmwf", "gfs"]
        first, second = cards
        assert first["recommendation"] == "fc_reject_change"                  # the good model earns its place
        # the second card was tested against the model the first card leaves
        log = [e for e in H.state(client, jid)["log"] if e.get("step") == "drivers"]
        assert log[-1]["incumbent"]["drivers"] == (["gfs"] if first["recommendation"] == "fc_keep_change"
                                                   else ["ecmwf", "gfs"])

    def test_removing_everything_together_is_checked_as_a_whole(self, job):
        jid, _ = job
        for c in H.cards(client, jid, "fc_exp_drivers"):
            keep = next(a for a in c["alternatives"] if a["action"] == "fc_keep_change")
            client.post(f"/api/v1/decisions/{c['id']}/override",
                        json={"action": keep["action"], "params": keep["params"]})
        r = H.execute(client, jid, "fc_exp_drivers")
        # refused as a whole: either the error rises by more than 1 %, or the
        # model would be left correcting a weather forecast it no longer reads
        assert r.status_code == 422, r.text
        assert "Removed together" in r.json()["detail"] or "at least one weather model" in r.json()["detail"]
        assert H.state(client, jid)["spec"]["drivers"] == ["ecmwf", "gfs"]    # nothing was applied

    def test_feature_groups_include_the_weather_groups(self, job):
        jid, _ = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_features")
        assert r.status_code == 200, r.text
        items = [c["params"]["change"]["item"] for c in r.json()["cards"]]
        assert {"wind_dir", "trend", "now_error", "run_age", "spread", "time"} <= set(items)
        H.approve_all(client, jid, "fc_exp_features")
        before = {r["name"]: r for r in H.state(client, jid)["model_table"]}["model"]["MAE"]
        res = H.execute(client, jid, "fc_exp_features")
        assert res.status_code == 200, res.text
        after = {r["name"]: r for r in res.json()["forecast"]["model_table"]}["model"]["MAE"]
        assert after <= before * 1.01                # approving every card can never wreck the model

    def test_holdout_read_uses_the_weather_too(self, job, world):
        jid, _ = job
        client.post(f"/api/v1/datasets/{jid}/stages/fc_holdout")
        H.approve_all(client, jid, "fc_holdout")
        r = H.execute(client, jid, "fc_holdout")
        assert r.status_code == 200, r.text
        rows = {x["name"]: x for x in r.json()["forecast"]["holdout"]["first"]["table"]}
        model, baseline = rows["model"], rows["baseline"]
        # Without weather, the best simple forecast repeats the newest reading. Runs
        # start every 6 h and deliver hours 6-11 ahead, and readings arrive 1 h late,
        # so that reading is at least 7 to 12 h old.
        frame = world.frame()
        y = frame["power"].to_numpy()
        last = np.arange(len(y) - int(model["n"]), len(y))
        age = 7 + frame["ts"].dt.hour.to_numpy()[last] % 6
        assert model["MAE"] < 0.9 * np.mean(np.abs(y[last] - y[last - age]))
        # The baseline reads the weather too, so on 14 days the MAE can tie; the
        # model still has to avoid the large errors and may not be clearly worse.
        assert model["RMSE"] < baseline["RMSE"]
        assert model["MAE"] <= 1.02 * baseline["MAE"]

    def test_day_old_values_fill_the_history_before_runs_are_archived(self, tmp_path):
        """Published runs only for the last month of 120 days: the card recommends runs
        where they exist and day-old values before them, marked by a flag."""
        late = W.WindWorld(days=120, archive_start=str(DR.to_utc(W.START, W.OFFSET) + pd.Timedelta(days=95)))
        mp = pytest.MonkeyPatch()
        mp.setattr(DR, "_http_get", late.http_get)
        mp.setattr(DR.time, "sleep", lambda s: None)
        try:
            jid = H.upload(client, late.frame())
            H.describe(client, jid); H.approve_all(client, jid, "fc_describe"); H.execute(client, jid, "fc_describe")
            client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
            H.approve_all(client, jid, "fc_quality"); H.execute(client, jid, "fc_quality")
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers", json=W.site(tmp_path, models=("ecmwf",)))
            assert r.status_code == 200, r.text
            card = r.json()["cards"][0]
            n = card["params"]["numbers"]
            assert n["recommended_source"] == "mixed" and card["status"] == "pending"
            assert n["day_old"]["coverage"] > 0.9 > 0.3 > n["runs"]["coverage"]
            assert card["params"]["model"] == "ecmwf" and card["params"]["settings"]["fill_day_old"] == 1
            assert any(a["params"].get("model") == "ecmwf_day1" for a in card["alternatives"])   # day-old alone
            H.approve_all(client, jid, "fc_drivers")
            assert H.execute(client, jid, "fc_drivers").status_code == 200
            s = H.state(client, jid)
            assert list(s["drivers"]["models"]) == ["ecmwf"]
            from app.db.session import SessionLocal
            from app.models.job import PipelineJob
            from app.services import forecast_stage_service as svc
            db = SessionLocal()
            try:
                st, d, rd = svc._ready_readings(db.get(PipelineJob, jid), db)
                X = RT.attach_drivers(RT.training_table(rd, d), svc.driver_set(st["drivers"], d), rd, d)
            finally:
                db.close()
            flag = X["nwp_ecmwf_day_old"]
            early, late = flag[X.index < "2024-03-15"], flag[X.index > "2024-04-20"]
            assert early.mean() > 0.95 and late.mean() < 0.05                     # day-old early, runs late
            assert X["nwp_ecmwf_ws_hub"].notna().mean() > 0.9
            assert set(X.loc[flag == 1, "nwp_ecmwf_run_age_h"].dropna().unique()) == {24.0}
            client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
            H.approve_all(client, jid, "fc_split"); H.execute(client, jid, "fc_split")
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
            assert r.status_code == 200, r.text
            base = {x["name"]: x["MAE"] for x in H.state(client, jid)["baseline_table"]}
            assert "weather" in base and base["weather"] < base["persistence"]
        finally:
            mp.undo()

    def test_a_model_without_a_measured_delay_is_offered_day_old_only(self, world, tmp_path):
        mp = pytest.MonkeyPatch()
        mp.setattr(DR, "_http_get", world.http_get)
        mp.setattr(DR.time, "sleep", lambda s: None)
        try:
            assert "gem" not in DR.DEFAULT_MODELS and DR.CATALOG["gem"]["day_old_only"]
            jid = H.through_quality(client, world.frame())
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers", json=W.site(tmp_path, models=("ecmwf", "gem")))
            assert r.status_code == 200, r.text
            cards = r.json()["cards"]
            gem = next(c for c in cards if "GEM" in c["finding"])
            assert gem["params"]["model"] == "gem_day2" and gem["status"] == "pending"   # 12 h horizon + 1 + 12 h delay > 24 h
            assert not any("published runs" in a["label"] for a in gem["alternatives"])
            assert "day-old values only" in gem["finding"]
            H.approve_all(client, jid, "fc_drivers")
            assert H.execute(client, jid, "fc_drivers").status_code == 200
            assert list(H.state(client, jid)["drivers"]["models"]) == ["ecmwf", "gem_day2"]
        finally:
            mp.undo()

    def test_no_weather_configured_is_said_plainly(self):
        jid = H.through_split(client, H.with_defects(H.series(days=230)))
        client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
        H.approve_all(client, jid, "fc_exp_target")
        H.execute(client, jid, "fc_exp_target")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_drivers")
        assert r.status_code == 422 and "optional" in r.json()["detail"]
