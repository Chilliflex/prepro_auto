"""Step 4, solar: the clear-sky model, weather per period, the night and
curtailment flags, and a solar job walked through the stages.

There is no real solar plant data in this repository to check numbers against;
these tests check the rules on a synthetic plant (tests/fc_solar.py)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("pvlib")

from app.forecasting import backtest as BT  # noqa: E402
from app.forecasting import drivers as DR  # noqa: E402
from app.forecasting import folds as FD  # noqa: E402
from app.forecasting import quality as QL  # noqa: E402
from app.forecasting import run_table as RT  # noqa: E402
from app.forecasting.modules import solar  # noqa: E402
from app.main import app  # noqa: E402
from tests import fc_helpers as H  # noqa: E402
from tests import fc_solar as S  # noqa: E402

client = TestClient(app)
HOUR = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def world():
    return S.SolarWorld(days=120)


@pytest.fixture(scope="module")
def frame(world):
    return world.frame()


def _d():
    return H.description(bound_max=S.CAPACITY)


class TestClearSky:
    def test_night_has_no_sun_and_noon_is_where_it_should_be(self):
        t = pd.date_range("2024-03-20", periods=24, freq="1h")           # equinox
        cs = solar.clearsky(t, S.SITE, HOUR)
        assert (cs.loc[cs["elevation"] < -2, "cs_poa"] == 0).all()
        assert (cs.loc[cs["elevation"] < -2, "cs_ghi"] == 0).all()
        # the sun peaks near local solar noon: clock noon + (82.5 - 75.9) deg * 4 min
        assert cs["elevation"].idxmax().hour in (11, 12)
        assert 90 - 17.7 - 4 < cs["elevation"].max() < 90 - 17.7 + 1      # an hour's mean, a bit below the peak

    def test_tilted_panels_collect_more_in_winter(self):
        t = pd.date_range("2024-01-10", periods=24, freq="1h")
        tilted = solar.clearsky(t, S.SITE, HOUR)["cs_poa"].sum()
        flat = solar.clearsky(t, {**S.SITE, "tilt": 0.0}, HOUR)["cs_poa"].sum()
        assert tilted > 1.05 * flat

    def test_clear_sky_power_recovers_slope_and_cap(self, frame):
        t = pd.DatetimeIndex(frame["ts"])
        cs = solar.clearsky(t, S.SITE, HOUR)
        fit = solar.fit_clearsky_power(frame["power"], cs["cs_poa"], S.CAPACITY)
        assert abs(fit["mw_per_kwm2"] - S.K) / S.K < 0.08
        assert abs(fit["ac_cap"] - S.CAP) / S.CAP < 0.05
        assert solar.clearsky_power([0, 500, 5000], fit).tolist() == pytest.approx(
            [0, fit["mw_per_kwm2"] * 0.5, fit["ac_cap"]])

    def test_too_little_data_falls_back_to_capacity(self):
        fit = solar.fit_clearsky_power([1.0] * 10, [500.0] * 10, 50.0)
        assert fit == {"mw_per_kwm2": 50.0, "ac_cap": 50.0, "capacity": 50.0}


class TestTrackers:
    TRACKER = {**S.SITE, "mount": "tracker", "max_angle": 45.0}

    def test_a_tracker_needs_no_panel_angle(self):
        assert solar.required_settings(self.TRACKER) == []
        assert solar.required_settings(S.SITE) == ["tilt", "azimuth"]

    def test_a_tracker_collects_more_in_the_morning_and_evening(self):
        t = pd.date_range("2024-03-20", periods=24, freq="1h")
        fx = solar.clearsky(t, S.SITE, HOUR)["cs_poa"]
        tr = solar.clearsky(t, {k: v for k, v in self.TRACKER.items() if k not in ("tilt", "azimuth")}, HOUR)["cs_poa"]
        assert tr["2024-03-20 08:00"] > 1.3 * fx["2024-03-20 08:00"]
        assert tr.sum() > 1.15 * fx.sum()

    def test_under_cloud_a_tracker_gains_nothing(self):
        """Forecast sunlight on a tracker: clear sky gives the tracker's clear-sky value;
        under heavy cloud the light is diffuse, so the plane gets about what flat ground gets,
        far less than the clear-sky index times the tracker's clear-sky value."""
        cfg = {k: v for k, v in self.TRACKER.items() if k not in ("tilt", "azimuth")}
        t = pd.date_range("2024-03-20 08:00", periods=3, freq="1h")
        cs = solar.clearsky(t, cfg, HOUR)
        clear = solar._poa_by_parts(cs["cs_ghi"].to_numpy(), cs)
        assert np.allclose(clear, cs["cs_poa"].to_numpy(), rtol=0.12)
        cloudy = solar._poa_by_parts(0.2 * cs["cs_ghi"].to_numpy(), cs)
        scaled = 0.2 * cs["cs_poa"].to_numpy()                 # what a plain clear-sky index would give
        assert cloudy[0] < 0.9 * scaled[0]                      # early morning: the tracker's gain is gone
        assert (cloudy <= 1.02 * scaled).all()                  # near noon the plane is flat anyway
        assert np.allclose(cloudy, 0.2 * cs["cs_ghi"].to_numpy(), rtol=0.35)

    @pytest.mark.parametrize("truth", ["tracker", "fixed"])
    def test_the_mount_card_tells_them_apart(self, truth):
        t = pd.date_range("2024-01-01", periods=24 * 90, freq="1h")
        cfg = self.TRACKER if truth == "tracker" else S.SITE
        cs = solar.clearsky(t, cfg, HOUR)["cs_poa"]
        rng = np.random.default_rng(3)
        p = pd.Series(np.minimum(0.05 * cs.to_numpy() * rng.uniform(0.6, 1.0, len(t)).repeat(1), 45.0), index=t)
        clear_days = pd.Series(rng.random(90) < 0.4, index=pd.date_range("2024-01-01", periods=90)).repeat(24).to_numpy()
        p = pd.Series(np.where(clear_days, np.minimum(0.05 * cs.to_numpy(), 45.0), p), index=t)
        m = solar.propose_mount(p, {**S.SITE, "mount": "fixed"}, HOUR, S.SITE["tilt"])
        assert m["value"]["mount"] == truth, m["finding"]


class TestWeatherPerPeriod:
    def _hourly(self, kt_of_hour):
        """One run in which the hour BEFORE each stamp has the given index."""
        t = pd.date_range("2024-02-10 00:30", periods=48, freq="1h")      # UTC hours on the dataset clock
        fine = pd.date_range(t[0] - HOUR, periods=48 * 4, freq="15min")
        cs = solar.clearsky(fine, S.SITE, pd.Timedelta(minutes=15))["cs_ghi"].to_numpy() \
            .reshape(48, 4).mean(axis=1)
        kt = np.array([kt_of_hour(x - HOUR) for x in t])
        return pd.DataFrame({"time": t, "shortwave_radiation": kt * cs,
                             "direct_normal_irradiance": 0.5 * kt * cs, "cloud_cover": 40.0})

    def test_a_constant_index_comes_back_on_the_period_grid(self):
        b = solar.blocks(self._hourly(lambda t: 0.5), S.SITE, HOUR)
        assert (b.index.minute == 0).all()                                # the dataset's own grid
        cs = solar.clearsky(b.index, S.SITE, HOUR)
        day = cs["elevation"].to_numpy() > 10
        assert np.allclose(b["kt"].to_numpy()[day], 0.5, atol=0.01)
        assert np.allclose(b["poa"].to_numpy()[day], 0.5 * cs["cs_poa"].to_numpy()[day], rtol=0.03)
        assert b["kt"][cs["cs_ghi"].to_numpy() <= 1].isna().all()         # no index at night

    def test_radiation_is_read_as_the_mean_of_the_hour_before(self):
        # cloud arrives at 12:30 on the dataset clock: periods before it stay clear
        edge = pd.Timestamp("2024-02-10 12:30")
        b = solar.blocks(self._hourly(lambda t: 1.0 if t < edge else 0.3), S.SITE, HOUR)
        assert b.loc["2024-02-10 10:00", "kt"] == pytest.approx(1.0, abs=0.02)
        assert b.loc["2024-02-10 14:00", "kt"] == pytest.approx(0.3, abs=0.02)
        assert 0.3 < b.loc["2024-02-10 12:00", "kt"] < 1.0                # the period the edge falls in

    def test_missing_cloud_layers_do_not_break_it(self):
        b = solar.blocks(self._hourly(lambda t: 0.7), S.SITE, HOUR)
        assert b["cloud_cover_low"].isna().all() and b["cloud_cover"].notna().any()


class TestSolarFlags:
    def test_night_values_are_flagged_and_the_rest_of_the_night_is_zero(self, world, frame):
        d = _d()
        grid = QL.to_grid(frame["ts"], frame["power"], d)
        flag, force = solar.night_flags(grid, S.SITE, d)
        assert set(flag[flag].index) == set(world.stale_night)
        elev = solar.clearsky(grid.index, S.SITE, d.period)["elevation"].to_numpy()
        night_ok = (elev < solar.NIGHT_DEG) & ~flag.to_numpy()
        assert (force.to_numpy()[night_ok] == 0).all() and force[elev >= solar.NIGHT_DEG].isna().all()

    def test_the_nights_zeros_are_not_placeholders(self, world, frame):
        d = _d()
        grid = QL.to_grid(frame["ts"], frame["power"], d)
        elev = solar.clearsky(grid.index, S.SITE, d.period)["elevation"].to_numpy()
        active = pd.Series(elev > solar.DAY_DEG, index=grid.index)
        frozen = pd.Series(elev >= solar.NIGHT_DEG, index=grid.index)
        plain = QL.quality_flags(grid, d, H.RULES)
        aware = QL.quality_flags(grid, d, H.RULES, active, frozen)
        assert plain["placeholder_target"].sum() > 1000                   # every night would be thrown away
        assert aware["placeholder_target"].sum() == 0
        assert aware["clean_target"].notna().mean() > 0.99

    def test_curtailment_reads_only_weather_published_before(self, world, frame, monkeypatch, tmp_path):
        d = _d()
        monkeypatch.setattr(DR, "_http_get", world.http_get)
        monkeypatch.setattr(DR.time, "sleep", lambda s: None)
        cfg = {**S.SITE, "models": {"ecmwf": dict(DR.CATALOG["ecmwf"])}}
        store = DR.RunStore(str(tmp_path / "runs"), S.SITE["latitude"], S.SITE["longitude"], S.OFFSET,
                            DR.VARIABLES["solar"])
        ds = DR.DriverSet(cfg, store, solar, d.period)
        grid = QL.to_grid(frame["ts"], frame["power"], d).loc["2024-01-29":"2024-02-02"]
        kt = solar.asof_kt(grid.index, ds, "ecmwf")
        runs = DR.run_for_issue(ds.models["ecmwf"], grid.index, S.OFFSET)
        published = DR.to_local(runs, S.OFFSET) + pd.Timedelta(hours=DR.CATALOG["ecmwf"]["delay_h"])
        assert (published <= grid.index).all()
        fitted = {"mw_per_kwm2": S.K, "ac_cap": S.CAP, "capacity": S.CAPACITY}
        flag = solar.curtailed_flags(grid, cfg, d, kt, fitted)
        planted = [t for t in world.curtailed if t in grid.index]
        # every flag is a planted cut-back; one may be missed where the forecast was not quite clear
        assert len(planted) == 4 and set(flag[flag].index) <= set(planted) and flag.sum() >= 3


class TestDeadAndDays:
    def test_a_dead_sensor_under_a_high_sun_is_flagged(self, frame):
        d = _d()
        f = frame.copy()
        dead = (pd.to_datetime(f["ts"]) >= "2024-02-10 10:00") & (pd.to_datetime(f["ts"]) < "2024-02-10 12:00")
        f.loc[dead, "power"] = 0.01
        grid = QL.to_grid(f["ts"], f["power"], d)
        flag = solar.dead_flags(grid, S.SITE, d)
        assert set(flag[flag].index) == set(pd.to_datetime(f.loc[dead, "ts"]))

    def test_a_faulty_day_leaves_training_but_not_the_score(self, frame):
        d = _d()
        f = frame.copy()
        bright = pd.to_datetime(f["ts"]).dt.normalize() == pd.Timestamp("2024-03-05")
        f.loc[bright, "power"] = f.loc[bright, "power"] * 3          # a scale fault on one day
        grid = QL.to_grid(f["ts"], f["power"], d)
        q = QL.quality_flags(grid, d, [{"rule": "missing"}])
        t = solar.day_filter(q, S.SITE, d)
        assert t.loc[pd.Timestamp("2024-03-05"), "exclude"] and t["exclude"].sum() <= 3
        q["train_ok"] = (~q.index.normalize().isin(t.index[t["exclude"]])).astype(float)
        X = solar.run_inputs(RT.training_table(q, d), q, d, S.SITE)
        day = X.index.normalize() == pd.Timestamp("2024-03-05")
        assert (X.loc[day, "train_ok"] == 0).all() and (X.loc[~day & (X.index < "2024-03-04"), "train_ok"] == 1).all()
        assert FD.scored(X, d)[day].any()                              # still scored


class TestRunInputs:
    def test_daylight_marks_the_scored_periods_and_ratios_stop_at_the_cut_off(self, frame):
        d = _d()
        q = QL.quality_flags(QL.to_grid(frame["ts"], frame["power"], d), d, [{"rule": "missing"}])
        X = solar.run_inputs(RT.training_table(q, d), q, d, S.SITE)
        assert (X["fc_active"] == (X["elevation"] > 0)).all()
        assert 0.4 < X["fc_active"].mean() < 0.6
        assert not FD.scored(X, d)[~X["fc_active"].to_numpy()].any()      # night is never scored
        # readings after an issue's cut-off must not move its inputs
        issue = pd.Timestamp("2024-02-15 12:00")
        cut = issue - d.arrival_delay
        q2 = q.copy()
        q2.loc[q2.index > cut, ["clean_input", "clean_target"]] *= 3.0
        X2 = solar.run_inputs(RT.training_table(q2, d), q2, d, S.SITE)
        a, b = X[X["issue"] == issue], X2[X2["issue"] == issue]
        cols = ["ratio_last", "ratio_recent", "ratio_day"]
        assert np.allclose(a[cols], b[cols], equal_nan=True) and a["ratio_last"].notna().all()
        # control: a reading before the cut-off does move them
        q3 = q.copy()
        q3.loc[(q3.index > cut - 3 * d.period) & (q3.index <= cut), "clean_input"] *= 0.5
        c = solar.run_inputs(RT.training_table(q3, d), q3, d, S.SITE)
        assert not np.allclose(a["ratio_last"], c[c["issue"] == issue]["ratio_last"])


# ── a solar job through the API ──────────────────────────────────────────────
@pytest.fixture(scope="module")
def job(world, frame, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(DR, "_http_get", world.http_get)
    mp.setattr(DR.time, "sleep", lambda s: None)
    tmp = tmp_path_factory.mktemp("solar")
    jid = H.upload(client, frame)
    r = H.describe(client, jid, capacity=S.CAPACITY, delivery=S.DELIVERY,
                   site={k: v for k, v in S.SITE.items()})
    assert r.status_code == 200, r.text
    H.approve_all(client, jid, "fc_describe")
    assert H.execute(client, jid, "fc_describe").status_code == 200
    yield jid, tmp
    mp.undo()


class TestSolarJob:
    def test_quality_knows_about_the_night(self, job, world):
        jid, _ = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        night = next(c for c in cards if (c["params"].get("rule") or {}).get("rule") == "night")
        assert night["params"]["issue_count"] == len(world.stale_night)
        assert f"{len(world.stale_night)} of them" in night["finding"]
        ev = client.get(f"/api/v1/decisions/{night['id']}/evidence").json()
        assert any(r["values"].get("night") for r in ev["rows"])           # the real stale rows are shown
        H.approve_all(client, jid, "fc_quality")
        r = H.execute(client, jid, "fc_quality")
        assert r.status_code == 200, r.text
        s = H.state(client, jid)["quality_summary"]
        assert s["night"] == len(world.stale_night)
        assert s.get("placeholder_target", 0) == 0 and s["usable_share"] > 0.99

    def test_plant_settings_are_fitted_from_the_readings(self, job):
        jid, _ = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_site")
        assert r.status_code == 200, r.text
        cards = {c["params"]["key"]: c for c in r.json()["cards"]}
        assert set(cards) == {"mount", "tilt", "clearsky_power"}
        assert cards["mount"]["params"]["value"]["mount"] == "fixed"           # the synthetic plant is fixed
        assert all(c["status"] == "pending" for c in cards.values())        # a person decides
        tilt = cards["tilt"]
        assert tilt["params"]["value"] == S.SITE["tilt"]                     # the entered angle holds up
        assert "month" in tilt["finding"] and len(tilt["alternatives"]) >= 2
        cs = cards["clearsky_power"]["params"]["value"]
        assert abs(cs["mw_per_kwm2"] - S.K) / S.K < 0.1 and abs(cs["ac_cap"] - S.CAP) / S.CAP < 0.05
        ev = client.get(f"/api/v1/decisions/{tilt['id']}/evidence").json()
        assert {"tilt", "variation"} <= set(ev["rows"][0]["values"])
        H.approve_all(client, jid, "fc_site")
        r = H.execute(client, jid, "fc_site")
        assert r.status_code == 200, r.text
        site = H.state(client, jid)["site"]
        assert site["tilt"] == S.SITE["tilt"] and site["clearsky_power"]["ac_cap"] == cs["ac_cap"]

    def test_weather_stage_adds_a_curtailment_card(self, job, world):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers", json=S.site(tmp))
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        models = {c["params"]["model"]: c for c in cards if c["recommendation"] != "fc_flag_curtailed"}
        assert set(models) == {"ecmwf", "gfs"}
        n = {m: c["params"]["numbers"]["rank_correlation"] for m, c in models.items()}
        assert n["ecmwf"] > n["gfs"] > 0.3
        cut = next(c for c in cards if c["recommendation"] == "fc_flag_curtailed")
        assert cut["status"] == "pending"                                  # never applied without a person
        # the card's count covers the early data it may look at; all planted cut-backs fall there
        assert cut["params"]["issue_count"] >= len(world.curtailed) - 2
        ev = client.get(f"/api/v1/decisions/{cut['id']}/evidence").json()
        assert {"value", "clear_sky_power", "curtailed"} <= set(ev["rows"][0]["values"])
        H.approve_all(client, jid, "fc_drivers")
        r = H.execute(client, jid, "fc_drivers")
        assert r.status_code == 200, r.text
        s = H.state(client, jid)
        flagged = s["quality_summary"]["curtailed"]
        assert len(world.curtailed) - 2 <= flagged <= len(world.curtailed) + 6
        assert any(r["rule"] == "curtailed" for r in s["rules"])

    def test_a_plug_in_with_nothing_to_fit_says_so(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_site",
                        json={"domain": "wind", "latitude": 17.7, "longitude": 75.9,
                              "utc_offset_hours": S.OFFSET, "hub_height_m": 100})
        assert r.status_code == 422 and "optional" in r.json()["detail"]
        client.post(f"/api/v1/datasets/{jid}/stages/fc_site", json={"domain": "solar"})   # back to solar

    def test_the_exported_script_reproduces_the_solar_flags(self, job, frame, tmp_path):
        """Night, dead-sensor and curtailment flags need the sun and the weather; the
        exported script carries what was decided and reproduces the columns exactly."""
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services.export_service import export_pipeline_code
        from app.services.versioning_service import load_active_dataframe
        jid, _ = job
        db = SessionLocal()
        try:
            j = db.get(PipelineJob, jid)
            code, _, _ = export_pipeline_code(j, db)
            engine = load_active_dataframe(j, db)
        finally:
            db.close()
        ns: dict = {}
        exec(compile(code.decode("utf-8"), str(tmp_path / "pipeline.py"), "exec"), ns)
        out = frame.copy()
        out["ts"] = out["ts"].astype(str)
        for step in ns["STEPS"]:
            out = ns["apply_step"](out, step)
        fc = [c for c in engine.columns if "__fc_" in c]
        assert {"power__fc_night", "power__fc_dead", "power__fc_curtailed"} <= set(fc)
        for c in fc:
            pd.testing.assert_series_equal(out[c].astype(float).reset_index(drop=True),
                                           engine[c].astype(float).reset_index(drop=True),
                                           check_names=False, check_dtype=False, obj=c)

    def test_missing_panel_facts_are_asked_for(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers",
                        json={"domain": "wind", "latitude": 17.7, "longitude": 75.9,
                              "utc_offset_hours": S.OFFSET, "cache_dir": str(tmp / "x")})
        assert r.status_code == 422 and "hub_height_m" in r.json()["detail"]

    def test_model_is_scored_in_daylight_and_beats_the_simple_forecasts(self, job):
        jid, _ = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        assert r.status_code == 200, r.text
        H.approve_all(client, jid, "fc_split")
        r = H.execute(client, jid, "fc_split")
        assert r.status_code == 200, r.text
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
        assert r.status_code == 200, r.text
        assert len(r.json()["cards"]) == 4 and "share of clear-sky power" in r.text   # solar's own target
        # keep the best candidate whatever the rule says: on this small plant it is borderline
        cards = r.json()["cards"]
        best = min(cards, key=lambda c: c["params"]["numbers"]["mae_candidate"])
        for c in cards:
            want = "fc_keep_change" if c is best else "fc_reject_change"
            alt = next(x for x in c["alternatives"] if x["action"] == want)
            client.post(f"/api/v1/decisions/{c['id']}/override", json={"action": want, "params": alt["params"]})
        r = H.execute(client, jid, "fc_exp_target")
        assert r.status_code == 200, r.text
        s = H.state(client, jid)
        base = {r["name"]: r for r in s["baseline_table"]}
        assert {"persistence", "weather"} <= set(base)
        rows = {x["name"]: x for x in r.json()["forecast"]["model_table"]}
        assert rows["model"]["MAE"] < rows["baseline"]["MAE"]
        # delivered periods are k = 6..12 of runs every 6 h: about half are night and not scored
        plan = s["plan"]
        days = (pd.Timestamp(plan["edges"][-1]) - pd.Timestamp(plan["edges"][0])) / pd.Timedelta(days=1)
        assert 0.35 * 24 * days < rows["model"]["n"] < 0.6 * 24 * days

    def test_forecast_is_zero_at_night(self, job):
        from app.db.session import SessionLocal
        from app.models.job import PipelineJob
        from app.services import forecast_stage_service as svc
        jid, _ = job
        db = SessionLocal()
        try:
            _, _, (fr, _) = svc._frames(db.get(PipelineJob, jid), db)
            import json
            from app.forecasting import learner as L
            tr, te = fr.split(0, False)
            night = te & np.isin(fr.k, fr.d.delivered) & ~fr.active
            assert night.sum() > 100
            v = (json.dumps({**L.DEFAULT, "loss": "l2"}, sort_keys=True), int(L.DEFAULT["num_rounds"]))
            spec = {"target": "direct", "lead": "delivered", "drivers": ["ecmwf"]}
            p = BT._fit_forecast(spec, fr, tr, te, [v])[v]
            assert (p[night] == 0).all() and (p[te & fr.active & np.isfinite(p)] > 0).mean() > 0.9
            b = ("", 0)
            for name in ("persistence", "weather"):
                assert (BT._fit_forecast({"baseline": name}, fr, tr, te, [b])[b][night] == 0).all()
            # and night periods are not in the score
            assert not (fr.fold_id >= 0)[~fr.active].any()
        finally:
            db.close()
