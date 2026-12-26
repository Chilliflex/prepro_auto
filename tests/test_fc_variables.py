"""Choosing Open-Meteo variables: what each plug-in needs, suggestions measured
on the early data, extra variables as inputs, and weather for any series."""

import pytest
from fastapi.testclient import TestClient

from app.forecasting import drivers as DR
from app.main import app
from tests import fc_helpers as H
from tests import fc_weather as W

client = TestClient(app)


class TestCatalog:
    def test_plug_ins_always_get_what_they_need(self):
        assert DR.variables_for("wind", ["relative_humidity_2m"])[:4] == DR.DOMAIN_REQUIRED["wind"]
        assert DR.variables_for("solar", [])[0] == "shortwave_radiation"
        assert DR.variables_for("general", ["temperature_2m"]) == ["temperature_2m"]

    def test_defaults_are_unchanged_when_nothing_is_chosen(self):
        assert DR.variables_for("wind") == DR.DOMAIN_REQUIRED["wind"] + ["temperature_2m"]

    def test_unknown_variables_are_refused(self):
        with pytest.raises(ValueError, match="Unknown weather variable"):
            DR.variables_for("general", ["moon_phase"])


@pytest.fixture(scope="module")
def world():
    return W.WindWorld(days=120)


@pytest.fixture(scope="module")
def job(world, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(DR, "_http_get", world.http_get)
    mp.setattr(DR.time, "sleep", lambda s: None)
    jid = H.through_quality(client, world.frame())
    yield jid, tmp_path_factory.mktemp("vars")
    mp.undo()


def general_site(tmp, **over):
    return {"domain": "general", "latitude": 18.8, "longitude": 75.6, "utc_offset_hours": W.OFFSET,
            "models": ["ecmwf"], "cache_dir": str(tmp / "runs"), **over}


class TestSuggestions:
    def test_variables_are_ranked_by_how_they_move_with_the_series(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/forecasting/weather-variables", json=general_site(tmp))
        assert r.status_code == 200, r.text
        out = r.json()
        rows = {v["name"]: v for v in out["variables"]}
        assert out["months_read"] >= 2 and set(rows) == set(DR.VARIABLE_CATALOG)
        assert rows["wind_speed_100m"]["suggested"] and abs(rows["wind_speed_100m"]["rank_correlation"]) > 0.5
        assert not rows["surface_pressure"]["suggested"]                       # noise in this world
        assert "Not available as day-old" in rows["cloud_cover_low"]["reason"]
        assert out["variables"][0]["suggested"]                                # suggestions first
        assert "keep rule" in out["note"]

    def test_a_plug_in_marks_what_it_needs(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/forecasting/weather-variables",
                        json={**general_site(tmp), "domain": "wind", "hub_height_m": 100})
        rows = {v["name"]: v for v in r.json()["variables"]}
        assert rows["wind_speed_100m"]["required"] and "Needed by the wind plug-in" in rows["wind_speed_100m"]["reason"]


class TestWeatherForAnySeries:
    def test_chosen_variables_become_inputs_tested_by_the_keep_rule(self, job):
        jid, tmp = job
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers",
                        json=general_site(tmp, variables=["wind_speed_100m", "surface_pressure"]))
        assert r.status_code == 200, r.text
        card = r.json()["cards"][0]
        assert card["params"]["numbers"]["rank_correlation"] > 0.5
        H.approve_all(client, jid, "fc_drivers")
        assert H.execute(client, jid, "fc_drivers").status_code == 200
        client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
        H.approve_all(client, jid, "fc_split")
        H.execute(client, jid, "fc_split")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
        assert r.status_code == 200, r.text
        names = [c["params"]["change"]["name"] for c in r.json()["cards"]]
        assert "resid_weather" not in names                                   # no physics, no weather forecast
        assert "weather" not in {x["name"] for x in H.state(client, jid)["baseline_table"]}
        H.approve_all(client, jid, "fc_exp_target")
        H.execute(client, jid, "fc_exp_target")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_features")
        assert r.status_code == 200, r.text
        text = str(r.json()["cards"])
        assert "Weather: Wind speed (100 m)" in text and "Weather: Surface pressure" in text


class TestExtrasForPlugIns:
    def test_an_extra_variable_reaches_a_wind_farm_only_when_chosen(self, world, monkeypatch, tmp_path):
        from app.forecasting import quality as QL
        from app.forecasting import run_table as RT
        d = H.description()
        q = QL.quality_flags(QL.to_grid(world.frame()["ts"], world.frame()["power"], d), d, H.RULES)
        ds = W.driver_set(world, monkeypatch, tmp_path, d, models=("ecmwf",))
        X = RT.training_table(q, d, start="2024-02-01", end="2024-02-03", drivers=ds)
        assert not [c for c in X.columns if "_x_" in c]                       # nothing chosen: as before
        ds2 = W.driver_set(world, monkeypatch, tmp_path / "b", d, models=("ecmwf",),
                           variables=["relative_humidity_2m"])
        ds2.store.variables = DR.variables_for("wind", ["relative_humidity_2m"])
        X2 = RT.training_table(q, d, start="2024-02-01", end="2024-02-03", drivers=ds2)
        assert X2["nwp_ecmwf_x_relative_humidity_2m"].notna().mean() > 0.9


class TestExtraInputs:
    def test_inputs_across_models_are_opt_in(self):
        import numpy as np
        import pandas as pd
        from app.forecasting import features as FT
        from app.forecasting.modules import solar
        F = pd.DataFrame({"ecmwf_kt": [0.9, 0.3, np.nan], "gfs_kt": [0.85, 0.5, 0.6], "elevation": [40, 40, 40]})
        e = FT.ensemble(F, solar, ["ecmwf", "gfs"])
        assert list(e["sky_class"]) == [2.0, 1.0, 1.0] and e["sky_clear_share"].iloc[0] == 1.0
        G = pd.concat([F, e], axis=1)
        assert "ens_mean" not in FT.columns(G, module=solar, models=["ecmwf", "gfs"], use=["ecmwf", "gfs"])
        cols = FT.columns(G, module=solar, models=["ecmwf", "gfs"], use=["ecmwf", "gfs"], add=["ensemble"])
        assert "ens_mean" in cols and "sky_class" not in cols
        # a model that drops one weather model cannot read inputs built from it
        assert "ens_mean" not in FT.columns(G, module=solar, models=["ecmwf", "gfs"], use=["ecmwf"], add=["ensemble"])

    def test_the_step_offers_them_against_the_model_as_it_is(self, world, tmp_path):
        mp = pytest.MonkeyPatch()
        mp.setattr(DR, "_http_get", world.http_get)
        mp.setattr(DR.time, "sleep", lambda s: None)
        try:
            jid = H.through_quality(client, world.frame())
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers", json=W.site(tmp_path, models=("ecmwf", "gfs")))
            assert r.status_code == 200, r.text
            H.approve_all(client, jid, "fc_drivers"); H.execute(client, jid, "fc_drivers")
            client.post(f"/api/v1/datasets/{jid}/stages/fc_split")
            H.approve_all(client, jid, "fc_split"); H.execute(client, jid, "fc_split")
            client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
            H.approve_all(client, jid, "fc_exp_target"); H.execute(client, jid, "fc_exp_target")
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_extra")
            assert r.status_code == 200, r.text
            labels = [c["params"]["change"]["spec"].get("add") for c in r.json()["cards"]]
            assert ["ensemble"] in labels and "day redraws" in r.json()["cards"][0]["finding"]
        finally:
            mp.undo()


class TestBackgroundWeather:
    def test_the_stage_runs_in_the_background_and_reports_progress(self, world, tmp_path):
        import threading
        pause = threading.Event().wait       # time.sleep is replaced below (the retry waits)
        mp = pytest.MonkeyPatch()
        mp.setattr(DR, "_http_get", world.http_get)
        mp.setattr(DR.time, "sleep", lambda s: None)
        try:
            jid = H.through_quality(client, world.frame())
            assert client.get(f"/api/v1/datasets/{jid}/stages/fc_drivers/progress").json()["state"] == "idle"
            r = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers/start", json=W.site(tmp_path))
            assert r.status_code == 200 and r.json()["state"] == "running"
            again = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers/start", json=W.site(tmp_path))
            assert again.status_code == 422                               # one at a time
            seen = set()
            for _ in range(600):
                p = client.get(f"/api/v1/datasets/{jid}/stages/fc_drivers/progress").json()
                seen.add(p["state"])
                if p["state"] != "running":
                    break
                pause(0.2)
            assert p["state"] == "done", p
            assert p["total"] > 100 and p["cards"] == 2
            assert len(H.cards(client, jid, "fc_drivers")) == 2
            bad = client.post(f"/api/v1/datasets/{jid}/stages/fc_drivers/start", json={"latitude": 999})
            for _ in range(100):
                p = client.get(f"/api/v1/datasets/{jid}/stages/fc_drivers/progress").json()
                if p["state"] != "running":
                    break
                pause(0.1)
            assert p["state"] == "failed" and "out of range" in p["error"]  # errors reach the page
        finally:
            mp.undo()
