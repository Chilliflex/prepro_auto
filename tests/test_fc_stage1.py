"""
Forecasting step 1: the dataset description and the quality flags.

What must hold:
  * a reading is never edited: flags and two cleaned copies are added;
  * clean_target may use hindsight, clean_input never does;
  * every planted defect is reported by its own rule, with the right counts;
  * every card has a confidence, a reason, alternatives and real rows;
  * nothing later runs until a person has confirmed the description.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import profile as PF
from app.forecasting import quality as QL
from app.forecasting.description import Description
from app.main import app
from tests import fc_helpers as H

client = TestClient(app)


@pytest.fixture(scope="module")
def defect_frame():
    return H.with_defects(H.series(days=60))


@pytest.fixture(scope="module")
def flagged(defect_frame):
    return QL.clean_series(defect_frame["ts"], defect_frame["power"], H.description(), H.RULES)


# ── description ──────────────────────────────────────────────────────────────
class TestDescription:
    def test_valid_and_confirmed_is_ready(self):
        H.description().require_ready()

    def test_unconfirmed_is_refused(self):
        d = H.description()
        d.confirmed = {}
        with pytest.raises(ValueError, match="not confirmed"):
            d.require_ready()

    @pytest.mark.parametrize("over, word", [
        ({"period_seconds": 0}, "period"),
        ({"delivered_from": 8, "delivered_to": 20}, "delivered"),
        ({"schedule_every_seconds": 5400.0}, "whole number of periods"),
        ({"bound_min": 10.0, "bound_max": 5.0}, "bounds"),
        ({"label": "middle"}, "label"),
        ({"shift_seconds": 100.0}, "shift"),
    ])
    def test_problems_are_named(self, over, word):
        assert any(word in p for p in H.description(**over).problems())

    def test_round_trip(self):
        d = H.description()
        assert Description.from_dict(d.to_dict()) == d


# ── grid and flags ───────────────────────────────────────────────────────────
class TestQuality:
    def test_readings_are_never_edited(self, defect_frame, flagged):
        raw = defect_frame.set_index("ts")["power"]
        on_grid = flagged["value"].dropna()
        assert np.array_equal(on_grid.to_numpy(), raw.reindex(on_grid.index).to_numpy())

    def test_gap_becomes_empty_periods(self, flagged):
        assert int(flagged["missing"].sum()) == 10
        assert flagged["clean_target"][flagged["missing"]].isna().all()

    def test_placeholder_target_needs_a_run_input_does_not(self, flagged):
        # 12 zeros in a row are a placeholder; two zeros are kept as a target ...
        assert int(flagged["placeholder_target"].sum()) == 12
        # ... but a live run cannot know a zero is not the start of a long run.
        assert int(flagged["placeholder_input"].sum()) == 14
        two = flagged.index[flagged["placeholder_input"] & ~flagged["placeholder_target"]]
        assert len(two) == 2 and (flagged.loc[two, "clean_target"] == 0).all()
        assert flagged.loc[two, "clean_input"].isna().all()

    def test_frozen_target_whole_run_input_from_nth(self, flagged):
        assert int(flagged["frozen_target"].sum()) == 6
        assert int(flagged["frozen_input"].sum()) == 3        # the 4th, 5th and 6th value
        run = flagged.index[flagged["frozen_target"]]
        assert flagged.loc[run[:3], "clean_input"].notna().all()

    def test_bounds_flag_and_clip(self, flagged):
        assert int(flagged["out_of_bounds"].sum()) == 1
        assert flagged["clean_target"][flagged["out_of_bounds"]].isna().all()
        neg = flagged.index[flagged["value"] < 0]
        assert len(neg) == 1 and flagged.loc[neg[0], "clean_target"] == 0.0   # clipped, kept

    def test_input_flags_never_look_ahead(self, defect_frame):
        """Truncating the series at any time must not change an input flag
        before that time. Target flags are allowed to change (hindsight)."""
        d = H.description()
        full = QL.clean_series(defect_frame["ts"], defect_frame["power"], d, H.RULES)
        for cut in (102, 301, 502, 800):
            part = defect_frame.iloc[:cut]
            q = QL.clean_series(part["ts"], part["power"], d, H.RULES)
            a = full.loc[q.index, "clean_input"].to_numpy()
            assert np.array_equal(a, q["clean_input"].to_numpy(), equal_nan=True), cut
        part = defect_frame.iloc[:102]                         # 2 of the 12 zeros seen
        q = QL.clean_series(part["ts"], part["power"], d, H.RULES)
        assert not q["placeholder_target"].any() and full["placeholder_target"].any()

    def test_scope_decides_which_copy_loses_the_values(self, defect_frame):
        rules = [{"rule": "placeholder", "value": 0.0, "run": 4, "scope": "target"}]
        q = QL.clean_series(defect_frame["ts"], defect_frame["power"], H.description(), rules)
        hit = q["placeholder_target"]
        assert q.loc[hit, "clean_target"].isna().all()
        assert q.loc[hit, "clean_input"].notna().all()
        off = QL.clean_series(defect_frame["ts"], defect_frame["power"], H.description(),
                              [{"rule": "placeholder", "value": 0.0, "run": 4, "scope": "off"}])
        assert not off["placeholder_target"].any()

    def test_grid_units_shift_and_duplicates(self):
        t = pd.to_datetime(["2024-01-01 00:15:07", "2024-01-01 00:30:00",
                            "2024-01-01 00:30:40", "2024-01-01 01:00:00"])
        d = H.description(period_seconds=900.0, unit_factor=4.0, shift_seconds=-900.0,
                          schedule_every_seconds=3600.0)
        g = QL.to_grid(t, [1.0, 2.0, 3.0, 4.0], d)
        # floored to the quarter hour, moved back one period, later reading wins, MWh -> MW
        assert g.loc["2024-01-01 00:00", "value"] == 4.0
        assert g.loc["2024-01-01 00:15", "value"] == 12.0
        assert np.isnan(g.loc["2024-01-01 00:30", "value"])
        assert g.loc["2024-01-01 00:45", "value"] == 16.0


# ── proposals ────────────────────────────────────────────────────────────────
class TestProposals:
    def test_period(self, defect_frame):
        p = PF.propose_period(defect_frame["ts"])
        assert p["value"] == 3600.0 and p["confidence"] >= 0.9

    def test_units_energy_per_period(self):
        mw = H.series(days=30)["power"]
        p = PF.propose_units(mw / 4.0, 900.0, capacity=H.CAPACITY)       # MWh per 15 min
        assert p["value"] == 4.0 and p["units"] == "energy per period"
        same = PF.propose_units(mw, 900.0, capacity=H.CAPACITY)
        assert same["value"] == 1.0
        unknown = PF.propose_units(mw, 900.0, capacity=None)
        assert unknown["value"] == 1.0 and unknown["confidence"] <= 0.5

    def test_label_shift_is_measured_from_a_driver(self):
        df = H.series(days=40)
        driver = df["power"] * 0.9 + 3
        late = df["power"].shift(1)            # each value labelled one period late
        p = PF.propose_label(late, 3600.0, driver)
        assert p["value"] == {"label": "end", "shift_seconds": -3600.0}
        none = PF.propose_label(df["power"], 3600.0, None)
        assert none["value"]["shift_seconds"] == 0.0 and none["confidence"] <= 0.5

    def test_arrival_delay_measured_or_floor(self):
        df = H.series(days=10)
        arrival = df["ts"] + pd.Timedelta(minutes=85)
        p = PF.propose_arrival_delay(df["ts"], 3600.0, arrival)
        assert p["value"] == 7200.0                                    # rounded up to periods
        q = PF.propose_arrival_delay(df["ts"], 3600.0, None)
        assert q["confidence"] == PF.FLOOR and "cannot be measured" in q["finding"]

    def test_delivery_is_never_guessed_with_confidence(self):
        assert PF.propose_delivery(3600.0)["confidence"] == PF.FLOOR
        assert PF.propose_delivery(3600.0, H.DELIVERY)["value"]["horizon_steps"] == 12


# ── the stages through the API ───────────────────────────────────────────────
class TestDescribeStage:
    def test_cards_need_a_person_and_carry_evidence(self, defect_frame):
        jid = H.upload(client, defect_frame)
        r = H.describe(client, jid)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["cards_created"] == 7 and body["auto_approved"] == 0
        for c in body["cards"]:
            assert 0.30 <= c["confidence"] <= 0.95 and c["finding"] and c["business_impact"]
            assert c["alternatives"][0]["action"] == c["recommendation"]
            ev = client.get(f"/api/v1/decisions/{c['id']}/evidence").json()
            assert ev["available"] and ev["rows"], c["recommendation"]
            assert "power" in ev["rows"][0]["values"]

    def test_later_stages_refuse_until_confirmed(self, defect_frame):
        jid = H.upload(client, defect_frame)
        assert client.post(f"/api/v1/datasets/{jid}/stages/fc_quality").status_code == 422
        H.describe(client, jid)
        # one card approved only: the description is saved but not ready
        first = H.cards(client, jid, "fc_describe")[0]
        client.post(f"/api/v1/decisions/{first['id']}/approve")
        r = H.execute(client, jid, "fc_describe").json()
        assert r["applied"] == 1 and r["skipped_pending"] == 6
        assert H.state(client, jid)["description_ready"] is False
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
        assert r.status_code == 422 and "not confirmed" in r.json()["detail"]

    def test_override_sets_the_chosen_value(self, defect_frame):
        jid = H.upload(client, defect_frame)
        H.describe(client, jid)
        for c in H.cards(client, jid, "fc_describe"):
            if c["recommendation"] == "fc_set_arrival_delay":
                alt = next(a for a in c["alternatives"] if a["params"]["value"] == 7200.0)
                client.post(f"/api/v1/decisions/{c['id']}/override",
                            json={"action": alt["action"], "params": alt["params"]})
            else:
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        assert H.execute(client, jid, "fc_describe").status_code == 200
        s = H.state(client, jid)
        assert s["description_ready"] is True
        d = s["description"]
        assert d["arrival_delay_seconds"] == 7200.0 and d["bound_max"] == H.CAPACITY
        assert d["horizon_steps"] == 12 and d["delivered_from"] == 6
        assert d["confirmed"]["arrival_delay_seconds"]["by"] == "overridden"

    def test_tabular_jobs_are_refused(self, defect_frame):
        import io
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("s.csv", io.BytesIO(defect_frame.to_csv(index=False).encode()),
                                        "text/csv")})
        r = client.post(f"/api/v1/datasets/{r.json()['job_id']}/stages/fc_describe", json={})
        assert r.status_code == 422


class TestQualityStage:
    @pytest.fixture(scope="class")
    def job(self, defect_frame):
        jid = H.upload(client, defect_frame)
        H.describe(client, jid)
        H.approve_all(client, jid, "fc_describe")
        H.execute(client, jid, "fc_describe")
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
        assert r.status_code == 200, r.text
        return jid

    def test_each_planted_defect_has_its_card(self, job):
        by_rule = {}
        for c in H.cards(client, job, "fc_quality"):
            rule = (c["params"].get("rule") or {}).get("rule", c["recommendation"])
            by_rule[rule] = c
        assert by_rule["missing"]["params"]["issue_count"] == 10
        assert by_rule["placeholder"]["params"]["issue_count"] == 12
        assert by_rule["placeholder"]["params"]["rule"]["value"] == 0.0
        assert by_rule["frozen"]["params"]["issue_count"] == 6
        assert by_rule["bounds"]["params"]["issue_count"] == 1
        # the judgement calls are left to a person
        assert by_rule["placeholder"]["status"] == "pending"
        assert by_rule["frozen"]["status"] == "pending"

    def test_evidence_shows_the_run_and_its_neighbours(self, job):
        c = next(c for c in H.cards(client, job, "fc_quality")
                 if (c["params"].get("rule") or {}).get("rule") == "placeholder")
        ev = client.get(f"/api/v1/decisions/{c['id']}/evidence").json()
        vals = [r["values"]["value"] for r in ev["rows"]]
        flags = [r["values"]["placeholder_target"] for r in ev["rows"]]
        assert ev["sample_kind"] == "issue" and ev["matching_rows"] == 12
        assert True in flags and False in flags          # the run and rows around it
        assert 0.0 in vals and any(v not in (0.0, None) for v in vals)

    def test_execute_refuses_with_pending_cards(self, job):
        r = H.execute(client, job, "fc_quality")
        assert r.status_code == 422 and "pending" in r.json()["detail"]

    def test_execute_adds_columns_and_keeps_the_target(self, job, defect_frame):
        H.approve_all(client, job, "fc_quality")
        r = H.execute(client, job, "fc_quality")
        assert r.status_code == 200, r.text
        from tests.test_ts_cleaning import active_frame
        out = active_frame(job)            # the Time Index stage added the 10 empty grid rows
        kept = out.dropna(subset=["power"])
        assert np.allclose(kept["power"].to_numpy(), defect_frame["power"].to_numpy())
        assert int(out["power__fc_placeholder_target"].sum()) == 12
        assert int(out["power__fc_frozen_input"].sum()) == 3
        assert out["power__fc_clean_target"].isna().sum() == 12 + 6 + 1 + 10
        s = H.state(client, job)
        assert s["quality_executed"] and s["quality_summary"]["missing"] == 10
        assert {r["rule"] for r in s["rules"]} == {"missing", "placeholder", "frozen", "bounds"}

    def test_a_rule_can_be_limited_or_switched_off(self, defect_frame):
        jid = H.upload(client, defect_frame)
        H.describe(client, jid)
        H.approve_all(client, jid, "fc_describe")
        H.execute(client, jid, "fc_describe")
        client.post(f"/api/v1/datasets/{jid}/stages/fc_quality")
        for c in H.cards(client, jid, "fc_quality"):
            rule = (c["params"].get("rule") or {}).get("rule")
            if rule == "placeholder":
                alt = next(a for a in c["alternatives"] if a["params"]["rule"]["scope"] == "off")
                client.post(f"/api/v1/decisions/{c['id']}/override",
                            json={"action": alt["action"], "params": alt["params"]})
            elif c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        assert H.execute(client, jid, "fc_quality").status_code == 200
        s = H.state(client, jid)
        assert s["quality_summary"]["placeholder_target"] == 0
