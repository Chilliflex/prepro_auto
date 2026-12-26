"""Several series in one model: partner rows are training rows only, scaled by
each series' size, cut at the same time as this series' rows, never scored."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import backtest as BT
from app.forecasting import folds as FD
from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from app.main import app
from tests import fc_helpers as H

client = TestClient(app)
PLAN = {"edges": ["2024-06-01", "2024-06-15", "2024-07-01"], "holdout_start": "2024-07-01",
        "holdout_end": "2024-07-18", "embargo_seconds": 12 * 3600.0, "inner_days": 14}


def frames_of(df, d):
    q = QL.quality_flags(QL.to_grid(df["ts"], df["power"], d), d, H.RULES)
    return BT.Frames(FD.before_holdout(RT.training_table(q, d), PLAN), d, PLAN)


@pytest.fixture(scope="module")
def pair():
    """Two series with the same shape; the partner is twice the size."""
    a = H.series(days=200, seed=3)
    b = H.series(days=200, seed=4)
    b["power"] = (b["power"] * 2).round(3)
    fa = frames_of(a, H.description())
    fb = frames_of(b, H.description(bound_max=2 * H.CAPACITY))
    fa.partners["b"] = fb
    return a, b, fa, fb


SPEC = {"target": "direct", "lead": "delivered"}


class TestPooledBacktest:
    def test_partner_rows_change_the_model_but_not_what_is_scored(self, pair):
        _, _, fa, _ = pair
        alone = BT.predict(SPEC, fa, {})
        pooled = BT.predict({**SPEC, "pool": ["b"]}, fa, {})
        scored = fa.fold_id >= 0
        assert np.isfinite(pooled[scored]).all()
        assert not np.allclose(alone[scored], pooled[scored])
        assert (np.isnan(pooled) == np.isnan(alone)).all()            # same rows forecast

    def test_partner_rows_after_the_cut_are_never_used(self, pair):
        a, b, fa, fb = pair
        p0 = BT.predict({**SPEC, "pool": ["b"]}, fa, {})
        # poison the partner's readings from the first test window on (the last training
        # runs' targets reach up to the window start, for every series alike)
        late = b.copy()
        late.loc[pd.to_datetime(late["ts"]) >= pd.Timestamp(PLAN["edges"][0]), "power"] = 1.0
        fa2 = frames_of(a, H.description())
        fa2.partners["b"] = frames_of(late, H.description(bound_max=2 * H.CAPACITY))
        f0 = fa.fold_id == 0
        p1 = BT.predict({**SPEC, "pool": ["b"]}, fa2, {})
        assert np.allclose(p0[f0], p1[f0])                             # fold 0 trains before the poison
        # control: poisoning before the cut does change fold 0
        early = b.copy()
        early.loc[pd.to_datetime(early["ts"]) < pd.Timestamp("2024-05-01"), "power"] = 1.0
        fa3 = frames_of(a, H.description())
        fa3.partners["b"] = frames_of(early, H.description(bound_max=2 * H.CAPACITY))
        p2 = BT.predict({**SPEC, "pool": ["b"]}, fa3, {})
        assert not np.allclose(p0[f0], p2[f0])

    def test_series_are_put_on_one_scale(self, pair):
        """The partner is the same kind of series at twice the size: divided by
        size, pooling it is like adding more rows of the same series, so the
        forecasts stay on this series' scale."""
        _, _, fa, _ = pair
        pooled = BT.predict({**SPEC, "pool": ["b"]}, fa, {})
        scored = fa.fold_id >= 0
        assert abs(np.nanmean(pooled[scored]) - np.nanmean(fa.y[scored])) < 5      # not doubled

    def test_an_unknown_partner_is_refused(self, pair):
        _, _, fa, _ = pair
        with pytest.raises(ValueError, match="not loaded"):
            BT.predict({**SPEC, "pool": ["zzz"]}, fa, {})


# ── through the API ──────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def jobs():
    a = H.through_quality(client, H.with_defects(H.series(days=230, seed=3)))
    b = H.through_quality(client, H.series(days=230, seed=8))
    r = client.post(f"/api/v1/datasets/{a}/stages/fc_split")
    assert r.status_code == 200, r.text
    H.approve_all(client, a, "fc_split")
    H.execute(client, a, "fc_split")
    client.post(f"/api/v1/datasets/{a}/stages/fc_exp_target")
    H.approve_all(client, a, "fc_exp_target")
    H.execute(client, a, "fc_exp_target")
    return a, b


class TestPoolStage:
    def test_compatible_series_are_proposed(self, jobs):
        a, b = jobs
        r = client.post(f"/api/v1/datasets/{a}/stages/fc_exp_pool")
        assert r.status_code == 422 and "dataset ids" in r.json()["detail"]      # nothing is scanned
        r = client.post(f"/api/v1/datasets/{a}/stages/fc_exp_pool", json={"partners": [b, "nope"]})
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert H.state(client, a)["log"] is not None
        mine = [c for c in cards if b in (c["params"]["change"]["spec"].get("pool") or [])]
        assert mine, [c["recommendation_label"] for c in cards]
        c = mine[0]
        assert "Also train on" in c["finding"] + c["recommendation_label"] + str(c["alternatives"])
        assert "day redraws" in c["finding"]
        assert "no dataset has this id" in H.state(client, a)["pool_refused"]["nope"]
        ev = client.get(f"/api/v1/decisions/{c['id']}/evidence").json()
        assert ev["rows"]

    def test_keeping_it_reaches_the_model_and_the_hold_out(self, jobs):
        a, b = jobs
        cards = [c for c in H.cards(client, a, "fc_exp_pool")
                 if b in (c["params"]["change"]["spec"].get("pool") or [])]
        alt = next(x for x in cards[0]["alternatives"] if x["action"] == "fc_keep_change")
        r = client.post(f"/api/v1/decisions/{cards[0]['id']}/override",
                        json={"action": "fc_keep_change", "params": alt.get("params") or {}})
        assert r.status_code == 200, r.text
        for c in H.cards(client, a, "fc_exp_pool"):
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/reject")
        r = H.execute(client, a, "fc_exp_pool")
        assert r.status_code == 200, r.text
        assert H.state(client, a)["spec"]["pool"] == [b]
        client.post(f"/api/v1/datasets/{a}/stages/fc_holdout")
        H.approve_all(client, a, "fc_holdout")
        r = H.execute(client, a, "fc_holdout")
        assert r.status_code == 200, r.text
        rows = {x["name"]: x for x in r.json()["forecast"]["holdout"]["first"]["table"]}
        assert rows["model"]["n"] > 0

    def test_a_different_period_is_not_offered(self, jobs):
        a, _ = jobs
        d30 = H.series(days=230, seed=5)
        d30 = d30.set_index("ts").resample("30min").mean().reset_index()
        jid = H.through_quality(client, d30)
        r = client.post(f"/api/v1/datasets/{a}/stages/fc_exp_pool", json={"partners": [jid, jobs[1]]})
        assert r.status_code == 200, r.text
        assert "different period" in H.state(client, a)["pool_refused"][jid]
        assert all(jid not in (c["params"]["change"]["spec"].get("pool") or []) for c in r.json()["cards"])
