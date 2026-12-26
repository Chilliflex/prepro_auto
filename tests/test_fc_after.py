"""After the model: bias corrections and P10/P90 ranges from verified errors only."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import after as AF
from app.main import app
from tests import fc_helpers as H

client = TestClient(app)


def timeline(days=40, bias=5.0, seed=0):
    """Two runs a day forecasting 12 hourly periods; the forecast is `bias` too low."""
    rng = np.random.default_rng(seed)
    issue = np.repeat(pd.date_range("2024-03-01", periods=days * 2, freq="12h"), 12)
    block = issue + pd.to_timedelta(np.tile(np.arange(12), days * 2), unit="h")
    y = 50 + 10 * np.sin(np.arange(len(block)) / 5) + rng.normal(0, 2, len(block))
    return pd.DatetimeIndex(issue), pd.DatetimeIndex(block), y, y - bias + rng.normal(0, 2, len(block))


class TestBias:
    @pytest.mark.parametrize("method", AF.METHODS)
    def test_a_steady_bias_is_removed(self, method):
        issue, block, y, p = timeline()
        d = H.description(bound_max=200.0)
        hist = AF.History(block, y, {"p": p}, d)
        pc, used = AF.bias_corrected(issue, block, p, hist, d, method, 14)
        late = block >= block[0] + pd.Timedelta(days=10)
        assert abs(np.mean(y[late] - p[late])) > 4
        assert abs(np.mean(y[late] - pc[late])) < 1
        assert np.isnan(used[:24]).all()                    # no verified history yet: unchanged

    def test_only_errors_verified_before_the_forecast_are_read(self):
        issue, block, y, p = timeline()
        d = H.description(bound_max=200.0)       # 1 h period, 1 h arrival delay
        hist = AF.History(block, y, {"p": p}, d)
        pc, _ = AF.bias_corrected(issue, block, p, hist, d, "offset", 14)
        t = issue[600]
        y2 = y.copy()
        y2[block + pd.Timedelta(hours=2) > t] += 100          # change every error not verified by t
        pc2, _ = AF.bias_corrected(issue, block, p, AF.History(block, y2, {"p": p}, d), d, "offset", 14)
        assert np.allclose(pc[issue <= t], pc2[issue <= t])
        y3 = y.copy()
        y3[(block + pd.Timedelta(hours=2) <= t) & (block > t - pd.Timedelta(days=3))] += 100   # control
        pc3, _ = AF.bias_corrected(issue, block, p, AF.History(block, y3, {"p": p}, d), d, "offset", 14)
        assert not np.allclose(pc[issue == t], pc3[issue == t])

    def test_outage_days_do_not_move_the_ratio(self):
        issue, block, y, p = timeline(bias=0.0)
        y = y * 1.1
        d = H.description(bound_max=200.0)
        y_out = y.copy()
        y_out[(block >= "2024-03-20") & (block < "2024-03-22")] = 1.0      # two days of outage
        a, _ = AF.bias_corrected(issue, block, p, AF.History(block, y, {"p": p}, d), d, "ratio", 14)
        b, _ = AF.bias_corrected(issue, block, p, AF.History(block, y_out, {"p": p}, d), d, "ratio", 14)
        late = block >= "2024-03-25"
        assert np.allclose(a[late], b[late], rtol=0.02)


class TestRanges:
    def test_calibration_brings_coverage_to_ten_percent(self):
        issue, block, y, p = timeline(days=60, bias=0.0, seed=2)
        d = H.description(bound_max=200.0)
        q10, q90 = p - 0.5, p + 0.5                          # far too narrow
        hist = AF.History(block, y, {"lo": q10, "hi": q90}, d)
        lo, hi = AF.calibrated_ranges(issue, q10, q90, p, hist)
        late = block >= block[0] + pd.Timedelta(days=31)
        s = AF.range_scores(y[late], lo[late], hi[late])
        assert 0.06 < s["below_p10"] < 0.15 and 0.06 < s["above_p90"] < 0.15
        assert (lo <= p).all() and (hi >= p).all()


@pytest.fixture(scope="module")
def job():
    jid = H.through_split(client, H.with_defects(H.series(days=230)))
    client.post(f"/api/v1/datasets/{jid}/stages/fc_exp_target")
    H.approve_all(client, jid, "fc_exp_target")
    H.execute(client, jid, "fc_exp_target")
    return jid


class TestAfterStage:
    def test_cards_for_each_correction_and_the_ranges(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_after")
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert len(cards) == 4 and all(c["status"] == "pending" for c in cards)
        rng = next(c for c in cards if c["recommendation"] == "fc_set_ranges")
        cal = rng["params"]["numbers"]["calibrated"]
        assert 0.04 < cal["below_p10"] < 0.18 and 0.04 < cal["above_p90"] < 0.18
        assert "day redraws" in cards[0]["finding"]

    def test_approved_corrections_reach_the_hold_out(self, job):
        for c in H.cards(client, job, "fc_after"):
            alt = next(a for a in c["alternatives"] if a["action"] in ("fc_set_bias", "fc_set_ranges")
                       and (a["params"].get("bias") or a["params"].get("ranges")))
            client.post(f"/api/v1/decisions/{c['id']}/override", json={"action": alt["action"], "params": alt["params"]})
        r = H.execute(client, job, "fc_after")
        assert r.status_code == 200, r.text
        after = H.state(client, job)["after"]
        assert after["bias"]["method"] in AF.METHODS and after["coverage"]["n"] > 0
        client.post(f"/api/v1/datasets/{job}/stages/fc_holdout")
        H.approve_all(client, job, "fc_holdout")
        r = H.execute(client, job, "fc_holdout")
        assert r.status_code == 200, r.text
        latest = r.json()["forecast"]["holdout"]["latest"]
        names = {x["name"] for x in latest["table"]}
        assert {"baseline", "model", "model, corrected"} <= names
        assert latest["ranges"]["n"] > 0

    def test_a_model_is_needed_first(self):
        jid = H.through_split(client, H.series(days=230, seed=9))
        r = client.post(f"/api/v1/datasets/{jid}/stages/fc_after")
        assert r.status_code == 422
