"""
The chart kinds behind the Visualize & metrics section: multi-series time
line, share (donut) and cumulative distribution — including the guards that
keep each one honest.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
N = 700


@pytest.fixture(scope="module")
def jid():
    rng = pd.date_range("2024-01-01", periods=N, freq="15min")
    r = np.random.default_rng(4)
    df = pd.DataFrame({
        "ts": rng.astype(str),
        "avc": np.full(N, 5.0),
        "inj": np.clip(4 + r.normal(0, 1.2, N), 0, None).round(3),
        "tiny": np.clip(4 + r.normal(0, 1.2, N), 0, None).round(3) / 1000,
        "plant": r.choice(list("ABCDEFGHIJ"), N),
    })
    j = client.post("/api/v1/datasets/upload",
                    files={"file": ("v.csv", io.BytesIO(df.to_csv(index=False).encode()),
                                    "text/csv")}).json()["job_id"]
    client.post(f"/api/v1/datasets/{j}/profile")
    return j


def chart(j, spec):
    return client.post(f"/api/v1/datasets/{j}/viz/chart", json={"spec": spec})


class TestMultiLine:
    def test_several_series_share_one_axis(self, jid):
        d = chart(jid, {"kind": "multi_line", "x": "ts", "ys": ["avc", "inj"],
                        "agg": "mean"}).json()
        assert [s["name"] for s in d["series"]] == ["avc", "inj"]
        assert len(d["series"][0]["values"]) == len(d["labels"])
        assert d["stats"]["series"] == 2

    def test_incomparable_scales_are_called_out(self, jid):
        d = chart(jid, {"kind": "multi_line", "x": "ts", "ys": ["inj", "tiny"],
                        "agg": "mean"}).json()
        assert d["scale_note"] and "50×" in d["scale_note"]

    def test_comparable_scales_get_no_warning(self, jid):
        d = chart(jid, {"kind": "multi_line", "x": "ts", "ys": ["avc", "inj"],
                        "agg": "mean"}).json()
        assert d["scale_note"] is None

    def test_guards(self, jid):
        r = chart(jid, {"kind": "multi_line", "x": "ts", "ys": []})
        assert r.status_code == 422 and "at least one" in r.json()["detail"]
        r = chart(jid, {"kind": "multi_line", "x": "ts", "ys": ["avc"] * 7})
        assert r.status_code == 422 and "At most 6" in r.json()["detail"]
        r = chart(jid, {"kind": "multi_line", "x": "ts", "ys": ["nope"]})
        assert r.status_code == 422 and "not found" in r.json()["detail"]


class TestShare:
    def test_tail_is_folded_not_dropped(self, jid):
        d = chart(jid, {"kind": "share", "column": "plant", "top": 5}).json()
        assert len(d["labels"]) == 6 and d["labels"][-1].startswith("other")
        assert sum(d["values"]) == N              # the whole is still the whole
        assert abs(sum(d["percentages"]) - 100.0) < 0.05

    def test_no_fold_when_everything_fits(self, jid):
        d = chart(jid, {"kind": "share", "column": "plant", "top": 12}).json()
        assert not any(l.startswith("other") for l in d["labels"])
        assert sum(d["values"]) == N


class TestCdf:
    def test_reads_real_quantiles(self, jid):
        d = chart(jid, {"kind": "cdf", "column": "inj"}).json()
        assert d["y"][0] == 0.0 and d["y"][-1] == 100.0
        assert d["x"] == sorted(d["x"])            # monotone by construction
        assert d["stats"]["min"] <= d["stats"]["p50"] <= d["stats"]["max"]

    def test_non_numeric_refused(self, jid):
        r = chart(jid, {"kind": "cdf", "column": "plant"})
        assert r.status_code == 422
