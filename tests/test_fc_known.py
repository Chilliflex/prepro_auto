"""Known-ahead inputs: columns whose value for a period is known before it."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from app.main import app
from tests import fc_helpers as H

client = TestClient(app)


def with_schedule(days=230, seed=6) -> pd.DataFrame:
    """A series driven by a schedule nobody could guess from the readings: a
    random level for each 3-hour block, known in advance."""
    df = H.series(days=days, seed=seed)
    rng = np.random.default_rng(1)
    level = np.repeat(rng.uniform(-25, 25, len(df) // 3 + 1), 3)[: len(df)]
    df["schedule"] = level.round(2)
    df["power"] = (df["power"] + level).clip(1, 99).round(3)
    df["meter_copy"] = (df["power"] * 1.001).round(3)          # a measurement, not a forecast
    return df


class TestRunTable:
    def test_a_value_is_read_only_once_published(self):
        df = with_schedule(days=20)
        d = H.description(known_ahead={"schedule": 3.0})
        q = QL.quality_flags(QL.to_grid(df["ts"], df["power"], d), d, H.RULES)
        q["ka_schedule"] = QL.to_grid(df["ts"], df["schedule"], d)["value"].reindex(q.index)
        X = RT.training_table(q, d)
        lead_h = (X.index - pd.DatetimeIndex(X["issue"])) / pd.Timedelta(hours=1)
        assert X.loc[lead_h <= 3, "ka_schedule"].notna().all()
        assert X.loc[lead_h > 3, "ka_schedule"].isna().all()
        row = X[lead_h <= 3].iloc[5]
        assert row["ka_schedule"] == df.set_index("ts").loc[row.name, "schedule"]

    def test_known_any_time_ahead(self):
        df = with_schedule(days=20)
        d = H.description(known_ahead={"schedule": None})
        q = QL.quality_flags(QL.to_grid(df["ts"], df["power"], d), d, H.RULES)
        q["ka_schedule"] = QL.to_grid(df["ts"], df["schedule"], d)["value"].reindex(q.index)
        assert RT.training_table(q, d)["ka_schedule"].notna().all()


@pytest.fixture(scope="module")
def job():
    jid = H.through_quality(client, with_schedule())
    return jid


class TestKnownStage:
    def test_columns_must_be_named(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_known")
        assert r.status_code == 422 and "optional" in r.json()["detail"]
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_known", json={"columns": {"power": None}})
        assert r.status_code == 422

    def test_a_schedule_is_proposed_and_a_meter_copy_is_not(self, job):
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_known",
                        json={"columns": {"schedule": 24, "meter_copy": 24}})
        assert r.status_code == 200, r.text
        cards = {c["column_name"]: c for c in r.json()["cards"]}
        assert cards["schedule"]["recommendation"] == "fc_use_known"
        assert cards["meter_copy"]["recommendation"] == "fc_skip_known"
        assert "measurement" in cards["meter_copy"]["finding"]
        assert all(c["status"] == "pending" for c in cards.values())        # a person decides
        ev = client.get(f"/api/v1/decisions/{cards['schedule']['id']}/evidence").json()
        assert "ka_schedule" in ev["rows"][0]["values"]

    def test_the_input_reaches_the_model_and_helps(self, job):
        H.approve_all(client, job, "fc_known")
        r = H.execute(client, job, "fc_known")
        assert r.status_code == 200, r.text
        assert H.state(client, job)["description"]["known_ahead"] == {"schedule": 24}
        client.post(f"/api/v1/datasets/{job}/stages/fc_split")
        H.approve_all(client, job, "fc_split")
        H.execute(client, job, "fc_split")
        client.post(f"/api/v1/datasets/{job}/stages/fc_exp_target")
        H.approve_all(client, job, "fc_exp_target")
        H.execute(client, job, "fc_exp_target")
        r = client.post(f"/api/v1/datasets/{job}/stages/fc_exp_features")
        assert r.status_code == 200, r.text
        card = next(c for c in r.json()["cards"] if "schedule" in c["recommendation_label"]
                    + str(c["alternatives"]))
        assert card["recommendation_label"] == "Keep these inputs"        # it earns its place
