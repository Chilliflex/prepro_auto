"""
Every regression run now carries actual-vs-predicted ALONG the test rows
(`evaluation.over_rows`) — thinned as stated, metrics computed elsewhere on all
rows — and exports the chart as one offline .html even when it is not a
forecast run.
"""

import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.db.session import SessionLocal

client = TestClient(app)
API = "/api/v1"


def _job():
    rng = np.random.default_rng(5)
    n = 600
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": 3 * x1 - 2 * x2 + rng.normal(0, .3, n)})
    r = client.post(f"{API}/datasets/upload",
                    files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "tabular"})
    jid = r.json()["job_id"]
    client.post(f"{API}/datasets/{jid}/profile")
    return jid


def test_regression_run_carries_over_rows_and_exports_html():
    from app.ml.types import TrainSpec
    from app.services.ml_service import train_from_session, get_report_json
    import json
    jid = _job()
    db = SessionLocal()
    out = train_from_session(jid, TrainSpec(target="y", models=["linear"]), db,
                             training_mode="trusted")
    db.close()
    rep = json.loads(get_report_json(out["run_id"]))
    ev = rep["evaluation"]
    assert ev["kind"] == "regression" and ev["forecast_series"] is None
    rows = ev["over_rows"]
    n = ev["n_test"]
    assert len(rows["t"]) == len(rows["actual"]) == len(rows["predicted"]) == min(n, 256)
    assert rows["t"][0] == 0 and rows["t"][-1] == n - 1            # endpoints kept, in order
    assert rows["x_note"] == "test sample (split order; no chronological meaning)"
    hold = next(m for m in rep["leaderboard"] if m["model_id"] == rep["best_model_id"])["holdout"]
    assert {"mae", "rmse", "r2"} <= set(hold)                        # the tiles' numbers
    r = client.get(f"{API}/ml/runs/{out['run_id']}/export?fmt=forecast_html")
    assert r.status_code == 200
    text = r.content.decode("utf-8", errors="replace")
    assert "Plotly.newPlot" in text and "test rows in split order" in text
    assert '"mode": "markers"' in text
    assert "no chronological meaning" in text
    assert f"R² {round(hold['r2'], 4)}" in text
