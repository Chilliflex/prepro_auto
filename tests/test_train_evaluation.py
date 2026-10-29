"""
Phase 5 of training: evaluation.

The contract: the champion's evaluation detail — predicted-vs-actual points,
residual quantiles, confusion matrix, ROC/PR curves — is captured DURING the
run's single test read and stored with the run. Rendering is a replay; nothing
re-reads the test partition. Aggregates are computed on ALL test rows; only
point clouds are sampled, seeded and disclosed. The tests pin that the stored
numbers are the shipped model's numbers (identity against a recomputation),
that curves describe the declared event class, and that the payload survives
persistence and reaches every response that reports a run.
"""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import confusion_matrix

from app.main import app
from app.ml.evaluation import _SCATTER_CAP, build_evaluation
from app.ml.trainer import evaluate_champion, train, train_candidates
from app.ml.types import ProblemType, TrainSpec
from app.notebook import register_dataframe
from app.services import ml_service

client = TestClient(app)
API = "/api/v1"


def _reg_df(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": rng.normal(size=n),
                         "y": 3 * a + rng.normal(size=n)})


def _bin_df(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": rng.normal(size=n),
                         "y": np.where(a > 1.0, "event", "common")})


REG = dict(target="y", models=["linear"], cv_folds=3, refit_on_full=False)
BIN = dict(target="y", models=["logistic"], cv_folds=3, refit_on_full=False)


# ── regression detail ──────────────────────────────────────
class TestRegressionEvaluation:
    def test_exported_row_chart_keeps_stored_points_without_implying_time(self, monkeypatch):
        from app.services import plot_html_service
        art = train(_reg_df(n=150), TrainSpec(**REG))
        monkeypatch.setattr(ml_service, 'get_run', lambda rid: art)
        captured = {}
        def capture(title, subtitle, traces, layout, manifest):
            captured.update(traces=traces, layout=layout)
            return b'html'
        monkeypatch.setattr(plot_html_service, 'standalone_html', capture)
        assert ml_service.forecast_chart_html('test') == b'html'
        assert all(t['mode'] == 'markers' for t in captured['traces'])
        assert captured['traces'][0]['y'] == art.report.evaluation['over_rows']['actual']
        assert 'no chronological' in str(captured['layout']['xaxis']['title'])

    def test_points_are_the_shipped_models_predictions(self):
        runs = train_candidates(_reg_df(), TrainSpec(**REG))
        art = evaluate_champion(runs)
        ev = art.report.evaluation
        assert ev["kind"] == "regression"
        assert ev["n_test"] == len(runs.X_test)
        # identity: the stored predictions are what the shipped pipeline says
        pred = np.round(np.asarray(art.pipeline.predict(runs.X_test), float), 4)
        actual = np.round(pd.to_numeric(runs.y_test).to_numpy(float), 4)
        assert ev["points"]["predicted"] == list(pred[:len(ev["points"]["predicted"])]) \
            or len(ev["points"]["predicted"]) == ev["n_shown"]
        # unsampled case: exact match, in order
        if ev["n_shown"] == ev["n_test"]:
            assert ev["points"]["predicted"] == [round(float(v), 4) for v in pred]
            assert ev["points"]["actual"] == [round(float(v), 4) for v in actual]

    def test_residual_quantiles_are_ordered_and_computed_on_all_rows(self):
        art = train(_reg_df(), TrainSpec(**REG))
        r = art.report.evaluation["residuals"]
        assert r["q05"] <= r["q25"] <= r["median"] <= r["q75"] <= r["q95"]

    def test_identity_range_covers_both_series(self):
        art = train(_reg_df(), TrainSpec(**REG))
        ev = art.report.evaluation
        lo, hi = ev["identity_range"]
        pts = ev["points"]["actual"] + ev["points"]["predicted"]
        assert lo <= min(pts) and hi >= max(pts)

    def test_large_test_sets_are_sampled_and_disclosed(self):
        art = train(_reg_df(n=12_000), TrainSpec(**REG))
        ev = art.report.evaluation
        assert ev["n_test"] == 2400 and ev["n_shown"] == _SCATTER_CAP
        assert "2,000" in ev["sampling_note"] and "2,400" in ev["sampling_note"]
        assert "all rows" in ev["sampling_note"]

    def test_sampling_is_deterministic(self):
        a = train(_reg_df(n=12_000), TrainSpec(**REG)).report.evaluation
        b = train(_reg_df(n=12_000), TrainSpec(**REG)).report.evaluation
        assert a["points"] == b["points"]


# ── classification detail ──────────────────────────────────
class TestClassificationEvaluation:
    def test_confusion_matrix_is_the_shipped_models_on_all_test_rows(self):
        runs = train_candidates(_bin_df(), TrainSpec(**BIN))
        art = evaluate_champion(runs)
        ev = art.report.evaluation
        assert ev["kind"] == "binary"
        assert sum(map(sum, ev["confusion"])) == ev["n_test"] == len(runs.X_test)
        classes = list(art.pipeline.classes_)
        again = confusion_matrix(runs.y_test, art.pipeline.predict(runs.X_test),
                                 labels=classes)
        assert ev["confusion"] == [[int(v) for v in row] for row in again]
        assert ev["classes"] == [str(c) for c in classes]

    def test_per_class_support_sums_to_the_test_rows(self):
        art = train(_bin_df(), TrainSpec(**BIN))
        ev = art.report.evaluation
        assert sum(r["support"] for r in ev["per_class"]) == ev["n_test"]
        for r in ev["per_class"]:
            for k in ("precision", "recall", "f1"):
                assert 0.0 <= r[k] <= 1.0

    def test_curves_describe_the_declared_event_class(self):
        runs = train_candidates(_bin_df(), TrainSpec(**BIN))
        art = evaluate_champion(runs)
        ev = art.report.evaluation
        assert ev["positive_class"] == "event" == art.report.positive_class
        # PR's no-skill line is the EVENT prevalence in the test partition
        prev = float((np.asarray(runs.y_test) == "event").mean())
        assert ev["prevalence"] == round(prev, 4)       # stored at 4 dp
        fpr, tpr = ev["roc"]["fpr"], ev["roc"]["tpr"]
        assert fpr == sorted(fpr)                       # monotone
        assert min(fpr + tpr) >= 0.0 and max(fpr + tpr) <= 1.0
        assert fpr[0] == 0.0 and fpr[-1] == 1.0         # endpoints kept by thinning

    def test_tuned_threshold_is_echoed_with_its_provenance(self):
        art = train(_bin_df(), TrainSpec(**BIN, tune_threshold=True))
        ev = art.report.evaluation
        assert ev["decision_threshold"] == art.report.decision_threshold
        assert ev["threshold_tuned"] is True
        art2 = train(_bin_df(), TrainSpec(**BIN))
        assert art2.report.evaluation["decision_threshold"] == 0.5
        assert art2.report.evaluation["threshold_tuned"] is False

    def test_score_models_without_probabilities_still_get_curves(self):
        art = train(_bin_df(), TrainSpec(target="y", models=["ridge_classifier"],
                                         cv_folds=3, refit_on_full=False))
        ev = art.report.evaluation
        assert ev["score_kind"] == "decision score"
        assert "roc" in ev and "pr" in ev
        # a decision margin is not a probability — no threshold is claimed
        assert "decision_threshold" not in ev

    def test_multiclass_gets_matrix_and_table_not_curves(self):
        rng = np.random.default_rng(1)
        n = 900
        a = rng.normal(size=n)
        df = pd.DataFrame({"a": a, "b": rng.normal(size=n),
                           "y": np.where(a > 1, "hi", np.where(a < -1, "lo", "mid"))})
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        ev = art.report.evaluation
        assert ev["kind"] == "multiclass"
        assert len(ev["confusion"]) == 3
        assert "roc" not in ev and "pr" not in ev


# ── the payload reaches every surface and survives a restart ─
def _frame(n=900, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.gamma(3, 50, n), 2),
        "city": rng.choice([f"c{i}" for i in range(10)], n),
        "y": rng.choice([0, 1], n, p=[0.85, 0.15]),
    })


def _job(df=None):
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


MANUAL = {"target": "y", "models": ["logistic", "gaussian_nb"], "cv_folds": 3,
          "selection": "manual", "refit_on_full": False}


class TestEvaluationSurfaces:
    def test_pending_runs_carry_no_evaluation(self):
        b = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        assert "evaluation" not in b                    # nothing exists to show

    def test_select_response_carries_the_evaluation(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        b = client.post(f"{API}/ml/runs/{pend['run_id']}/select", json={}).json()
        ev = b["evaluation"]
        assert ev["kind"] == "binary"
        assert sum(map(sum, ev["confusion"])) == ev["n_test"]

    def test_one_shot_response_carries_the_evaluation(self):
        spec = {k: v for k, v in MANUAL.items() if k != "selection"}
        b = client.post(f"{API}/ml/train/session/{_job()}", json=spec).json()
        assert b["evaluation"]["kind"] == "binary"

    def test_report_and_persistence_keep_the_evaluation(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        rid = client.post(f"{API}/ml/runs/{pend['run_id']}/select", json={}).json()["run_id"]
        # fresh-process path: drop the in-memory cache, forcing the joblib reload
        ml_service._RUNS.pop(rid, None)
        rep = client.get(f"{API}/ml/runs/{rid}").json()
        assert rep["evaluation"]["kind"] == "binary"
        assert rep["positive_class"] == "1"
        assert rep["selected_by"] == "cv"

    def test_the_plotly_bundle_is_served_locally(self):
        r = client.get("/vendor/plotly.js")
        assert r.status_code == 200
        assert "javascript" in r.headers["content-type"]
        assert "plotly.js" in r.text[:300]              # the real bundle, not a stub
