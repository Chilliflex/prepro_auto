import numpy as np
import pandas as pd
import pytest
import prepro_auto


@pytest.mark.parametrize("action", ["impute_knn", "impute_mice"])
def test_multivariate_imputation_changes_only_selected_missing_cells(action):
    from app.preprocessing.imputation import apply_action

    frame = pd.DataFrame({
        "bath": [1.123456789, np.nan, 3.0, 2.0, 4.0],
        "price": [np.nan, 42.123456789, 60.0, 80.0, 100.0],
        "sqft": [600, 900, 1200, 1600, 2000],
        "empty_predictor": [np.nan] * 5,
    })
    out, _, _ = apply_action(frame, "bath", action)
    pd.testing.assert_frame_equal(out.drop(columns="bath"), frame.drop(columns="bath"))
    observed = frame["bath"].notna()
    pd.testing.assert_series_equal(out.loc[observed, "bath"], frame.loc[observed, "bath"])
    assert out["bath"].notna().all()


@pytest.mark.parametrize("action", ["impute_knn", "impute_mice"])
def test_multivariate_imputation_handles_nullable_counts(action):
    from app.preprocessing.imputation import apply_action

    frame = pd.DataFrame({"bath": pd.Series([1, None, 3, 2, 4], dtype="Int64"),
                          "sqft": [600, 900, 1200, 1600, 2000]})
    out, _, _ = apply_action(frame, "bath", action)
    assert out["bath"].notna().all()
    pd.testing.assert_series_equal(out["sqft"], frame["sqft"])


def test_export_predicts_from_original_house_units(tmp_path):
    import joblib
    from app.ml.inference import predict_records

    rng = np.random.default_rng(42)
    n = 120
    frame = pd.DataFrame({
        "location": np.tile(["Whitefield", "Electronic City", "Kothanur"], n // 3),
        "Bedroom": rng.integers(1, 5, n),
        "bath": rng.integers(1, 4, n),
        "total_sqft": rng.uniform(600, 2600, n),
    })
    frame["price"] = (10 + 0.04 * frame["total_sqft"]
                      + 3 * frame["Bedroom"] + 2 * frame["bath"])
    frame.loc[0, "bath"] = np.nan
    features = ["location", "Bedroom", "bath", "total_sqft"]
    trained = prepro_auto.train(frame, target="price", features=features,
                                problem="regression", models=["linear_regression"],
                                cv=3, mode="trusted", refit_on_full=False)
    records = [{"location": "Whitefield", "Bedroom": 2, "bath": 2,
                "total_sqft": 1200}]
    expected = 10 + 0.04 * 1200 + 3 * 2 + 2 * 2
    before = trained.predict(records)["predictions"]
    assert before[0] == pytest.approx(expected, abs=1.0)
    path = trained.export(tmp_path / "house_price.joblib")
    bundle = joblib.load(path)
    from app.core.config import settings
    assert bundle["meta"]["prepro_auto_version"] == settings.APP_VERSION
    after = predict_records(bundle, records)["predictions"]
    np.testing.assert_allclose(before, after)
    assert set(bundle["meta"]["feature_schema"]) == set(features)
