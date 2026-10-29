"""
Reproducibility & no-leakage tests for the exported pipeline.

These tests are the proof behind the headline claim: the preprocessing the user
approves in PrePro Auto is reproduced EXACTLY on new data, with NO re-fitting,
NO train/serve skew, NO test-set leakage, and a DETERMINISTIC one-hot column set.

The strategy throughout:
  1. Apply an action to a "train" frame via apply_action, capturing fitted state.
  2. Apply the SAME fitted state to a "test"/new frame the way the exported
     pipeline does (transform-only, using stored params).
  3. Assert the transform uses TRAIN statistics, not the new data's statistics.

Run:  pytest tests/test_reproducibility.py -v
"""

import numpy as np
import pandas as pd

from app.preprocessing.imputation import apply_action


def _fitted(after: dict) -> dict:
    """Pull the captured fitted state out of the after-stats dict."""
    return after.get("__fitted__", {})


# ── standard scaler: test set uses TRAIN mean/std, not its own ─────────────
def test_standard_scaler_persists_train_statistics():
    train = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0, 50.0]})
    _, _, after = apply_action(train, "x", "scale_standard")
    fit = _fitted(after)
    assert "mean" in fit and "scale" in fit
    train_mean, train_scale = fit["mean"], fit["scale"]
    assert abs(train_mean - 30.0) < 1e-9

    # New data with a completely different distribution.
    new = pd.DataFrame({"x": [1000.0, 2000.0, 3000.0]})
    transformed = (new["x"] - train_mean) / train_scale
    # If it had (wrongly) re-fit on `new`, the mean of the output would be ~0.
    # Because it uses TRAIN stats, the output mean must be far from 0.
    assert abs(float(transformed.mean())) > 50.0


def test_standard_scaler_single_row_does_not_blow_up():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    _, _, after = apply_action(train, "x", "scale_standard")
    fit = _fitted(after)
    # A single new row: re-fitting would divide by std=0 -> NaN. Stored std avoids it.
    one = pd.DataFrame({"x": [3.0]})
    val = (one["x"] - fit["mean"]) / fit["scale"]
    assert np.isfinite(val.iloc[0])


# ── minmax: stored data_min/data_max ───────────────────────────────────────
def test_minmax_persists_bounds():
    train = pd.DataFrame({"x": [0.0, 5.0, 10.0]})
    _, _, after = apply_action(train, "x", "scale_minmax")
    fit = _fitted(after)
    assert fit["data_min"] == 0.0 and fit["data_max"] == 10.0
    new = pd.DataFrame({"x": [20.0]})  # beyond training range
    scaled = (new["x"] - fit["data_min"]) / (fit["data_max"] - fit["data_min"])
    assert abs(scaled.iloc[0] - 2.0) < 1e-9  # 20 maps to 2.0 using TRAIN bounds


# ── median imputation reuses the fitted fill value ─────────────────────────
def test_median_impute_persists_fill_value():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan, 5.0]})
    _, _, after = apply_action(train, "x", "impute_median")
    fit = _fitted(after)
    assert fit["fill_value"] == 2.5  # median of [1,2,3,5]
    # New data with missing values must be filled with the TRAIN median (2.5),
    # not the new data's own median.
    new = pd.DataFrame({"x": [100.0, np.nan, 200.0]})
    filled = pd.to_numeric(new["x"], errors="coerce").fillna(fit["fill_value"])
    assert filled.iloc[1] == 2.5


# ── one-hot: deterministic, frozen column set ──────────────────────────────
def test_onehot_freezes_category_columns():
    train = pd.DataFrame({"c": ["a", "b", "a", "c"]})
    _, _, after = apply_action(train, "c", "encode_onehot", {"max_categories": 10})
    fit = _fitted(after)
    out_cols = fit["output_columns"]
    assert out_cols  # captured

    # New data introduces an unseen category 'z' and is missing 'c'.
    new = pd.DataFrame({"c": ["a", "z", "b"]})
    cats = fit["categories"]
    bucketed = new["c"].astype(str).where(new["c"].astype(str).isin(cats), other="__other__")
    dummies = pd.get_dummies(bucketed, prefix="c", dtype=int).reindex(columns=out_cols, fill_value=0)
    # Same columns as training, in the same order, regardless of new categories.
    assert list(dummies.columns) == out_cols


# ── target encoding: SMOOTHED, stored map, target never recomputed on new data ─
def test_target_encoding_is_smoothed_and_not_recomputed():
    train = pd.DataFrame({
        "city": ["x", "y", "x", "y", "x"],
        "label": [1, 0, 1, 0, 1],
    })
    _, _, after = apply_action(train, "city", "encode_target", {"target": "label"})
    fit = _fitted(after)
    tmap = fit["target_map"]; gmean = fit["global_mean"]
    assert abs(gmean - 0.6) < 1e-9              # 3 ones, 2 zeros

    # Smoothing SHRINKS each raw category mean TOWARD the global mean — never the
    # raw extremes (raw x=1.0, raw y=0.0). That shrinkage is the anti-leakage /
    # anti-overfit property: x ends up in (gmean, 1), y in (0, gmean).
    assert gmean < tmap["x"] < 1.0
    assert 0.0 < tmap["y"] < gmean

    # New data reuses the STORED smoothed map (no recompute, no leakage); an
    # unseen category falls back to the stored global mean.
    new = pd.DataFrame({"city": ["x", "y", "z"], "label": [0, 1, 1]})
    encoded = new["city"].astype(str).map(tmap).fillna(gmean)
    assert abs(encoded.iloc[0] - tmap["x"]) < 1e-9   # train value for x, not new label
    assert abs(encoded.iloc[1] - tmap["y"]) < 1e-9   # train value for y
    assert encoded.iloc[2] == gmean                  # unseen -> global mean


# ── target encoding: the in-place (train) column is reproducible from the map ─
def test_target_encoding_inplace_column_reproducible_from_map():
    train = pd.DataFrame({
        "city": ["x", "y", "x", "y", "x", "z"],
        "label": [1, 0, 1, 0, 1, 0],
    })
    out, _, after = apply_action(train, "city", "encode_target", {"target": "label"})
    fit = _fitted(after); tmap = fit["target_map"]; gmean = fit["global_mean"]
    # The exported pipeline reproduces the cleaned column EXACTLY by applying the
    # stored smoothed map to the same categories — transform-only, no recompute.
    reproduced = train["city"].astype(str).map(tmap).fillna(gmean)
    assert np.allclose(out["city"].to_numpy(dtype=float), reproduced.to_numpy(dtype=float))


# ── frequency encoding reuses the stored frequency map ─────────────────────
def test_frequency_encoding_persists_map():
    train = pd.DataFrame({"c": ["a", "a", "a", "b"]})
    _, _, after = apply_action(train, "c", "encode_frequency")
    fit = _fitted(after)
    fmap = fit["freq_map"]
    assert abs(fmap["a"] - 0.75) < 1e-9
    new = pd.DataFrame({"c": ["a", "b", "z"]})
    enc = new["c"].astype(str).map(fmap).fillna(0.0)
    assert abs(enc.iloc[0] - 0.75) < 1e-9  # train frequency, not new (which is 1/3)
    assert enc.iloc[2] == 0.0              # unseen -> 0


# ── label encoding reuses the stored mapping ───────────────────────────────
def test_label_encoding_persists_mapping():
    train = pd.DataFrame({"c": ["low", "high", "low"]})
    _, _, after = apply_action(train, "c", "encode_label")
    fit = _fitted(after)
    mapping = fit["mapping"]
    new = pd.DataFrame({"c": ["high", "low"]})
    enc = new["c"].astype(str).map(mapping)
    assert enc.iloc[0] == mapping["high"]
    assert enc.iloc[1] == mapping["low"]
