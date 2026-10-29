"""
Tests for the group-aggregate feature preset (op_group_aggregate).

This is the in-browser feature-engineering op that previously forced users to
drop to a notebook (the expression sandbox blocks groupby .transform()).
"""

import numpy as np
import pandas as pd
import pytest

from app.preprocessing.transforms import apply_preset, apply_batch, TransformError


def _df():
    return pd.DataFrame({
        "location": ["A", "A", "B", "B", "B"],
        "price": [100.0, 200.0, 50.0, 50.0, 200.0],
        "rooms": [1, 2, 1, 1, 3],
    })


def test_group_mean_broadcasts_back():
    df, summary = apply_preset(_df(), "group_aggregate",
                               {"group_by": "location", "value_column": "price", "agg": "mean"})
    assert "price_mean_by_location" in df.columns
    # A -> (100+200)/2 = 150 ; B -> (50+50+200)/3 = 100
    assert df.loc[df["location"] == "A", "price_mean_by_location"].tolist() == [150.0, 150.0]
    assert df.loc[df["location"] == "B", "price_mean_by_location"].iloc[0] == pytest.approx(100.0)
    assert len(df) == 5  # row count unchanged (broadcast, not collapse)


def test_group_count_and_custom_name():
    df, _ = apply_preset(_df(), "group_aggregate",
                         {"group_by": "location", "value_column": "price",
                          "agg": "count", "new_name": "n_in_location"})
    assert df["n_in_location"].tolist() == [2, 2, 3, 3, 3]


def test_multi_column_group_by_via_comma_string():
    df, _ = apply_preset(_df(), "group_aggregate",
                         {"group_by": "location, rooms", "value_column": "price", "agg": "max"})
    assert "price_max_by_location_rooms" in df.columns


def test_unknown_agg_rejected():
    with pytest.raises(TransformError):
        apply_preset(_df(), "group_aggregate",
                     {"group_by": "location", "value_column": "price", "agg": "bogus"})


def test_missing_column_rejected():
    with pytest.raises(TransformError):
        apply_preset(_df(), "group_aggregate",
                     {"group_by": "nope", "value_column": "price", "agg": "mean"})


def test_works_through_batch_endpoint():
    df, summaries = apply_batch(_df(), [
        {"operation": "group_aggregate",
         "params": {"group_by": "location", "value_column": "price", "agg": "mean"}},
    ])
    assert summaries[0]["operation"] == "group_aggregate"
    assert "price_mean_by_location" in df.columns
