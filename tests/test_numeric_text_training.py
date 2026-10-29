"""Regression tests for the square-footage/category information loss."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from app.ml.candidates import dataset_traits
from app.ml.encoders import finisher_layout
from app.ml.trainer import build_finisher
from app.ml.types import ProblemType


def test_numeric_text_uses_magnitude_and_training_only_imputation():
    train = pd.DataFrame({'area': ['100', '200', '300'] * 20 + ['bad']})
    prep = build_finisher(train).fit(train)
    test = pd.DataFrame({'area': ['100', '300', 'bad', '9999', 'inf']})
    result = prep.transform(test).ravel()
    assert result[1] > result[0]  # Equal-frequency values must remain different.
    assert result[2] == result[4] == 0  # TRAIN median, not test statistics.
    assert result[3] > result[1]
    assert clone(prep).fit(train).get_feature_names_out().tolist() == ['area']


def test_repeated_categories_preserve_identity_and_near_unique_text_stays_bounded():
    frame = pd.DataFrame({'location': [f'place{i % 40}' for i in range(400)],
                          'id': [f'id{i}' for i in range(400)],
                          'code': ['001', '002'] * 200})
    layout = finisher_layout(frame)
    assert layout['bounded_cat'] == ['location']
    assert layout['freq'] == ['id']
    assert 'code' in layout['cat']
    prep = build_finisher(frame).fit(frame)
    out = prep.transform(frame.iloc[:2])
    assert not np.array_equal(out[0], out[1])
    assert np.isfinite(prep.transform(pd.DataFrame({'location': ['new'], 'id': ['new'], 'code': ['009']}))).all()
    traits = dataset_traits(frame, pd.Series(np.arange(400)), ProblemType.REGRESSION)
    assert traits['expanded_width'] == out.shape[1]


def test_category_expansion_caps_rare_levels_and_respects_memory_budget():
    frame = pd.DataFrame({'location': [f'place{i % 300}' for i in range(900)]})
    assert build_finisher(frame).fit_transform(frame).shape[1] == 256
    large = pd.DataFrame({'category': [f'c{i % 100}' for i in range(110_000)]})
    assert finisher_layout(large)['freq'] == ['category']
