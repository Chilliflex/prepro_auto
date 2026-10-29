"""
Tests for contextual decision-card alternatives (app.services.decision_alternatives).

Locks in the five behaviours requested for the Clean section:
  1. Options are contextual (e.g. one-hot is NOT offered for high-cardinality columns).
  2. Every option carries its own confidence (0..1).
  3. The recommended action is always present and pinned to the engine confidence.
  4. Every option carries a crisp 'why' explanation.
  5. No "keep as-is" / "none" option appears (Skip covers that).
"""

from app.services.decision_alternatives import (
    missing_alternatives, outlier_alternatives, multivariate_outlier_alternatives,
    scaling_alternatives, encoding_alternatives, drop_only_alternatives,
)

ALL_BUILDERS_OUTPUT = []


def _assert_well_formed(alts, recommendation=None, rec_conf=None):
    assert isinstance(alts, list) and len(alts) >= 1
    actions = [a["action"] for a in alts]
    # (5) never a keep/none option
    assert "none" not in actions
    for a in alts:
        assert set(("action", "label", "confidence", "why")).issubset(a)
        assert 0.0 <= a["confidence"] <= 1.0          # (2) per-option confidence
        assert isinstance(a["why"], str) and a["why"]  # (4) crisp explanation
    if recommendation and recommendation != "none":
        assert recommendation in actions               # (3) recommended present
        if rec_conf is not None:
            rec = next(a for a in alts if a["action"] == recommendation)
            assert abs(rec["confidence"] - round(rec_conf, 2)) < 1e-6
            assert alts[0]["action"] == recommendation  # recommended sorted first


def test_missing_numeric_offers_imputers_not_none():
    alts = missing_alternatives("numeric_continuous", 0.05, "impute_knn", 0.88)
    _assert_well_formed(alts, "impute_knn", 0.88)
    assert "impute_knn" in [a["action"] for a in alts]
    assert "impute_mice" in [a["action"] for a in alts]


def test_missing_categorical_offers_mode():
    alts = missing_alternatives("categorical_nominal", 0.20, "impute_mode", 0.85)
    _assert_well_formed(alts, "impute_mode", 0.85)
    assert "impute_mode" in [a["action"] for a in alts]


def test_outlier_alternatives_cap_and_drop_only():
    alts = outlier_alternatives("data_error", 0.02, "cap_outliers", 0.78)
    _assert_well_formed(alts, "cap_outliers", 0.78)
    assert set(a["action"] for a in alts) == {"cap_outliers", "drop_outlier_rows"}


def test_multivariate_outlier_offers_drop_rows():
    alts = multivariate_outlier_alternatives(0.03, 0.65)
    _assert_well_formed(alts)
    assert alts[0]["action"] == "drop_outlier_rows"


def test_scaling_confidence_varies_with_skew():
    """A symmetric column should favour 'standard'; a skewed one should not."""
    sym = {a["action"]: a["confidence"]
           for a in scaling_alternatives(0.0, 0.0, "scale_standard", 0.92)}
    skewed = {a["action"]: a["confidence"]
              for a in scaling_alternatives(3.0, 0.0, "scale_yeojohnson", 0.83)}
    # (1)+(2): same option, different confidence depending on the data.
    assert sym["scale_standard"] > skewed["scale_standard"]


def test_encoding_high_cardinality_excludes_onehot():
    """(1) The core fix: a 81-category column must NOT offer one-hot."""
    alts = encoding_alternatives(81, is_ordinal=False, has_target=False,
                                 recommendation="encode_frequency", rec_confidence=0.72)
    actions = [a["action"] for a in alts]
    assert "encode_onehot" not in actions
    assert "encode_frequency" in actions
    _assert_well_formed(alts, "encode_frequency", 0.72)


def test_encoding_low_cardinality_offers_onehot():
    alts = encoding_alternatives(4, is_ordinal=False, has_target=False,
                                 recommendation="encode_onehot", rec_confidence=0.88)
    actions = [a["action"] for a in alts]
    assert "encode_onehot" in actions
    _assert_well_formed(alts, "encode_onehot", 0.88)


def test_encoding_target_only_when_target_present():
    no_target = encoding_alternatives(20, False, has_target=False,
                                      recommendation="encode_frequency", rec_confidence=0.75)
    with_target = encoding_alternatives(20, False, has_target=True,
                                        recommendation="encode_target", rec_confidence=0.78)
    assert "encode_target" not in [a["action"] for a in no_target]
    assert "encode_target" in [a["action"] for a in with_target]


def test_recommended_is_always_the_most_confident():
    """A skewed column: yeo-johnson scores high, but the recommended scaler must still lead."""
    alts = scaling_alternatives(3.0, 0.0, "scale_robust", 0.85)
    rec = next(a for a in alts if a["action"] == "scale_robust")
    assert all(rec["confidence"] >= a["confidence"] for a in alts)
    assert alts[0]["action"] == "scale_robust"


def test_drop_only_alternatives_shape():
    alts = drop_only_alternatives("redundant with X", 0.9)
    _assert_well_formed(alts)
    assert alts[0]["action"] == "drop_column"
