"""
Missing-value analysis engine.

For every column with missing values, this decides:
  1. The MISSINGNESS MECHANISM:
       - MCAR (Missing Completely At Random): missingness unrelated to anything
       - MAR  (Missing At Random): missingness correlates with OTHER columns
       - MNAR (Missing Not At Random): missingness is informative itself
  2. A RECOMMENDED STRATEGY based on mechanism + missing rate + column type.

This is pure statistics + rules (no deep learning), exactly as the blueprint
prescribes for this stage. The output feeds DecisionCards that the human
reviews.

Strategy keys (returned as `recommendation`):
  - "drop_column"        : too much missing; suggest removing the column
  - "impute_knn"         : KNN imputation (low missing, mixed types)
  - "impute_mice"        : iterative regression imputation (complex MAR)
  - "impute_median"      : median fill (numeric, MCAR, simple)
  - "impute_mode"        : most-frequent fill (categorical/boolean)
  - "indicator_plus_fill": add was-missing flag + fill (MNAR)
  - "none"               : no missing values; nothing to do

Reference: Architect Blueprint, Stage 3 (Missing Values).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Thresholds (tunable). Documented inline so the logic is transparent.
_DROP_THRESHOLD = 0.60          # >60% missing -> recommend dropping
_LOW_MISSING = 0.10             # <10% missing -> KNN is a good cheap choice
_MAR_CORR_THRESHOLD = 0.15      # |corr| of missingness vs another column => MAR signal


def _is_numeric_type(refined_type: str) -> bool:
    return refined_type in ("numeric_continuous", "numeric_discrete", "currency", "percentage")


def _is_categorical_type(refined_type: str) -> bool:
    return refined_type in (
        "categorical_nominal", "categorical_ordinal", "boolean",
    )


def detect_mechanism(df: pd.DataFrame, column: str) -> tuple[str, str]:
    """
    Classify the missingness mechanism for one column.

    Returns (mechanism, reason) where mechanism is "MCAR" | "MAR" | "MNAR".

    Method (lightweight, explainable):
      - Build a boolean missingness indicator for the column.
      - Test whether that indicator correlates with any OTHER column.
        If it does -> MAR (missingness depends on observed data).
      - If not, check whether the column's own observed distribution suggests
        informative missingness (heavy skew / boundary clustering) -> MNAR.
      - Otherwise -> MCAR.

    This is a pragmatic proxy for Little's MCAR test that needs no extra deps
    and stays fully interpretable for the HITL card.
    """
    miss = df[column].isna()
    n_missing = int(miss.sum())
    if n_missing == 0:
        return "MCAR", "No missing values."

    # ── MAR check: does missingness correlate with other columns? ──
    other_cols = [c for c in df.columns if c != column]
    strongest_corr = 0.0
    strongest_col = None
    miss_int = miss.astype(int)
    # If the missingness indicator itself is constant (all or no rows missing),
    # correlation is undefined — skip the MAR check entirely.
    if miss_int.nunique() < 2:
        return "MCAR", "Missingness is constant; no relationship to test."

    for oc in other_cols:
        s = df[oc]
        # Encode the other column numerically for correlation.
        if pd.api.types.is_numeric_dtype(s):
            numeric_other = s
        else:
            # Use category codes for non-numeric columns.
            numeric_other = s.astype("category").cat.codes.replace(-1, np.nan)

        # Skip constant columns (zero variance) — corr is undefined and numpy
        # would emit a divide-by-zero warning.
        if numeric_other.nunique(dropna=True) < 2:
            continue

        with np.errstate(invalid="ignore", divide="ignore"):
            try:
                corr = miss_int.corr(numeric_other)
            except Exception:  # noqa: BLE001
                corr = np.nan
        if corr is not None and not np.isnan(corr) and abs(corr) > abs(strongest_corr):
            strongest_corr = corr
            strongest_col = oc

    if strongest_col is not None and abs(strongest_corr) >= _MAR_CORR_THRESHOLD:
        return (
            "MAR",
            f"Missingness correlates with '{strongest_col}' "
            f"(corr={strongest_corr:.2f}); missing depends on observed data.",
        )

    # ── MNAR check: is observed distribution heavily skewed / boundary-bound? ──
    observed = df[column].dropna()
    if pd.api.types.is_numeric_dtype(df[column]) and len(observed) > 10:
        skew = float(pd.to_numeric(observed, errors="coerce").skew())
        if abs(skew) > 2.0:
            return (
                "MNAR",
                f"No correlation with other columns, but observed values are "
                f"highly skewed (skew={skew:.1f}); missingness may be informative.",
            )

    return (
        "MCAR",
        "Missingness shows no relationship to other columns or to observed values.",
    )


def _conf(x: float) -> float:
    """Clamp a computed confidence into a sane, honest band.

    Nothing here is a calibrated probability — it is rule confidence scaled by
    the strength of the evidence — so it never claims certainty and never
    pretends a recommendation is a coin flip.

    The ceiling is 0.88, deliberately just below the 0.90 auto-approve
    threshold: imputing values and dropping a column both change data
    irreversibly, so this stage always asks a human, exactly as it did before
    these scores became data-driven."""
    return round(max(0.50, min(0.88, x)), 2)


def recommend_strategy(
    df: pd.DataFrame,
    column: str,
    refined_type: str,
    missing_rate: float,
) -> dict:
    """
    Produce a full recommendation for one column with missing values.

    Returns a dict ready to populate a DecisionCard:
      {
        mechanism, mechanism_reason,
        recommendation (action key), recommendation_label,
        confidence, business_impact,
        alternatives: [{action, label, risk}, ...],
        params: {...},
      }
    """
    mechanism, reason = detect_mechanism(df, column)

    # ── Too much missing -> drop ───────────────────────────
    if missing_rate > _DROP_THRESHOLD:
        # Barely past the 60% threshold: dropping is debatable (0.72). At 95%+
        # missing, the column is essentially empty and dropping is near-certain.
        conf = _conf(0.72 + 0.5 * (missing_rate - _DROP_THRESHOLD))
        return {
            "mechanism": mechanism,
            "mechanism_reason": reason,
            "recommendation": "drop_column",
            "recommendation_label": f"Drop column ({missing_rate:.0%} missing)",
            "confidence": conf,
            "business_impact": (
                f"This column is {missing_rate:.0%} empty. Imputing it would "
                "invent most of its values, which can mislead a model. Dropping "
                "is usually safer, but confirm it isn't business-critical."
            ),
            "alternatives": [
                {"action": "indicator_plus_fill", "label": "Keep: add was-missing flag + fill",
                 "risk": "Most values are synthetic; use with caution."},
                {"action": "none", "label": "Keep as-is (leave missing)",
                 "risk": "Downstream models may fail on nulls."},
            ],
            "params": {},
        }

    # ── MNAR -> indicator + fill (never silently impute) ───
    if mechanism == "MNAR":
        fill = "median" if _is_numeric_type(refined_type) else "mode"
        return {
            "mechanism": mechanism,
            "mechanism_reason": reason,
            "recommendation": "indicator_plus_fill",
            "recommendation_label": f"Add was-missing flag, then fill with {fill}",
            # The flag carries the most signal at moderate missingness; at a
            # trace amount there is little signal to preserve.
            "confidence": _conf(0.66 + 0.4 * min(missing_rate, 0.30)),
            "business_impact": (
                "Missing here appears informative (the fact a value is missing "
                "carries meaning). Adding a was-missing flag preserves that "
                "signal; silently imputing would erase it and bias the model."
            ),
            "alternatives": [
                {"action": f"impute_{fill}", "label": f"Just fill with {fill} (drop the signal)",
                 "risk": "Loses the informative-missingness signal."},
                {"action": "drop_column", "label": "Drop the column",
                 "risk": "Loses the column entirely."},
            ],
            "params": {"fill": fill},
        }

    # ── Categorical / boolean -> mode ──────────────────────
    if _is_categorical_type(refined_type):
        return {
            "mechanism": mechanism,
            "mechanism_reason": reason,
            "recommendation": "impute_mode",
            "recommendation_label": "Fill with most frequent value (mode)",
            # Mode fill is safest when little is missing; as the gap grows it
            # increasingly overweights the majority category.
            "confidence": _conf(0.88 - 0.35 * missing_rate),
            "business_impact": (
                "For categories, filling with the most common value is standard "
                "and low-risk at this missing rate."
            ),
            "alternatives": [
                {"action": "indicator_plus_fill", "label": "Add was-missing flag + mode",
                 "risk": "Adds a column; usually fine."},
                {"action": "drop_column", "label": "Drop the column", "risk": "Loses the column."},
            ],
            "params": {"fill": "mode"},
        }

    # ── Numeric, low missing -> KNN ────────────────────────
    if _is_numeric_type(refined_type) and missing_rate < _LOW_MISSING:
        return {
            "mechanism": mechanism,
            "mechanism_reason": reason,
            "recommendation": "impute_knn",
            "recommendation_label": "KNN imputation (k=5)",
            # Strongest when almost nothing is missing (plenty of complete
            # neighbours to borrow from); decays toward the 10% boundary.
            "confidence": _conf(0.90 - 0.8 * missing_rate),
            "business_impact": (
                "With little missing data, KNN borrows values from the most "
                "similar rows — usually more accurate than a flat median here."
            ),
            "alternatives": [
                {"action": "impute_median", "label": "Median fill (simpler, faster)",
                 "risk": "Ignores relationships between columns."},
                {"action": "impute_mice", "label": "MICE (iterative regression)",
                 "risk": "Slower; overkill at low missing rates."},
            ],
            "params": {"k": 5},
        }

    # ── Numeric, moderate missing (MAR or higher) -> MICE ──
    if _is_numeric_type(refined_type):
        return {
            "mechanism": mechanism,
            "mechanism_reason": reason,
            "recommendation": "impute_mice",
            "recommendation_label": "MICE (iterative regression imputation)",
            # MICE models columns from each other; the more that is missing,
            # the shakier those models get.
            "confidence": _conf(0.85 - 0.25 * missing_rate),
            "business_impact": (
                "With a moderate amount missing and dependence on other columns, "
                "MICE models each column from the others — more faithful than a "
                "single median fill."
            ),
            "alternatives": [
                {"action": "impute_median", "label": "Median fill (simple)",
                 "risk": "Ignores column relationships; can bias results."},
                {"action": "impute_knn", "label": "KNN imputation",
                 "risk": "Can be slow on large datasets."},
            ],
            "params": {},
        }

    # ── Fallback (e.g. free text / unknown) -> mode or none ─
    return {
        "mechanism": mechanism,
        "mechanism_reason": reason,
        "recommendation": "impute_mode",
        "recommendation_label": "Fill with most frequent value",
        # Ambiguous type: low confidence, lower still the more is missing.
        "confidence": _conf(0.60 - 0.2 * missing_rate),
        "business_impact": (
            "Type is ambiguous; mode fill is a safe default. Review if this "
            "column matters for your model."
        ),
        "alternatives": [
            {"action": "none", "label": "Leave missing", "risk": "Nulls may break models."},
            {"action": "drop_column", "label": "Drop the column", "risk": "Loses the column."},
        ],
        "params": {"fill": "mode"},
    }


def analyze_missing(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]:
    """
    Run missing-value analysis across all columns.

    Returns a list of recommendation dicts, ONE PER COLUMN THAT HAS MISSING
    VALUES (columns with zero missing are skipped — nothing to decide).
    Each dict also carries `column_name` and `missing_rate`.
    """
    results = []
    for col in profile_columns:
        name = col["name"]
        missing_rate = col.get("missing_rate", 0.0)
        if missing_rate <= 0:
            continue
        refined = col.get("refined_type") or col.get("semantic_type", "unknown")
        rec = recommend_strategy(df, name, refined, missing_rate)
        rec["column_name"] = name
        rec["missing_rate"] = missing_rate
        results.append(rec)
    return results
