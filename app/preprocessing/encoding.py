"""
Categorical encoding selection engine.

For each categorical/boolean/ordinal column, choose the right encoding strategy
based on cardinality and whether the column is ordinal. This directly consumes
the ordinal orders detected earlier (is_ordinal / ordinal_order in the profile,
e.g. Zomato "Rating text": Poor < Average < ... < Excellent).

Routing rules (from the blueprint, Stage 7):
  - boolean / 2 values        -> binary label encode (0/1)
  - ordinal (order known)     -> ordinal encode using the detected order
  - low cardinality (<= 10)   -> one-hot encode
  - medium cardinality (11-50)-> target encode (needs a target; else frequency)
  - high cardinality (> 50)   -> frequency / hashing encode
  - free text / identifier    -> skip (not a model feature as-is)

This module only RECOMMENDS; the executor applies the chosen encoding.
"""

from __future__ import annotations

import pandas as pd

_LOW_CARDINALITY = 10
_MEDIUM_CARDINALITY = 50

# Semantic types we consider "encodable categories".
_CATEGORICAL = {"categorical_nominal", "categorical_ordinal", "boolean"}


def recommend_encoding(
    series: pd.Series,
    column: dict,
    target_column: str | None = None,
) -> dict | None:
    """
    Recommend an encoding for one column. Returns a recommendation dict, or
    None if the column should not be encoded (free text, identifier, numeric).
    """
    name = column["name"]
    refined = column.get("refined_type") or column.get("semantic_type", "")
    is_ordinal = column.get("is_ordinal") or False
    ordinal_order = column.get("ordinal_order")

    # Only encode categorical-like columns.
    if refined not in _CATEGORICAL:
        return None

    n_unique = int(series.dropna().nunique())

    # ── Boolean / 2-value -> binary label ──────────────────
    if n_unique <= 2:
        return _rec(
            name, "encode_label", "Binary label encode (0/1)", 0.95,
            f"Only {n_unique} distinct value(s); a single 0/1 column is ideal.",
            {"mapping_kind": "binary"},
        )

    # ── Ordinal with a known order -> ordinal encode ───────
    if is_ordinal and ordinal_order:
        return _rec(
            name, "encode_ordinal",
            f"Ordinal encode using detected order ({len(ordinal_order)} levels)",
            0.90,
            f"Column is ordered: {' < '.join(map(str, ordinal_order[:5]))}"
            + ("..." if len(ordinal_order) > 5 else "")
            + ". Ordinal encoding preserves that ranking.",
            {"order": ordinal_order},
        )

    # ── Low cardinality -> one-hot ─────────────────────────
    if n_unique <= _LOW_CARDINALITY:
        # One-hot is clearest for a handful of categories; each extra category
        # adds a column and dilutes the case.
        # Ceiling 0.88 keeps one-hot below the auto-approve threshold, as before.
        onehot_conf = round(max(0.72, min(0.88, 0.90 - 0.015 * max(0, n_unique - 3))), 2)
        return _rec(
            name, "encode_onehot", f"One-hot encode ({n_unique} categories)", onehot_conf,
            f"{n_unique} unordered categories; one-hot avoids implying a false order.",
            {"max_categories": _LOW_CARDINALITY},
        )

    # ── Medium cardinality -> target (or frequency) ────────
    if n_unique <= _MEDIUM_CARDINALITY:
        if target_column:
            return _rec(
                name, "encode_target",
                f"Target (mean) encode ({n_unique} categories, smoothed)", 0.78,
                f"{n_unique} categories — too many for one-hot. Target encoding "
                "with additive smoothing shrinks rare-category means toward the "
                "global mean, curbing overfitting and target leakage.",
                {"target": target_column, "smoothing": 10},
            )
        return _rec(
            name, "encode_frequency", f"Frequency encode ({n_unique} categories)", 0.75,
            f"{n_unique} categories with no target provided; frequency encoding "
            "maps each category to how often it appears.",
            {},
        )

    # ── High cardinality -> frequency / hashing ────────────
    # 60 categories and 60,000 are different problems: confidence decays as
    # cardinality grows past the band edge (hashing/embeddings take over).
    hi_conf = round(max(0.55, 0.75 - 0.02 * (n_unique / 100.0)), 2)
    return _rec(
        name, "encode_frequency", f"Frequency encode (high cardinality: {n_unique})", hi_conf,
        f"{n_unique} distinct values — too many to one-hot. Frequency encoding "
        "keeps it to a single numeric column.",
        {"note": "Consider hashing/embedding for very high cardinality."},
    )


def _rec(name, action, label, conf, reason, params) -> dict:
    return {
        "column_name": name,
        "recommendation": action,
        "recommendation_label": label,
        "confidence": conf,
        "reason": reason,
        "params": params,
    }


def select_encodings(
    df: pd.DataFrame, profile_columns: list[dict], target_column: str | None = None,
) -> list[dict]:
    """Recommend encodings for every categorical-like column."""
    results = []
    for col in profile_columns:
        if col["name"] not in df.columns:
            continue
        rec = recommend_encoding(df[col["name"]], col, target_column)
        if rec:
            results.append(rec)
    return results
