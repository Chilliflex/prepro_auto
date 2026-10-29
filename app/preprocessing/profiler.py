"""
Statistical profiler.

Takes a DataFrame and produces the full profile that drives the rest of the
pipeline. For each column:
  - semantic type (from type_inference)
  - missing count + missing rate
  - uniqueness
  - distribution stats for numeric columns (mean/median/std/min/max/skew/kurtosis)
  - top values for categorical columns

It also computes an overall dataset QUALITY SCORE (0-100), a single number a
developer can glance at to gauge how clean the dataset is before preprocessing.

Reference: Architect Blueprint, Layer 2 (Profiler).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.preprocessing.type_inference import infer_column_type, SemanticType
from app.preprocessing.semantics import enrich_column, enrich_columns_with_llm


def _safe_float(x: Any) -> float | None:
    try:
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6)
    except (ValueError, TypeError):
        return None


def _outlier_rate(s: pd.Series) -> float | None:
    """
    Share of values beyond the 1.5×IQR fence, with the fence measured on the
    data MINUS any dominant point mass.

    That exclusion is the whole point. Imputation piles one value (the median,
    the mode) onto a large share of the rows; a fence taken from those rows
    collapses toward the spike and starts calling the untouched tails outliers.
    Scored that way the number would DROP after a successful missing-value
    clean — the fence would be an artifact of the cleaning rather than a
    property of the data. Ignoring the spike when measuring SPREAD (while still
    testing every row against the resulting fence) keeps the measure comparable
    across versions, and leaves a genuine outlier population fully visible.

    Returns None when the notion does not apply — too few distinct values, or no
    spread — so the caller can leave the column out of the average rather than
    score it a misleading zero.
    """
    if s.nunique() < 20:        # discrete/low-cardinality: fences are noise
        return None
    counts = s.value_counts()
    spread_src = s
    if len(counts) and counts.iloc[0] / len(s) > 0.15:
        # One value dominates — almost always an imputation fill. Measure the
        # spread of everything else.
        spread_src = s[s != counts.index[0]]
        if spread_src.nunique() < 20:
            return None
    q1, q3 = spread_src.quantile(0.25), spread_src.quantile(0.75)
    iqr = q3 - q1
    if not (iqr > 0):
        return None
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(((s < lo) | (s > hi)).mean())


def _numeric_stats(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {}
    stats = {
        "mean": _safe_float(s.mean()),
        "median": _safe_float(s.median()),
        "std": _safe_float(s.std()),
        "min": _safe_float(s.min()),
        "max": _safe_float(s.max()),
        "skewness": _safe_float(s.skew()),
        "kurtosis": _safe_float(s.kurtosis()),
    }
    # Quantiles need a real ordering; complex (and other exotic) dtypes reach
    # here with usable mean/std but raise on quantile, so guard just this part
    # rather than losing the whole stats block.
    if pd.api.types.is_float_dtype(s) or pd.api.types.is_integer_dtype(s):
        rate = _outlier_rate(s)
        if rate is not None:
            stats["outlier_rate"] = _safe_float(rate)
    return stats


def _mixed_type_rate(series: pd.Series) -> float | None:
    """
    For object/string columns: the share of non-null values that parse as
    numbers. A column where SOME values are numeric and some are text (e.g.
    "1200", "n/a", "1,500", "unknown") is a type-mismatch problem — models and
    aggregations silently treat it as all-text. Returns None for columns where
    the question doesn't apply.
    """
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None
    vals = series.dropna()
    if len(vals) == 0:
        return None
    sample = vals if len(vals) <= 2000 else vals.sample(2000, random_state=0)
    parsed = pd.to_numeric(sample.astype(str).str.replace(",", "", regex=False),
                           errors="coerce")
    return round(float(parsed.notna().mean()), 4)


def _inconsistency_rate(series: pd.Series) -> float | None:
    """
    For categorical-ish columns: how much cardinality collapses after
    normalising case and whitespace. " NY", "ny" and "NY" being three distinct
    categories is a data-quality defect (silent group fragmentation).
    """
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None
    vals = series.dropna().astype(str)
    n_raw = vals.nunique()
    if n_raw <= 1 or n_raw > 2000:      # constant or free-text: not applicable
        return None
    n_norm = vals.str.strip().str.lower().nunique()
    if n_raw == 0:
        return None
    return round(float((n_raw - n_norm) / n_raw), 4)


def _top_values(series: pd.Series, k: int = 5) -> list[dict]:
    counts = series.dropna().astype(str).value_counts().head(k)
    return [{"value": str(idx), "count": int(cnt)} for idx, cnt in counts.items()]


def profile_column(series: pd.Series) -> dict:
    n_total = len(series)
    n_null = int(series.isna().sum())
    missing_rate = (n_null / n_total) if n_total else 0.0
    n_unique = int(series.dropna().nunique())

    type_info = infer_column_type(series)
    stype = type_info["semantic_type"]

    col: dict[str, Any] = {
        "name": str(series.name),
        "pandas_dtype": str(series.dtype),
        "semantic_type": stype,
        "type_confidence": type_info["confidence"],
        "type_reason": type_info["reason"],
        "missing_count": n_null,
        "missing_rate": round(missing_rate, 4),
        "unique_count": n_unique,
    }

    # Attach numeric stats for numeric-ish columns.
    if stype in (
        SemanticType.NUMERIC_CONTINUOUS.value,
        SemanticType.NUMERIC_DISCRETE.value,
    ):
        col["numeric_stats"] = _numeric_stats(series)

    # Attach top values for categorical/boolean columns.
    if stype in (
        SemanticType.CATEGORICAL_NOMINAL.value,
        SemanticType.CATEGORICAL_ORDINAL.value,
        SemanticType.BOOLEAN.value,
    ):
        col["top_values"] = _top_values(series)

    # Quality-score inputs for text-ish columns: numeric/text mixtures and
    # case/whitespace fragmentation. Both are None where not applicable.
    mixed = _mixed_type_rate(series)
    if mixed is not None:
        col["numeric_parse_rate"] = mixed
    inconsistent = _inconsistency_rate(series)
    if inconsistent is not None:
        col["category_inconsistency_rate"] = inconsistent

    return col


def compute_quality_score(
    columns: list[dict], n_rows: int, duplicate_row_rate: float = 0.0,
) -> float:
    """
    A single 0-100 score summarising dataset cleanliness.

    Heuristic (transparent on purpose). Start at 100, then penalise:

      Completeness
      - average missing rate            (0.4 pts per % point, up to -40)
      - fully-empty columns             (-5 each, capped -20)
      - columns >50% missing            (-3 each, capped -15)

      Validity / consistency
      - mixed-type object columns       (-4 each, capped -12): 20-80% of the
        values parse as numbers, the rest are text — a type mismatch
      - inconsistent categoricals       (up to -2 each, capped -8): categories
        that collapse together after trimming/lowercasing (" NY" vs "ny")
      - unknown-typed columns           (-2 each, capped -10)

      Uniqueness / redundancy
      - duplicate rows                  (up to -12, proportional to the share)
      - constant columns                (-3 each, capped -9): a single value
        carries no information (empty columns are counted above, not here)

      Distribution
      - outlier prevalence              (up to -10): average IQR-fence outlier
        share across numeric columns

      Size
      - tiny datasets (<50 rows)        (-10)

    The same function scores the raw baseline and every later version, so
    before/after comparisons are always on one scale — cleaning any of these
    dimensions visibly moves the number.
    """
    return quality_report(columns, n_rows, duplicate_row_rate)["score"]


# Deduction weights, named and in one place so the score can be audited,
# re-weighted, or reported per dimension instead of taken on faith. `per` is the
# cost per offending unit, `cap` the most this factor can subtract. Dimension
# names follow ISO/IEC 25012's data-quality vocabulary.
#
# These weights are considered judgements, NOT empirically calibrated constants.
# Nothing here has been validated against downstream model performance, so the
# score is a progress indicator for one dataset's cleaning session, not a
# measurement comparable across datasets. See README.
QUALITY_WEIGHTS = {
    "missing_cells":            {"dimension": "completeness", "per": 0.4, "cap": 40.0},
    "empty_columns":            {"dimension": "completeness", "per": 5.0, "cap": 20.0},
    "mostly_empty_columns":     {"dimension": "completeness", "per": 3.0, "cap": 15.0},
    "mixed_type_columns":       {"dimension": "validity", "per": 4.0, "cap": 12.0},
    "inconsistent_categories":  {"dimension": "consistency", "per": 10.0, "cap": 8.0},
    "unclassified_columns":     {"dimension": "validity", "per": 2.0, "cap": 10.0},
    "duplicate_rows":           {"dimension": "uniqueness", "per": 60.0, "cap": 12.0},
    "constant_columns":         {"dimension": "uniqueness", "per": 3.0, "cap": 9.0},
    "outliers":                 {"dimension": "distribution", "per": 0.5, "cap": 10.0},
    "small_sample":             {"dimension": "sufficiency", "per": 10.0, "cap": 10.0},
}


def quality_report(
    columns: list[dict], n_rows: int, duplicate_row_rate: float = 0.0,
) -> dict:
    """
    The quality score together with the per-dimension breakdown behind it.

    A single number cannot say WHAT is wrong, and an unexplained number invites
    more trust than a weighted heuristic deserves. This returns both: `score`
    for the headline, and `deductions` — every factor, what it measured, and how
    many points it cost — so a user can see that their 72 is entirely duplicates
    rather than a broad problem, and can disagree with a weight they can see.
    """
    if not columns:
        return {"score": 0.0, "deductions": [], "dimensions": {},
                "n_rows": n_rows, "n_columns": 0}

    n_cols = len(columns)
    ded: list[dict] = []

    def add(key: str, measured, detail: str, raw_penalty: float):
        w = QUALITY_WEIGHTS[key]
        points = round(min(w["cap"], max(0.0, raw_penalty)), 2)
        if points > 0:
            ded.append({"factor": key, "dimension": w["dimension"],
                        "measured": measured, "detail": detail,
                        "points": points, "cap": w["cap"],
                        "at_cap": points >= w["cap"]})

    # -- completeness --------------------------------------
    avg_missing = sum(c.get("missing_rate", 0.0) for c in columns) / n_cols
    add("missing_cells", round(avg_missing, 4),
        f"{avg_missing:.1%} of cells are missing on average",
        avg_missing * 100 * QUALITY_WEIGHTS["missing_cells"]["per"])

    empty_cols = sum(1 for c in columns if c.get("semantic_type") == SemanticType.EMPTY.value)
    add("empty_columns", empty_cols, f"{empty_cols} column(s) are entirely empty",
        empty_cols * QUALITY_WEIGHTS["empty_columns"]["per"])

    high_missing = sum(1 for c in columns if c.get("missing_rate", 0.0) > 0.5)
    add("mostly_empty_columns", high_missing,
        f"{high_missing} column(s) are more than half missing",
        high_missing * QUALITY_WEIGHTS["mostly_empty_columns"]["per"])

    # -- validity / consistency ----------------------------
    mixed_cols = sum(
        1 for c in columns
        if c.get("numeric_parse_rate") is not None
        and 0.2 <= c["numeric_parse_rate"] <= 0.8
    )
    add("mixed_type_columns", mixed_cols,
        f"{mixed_cols} column(s) mix numbers and text",
        mixed_cols * QUALITY_WEIGHTS["mixed_type_columns"]["per"])

    inconsistent_cols = sum(
        1 for c in columns if (c.get("category_inconsistency_rate") or 0.0) > 0
    )
    inconsistency = sum(
        min(2.0, (c.get("category_inconsistency_rate") or 0.0)
            * QUALITY_WEIGHTS["inconsistent_categories"]["per"])
        for c in columns
    )
    add("inconsistent_categories", inconsistent_cols,
        f"{inconsistent_cols} categorical column(s) have case/whitespace variants "
        "of the same value", inconsistency)

    unknown = sum(1 for c in columns if c.get("semantic_type") == SemanticType.UNKNOWN.value)
    add("unclassified_columns", unknown,
        f"{unknown} column(s) could not be typed",
        unknown * QUALITY_WEIGHTS["unclassified_columns"]["per"])

    # -- uniqueness / redundancy ---------------------------
    dup = max(0.0, float(duplicate_row_rate))
    add("duplicate_rows", round(dup, 4), f"{dup:.1%} of rows are exact duplicates",
        dup * QUALITY_WEIGHTS["duplicate_rows"]["per"])

    constant_cols = sum(
        1 for c in columns
        if c.get("unique_count") is not None and c.get("unique_count", 2) <= 1
        and c.get("semantic_type") != SemanticType.EMPTY.value
        and c.get("missing_rate", 0.0) < 1.0
    )
    add("constant_columns", constant_cols,
        f"{constant_cols} column(s) hold a single repeated value",
        constant_cols * QUALITY_WEIGHTS["constant_columns"]["per"])

    # -- distribution --------------------------------------
    out_rates = [
        (c.get("numeric_stats") or {}).get("outlier_rate")
        for c in columns
        if (c.get("numeric_stats") or {}).get("outlier_rate") is not None
    ]
    if out_rates:
        mean_out = sum(out_rates) / len(out_rates)
        add("outliers", round(mean_out, 4),
            f"{mean_out:.1%} of numeric values sit beyond the 1.5xIQR fence "
            f"(averaged over {len(out_rates)} column(s))",
            mean_out * 100 * QUALITY_WEIGHTS["outliers"]["per"])

    # -- size ----------------------------------------------
    if n_rows < 50:
        add("small_sample", n_rows, f"only {n_rows} rows - statistics are unstable",
            QUALITY_WEIGHTS["small_sample"]["per"])

    total = sum(d["points"] for d in ded)
    score = round(max(0.0, min(100.0, 100.0 - total)), 1)

    dimensions: dict[str, float] = {}
    for d in ded:
        dimensions[d["dimension"]] = round(
            dimensions.get(d["dimension"], 0.0) + d["points"], 2)

    ded.sort(key=lambda d: -d["points"])
    return {
        "score": score,
        "deductions": ded,
        "dimensions": dimensions,
        "n_rows": n_rows,
        "n_columns": n_cols,
    }


def profile_dataframe(df: pd.DataFrame, use_llm: bool = True) -> dict:
    """
    Produce the full dataset profile.

    When use_llm is False, the (token-consuming) LLM column enrichment is
    skipped. Callers that only need the quality score and basic stats — the
    live View and the before/after comparison — pass use_llm=False so they
    never burn LLM tokens. Only the main profiling stage uses use_llm=True.
    """
    # 1. Statistical profile per column.
    columns = [profile_column(df[col]) for col in df.columns]

    # 2. Offline semantics: dictionary name expansion + name-based type fix.
    for col in columns:
        enrich_column(df[col["name"]], col)

    # 3. Optional LLM enrichment (one batched call; no-op if LLM disabled
    #    or if the caller opted out to save tokens).
    if use_llm:
        columns = enrich_columns_with_llm(df, columns)

    n_rows = int(df.shape[0])
    duplicate_rate = float(df.duplicated().mean()) if n_rows else 0.0
    report = quality_report(columns, n_rows, duplicate_row_rate=duplicate_rate)
    quality = report["score"]

    # Aggregate counts by the REFINED type (falls back to stat type).
    type_breakdown: dict[str, int] = {}
    for c in columns:
        t = c.get("refined_type") or c["semantic_type"]
        type_breakdown[t] = type_breakdown.get(t, 0) + 1

    return {
        "row_count": n_rows,
        "column_count": int(df.shape[1]),
        "quality_score": quality,
        # What the number is made of - so it can be audited, not just believed.
        "quality_breakdown": {"deductions": report["deductions"],
                              "dimensions": report["dimensions"]},
        "duplicate_row_rate": round(duplicate_rate, 4),
        "type_breakdown": type_breakdown,
        "columns": columns,
    }
