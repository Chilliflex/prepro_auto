"""
Type inference engine.

pandas dtypes lie: phone numbers become int64, dates become 'object',
ZIP codes become integers. This module infers the TRUE semantic type of a
column from its actual values, using regex patterns + uniqueness heuristics.

This is the Week 3 generalized type inference. It maps each column to one of
the SemanticType values below. The finance plugin (later) will add extra
patterns (IFSC, PAN, GSTIN) on top of this base.

Reference: Architect Blueprint, Stage 2 (Type Inference).
"""

from __future__ import annotations

import enum
import re

import numpy as np
import pandas as pd


class SemanticType(str, enum.Enum):
    NUMERIC_CONTINUOUS = "numeric_continuous"
    NUMERIC_DISCRETE = "numeric_discrete"
    CATEGORICAL_NOMINAL = "categorical_nominal"
    CATEGORICAL_ORDINAL = "categorical_ordinal"   # detected later via LLM; base = nominal
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    FREE_TEXT = "free_text"
    EMAIL = "email"
    PHONE = "phone"
    CURRENCY = "currency"
    PERCENTAGE = "percentage"
    EMPTY = "empty"            # column is all-null
    UNKNOWN = "unknown"


# ── Regex patterns ─────────────────────────────────────────
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE_RE = re.compile(r"^[\+]?[\d][\d\s\-\(\)]{6,14}\d$")
_CURRENCY_RE = re.compile(r"^\s*[\$\u20ac\u00a3\u00a5\u20b9]\s*[\d,]+(\.\d+)?\s*$")
_PERCENT_RE = re.compile(r"^\s*\d+(\.\d+)?\s*%\s*$")

# Boolean-like value sets (lowercased)
_BOOL_SETS = [
    {"0", "1"},
    {"true", "false"},
    {"yes", "no"},
    {"y", "n"},
    {"t", "f"},
]


def _sample_non_null(series: pd.Series, n: int = 200) -> pd.Series:
    """Take up to n non-null values to test patterns against (keeps it fast)."""
    non_null = series.dropna()
    if len(non_null) > n:
        return non_null.sample(n, random_state=42)
    return non_null


def _match_rate(values: pd.Series, pattern: re.Pattern) -> float:
    """Fraction of string values matching a regex pattern."""
    if len(values) == 0:
        return 0.0
    strs = values.astype(str).str.strip()
    matches = strs.apply(lambda s: bool(pattern.match(s)))
    return float(matches.mean())


def _try_datetime_rate(values: pd.Series) -> float:
    """
    Fraction of values that parse as dates. We suppress warnings and use
    a permissive parse on a sample.
    """
    if len(values) == 0:
        return 0.0
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        try:
            parsed = pd.to_datetime(values, errors="coerce")
        except Exception:  # noqa: BLE001
            return 0.0
    return float(parsed.notna().mean())


def _scaled(floor: float, ceiling: float, value: float,
            at_floor: float, at_ceiling: float) -> float:
    """
    Map an observed statistic onto a confidence band.

    Every branch below fires on a THRESHOLD ("over 80% parse as dates") but the
    reason it prints quotes the ACTUAL rate. A fixed confidence would then
    contradict its own explanation: 81% and 100% of values matching would both
    read as the same certainty. This puts the number where the evidence is —
    just past the threshold sits at `floor`, unambiguous evidence at `ceiling`.
    """
    if at_ceiling == at_floor:
        return round(ceiling, 2)
    t = (value - at_floor) / (at_ceiling - at_floor)
    t = max(0.0, min(1.0, t))
    return round(floor + (ceiling - floor) * t, 2)


def infer_column_type(series: pd.Series) -> dict:
    """
    Infer the semantic type of a single column.

    Returns a dict:
      {
        "semantic_type": SemanticType value (str),
        "confidence": float 0..1 — scaled by how strong the evidence actually
                      was, so it never contradicts the reason beside it,
        "reason": short human-readable explanation,
      }
    """
    n_total = len(series)
    n_null = int(series.isna().sum())

    # All-null column.
    if n_null == n_total:
        return {
            "semantic_type": SemanticType.EMPTY.value,
            "confidence": 1.0,
            "reason": "Column is entirely null.",
        }

    non_null = series.dropna()
    n_non_null = len(non_null)
    n_unique = int(non_null.nunique())
    uniqueness = n_unique / n_non_null if n_non_null else 0.0

    sample = _sample_non_null(non_null)

    # ── 1. Boolean ─────────────────────────────────────────
    unique_lower = {str(v).strip().lower() for v in non_null.unique()[:10]}
    if n_unique <= 2:
        for bset in _BOOL_SETS:
            if unique_lower.issubset(bset):
                return {
                    "semantic_type": SemanticType.BOOLEAN.value,
                    "confidence": 0.98,
                    "reason": f"Two values matching boolean set {sorted(bset)}.",
                }

    # ── 2. Numeric-backed columns ──────────────────────────
    is_numeric = pd.api.types.is_numeric_dtype(series)
    if is_numeric:
        all_int = bool(np.all(np.equal(np.mod(non_null.astype(float), 1), 0)))
        # INTEGER-valued with near-total uniqueness -> ID. The integer check is
        # essential: a continuous float measurement is ~100% unique by nature
        # (noise makes every reading distinct) and is NOT an identifier —
        # typing it as one would silently exclude real measurements from the
        # scaling/correlation stages and flag them as id-like leaks.
        if all_int and uniqueness > 0.95 and n_non_null > 20:
            return {
                "semantic_type": SemanticType.IDENTIFIER.value,
                # 96% unique is suggestive; 100% unique is what an ID actually is.
                "confidence": _scaled(0.70, 0.92, uniqueness, 0.95, 1.0),
                "reason": f"Integer column with {uniqueness:.0%} unique values (likely an ID).",
            }
        # Discrete vs continuous: integers with few unique values = discrete
        if all_int and n_unique <= 20:
            return {
                "semantic_type": SemanticType.NUMERIC_DISCRETE.value,
                # 3 distinct integers is plainly discrete; 20 is borderline.
                "confidence": _scaled(0.72, 0.92, n_unique, 20, 2),
                "reason": f"Integer column with {n_unique} distinct values.",
            }
        return {
            "semantic_type": SemanticType.NUMERIC_CONTINUOUS.value,
            # Many distinct values across the rows is the continuity evidence.
            "confidence": _scaled(0.78, 0.93, uniqueness, 0.05, 0.6),
            "reason": f"Numeric with {n_unique} distinct values over a continuous range.",
        }

    # ── 3. String-backed: test patterns ────────────────────
    # Email
    email_rate = _match_rate(sample, _EMAIL_RE)
    if email_rate > 0.90:
        return {
            "semantic_type": SemanticType.EMAIL.value,
            "confidence": _scaled(0.88, 0.97, email_rate, 0.90, 1.0),
            "reason": f"{email_rate:.0%} of sampled values match an email pattern.",
        }
    # Currency
    currency_rate = _match_rate(sample, _CURRENCY_RE)
    if currency_rate > 0.80:
        return {
            "semantic_type": SemanticType.CURRENCY.value,
            "confidence": _scaled(0.80, 0.95, currency_rate, 0.80, 1.0),
            "reason": f"{currency_rate:.0%} of sampled values carry a currency symbol "
                      "with numeric amounts.",
        }
    # Percentage
    percent_rate = _match_rate(sample, _PERCENT_RE)
    if percent_rate > 0.80:
        return {
            "semantic_type": SemanticType.PERCENTAGE.value,
            "confidence": _scaled(0.80, 0.95, percent_rate, 0.80, 1.0),
            "reason": f"{percent_rate:.0%} of sampled values end with a percent sign.",
        }
    # Datetime — checked BEFORE phone, because date strings like
    # "2024-01-01" can otherwise be mistaken for phone numbers.
    date_rate = _try_datetime_rate(sample)
    if date_rate > 0.80:
        return {
            "semantic_type": SemanticType.DATETIME.value,
            "confidence": _scaled(0.78, 0.94, date_rate, 0.80, 1.0),
            "reason": f"{date_rate:.0%} of sampled values parse as dates.",
        }
    # Phone
    phone_rate = _match_rate(sample, _PHONE_RE)
    if phone_rate > 0.80:
        return {
            "semantic_type": SemanticType.PHONE.value,
            "confidence": _scaled(0.74, 0.90, phone_rate, 0.80, 1.0),
            "reason": f"{phone_rate:.0%} of sampled values match common phone formats.",
        }

    # ── 4. Identifier (string IDs) ─────────────────────────
    if uniqueness > 0.95 and n_non_null > 20:
        return {
            "semantic_type": SemanticType.IDENTIFIER.value,
            "confidence": _scaled(0.72, 0.92, uniqueness, 0.95, 1.0),
            "reason": f"String column with {uniqueness:.0%} unique values.",
        }

    # ── 5. Free text vs categorical ────────────────────────
    avg_words = float(sample.astype(str).str.split().apply(len).mean())
    if avg_words > 4 and uniqueness > 0.5:
        return {
            "semantic_type": SemanticType.FREE_TEXT.value,
            # The longer the values, the less plausible "category" becomes.
            "confidence": _scaled(0.68, 0.92, avg_words, 4.0, 15.0),
            "reason": f"Long values (avg {avg_words:.1f} words) with "
                      f"{uniqueness:.0%} unique values.",
        }

    # Default: categorical nominal (ordinal detection happens later via LLM)
    if n_unique <= 100:
        return {
            "semantic_type": SemanticType.CATEGORICAL_NOMINAL.value,
            # A handful of repeated labels is clearly categorical; 100 distinct
            # strings is the edge of the definition.
            "confidence": _scaled(0.62, 0.90, n_unique, 100, 5),
            "reason": f"{n_unique} distinct values; treated as a category.",
        }

    return {
        "semantic_type": SemanticType.UNKNOWN.value,
        "confidence": 0.50,
        "reason": "Could not confidently classify; high-cardinality strings.",
    }
