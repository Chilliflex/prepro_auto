"""
Correlation + data-leakage detection engine.

Two related concerns, both pure statistics + rules (no DL):

CORRELATION:
  - Find pairs of numeric columns with |Pearson or Spearman| above a threshold.
    Highly correlated pairs are redundant; one can usually be dropped.

LEAKAGE:
  - ID columns: near-unique columns that shouldn't be model features.
  - Constant columns: a single value carries no information.
  - Target leak: a feature almost perfectly correlated with the target, or whose
    NAME contains the target's name (often a derived/future column).

These produce findings; the service turns them into DecisionCards.

Reference: Architect Blueprint, Stage 8 (Correlation + Leakage Detection).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_CORR_THRESHOLD = 0.85
_ID_UNIQUENESS = 0.90
_TARGET_LEAK_CORR = 0.95
_MAX_PAIRS_REPORTED = 20


def _numeric_frame(df: pd.DataFrame, profile_columns: list[dict]) -> pd.DataFrame:
    """Subset to numeric columns that are NOT identifiers."""
    cols = []
    for col in profile_columns:
        refined = col.get("refined_type") or col.get("semantic_type", "")
        if refined in ("numeric_continuous", "numeric_discrete", "currency", "percentage"):
            if col["name"] in df.columns:
                cols.append(col["name"])
    if not cols:
        return pd.DataFrame()
    return df[cols].apply(pd.to_numeric, errors="coerce")


def find_correlated_pairs(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]:
    """
    Return highly-correlated numeric column pairs (|corr| >= threshold).
    Uses Pearson; falls back to Spearman if either column is very skewed.
    """
    num = _numeric_frame(df, profile_columns)
    if num.shape[1] < 2:
        return []

    # Skip constant columns to avoid divide-by-zero / NaN correlations.
    non_constant = [c for c in num.columns if num[c].nunique(dropna=True) > 1]
    if len(non_constant) < 2:
        return []
    num = num[non_constant]

    with np.errstate(invalid="ignore", divide="ignore"):
        pearson = num.corr(method="pearson")
        spearman = num.corr(method="spearman")

    pairs = []
    cols = list(num.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            pc = pearson.iloc[i, j]
            sc = spearman.iloc[i, j]
            # Use the stronger of the two (handles linear & monotonic).
            best = max(abs(pc) if pd.notna(pc) else 0,
                       abs(sc) if pd.notna(sc) else 0)
            if best >= _CORR_THRESHOLD:
                method = "pearson" if (pd.notna(pc) and abs(pc) >= abs(sc)) else "spearman"
                pairs.append({
                    "col_a": a, "col_b": b,
                    "correlation": round(float(pc if method == "pearson" else sc), 4),
                    "method": method,
                })

    pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)
    return pairs[:_MAX_PAIRS_REPORTED]


def detect_leakage(
    df: pd.DataFrame, profile_columns: list[dict], target_column: str | None = None,
) -> list[dict]:
    """
    Detect potential leakage / useless columns. Returns finding dicts with a
    `severity` of "critical" | "high" | "moderate".
    """
    findings = []
    n_rows = len(df)
    by_name = {c["name"]: c for c in profile_columns}

    for col in profile_columns:
        name = col["name"]
        if name not in df.columns:
            continue
        s = df[name]
        n_unique = int(s.nunique(dropna=True))
        uniqueness = n_unique / max(1, s.notna().sum())

        # Constant column -> useless.
        if n_unique <= 1:
            findings.append({
                "column_name": name, "type": "constant", "severity": "moderate",
                "detail": "Column has a single value; it carries no information.",
            })
            continue

        # ID-like column used as a feature. Continuous floats are naturally
        # near-unique, so only flag integer/string columns as ID-like.
        refined = col.get("refined_type") or col.get("semantic_type", "")
        is_floaty = pd.api.types.is_float_dtype(s)
        if (refined != "identifier" and not is_floaty
                and uniqueness >= _ID_UNIQUENESS and name != target_column):
            findings.append({
                "column_name": name, "type": "id_like", "severity": "high",
                "detail": f"{uniqueness:.0%} unique values — likely an identifier, "
                          "not a useful feature.",
            })

    # Target-related leakage.
    if target_column and target_column in df.columns:
        tgt = pd.to_numeric(df[target_column], errors="coerce")
        for col in profile_columns:
            name = col["name"]
            if name == target_column or name not in df.columns:
                continue
            # Name contains target name (derived column).
            if target_column.lower() in name.lower() and name.lower() != target_column.lower():
                findings.append({
                    "column_name": name, "type": "name_contains_target",
                    "severity": "high",
                    "detail": f"Name contains the target '{target_column}'; "
                              "may be a derived/leaking column.",
                })
            # Near-perfect correlation with the target.
            feat = pd.to_numeric(df[name], errors="coerce")
            if feat.notna().sum() > 10 and tgt.notna().sum() > 10 and feat.nunique() > 1:
                with np.errstate(invalid="ignore", divide="ignore"):
                    c = feat.corr(tgt)
                if pd.notna(c) and abs(c) >= _TARGET_LEAK_CORR:
                    findings.append({
                        "column_name": name, "type": "target_leak", "severity": "critical",
                        "detail": f"Correlation {c:.2f} with target '{target_column}' — "
                                  "this feature likely leaks the answer.",
                    })

    return findings
