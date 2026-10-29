"""Leakage guard.

Two responsibilities:

1. State the guarantee for this run. The STRICT path (recipe + raw data) is
   leakage-safe by construction. The TRUSTED_INPUT path (a dataset the user
   uploaded as "already clean") cannot be proven safe — if it was target-encoded
   on all rows elsewhere, the damage is already baked in and invisible to us.
   We train anyway, and we say so, loudly, in the report.

2. A cheap scan that catches the obvious own-goals in *either* path: a feature
   that is essentially a copy of the target (label leak) and identifier-like
   columns that should be dropped before training. This is a heuristic tripwire,
   not a proof.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .types import LeakageGuarantee, LeakageReport, ProblemType

_STRICT_MSG = (
    "Preprocessing is re-fit inside every cross-validation fold and on the "
    "training partition only (recipe replay). Reported metrics carry no "
    "train/test leakage and match what the exported pipeline will do at serve time."
)
_TRUSTED_MSG = (
    "This dataset was provided already cleaned; PrePro Auto did not see the raw "
    "data or the fitting recipe. If any feature (e.g. a target-encoded column) was "
    "fit across all rows before you split, that leakage is already present and "
    "cannot be detected here. Metrics may be optimistic. For a leakage-proof run, "
    "train from the preprocessing session instead of an exported file."
)


def _numericize(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float)
    return pd.factorize(s, use_na_sentinel=True)[0].astype(float)


def scan_for_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    problem: ProblemType,
    guarantee: LeakageGuarantee,
    *,
    sample_rows: int | None = None,
) -> LeakageReport:
    """
    Scan for the obvious own-goals. `sample_rows` bounds the alignment checks for
    the interactive Phase-1 preview: correlation and AUC against the target are
    estimated from a fixed-seed sample, because a column that is a near-copy of
    the target at 200k rows is a near-copy at 20k, and a 3-second wait makes the
    preview useless.

    Uniqueness is deliberately NOT sampled — the ratio that identifies an ID
    column rises as you take fewer rows, so sampling it would invent identifiers
    that aren't there. Training calls this with no sample and scans everything.
    """
    warnings: list[str] = []
    suspects: list[dict] = []

    n = len(y)
    sampled = bool(sample_rows and n > sample_rows)
    if sampled:
        idx = np.random.default_rng(0).choice(n, size=sample_rows, replace=False)
        y_align = y.iloc[idx]
        X_align = X.iloc[idx]
    else:
        y_align, X_align = y, X

    yv = _numericize(y_align)
    for col in X.columns:
        s = X[col]
        # identifier-like: almost entirely unique — but continuous floats are
        # legitimately near-unique, so only flag object/integer columns.
        # Always measured on the FULL column; the ratio is not sample-stable.
        nun = s.nunique(dropna=True)
        is_float = pd.api.types.is_float_dtype(s)
        if (not is_float) and n and nun / n > 0.98 and nun > 50:
            suspects.append({"feature": col, "issue": "identifier_like",
                             "detail": f"{nun}/{n} unique — likely an ID; drop before training."})
            warnings.append(f"'{col}' looks like an identifier ({nun}/{n} unique). Recommend dropping it.")
            continue
        # label leak: feature ~ a deterministic copy of the target
        try:
            fv = _numericize(X_align[col])
            mask = ~(np.isnan(fv) | np.isnan(yv))
            if mask.sum() < 10:
                continue
            r = np.corrcoef(fv[mask], yv[mask])[0, 1]
            r = 0.0 if np.isnan(r) else abs(float(r))
            auc = 0.0
            if problem is ProblemType.BINARY and len(np.unique(yv[mask])) == 2:
                from sklearn.metrics import roc_auc_score
                a = roc_auc_score(yv[mask], fv[mask])
                auc = max(a, 1 - a)
            if r > 0.999 or auc > 0.999:
                suspects.append({"feature": col, "issue": "target_leak",
                                 "detail": f"|corr|={r:.3f}, auc={auc:.3f} vs target — "
                                           f"may be a leak or a copy of the target."})
                warnings.append(f"'{col}' is almost perfectly aligned with the target — check it is not leakage.")
        except Exception:
            pass

    explanation = _STRICT_MSG if guarantee is LeakageGuarantee.STRICT else _TRUSTED_MSG
    if sampled:
        warnings.append(
            f"Target-alignment checks used a {sample_rows:,}-row sample of {n:,} for speed; "
            f"the full data is scanned when you train."
        )
    if guarantee is LeakageGuarantee.TRUSTED_INPUT:
        warnings.insert(0, "Trusted-input mode: leakage from prior all-rows fitting cannot be verified.")
    return LeakageReport(guarantee=guarantee, explanation=explanation,
                         warnings=warnings, suspicious_features=suspects)
