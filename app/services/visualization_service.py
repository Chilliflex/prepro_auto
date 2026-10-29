"""
Visualization & metrics engine.

Everything here is fully dataset-agnostic: nothing is hardcoded to any column
name or dataset. The available columns and their types are discovered at request
time from whatever dataframe is active.

Three capabilities:

1. column_options(df): list columns split into numeric / categorical / datetime,
   so the UI can offer the right chart types per column.

2. chart_data(df, spec): compute the data for a chart WITHOUT rendering — the UI
   draws it. Supported kinds (the standard tabular-EDA toolkit):
     - histogram   : distribution of one numeric column (binned counts)
     - bar         : value counts of one categorical column (top-N + other)
     - scatter     : two numeric columns (sampled if large)
     - box         : quartiles/whiskers of a numeric column, optionally split
                     by a categorical column (the outlier view)
     - corr        : correlation matrix over all numeric columns (heatmap)
     - missing     : per-column missing %, sorted (the first-look EDA chart)
     - grouped_bar : an aggregate of a numeric column per category
                     (mean price per location — the everyday BI chart)
     - line        : a numeric column over a datetime column, auto-aggregated
                     by day/month/year depending on the span
     - compare     : the same column's distribution in raw vs current with
                     SHARED bins (handled in the route, which has both frames)

3. evaluate_metric(df, condition): count rows matching a boolean condition like
   "bath > bhk + 2", evaluated in the SAME locked-down sandbox used by
   transforms (AST-validated: no imports, files, lambdas, .apply-style
   callables). The condition must produce a real boolean per row — a numeric
   result is rejected instead of being silently coerced to a wrong count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.preprocessing.transforms import (
    sandbox_globals, _looks_like_assignment, expression_violation, TransformError,
)


# ── column discovery (dataset-agnostic) ────────────────────
def column_options(df: pd.DataFrame) -> dict:
    numeric, categorical, datetime_cols = [], [], []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            datetime_cols.append(str(c))
        elif pd.api.types.is_numeric_dtype(df[c]):
            numeric.append(str(c))
        else:
            categorical.append(str(c))
    return {
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime_cols,
        "all": [str(c) for c in df.columns],
    }


def _clean_numeric(series: pd.Series) -> pd.Series:
    """
    Coerce to a plain float series and drop NaN AND ±inf.

    The float64 cast is load-bearing: bool and the nullable Int64/boolean dtypes
    survive to_numeric unchanged, and np.isfinite rejects them — which surfaced
    as a 500 on a box plot of a True/False column the UI itself offers as numeric.
    """
    s = pd.to_numeric(series, errors="coerce")
    try:
        s = s.astype("float64")
    except (TypeError, ValueError):
        raise TransformError("That column cannot be read as numbers.")
    return s[np.isfinite(s)]


def _int_opt(spec: dict, key: str, default: int) -> int:
    """
    Read a whole-number spec field. A null or a word here is a client mistake
    (422), not a server fault — int(None)/int("twenty") would raise straight
    past the route's TransformError handler and surface as a 500.
    """
    v = (spec or {}).get(key)
    if v is None:
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        raise TransformError(f"'{key}' must be a whole number.")


def _finite(x) -> float | None:
    """A float safe for JSON: NaN/inf become None instead of a 500."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _fmt_edge(v: float, width: float) -> str:
    """Format a bin edge with precision that matches the bin width, so narrow
    bins (scaled features, rates) don't collapse into identical labels."""
    if width >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".") or "0"
    return np.format_float_positional(v, precision=4, unique=False, fractional=True).rstrip("0").rstrip(".") or "0"


# ── chart data ─────────────────────────────────────────────
def chart_data(df: pd.DataFrame, spec: dict) -> dict:
    kind = (spec or {}).get("kind")
    dispatch = {
        "histogram": _histogram,
        "bar": _bar,
        "scatter": _scatter,
        "box": _box,
        "corr": _corr_matrix,
        "missing": _missing_overview,
        "grouped_bar": _grouped_bar,
        "line": _line,
        "multi_line": _multi_line,
        "share": _share,
        "cdf": _cdf,
    }
    fn = dispatch.get(kind)
    if fn is None:
        raise TransformError(f"Unknown chart kind '{kind}'.")
    return fn(df, spec)


def _need_col(df, col):
    if not col or col not in df.columns:
        raise TransformError(f"Column '{col}' not found in the current data.")


def _histogram(df, spec):
    col = spec.get("column")
    _need_col(df, col)
    vals = _clean_numeric(df[col])
    if vals.empty:
        raise TransformError(f"Column '{col}' has no numeric values to plot.")
    bins = max(2, min(_int_opt(spec, "bins", 20), 100))
    counts, edges = _histogram_counts(vals, bins)
    width = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
    labels = [f"{_fmt_edge(edges[i], width)}–{_fmt_edge(edges[i + 1], width)}"
              for i in range(len(counts))]
    return {
        "kind": "histogram", "column": col,
        "labels": labels, "values": [int(c) for c in counts],
        "stats": {"min": _finite(vals.min()), "max": _finite(vals.max()),
                  "mean": _finite(vals.mean()), "median": _finite(vals.median()),
                  "count": int(vals.shape[0])},
    }


_UNBINNABLE = ("That column's values are too spread out (or too large) to bin. "
               "Try fewer bins, or scale the column first.")


def _histogram_counts(vals: pd.Series, bins):
    """
    np.histogram fails on ranges float64 cannot bin — a constant column of very
    large integers (an account id, an epoch-nanosecond stamp), or ±1e308
    extremes whose span overflows to infinity. Depending on the input the
    failure surfaces as a ValueError OR an IndexError (the overflowed bin index
    becomes int64-min), so both are handled; degenerate ranges fall back to a
    single bucket and the rest becomes a clean 422.
    """
    if np.isscalar(bins) and len(vals):
        lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:                                   # constant column
            return np.array([len(vals)]), np.array([lo, lo + 1.0])
        if not np.isfinite(hi - lo):                   # span overflows float64
            raise TransformError(_UNBINNABLE)
    try:
        return np.histogram(vals, bins=bins)
    except (ValueError, IndexError):
        if len(vals) == 0:
            raise TransformError("That column has no numeric values to plot.")
        lo, hi = float(vals.min()), float(vals.max())
        if not np.isfinite(hi - lo) or hi <= lo:
            return np.array([len(vals)]), np.array([lo, lo + 1.0])
        raise TransformError(_UNBINNABLE)


def _bar(df, spec):
    col = spec.get("column")
    _need_col(df, col)
    top = max(1, min(_int_opt(spec, "top", 15), 50))
    vc = df[col].astype("string").value_counts(dropna=False)
    head = vc.head(top)
    labels = ["(missing)" if pd.isna(i) else str(i) for i in head.index]
    values = [int(v) for v in head.values]
    # Aggregate the tail beyond top-N so the chart never silently hides rows.
    tail = int(vc.iloc[top:].sum()) if len(vc) > top else 0
    if tail:
        labels.append(f"(other: {len(vc) - top} more)")
        values.append(tail)
    return {
        "kind": "bar", "column": col,
        "labels": labels, "values": values,
        "stats": {"unique": int(df[col].nunique(dropna=False)),
                  "shown": int(len(labels))},
    }


def _scatter(df, spec):
    x, y = spec.get("x"), spec.get("y")
    _need_col(df, x)
    _need_col(df, y)
    # Coerce both sides the same way, then drop incomplete pairs together —
    # no reliance on index alignment between a shortened and a full series.
    sub = pd.DataFrame({
        "x": pd.to_numeric(df[x], errors="coerce").to_numpy(),
        "y": pd.to_numeric(df[y], errors="coerce").to_numpy(),
    })
    sub = sub[np.isfinite(sub["x"]) & np.isfinite(sub["y"])]
    if sub.empty:
        raise TransformError("No overlapping numeric values for those two columns.")
    # Sample for performance on large data; the shape is preserved.
    max_pts = max(10, min(_int_opt(spec, "max_points", 2000), 10000))
    if len(sub) > max_pts:
        sub = sub.sample(max_pts, random_state=0)
    corr = sub["x"].corr(sub["y"]) if len(sub) > 1 else None
    return {
        "kind": "scatter", "x": x, "y": y,
        "points": [[float(a), float(b)] for a, b in zip(sub["x"], sub["y"])],
        "stats": {"plotted": int(len(sub)), "corr": _finite(corr)},
    }


def _box_stats(vals: pd.Series) -> dict | None:
    """Five-number summary + IQR-fence outlier count for one group."""
    if len(vals) < 1:
        return None
    q1, med, q3 = (float(vals.quantile(q)) for q in (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = vals[(vals >= lo_fence) & (vals <= hi_fence)]
    whisk_lo = float(inside.min()) if len(inside) else q1
    whisk_hi = float(inside.max()) if len(inside) else q3
    n_out = int(((vals < lo_fence) | (vals > hi_fence)).sum())
    # Every float is finite-guarded: an extreme-magnitude column produces ±inf
    # here, and JSONResponse refuses to serialise it (500 instead of a chart).
    return {
        "q1": _finite(q1), "median": _finite(med), "q3": _finite(q3),
        "whisker_low": _finite(whisk_lo), "whisker_high": _finite(whisk_hi),
        "outliers": n_out, "count": int(len(vals)),
        "min": _finite(vals.min()), "max": _finite(vals.max()),
    }


def _box(df, spec):
    """Box plot of one numeric column, optionally one box per category."""
    col = spec.get("column")
    _need_col(df, col)
    vals = _clean_numeric(df[col])
    if vals.empty:
        raise TransformError(f"Column '{col}' has no numeric values to plot.")

    group_by = spec.get("group_by")
    boxes = []
    if group_by:
        _need_col(df, group_by)
        top = max(1, min(_int_opt(spec, "top", 8), 20))
        groups = df[group_by].astype("string").fillna("(missing)")
        keep = groups.value_counts().head(top).index
        for g in keep:
            gv = _clean_numeric(df.loc[groups == g, col])
            st = _box_stats(gv)
            if st:
                boxes.append({"label": str(g), **st})
        if not boxes:
            raise TransformError("No numeric values in any group.")
    else:
        boxes.append({"label": col, **_box_stats(vals)})

    return {
        "kind": "box", "column": col, "group_by": group_by,
        "boxes": boxes,
        "stats": {"count": int(len(vals)),
                  "outliers_total": int(sum(b["outliers"] for b in boxes))},
    }


def _corr_matrix(df, spec):
    """Correlation matrix over all numeric columns (Pearson or Spearman)."""
    method = spec.get("method", "pearson")
    if method not in ("pearson", "spearman"):
        raise TransformError("method must be 'pearson' or 'spearman'.")
    num = df.select_dtypes(include="number")
    # Bounded numeric coercion is deliberate here: object columns stay out so
    # the matrix reflects genuinely numeric features only.
    num = num.loc[:, [c for c in num.columns if num[c].notna().sum() > 1]]
    cols = [str(c) for c in num.columns][:30]      # readable ceiling
    if len(cols) < 2:
        raise TransformError("Need at least two numeric columns for a correlation matrix.")
    corr = num[cols].corr(method=method)
    matrix = [[_finite(corr.iloc[i, j]) for j in range(len(cols))]
              for i in range(len(cols))]
    # The strongest absolute off-diagonal pairs, for the caption.
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = matrix[i][j]
            if v is not None:
                pairs.append({"a": cols[i], "b": cols[j], "corr": round(v, 3)})
    pairs.sort(key=lambda p: -abs(p["corr"]))
    return {
        "kind": "corr", "method": method, "columns": cols, "matrix": matrix,
        "stats": {"strongest": pairs[:5]},
    }


def _missing_overview(df, spec):
    """Per-column missing %, sorted worst-first — the canonical first EDA look."""
    total = len(df)
    if total == 0:
        raise TransformError("The dataset has no rows.")
    miss = df.isna().sum()
    rows = sorted(
        ({"column": str(c), "missing": int(n), "pct": round(100.0 * n / total, 2)}
         for c, n in miss.items()),
        key=lambda r: -r["pct"],
    )
    show_all = bool(spec.get("include_complete", True))
    shown = rows if show_all else [r for r in rows if r["missing"] > 0]
    return {
        "kind": "missing",
        "labels": [r["column"] for r in shown],
        "values": [r["pct"] for r in shown],
        "counts": [r["missing"] for r in shown],
        "stats": {
            "total_rows": total,
            "columns_with_missing": sum(1 for r in rows if r["missing"] > 0),
            "total_missing_cells": int(miss.sum()),
        },
    }


_GROUP_CHART_AGGS = {"mean", "median", "sum", "count", "min", "max", "std"}


def _grouped_bar(df, spec):
    """Aggregate of a numeric column per category: mean(price) by location."""
    group_by, value, agg = spec.get("group_by"), spec.get("value"), spec.get("agg", "mean")
    _need_col(df, group_by)
    _need_col(df, value)
    if agg not in _GROUP_CHART_AGGS:
        raise TransformError(f"agg must be one of {sorted(_GROUP_CHART_AGGS)}.")
    top = max(1, min(_int_opt(spec, "top", 15), 50))

    groups = df[group_by].astype("string").fillna("(missing)")
    vals = pd.to_numeric(df[value], errors="coerce")
    frame = pd.DataFrame({"g": groups, "v": vals})
    frame = frame[np.isfinite(frame["v"])]
    if frame.empty:
        raise TransformError(f"Column '{value}' has no numeric values to aggregate.")

    agged = frame.groupby("g")["v"].agg(agg)
    # Rank by the aggregate itself so the chart reads as a leaderboard.
    agged = agged.sort_values(ascending=False).head(top)
    return {
        "kind": "grouped_bar", "group_by": group_by, "value": value, "agg": agg,
        "labels": [str(i) for i in agged.index],
        # null, not 0.0: std over single-row groups is undefined, and three bars
        # claiming zero variance is a wrong answer stated confidently.
        "values": [_finite(v) for v in agged.values],
        "stats": {"groups_total": int(frame["g"].nunique()),
                  "shown": int(len(agged)),
                  "overall": _finite(frame["v"].agg(agg if agg != "count" else "size"))},
    }


def _line(df, spec):
    """A numeric column over a datetime column, aggregated by an auto period."""
    x, y, agg = spec.get("x"), spec.get("y"), spec.get("agg", "mean")
    _need_col(df, x)
    _need_col(df, y)
    if agg not in _GROUP_CHART_AGGS:
        raise TransformError(f"agg must be one of {sorted(_GROUP_CHART_AGGS)}.")

    ts = pd.to_datetime(df[x], errors="coerce")
    vals = pd.to_numeric(df[y], errors="coerce")
    frame = pd.DataFrame({"t": ts, "v": vals}).dropna(subset=["t"])
    frame = frame[np.isfinite(frame["v"])]
    if frame.empty:
        raise TransformError(f"No datetime+numeric pairs between '{x}' and '{y}'.")

    span_days = (frame["t"].max() - frame["t"].min()).days or 1
    # Pick a period that yields a readable number of points.
    if span_days <= 92:
        freq, period_label = "D", "day"
    elif span_days <= 1500:
        freq, period_label = "MS", "month"
    else:
        freq, period_label = "YS", "year"
    grouped = frame.set_index("t")["v"].resample(freq).agg(agg).dropna()
    if grouped.empty:
        raise TransformError("Nothing to plot after aggregation.")
    fmt = {"day": "%Y-%m-%d", "month": "%Y-%m", "year": "%Y"}[period_label]
    return {
        "kind": "line", "x": x, "y": y, "agg": agg, "period": period_label,
        "labels": [t.strftime(fmt) for t in grouped.index],
        "values": [_finite(v) for v in grouped.values],
        "stats": {"points": int(len(grouped)), "span_days": int(span_days)},
    }


def _period_for(frame_t: pd.Series):
    """The aggregation period that keeps a time chart readable — shared by the
    single- and multi-series line charts so they never disagree."""
    span_days = (frame_t.max() - frame_t.min()).days or 1
    if span_days <= 4:
        return "h", "hour", "%Y-%m-%d %H:%M", span_days
    if span_days <= 92:
        return "D", "day", "%Y-%m-%d", span_days
    if span_days <= 1500:
        return "MS", "month", "%Y-%m", span_days
    return "YS", "year", "%Y", span_days


def _multi_line(df, spec):
    """Several numeric columns over ONE datetime axis — the honest way to
    compare series that share a unit (available vs injected energy, forecast
    vs actual). Columns with different units belong on separate charts: one
    axis, one scale, no second y-axis."""
    x = spec.get("x")
    ys = spec.get("ys") or ([spec["y"]] if spec.get("y") else [])
    agg = spec.get("agg", "mean")
    _need_col(df, x)
    if not ys:
        raise TransformError("Pick at least one numeric column to plot.")
    if len(ys) > 6:
        raise TransformError("At most 6 series — beyond that the chart is "
                             "unreadable; split it into two charts.")
    for c in ys:
        _need_col(df, c)
    if agg not in _GROUP_CHART_AGGS:
        raise TransformError(f"agg must be one of {sorted(_GROUP_CHART_AGGS)}.")

    ts = pd.to_datetime(df[x], errors="coerce")
    frame = pd.DataFrame({"t": ts})
    for c in ys:
        frame[c] = pd.to_numeric(df[c], errors="coerce")
    frame = frame.dropna(subset=["t"])
    if frame.empty or not frame[ys].notna().any().any():
        raise TransformError(f"No datetime+numeric pairs between '{x}' and the "
                             f"selected column(s).")

    freq, period_label, fmt, span_days = _period_for(frame["t"])
    grouped = frame.set_index("t")[ys].resample(freq).agg(agg)
    grouped = grouped.dropna(how="all")
    if grouped.empty:
        raise TransformError("Nothing to plot after aggregation.")
    # Scale check: series whose magnitudes differ wildly are misleading on one
    # axis — say so rather than drawing a flat line next to a tall one.
    medians = {c: _finite(grouped[c].abs().median()) for c in ys}
    finite = [v for v in medians.values() if v not in (None, 0)]
    scale_note = None
    if len(finite) > 1 and max(finite) / min(finite) > 50:
        scale_note = ("These series differ in magnitude by more than 50× — on "
                      "one shared axis the smaller one reads as flat. Plot it "
                      "separately rather than trusting the comparison.")
    return {
        "kind": "multi_line", "x": x, "ys": list(ys), "agg": agg,
        "period": period_label,
        "labels": [t.strftime(fmt) for t in grouped.index],
        "series": [{"name": c, "values": [_finite(v) for v in grouped[c].values]}
                   for c in ys],
        "scale_note": scale_note,
        "stats": {"points": int(len(grouped)), "span_days": int(span_days),
                  "series": len(ys)},
    }


def _share(df, spec):
    """Parts of a whole for one categorical column. Beyond `top` slices the
    tail is folded into a single 'other' slice — a pie with 30 slivers is not
    a chart, and silently dropping the tail would misstate the whole."""
    col = spec.get("column")
    _need_col(df, col)
    top = max(2, min(_int_opt(spec, "top", 8), 12))
    vc = df[col].astype("string").value_counts(dropna=False)
    head = vc.head(top)
    labels = ["(missing)" if pd.isna(i) else str(i) for i in head.index]
    values = [int(v) for v in head.values]
    tail_n = int(vc.iloc[top:].sum()) if len(vc) > top else 0
    if tail_n:
        labels.append(f"other ({len(vc) - top} categories)")
        values.append(tail_n)
    total = int(sum(values))
    return {
        "kind": "share", "column": col, "labels": labels, "values": values,
        "percentages": [round(100.0 * v / total, 2) if total else 0.0
                        for v in values],
        "stats": {"unique": int(vc.shape[0]), "rows": total,
                  "shown": len(labels)},
    }


def _cdf(df, spec):
    """Cumulative distribution: 'what share of rows sit at or below X'. Read
    off the actual quantiles of the column — no binning, so nothing is
    smoothed away."""
    col = spec.get("column")
    _need_col(df, col)
    vals = _clean_numeric(df[col]).sort_values()
    if vals.empty:
        raise TransformError(f"Column '{col}' has no numeric values to plot.")
    n = int(vals.shape[0])
    points = max(20, min(_int_opt(spec, "points", 200), 500))
    qs = np.linspace(0.0, 1.0, min(points, n))
    xs = [_finite(v) for v in vals.quantile(qs).values]
    return {
        "kind": "cdf", "column": col,
        "x": xs, "y": [round(100.0 * q, 3) for q in qs],
        "stats": {"count": n, "min": _finite(vals.min()),
                  "p50": _finite(vals.quantile(0.5)),
                  "p90": _finite(vals.quantile(0.9)),
                  "max": _finite(vals.max())},
    }


# ── raw-vs-current comparison with SHARED axes ─────────────
def compare_overlay(raw_df: pd.DataFrame | None, cur_df: pd.DataFrame | None,
                    spec: dict) -> dict:
    """
    One chart, two series. Histograms share bin edges computed from BOTH sides
    so bar-for-bar comparison is valid; bars share one category list. A side
    missing the column contributes an all-zero series (and is flagged).
    """
    kind = spec.get("kind", "histogram")
    col = spec.get("column")
    if kind not in ("histogram", "bar"):
        raise TransformError("Compare supports 'histogram' or 'bar'.")

    def _series(df):
        if df is None or col not in getattr(df, "columns", []):
            return None
        return df[col]

    raw_s, cur_s = _series(raw_df), _series(cur_df)
    if raw_s is None and cur_s is None:
        raise TransformError(f"Column '{col}' is not present in either version.")

    if kind == "histogram":
        raw_v = _clean_numeric(raw_s) if raw_s is not None else pd.Series(dtype=float)
        cur_v = _clean_numeric(cur_s) if cur_s is not None else pd.Series(dtype=float)
        both = pd.concat([raw_v, cur_v])
        if both.empty:
            raise TransformError(f"Column '{col}' has no numeric values to plot.")
        bins = max(2, min(_int_opt(spec, "bins", 20), 100))
        lo, hi = float(both.min()), float(both.max())
        if hi <= lo:                                   # constant on both sides
            edges = np.array([lo, lo + 1.0])
        elif not np.isfinite(hi - lo):                 # span overflows float64
            raise TransformError(_UNBINNABLE)
        else:
            try:
                edges = np.histogram_bin_edges(both, bins=bins)
            except (ValueError, IndexError):
                raise TransformError(_UNBINNABLE)
        width = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
        raw_counts, _ = _histogram_counts(raw_v, edges)
        cur_counts, _ = _histogram_counts(cur_v, edges)
        labels = [f"{_fmt_edge(edges[i], width)}–{_fmt_edge(edges[i + 1], width)}"
                  for i in range(len(edges) - 1)]
        return {
            "kind": "compare", "chart": "histogram", "column": col,
            "labels": labels,
            "raw_values": [int(v) for v in raw_counts],
            "current_values": [int(v) for v in cur_counts],
            "raw_present": raw_s is not None, "current_present": cur_s is not None,
            "stats": {"raw_count": int(len(raw_v)), "current_count": int(len(cur_v))},
        }

    # bar: one shared category list ranked by combined frequency
    top = max(1, min(_int_opt(spec, "top", 15), 50))
    raw_vc = (raw_s.astype("string").fillna("(missing)").value_counts()
              if raw_s is not None else pd.Series(dtype="int64"))
    cur_vc = (cur_s.astype("string").fillna("(missing)").value_counts()
              if cur_s is not None else pd.Series(dtype="int64"))
    combined = raw_vc.add(cur_vc, fill_value=0).sort_values(ascending=False).head(top)
    labels = [str(i) for i in combined.index]
    return {
        "kind": "compare", "chart": "bar", "column": col,
        "labels": labels,
        "raw_values": [int(raw_vc.get(l, 0)) for l in labels],
        "current_values": [int(cur_vc.get(l, 0)) for l in labels],
        "raw_present": raw_s is not None, "current_present": cur_s is not None,
        "stats": {"raw_unique": int(raw_vc.shape[0]), "current_unique": int(cur_vc.shape[0])},
    }


# ── metric / condition counter ─────────────────────────────
def evaluate_metric(df: pd.DataFrame, condition: str) -> dict:
    """
    Count rows where a boolean condition holds. The condition is a pandas
    expression over `df`, e.g.  df["bath"] > df["bhk"] + 2
    Evaluated in the same locked-down sandbox as transforms.
    """
    if not condition or not condition.strip():
        raise TransformError("Condition is empty.")
    cond = condition.strip()
    if _looks_like_assignment(cond):
        raise TransformError("Enter a comparison (e.g. df[\"bath\"] > df[\"bhk\"] + 2), not an assignment.")
    reason = expression_violation(cond)
    if reason:
        raise TransformError(reason)

    try:
        mask = eval(cond, sandbox_globals(), {"df": df})  # noqa: S307 - sandboxed
    except Exception as e:  # noqa: BLE001
        raise TransformError(f"Condition failed: {e}")

    # Require a REAL boolean row-mask: silently bool()-ing a numeric result
    # (e.g. df["a"] - df["b"], a typo for a comparison) would count every
    # nonzero row and present a wrong number as a real answer.
    if not isinstance(mask, pd.Series):
        raise TransformError("Condition must compare columns and produce a per-row true/false result.")
    if len(mask) != len(df):
        raise TransformError("Condition must produce one true/false value per row.")
    if not (pd.api.types.is_bool_dtype(mask) or
            isinstance(mask.dtype, pd.BooleanDtype)):
        raise TransformError(
            "The condition produced numbers, not true/false values. Add a "
            "comparison — e.g. df[\"bath\"] - df[\"bhk\"] > 2 instead of "
            "df[\"bath\"] - df[\"bhk\"]."
        )
    mask = mask.fillna(False).astype(bool)

    matched = int(mask.sum())
    total = int(len(df))
    return {
        "condition": cond,
        "matched": matched,
        "total": total,
        "percentage": round(100.0 * matched / total, 2) if total else 0.0,
        # tiny breakdown for a match/no-match bar
        "breakdown": {"labels": ["matches", "non-matches"],
                      "values": [matched, total - matched]},
    }
