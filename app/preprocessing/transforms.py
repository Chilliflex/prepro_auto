"""
Transform engine — full developer control over the dataset.

Two layers:

1. PRESET OPERATIONS (safe, parameterised — no code execution):
     rename_column, drop_columns, drop_rows, create_column (constant or copy),
     cast_type, fillna, replace_values, filter_rows, merge_columns,
     apply_math (a math op between columns / with a scalar),
     map_values (categorical remap), strip/upper/lower (string ops),
     sort, drop_duplicates.

2. EXPRESSION (power users): a single pandas-style expression evaluated in a
   LOCKED-DOWN sandbox. Only the dataframe `df`, `pd`, `np`, and a small set of
   safe builtins are exposed. No imports, no dunder access, no file/network.
   This is safe for a LOCAL developer tool; for hosted/multi-tenant use it must
   be further sandboxed or disabled (flagged in the route).

Every transform returns (df, summary). The caller commits the result through the
versioning service, so every transform is undoable.
"""

from __future__ import annotations

import ast
import copy
import difflib
import re

import numpy as np
import pandas as pd


class TransformError(ValueError):
    """Raised when a transform is invalid or unsafe."""


def normalize_preset_params(operation: str, params: dict | None) -> dict:
    """Canonicalise common AI aliases before execution/code generation."""
    if params is not None and not isinstance(params, dict):
        raise TransformError("Operation parameters must be an object.")
    p = dict(params or {})
    if operation == "cast_type":
        if "to_type" not in p and "dtype" in p:
            p["to_type"] = p["dtype"]
        p.pop("dtype", None)
        types = {"int64": "int", "int32": "int", "integer": "int",
                 "float64": "float", "float32": "float", "str": "string",
                 "object": "string", "boolean": "bool", "datetime64[ns]": "datetime"}
        if isinstance(p.get("to_type"), str):
            value = p["to_type"].strip().lower()
            p["to_type"] = types.get(value, value)
    elif operation == "filter_expr":
        if "condition" not in p:
            p["condition"] = p.get("expr", p.get("expression", ""))
        p.pop("expr", None)
        p.pop("expression", None)
        mode = p.get("mode", "keep")
        if mode not in ("keep", "drop"):
            raise TransformError("Filter mode must be 'keep' or 'drop'.")
        p["mode"] = mode
    return p


# ════════════════════════════════════════════════════════════
# PRESET OPERATIONS
# ════════════════════════════════════════════════════════════
def _require(params: dict, *keys):
    for k in keys:
        if k not in params or params[k] is None:
            raise TransformError(f"Missing required parameter: '{k}'")


def op_rename_column(df, params):
    _require(params, "column", "new_name")
    col, new = params["column"], params["new_name"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    if new in df.columns and new != col:
        raise TransformError(f"Column '{new}' already exists.")
    df = df.rename(columns={col: new})
    return df, {"renamed": {col: new}}


def op_drop_columns(df, params):
    _require(params, "columns")
    cols = params["columns"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise TransformError(f"Columns not found: {missing}")
    df = df.drop(columns=cols)
    return df, {"dropped_columns": cols}


def op_drop_rows(df, params):
    """Drop rows by index list, or by a simple condition on a column."""
    if "indices" in params and params["indices"] is not None:
        idx = [i for i in params["indices"] if i in df.index]
        df = df.drop(index=idx).reset_index(drop=True)
        return df, {"dropped_rows": len(idx)}
    raise TransformError("Provide 'indices' to drop rows (or use filter_rows for conditions).")


def op_create_column(df, params):
    """Create a new column: constant value, or a copy of another column."""
    _require(params, "new_name")
    new = params["new_name"]
    if new in df.columns:
        raise TransformError(f"Column '{new}' already exists.")
    if "copy_from" in params and params["copy_from"]:
        src = params["copy_from"]
        if src not in df.columns:
            raise TransformError(f"Source column '{src}' not found.")
        df[new] = df[src]
    else:
        df[new] = params.get("value")
    return df, {"created_column": new}


def op_cast_type(df, params):
    _require(params, "column", "to_type")
    col, t = params["column"], params["to_type"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    try:
        if t == "int":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif t == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        elif t == "string":
            df[col] = df[col].astype("string")
        elif t == "category":
            df[col] = df[col].astype("category")
        elif t == "datetime":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif t == "bool":
            df[col] = df[col].astype("boolean")
        else:
            raise TransformError(f"Unknown target type '{t}'.")
    except TransformError:
        raise
    except Exception as e:  # noqa: BLE001
        raise TransformError(f"Cast failed: {e}")
    return df, {"cast": {col: t}}


def op_fillna(df, params):
    _require(params, "column")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    strat = params.get("strategy", "value")
    if strat == "value":
        df[col] = df[col].fillna(params.get("value"))
    elif strat == "mean":
        df[col] = df[col].fillna(pd.to_numeric(df[col], errors="coerce").mean())
    elif strat == "median":
        df[col] = df[col].fillna(pd.to_numeric(df[col], errors="coerce").median())
    elif strat == "mode":
        m = df[col].mode()
        if len(m):
            df[col] = df[col].fillna(m.iloc[0])
    elif strat == "ffill":
        df[col] = df[col].ffill()
    elif strat == "bfill":
        df[col] = df[col].bfill()
    else:
        raise TransformError(f"Unknown fill strategy '{strat}'.")
    return df, {"filled": col, "strategy": strat}


def op_replace_values(df, params):
    _require(params, "column", "find")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    find, replace = params["find"], params.get("replace")
    if isinstance(df[col].dtype, pd.CategoricalDtype):
        # Series.replace on a categorical is deprecated (pandas FutureWarning).
        # Renaming the category is the supported path when the replacement stays
        # unique; otherwise go through object and re-categorise.
        cats = df[col].cat.categories
        if find in cats and replace not in cats:
            df[col] = df[col].cat.rename_categories({find: replace})
        else:
            df[col] = df[col].astype(object).replace(find, replace).astype("category")
    else:
        df[col] = df[col].replace(find, replace)
    return df, {"replaced_in": col}


_CMP = {
    "==": lambda s, v: s == v, "!=": lambda s, v: s != v,
    ">": lambda s, v: s > v, ">=": lambda s, v: s >= v,
    "<": lambda s, v: s < v, "<=": lambda s, v: s <= v,
    "contains": lambda s, v: s.astype("string").str.contains(str(v), na=False),
    "notna": lambda s, v: s.notna(), "isna": lambda s, v: s.isna(),
}


def op_filter_rows(df, params):
    """Keep rows where column <op> value (others dropped)."""
    _require(params, "column", "op")
    col, op = params["column"], params["op"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    if op not in _CMP:
        raise TransformError(f"Unknown operator '{op}'.")
    val = params.get("value")
    # Coerce numeric comparison values when the column is numeric.
    if op in {">", ">=", "<", "<="}:
        s = pd.to_numeric(df[col], errors="coerce")
        try:
            val = float(val)
        except (TypeError, ValueError):
            raise TransformError(f"Value for '{op}' must be numeric.")
    else:
        s = df[col]
    mask = _CMP[op](s, val)
    kept = int(mask.sum())
    df = df[mask].reset_index(drop=True)
    return df, {"filtered_keep": kept, "condition": f"{col} {op} {val}"}


def op_filter_expr(df, params):
    """
    Keep or drop rows by a boolean condition over the whole dataframe, e.g.
    keep rows where (df["bath"] + 2) <= df["bhk"]. This handles column-to-column
    comparisons that the simple filter_rows cannot.

    params:
      condition : a pandas boolean expression over df (sandboxed)
      mode      : "keep" (default) keeps matching rows; "drop" removes them
    """
    _require(params, "condition")
    cond = str(params["condition"])
    mode = params.get("mode", "keep")
    # Reuse the same safety checks as expressions.
    _require_safe_expression(cond)
    try:
        mask = eval(cond, sandbox_globals(), {"df": df})  # noqa: S307 - sandboxed
    except Exception as e:  # noqa: BLE001
        raise TransformError(f"Condition failed: {e}")
    if not isinstance(mask, pd.Series):
        raise TransformError("Condition must produce one true/false value per row.")
    mask = mask.fillna(False).astype(bool)
    if len(mask) != len(df):
        raise TransformError("Condition must produce one true/false value per row.")
    before = len(df)
    if mode == "drop":
        kept_mask = ~mask
    else:
        kept_mask = mask
    out = df[kept_mask].reset_index(drop=True)
    return out, {"mode": mode, "condition": cond,
                 "rows_removed": before - len(out), "rows_kept": len(out)}


def op_merge_columns(df, params):
    """Combine several columns into one via a separator (string join)."""
    _require(params, "columns", "new_name")
    cols, new = params["columns"], params["new_name"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise TransformError(f"Columns not found: {missing}")
    sep = params.get("separator", "_")
    df[new] = df[cols].astype("string").agg(sep.join, axis=1)
    if params.get("drop_originals"):
        df = df.drop(columns=cols)
    return df, {"merged_into": new, "from": cols}


_MATH = {
    "add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b,
    "power": lambda a, b: a ** b, "modulo": lambda a, b: a % b,
}


def op_apply_math(df, params):
    """
    new = left <math> right, where left is a column and right is either another
    column ('right_column') or a scalar ('right_value').
    """
    _require(params, "left_column", "operator", "new_name")
    left, op, new = params["left_column"], params["operator"], params["new_name"]
    if left not in df.columns:
        raise TransformError(f"Column '{left}' not found.")
    if op not in _MATH:
        raise TransformError(f"Unknown math operator '{op}'.")
    a = pd.to_numeric(df[left], errors="coerce")
    if params.get("right_column"):
        rc = params["right_column"]
        if rc not in df.columns:
            raise TransformError(f"Column '{rc}' not found.")
        b = pd.to_numeric(df[rc], errors="coerce")
    elif params.get("right_value") is not None:
        try:
            b = float(params["right_value"])
        except (TypeError, ValueError):
            raise TransformError("right_value must be numeric.")
    else:
        raise TransformError("Provide right_column or right_value.")
    df[new] = _MATH[op](a, b)
    return df, {"computed": new, "formula": f"{left} {op} {params.get('right_column') or params.get('right_value')}"}


def op_map_values(df, params):
    """Remap categorical values via a dict (e.g. {'M':0,'F':1})."""
    _require(params, "column", "mapping")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    df[col] = df[col].map(params["mapping"]).where(
        df[col].isin(params["mapping"].keys()), df[col]
    ) if params.get("keep_unmapped") else df[col].map(params["mapping"])
    return df, {"mapped": col}


def op_string_op(df, params):
    """Apply a string transform to a column: upper, lower, strip, title."""
    _require(params, "column", "string_op")
    col, sop = params["column"], params["string_op"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    s = df[col].astype("string")
    fns = {"upper": s.str.upper, "lower": s.str.lower,
           "strip": s.str.strip, "title": s.str.title}
    if sop not in fns:
        raise TransformError(f"Unknown string op '{sop}'.")
    df[col] = fns[sop]()
    return df, {"string_op": {col: sop}}


def op_extract_number(df, params):
    """
    Extract the first number from each cell of a text column.
    Turns '2BHK'->2, '3 bedroom'->3, '4 bhk flat'->4, '1,250 sqft'->1250.
    By default produces a float column (so partial/decimal values survive); set
    as_int=true to coerce to a nullable integer.
    """
    _require(params, "column")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    # Pull the first integer/decimal run from the string form of each value.
    extracted = (
        df[col].astype("string")
        .str.replace(",", "", regex=False)          # 1,250 -> 1250
        .str.extract(r"(\d+\.?\d*)", expand=False)   # first number
    )
    out = pd.to_numeric(extracted, errors="coerce")
    if params.get("as_int"):
        out = out.astype("Int64")
    target = params.get("new_name") or col
    df[target] = out
    return df, {"extracted_number_into": target, "from": col}


def op_regex_replace(df, params):
    """Replace text matching a regex pattern in a column (vectorised, safe)."""
    _require(params, "column", "pattern")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    pattern = params["pattern"]
    repl = params.get("replace", "")
    try:
        df[col] = df[col].astype("string").str.replace(pattern, repl, regex=True)
    except Exception as e:  # noqa: BLE001 - bad regex from user
        raise TransformError(f"Invalid regex: {e}")
    return df, {"regex_replaced_in": col}


_GROUP_AGGS = {
    "mean", "sum", "count", "min", "max", "median", "std", "var", "nunique",
}
# Aggregations that need a numeric value column (the rest work on any dtype).
_NUMERIC_AGGS = {"mean", "sum", "min", "max", "median", "std", "var"}


def op_group_aggregate(df, params):
    """
    Group-aggregate feature: for each row, the aggregate of `value_column` over
    its group (defined by `group_by`), broadcast back as a new column.

    Example: average house price per location ->
        group_by="location", value_column="price", agg="mean"
        -> new column "price_mean_by_location" giving each row its location's
           mean price (a classic, leakage-aware feature-engineering move).

    params:
      group_by     : column name, or list of column names (comma-separated string ok)
      value_column : the column to aggregate
      agg          : one of mean/sum/count/min/max/median/std/var/nunique
      new_name     : optional output column name (auto-named if omitted)
    """
    _require(params, "group_by", "value_column", "agg")
    group_by = params["group_by"]
    if isinstance(group_by, str):
        group_by = [g.strip() for g in group_by.split(",") if g.strip()]
    if not group_by:
        raise TransformError("group_by needs at least one column.")
    value_col = params["value_column"]
    agg = str(params["agg"]).lower()
    if agg not in _GROUP_AGGS:
        raise TransformError(f"Unknown agg '{agg}'. Use one of {sorted(_GROUP_AGGS)}.")
    missing = [c for c in (group_by + [value_col]) if c not in df.columns]
    if missing:
        raise TransformError(f"Columns not found: {missing}")

    new = params.get("new_name") or f"{value_col}_{agg}_by_{'_'.join(group_by)}"
    if new in df.columns and new != value_col:
        raise TransformError(f"Column '{new}' already exists. Pass a different new_name.")

    values = df[value_col]
    if agg in _NUMERIC_AGGS:
        values = pd.to_numeric(values, errors="coerce")
    # Broadcast the per-group aggregate back to every row (groupby-transform).
    df[new] = values.groupby([df[g] for g in group_by]).transform(agg)
    return df, {"group_aggregate": new, "group_by": group_by,
                "value_column": value_col, "agg": agg}


def op_sort(df, params):
    _require(params, "column")
    col = params["column"]
    if col not in df.columns:
        raise TransformError(f"Column '{col}' not found.")
    df = df.sort_values(col, ascending=params.get("ascending", True)).reset_index(drop=True)
    return df, {"sorted_by": col}


def op_drop_duplicates(df, params):
    subset = params.get("columns") or None
    before = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    return df, {"removed_duplicates": before - len(df)}


# ════════════════════════════════════════════════════════════
# PANDAS CODE GENERATION
# ════════════════════════════════════════════════════════════
# Turn a preset step into the equivalent runnable pandas, so an AI-proposed (or
# UI-built) plan can be copied straight into a notebook operating on a variable
# named `df`. This mirrors each op_* implementation above — when an op changes,
# its snippet here must change with it.

def _pyrepr(v) -> str:
    """A safe literal representation for embedding user values in code."""
    return repr(v)


def _step_to_pandas(op: str, p: dict) -> str:
    p = normalize_preset_params(op, p)
    cols = p.get("columns")
    if op == "rename_column":
        return f'df = df.rename(columns={{{_pyrepr(p.get("column"))}: {_pyrepr(p.get("new_name"))}}})'
    if op == "drop_columns":
        return f'df = df.drop(columns={_pyrepr(cols or [])})'
    if op == "drop_rows":
        return (f'df = df.drop(index={_pyrepr(p.get("indices") or [])}, '
                f'errors="ignore").reset_index(drop=True)')
    if op == "create_column":
        if p.get("copy_from"):
            return f'df[{_pyrepr(p.get("new_name"))}] = df[{_pyrepr(p.get("copy_from"))}]'
        return f'df[{_pyrepr(p.get("new_name"))}] = {_pyrepr(p.get("value"))}'
    if op == "cast_type":
        col, t = _pyrepr(p.get("column")), p.get("to_type")
        casts = {
            "int": f'df[{col}] = pd.to_numeric(df[{col}], errors="coerce").astype("Int64")',
            "float": f'df[{col}] = pd.to_numeric(df[{col}], errors="coerce").astype(float)',
            "string": f'df[{col}] = df[{col}].astype("string")',
            "category": f'df[{col}] = df[{col}].astype("category")',
            "datetime": f'df[{col}] = pd.to_datetime(df[{col}], errors="coerce")',
            "bool": f'df[{col}] = df[{col}].astype("boolean")',
        }
        return casts.get(t, f"# unknown cast type {t!r}")
    if op == "fillna":
        col, strat = _pyrepr(p.get("column")), p.get("strategy", "value")
        fills = {
            "value": f'df[{col}] = df[{col}].fillna({_pyrepr(p.get("value"))})',
            "mean": f'df[{col}] = df[{col}].fillna(pd.to_numeric(df[{col}], errors="coerce").mean())',
            "median": f'df[{col}] = df[{col}].fillna(pd.to_numeric(df[{col}], errors="coerce").median())',
            "mode": (f'_mode = df[{col}].mode()\n'
                     f'df[{col}] = df[{col}].fillna(_mode.iloc[0]) if len(_mode) else df[{col}]'),
            "ffill": f'df[{col}] = df[{col}].ffill()',
            "bfill": f'df[{col}] = df[{col}].bfill()',
        }
        return fills.get(strat, f"# unknown fill strategy {strat!r}")
    if op == "replace_values":
        col = _pyrepr(p.get("column"))
        find, repl = _pyrepr(p.get("find")), _pyrepr(p.get("replace"))
        # Categorical columns need the object round-trip the engine uses;
        # Series.replace on a categorical is deprecated and behaves differently.
        return (f'_col = df[{col}]\n'
                f'df[{col}] = (_col.astype(object).replace({find}, {repl}).astype("category")\n'
                f'             if isinstance(_col.dtype, pd.CategoricalDtype)\n'
                f'             else _col.replace({find}, {repl}))')
    if op == "filter_rows":
        col, cmp_op, v = _pyrepr(p.get("column")), p.get("op", "=="), p.get("value")
        if cmp_op == "contains":
            return f'df = df[df[{col}].astype(str).str.contains({_pyrepr(str(v))}, na=False)].reset_index(drop=True)'
        if cmp_op == "isna":
            return f'df = df[df[{col}].isna()].reset_index(drop=True)'
        if cmp_op == "notna":
            return f'df = df[df[{col}].notna()].reset_index(drop=True)'
        if cmp_op in (">", ">=", "<", "<="):
            # op_filter_rows coerces the column to numeric AND the value to
            # float; without both, a text column compares lexicographically and
            # silently keeps different rows than the workbench did.
            try:
                num_v = float(v)
            except (TypeError, ValueError):
                return f"# filter_rows: value {v!r} is not numeric for operator {cmp_op}"
            return (f'df = df[pd.to_numeric(df[{col}], errors="coerce") '
                    f'{cmp_op} {num_v!r}].reset_index(drop=True)')
        return f'df = df[df[{col}] {cmp_op} {_pyrepr(v)}].reset_index(drop=True)'
    if op == "filter_expr":
        cond = str(p.get("condition", ""))
        # The condition is user/LLM text spliced into generated source: validate
        # it exactly as the engine does, or a crafted string escapes the
        # subscript and the snippet runs statements the workbench refused.
        violation = expression_violation(cond)
        if violation:
            return f"# filter_expr condition rejected: {violation}"
        keep = p.get("mode", "keep") != "drop"
        # op_filter_expr does mask.fillna(False).astype(bool); without it an
        # NA-bearing mask raises here but succeeds in the workbench.
        negate = "" if keep else "~"
        return (f'_mask = ({cond}).fillna(False).astype(bool)\n'
                f'df = df[{negate}_mask].reset_index(drop=True)')
    if op == "merge_columns":
        sep = _pyrepr(p.get("separator", "_"))
        line = (f'df[{_pyrepr(p.get("new_name"))}] = '
                f'df[{_pyrepr(cols or [])}].astype("string").agg({sep}.join, axis=1)')
        if p.get("drop_originals"):
            line += f'\ndf = df.drop(columns={_pyrepr(cols or [])})'
        return line
    if op == "apply_math":
        ops = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/",
               "power": "**", "modulo": "%"}
        sym = ops.get(p.get("operator"), "?")
        left = f'pd.to_numeric(df[{_pyrepr(p.get("left_column"))}], errors="coerce")'
        if p.get("right_column"):
            right = f'pd.to_numeric(df[{_pyrepr(p.get("right_column"))}], errors="coerce")'
        else:
            # float() matters: an int literal overflows int64 on power/multiply
            # where the engine's float arithmetic does not.
            try:
                right = _pyrepr(float(p.get("right_value")))
            except (TypeError, ValueError):
                return f"# apply_math: right_value {p.get('right_value')!r} is not numeric"
        return f'df[{_pyrepr(p.get("new_name"))}] = {left} {sym} {right}'
    if op == "map_values":
        col, mapping = _pyrepr(p.get("column")), _pyrepr(p.get("mapping") or {})
        if p.get("keep_unmapped"):
            return (f'df[{col}] = df[{col}].map({mapping})'
                    f'.where(df[{col}].isin({mapping}), df[{col}])')
        return f'df[{col}] = df[{col}].map({mapping})'
    if op == "string_op":
        return (f'df[{_pyrepr(p.get("column"))}] = df[{_pyrepr(p.get("column"))}]'
                f'.astype("string").str.{p.get("string_op", "strip")}()')
    if op == "extract_number":
        col = _pyrepr(p.get("column"))
        target = _pyrepr(p.get("new_name") or p.get("column"))
        line = (f'df[{target}] = pd.to_numeric(df[{col}].astype("string")'
                f'.str.replace(",", "", regex=False)'
                f'.str.extract(r"(\\d+\\.?\\d*)", expand=False), errors="coerce")')
        if p.get("as_int"):
            line += '.astype("Int64")'
        return line
    if op == "regex_replace":
        return (f'df[{_pyrepr(p.get("column"))}] = df[{_pyrepr(p.get("column"))}]'
                f'.astype("string").str.replace({_pyrepr(p.get("pattern"))}, '
                f'{_pyrepr(p.get("replace", ""))}, regex=True)')
    if op == "group_aggregate":
        group_by = p.get("group_by")
        if isinstance(group_by, str):
            group_by = [g.strip() for g in group_by.split(",") if g.strip()]
        agg = str(p.get("agg", "")).lower()          # op_group_aggregate lowercases
        value_col = p.get("value_column")
        new = p.get("new_name") or f'{value_col}_{agg}_by_{"_".join(group_by or [])}'
        # Numeric aggregations coerce the value column first; without it a text
        # column silently concatenates on sum and compares lexically on min/max.
        keys = "[" + ", ".join(f'df[{_pyrepr(g)}]' for g in (group_by or [])) + "]"
        if agg in _NUMERIC_AGGS:
            values = f'pd.to_numeric(df[{_pyrepr(value_col)}], errors="coerce")'
        else:
            values = f'df[{_pyrepr(value_col)}]'
        return f'df[{_pyrepr(new)}] = {values}.groupby({keys}).transform({_pyrepr(agg)})'
    if op == "sort":
        # Pass ascending through unchanged: bool(None) would silently sort
        # descending where op_sort raises.
        asc = p.get("ascending", True)
        return (f'df = df.sort_values({_pyrepr(p.get("column"))}, '
                f'ascending={_pyrepr(asc)}).reset_index(drop=True)')
    if op == "drop_duplicates":
        subset = f'subset={_pyrepr(cols)}' if cols else ""
        return f'df = df.drop_duplicates({subset}).reset_index(drop=True)'
    return f"# no pandas equivalent for operation {op!r}"


def to_pandas_code(proposal: dict) -> str:
    """
    Render a validated proposal (kind=batch steps, or kind=expression) as a
    runnable pandas snippet for a notebook where the dataframe is named `df`.
    """
    if proposal.get("kind") == "expression":
        expr = proposal.get("expression", "")
        target = proposal.get("target_column")
        return f'df[{_pyrepr(target)}] = {expr}' if target else f'df = {expr}'
    lines = []
    for step in proposal.get("steps") or []:
        op = step.get("operation")
        params = dict(step.get("params") or {})
        cols = params.get("columns")
        # Per-column fan-out mirrors apply_batch.
        if op in _PER_COLUMN_OPS and isinstance(cols, list) and cols:
            for c in cols:
                p = {k: v for k, v in params.items() if k != "columns"}
                p["column"] = c
                lines.append(_step_to_pandas(op, p))
        else:
            lines.append(_step_to_pandas(op, params))
    return "\n".join(lines)


def to_expression_code(proposal: dict, frame: pd.DataFrame | None = None) -> str | None:
    """Compile compatible notebook assignments into ONE sandbox expression.

    AST substitution carries the dataframe and temporary masks forward, keeping
    preparation such as casts/extraction. No generated notebook code is executed.
    Unsupported statements or oversized expressions return None.
    """
    if proposal.get("kind") == "expression":
        expr = proposal.get("expression")
        return expr if isinstance(expr, str) and not expression_violation(expr) else None
    steps = proposal.get("steps") or []
    if not steps:
        return None
    # Prefer df[keep_condition] for a simple drop filter, only when simplifying
    # the comparison preserves the original mask's missing-value behaviour.
    if len(steps) == 1 and steps[0].get("operation") == "filter_expr" and frame is not None:
        p = normalize_preset_params("filter_expr", steps[0].get("params"))
        condition = p["condition"]
        if isinstance(condition, str) and not expression_violation(condition):
            predicate = ast.parse(condition, mode="eval").body
            if p["mode"] == "drop" and isinstance(predicate, ast.Compare) and len(predicate.ops) == 1:
                inverse = {ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.Lt: ast.GtE,
                           ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
                opposite = inverse.get(type(predicate.ops[0]))
                if opposite:
                    candidate = copy.deepcopy(predicate)
                    candidate.ops = [opposite()]
                    try:
                        original = eval(condition, sandbox_globals(), {"df": frame})
                        keep = eval(ast.unparse(candidate), sandbox_globals(), {"df": frame})
                        if keep.fillna(False).astype(bool).equals(~original.fillna(False).astype(bool)):
                            simplified = f"df[{ast.unparse(candidate)}]"
                            if not expression_violation(simplified):
                                return simplified
                    except Exception:
                        pass
    bindings = {"df": ast.Name(id="df", ctx=ast.Load())}

    class InlineNames(ast.NodeTransformer):
        def visit_Subscript(self, node):
            if (isinstance(node.value, ast.Name) and node.value.id == "df"
                    and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
                frame_node = copy.deepcopy(bindings["df"])
                # Reading one column after assign needs that column's Series,
                # not another copy of the entire prepared dataframe.
                while (isinstance(frame_node, ast.Call) and isinstance(frame_node.func, ast.Attribute)
                       and frame_node.func.attr == "assign" and not frame_node.args):
                    for keyword in frame_node.keywords:
                        if keyword.arg is None and isinstance(keyword.value, ast.Dict):
                            for key, value in zip(keyword.value.keys, keyword.value.values):
                                if isinstance(key, ast.Constant) and key.value == node.slice.value:
                                    return copy.deepcopy(value)
                        elif keyword.arg == node.slice.value:
                            return copy.deepcopy(keyword.value)
                    frame_node = frame_node.func.value
                return ast.Subscript(value=frame_node, slice=copy.deepcopy(node.slice), ctx=ast.Load())
            return self.generic_visit(node)

        def visit_Name(self, node):
            return copy.deepcopy(bindings.get(node.id, node))

    try:
        source = to_pandas_code(proposal)
        # A rejected/unsupported step may be represented by a comment in the
        # notebook generator. Never convert only the remaining prefix of a plan.
        if any(line.lstrip().startswith("#") for line in source.splitlines()):
            return None
        statements = ast.parse(source).body
        if not statements:
            return None
        changed = False
        for statement in statements:
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                return None
            value = InlineNames().visit(copy.deepcopy(statement.value))
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                if target.id in ("pd", "np"):
                    return None
                bindings[target.id] = value
                changed |= target.id == "df"
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and target.value.id == "df" and isinstance(target.slice, ast.Constant)
                  and isinstance(target.slice.value, str)):
                bindings["df"] = ast.Call(
                    func=ast.Attribute(value=copy.deepcopy(bindings["df"]), attr="assign", ctx=ast.Load()),
                    args=[], keywords=[ast.keyword(arg=None, value=ast.Dict(keys=[target.slice], values=[value]))],
                )
                changed = True
            else:
                return None
        if not changed:
            return None
        result = bindings["df"]
        # The Expression engine already resets the final table's index.
        if (isinstance(result, ast.Call) and isinstance(result.func, ast.Attribute)
                and result.func.attr == "reset_index" and not result.args
                and len(result.keywords) == 1 and result.keywords[0].arg == "drop"
                and isinstance(result.keywords[0].value, ast.Constant)
                and result.keywords[0].value.value is True):
            result = result.func.value
        expr = ast.unparse(ast.fix_missing_locations(result))
        return None if expression_violation(expr) else expr
    except (SyntaxError, TransformError, TypeError, ValueError):
        return None


PRESETS = {
    "rename_column": op_rename_column,
    "drop_columns": op_drop_columns,
    "drop_rows": op_drop_rows,
    "create_column": op_create_column,
    "cast_type": op_cast_type,
    "fillna": op_fillna,
    "replace_values": op_replace_values,
    "filter_rows": op_filter_rows,
    "filter_expr": op_filter_expr,
    "merge_columns": op_merge_columns,
    "apply_math": op_apply_math,
    "map_values": op_map_values,
    "string_op": op_string_op,
    "extract_number": op_extract_number,
    "regex_replace": op_regex_replace,
    "group_aggregate": op_group_aggregate,
    "sort": op_sort,
    "drop_duplicates": op_drop_duplicates,
}


def apply_preset(df: pd.DataFrame, operation: str, params: dict):
    if operation not in PRESETS:
        raise TransformError(f"Unknown operation '{operation}'.")
    df = df.copy()
    return PRESETS[operation](df, normalize_preset_params(operation, params))


# Operations that act on a single column via a "column" param. When a batch
# targets multiple columns, these are fanned out — applied once per column.
_PER_COLUMN_OPS = {
    "cast_type", "fillna", "replace_values", "string_op", "map_values",
    "extract_number", "regex_replace",
}


def apply_batch(df: pd.DataFrame, steps: list[dict]):
    """
    Apply a sequence of operations in order, returning (df, [summaries]).

    Each step is {"operation": str, "params": {...}}. A step may target multiple
    columns at once via params["columns"] = [...]; for per-column operations
    (cast_type, fillna, replace_values, string_op, map_values) the same op is
    applied to each listed column. Operations that are inherently multi-column
    (merge_columns, drop_columns) or single-target (rename, apply_math, etc.)
    use their params directly.

    The whole batch is applied to one working copy so the caller can commit it
    as a single undoable version.
    """
    if not steps:
        raise TransformError("No operations provided.")
    work = df.copy()
    summaries = []
    for i, step in enumerate(steps):
        op = step.get("operation")
        params = normalize_preset_params(op, step.get("params"))
        if op not in PRESETS:
            raise TransformError(f"Step {i + 1}: unknown operation '{op}'.")

        # Fan out per-column ops when multiple columns are selected.
        cols = params.get("columns")
        if op in _PER_COLUMN_OPS and isinstance(cols, list) and cols:
            for c in cols:
                p = {k: v for k, v in params.items() if k != "columns"}
                p["column"] = c
                work, s = PRESETS[op](work, p)
                summaries.append({"operation": op, "column": c, **s})
        else:
            work, s = PRESETS[op](work, params)
            summaries.append({"operation": op, **s})
    return work, summaries


# ════════════════════════════════════════════════════════════
# SANDBOXED EXPRESSION
# ════════════════════════════════════════════════════════════
# The expression is validated on its SYNTAX TREE, not with substring matching.
# The old regex blacklist had two classes of false positive that made the
# feature unusable on real data: any keyword argument (errors="coerce") tripped
# the assignment detector, and any column whose NAME contained a blocked word
# (df["important_flag"], df["opening_price"]) tripped the token filter. Parsing
# with ast.parse(mode="eval") makes both legal by construction — a kwarg '=' is
# valid inside an expression, a real assignment is a SyntaxError, and string
# literals are data, not code.

import ast

# Builtin-like names that must never be callable, even though none of them are
# in the eval namespace anyway (defense in depth + a clear error message).
_BLOCKED_NAMES = {
    "eval", "exec", "open", "compile", "globals", "locals", "getattr",
    "setattr", "delattr", "input", "breakpoint", "__import__", "vars",
    "memoryview", "exit", "quit",
}

# ── the `pd` / `np` the expression actually sees ───────────
# NOT the real modules. Handing over the real `pandas` module hands over its
# whole submodule graph, and every module in it carries its own imports as
# plain attributes: `pd.compat.os` and `pd.io.common.os` ARE the os module, so
# `pd.compat.os.spawnv(...)` is remote code execution no matter how many method
# names are blacklisted. The same goes for `np.lib.npyio`, `np.testing`, etc.
#
# So the sandbox exposes curated namespaces holding only vetted callables and
# constants. Anything not listed here does not exist inside an expression —
# module traversal has nowhere to start. Add to these lists to widen the API;
# never expose a module object.
class _SafeNamespace:
    """A tiny read-only namespace: only the names given, nothing behind them."""

    def __init__(self, label: str, members: dict):
        self._label = label
        self._members = members

    def __getattr__(self, name):
        try:
            return self._members[name]
        except KeyError:
            raise AttributeError(
                f"'{self._label}.{name}' is not available inside expressions. "
                f"Available: {', '.join(sorted(self._members))}"
            ) from None

    def __dir__(self):
        return sorted(self._members)


def _build_pd_namespace():
    return _SafeNamespace("pd", {
        # conversion / parsing
        "to_numeric": pd.to_numeric, "to_datetime": pd.to_datetime,
        "to_timedelta": pd.to_timedelta,
        # binning / encoding helpers
        "cut": pd.cut, "qcut": pd.qcut, "factorize": pd.factorize,
        "get_dummies": pd.get_dummies,
        # null handling
        "isna": pd.isna, "isnull": pd.isnull, "notna": pd.notna, "notnull": pd.notnull,
        # construction / combination
        "Series": pd.Series, "DataFrame": pd.DataFrame, "concat": pd.concat,
        "merge": pd.merge, "unique": pd.unique, "date_range": pd.date_range,
        # scalars and types
        "Timestamp": pd.Timestamp, "Timedelta": pd.Timedelta,
        "NA": pd.NA, "NaT": pd.NaT,
        "Categorical": pd.Categorical, "CategoricalDtype": pd.CategoricalDtype,
    })


def _build_np_namespace():
    return _SafeNamespace("np", {
        # math
        "log": np.log, "log1p": np.log1p, "log10": np.log10, "log2": np.log2,
        "exp": np.exp, "expm1": np.expm1, "sqrt": np.sqrt, "cbrt": np.cbrt,
        "abs": np.abs, "absolute": np.absolute, "sign": np.sign,
        "power": np.power, "square": np.square, "reciprocal": np.reciprocal,
        "floor": np.floor, "ceil": np.ceil, "round": np.round, "trunc": np.trunc,
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
        "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
        "mod": np.mod, "remainder": np.remainder,
        # selection / comparison
        "where": np.where, "select": np.select, "clip": np.clip,
        "maximum": np.maximum, "minimum": np.minimum,
        "isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite,
        "logical_and": np.logical_and, "logical_or": np.logical_or,
        "logical_not": np.logical_not, "logical_xor": np.logical_xor,
        # aggregation
        "mean": np.mean, "median": np.median, "std": np.std, "var": np.var,
        "sum": np.sum, "prod": np.prod, "min": np.min, "max": np.max,
        "percentile": np.percentile, "quantile": np.quantile,
        "nanmean": np.nanmean, "nanmedian": np.nanmedian, "nanstd": np.nanstd,
        "cumsum": np.cumsum, "cumprod": np.cumprod, "diff": np.diff,
        # array building / shaping
        "array": np.array, "asarray": np.asarray, "arange": np.arange,
        "linspace": np.linspace, "zeros": np.zeros, "ones": np.ones,
        "full": np.full, "repeat": np.repeat, "tile": np.tile,
        "unique": np.unique, "sort": np.sort, "argsort": np.argsort,
        "digitize": np.digitize, "histogram": np.histogram,
        # constants and dtypes
        "nan": np.nan, "inf": np.inf, "pi": np.pi, "e": np.e,
        "int32": np.int32, "int64": np.int64, "float32": np.float32,
        "float64": np.float64, "bool_": np.bool_,
    })


_PD_SAFE = _build_pd_namespace()
_NP_SAFE = _build_np_namespace()


def sandbox_globals() -> dict:
    """The ONLY globals an expression ever sees: no builtins, no real modules."""
    return {"__builtins__": _SAFE_BUILTINS, "pd": _PD_SAFE, "np": _NP_SAFE}

# Attribute names that reach code execution, the filesystem, or arbitrary
# callables. This is now a SECOND line of defence — the curated namespaces above
# are the primary one — because attributes are also resolved on real pandas and
# numpy OBJECTS (`df`, Series, ndarray), which carry their own escape hatches:
# `.to_csv` writes files, `.plot` reaches matplotlib, `.style` reaches a Styler
# that can export, `.dump` pickles to disk, and the `.apply` family runs a
# callable we cannot vet. `.eval`/`.query` parse strings as code WITH real
# builtins, so they are the sharpest edge of all.
#
# `.map`/`.agg`/`.transform` ARE allowed: with lambdas and comprehensions
# blocked at the AST level, the only callables reachable are the safe builtins
# and the curated pd/np functions, so dict-maps and named aggregations
# ("mean", "sum") work — the everyday developer moves.
_BLOCKED_ATTRS = {
    "eval", "query", "apply", "applymap", "pipe", "system", "popen",
    # object serialisation / rendering that can hit disk
    "dump", "dumps", "plot", "style", "info", "hist", "boxplot",
    "to_xarray", "tofile", "tobytes", "memmap",
    # numpy file I/O (savez_compressed included — the audit found it missing)
    "load", "loadtxt", "genfromtxt", "fromfile", "save", "savez",
    "savez_compressed", "savetxt", "DataSource",
    # pandas file writers (including buffer-taking renderers)
    "to_csv", "to_pickle", "to_parquet", "to_sql", "to_excel", "to_json",
    "to_feather", "to_hdf", "to_clipboard", "to_html", "to_latex",
    "to_markdown", "to_string", "to_stata", "to_gbq", "to_orc",
    # pandas file readers / handles
    "read_csv", "read_pickle", "read_sql", "read_sql_query", "read_sql_table",
    "read_parquet", "read_excel", "read_json", "read_html", "read_table",
    "read_fwf", "read_xml", "read_feather", "read_orc", "read_stata",
    "read_sas", "read_spss", "read_hdf", "read_clipboard", "read_gbq",
    "ExcelWriter", "ExcelFile", "HDFStore",
}

# Attributes that expose a module or the import machinery. Reaching any of them
# is how the `os` module became callable, so they are refused by name too, even
# though the curated namespaces already keep them out of reach.
_MODULE_LIKE_ATTRS = {
    "os", "sys", "subprocess", "shutil", "socket", "pickle", "importlib",
    "builtins", "compat", "core", "io", "lib", "util", "utils", "testing",
    "api", "f2py", "distutils", "ctypeslib", "random", "linalg", "ma",
    "char", "rec", "matrixlib", "polynomial", "fft", "npyio", "common",
    "pyplot", "plt", "matplotlib", "tseries", "errors", "offsets", "arrays",
}

# `to_*` names that are conversions, not file writes — allowed despite the
# prefix rule below.
_SAFE_TO_ATTRS = {
    "to_numeric", "to_datetime", "to_timedelta", "to_dict", "to_list",
    "to_numpy", "to_frame", "to_series", "to_period", "to_pydatetime",
    "to_flat_index", "to_records",
}

# Node types that smuggle statements or callables into an expression.
_BLOCKED_NODES = (
    ast.Lambda, ast.Await, ast.NamedExpr,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)

# A minimal, safe namespace of builtins.
_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "round": round, "len": len,
    "sum": sum, "sorted": sorted, "str": str, "int": int, "float": float,
    "bool": bool, "list": list, "dict": dict, "range": range, "zip": zip,
}


def expression_violation(expr: str) -> str | None:
    """
    Validate a sandbox expression. Returns None when it is safe to evaluate,
    or a human-readable reason when it is not.
    """
    if not expr or not expr.strip():
        return "Expression is empty."
    if len(expr) > 2000:
        return "Expression too long."

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        # Distinguish the classic mistake — pasting a full assignment
        # statement — from ordinary broken syntax, and guide accordingly.
        try:
            module = ast.parse(expr.strip())
        except SyntaxError:
            return "Not valid Python syntax. Enter a single pandas expression."
        if any(isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
               for node in module.body):
            return (
                "Enter only the right-hand side expression, not a full "
                "'df[...] = ...' assignment, and put the column name in the "
                "'Assign result to column' box."
            )
        return "Enter a single expression (statements like loops or imports are not allowed)."

    for node in ast.walk(tree):
        if isinstance(node, _BLOCKED_NODES):
            return ("Lambdas, comprehensions, and assignment expressions are not "
                    "allowed. Use vectorised pandas/numpy operations instead.")
        if isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            return f"'{node.id}' is not allowed in expressions."
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_"):
                return "Underscore-prefixed attribute access is not allowed."
            if attr in _MODULE_LIKE_ATTRS:
                return (f"'.{attr}' is not allowed: reaching a module from inside "
                        "an expression is how sandboxes get escaped.")
            if attr in _BLOCKED_ATTRS:
                hint = ""
                if attr in ("apply", "applymap", "pipe"):
                    hint = " Use vectorised operations (.str methods, arithmetic, np functions) instead."
                elif attr.startswith(("to_", "read_")) or attr in ("load", "save", "savez"):
                    hint = " File access is not available inside expressions."
                return f"'.{attr}' is not allowed in expressions.{hint}"
            # Prefix rules catch the file APIs an enumerated list keeps missing
            # (np.savez_compressed was one). Conversions are allow-listed above.
            if attr.startswith("read_"):
                return f"'.{attr}' is not allowed: file access is not available inside expressions."
            if attr.startswith("to_") and attr not in _SAFE_TO_ATTRS:
                return (f"'.{attr}' is not allowed: only in-memory conversions "
                        f"({', '.join(sorted(_SAFE_TO_ATTRS)[:4])}, …) are available.")
            if attr.startswith(("save", "write", "open")):
                return f"'.{attr}' is not allowed: writing files is not available inside expressions."
    return None


def _require_safe_expression(expr: str) -> None:
    reason = expression_violation(expr)
    if reason:
        raise TransformError(reason)


# `df = df[...]` is how a filter reads in a notebook, and the intent is
# unambiguous: replace the table with the right-hand side. Accept it and say
# so, rather than refusing a correct thought over its punctuation. Only this
# exact form is rewritten — `df["col"] = ...` still needs the target box,
# because THAT one is genuinely ambiguous about which column it means.
_DF_ASSIGN_RE = re.compile(r"^\s*df\s*=\s*(?P<rhs>.+)$", re.DOTALL)


def normalize_expression(expression: str) -> tuple[str, str | None]:
    """(expression, note). Strips a leading `df = ` when the rest is a valid
    expression; the note is surfaced so the rewrite is never silent."""
    m = _DF_ASSIGN_RE.match(expression or "")
    if not m:
        return expression, None
    rhs = m.group("rhs").strip()
    try:
        ast.parse(rhs, mode="eval")
    except SyntaxError:
        return expression, None          # not a clean rewrite; let it error
    return rhs, ("read as the right-hand side: the leading `df = ` was "
                 "dropped, so this expression replaces the table")


def _explain_expression_error(e: Exception, df: pd.DataFrame) -> str:
    """A column typo is the most common failure; name the closest matches
    instead of echoing a bare KeyError."""
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str):
        key = e.args[0]
        cols = [str(c) for c in df.columns]
        close = difflib.get_close_matches(key, cols, n=3, cutoff=0.5)
        if close:
            hint = "Did you mean " + " / ".join(f'"{c}"' for c in close) + "?"
        else:
            shown = ", ".join(f'"{c}"' for c in cols[:8])
            hint = (f"Columns in this dataset: {shown}"
                    + (f" (+{len(cols) - 8} more)" if len(cols) > 8 else ""))
        return (f'No column named "{key}". {hint} '
                f"Column names are case- and space-sensitive.")
    return f"Expression failed: {e}"


def _looks_like_assignment(expr: str) -> bool:
    """True if the text is an assignment statement rather than an expression."""
    try:
        ast.parse(expr.strip(), mode="eval")
        return False
    except SyntaxError:
        pass
    try:
        module = ast.parse(expr.strip())
    except SyntaxError:
        return False
    return any(isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
               for node in module.body)


def evaluate_expression(df: pd.DataFrame, expression: str) -> dict:
    """
    READ-ONLY evaluation: run an expression in the SAME sandbox apply uses
    (same safety validation, same globals) and DESCRIBE the result instead of
    committing anything — the data-questions mode ("how many rows have both
    columns at 0?") that precedes a transform.

        ((df["a"] == 0) & (df["b"] == 0)).sum()    -> scalar answer
        (df["a"] == 0) & (df["b"] == 0)            -> boolean Series: true-count shown
        df[df["score"] > 50]                        -> frame: shape + sample,
                                                       with a note that APPLYING
                                                       it would replace the table
    """
    expression, rewrite = normalize_expression(expression)
    _require_safe_expression(expression)
    work = df.copy()
    try:
        result = eval(expression, sandbox_globals(), {"df": work})  # noqa: S307 - sandboxed
    except TransformError:
        raise
    except Exception as e:  # noqa: BLE001
        raise TransformError(_explain_expression_error(e, df))

    note = "read-only evaluation — the dataset was not touched"
    if rewrite:
        note = f"{note}; {rewrite}"
    if isinstance(result, pd.DataFrame):
        cols = [str(c) for c in result.columns][:12]
        return {"kind": "dataframe", "shape": [int(result.shape[0]), int(result.shape[1])],
                "columns": cols,
                "truncated_columns": max(0, result.shape[1] - len(cols)),
                "head": _records(result[cols].head(8)),
                "apply_hint": ("applying this expression (no target column) "
                               "would REPLACE the dataset with these "
                               f"{int(result.shape[0]):,} row(s) — use "
                               "Preview change to see the exact diff first"),
                "note": note}
    if isinstance(result, pd.Series):
        s = result
        out = {"kind": "series", "dtype": str(s.dtype), "length": int(len(s)),
               "n_nonnull": int(s.notna().sum()),
               "head": [_native_cell(v) for v in s.head(10)], "note": note}
        if pd.api.types.is_bool_dtype(s):
            n_true = int(s.sum())
            out["n_true"] = n_true
            out["true_share"] = round(n_true / max(len(s), 1), 4)
            out["apply_hint"] = (f"{n_true:,} row(s) match; `df[~(...)]` (or "
                                 f"`df[(...)]`) as a full expression would "
                                 f"keep/drop them — Preview change shows the "
                                 f"exact effect")
        elif pd.api.types.is_numeric_dtype(s) and len(s):
            x = pd.to_numeric(s, errors="coerce")
            out["stats"] = {"sum": _native_cell(x.sum()),
                            "mean": _native_cell(x.mean()),
                            "min": _native_cell(x.min()),
                            "max": _native_cell(x.max())}
        return out
    if isinstance(result, (int, float, bool, str)) or isinstance(result, np.generic):
        return {"kind": "scalar", "type": type(result).__name__,
                "value": _native_cell(result), "note": note}
    return {"kind": "other", "type": type(result).__name__,
            "repr": repr(result)[:500], "note": note}


def _records(frame: pd.DataFrame) -> list[dict]:
    return [{str(c): _native_cell(r[c]) for c in frame.columns}
            for _, r in frame.iterrows()]


def _native_cell(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (int, bool, str)):
        return v
    return str(v)


def apply_expression(df: pd.DataFrame, expression: str, target_column: str | None):
    """
    Evaluate a single pandas expression in a locked-down sandbox.

    Examples:
        target='profit',    expr='df["revenue"] - df["cost"]'
        target='log_votes', expr='np.log1p(df["Votes"])'
        target='is_big',    expr='(df["amount"] > 1000).astype(int)'
        target='city',      expr='df["city"].str.strip().str.title()'
        target='age_num',   expr='pd.to_numeric(df["age"], errors="coerce")'
        target='avg_price', expr='df.groupby("location")["price"].transform("mean")'
        (no target)         expr='df[df["score"] > 50]'   -> replaces the whole df

    Only `df`, `pd`, `np` and safe builtins are available. Imports, dunder
    access, lambdas, comprehensions, `.apply`-style callables, `.eval`/`.query`,
    and any file/OS access are blocked — validated on the parsed syntax tree,
    so keyword arguments and any column name are fine.
    """
    expression, rewrite = normalize_expression(expression)
    _require_safe_expression(expression)

    original = df
    df = df.copy()
    safe_globals = sandbox_globals()
    safe_locals = {"df": df}

    try:
        result = eval(expression, safe_globals, safe_locals)  # noqa: S307 - sandboxed
    except TransformError:
        raise
    except Exception as e:  # noqa: BLE001
        raise TransformError(_explain_expression_error(e, original))

    # Interpret the result. Everything here is user input meeting real pandas,
    # so wrap the whole interpretation: a bad shape must surface as a clear 422,
    # never as a bare ValueError the route mistakes for "job not found".
    try:
        if isinstance(result, pd.DataFrame):
            if target_column:
                raise TransformError(
                    "The expression returned a whole table, so it cannot be "
                    "assigned to a single column. Leave 'Assign result to column' "
                    "blank to replace the dataset, or make the expression return "
                    "one column (a Series)."
                )
            summary = {"expression": expression, "result": "dataframe"}
            if rewrite:
                summary["rewritten"] = rewrite
            return result.reset_index(drop=True), summary

        if isinstance(result, pd.Series):
            if not target_column:
                raise TransformError("A Series result needs a target_column to assign to.")
            summary = {"expression": expression, "assigned_to": target_column}
            if rewrite:
                summary["rewritten"] = rewrite
            if target_column in df.columns:
                summary["overwrote_existing"] = True
            if len(result) == len(df):
                if result.index.equals(df.index):
                    df[target_column] = result
                elif result.index.sort_values().equals(df.index.sort_values()):
                    # Same rows, different order (e.g. sort_values result):
                    # realign by index so values land on the right rows instead
                    # of being written positionally against the wrong ones.
                    df[target_column] = result.reindex(df.index)
                else:
                    # A foreign index of the same length (e.g. reset elsewhere):
                    # positional assignment is the only sensible interpretation.
                    df[target_column] = result.to_numpy()
            else:
                raise TransformError(
                    f"The result has {len(result)} values but the dataset has "
                    f"{len(df)} rows — one value per row is required. "
                    "(Aggregations like .mean() produce a single number; assign "
                    "those without grouping via a scalar, or use "
                    ".groupby(...).transform(...) to broadcast per-group values.)"
                )
            return df, summary

        # scalar / array
        if target_column:
            summary = {"expression": expression, "assigned_to": target_column}
            if target_column in df.columns:
                summary["overwrote_existing"] = True
            df[target_column] = result
            return df, summary
        raise TransformError(
            "Expression must produce a DataFrame, or a Series/value with a target_column."
        )
    except TransformError:
        raise
    except Exception as e:  # noqa: BLE001
        raise TransformError(f"Could not apply the expression result: {e}")
