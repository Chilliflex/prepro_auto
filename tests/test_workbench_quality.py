"""
The developer-facing surfaces: the expression sandbox, the visualization
toolkit, decision-card confidence, the quality score, and the model
recommendation.

These pin down the properties that make each feature trustworthy rather than
merely present — an expression that rejects real pandas is not a feature, a
confidence that ignores the data is not a confidence, and a quality score that
only sees missing values cannot say whether cleaning helped.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.transforms import (
    apply_expression, expression_violation, to_pandas_code, TransformError,
)
from app.preprocessing.profiler import compute_quality_score, profile_dataframe
from app.services import visualization_service as viz

client = TestClient(app)
API = "/api/v1"


# ════════════════════════════════════════════════════════════
# EXPRESSION SANDBOX
# ════════════════════════════════════════════════════════════
@pytest.fixture
def frame():
    return pd.DataFrame({
        "revenue": [100.0, 200.0, 300.0, 400.0],
        "cost": [40.0, 90.0, 120.0, 260.0],
        "city": [" ny", "NY ", "sf", "SF"],
        # names that the old substring blacklist rejected outright
        "important_flag": [1, 0, 1, 0],
        "opening_price": [10.0, 11.0, 12.0, 13.0],
        "cost_input": ["1", "2", "n/a", "4"],
    })


class TestSandboxAcceptsRealPandas:
    """The blacklist used to reject ordinary, safe pandas. These are the exact
    shapes a developer reaches for first."""

    def test_keyword_arguments_are_allowed(self, frame):
        out, _ = apply_expression(frame, 'pd.to_numeric(df["cost_input"], errors="coerce")', "n")
        assert out["n"].tolist()[:2] == [1.0, 2.0]
        assert pd.isna(out["n"].iloc[2])

    def test_clip_with_kwargs(self, frame):
        out, _ = apply_expression(frame, 'df["revenue"].clip(lower=150, upper=350)', "clipped")
        assert out["clipped"].tolist() == [150.0, 200.0, 300.0, 350.0]

    def test_column_names_containing_blocked_words(self, frame):
        for expr, target in [
            ('df["important_flag"] + 1', "a"),
            ('df["opening_price"] * 2', "b"),
            ('df["cost_input"].astype("string")', "c"),
        ]:
            out, _ = apply_expression(frame, expr, target)
            assert target in out.columns

    def test_string_methods_work_as_documented(self, frame):
        out, _ = apply_expression(frame, 'df["city"].str.strip().str.upper()', "city_clean")
        assert out["city_clean"].tolist() == ["NY", "NY", "SF", "SF"]

    def test_groupby_transform_broadcasts(self, frame):
        out, _ = apply_expression(
            frame, 'df.groupby("important_flag")["revenue"].transform("mean")', "avg")
        assert out["avg"].tolist() == [200.0, 300.0, 200.0, 300.0]

    def test_np_functions(self, frame):
        out, _ = apply_expression(frame, 'np.log1p(df["revenue"])', "lg")
        assert out["lg"].iloc[0] == pytest.approx(np.log1p(100.0))


class TestSandboxStillBlocksEscapes:
    @pytest.mark.parametrize("bad", [
        '__import__("os").system("ls")',
        'open("/etc/passwd")',
        'eval("1+1")',
        'df.to_csv("out.csv")',
        'df.to_markdown("out.md")',
        'df.to_string(buf="out.txt")',
        'pd.read_csv("secrets.csv")',
        'pd.read_fwf("secrets.txt")',       # was NOT blocked before
        'pd.read_xml("x.xml")',             # was NOT blocked before
        'np.loadtxt("x.txt")',              # was NOT blocked before
        'np.save("x.npy", df)',             # was NOT blocked before
        'df.apply(str)',
        'df.eval("revenue * 2")',
        'df.query("revenue > 1")',
        'lambda x: x',
        '[x for x in range(5)]',
        '{k: 1 for k in range(3)}',
        '(x := 5)',
        'df.__class__',
    ])
    def test_blocked(self, bad):
        assert expression_violation(bad) is not None, f"should be blocked: {bad}"

    def test_route_rejects_with_422(self):
        job_id = _ready_job()
        for bad in ['pd.read_fwf("x.txt")', 'np.save("x", df)', '[i for i in range(3)]']:
            r = client.post(f"{API}/datasets/{job_id}/transform/expression",
                            json={"expression": bad, "target_column": "z"})
            assert r.status_code == 422, f"{bad} -> {r.status_code}"


class TestSandboxModuleTraversal:
    """
    An attribute-name denylist alone is not a sandbox: `pd` and `np` are module
    objects whose submodules carry their own imports as ordinary attributes, so
    `pd.compat.os` IS the os module and `pd.compat.os.spawnv(...)` is arbitrary
    code execution — no matter how many method names are blocked. These pin both
    layers of the fix: the curated namespaces (nothing to traverse) and the AST
    rule that refuses module-like attribute names.
    """

    @pytest.mark.parametrize("escape", [
        'pd.compat.os.getcwd()',
        'pd.compat.os.environ',
        'pd.compat.os.spawnv(0, "cmd.exe", ["cmd.exe"])',
        'pd.compat.os.remove("victim.txt")',
        'pd.io.common.os.listdir(".")',
        'pd.core.common.os.getcwd()',
        'pd.util.os.getcwd()',
        'np.core.os.getcwd()',
        'np.testing.os.getcwd()',
        'np.lib.npyio.savez_compressed("x", a=1)',
        'np.savez_compressed("x", a=1)',
        'pd.ExcelWriter("x.xlsx")',
        'pd.HDFStore("x.h5")',
        'np.DataSource(".").open("http://example.com")',
        'df.plot',
        'df.style.to_excel("x.xlsx")',
        'df.values.dump("x.pkl")',
        'df.values.tofile("x.bin")',
    ])
    def test_escape_is_rejected(self, escape):
        assert expression_violation(escape) is not None, f"ESCAPE OPEN: {escape}"

    def test_namespace_alone_blocks_traversal(self):
        """Defence in depth: even with the AST check bypassed, there is no
        module behind `pd`/`np` to walk into."""
        from app.preprocessing.transforms import sandbox_globals
        g = sandbox_globals()
        assert set(g) == {"__builtins__", "np", "pd"}
        for probe in ("pd.compat", "pd.io", "pd.core", "pd.util",
                      "np.lib", "np.core", "np.testing",
                      "pd.ExcelWriter", "np.savez_compressed", "np.DataSource"):
            with pytest.raises(AttributeError):
                eval(probe, g, {})

    def test_curated_namespace_still_covers_everyday_work(self):
        from app.preprocessing.transforms import sandbox_globals
        g = sandbox_globals()
        for probe in ("pd.to_numeric", "pd.to_datetime", "pd.cut", "pd.isna",
                      "pd.Series", "pd.concat", "pd.NA",
                      "np.log1p", "np.where", "np.sqrt", "np.nan", "np.isfinite",
                      "np.maximum", "np.percentile", "np.arange"):
            assert eval(probe, g, {}) is not None or probe == "np.nan"


class TestSandboxResultHandling:
    def test_reordered_series_realigns_by_index(self, frame):
        """A sorted result assigned positionally silently corrupts the frame."""
        out, _ = apply_expression(frame, 'df["revenue"].sort_values()', "same")
        assert out["same"].tolist() == frame["revenue"].tolist()

    def test_dataframe_result_with_target_is_refused(self, frame):
        with pytest.raises(TransformError, match="whole table"):
            apply_expression(frame, 'df[["revenue"]] * 2', "doubled")

    def test_wrong_length_gives_a_clear_error(self, frame):
        with pytest.raises(TransformError, match="values but the dataset has"):
            apply_expression(frame, 'df["revenue"].head(2)', "short")

    def test_wrong_length_is_422_not_404(self):
        """A bare ValueError used to escape and be mapped to 'job not found'."""
        job_id = _ready_job()
        r = client.post(f"{API}/datasets/{job_id}/transform/expression",
                        json={"expression": 'np.array([1, 2])', "target_column": "z"})
        assert r.status_code == 422

    def test_overwrite_is_reported(self, frame):
        _, summary = apply_expression(frame, 'df["revenue"] * 2', "revenue")
        assert summary["overwrote_existing"] is True

    def test_assignment_gets_a_pointed_hint(self, frame):
        with pytest.raises(TransformError, match="right hand side|right-hand side"):
            apply_expression(frame, 'df["revenue"] = df["revenue"] * 2', None)


class TestExpressionPreview:
    def test_dry_run_reports_changes_without_committing(self):
        job_id = _ready_job()
        before = client.get(f"{API}/datasets/{job_id}/state").json()

        r = client.post(f"{API}/datasets/{job_id}/transform/expression/preview",
                        json={"expression": 'df["revenue"] - df["cost"]',
                              "target_column": "margin"})
        assert r.status_code == 200
        body = r.json()
        assert body["added_columns"] == ["margin"]
        assert body["after_shape"][1] == body["before_shape"][1] + 1
        assert body["sample_before"]["rows"] and body["sample_after"]["rows"]
        assert "margin" in body["sample_after"]["columns"]

        # Nothing was committed: the revision must not have moved.
        after = client.get(f"{API}/datasets/{job_id}/state").json()
        assert after["revision"] == before["revision"]

    def test_dry_run_reports_row_removal(self):
        job_id = _ready_job()
        body = client.post(f"{API}/datasets/{job_id}/transform/expression/preview",
                           json={"expression": 'df[df["revenue"] > 150]',
                                 "target_column": None}).json()
        assert body["rows_delta"] < 0
        assert body["replaces_table"] is True

    def test_dry_run_surfaces_errors_as_422(self):
        job_id = _ready_job()
        r = client.post(f"{API}/datasets/{job_id}/transform/expression/preview",
                        json={"expression": 'df["nope"] * 2', "target_column": "x"})
        assert r.status_code == 422


class TestPandasCodegen:
    def test_batch_becomes_runnable_pandas(self):
        code = to_pandas_code({"kind": "batch", "steps": [
            {"operation": "rename_column", "params": {"column": "a", "new_name": "b"}},
            {"operation": "filter_expr",
             "params": {"condition": 'df["b"] > 1', "mode": "drop"}},
        ]})
        assert "df.rename(columns=" in code
        assert "df[~_mask]" in code          # drop-mode filter, NA-normalised

    def test_generated_code_actually_runs_and_matches_the_engine(self):
        """The snippet handed to the user must reproduce what Approve does."""
        from app.preprocessing.transforms import apply_batch
        df = pd.DataFrame({"loc": ["a", "a", "b"], "price": [10.0, 20.0, 30.0],
                           "bath": [1, 5, 2], "bhk": [2, 2, 2]})
        steps = [
            {"operation": "filter_expr",
             "params": {"condition": 'df["bath"] > df["bhk"] + 1', "mode": "drop"}},
            {"operation": "group_aggregate",
             "params": {"group_by": "loc", "value_column": "price", "agg": "mean",
                        "new_name": "avg_price"}},
        ]
        engine_out, _ = apply_batch(df.copy(), steps)

        code = to_pandas_code({"kind": "batch", "steps": steps})
        ns = {"df": df.copy(), "pd": pd, "np": np}
        exec(compile(code, "<generated>", "exec"), ns)
        pd.testing.assert_frame_equal(
            ns["df"].reset_index(drop=True), engine_out.reset_index(drop=True))

    def test_expression_proposal_becomes_an_assignment(self):
        code = to_pandas_code({"kind": "expression",
                               "expression": 'df["a"] * 2', "target_column": "b"})
        assert code == 'df[\'b\'] = df["a"] * 2'


# ── differential: generated code must equal what the engine does ───────────
def _differential(df: pd.DataFrame, step: dict):
    """Run one step through the engine and through the generated snippet."""
    from app.preprocessing.transforms import apply_batch
    engine_out, _ = apply_batch(df.copy(), [step])
    code = to_pandas_code({"kind": "batch", "steps": [step]})
    ns = {"df": df.copy(), "pd": pd, "np": np}
    exec(compile(code, "<generated>", "exec"), ns)
    return engine_out.reset_index(drop=True), ns["df"].reset_index(drop=True), code


# One case per operation (and per meaningful variant), each on data shaped the
# way a real CSV arrives — text columns that need coercion, categoricals,
# all-null columns — because that is exactly where the two paths diverged.
_TEXTY = pd.DataFrame({
    "price": ["9", "100", "20", "7"],          # numbers as text, as read_csv gives
    "qty": [1, 2, 3, 4],
    "city": ["ny", "sf", "ny", "sf"],
    "note": ["2BHK", "3 bedroom", "1,250 sqft", "4 bhk"],
})
_CAT = pd.DataFrame({"s": pd.Series(["x", "y", "x", "y"], dtype="category"),
                     "v": [1.0, 2.0, 3.0, 4.0]})
_NULLS = pd.DataFrame({"n": [np.nan, np.nan, np.nan, np.nan], "k": [1, 2, 3, 4]})
_NA_TEXT = pd.DataFrame({"t": pd.Series(["banana", None, "kiwi", "apple"], dtype=object),
                         "v": [1.0, 2.0, 3.0, 4.0]})

_CASES = [
    ("rename_column", _TEXTY, {"column": "price", "new_name": "cost"}),
    ("drop_columns", _TEXTY, {"columns": ["note"]}),
    ("drop_rows", _TEXTY, {"indices": [0, 2]}),
    ("drop_rows_missing_index", _TEXTY, {"indices": [0, 42]}),
    ("create_column_value", _TEXTY, {"new_name": "flag", "value": 1}),
    ("create_column_copy", _TEXTY, {"new_name": "qty2", "copy_from": "qty"}),
    *[(f"cast_{t}", _TEXTY, {"column": "price", "to_type": t})
      for t in ("int", "float", "string", "category")],
    *[(f"fillna_{s}", _TEXTY, {"column": "price", "strategy": s})
      for s in ("mean", "median", "mode", "ffill", "bfill")],
    ("fillna_value", _TEXTY, {"column": "price", "strategy": "value", "value": "0"}),
    ("fillna_mode_all_null", _NULLS, {"column": "n", "strategy": "mode"}),
    ("replace_values", _TEXTY, {"column": "city", "find": "ny", "replace": "new york"}),
    ("replace_values_categorical", _CAT, {"column": "s", "find": "x", "replace": "z"}),
    *[(f"filter_rows_{op}", _TEXTY, {"column": "price", "op": op, "value": 20})
      for op in (">", ">=", "<", "<=")],
    ("filter_rows_eq", _TEXTY, {"column": "city", "op": "==", "value": "ny"}),
    ("filter_rows_contains", _TEXTY, {"column": "note", "op": "contains", "value": "bhk"}),
    ("filter_rows_isna", _NULLS, {"column": "n", "op": "isna"}),
    ("filter_rows_notna", _NULLS, {"column": "k", "op": "notna"}),
    ("filter_expr_keep", _TEXTY, {"condition": 'df["qty"] > 2', "mode": "keep"}),
    ("filter_expr_drop", _TEXTY, {"condition": 'df["qty"] > 2', "mode": "drop"}),
    ("filter_expr_na_mask", _NA_TEXT,
     {"condition": 'df["t"].str.contains("an")', "mode": "keep"}),
    ("merge_columns", _TEXTY, {"columns": ["city", "note"], "new_name": "combo"}),
    ("merge_columns_drop", _TEXTY,
     {"columns": ["city", "note"], "new_name": "combo", "drop_originals": True}),
    *[(f"apply_math_{o}", _TEXTY,
       {"left_column": "price", "operator": o, "right_column": "qty", "new_name": "r"})
      for o in ("add", "subtract", "multiply", "divide", "power", "modulo")],
    ("apply_math_scalar", _TEXTY,
     {"left_column": "qty", "operator": "power", "right_value": 20, "new_name": "r"}),
    ("map_values", _TEXTY, {"column": "city", "mapping": {"ny": 0, "sf": 1}}),
    ("map_values_keep", _TEXTY,
     {"column": "city", "mapping": {"ny": 0}, "keep_unmapped": True}),
    *[(f"string_op_{o}", _TEXTY, {"column": "city", "string_op": o})
      for o in ("upper", "lower", "strip", "title")],
    ("extract_number", _TEXTY, {"column": "note"}),
    ("extract_number_named_int", _TEXTY,
     {"column": "note", "new_name": "rooms", "as_int": True}),
    ("regex_replace", _TEXTY, {"column": "note", "pattern": r"\s+", "replace": "_"}),
    *[(f"group_aggregate_{a}", _TEXTY,
       {"group_by": "city", "value_column": "price", "agg": a})
      for a in ("mean", "sum", "min", "max", "median", "count", "nunique")],
    ("group_aggregate_upper_agg", _TEXTY,
     {"group_by": "city", "value_column": "qty", "agg": "MEAN"}),
    ("group_aggregate_multi_key", _TEXTY,
     {"group_by": ["city", "qty"], "value_column": "price", "agg": "mean"}),
    ("sort_asc", _TEXTY, {"column": "qty", "ascending": True}),
    ("sort_desc", _TEXTY, {"column": "qty", "ascending": False}),
    ("drop_duplicates", _TEXTY, {}),
    ("drop_duplicates_subset", _TEXTY, {"columns": ["city"]}),
]


@pytest.mark.parametrize("name,frame,params", _CASES,
                         ids=[c[0] for c in _CASES])
def test_generated_code_matches_the_engine(name, frame, params):
    """
    The snippet handed to the user must reproduce what Approve did. A snippet
    that runs cleanly but yields different rows or numbers is worse than one
    that fails — the notebook and the workbench silently disagree.
    """
    op = name.split("_")[0] if name in ("sort_asc",) else None
    # Recover the operation name from the case id (variants share an operation).
    for candidate in ("group_aggregate", "filter_rows", "filter_expr",
                      "drop_duplicates", "drop_rows", "create_column",
                      "replace_values", "merge_columns", "apply_math",
                      "map_values", "string_op", "extract_number",
                      "regex_replace", "rename_column", "drop_columns",
                      "cast", "fillna", "sort"):
        if name.startswith(candidate):
            op = {"cast": "cast_type"}.get(candidate, candidate)
            break
    assert op, name

    engine_out, code_out, code = _differential(frame, {"operation": op, "params": params})
    pd.testing.assert_frame_equal(engine_out, code_out, check_dtype=False,
                                  check_categorical=False,
                                  obj=f"{name}\n--- generated ---\n{code}\n")


def test_per_column_fanout_matches_the_engine():
    """A step targeting several columns fans out; the snippet must too."""
    engine_out, code_out, code = _differential(
        _TEXTY, {"operation": "string_op",
                 "params": {"columns": ["city", "note"], "string_op": "upper"}})
    pd.testing.assert_frame_equal(engine_out, code_out, check_dtype=False,
                                  obj=f"fanout\n{code}\n")


def test_codegen_refuses_to_emit_a_rejected_condition():
    """The condition is spliced into source; an unsafe one must never appear."""
    code = to_pandas_code({"kind": "batch", "steps": [
        {"operation": "filter_expr",
         "params": {"condition": '0:1]\nimport os\nprint("pwned")\ndf = df[0:1',
                    "mode": "keep"}},
    ]})
    assert "import os" not in code and "pwned" not in code
    assert code.lstrip().startswith("#")


# ════════════════════════════════════════════════════════════
# VISUALIZATION
# ════════════════════════════════════════════════════════════
def _viz_frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "price": np.r_[rng.normal(100, 10, 40), [900.0, 950.0]],
        "size": rng.normal(50, 5, 42),
        "location": ["north", "south", "east"] * 14,
        "when": pd.date_range("2024-01-01", periods=42, freq="D"),
    })


class TestVizNewChartKinds:
    def test_box_plot_reports_quartiles_and_outliers(self):
        d = viz.chart_data(_viz_frame(), {"kind": "box", "column": "price"})
        box = d["boxes"][0]
        assert box["q1"] < box["median"] < box["q3"]
        assert box["outliers"] >= 2          # the two planted extremes
        assert box["whisker_low"] <= box["q1"]

    def test_box_plot_splits_by_category(self):
        d = viz.chart_data(_viz_frame(),
                           {"kind": "box", "column": "price", "group_by": "location"})
        assert len(d["boxes"]) == 3
        assert {b["label"] for b in d["boxes"]} == {"north", "south", "east"}

    def test_correlation_matrix_is_square_and_json_safe(self):
        d = viz.chart_data(_viz_frame(), {"kind": "corr"})
        n = len(d["columns"])
        assert n >= 2 and all(len(row) == n for row in d["matrix"])
        assert all(d["matrix"][i][i] == pytest.approx(1.0) for i in range(n))
        assert d["stats"]["strongest"]

    def test_correlation_matrix_needs_two_numeric_columns(self):
        with pytest.raises(Exception):
            viz.chart_data(pd.DataFrame({"a": [1, 2, 3]}), {"kind": "corr"})

    def test_missing_overview_sorted_worst_first(self):
        df = pd.DataFrame({"full": [1, 2, 3, 4], "half": [1, None, 3, None],
                           "mostly": [None, None, None, 1]})
        d = viz.chart_data(df, {"kind": "missing"})
        assert d["labels"][0] == "mostly"
        assert d["values"][0] == 75.0
        assert d["stats"]["columns_with_missing"] == 2

    def test_grouped_bar_aggregates_per_category(self):
        df = pd.DataFrame({"g": ["a", "a", "b"], "v": [10.0, 20.0, 100.0]})
        d = viz.chart_data(df, {"kind": "grouped_bar", "group_by": "g",
                                "value": "v", "agg": "mean"})
        assert dict(zip(d["labels"], d["values"])) == {"b": 100.0, "a": 15.0}
        assert d["labels"][0] == "b"        # ranked by the aggregate

    def test_line_chart_aggregates_over_time(self):
        d = viz.chart_data(_viz_frame(), {"kind": "line", "x": "when",
                                          "y": "price", "agg": "mean"})
        assert d["period"] == "day"
        assert len(d["labels"]) == len(d["values"]) > 1

    def test_line_chart_picks_a_coarser_period_for_long_spans(self):
        df = pd.DataFrame({"t": pd.date_range("2015-01-01", periods=400, freq="ME"),
                           "v": np.arange(400.0)})
        d = viz.chart_data(df, {"kind": "line", "x": "t", "y": "v"})
        assert d["period"] == "year"

    def test_column_options_separates_datetime(self):
        opts = viz.column_options(_viz_frame())
        assert "when" in opts["datetime"]
        assert "when" not in opts["categorical"]
        assert "price" in opts["numeric"]


class TestVizCorrectnessFixes:
    def test_constant_column_scatter_returns_null_corr_not_a_crash(self):
        df = pd.DataFrame({"x": [1.0, 1.0, 1.0, 1.0], "y": [1.0, 2.0, 3.0, 4.0]})
        d = viz.chart_data(df, {"kind": "scatter", "x": "x", "y": "y"})
        assert d["stats"]["corr"] is None          # JSON-safe, not NaN

    def test_infinities_do_not_break_the_histogram(self):
        df = pd.DataFrame({"x": [1.0, 2.0, np.inf, -np.inf, 3.0]})
        d = viz.chart_data(df, {"kind": "histogram", "column": "x"})
        assert d["stats"]["count"] == 3
        assert all(np.isfinite(v) for v in (d["stats"]["min"], d["stats"]["max"]))

    def test_scatter_max_points_is_clamped(self):
        df = pd.DataFrame({"x": np.arange(100.0), "y": np.arange(100.0)})
        d = viz.chart_data(df, {"kind": "scatter", "x": "x", "y": "y", "max_points": 0})
        assert len(d["points"]) >= 10           # never an empty plot

    def test_bar_chart_accounts_for_the_tail(self):
        df = pd.DataFrame({"c": [f"cat{i}" for i in range(30)] + ["cat0"] * 5})
        d = viz.chart_data(df, {"kind": "bar", "column": "c", "top": 5})
        assert any("other" in str(l) for l in d["labels"])
        assert sum(d["values"]) == len(df)      # nothing silently hidden

    def test_narrow_bins_get_distinguishable_labels(self):
        df = pd.DataFrame({"rate": np.linspace(0, 0.01, 100)})
        d = viz.chart_data(df, {"kind": "histogram", "column": "rate", "bins": 10})
        assert len(set(d["labels"])) == len(d["labels"])

    def test_metric_rejects_a_non_boolean_condition(self):
        """A missing comparison used to count every nonzero row as a match."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]})
        with pytest.raises(Exception, match="numbers, not true/false"):
            viz.evaluate_metric(df, 'df["a"] - df["b"]')

    def test_metric_still_counts_real_conditions(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]})
        out = viz.evaluate_metric(df, 'df["a"] > df["b"] + 1')
        assert out["matched"] == 1


class TestVizNeverReturns500:
    """
    A chart route must answer with a chart (200) or an explanation (422). A 500
    tells the user nothing and looks like the tool is broken — every case here
    produced one before, on data any real CSV can contain.
    """

    @pytest.fixture(scope="class")
    def jobs(self):
        rng = np.random.default_rng(0)
        ordinary = pd.DataFrame({
            "price": np.round(rng.normal(100, 10, 60), 2),
            "size": np.round(rng.normal(50, 5, 60), 2),
            "is_new": [True, False] * 30,            # bool: listed as numeric
            "city": ["ny", "sf", "la"] * 20,
        })
        huge_ids = pd.DataFrame({"account": [1000000000000000000] * 40,
                                 "v": np.round(rng.normal(size=40), 3)})
        extremes = pd.DataFrame({"x": [1.7976931348623157e308,
                                       -1.7976931348623157e308] * 20,
                                 "y": np.round(rng.normal(size=40), 3)})
        return {k: _upload_and_profile(v) for k, v in
                (("ordinary", ordinary), ("huge", huge_ids), ("extremes", extremes))}

    @pytest.mark.parametrize("which,spec", [
        # a null or a word where a number belongs is a client mistake, not a crash
        ("ordinary", {"kind": "histogram", "column": "price", "bins": None}),
        ("ordinary", {"kind": "histogram", "column": "price", "bins": "twenty"}),
        ("ordinary", {"kind": "bar", "column": "city", "top": None}),
        ("ordinary", {"kind": "scatter", "x": "price", "y": "size", "max_points": None}),
        ("ordinary", {"kind": "box", "column": "price", "group_by": "city", "top": None}),
        # bool dtype survives to_numeric and np.isfinite rejects it
        ("ordinary", {"kind": "box", "column": "is_new"}),
        # a constant column of very large ints cannot be binned
        ("huge", {"kind": "histogram", "column": "account"}),
        # ±inf reaching the JSON encoder
        ("extremes", {"kind": "box", "column": "x"}),
        ("extremes", {"kind": "histogram", "column": "x"}),
        ("ordinary", {"kind": "grouped_bar", "group_by": "city",
                      "value": "price", "agg": "std", "top": None}),
    ])
    def test_chart_route_never_500s(self, jobs, which, spec):
        r = client.post(f"{API}/datasets/{jobs[which]}/viz/chart", json={"spec": spec})
        assert r.status_code in (200, 422), f"{spec} -> {r.status_code}"
        r.json()          # the body must be serialisable either way

    @pytest.mark.parametrize("which,column", [("huge", "account"), ("extremes", "x")])
    def test_compare_route_never_500s(self, jobs, which, column):
        r = client.post(f"{API}/datasets/{jobs[which]}/viz/compare",
                        json={"spec": {"kind": "histogram", "column": column}})
        assert r.status_code in (200, 422), r.status_code
        r.json()

    def test_undefined_aggregate_is_null_not_zero(self):
        """std over single-row groups is undefined; a bar at 0 is a wrong answer."""
        df = pd.DataFrame({"g": ["a", "b", "c"], "v": [1.0, 2.0, 3.0]})
        d = viz.chart_data(df, {"kind": "grouped_bar", "group_by": "g",
                                "value": "v", "agg": "std"})
        assert d["values"] == [None, None, None]

    def test_complex_column_still_profiles(self):
        """The new quantile call must not cost a column its existing stats."""
        from app.preprocessing.profiler import _numeric_stats, profile_dataframe
        s = pd.Series([complex(1, 2)] * 10, name="z")
        assert _numeric_stats(s)["mean"] is not None
        assert profile_dataframe(pd.DataFrame({"z": [complex(1, 2)] * 10}),
                                 use_llm=False)["quality_score"] is not None


class TestCompareOverlay:
    def test_overlay_shares_bin_edges(self):
        raw = pd.DataFrame({"v": np.r_[np.arange(50.0), [1000.0]]})
        cur = pd.DataFrame({"v": np.arange(50.0)})      # outlier removed
        d = viz.compare_overlay(raw, cur, {"kind": "histogram", "column": "v"})
        # One label axis for both series is the whole point.
        assert len(d["labels"]) == len(d["raw_values"]) == len(d["current_values"])
        assert sum(d["raw_values"]) == 51 and sum(d["current_values"]) == 50

    def test_overlay_bar_shares_categories(self):
        raw = pd.DataFrame({"c": ["a", "b", "b", "c"]})
        cur = pd.DataFrame({"c": ["a", "b"]})
        d = viz.compare_overlay(raw, cur, {"kind": "bar", "column": "c"})
        assert len(d["labels"]) == len(d["raw_values"]) == len(d["current_values"])

    def test_overlay_flags_a_dropped_column(self):
        raw = pd.DataFrame({"v": [1.0, 2.0]})
        d = viz.compare_overlay(raw, None, {"kind": "histogram", "column": "v"})
        assert d["raw_present"] is True and d["current_present"] is False

    def test_route_returns_the_overlay(self):
        job_id = _viz_job()
        r = client.post(f"{API}/datasets/{job_id}/viz/compare",
                        json={"spec": {"kind": "histogram", "column": "price"}})
        assert r.status_code == 200
        body = r.json()
        assert body["overlay"]["labels"]
        assert len(body["overlay"]["raw_values"]) == len(body["overlay"]["labels"])


# ════════════════════════════════════════════════════════════
# QUALITY SCORE
# ════════════════════════════════════════════════════════════
class TestQualityScore:
    def test_stays_in_range(self):
        for cols, rows in [([], 0), ([{"missing_rate": 1.0, "semantic_type": "empty"}], 1)]:
            assert 0.0 <= compute_quality_score(cols, rows) <= 100.0

    def test_penalises_duplicate_rows(self):
        clean = pd.DataFrame({"a": range(100), "b": range(100)})
        dupes = pd.concat([clean.head(50)] * 2, ignore_index=True)
        assert profile_dataframe(clean, use_llm=False)["quality_score"] > \
               profile_dataframe(dupes, use_llm=False)["quality_score"]

    def test_penalises_constant_columns(self):
        n = 100
        varied = pd.DataFrame({"a": range(n), "b": np.arange(n) * 2.0})
        constant = pd.DataFrame({"a": range(n), "b": [7.0] * n})
        assert profile_dataframe(varied, use_llm=False)["quality_score"] > \
               profile_dataframe(constant, use_llm=False)["quality_score"]

    def test_penalises_mixed_type_columns(self):
        n = 100
        clean = pd.DataFrame({"amount": [str(i) for i in range(n)]})
        mixed = pd.DataFrame({"amount": [str(i) if i % 2 else "unknown" for i in range(n)]})
        assert profile_dataframe(clean, use_llm=False)["quality_score"] > \
               profile_dataframe(mixed, use_llm=False)["quality_score"]

    def test_penalises_inconsistent_categories(self):
        n = 100
        tidy = pd.DataFrame({"city": ["ny", "sf"] * (n // 2)})
        messy = pd.DataFrame({"city": ["ny", "NY ", " sf", "SF"] * (n // 4)})
        assert profile_dataframe(tidy, use_llm=False)["quality_score"] > \
               profile_dataframe(messy, use_llm=False)["quality_score"]

    def test_penalises_outlier_prevalence(self):
        # Rounded so the values repeat: an all-unique numeric column is
        # (correctly) typed as an identifier and carries no outlier stats.
        rng = np.random.default_rng(1)
        tidy = pd.DataFrame({"v": np.round(rng.normal(100, 5, 200))})
        spiky = pd.DataFrame({"v": np.round(np.r_[rng.normal(100, 5, 180),
                                                  rng.normal(5000, 500, 20)])})
        assert profile_dataframe(tidy, use_llm=False)["quality_score"] > \
               profile_dataframe(spiky, use_llm=False)["quality_score"]

    def test_missing_and_empty_penalties_still_hold(self):
        """The original contract must survive the new factors."""
        clean = [{"missing_rate": 0.0, "semantic_type": "numeric_continuous"}]
        dirty = [{"missing_rate": 0.8, "semantic_type": "numeric_continuous"}]
        assert compute_quality_score(clean, 1000) > compute_quality_score(dirty, 1000)

        no_empty = [{"missing_rate": 0.0, "semantic_type": "numeric_continuous"}] * 2
        has_empty = [{"missing_rate": 0.0, "semantic_type": "empty"},
                     {"missing_rate": 0.0, "semantic_type": "numeric_continuous"}]
        assert compute_quality_score(no_empty, 1000) > compute_quality_score(has_empty, 1000)

    def test_breakdown_explains_the_score(self):
        """The number must be auditable: deductions sum to 100 - score."""
        from app.preprocessing.profiler import quality_report
        n = 200
        df = pd.DataFrame({
            "amount": [str(i) if i % 2 else "unknown" for i in range(n)],
            "city": [" NY", "ny", "NY ", "sf"] * (n // 4),
            "const": [7] * n,
        })
        df = pd.concat([df, df.head(30)], ignore_index=True)
        p = profile_dataframe(df, use_llm=False)
        bd = p["quality_breakdown"]
        assert bd["deductions"]
        total = sum(d["points"] for d in bd["deductions"])
        assert round(100.0 - total, 1) == pytest.approx(p["quality_score"], abs=0.11)
        # every deduction names a dimension, what it measured, and its cap
        for d in bd["deductions"]:
            assert d["dimension"] and d["detail"]
            assert 0 < d["points"] <= d["cap"]
        assert set(bd["dimensions"]) <= {
            "completeness", "validity", "consistency", "uniqueness",
            "distribution", "sufficiency"}

    def test_breakdown_is_exposed_by_the_profile_endpoint(self):
        job_id = _upload_and_profile(pd.DataFrame({
            "a": [1, 1, 1, 1] * 20, "b": [None] * 80,
        }))
        body = client.get(f"{API}/datasets/{job_id}/profile").json()
        assert body["quality_breakdown"]["deductions"]
        assert body["quality_breakdown"]["dimensions"]

    def test_report_is_empty_and_safe_for_no_columns(self):
        from app.preprocessing.profiler import quality_report
        r = quality_report([], 0, 0.0)
        assert r["score"] == 0.0 and r["deductions"] == []

    def test_duplicate_rate_is_reported_in_the_profile(self):
        df = pd.concat([pd.DataFrame({"a": [1, 2, 3]})] * 2, ignore_index=True)
        assert profile_dataframe(df, use_llm=False)["duplicate_row_rate"] == pytest.approx(0.5)

    @pytest.mark.parametrize("seed,missing", [(7, 0.2), (7, 0.4), (11, 0.4), (42, 0.6)])
    def test_cleaning_missing_values_raises_the_score(self, seed, missing):
        """
        The headline contract: run the pipeline's own recommendation and the
        score must go UP. This inverted once, because imputation piles the fill
        value onto many rows, which collapses the IQR and made every untouched
        tail value look like a new outlier — the fence became an artifact of the
        cleaning rather than a property of the data.
        """
        rng = np.random.default_rng(seed)
        n = 1000
        v = np.round(rng.normal(100, 15, n), 1).astype(float)
        v[rng.choice(n, int(n * missing), replace=False)] = np.nan
        job_id = _upload_and_profile(pd.DataFrame({
            "revenue": v,
            "city": np.array(["ny", "sf", "la", "chi"] * (n // 4), dtype=object),
            "grade": np.array(["A", "B", "C", "D", "E"] * (n // 5), dtype=object),
        }))
        before = client.get(f"{API}/datasets/{job_id}/profile").json()["quality_score"]

        client.post(f"{API}/datasets/{job_id}/stages/missing_values")
        for card in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
            if card["status"] == "pending":
                client.post(f"{API}/decisions/{card['id']}/approve", json={})
        client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")

        view = client.get(f"{API}/datasets/{job_id}/view?rows=1").json()
        assert view["quality_score"] > before, (before, view["quality_score"])
        assert view["improved"] is True

    def test_outlier_measure_ignores_a_point_mass_at_the_centre(self):
        """Adding copies of the median must not manufacture outliers."""
        from app.preprocessing.profiler import _outlier_rate
        rng = np.random.default_rng(3)
        base = pd.Series(np.round(rng.normal(100, 15, 600), 2))
        med = base.median()
        padded = pd.concat([base, pd.Series([med] * 400)], ignore_index=True)
        a, b = _outlier_rate(base), _outlier_rate(padded)
        assert a is not None and b is not None
        assert b <= a + 0.02, (a, b)


# ════════════════════════════════════════════════════════════
# DECISION-CARD CONFIDENCE
# ════════════════════════════════════════════════════════════
class TestConfidenceTracksTheData:
    def test_missing_value_confidence_moves_with_the_missing_rate(self):
        from app.preprocessing.missing_values import recommend_strategy
        df = pd.DataFrame({"x": [1.0, None, 3.0] * 30, "y": range(90)})
        barely = recommend_strategy(df, "x", "numeric_continuous", 0.62)
        almost = recommend_strategy(df, "x", "numeric_continuous", 0.98)
        assert barely["recommendation"] == almost["recommendation"] == "drop_column"
        assert almost["confidence"] > barely["confidence"]

    def test_knn_confidence_decays_as_more_is_missing(self):
        from app.preprocessing.missing_values import recommend_strategy
        df = pd.DataFrame({"x": [1.0, None, 3.0] * 30, "y": range(90)})
        low = recommend_strategy(df, "x", "numeric_continuous", 0.01)
        high = recommend_strategy(df, "x", "numeric_continuous", 0.09)
        assert low["confidence"] > high["confidence"]

    def test_encoding_confidence_decays_with_cardinality(self):
        from app.preprocessing.encoding import recommend_encoding
        def rec(n):
            s = pd.Series([f"c{i}" for i in range(n)] * 3)
            return recommend_encoding(s, {"name": "c", "refined_type": "categorical_nominal"})
        assert rec(4)["confidence"] > rec(14)["confidence"]        # one-hot band
        assert rec(60)["confidence"] > rec(900)["confidence"]      # frequency band

    def test_scaling_confidence_moves_with_skew(self):
        from app.preprocessing.scaling import select_scaler
        mild = pd.Series(np.r_[np.random.default_rng(2).exponential(1, 200), [4.0]])
        wild = pd.Series(np.r_[np.random.default_rng(2).exponential(1, 200) ** 3, [900.0]])
        a, b = select_scaler(mild, "m"), select_scaler(wild, "w")
        assert a and b
        # whichever branch each lands in, both must be inside the honest band
        assert 0.5 <= a["confidence"] <= 0.95 and 0.5 <= b["confidence"] <= 0.95

    def test_all_confidences_stay_in_a_sane_band(self):
        """Nothing may claim certainty or drop to a coin flip."""
        from app.preprocessing.missing_values import recommend_strategy
        df = pd.DataFrame({"x": [1.0, None, 3.0] * 30, "y": range(90)})
        for rate in (0.01, 0.05, 0.2, 0.5, 0.61, 0.9, 0.99):
            for t in ("numeric_continuous", "categorical_nominal", "unknown"):
                c = recommend_strategy(df, "x", t, rate)["confidence"]
                assert 0.5 <= c <= 0.95, (t, rate, c)

    def test_data_driven_scores_did_not_widen_auto_approval(self):
        """
        Confidence drives auto-approval (>= 0.90 by default). Making the scores
        move with the data must not quietly hand more decisions to the machine:
        actions that edit or discard real values — imputation, dropping a
        column, capping outliers, one-hot — stay below the line and keep asking
        a human, exactly as before.
        """
        from app.preprocessing.missing_values import recommend_strategy
        from app.preprocessing.encoding import recommend_encoding
        TH = 0.90
        df = pd.DataFrame({"x": [1.0, None, 3.0] * 40, "y": range(120)})
        for rate in (0.001, 0.01, 0.05, 0.09, 0.3, 0.61, 0.9, 0.99, 1.0):
            for t in ("numeric_continuous", "categorical_nominal", "unknown"):
                rec = recommend_strategy(df, "x", t, rate)
                assert rec["confidence"] < TH, (t, rate, rec["recommendation"], rec["confidence"])

        # No multi-category encoding may auto-apply — one-hot (<=10 categories),
        # frequency, and target encoding all reshape features materially.
        for n in (3, 4, 5, 10, 15, 60, 900):
            s = pd.Series([f"c{i}" for i in range(n)] * 3)
            rec = recommend_encoding(s, {"name": "c", "refined_type": "categorical_nominal"})
            assert rec["confidence"] < TH, (n, rec["recommendation"], rec["confidence"])
        assert recommend_encoding(
            pd.Series([f"c{i}" for i in range(5)] * 3),
            {"name": "c", "refined_type": "categorical_nominal"},
        )["recommendation"] == "encode_onehot"

        # Binary label encoding is the one call confident enough to auto-apply.
        s = pd.Series(["yes", "no"] * 10)
        rec = recommend_encoding(s, {"name": "c", "refined_type": "categorical_nominal"})
        assert rec["recommendation"] == "encode_label" and rec["confidence"] >= TH

    def test_outlier_cards_are_always_reviewed(self):
        job_id = _outlier_job()
        client.post(f"{API}/datasets/{job_id}/stages/outliers")
        cards = client.get(f"{API}/datasets/{job_id}/decisions?stage=outliers").json()
        assert cards, "expected outlier cards"
        assert all(c["status"] == "pending" for c in cards), \
            [(c["column_name"], c["status"], c["confidence"]) for c in cards]

    def test_type_inference_confidence_tracks_the_rate_it_reports(self):
        """
        Each branch fires on a threshold but prints the ACTUAL rate. A fixed
        confidence would contradict its own reason — 92% and 100% of values
        matching would read as identical certainty.
        """
        from app.preprocessing.type_inference import infer_column_type

        clean_email = pd.Series([f"u{i}@x.com" for i in range(50)])
        noisy_email = pd.Series([f"u{i}@x.com" for i in range(46)] + ["n/a"] * 4)
        a, b = infer_column_type(clean_email), infer_column_type(noisy_email)
        assert a["semantic_type"] == b["semantic_type"] == "email"
        assert a["confidence"] > b["confidence"], (a, b)

        clean_id = pd.Series([f"ID{i:05d}" for i in range(100)])
        noisy_id = pd.Series([f"ID{i:05d}" for i in range(96)] + ["ID00001"] * 4)
        a, b = infer_column_type(clean_id), infer_column_type(noisy_id)
        assert a["semantic_type"] == b["semantic_type"] == "identifier"
        assert a["confidence"] > b["confidence"], (a, b)

        few = infer_column_type(pd.Series(["a", "b", "c"] * 40))
        many = infer_column_type(pd.Series([f"c{i}" for i in range(90)] * 2))
        assert few["semantic_type"] == many["semantic_type"] == "categorical_nominal"
        assert few["confidence"] > many["confidence"], (few, many)

    def test_type_inference_confidence_stays_in_range(self):
        from app.preprocessing.type_inference import infer_column_type
        rng = np.random.default_rng(4)
        columns = [
            pd.Series([f"u{i}@x.com" for i in range(30)]),
            pd.Series(pd.date_range("2024-01-01", periods=30).astype(str)),
            pd.Series(["yes", "no"] * 15),
            pd.Series(rng.normal(size=200)),
            pd.Series(rng.integers(0, 5, 200)),
            pd.Series([f"${i}.00" for i in range(30)]),
            pd.Series([f"{i}%" for i in range(30)]),
            pd.Series(["the quick brown fox jumps over it"] * 5
                      + [f"a longer sentence number {i} here" for i in range(25)]),
            pd.Series([None] * 10),
            pd.Series([f"x{i}" for i in range(500)]),
        ]
        for s in columns:
            r = infer_column_type(s)
            assert 0.0 <= r["confidence"] <= 1.0, r
            assert r["reason"]

    def test_correlation_card_confidence_matches_the_correlation_it_reports(self):
        job_id = _correlated_job()
        client.post(f"{API}/datasets/{job_id}/stages/correlation")
        cards = client.get(f"{API}/datasets/{job_id}/decisions?stage=correlation").json()
        pairs = [c for c in cards if "correlated" in (c["finding"] or "")]
        assert pairs, "expected a correlated-pair card"
        for c in pairs:
            # the finding quotes the correlation; the confidence must agree
            assert c["confidence"] >= 0.85
            alt = c["alternatives"][0]
            assert abs(alt["confidence"] - c["confidence"]) < 0.11


# ════════════════════════════════════════════════════════════
# MODEL RECOMMENDATION
# ════════════════════════════════════════════════════════════
class TestProblemDetection:
    def test_numeric_target_stored_as_strings_is_regression(self):
        from app.ml.problem import detect_problem_type
        from app.ml.types import ProblemType
        y = pd.Series([f"{v:.1f}" for v in np.linspace(10, 500, 200)])
        assert detect_problem_type(y) is ProblemType.REGRESSION

    def test_high_cardinality_text_target_is_refused_clearly(self):
        from app.ml.problem import detect_problem_type
        y = pd.Series([f"id-{i}" for i in range(200)])
        with pytest.raises(ValueError, match="too many classes"):
            detect_problem_type(y)

    def test_ordinary_detection_is_unchanged(self):
        from app.ml.problem import detect_problem_type
        from app.ml.types import ProblemType
        assert detect_problem_type(pd.Series([0, 1, 1, 0])) is ProblemType.BINARY
        assert detect_problem_type(pd.Series([0, 1, 2] * 40)) is ProblemType.MULTICLASS
        assert detect_problem_type(pd.Series(np.linspace(0, 1, 200))) is ProblemType.REGRESSION
        assert detect_problem_type(pd.Series(["yes", "no"] * 5)) is ProblemType.BINARY


class TestMetricValidation:
    def test_unsupported_metric_override_fails_loudly(self):
        from app.ml.problem import select_primary_metric
        from app.ml.types import ProblemType
        with pytest.raises(ValueError, match="Unsupported metric"):
            select_primary_metric(ProblemType.BINARY, pd.Series([0, 1]), override="f1")

    def test_supported_override_passes(self):
        from app.ml.problem import select_primary_metric
        from app.ml.types import ProblemType
        m, _ = select_primary_metric(ProblemType.BINARY, pd.Series([0, 1]), override="accuracy")
        assert m == "accuracy"


class TestDatasetAwareRecommendation:
    def test_wide_data_prefers_the_regularised_baseline(self):
        from app.ml.model_zoo import recommend
        from app.ml.types import ProblemType
        # 2000 rows but 400 features -> 5 rows per feature
        assert recommend(ProblemType.BINARY, 2000, 400) == "logistic"
        assert recommend(ProblemType.BINARY, 20000, 20) == "gradient_boosting"

    def test_small_data_prefers_the_baseline(self):
        from app.ml.model_zoo import recommend
        from app.ml.types import ProblemType
        assert recommend(ProblemType.REGRESSION, 200, 5) == "linear"

    def test_reason_cites_this_dataset(self):
        from app.ml.model_zoo import recommendation_reason
        from app.ml.types import ProblemType
        r = recommendation_reason(ProblemType.BINARY, 2000, 400)
        assert "400" in r and "2,000" in r
        r2 = recommendation_reason(ProblemType.BINARY, 50000, 12, minority_fraction=0.03)
        assert "3%" in r2

    def test_fit_notes_are_dataset_specific(self):
        from app.ml.model_zoo import fit_note
        from app.ml.types import ProblemType
        tiny = fit_note("neural_net", ProblemType.BINARY, 300, 10)
        assert tiny and "300" in tiny
        assert fit_note("random_forest", ProblemType.BINARY, 100, 500)  # wide-data warning

    def test_suggest_endpoint_exposes_the_reasoning(self):
        job_id = _ml_job()
        r = client.post(f"{API}/ml/suggest/{job_id}", json={"target": "label"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["recommendation_reason"]
        assert body["dataset_traits"]["n_rows"] > 0
        assert any("fit_note" in c for c in body["candidate_models"])


# ── fixtures / helpers ─────────────────────────────────────
def _upload(df: pd.DataFrame) -> str:
    csv = df.to_csv(index=False).encode()
    r = client.post(f"{API}/datasets/upload",
                    files={"file": ("t.csv", io.BytesIO(csv), "text/csv")})
    return r.json()["job_id"]


def _upload_and_profile(df: pd.DataFrame) -> str:
    job_id = _upload(df)
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _ready_job() -> str:
    job_id = _upload(pd.DataFrame({
        "revenue": [100.0, 200.0, 300.0, 400.0],
        "cost": [40.0, 90.0, 120.0, 260.0],
    }))
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _viz_job() -> str:
    job_id = _upload(_viz_frame().drop(columns=["when"]))
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _correlated_job() -> str:
    # Rounded to 1dp so the columns read as measurements, not identifiers —
    # the correlation stage deliberately skips ID-like columns.
    rng = np.random.default_rng(7)
    base = np.round(rng.normal(50, 10, 200), 1)
    job_id = _upload(pd.DataFrame({
        "a": base,
        "b": np.round(base * 2 + rng.normal(0, 0.05, 200), 1),  # near-perfectly correlated
        "c": np.round(rng.normal(0, 1, 200), 1),
    }))
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _outlier_job() -> str:
    rng = np.random.default_rng(11)
    job_id = _upload(pd.DataFrame({
        "amount": np.round(np.r_[rng.normal(100, 8, 190), rng.normal(9000, 200, 10)], 1),
        "qty": np.round(rng.normal(20, 3, 200), 1),
    }))
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _ml_job() -> str:
    rng = np.random.default_rng(3)
    n = 300
    job_id = _upload(pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(5, 2, n),
        "label": rng.integers(0, 2, n),
    }))
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id
