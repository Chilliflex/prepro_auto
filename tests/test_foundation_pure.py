"""
app.foundation, pure: held-back windows, the baselines, skill, coverage.

The rule these defend — a window's context ends at its own origin — is what
makes a zero-shot backtest an out-of-sample test at all, so it is asserted
with a recording model rather than trusted. Skill is checked against the
Step-7 arithmetic so "+12 %" means one thing across the product.
"""

import math

import numpy as np
import pandas as pd
import pytest

from app.foundation import scoring as S
from app.foundation import windows as W
from app.foundation.fake import FakeModel
from app.foundation.port import MIN_CONTEXT, QUANTILES


class TestWindows:
    def test_eight_windows_tile_the_end_of_the_history(self):
        wins, note = W.plan_windows(n_points=2000, horizon=96, max_context=1024)
        assert len(wins) == 8 and note is None
        assert wins[-1].end == 2000                      # the last window ends at the data's end
        assert [w.k for w in wins] == list(range(1, 9))
        for a, b in zip(wins, wins[1:]):
            assert a.end == b.start                      # tiled, never overlapping
        for w in wins:
            assert w.ctx_start < w.origin == w.start and w.end - w.start == 96

    def test_context_ends_at_the_origin_and_never_after(self):
        y = np.arange(3000, dtype=float)
        wins, _ = W.plan_windows(3000, 100, 500)
        for w in wins:
            ctx = W.context_for(y, w)
            assert ctx[-1] == w.origin - 1               # last context point is just before the origin
            assert len(ctx) == 500
            assert ctx.max() < w.start                   # nothing from the window itself

    def test_thin_history_uses_fewer_windows_and_says_so(self):
        wins, note = W.plan_windows(n_points=5 * 96 + MIN_CONTEXT + 3, horizon=96, max_context=4096)
        assert len(wins) == 5
        assert "5 of the usual 8" in note

    def test_too_little_history_is_refused_with_the_numbers(self):
        with pytest.raises(ValueError) as e:
            W.plan_windows(n_points=2 * 96 + 40, horizon=96, max_context=4096)
        assert "need at least" in str(e.value) and "3 windows" in str(e.value)

    def test_gap_report_counts_what_the_model_would_interpolate(self):
        ctx = np.array([1, 2, np.nan, np.nan, np.nan, 6, np.nan, 8], dtype=float)
        rep = W.gap_report(ctx, 900.0)
        assert rep["n_missing"] == 4 and rep["longest_gap_steps"] == 3
        assert rep["longest_gap_seconds"] == 2700.0
        assert rep["missing_share"] == 0.5

    def test_scoring_mask_drops_flagged_and_missing_cells(self):
        y = np.array([1.0, np.nan, 3.0, 4.0])
        flags = pd.DataFrame({"p__was_imputed": [0, 0, 1, 0]})
        m = W.scoring_mask(flags, y, 0, 4)
        assert m.tolist() == [True, False, False, True]
        assert W.scoring_mask(None, y, 0, 4).tolist() == [True, False, True, True]

    def test_flag_columns_only_match_the_target(self):
        df = pd.DataFrame({"p": [1], "p__was_imputed": [0], "q__was_masked": [0], "p_extra": [0]})
        assert W.flag_columns(df, "p") == ["p__was_imputed"]


class TestBaselines:
    def test_persistence_holds_the_last_observed_value(self):
        y = np.array([1.0, 2.0, np.nan, np.nan])
        assert S.persistence_forecast(y, origin=4, horizon=3).tolist() == [2.0, 2.0, 2.0]

    def test_season_length_is_steps_per_day_or_none(self):
        assert S.season_length(900.0) == 96
        assert S.season_length(3600.0) == 24
        assert S.season_length(7000.0) is None          # a day is not a whole number of steps

    def test_seasonal_naive_reads_one_whole_season_back_never_past_the_origin(self):
        m = 4
        y = np.arange(100, dtype=float)
        origin = 40
        f = S.seasonal_naive_forecast(y, origin, horizon=6, m=m)
        # lead h reads y[origin-1+h - m*ceil(h/m)]
        expect = [y[origin - 1 + h - m * math.ceil(h / m)] for h in range(1, 7)]
        assert f.tolist() == expect
        assert (f < origin).all()

    def test_errors_and_skill_match_the_step7_arithmetic(self):
        actual = np.array([10.0, 12.0, 11.0, 13.0])
        model = np.array([10.5, 12.5, 10.5, 13.5])
        pers = np.array([9.0, 9.0, 9.0, 9.0])
        mask = np.ones(4, dtype=bool)
        me, pe = S.errors(actual, model, mask), S.errors(actual, pers, mask)
        assert me["mae"] == 0.5 and pe["mae"] == 2.5
        sk = S.skill(me, pe)
        assert sk["mae"] == round(1 - 0.5 / 2.5, 4)   # 1 − error_model/error_baseline
        assert "1 − error_model/error_baseline" in S.SKILL_NOTE

    def test_negative_skill_is_reported_as_negative(self):
        me, pe = {"mae": 3.0, "rmse": 4.0}, {"mae": 2.0, "rmse": 2.0}
        assert S.skill(me, pe) == {"mae": -0.5, "rmse": -1.0}

    def test_coverage_is_measured_not_assumed(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        lo, hi = a - 0.5, a + 0.5
        hi[1] = 1.9                                      # one actual falls outside
        c = S.coverage(a, lo, hi, np.ones(4, dtype=bool))
        assert c == {"nominal": 0.8, "measured": 0.75, "n": 4}

    def test_errors_by_lead_shapes(self):
        A = np.array([[1.0, 2.0], [1.0, 2.0]])
        P = np.array([[1.5, 2.0], [0.5, 3.0]])
        rows = S.errors_by_lead(A, P, np.ones_like(A, dtype=bool))
        assert [r["lead"] for r in rows] == [1, 2]
        assert rows[0]["mae"] == 0.5 and rows[1]["mae"] == 0.5


class TestFakeModel:
    def test_fake_returns_port_shapes_and_records_contexts(self):
        m = FakeModel(season=4)
        ctxs = [np.arange(40, dtype=float), np.arange(50, dtype=float)]
        p, q = m.forecast(ctxs, 6)
        assert p.shape == (2, 6) and q.shape == (2, 6, len(QUANTILES))
        assert m.calls[0]["lengths"] == [40, 50]
        assert (q[:, :, 0] <= q[:, :, -1]).all()
