"""
Forecasting step 2: the run table.

Two acceptance tests carry this step:

  Leakage    for a run at time T, everything it may not see is replaced with
             absurd values (and the flags are recomputed from the poisoned
             series, so a flag that peeks ahead would change past inputs).
             The run's inputs must not change. A control changes an ALLOWED
             reading and checks the inputs do change, so the test cannot pass
             by ignoring the data. Three planted leaks must each be caught.

  Training = live   past run times are replayed through the live path (only
             the history that had arrived) and compared with the training table.
"""

import numpy as np
import pandas as pd
import pytest

from app.forecasting import features as FT
from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from tests import fc_helpers as H

D = H.description()
ISSUES = [pd.Timestamp(t) for t in ("2024-01-05 06:00", "2024-01-13 12:00",   # inside the zero run
                                    "2024-01-13 18:00", "2024-01-21 18:00",   # frozen run
                                    "2024-01-22 00:00", "2024-02-10 00:00")]


@pytest.fixture(scope="module")
def raw():
    df = H.with_defects(H.series(days=60))
    # two exact zeros right before the 2024-02-10 00:00 cut-off: kept as a
    # target (short run) unless LATER zeros extend the run -> a hindsight trap
    df.loc[df["ts"].isin(pd.to_datetime(["2024-02-09 22:00", "2024-02-09 23:00"])), "power"] = 0.0
    return df


def flags(df, d=D):
    return QL.clean_series(df["ts"], df["power"], d, H.RULES)


def inputs(q, issue, d=D):
    return RT.inputs_for_issue(issue, q, d).drop(columns=["target"])


def poisoned(df, cutoff, value):
    bad = df.copy()
    bad.loc[bad["ts"] > cutoff, "power"] = value
    return bad


def leak_report(df, build, d=D) -> list[str]:
    """Every (run time, poison) for which `build(frame, issue)` changes when
    data the run may not see is replaced. Empty = no leak."""
    found = []
    for issue in ISSUES:
        cutoff = issue - d.arrival_delay
        base = build(df, issue)
        last_allowed = df.loc[df["ts"] <= cutoff, "power"].iloc[-1]
        # absurd values; a copy of the last allowed value (extends a frozen
        # run across the cut-off); zeros (extends a placeholder run)
        for value in (7777.0, float(last_allowed), 0.0):
            other = build(poisoned(df, cutoff, value), issue)
            try:
                pd.testing.assert_frame_equal(base, other, check_exact=True)
            except AssertionError:
                found.append(f"{issue} poison={value}")
    return found


class TestRunTable:
    def test_shape_and_keys(self, raw):
        q = flags(raw)
        X = RT.training_table(q, D)
        assert (X.groupby("issue").size() == D.horizon_steps).all()
        assert set(X["issue"].dt.hour.unique()) == {0, 6, 12, 18}       # the schedule
        one = X[X["issue"] == ISSUES[0]]
        assert list(one["k"]) == list(range(12))
        assert (one.index == pd.date_range(ISSUES[0], periods=12, freq="1h")).all()
        assert X.index.max() <= q.index.max()                            # no run past the data

    def test_reads_only_up_to_the_cut_off(self, raw):
        q = flags(raw)
        issue = pd.Timestamp("2024-01-03 06:00")
        x = inputs(q, issue).iloc[0]
        cutoff = issue - D.arrival_delay
        assert x["last_value"] == q.loc[cutoff, "clean_input"]
        assert x["last_age_min"] == 60.0
        # inside the placeholder run the newest USABLE reading is older
        y = inputs(q, ISSUES[0]).iloc[0]
        assert y["last_value"] == q.loc["2024-01-05 03:00", "clean_input"]
        assert y["last_age_min"] == 180.0
        past = q.loc[:cutoff, "clean_input"]
        assert np.isclose(x["recent_mean"], past.iloc[-4:].mean())
        assert np.isclose(x["recent_std"], past.iloc[-4:].std())
        assert np.isclose(x["level_day"], past.iloc[-24:].mean())

    def test_day_ago_only_where_it_had_arrived(self):
        d = H.description(horizon_steps=36, delivered_from=24, delivered_to=36)
        df = H.series(days=30)
        q = QL.clean_series(df["ts"], df["power"], d, H.RULES)
        issue = pd.Timestamp("2024-01-10 06:00")
        x = RT.inputs_for_issue(issue, q, d)
        cutoff = issue - d.arrival_delay
        for blk, row in x.iterrows():
            src = blk - pd.Timedelta(days=1)
            if src <= cutoff:
                assert row["day_ago"] == q.loc[src, "clean_input"]
            else:                       # yesterday's value for this period had not arrived yet
                assert np.isnan(row["day_ago"])
        assert x["day_ago"].isna().sum() == 36 - 24 + 1 - 1

    def test_target_is_the_clean_target_of_each_period(self, raw):
        q = flags(raw)
        X = RT.training_table(q, D)
        assert np.array_equal(X["target"].to_numpy(), q["clean_target"].reindex(X.index).to_numpy(),
                              equal_nan=True)

    def test_no_reading_is_reported_not_hidden(self, raw):
        q = flags(raw)
        x = RT.inputs_for_issue(q.index[0], q, D)
        assert (x["degraded"] == "no_reading").all() and x["last_value"].isna().all()

    def test_features_come_from_the_same_function(self, raw):
        X = RT.training_table(flags(raw), D)
        F, persist = FT.model_frame(X, D)
        assert persist.equals(X["last_value"].astype(float))
        assert set(c for g in FT.GROUPS.values() for c in g) == set(F.columns)
        assert "last_value" not in FT.columns(F, ["readings"])


class TestNoLeakage:
    def test_inputs_do_not_change_when_the_future_is_poisoned(self, raw):
        assert leak_report(raw, lambda df, issue: inputs(flags(df), issue)) == []

    def test_control_an_allowed_reading_changes_the_inputs(self, raw):
        for issue in ISSUES:
            cutoff = issue - D.arrival_delay
            changed = raw.copy()
            m = changed["ts"] <= cutoff
            changed.loc[m, "power"] = changed.loc[m, "power"] * 0.5 + 1
            a, b = inputs(flags(raw), issue), inputs(flags(changed), issue)
            assert not a["recent_mean"].equals(b["recent_mean"]), issue

    # ── three planted leaks: the test above must be able to catch each ───────
    def test_planted_leak_hindsight_flags_as_inputs(self, raw):
        """Reading clean_target (hindsight flags) as an input."""
        def build(df, issue):
            q = flags(df)
            q["clean_input"] = q["clean_target"]
            return inputs(q, issue)
        assert leak_report(raw, build)

    def test_planted_leak_ignoring_the_arrival_delay(self, raw):
        """Reading the period that had not arrived yet."""
        zero_delay = H.description(arrival_delay_seconds=0.0)

        def build(df, issue):
            return inputs(flags(df), issue, zero_delay)
        assert leak_report(raw, build)                 # poison is cut at the TRUE delay

    def test_planted_leak_centred_window(self, raw):
        """A smoothing window that reaches past the cut-off."""
        def build(df, issue):
            q = flags(df)
            q["clean_input"] = q["clean_input"].rolling(5, center=True, min_periods=1).mean()
            return inputs(q, issue)
        assert leak_report(raw, build)


class TestTrainingEqualsLive:
    def test_replay_matches_the_training_table(self, raw):
        """A live run holds only the readings that have arrived. Its inputs must
        equal the training rows of the same run time, value for value."""
        q_all = flags(raw)
        table = RT.training_table(q_all, D)
        runs = table["issue"].drop_duplicates()
        sample = list(runs.iloc[::7]) + ISSUES
        for issue in sample:
            arrived = raw[raw["ts"] <= issue - D.arrival_delay]
            if arrived.empty:
                continue
            live = inputs(flags(arrived), issue)
            train = table[table["issue"] == issue].drop(columns=["target"])
            pd.testing.assert_frame_equal(live, train, check_exact=True, obj=str(issue))

    def test_one_run_equals_its_rows_in_the_batch(self, raw):
        q = flags(raw)
        table = RT.training_table(q, D)
        for issue in ISSUES:
            pd.testing.assert_frame_equal(RT.inputs_for_issue(issue, q, D),
                                          table[table["issue"] == issue], check_exact=True)
