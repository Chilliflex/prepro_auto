"""
Keeping or rejecting a change.

1. Keep rule (on the fold table). A candidate replaces the incumbent only if
     * it has the lower MAE in at least MIN_WINS of the folds (all of them when
       there are fewer than MIN_WINS), AND
     * its mean gain is larger than the fold noise (the standard error of the
       per-fold gains), AND
     * the gain is at least MIN_GAIN (1 %) of the incumbent's MAE.
   Otherwise the simpler incumbent stays.

2. Day resampling. Four folds give a noise estimate from four numbers; the
   scored days give many more. Inside each fold the days are redrawn with
   replacement N_BOOT times, keeping each day's periods together (errors
   inside a day are not independent). The candidate must have the lower
   overall MAE in at least MIN_WIN_SHARE of the redraws.

3. Season check (when the plan has one). The candidate must not lose in the
   held-out season: its MAE there may not be higher than the incumbent's.

The thresholds are fixed before any run. A person may still keep a change that
fails (the experiment log records it as kept against the rule), but the
recommendation always comes from these two tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_WINS = 3
MIN_GAIN = 0.01
N_BOOT = 5000
MIN_WIN_SHARE = 0.90
BOOT_SEED = 7


def decide(table: pd.DataFrame, incumbent: str, candidate: str) -> dict:
    """Apply the keep rule to a fold table (backtest.fold_table)."""
    fc = [c for c in table.columns if c.startswith("F") and c[1:].isdigit()]
    gain = table.loc[incumbent, fc].astype(float) - table.loc[candidate, fc].astype(float)
    wins = int((gain > 0).sum())
    n = len(gain)
    noise = float(gain.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    mean_gain = float(gain.mean())
    inc_mae = float(table.loc[incumbent, "MAE"])
    need = min(MIN_WINS, n)
    checks = {"wins": wins >= need, "above_noise": mean_gain > noise,
              "min_gain": mean_gain >= MIN_GAIN * inc_mae}
    return {"accepted": bool(all(checks.values())), "wins": wins, "folds": n,
            "wins_needed": need, "gain": mean_gain, "noise": noise,
            "gain_share": mean_gain / inc_mae if inc_mae else 0.0,
            "min_gain_share": MIN_GAIN, "checks": checks}


def day_bootstrap(target, incumbent, candidate, blocks, fold_id,
                  n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Share of day redraws in which the candidate has the lower overall MAE.
    All arrays cover the same scored periods."""
    y = np.asarray(target, float)
    ei = np.abs(np.asarray(incumbent, float) - y)
    ec = np.abs(np.asarray(candidate, float) - y)
    day = pd.DatetimeIndex(blocks).normalize()
    fid = np.asarray(fold_id)
    g = pd.DataFrame({"f": fid, "day": day, "ei": ei, "ec": ec}).groupby(["f", "day"])
    per = g.agg(ei=("ei", "sum"), ec=("ec", "sum"), n=("ei", "size")).reset_index()
    rng = np.random.default_rng(seed)
    si = np.zeros(n_boot)
    sc = np.zeros(n_boot)
    cnt = np.zeros(n_boot)
    for _f, grp in per.groupby("f"):
        m = len(grp)
        pick = rng.integers(0, m, size=(n_boot, m))
        si += grp["ei"].to_numpy()[pick].sum(axis=1)
        sc += grp["ec"].to_numpy()[pick].sum(axis=1)
        cnt += grp["n"].to_numpy()[pick].sum(axis=1)
    diff = (si - sc) / cnt                       # > 0: the candidate is better
    share = float(np.mean(diff > 0))
    return {"win_share": share, "accepted": bool(share >= MIN_WIN_SHARE),
            "min_win_share": MIN_WIN_SHARE, "n_boot": int(n_boot),
            "days": int(len(per)), "gain_p05": float(np.quantile(diff, 0.05)),
            "gain_p50": float(np.quantile(diff, 0.50)),
            "gain_p95": float(np.quantile(diff, 0.95))}


def season_check(seasons: list[dict], incumbent: str, candidate: str) -> dict:
    """Does the candidate lose in a held-out season? `seasons` comes from
    backtest.season_scores. No season check in the plan = nothing to fail."""
    rows = []
    for s in seasons or []:
        a, b = s["MAE"].get(incumbent), s["MAE"].get(candidate)
        if a is None or b is None:
            continue
        rows.append({"name": s["name"], "n": s["n"], "mae_incumbent": a, "mae_candidate": b,
                     "ok": bool(b <= a)})
    return {"checked": len(rows), "accepted": all(r["ok"] for r in rows), "seasons": rows}


def verdict(table: pd.DataFrame, incumbent: str, candidate: str,
            target, preds: dict, blocks, fold_id, seasons: list[dict] | None = None) -> dict:
    """All tests for one candidate. `keep` is the recommendation."""
    rule = decide(table, incumbent, candidate)
    boot = day_bootstrap(target, preds[incumbent], preds[candidate], blocks, fold_id)
    season = season_check(seasons, incumbent, candidate)
    return {"keep": bool(rule["accepted"] and boot["accepted"] and season["accepted"]),
            "rule": rule, "resampling": boot, "season": season,
            "mae_incumbent": float(table.loc[incumbent, "MAE"]),
            "mae_candidate": float(table.loc[candidate, "MAE"])}
