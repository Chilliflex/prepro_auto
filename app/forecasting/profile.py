"""
Measured proposals for the dataset description.

Each function looks at the data and returns a proposal a person reviews:

  {"field": ..., "value": ..., "label": ..., "confidence": 0..1,
   "finding": what was measured, "impact": why it matters,
   "alternatives": [{"value", "label", "confidence", "why"}],
   "stats": {...}, "auto_allowed": bool}

Confidence always comes from a named measurement, stated in `finding`. Where
the file cannot answer the question (when does a reading arrive? what is the
delivery rule?) the proposal says so and carries the floor confidence: those
are a person's decisions, never the system's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR, CEIL = 0.30, 0.95
# A plant's high readings normally reach between this share and 105 % of capacity.
_UNIT_RANGE = (0.30, 1.05)


def _conf(x: float) -> float:
    return round(float(max(FLOOR, min(CEIL, x))), 2)


def _dur(seconds: float) -> str:
    s = float(seconds)
    if s % 86400 == 0 and s >= 86400:
        return f"{s / 86400:g} d"
    if s % 3600 == 0 and s >= 3600:
        return f"{s / 3600:g} h"
    if s % 60 == 0:
        return f"{s / 60:g} min"
    return f"{s:g} s"


# ── target column ────────────────────────────────────────────────────────────
def propose_target(df: pd.DataFrame, time_column: str, requested: str | None = None) -> dict:
    num = [c for c in df.columns if c != time_column
           and pd.api.types.is_numeric_dtype(df[c]) and "__" not in str(c)]
    if not num:
        raise ValueError("No numeric column to forecast.")
    stats = {c: {"non_null_share": round(float(df[c].notna().mean()), 4),
                 "distinct": int(df[c].nunique())} for c in num}
    if requested:
        if requested not in num:
            raise ValueError(f"'{requested}' is not a numeric column of this dataset.")
        chosen, conf = requested, 0.90
        finding = f"'{requested}' was named as the series to forecast."
    elif len(num) == 1:
        chosen, conf = num[0], 0.85
        finding = f"'{chosen}' is the only numeric column."
    else:
        chosen = max(num, key=lambda c: (stats[c]["non_null_share"], stats[c]["distinct"]))
        conf = 0.45
        finding = (f"{len(num)} numeric columns; '{chosen}' has the most values "
                   f"({stats[chosen]['non_null_share']:.1%} present). This is a guess: "
                   f"the file does not say which series is to be forecast.")
    return {"field": "target_column", "value": chosen, "label": f"Forecast '{chosen}'",
            "confidence": _conf(conf), "finding": finding,
            "impact": "Every later step cleans, trains on and scores this column.",
            "alternatives": [{"value": c, "label": f"Forecast '{c}'", "confidence": _conf(0.35),
                              "why": f"{stats[c]['non_null_share']:.1%} of rows have a value."}
                             for c in num if c != chosen][:8],
            "stats": {"numeric_columns": stats}, "auto_allowed": False}


# ── period ───────────────────────────────────────────────────────────────────
def propose_period(times: pd.Series) -> dict:
    t = pd.Series(pd.to_datetime(times)).dropna().sort_values()
    diffs = t.diff().dt.total_seconds().dropna()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        raise ValueError("Fewer than two distinct timestamps: no period to measure.")
    vc = diffs.round().value_counts()
    period = float(vc.index[0])
    conform = float(vc.iloc[0] / len(diffs))
    off = float((((t - pd.Timestamp("1970-01-01")).dt.total_seconds()) % period != 0).mean())
    alts = [{"value": float(p), "label": f"One value every {_dur(p)}",
             "confidence": _conf(0.9 * c / len(diffs)),
             "why": f"{c / len(diffs):.1%} of the steps between timestamps are this long."}
            for p, c in vc.iloc[1:4].items()]
    return {"field": "period_seconds", "value": period,
            "label": f"One value every {_dur(period)}",
            "confidence": _conf(conform),
            "finding": (f"{conform:.1%} of the {len(diffs):,} steps between timestamps are "
                        f"{_dur(period)} long; {off:.1%} of the stamps are off that grid "
                        f"(they are floored to it)."),
            "impact": "Every later step assumes one value per period; gaps become "
                      "visible as empty periods.",
            "alternatives": alts,
            "stats": {"step_seconds": period, "conformance": round(conform, 4),
                      "off_grid_share": round(off, 4),
                      "step_counts": {str(int(k)): int(v) for k, v in vc.head(5).items()}},
            "auto_allowed": False}


# ── units ────────────────────────────────────────────────────────────────────
def propose_units(values: pd.Series, period_seconds: float,
                  capacity: float | None, unit_name: str = "") -> dict:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        raise ValueError("The target column has no numeric values.")
    high = float(v.quantile(0.999))
    per_hour = 3600.0 / period_seconds
    cands = [("as given", 1.0, "The values are already in the unit the capacity is stated in."),
             ("energy per period", per_hour,
              f"The values are energy per {_dur(period_seconds)}; times {per_hour:g} gives average power."),
             ("thousandths", 0.001, "The values are 1000 times smaller in unit (kW against MW)."),
             ("thousands", 1000.0, "The values are 1000 times larger in unit (GW against MW).")]
    stats = {"high_value_p99_9": round(high, 4), "maximum": float(v.max()),
             "stated_capacity": capacity}
    if not capacity or capacity <= 0:
        return {"field": "unit_factor", "value": 1.0, "units": unit_name or "as given",
                "label": "Use the values as given",
                "confidence": _conf(0.5),
                "finding": (f"No capacity was stated, so the unit cannot be checked. The high "
                            f"readings reach {high:,.3f} (maximum {v.max():,.3f})."),
                "impact": "A wrong unit scales every forecast and every error by the same factor.",
                "alternatives": [{"value": f, "label": f"Multiply by {f:g} ({n})",
                                  "confidence": _conf(0.3), "why": why}
                                 for n, f, why in cands[1:2]],
                "stats": stats, "auto_allowed": False}

    scored = []
    for name, f, why in cands:
        r = high * f / capacity
        fit = _UNIT_RANGE[0] <= r <= _UNIT_RANGE[1]
        closeness = 1.0 - min(1.0, abs(np.log(max(r, 1e-12))) / np.log(4.0))
        scored.append((name, f, why, r, fit, closeness))
    fits = [s for s in scored if s[4]]
    best = max(fits or scored, key=lambda s: s[5])
    conf = 0.35 + 0.55 * best[5] if best[4] else 0.35
    if len(fits) > 1:
        conf -= 0.15                     # two units explain the data: a person decides
    stats["ratio_to_capacity"] = {s[0]: round(s[3], 4) for s in scored}
    return {"field": "unit_factor", "value": best[1], "units": best[0],
            "label": ("Use the values as given" if best[1] == 1.0
                      else f"Multiply by {best[1]:g} ({best[0]})"),
            "confidence": _conf(conf),
            "finding": (f"The high readings (99.9th percentile) reach {high:,.3f}; the stated "
                        f"capacity is {capacity:,.3f}. With factor {best[1]:g} that is "
                        f"{best[3]:.0%} of capacity"
                        + ("." if best[4] else ", outside the expected 30–105 %: check the capacity.")),
            "impact": "A wrong unit scales every forecast and every error by the same factor.",
            "alternatives": [{"value": s[1], "label": ("Use the values as given" if s[1] == 1.0
                                                       else f"Multiply by {s[1]:g} ({s[0]})"),
                              "confidence": _conf(0.30 + (0.45 * s[5] if s[4] else 0.0)),
                              "why": f"{s[2]} High readings would be {s[3]:.0%} of capacity."}
                             for s in scored if s[0] != best[0]],
            "stats": stats, "auto_allowed": False}


# ── label convention and shift ───────────────────────────────────────────────
def propose_label_by_shape(series: pd.Series, times, reference: pd.Series, period_seconds: float,
                           reference_name: str = "the reference signal") -> dict:
    """Start, end or snapshot, from the daily shape: on the clearest full days,
    the time-weighted centre of the readings is compared with the centre of a
    signal known to have the right timing (solar: clear-sky sunlight for each
    stamp read as a period start). A value labelled at the start of its period
    lines up (offset 0); a snapshot at the stamp sits half a period late; a value
    labelled at the end sits one period late."""
    P = period_seconds / 60.0
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times).to_numpy()))
    d = pd.DataFrame({"v": pd.to_numeric(pd.Series(series).to_numpy(), errors="coerce"),
                      "r": pd.Series(reference).to_numpy(dtype=float),
                      "m": (t.hour * 60 + t.minute + t.second / 60).to_numpy(), "day": t.normalize()})
    d = d[(d["r"] > 0) & d["v"].notna()]
    d["v"] = d["v"].clip(lower=0)
    g = d.groupby("day")
    sv, sr, n = g["v"].sum(), g["r"].sum(), g.size()
    full = (n >= 0.8 * n.median()) & (sv > 0) if len(n) else n.astype(bool)
    if full.sum() < 10:
        return propose_label(series, period_seconds, None)
    ratio = sv / sr
    clear = full & (ratio >= ratio[full].quantile(0.6))
    off = ((d["v"] * d["m"]).groupby(d["day"]).sum() / sv - (d["r"] * d["m"]).groupby(d["day"]).sum() / sr)[clear]
    m, q25, q75 = (float(x) for x in off.quantile([0.5, 0.25, 0.75]))
    cands = {"start": 0.0, "snapshot": P / 2, "end": P}
    best = min(cands, key=lambda k: abs(m - cands[k]))
    dist = abs(m - cands[best])
    if (best == "end" and m > P) or (best == "start" and m < 0):
        dist /= 2                       # beyond the outer candidates: less doubt about which one
    spread = (q75 - q25) / P
    conf = 0.5 + 0.35 * max(0.0, 1 - dist / (P / 4)) * (1.0 if spread <= 0.6 else 0.6)
    shift = -period_seconds if best == "end" else 0.0
    labels = {"start": "Start of the period (no shift)",
              "end": f"End of the period (move back {_dur(period_seconds)})",
              "snapshot": "Snapshot at the stamp (no shift)"}
    whys = {"start": "The stamp marks the beginning of the period the value covers.",
            "end": "The value was written when its period ended, so its label is one period late.",
            "snapshot": "An instantaneous reading taken at the stamp, not an average."}
    return {"field": "label", "value": {"label": best, "shift_seconds": float(shift)},
            "label": labels[best], "confidence": _conf(conf),
            "finding": (f"On the {int(clear.sum())} clearest full days, the centre of the readings "
                        f"falls {m:+.1f} min from the centre of {reference_name} (middle half of "
                        f"days {q25:+.1f} to {q75:+.1f} min). Expected: about 0 min if a stamp "
                        f"marks the start of its period, +{P / 2:g} min for a snapshot at the "
                        f"stamp, +{P:g} min if it marks the end. The plane's facing direction "
                        f"also moves the centre (east earlier, west later), so confirm with the "
                        f"data provider when the offset falls between two cases."),
            "impact": "A label one period off makes every input one period stale.",
            "alternatives": [{"value": {"label": k, "shift_seconds": -period_seconds if k == "end" else 0.0},
                              "label": labels[k], "why": whys[k],
                              "confidence": _conf(max(0.2, 0.5 - abs(m - cands[k]) / P))}
                             for k in cands if k != best],
            "stats": {"offset_min_median": round(m, 2), "offset_min_iqr": [round(q25, 2), round(q75, 2)],
                      "days": int(clear.sum())},
            "auto_allowed": False}


def propose_label(series: pd.Series, period_seconds: float,
                  driver: pd.Series | None = None, max_shift: int = 2,
                  driver_name: str = "the driver") -> dict:
    """Is a timestamp the start of its period, the end, or a snapshot?

    With a driver (a column that moves with the target, such as measured
    irradiance or wind speed on the same clock): the correlation of the target
    with the driver at shifts of -max_shift..+max_shift periods. The shift with
    the highest correlation is the one that puts each value on the period it
    describes. Without a driver the file cannot answer the question.
    """
    alts_static = [
        {"value": {"label": "start", "shift_seconds": 0.0}, "label": "Start of the period (no shift)",
         "why": "The stamp marks the beginning of the period the value covers."},
        {"value": {"label": "end", "shift_seconds": -period_seconds},
         "label": f"End of the period (move back {_dur(period_seconds)})",
         "why": "The value was written when its period ended, so its label is one period late."},
        {"value": {"label": "snapshot", "shift_seconds": 0.0}, "label": "Snapshot at the stamp (no shift)",
         "why": "An instantaneous reading taken at the stamp, not an average."}]
    if driver is None:
        return {"field": "label", "value": {"label": "start", "shift_seconds": 0.0},
                "label": "Start of the period (no shift)", "confidence": _conf(0.40),
                "finding": ("The file alone cannot show whether a stamp is the start or the end "
                            "of its period. Name a driver column (measured irradiance, wind "
                            "speed) to measure it, or confirm from the data provider."),
                "impact": "A label one period off makes every input one period stale.",
                "alternatives": [{**a, "confidence": _conf(0.35)} for a in alts_static[1:]],
                "stats": {}, "auto_allowed": False}

    s = pd.to_numeric(series, errors="coerce").reset_index(drop=True)
    g = pd.to_numeric(driver, errors="coerce").reset_index(drop=True)
    corr = {}
    for k in range(-max_shift, max_shift + 1):
        moved = s.shift(k)                         # k > 0: values moved k periods later
        ok = moved.notna() & g.notna()
        corr[k] = float(np.corrcoef(moved[ok], g[ok])[0, 1]) if ok.sum() >= 50 else np.nan
    valid = {k: c for k, c in corr.items() if np.isfinite(c)}
    if not valid:
        return propose_label(series, period_seconds, None)
    ranked = sorted(valid, key=lambda k: abs(valid[k]), reverse=True)
    best = ranked[0]
    margin = abs(valid[best]) - (abs(valid[ranked[1]]) if len(ranked) > 1 else 0.0)
    shift = best * period_seconds
    label = "start" if best == 0 else ("end" if best == -1 else "snapshot")
    return {"field": "label", "value": {"label": label, "shift_seconds": float(shift)},
            "label": ("Start of the period (no shift)" if best == 0
                      else f"Move the labels {'back' if best < 0 else 'forward'} "
                           f"{_dur(abs(shift))}"),
            "confidence": _conf(0.50 + 8.0 * margin),
            "finding": (f"Correlation of the target with {driver_name} is highest "
                        f"({valid[best]:+.3f}) at a shift of {best:+d} period(s); the next best "
                        f"shift reaches {abs(valid[ranked[1]]) if len(ranked) > 1 else 0:.3f} "
                        f"(margin {margin:.3f})."),
            "impact": "A label one period off makes every input one period stale.",
            "alternatives": [{**a, "confidence": _conf(0.35)} for a in alts_static
                             if a["value"]["shift_seconds"] != shift],
            "stats": {"correlation_by_shift": {str(k): (round(c, 4) if np.isfinite(c) else None)
                                               for k, c in corr.items()},
                      "margin": round(margin, 4)},
            "auto_allowed": False}


# ── arrival delay ────────────────────────────────────────────────────────────
def propose_arrival_delay(times: pd.Series, period_seconds: float,
                          arrival: pd.Series | None = None) -> dict:
    """When may a run use a reading? Measured from an arrival/ingest timestamp
    when the file has one; otherwise the smallest delay that is physically
    possible is offered as a lower bound for a person to correct."""
    one = float(period_seconds)
    presets = [one, 2 * one, 3 * one, 4 * one]
    if arrival is not None:
        lag = (pd.to_datetime(arrival) - pd.to_datetime(times)).dt.total_seconds().dropna()
        lag = lag[lag >= 0]
        if len(lag) >= 20:
            q95 = float(lag.quantile(0.95))
            value = float(np.ceil(q95 / one) * one)
            return {"field": "arrival_delay_seconds", "value": value,
                    "label": f"Usable {_dur(value)} after the period starts",
                    "confidence": _conf(0.60 + 0.25 * min(1.0, len(lag) / 1000)),
                    "finding": (f"From {len(lag):,} readings with an arrival time: half had "
                                f"arrived {_dur(round(float(lag.median())))} after their stamp, "
                                f"95 % within {_dur(round(q95))}. Rounded up to whole periods."),
                    "impact": "Training must see only what a live run would have had. Too "
                              "short a delay makes the offline score better than the live one.",
                    "alternatives": [{"value": p, "label": f"Usable {_dur(p)} after the period starts",
                                      "confidence": _conf(0.35), "why": "A different safety margin."}
                                     for p in presets if p != value],
                    "stats": {"median_seconds": float(lag.median()), "p95_seconds": q95,
                              "n": int(len(lag))},
                    "auto_allowed": False}
    return {"field": "arrival_delay_seconds", "value": one,
            "label": f"Usable {_dur(one)} after the period starts (lower bound)",
            "confidence": FLOOR,
            "finding": ("The file has no arrival time, so the delay cannot be measured. A "
                        f"{_dur(one)} average cannot exist before its period ends, so "
                        f"{_dur(one)} is the smallest possible delay, not a measured one."),
            "impact": "Training must see only what a live run would have had. Too short a "
                      "delay makes the offline score better than the live one.",
            "alternatives": [{"value": p, "label": f"Usable {_dur(p)} after the period starts",
                              "confidence": FLOOR,
                              "why": "Choose the delay the live feed really has."}
                             for p in presets[1:]],
            "stats": {}, "auto_allowed": False}


# ── bounds ───────────────────────────────────────────────────────────────────
def propose_bounds(values_model_units: pd.Series, capacity: float | None) -> dict:
    v = pd.to_numeric(values_model_units, errors="coerce").dropna()
    lo, hi = float(v.min()), float(v.max())
    neg_share = float((v < 0).mean())
    stats = {"minimum": lo, "maximum": hi, "negative_share": round(neg_share, 4),
             "p99_9": float(v.quantile(0.999))}
    bmin = 0.0 if lo >= 0 or (neg_share < 0.10 and abs(lo) < 0.05 * max(abs(hi), 1e-9)) else None
    if capacity and capacity > 0:
        above = float((v > 1.02 * capacity).mean())
        stats["above_capacity_share"] = round(above, 6)
        value = {"bound_min": bmin, "bound_max": float(capacity)}
        conf = 0.85 - 5.0 * above
        finding = (f"Values run from {lo:,.3f} to {hi:,.3f}; the stated capacity is "
                   f"{capacity:,.3f}. {above:.2%} of the values lie more than 2 % above it"
                   + (f", and {neg_share:.1%} are slightly negative (clipped to 0, kept)."
                      if lo < 0 and bmin == 0.0 else "."))
        alts = [{"value": {"bound_min": bmin, "bound_max": None}, "label": "No upper limit",
                 "confidence": _conf(0.35), "why": "Nothing is flagged as impossible."}]
    else:
        value = {"bound_min": bmin, "bound_max": None}
        conf = 0.50
        finding = (f"Values run from {lo:,.3f} to {hi:,.3f}. No capacity was stated, so no "
                   f"upper limit is proposed: the largest value seen is not a physical limit.")
        alts = [{"value": {"bound_min": bmin, "bound_max": hi},
                 "label": f"Upper limit {hi:,.3f} (largest value seen)",
                 "confidence": _conf(0.35),
                 "why": "Forecasts are clipped to it; a later, higher reading would be flagged."}]
    label = ("Limits: " + ("no lower" if value["bound_min"] is None else f"{value['bound_min']:g}")
             + " to " + ("no upper" if value["bound_max"] is None else f"{value['bound_max']:g}"))
    return {"field": "bounds", "value": value, "label": label, "confidence": _conf(conf),
            "finding": finding,
            "impact": "Values above the upper limit are flagged as data errors; forecasts are "
                      "clipped to the limits.",
            "alternatives": alts, "stats": stats, "auto_allowed": False}


# ── delivery rule ────────────────────────────────────────────────────────────
def propose_delivery(period_seconds: float, requested: dict | None = None) -> dict:
    """The delivery rule is a business fact. When it was entered, the card
    records it; otherwise presets are offered at the floor confidence."""
    per = float(period_seconds)

    def rule(every, horizon_steps, d_from, d_to, offset=0.0):
        return {"schedule_every_seconds": float(every), "schedule_offset_seconds": float(offset),
                "horizon_steps": int(horizon_steps), "delivered_from": int(d_from),
                "delivered_to": int(d_to)}

    def text(r):
        return (f"Forecast every {_dur(r['schedule_every_seconds'])}, "
                f"{r['horizon_steps']} periods ahead ({_dur(r['horizon_steps'] * per)}); "
                f"periods {r['delivered_from'] + 1}–{r['delivered_to']} delivered")

    day = int(round(86400 / per))
    hour = max(1, int(round(3600 / per)))
    presets = [rule(2 * 3600, 4 * hour, 2 * hour, 4 * hour),      # every 2 h, 2-4 h ahead
               rule(3600, hour, 0, hour),                          # every hour, the next hour
               rule(86400, 2 * day, day, 2 * day)]                 # daily, the next calendar day
    presets = [p for p in presets if p["schedule_every_seconds"] % per == 0 and p["horizon_steps"] >= 1]
    if requested:
        r = rule(requested["schedule_every_seconds"], requested["horizon_steps"],
                 requested["delivered_from"], requested["delivered_to"],
                 requested.get("schedule_offset_seconds", 0.0))
        return {"field": "delivery", "value": r, "label": text(r), "confidence": _conf(0.90),
                "finding": "The delivery rule was entered. It is a business fact, not "
                           "something the data can confirm.",
                "impact": "It fixes which run forecasts which period, the embargo between "
                          "training and test, and the periods that are scored.",
                "alternatives": [{"value": p, "label": text(p), "confidence": FLOOR,
                                  "why": "A common delivery rule."} for p in presets if p != r],
                "stats": {}, "auto_allowed": False}
    first = presets[0]
    return {"field": "delivery", "value": first, "label": text(first), "confidence": FLOOR,
            "finding": "No delivery rule was entered. The data cannot say when forecasts are "
                       "made or which periods are used: choose or enter the real rule.",
            "impact": "It fixes which run forecasts which period, the embargo between "
                      "training and test, and the periods that are scored.",
            "alternatives": [{"value": p, "label": text(p), "confidence": FLOOR,
                              "why": "A common delivery rule."} for p in presets[1:]],
            "stats": {}, "auto_allowed": False}
