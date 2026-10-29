"""
Contextual decision-card alternatives.

Every DecisionCard offers the human a set of candidate actions in a dropdown.
This module builds that set *per column*, so the options, their confidence
scores, and their short explanations reflect the actual data — not a fixed
list repeated on every card.

Design rules (shared by all stages):
  * The list ALWAYS includes the recommended action (so the dropdown can show
    its confidence too), pinned to the engine's own confidence for that column.
  * Every candidate carries: action, label, confidence (0..1), why (one crisp
    sentence explaining the trade-off / when it is the right pick).
  * No "keep as-is" / "none" candidate — the workbench has a dedicated Skip
    button for that, so a keep option in the dropdown would be redundant.
  * Only actions the executor (app.preprocessing.imputation.apply_action) can
    actually run are ever offered.

Each builder returns list[dict]; the recommended action's entry has its
confidence overwritten with `rec_confidence` so the card and the dropdown agree.
"""

from __future__ import annotations


def _clamp(x: float, lo: float = 0.30, hi: float = 0.95) -> float:
    return round(max(lo, min(hi, x)), 2)


def _pin_recommended(cands: list[dict], recommendation: str, rec_confidence: float) -> list[dict]:
    """
    Ensure the recommended action is present, carries the engine confidence, and
    is the most confident option shown (so the human can trust it is the best
    pick). Other options are capped just below the recommendation's score while
    keeping their order relative to each other.
    """
    rec_conf = round(float(rec_confidence), 2)
    found = False
    for c in cands:
        if c["action"] == recommendation:
            c["confidence"] = rec_conf
            found = True
    if not found and recommendation not in ("none", None):
        # Recommendation wasn't in the candidate set — surface it anyway.
        cands.insert(0, {
            "action": recommendation,
            "label": recommendation.replace("_", " ").title(),
            "confidence": rec_conf,
            "why": "Recommended for this column.",
        })

    # Keep every non-recommended option strictly below the recommendation so the
    # recommended pick always reads as the best, without losing their ranking.
    ceiling = max(0.31, rec_conf - 0.01)
    for c in cands:
        if c["action"] != recommendation and c["confidence"] >= rec_conf:
            c["confidence"] = round(min(c["confidence"], ceiling), 2)

    # Recommended first, then the rest by descending confidence.
    cands.sort(key=lambda c: (c["action"] != recommendation, -c["confidence"]))
    return cands


# ── Missing values ─────────────────────────────────────────────────────────
_MISSING_WHY = {
    "impute_median": "Fills gaps with the column median — fast, robust to outliers, no relationships used.",
    "impute_mode": "Fills gaps with the most frequent value — the standard choice for categories.",
    "impute_knn": "Borrows values from the most similar rows — accurate when little is missing.",
    "impute_mice": "Models each column from the others and iterates — best for moderate, related missingness.",
    "indicator_plus_fill": "Adds a was-missing flag then fills — keeps the signal when missingness is informative.",
    "drop_column": "Removes the column entirely — right when most of it is empty or it isn't needed.",
}


def missing_alternatives(refined_type: str, missing_rate: float,
                         recommendation: str, rec_confidence: float) -> list[dict]:
    is_numeric = refined_type in ("numeric_continuous", "numeric_discrete", "currency", "percentage")
    cands: list[dict] = []

    if is_numeric:
        # KNN best at low missing, MICE better as missingness grows.
        knn = _clamp(0.88 - 1.5 * max(0.0, missing_rate - 0.10))
        mice = _clamp(0.70 + 1.2 * min(missing_rate, 0.40))
        median = _clamp(0.80 - 0.5 * missing_rate)
        cands += [
            {"action": "impute_knn", "label": "KNN imputation (k=5)", "confidence": knn,
             "why": _MISSING_WHY["impute_knn"]},
            {"action": "impute_mice", "label": "MICE (iterative regression)", "confidence": mice,
             "why": _MISSING_WHY["impute_mice"]},
            {"action": "impute_median", "label": "Median fill", "confidence": median,
             "why": _MISSING_WHY["impute_median"]},
        ]
    else:
        mode = _clamp(0.85 - 0.4 * missing_rate)
        cands += [
            {"action": "impute_mode", "label": "Most-frequent (mode) fill", "confidence": mode,
             "why": _MISSING_WHY["impute_mode"]},
        ]

    # Informative-missingness option, always relevant.
    cands.append({
        "action": "indicator_plus_fill", "label": "Add was-missing flag + fill",
        "confidence": _clamp(0.60 + 0.6 * missing_rate),
        "why": _MISSING_WHY["indicator_plus_fill"],
    })
    # Dropping gets more attractive the emptier the column is.
    cands.append({
        "action": "drop_column", "label": f"Drop column ({missing_rate:.0%} missing)",
        "confidence": _clamp(0.30 + missing_rate),
        "why": _MISSING_WHY["drop_column"],
    })
    return _pin_recommended(cands, recommendation, rec_confidence)


# ── Outliers ───────────────────────────────────────────────────────────────
def outlier_alternatives(classification: str, flag_rate: float,
                         recommendation: str, rec_confidence: float) -> list[dict]:
    is_error = classification == "data_error"
    # Capping is safer for data errors; dropping rows is heavier and loses data.
    cap_conf = _clamp(0.78 if is_error else 0.55)
    drop_conf = _clamp(0.45 + (0.20 if is_error else 0.0) - 2 * flag_rate)
    cands = [
        {"action": "cap_outliers", "label": "Cap to IQR fence", "confidence": cap_conf,
         "why": "Pulls extreme values to the IQR fence — fixes likely typos without dropping rows."},
        {"action": "drop_outlier_rows", "label": "Drop the flagged rows", "confidence": drop_conf,
         "why": "Removes the offending rows entirely — use only when the whole record is invalid."},
    ]
    return _pin_recommended(cands, recommendation, rec_confidence)


def multivariate_outlier_alternatives(flag_rate: float, rec_confidence: float) -> list[dict]:
    cands = [
        {"action": "drop_outlier_rows", "label": "Drop the sampled outlier rows",
         "confidence": _clamp(0.55 - 1.5 * flag_rate),
         "why": "Removes rows that are unusual as a whole — review them first; many are valid rare cases."},
    ]
    # Recommendation for the multivariate card is "none" (review/keep), so the
    # dropdown just offers the one actionable alternative.
    return cands


# ── Scaling ────────────────────────────────────────────────────────────────
_SCALER_WHY = {
    "scale_standard": "Centers to mean 0, unit variance — best when the column is roughly normal.",
    "scale_robust": "Uses median and IQR, so a few extreme values don't dominate the scale.",
    "scale_minmax": "Squeezes values into [0, 1] — simple, but one outlier stretches the range.",
    "scale_boxcox": "Pulls a skewed, strictly-positive column toward normal.",
    "scale_yeojohnson": "Like Box-Cox but also handles zeros and negatives.",
    "scale_log1p": "Compresses a long right tail — good for counts with many zeros.",
}


def scaling_alternatives(skew: float, outlier_rate: float,
                        recommendation: str, rec_confidence: float) -> list[dict]:
    a = abs(skew or 0.0)
    out = max(0.0, outlier_rate or 0.0)
    gauss = max(0.0, 1 - a / 1.5)          # ~1 when symmetric, 0 when very skewed
    skewed = min(a / 2.0, 1.0)             # 0 when symmetric, 1 when very skewed

    cands = [
        {"action": "scale_standard", "label": "Standard (z-score)",
         "confidence": _clamp(0.45 + 0.45 * gauss - 0.4 * out), "why": _SCALER_WHY["scale_standard"]},
        {"action": "scale_robust", "label": "Robust (median / IQR)",
         "confidence": _clamp(0.50 + 0.45 * min(out * 6, 1.0) + 0.1 * skewed), "why": _SCALER_WHY["scale_robust"]},
        {"action": "scale_minmax", "label": "MinMax [0, 1]",
         "confidence": _clamp(0.50 + 0.30 * gauss - 0.5 * out), "why": _SCALER_WHY["scale_minmax"]},
        {"action": "scale_yeojohnson", "label": "Power (Yeo-Johnson)",
         "confidence": _clamp(0.50 + 0.40 * skewed), "why": _SCALER_WHY["scale_yeojohnson"]},
    ]
    # Box-Cox / log1p require positivity the engine already verified, so only
    # offer them when the engine itself recommended one of them.
    if recommendation == "scale_boxcox":
        cands.append({"action": "scale_boxcox", "label": "Power (Box-Cox)",
                      "confidence": _clamp(0.55 + 0.40 * skewed), "why": _SCALER_WHY["scale_boxcox"]})
    if recommendation == "scale_log1p":
        cands.append({"action": "scale_log1p", "label": "Log(1 + x)",
                      "confidence": _clamp(0.55 + 0.35 * skewed), "why": _SCALER_WHY["scale_log1p"]})
    return _pin_recommended(cands, recommendation, rec_confidence)


# ── Encoding ───────────────────────────────────────────────────────────────
_ENCODE_WHY = {
    "encode_label": "Maps to 0/1 — ideal for a two-value (boolean) column.",
    "encode_ordinal": "Maps categories to ranked integers — only correct when a real order exists.",
    "encode_onehot": "One column per category — clean for a handful of unordered categories.",
    "encode_frequency": "Replaces each category with how often it appears — compact for many categories.",
    "encode_target": "Replaces each category with its mean target — predictive, but needs cross-fold guarding.",
}


def encoding_alternatives(n_unique: int, is_ordinal: bool, has_target: bool,
                         recommendation: str, rec_confidence: float) -> list[dict]:
    cands: list[dict] = []

    # Label: only sensible for binary columns.
    if n_unique <= 2:
        cands.append({"action": "encode_label", "label": "Binary label (0/1)",
                      "confidence": _clamp(0.92), "why": _ENCODE_WHY["encode_label"]})

    # Ordinal: only when the column has a known order.
    if is_ordinal:
        cands.append({"action": "encode_ordinal", "label": "Ordinal (ranked)",
                      "confidence": _clamp(0.88), "why": _ENCODE_WHY["encode_ordinal"]})

    # One-hot: great for small cardinality, useless past ~15 categories — so it
    # is simply NOT offered for high-cardinality columns.
    if n_unique <= 15:
        cands.append({"action": "encode_onehot", "label": f"One-hot ({n_unique} cols)",
                      "confidence": _clamp(0.90 - 0.05 * max(0, n_unique - 3)),
                      "why": _ENCODE_WHY["encode_onehot"]})

    # Frequency: always valid, better as cardinality grows.
    cands.append({"action": "encode_frequency", "label": "Frequency",
                  "confidence": _clamp(0.55 + 0.012 * min(n_unique, 30)),
                  "why": _ENCODE_WHY["encode_frequency"]})

    # Target: only when a target column is available.
    if has_target:
        cands.append({"action": "encode_target", "label": "Target (mean)",
                      "confidence": _clamp(0.62 + 0.008 * min(n_unique, 30)),
                      "why": _ENCODE_WHY["encode_target"]})

    return _pin_recommended(cands, recommendation, rec_confidence)


# ── Correlation / leakage ──────────────────────────────────────────────────
def drop_only_alternatives(why: str, confidence: float) -> list[dict]:
    """Correlation/leakage cards: the one actionable choice is to drop the column."""
    return [{"action": "drop_column", "label": "Drop the column",
             "confidence": _clamp(confidence), "why": why}]


# ── Time index (time-series stage 0) ───────────────────────────────────────
# These candidates can share ONE action with different params (e.g. three
# ts_dedupe_timestamps variants that differ only in params.keep), so
# _pin_recommended — which matches by action — cannot pin them. The builders
# below apply the same ceiling rule by hand: the recommended entry goes first
# at the engine's confidence, every other entry sits strictly below it.

def _cap_below(cands: list[dict], rec_confidence: float) -> list[dict]:
    ceiling = max(0.31, round(float(rec_confidence), 2) - 0.01)
    for c in cands[1:]:
        c["confidence"] = round(min(c["confidence"], ceiling), 2)
    cands[1:] = sorted(cands[1:], key=lambda c: -c["confidence"])
    return cands


def time_column_alternatives(candidates: list[dict], chosen: dict,
                             rec_confidence: float) -> list[dict]:
    """
    One entry per detected time-column candidate; the chosen one is pinned
    first. Each `why` cites the candidate's own computed evidence, and params
    carry the column so an override actually redirects the parse.
    """
    def entry(c: dict) -> dict:
        p = {"column": c["column"]}
        if c.get("epoch_unit"):
            p["epoch_unit"] = c["epoch_unit"]
        return {
            "action": "ts_set_time_column",
            "label": f"Use '{c['column']}' as the time column",
            "confidence": _clamp(c["score"]),
            "why": (f"{c['parse_rate']:.0%} of sampled values parse, "
                    f"{c['monotonic_frac']:.0%} already in order, "
                    f"{c['uniqueness']:.0%} unique ({c['kind']})."),
            "params": p,
        }

    cands = [entry(chosen)]
    cands[0]["confidence"] = round(float(rec_confidence), 2)
    cands += [entry(c) for c in candidates if c["column"] != chosen["column"]]
    return _cap_below(cands, rec_confidence)


def dedupe_alternatives(n_conflicting: int, n_identical: int,
                        recommended_keep: str, rec_confidence: float) -> list[dict]:
    """Three ways to resolve duplicate timestamps; recommended keep pinned first."""
    conflict_note = (
        f"{n_conflicting} timestamp(s) have conflicting values, "
        f"{n_identical} are exact repeats."
    )
    entries = {
        "last": {"action": "ts_dedupe_timestamps", "params": {"keep": "last"},
                 "label": "Keep the LAST row per timestamp",
                 "confidence": _clamp(0.70 + 0.1 * (n_identical > n_conflicting)),
                 "why": "Latest write wins — the usual convention for sensor/SCADA "
                        "re-sends. " + conflict_note},
        "first": {"action": "ts_dedupe_timestamps", "params": {"keep": "first"},
                  "label": "Keep the FIRST row per timestamp",
                  "confidence": _clamp(0.55),
                  "why": "Original reading wins — right when later rows are "
                         "spurious retransmissions. " + conflict_note},
        "mean": {"action": "ts_dedupe_timestamps", "params": {"keep": "mean"},
                 "label": "Average numeric values per timestamp",
                 "confidence": _clamp(0.45 + 0.15 * (n_conflicting > 0)),
                 "why": "Averages conflicting numeric readings (keeps the first "
                        "value of text columns). " + conflict_note},
    }
    cands = [entries.pop(recommended_keep)] + list(entries.values())
    cands[0]["confidence"] = round(float(rec_confidence), 2)
    return _cap_below(cands, rec_confidence)


def ts_missing_alternatives(is_numeric: bool, missing_rate: float,
                            share_short: float, run_limit: int,
                            time_column: str, recommendation: str,
                            rec_confidence: float) -> list[dict]:
    """
    Fill choices for a time-series column. Entries with disabled=True are
    DISCLOSED suppressions — methods that are statistically wrong on an
    ordered series stay visible with the reason, instead of silently missing.
    """
    cands: list[dict] = []
    if is_numeric:
        cands.append({
            "action": "ts_interpolate_time",
            "params": {"run_limit": run_limit, "time_column": time_column},
            "label": f"Time-weighted interpolation (runs ≤ {run_limit} steps)",
            "confidence": _clamp(0.55 + 0.30 * share_short - 0.25 * missing_rate),
            "why": "Draws a line between the neighbours in TIME (a 3-step gap "
                   "gets 3 graded values). Fills short runs only; longer "
                   "outages stay NaN. Filled cells are flagged.",
        })
    cands.append({
        "action": "ts_ffill",
        "params": {"run_limit": run_limit},
        "label": f"Forward-fill (runs ≤ {run_limit} steps)",
        "confidence": _clamp((0.50 if is_numeric else 0.62)
                             + 0.25 * share_short - 0.25 * missing_rate),
        "why": "Carries the last known value forward — right for state-like "
               "signals (the price/setting that held until told otherwise). "
               "Fills short runs only; filled cells are flagged.",
    })
    cands.append({
        "action": "ts_flag_missing",
        "params": {},
        "label": "Leave NaN + add was-missing flag",
        "confidence": _clamp(0.45 + 0.40 * (1 - share_short)),
        "why": "Long outages are real absence — filling them invents data. "
               "Keeps every gap visible and flagged for later stages.",
    })
    if is_numeric:
        cands.append({
            "action": "impute_median",
            "params": {},
            "label": "Global median fill (demoted for time series)",
            "confidence": _clamp(0.32 + 0.1 * missing_rate),
            "why": "The GLOBAL median ignores the local level — a gap during a "
                   "peak gets a mid-range value and reads as a dip. Kept "
                   "available, but the time-aware fills above respect the "
                   "neighbourhood.",
        })
        # Disclosed suppressions — selectable nowhere, reason shown.
        cands.append({
            "action": "impute_knn", "disabled": True, "confidence": 0.0,
            "label": "KNN imputation — not offered for time series",
            "why": "Borrows values from rows that look similar REGARDLESS of "
                   "when they happened — on an ordered series that copies "
                   "across time (including from the future).",
        })
        cands.append({
            "action": "impute_mice", "disabled": True, "confidence": 0.0,
            "label": "MICE — not offered for time series",
            "why": "Models each column from the others over the WHOLE series, "
                   "so every filled value can draw on future rows — leakage "
                   "by construction on ordered data.",
        })
    cands.append({
        "action": "drop_column",
        "params": {},
        "label": f"Drop column ({missing_rate:.0%} missing)",
        "confidence": _clamp(0.30 + missing_rate),
        "why": "Removes the column entirely — right when most of it is empty.",
    })
    enabled = [c for c in cands if not c.get("disabled")]
    disabled = [c for c in cands if c.get("disabled")]
    rec_first = sorted(enabled, key=lambda c: c["action"] != recommendation)
    if rec_first and rec_first[0]["action"] == recommendation:
        rec_first[0]["confidence"] = round(float(rec_confidence), 2)
    return _cap_below(rec_first, rec_confidence) + disabled


def ts_outlier_alternatives(window: int, flag_rate: float,
                            rec_confidence: float) -> list[dict]:
    """Hampel card choices. Row-dropping is a disclosed suppression."""
    cands = [
        {"action": "ts_hampel_replace",
         "params": {"window": window},
         "label": f"Replace with rolling median (window {window})",
         "confidence": round(float(rec_confidence), 2),
         "why": "Each flagged value is judged against its OWN neighbourhood "
                "and replaced with the local median. Replaced cells are "
                "flagged; the time grid is untouched."},
        {"action": "cap_outliers",
         "label": "Cap to the global IQR fence (demoted for time series)",
         "confidence": _clamp(0.40 - 0.5 * flag_rate),
         "why": "A GLOBAL fence can flag every daily peak on a cyclic signal. "
                "Kept available, but the rolling window respects the cycle."},
        {"action": "drop_outlier_rows", "disabled": True, "confidence": 0.0,
         "label": "Drop the flagged rows — not offered for time series",
         "why": "Deleting a row deletes a TIMESTAMP — every later step "
                "(gaps, lags, rolling windows) is thrown off. Time series "
                "replace values; they don't drop moments."},
    ]
    return _cap_below(cands[:2], rec_confidence) + cands[2:]


def ts_stuck_alternatives(min_run: int, is_mode_value: bool,
                          rec_confidence: float) -> list[dict]:
    """Stuck-sensor card choices."""
    mask = {
        "action": "ts_mask_stuck",
        "params": {"min_run": min_run},
        "label": f"Mask stuck runs (≥ {min_run} identical steps) to NaN",
        "confidence": round(float(rec_confidence), 2) if not is_mode_value
                      else _clamp(0.40),
        "why": "A sensor repeating one exact value far beyond its natural "
               "repeat length is frozen, not measuring. Masked cells are "
               "flagged; nothing is dropped.",
    }
    drop = {"action": "drop_outlier_rows", "disabled": True, "confidence": 0.0,
            "label": "Drop the stuck rows — not offered for time series",
            "why": "Deleting rows deletes timestamps and breaks the grid."}
    return [mask, drop]


def ts_lag_alternatives(suggested: list[int], all_significant: dict,
                        seasonal: dict, rec_confidence: float) -> list[dict]:
    """Lag-set choices: the evidence-suggested set pinned first, then smaller
    conservative sets. Every option's params carry its exact lag list."""
    def fmt(lags):
        return ", ".join(str(l) for l in lags)

    cands = [{
        "action": "ts_add_lags", "params": {"lags": suggested},
        "label": f"Add suggested lags ({fmt(suggested)})",
        "confidence": round(float(rec_confidence), 2),
        "why": "The lags whose measured coefficients clear the significance "
               "band, strongest first.",
    }]
    if suggested != [1] and 1 in (all_significant or {}):
        cands.append({
            "action": "ts_add_lags", "params": {"lags": [1]},
            "label": "Lag 1 only (most conservative)",
            "confidence": _clamp(0.55),
            "why": "Just the previous step — the single strongest predictor "
                   "on almost any sensor series, and only one extra column.",
        })
    season_lags = sorted(set(seasonal.values()) & set(all_significant or {}))
    base = sorted({1, *season_lags})
    if season_lags and base != suggested:
        cands.append({
            "action": "ts_add_lags", "params": {"lags": base},
            "label": f"Lag 1 + seasonal ({fmt(base)})",
            "confidence": _clamp(0.60),
            "why": "The previous step plus the same moment one cycle ago "
                   "(daily/weekly) — compact and interpretable.",
        })
    return _cap_below(cands, rec_confidence)


def ts_rolling_alternatives(windows: list[dict],
                            rec_confidence: float) -> list[dict]:
    """Rolling-window choices; every option keeps the shift-by-1 guard."""
    wins = [w["window"] for w in windows]
    labels = " + ".join(w["label"] for w in windows)
    cands = [{
        "action": "ts_add_rolling",
        "params": {"windows": wins, "stats": ["mean", "std"]},
        "label": f"Rolling mean + std over {labels}",
        "confidence": round(float(rec_confidence), 2),
        "why": "Level and volatility of the recent past; windows end at the "
               "PREVIOUS step, so nothing at time t sees time t.",
    }]
    if len(wins) > 1:
        cands.append({
            "action": "ts_add_rolling",
            "params": {"windows": wins[:1], "stats": ["mean", "std"]},
            "label": f"Short window only ({windows[0]['label']})",
            "confidence": _clamp(0.58),
            "why": "Fewer columns; keeps only the recent-past summary.",
        })
    cands.append({
        "action": "ts_add_rolling",
        "params": {"windows": wins, "stats": ["mean", "std", "min", "max"]},
        "label": "Also add rolling min/max",
        "confidence": _clamp(0.50),
        "why": "Adds the recent extremes — useful for threshold-driven "
               "signals, at the cost of more columns.",
    })
    return _cap_below(cands, rec_confidence)


def time_grid_alternatives(freq_label: str, total_missing_steps: int,
                           freq_seconds: float, recommendation: str,
                           rec_confidence: float) -> list[dict]:
    """The one actionable choice is reindexing to the detected grid; when it IS
    the recommendation the dropdown pins it, otherwise it's offered below the
    engine's (lower) confidence in it."""
    reindex = {
        "action": "ts_reindex_to_grid",
        "params": {"freq_seconds": freq_seconds},
        "label": f"Reindex to the {freq_label} grid "
                 f"(+{total_missing_steps} empty rows)",
        "confidence": _clamp(rec_confidence if recommendation == "ts_reindex_to_grid"
                             else rec_confidence - 0.15),
        "why": "Inserts a NaN row for every missing step so gaps become visible, "
               "countable missing values for the next stage. Off-grid timestamps "
               "are kept, not snapped.",
    }
    return [reindex]
