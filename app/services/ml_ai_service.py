"""C1: the AI trainer — an LLM plans, the sealed engine runs.

The division of labour is strict, and it is the whole point:

  * The LLM sees COMPUTED FACTS about the current dataset (the same
    privacy-filtered schema brief the chat assistant uses, plus measured
    distinct/missing counts) and the user's goal, and returns a PLAN — the
    same fields a person fills in by hand, each with a stated reason.

  * The server VALIDATES every field against the real data. A hallucinated
    column fails with suggestions; an invalid model id is dropped; a time
    column that cannot be ordered is removed; out-of-range numbers are
    clamped; strict mode is downgraded to trusted only when strict genuinely
    cannot see the target. Every correction is recorded in `adjustments` and
    shown to the user — silent repair is how plans become fiction.

  * The metric is NOT the LLM's to pick. The plan carries the user's goal as
    text; `select_primary_metric` derives the metric from the goal and the
    measured target, exactly as a manual run does.

  * Nothing runs on approval that the phased engine would not run by hand:
    the UI applies the plan to the ordinary controls and calls the ordinary
    endpoints — same split, same CV-only comparison, same single test read.
    The AI computes no number that the seal protects.
"""
from __future__ import annotations

import difflib
import json
import math

import pandas as pd
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.services.llm_client import llm

log = get_logger(__name__)

_TUNING_OPTIONS = ("none", "auto", "random", "grid", "halving", "optuna")

_AI_SYSTEM = """You plan a machine-learning training run for a tabular dataset.
You DO NOT write code, compute metrics, or invent columns — you fill in the same
plan a careful practitioner would, using ONLY the columns and model ids listed,
and you explain every choice.

Return STRICT JSON, nothing else:
{
  "target": "<existing column to predict>",
  "business_goal": "<one line restating the user's goal — the engine derives the metric from this>",
  "time_column": null | "<existing column>",
  "group_column": null | "<existing column>",
  "test_size": 0.2,
  "cv_folds": 5,
  "models": ["<3-6 model ids from the catalog for the task>"],
  "tuning": "auto" | "none" | "random" | "grid" | "halving" | "optuna",
  "tuning_iter": 25,
  "calibrate": false,
  "tune_threshold": false,
  "importance": false,
  "training_mode": "strict" | "trusted",
  "model_reasons": {"<selected model id>": "<why this model suits these features and goal>"},
  "setting_guidance": [{"setting": "test_size | cv_folds | tuning_iter | model_id.parameter",
    "why": "<why the proposed value or engine search is appropriate>",
    "increase_when": "<observed evidence that warrants increasing it; tradeoff>",
    "decrease_when": "<observed evidence that warrants decreasing it; tradeoff>"}],
  "preparation_advice": ["<dataset-specific preparation to review before training>"],
  "reasons": {
    "target": "<why this column>",
    "split": "<why random/time/group — cite the column facts>",
    "models": "<why these candidates>",
    "tuning": "<why this search>",
    "extras": "<why calibrate/threshold/importance on or off>"
  }
}

Rules:
- target, time_column, group_column MUST be column names from the schema. Never invent one.
- Use time_column ONLY when rows are ordered records of a process (a datetime-parseable
  column) and predicting forward is the honest test. Use group_column ONLY when an entity
  repeats across rows AND deployment must generalize to unseen entities. A repeating
  predictive category (e.g. neighborhood for prices in known neighborhoods) alone
  does not require a group split. Never set both.
- You do not pick the metric: state the goal in business_goal and the engine derives it.
- models: ids from the catalog list for the task, most promising first; ALWAYS include the
  honest linear baseline (logistic for classification, linear for regression).
- calibrate and tune_threshold apply to classification only; tune_threshold is for binary
  targets where acting on the prediction needs a cutoff.
- training_mode "strict" replays the cleaning recipe from the raw upload (leakage-free by
  construction) and is the default; "trusted" trains on the prepared frame when the target
  or key features only exist there.
- Respect the explicit user-selected target when supplied.
- Explain test_size, cv_folds and tuning_iter, and the main parameters for EACH
  selected tunable model. Include when to increase/decrease values, overfitting,
  underfitting and compute tradeoffs. Model parameter guidance is advisory: the
  engine supplies validated search ranges in Phase 3; do not claim custom ranges run.
- Review numeric-looking text, units/ranges, missing values and rare categories.
  Preparation advice is not executed by this plan. Never recommend target-based
  filtering of the whole dataset before CV or using holdout scores to tune.
- Reasons must reference the column facts and the user's goal, not generic claims."""


def _dataset_brief(df: pd.DataFrame, max_cols: int = 60) -> str:
    """The privacy-filtered schema brief the chat assistant already uses, plus
    COMPUTED column facts the plan rules refer to (distinct counts, missing
    shares, datetime-parseability, repeat structure). Facts, not judgements —
    the judgement is the LLM's job, and checking it is the validator's."""
    from app.services.llm_transform_service import _schema_brief

    n = max(len(df), 1)
    facts = []
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        nun = int(s.nunique(dropna=True))
        miss = float(s.isna().mean())
        tags = []
        if nun == len(df):
            tags.append("all-unique (id-like: useless as target or group)")
        elif 1 < nun <= n // 2:
            tags.append(f"repeats (a group-split candidate if it names an entity)")
        if nun <= 1:
            tags.append("constant")
        if not pd.api.types.is_numeric_dtype(s):
            numeric_share = pd.to_numeric(s.dropna(), errors="coerce").notna().mean()
            if numeric_share >= .95:
                tags.append(f"numeric-looking text ({numeric_share:.1%} parseable); review units/ranges")
            dt = pd.to_datetime(s, errors="coerce", format="mixed")
            if float(dt.notna().mean()) > 0.8:
                tags.append("datetime-parseable (a time-split candidate)")
        facts.append(f"- {c}: distinct={nun}, missing={miss:.0%}"
                     + (" — " + "; ".join(tags) if tags else ""))
    from app.core.config import settings
    from app.services.privacy import mask_column_sample
    sample = "Row sample omitted by privacy settings."
    if settings.LLM_SEND_VALUES:
        columns = {}
        for c in list(df.columns)[:max_cols]:
            vals = [None if pd.isna(v) else str(v)[:200] for v in df[c].head(5)]
            if settings.LLM_MASK_PII:
                vals = [None if v is None else mask_column_sample(str(c), [v])[0] for v in vals]
            columns[str(c)] = vals
        records = [{c: vals[i] for c, vals in columns.items()} for i in range(min(5, len(df)))]
        sample = "Aligned row sample (privacy-filtered):\n" + json.dumps(records, ensure_ascii=False)
    return (_schema_brief(df) + "\n\n" + sample
            + "\n\nColumn facts (computed):\n" + "\n".join(facts))


def _catalog_brief() -> str:
    """Valid model ids per task, with availability — so the LLM cannot 'know'
    a model this install does not have."""
    from app.ml.model_zoo import catalog_descriptors
    from app.ml.types import ProblemType

    def ids(problem):
        out = []
        for g in catalog_descriptors(problem)["groups"]:
            for m in g["models"]:
                out.append(m["model_id"] + ("" if m["available"]
                           else f" (UNAVAILABLE — needs {m['requires']})"))
        return out

    return ("Model ids for classification: " + ", ".join(ids(ProblemType.BINARY))
            + "\nModel ids for regression: " + ", ".join(ids(ProblemType.REGRESSION))
            + "\nTuning options: " + ", ".join(_TUNING_OPTIONS)
            + " ('auto' = exhaustive grid when the space fits the budget, else randomized)")


# --------------------------------------------------------------------------- #
# validation — nothing the LLM wrote reaches execution unchecked
# --------------------------------------------------------------------------- #
def _match_column(name, df: pd.DataFrame):
    """Exact, else case/whitespace-insensitive. Returns (column | None, note | None)."""
    if name is None:
        return None, None
    t = str(name).strip()
    if not t:
        return None, None
    cols = [str(c) for c in df.columns]
    if t in cols:
        return t, None
    folded = {c.casefold(): c for c in cols}
    if t.casefold() in folded:
        real = folded[t.casefold()]
        return real, f"'{t}' matched the existing column '{real}'"
    return None, f"'{t}' is not a column in the dataset"


def _clamp(value, lo, hi, default, cast, name, adjustments):
    try:
        v = cast(value)
        if not math.isfinite(v):
            raise ValueError("nonfinite")
    except (TypeError, ValueError, OverflowError):
        adjustments.append(f"{name} '{value}' is not a number — using {default}")
        return default
    if v < lo or v > hi:
        clamped = min(max(v, lo), hi)
        adjustments.append(f"{name} {v} is outside [{lo}, {hi}] — clamped to {clamped}")
        return clamped
    return v


def validate_plan(raw: dict, df: pd.DataFrame, job_id: str, db: Session) -> dict:
    """Turn the LLM's proposal into a plan the engine will actually accept —
    or a refusal that says why. Every correction is recorded."""
    from app.ml.candidates import baseline_id
    from app.ml.model_zoo import candidates_for, catalog_descriptors
    from app.ml.problem import detect_problem_type
    from app.ml.split import plan_split
    from app.ml.types import ProblemType, TrainSpec
    from app.services.ml_service import _mode_frame

    adjustments: list[str] = []
    reasons = raw.get("reasons") if isinstance(raw.get("reasons"), dict) else {}
    reasons = {str(k): str(v) for k, v in reasons.items()}

    # ── target: the one field with no repair fallback ──────
    target, note = _match_column(raw.get("target"), df)
    if note and target:
        adjustments.append(f"target {note}")
    if target is None:
        wanted = str(raw.get("target") or "").strip()
        close = difflib.get_close_matches(wanted, [str(c) for c in df.columns], n=3)
        hint = f" Closest columns: {', '.join(close)}." if close else ""
        return {"ok": False,
                "reason": f"The AI chose target '{wanted}', which does not exist "
                          f"in the dataset.{hint} Rephrase the goal naming the "
                          f"column to predict."}

    y = df[target]
    problem = detect_problem_type(y.dropna(), None)

    # ── split keys: must exist, be orderable/groupable, never both ─────────
    time_col, tnote = _match_column(raw.get("time_column"), df)
    if tnote:
        adjustments.append(f"time_column {tnote}" if time_col is None
                           else f"time_column {tnote}")
    group_col, gnote = _match_column(raw.get("group_column"), df)
    if gnote:
        adjustments.append(f"group_column {gnote}" if group_col is None
                           else f"group_column {gnote}")

    if time_col == target:
        adjustments.append("time_column was the target — removed")
        time_col = None
    if group_col == target:
        adjustments.append("group_column was the target — removed")
        group_col = None
    if time_col and group_col:
        adjustments.append("both time and group split were set — an explicit time "
                           "ordering is the stronger statement, keeping the time split")
        group_col = None
    if time_col is not None:
        key = pd.to_datetime(df[time_col], errors="coerce", format="mixed")
        if key.isna().all() and pd.to_numeric(df[time_col], errors="coerce").isna().all():
            adjustments.append(f"time_column '{time_col}' cannot be ordered as dates "
                               f"or numbers — removed (random split instead)")
            time_col = None
    if group_col is not None:
        nun = int(df[group_col].nunique(dropna=False))
        if nun < 2 or nun >= len(df):
            adjustments.append(f"group_column '{group_col}' has {nun} distinct value(s) "
                               f"across {len(df)} rows — not a repeating entity, removed")
            group_col = None

    # ── models: filter to the catalog for the DETECTED task ────────────────
    availability = {}
    for g in catalog_descriptors(problem)["groups"]:
        for m in g["models"]:
            availability[m["model_id"]] = m
    requested = [str(m) for m in (raw.get("models") or []) if str(m).strip()]
    models = []
    for mid in requested:
        info = availability.get(mid)
        if info is None:
            adjustments.append(f"model '{mid}' is not in the catalog for "
                               f"{problem.value.replace('_', ' ')} — dropped")
        elif not info["available"]:
            adjustments.append(f"model '{mid}' needs {info['requires']} (not "
                               f"installed) — dropped")
        elif mid not in models:
            models.append(mid)
    base = baseline_id(problem)
    if base not in models:
        models.append(base)
        adjustments.append(f"baseline '{base}' added — the comparison needs the "
                           f"honest reference the AI left out")
    if models == [base] and not requested:
        models = [c.model_id for c in candidates_for(problem, None)
                  if availability.get(c.model_id, {}).get("available")]
        adjustments.append("no usable models were proposed — using the curated "
                           "defaults for the task")

    # ── scalars: clamped, never trusted ────────────────────
    test_size = _clamp(raw.get("test_size", 0.2), 0.1, 0.5, 0.2, float,
                       "test_size", adjustments)
    cv_folds = _clamp(raw.get("cv_folds", 5), 2, 10, 5, int, "cv_folds", adjustments)
    tuning = str(raw.get("tuning") or "auto").lower()
    if tuning not in _TUNING_OPTIONS:
        adjustments.append(f"tuning '{tuning}' is not a strategy — using 'auto'")
        tuning = "auto"
    tuning_iter = _clamp(raw.get("tuning_iter", 25), 1, 100, 25, int,
                         "tuning_iter", adjustments)

    calibrate = bool(raw.get("calibrate"))
    tune_threshold = bool(raw.get("tune_threshold"))
    importance = bool(raw.get("importance"))
    if problem is ProblemType.REGRESSION and (calibrate or tune_threshold):
        adjustments.append("calibrate/tune_threshold apply to classification only — "
                           "switched off for this numeric target")
        calibrate = tune_threshold = False
    if tune_threshold and problem is not ProblemType.BINARY:
        adjustments.append("tune_threshold is for binary targets — switched off")
        tune_threshold = False

    # ── training mode: strict unless strict provably cannot see the target ─
    mode = str(raw.get("training_mode") or "strict").lower()
    if mode not in ("strict", "trusted"):
        adjustments.append(f"training_mode '{mode}' is not a mode — using 'strict'")
        mode = "strict"
    if mode == "strict":
        try:
            _mode_frame(job_id, db, "strict", target)
        except ValueError as e:
            adjustments.append(f"strict mode is impossible here ({e}) — using trusted")
            mode = "trusted"
        except KeyError:
            pass                                   # no job context; leave as-is

    goal = str(raw.get("business_goal") or "").strip()

    plan = {
        "target": target,
        "business_goal": goal,
        "time_column": time_col,
        "group_column": group_col,
        "test_size": round(float(test_size), 3),
        "cv_folds": int(cv_folds),
        "random_state": 42,
        "models": models,
        "tuning": tuning,
        "tuning_iter": int(tuning_iter),
        "calibrate": calibrate,
        "tune_threshold": tune_threshold,
        "importance": importance,
        "training_mode": mode,
    }

    # ── the definitive check: the engine's own Phase-1 guards ──────────────
    frame = df
    try:
        frame = _mode_frame(job_id, db, mode, target)
    except KeyError:
        pass
    spec = TrainSpec(target=target, business_goal=goal or None,
                     time_column=time_col, group_column=group_col,
                     test_size=plan["test_size"], cv_folds=plan["cv_folds"],
                     models=models, tuning=tuning, tuning_iter=plan["tuning_iter"])
    try:
        split = plan_split(frame, spec)
    except ValueError as e:
        return {"ok": False,
                "reason": f"The AI's plan cannot run: {e}",
                "adjustments": adjustments}

    from app.services.ml_service import tuning_plan_from_job
    tuning_plan = None
    try:
        tuning_plan = tuning_plan_from_job(job_id, spec, db, mode)
    except KeyError:
        pass  # Direct validator calls can omit persisted job context.

    model_reasons = raw.get("model_reasons", {})
    model_reasons = ({mid: str(model_reasons[mid])[:2000] for mid in models if mid in model_reasons}
                     if isinstance(model_reasons, dict) else {})
    guidance = raw.get("setting_guidance", [])
    guidance = [{k: str(item.get(k, ""))[:2000]
                 for k in ("setting", "why", "increase_when", "decrease_when")}
                for item in guidance[:40] if isinstance(item, dict)] if isinstance(guidance, list) else []
    advice = raw.get("preparation_advice", [])
    advice = [str(s)[:2000] for s in advice[:20]] if isinstance(advice, list) else []
    from app.ml.encoders import finisher_layout
    layout = finisher_layout(frame.drop(columns=[target, time_col, group_col], errors="ignore"))
    preparation_warnings = []
    if layout["parsed_num"]:
        preparation_warnings.append("Numeric text: " + ", ".join(layout["parsed_num"])
            + ". In trusted mode, numeric values are parsed inside the pipeline; invalid values "
              "are imputed from each training fold. Review ranges and units in Transform first.")
    if layout["bounded_cat"]:
        preparation_warnings.append("Repeated categories: " + ", ".join(layout["bounded_cat"])
            + ". In trusted mode, bounded one-hot encoding preserves category identity "
              "(up to 256 outputs per column); remaining rare categories share a bucket.")

    return {
        "ok": True,
        "plan": plan,
        "reasons": reasons,
        "model_reasons": model_reasons,
        "setting_guidance": guidance,
        "preparation_advice": advice,
        "adjustments": adjustments,
        # Derived by the ENGINE from the plan — not the LLM's claims.
        "derived": {
            "problem_type": split["problem_type"],
            "primary_metric": split["primary_metric"],
            "metric_reason": split["metric_reason"],
            "strategy": split["strategy"],
            "rows": split["rows"],
            "warnings": split["warnings"],
            "preparation_warnings": preparation_warnings,
            "tuning_plan": tuning_plan,
        },
    }


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def propose_training_plan(job_id: str, db: Session, instruction: str,
                          target_column: str | None = None) -> dict:
    """Instruction -> validated plan. Fits nothing, reads no test row."""
    from app.services.ml_service import load_current_dataframe

    if not instruction or not instruction.strip():
        return {"ok": False, "reason": "Describe what the model should predict."}
    if not llm.is_enabled():
        return {
            "ok": False,
            "reason": "The AI planner needs a configured LLM. Set a provider and "
                      "key in AI settings (or .env) — or fill the phases by hand; "
                      "the engine is the same either way.",
        }

    df = load_current_dataframe(job_id, db)
    selected_target, _ = _match_column(target_column, df)
    if target_column and selected_target is None:
        return {"ok": False, "reason": f"Selected target '{target_column}' does not exist in the current dataset."}
    user = (
        f"Current dataset (active version):\n{_dataset_brief(df)}\n\n"
        f"{_catalog_brief()}\n\n"
        f"The user's goal: {instruction.strip()}\n\n"
        f"User-selected target: {selected_target or 'infer from the goal'}\n\n"
        "Return the JSON plan now."
    )
    raw = llm.complete_json(_AI_SYSTEM, user, max_tokens=4000)
    if raw is None:
        return {"ok": False,
                "reason": "The AI did not return a usable plan (it may be "
                          "rate-limited). Try again, or fill the phases by hand."}
    if not isinstance(raw, dict):
        return {"ok": False, "reason": "The AI returned an unexpected format."}

    correction = None
    if selected_target and raw.get("target") != selected_target:
        correction = f"AI target '{raw.get('target')}' replaced with user-selected target '{selected_target}'."
        raw = dict(raw, target=selected_target)
    out = validate_plan(raw, df, job_id, db)
    if correction:
        out.setdefault("adjustments", []).insert(0, correction)
    out["instruction"] = instruction.strip()
    out["planner"] = f"{llm.provider}:{llm.model}" if llm.is_enabled() else "disabled"
    if out.get("ok"):
        log.info(f"AI plan job={job_id[:8]} target={out['plan']['target']} "
                 f"models={len(out['plan']['models'])} "
                 f"adjustments={len(out['adjustments'])}")
    return out
