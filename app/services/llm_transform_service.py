"""
LLM-assisted transform.

Flow (plan → approve → apply):

1. propose_plan(job, prompt):
   - gathers the CURRENT dataset schema (columns, dtypes, sample values) at the
     active version,
   - asks the LLM to translate the user's natural-language request into ONE OR
     MORE of our known safe operations (presets) or a single sandboxed
     expression,
   - validates the proposal against the allowed operation set,
   - returns the plan + a human-readable description WITHOUT applying anything.

2. The route returns that plan; the UI shows it as a pending change log.

3. apply_plan(job, steps/expression) runs the approved plan through the normal
   transform service (batch or expression), so it commits one undoable version.

Safety: the LLM never returns executable code. It can only choose from our
vetted presets or produce an expression, which still goes through the locked-down
sandbox. If the LLM is disabled or rate-limited, propose_plan returns a clear
"unavailable" result and the rest of the app is unaffected.
"""

from __future__ import annotations

import json

import pandas as pd

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.preprocessing.transforms import (
    PRESETS, TransformError, expression_violation, normalize_preset_params,
    to_expression_code, to_pandas_code,
)
from app.services.llm_client import llm
from app.services.filter_intent import numeric_row_rule
from app.services.versioning_service import load_active_dataframe

log = get_logger(__name__)

_ALLOWED_OPS = sorted(PRESETS.keys())

_SYSTEM = """You translate a user's plain-English data-cleaning request into a JSON plan
using ONLY the allowed operations. You never write code or import anything.

Return STRICT JSON with this shape:
{
  "description": "<one sentence describing what will happen, in plain English>",
  "steps": [
    {"operation": "<one of the allowed operations>", "params": { ... }}
  ],
  "expression": null
}

OR, if a single pandas expression is the cleanest fit:
{
  "description": "<one sentence>",
  "steps": [],
  "expression": "<a pandas expression using df, pd, np>",
  "target_column": "<column to assign the result to, or null for a full-table result>"
}

Allowed operations and their params:
- rename_column {column, new_name}
- drop_columns {columns:[...]}
- drop_rows {indices:[...]}
- create_column {new_name, value | copy_from}
- cast_type {column, to_type: int|float|string|category|datetime|bool}
- fillna {column, strategy: value|mean|median|mode|ffill|bfill, value?}
- replace_values {column, find, replace}
- filter_rows {column, op: ==|!=|>|>=|<|<=|contains|isna|notna, value}
- filter_expr {condition, mode: keep|drop}  -- keep or DROP rows by a boolean condition over df, INCLUDING column-to-column comparisons. Use this to remove rows, e.g. drop rows where bath exceeds bhk: {"operation":"filter_expr","params":{"condition":"df[\\"bath\\"] > df[\\"bhk\\"] + 1","mode":"drop"}}
- merge_columns {columns:[...], new_name, separator?, drop_originals?}
- apply_math {left_column, operator: add|subtract|multiply|divide|power|modulo, right_column | right_value, new_name}
- map_values {column, mapping:{...}, keep_unmapped?}
- string_op {column, string_op: upper|lower|strip|title}
- extract_number {column, new_name?, as_int?}  -- pulls the first number out of each cell: "2BHK"->2, "3 bedroom"->3
- regex_replace {column, pattern, replace}  -- regex find/replace on a text column
- sort {column, ascending?}
- drop_duplicates {columns?:[...]}

For requests like "keep only the number in the size/BHK column", use extract_number:
  {"operation": "extract_number", "params": {"column": "<the column>"}}
This is the preferred, safe way — do NOT use an expression with .str.extract for that.

To REMOVE/DROP rows matching a rule (e.g. "remove rows where bath is more than 1 above bhk"),
use filter_expr with mode "drop" — NEVER an expression ending in .sum() (that only counts and
will fail to apply). For COUNTING questions ("how many rows where ..."), the app has a separate
metric tool; if asked only to count, describe it but return an empty plan with a note that the
Metric counter should be used. When a request says BOTH remove and count, prefer the removal
(filter_expr) plan and mention the count happens via the metric tool."""

_SYSTEM += """
Check any concrete example against your proposed inequality before returning it.
For example, 'size is 2, bath cannot be more than 3' means keep bath <= size + 1.
It does NOT mean bath + 1 <= size. When a verbal rule contradicts a concrete
example, explain that you follow the example; if the intended limit remains
unclear, ask for clarification instead of offering a change.
For numeric columns, prefer the shortest full-table expression with no casts.
"""

# Share the operation contracts with conversational chat, not just op names.
_OPERATION_RULES = _SYSTEM.split("Allowed operations and their params:\n", 1)[1]


def _normalize_ai_steps(steps: list) -> list[dict]:
    valid = []
    for s in steps:
        if not isinstance(s, dict) or s.get("operation") not in PRESETS:
            raise TransformError("The AI proposed a malformed or unsupported operation.")
        op = s["operation"]
        params = normalize_preset_params(op, s.get("params"))
        if op == "cast_type" and params.get("to_type") not in (
            "int", "float", "string", "category", "datetime", "bool",
        ):
            raise TransformError("cast_type requires a valid 'to_type'.")
        if op == "filter_expr":
            cond = params.get("condition")
            violation = expression_violation(cond) if isinstance(cond, str) else "Missing 'condition'."
            if violation:
                raise TransformError(f"Filter condition rejected: {violation}")
        valid.append({"operation": op, "params": params})
    return valid


def _schema_brief(df: pd.DataFrame, max_cols: int = 60, sample_n: int = 3) -> str:
    from app.core.config import settings
    from app.services.privacy import mask_column_sample

    lines = [f"rows={len(df)}, columns={df.shape[1]}"]
    for c in list(df.columns)[:max_cols]:
        if not getattr(settings, "LLM_SEND_VALUES", True):
            # Privacy-max mode: never send raw values, only name + dtype.
            lines.append(f"- {c} ({df[c].dtype})")
            continue
        vals = df[c].dropna().astype(str).head(sample_n).tolist()
        if getattr(settings, "LLM_MASK_PII", True):
            vals = mask_column_sample(str(c), vals)
        lines.append(f"- {c} ({df[c].dtype}) e.g. {vals}")
    return "\n".join(lines)


def propose_plan(job: PipelineJob, prompt: str, db) -> dict:
    if not prompt or not prompt.strip():
        return {"ok": False, "reason": "Empty prompt."}
    if not llm.is_enabled():
        return {
            "ok": False,
            "reason": "The AI assistant is not configured. Set LLM_PROVIDER and an "
                      "API key in .env to use natural-language transforms, or use the "
                      "preset/expression tabs instead.",
        }

    df = load_active_dataframe(job, db)
    schema = _schema_brief(df)
    user = (
        f"Current dataset schema (active version):\n{schema}\n\n"
        f"User request: {prompt.strip()}\n\n"
        f"Allowed operations: {_ALLOWED_OPS}\n"
        "Return the JSON plan now."
    )

    raw = llm.complete_json(_SYSTEM, user, max_tokens=1200)
    checked_rule = numeric_row_rule(prompt, df)
    if checked_rule:
        if checked_rule["kind"] == "none":
            return {"ok": False, "reason": checked_rule["confirm"]}
        return {"ok": True, "kind": "expression", "description": checked_rule["confirm"],
                "expression": checked_rule["expression"], "target_column": None, "steps": []}
    if raw is None:
        return {
            "ok": False,
            "reason": "The AI assistant did not return a usable plan (it may be "
                      "rate-limited). Try again shortly, or use presets/expressions.",
        }
    if not isinstance(raw, dict):
        return {"ok": False, "reason": "The AI returned an unexpected format."}

    description = str(raw.get("description") or "").strip()
    steps = raw.get("steps") or []
    expression = raw.get("expression")
    target_column = raw.get("target_column")

    # ── validate the proposal ───────────────────────────────
    if expression:
        if not isinstance(expression, str) or expression_violation(expression):
            return {"ok": False, "reason": "The proposed expression was unsafe and was rejected."}
        return {
            "ok": True, "kind": "expression", "description": description,
            "expression": expression, "target_column": target_column, "steps": [],
        }

    if not isinstance(steps, list) or not steps:
        return {"ok": False, "reason": description or "The AI could not form a valid plan."}

    try:
        valid_steps = _normalize_ai_steps(steps)
    except TransformError as e:
        return {"ok": False, "reason": str(e)}

    return {
        "ok": True, "kind": "batch", "description": description,
        "steps": valid_steps, "expression": None,
    }


_ADVISE_SYSTEM = """You are a senior data scientist advising on how to prepare a tabular
dataset for a stated goal. You are given the dataset's columns (name, dtype, sample
values), and optionally a target column, the modeling goal, and who will use the result.

Give concise, practical, dataset-specific advice. Return STRICT JSON:
{
  "summary": "<2-3 sentence overview of your recommended approach>",
  "recommendations": [
    {"columns": ["<col>", ...], "action": "<what to do>", "why": "<short reason>"}
  ],
  "watch_outs": ["<risk or caveat>", ...]
}

Base every recommendation on the ACTUAL columns and their sample values shown — refer to
real column names. Consider: which columns to drop (ids, leakage, constants, free text),
which to combine, which to encode/scale, target leakage, and class imbalance if relevant.
Do NOT invent columns that are not listed. This is ADVICE only; you are not applying it."""


def advise(job: PipelineJob, db, *, goal: str = "", target_column: str = "",
           audience: str = "") -> dict:
    """
    Advisory mode: recommend a preparation strategy for the dataset given the
    user's goal/target/audience. Returns guidance only — nothing is applied.
    """
    if not llm.is_enabled():
        return {
            "ok": False,
            "reason": "The AI advisor is not configured. Set LLM_PROVIDER and an API key "
                      "in .env to get recommendations.",
        }

    df = load_active_dataframe(job, db)
    schema = _schema_brief(df, max_cols=80, sample_n=4)
    parts = [f"Dataset schema (active version):\n{schema}"]
    if target_column:
        parts.append(f"Target column: {target_column}")
    if goal:
        parts.append(f"Goal: {goal}")
    if audience:
        parts.append(f"Who will use the result: {audience}")
    parts.append("Give your JSON recommendations now.")
    user = "\n\n".join(parts)

    raw = llm.complete_json(_ADVISE_SYSTEM, user, max_tokens=1500)
    if raw is None:
        return {"ok": False, "reason": "The AI advisor did not respond (it may be rate-limited). Try again shortly."}
    if not isinstance(raw, dict):
        return {"ok": False, "reason": "The AI returned an unexpected format."}

    return {
        "ok": True,
        "summary": str(raw.get("summary") or "").strip(),
        "recommendations": raw.get("recommendations") or [],
        "watch_outs": raw.get("watch_outs") or [],
    }


_VISUAL_SYSTEM = """You convert a user's plain-English analytics question about a tabular
dataset into a STRICT JSON spec the app can compute. You are given the real columns
(name, dtype, sample values). Use ONLY real column names from the list.

Return one of these shapes:

For a count/metric question ("how many rows where ..."):
{"mode": "metric", "description": "<plain English>", "condition": "<pandas boolean expr over df>"}
  e.g. condition: df["bath"] > df["bhk"] + 2

For a distribution of one numeric column:
{"mode": "chart", "description": "...", "spec": {"kind": "histogram", "column": "<numeric col>", "bins": 20}}

For counts of one categorical column:
{"mode": "chart", "description": "...", "spec": {"kind": "bar", "column": "<categorical col>", "top": 15}}

For the relationship between two numeric columns:
{"mode": "chart", "description": "...", "spec": {"kind": "scatter", "x": "<numeric>", "y": "<numeric>"}}

Conditions may use only df, comparisons (> >= < <= == !=), + - * / and parentheses.
Do NOT use imports, .str, .apply, loops, or lambdas. If the question cannot be answered
with these, return {"mode": "none", "description": "<why>"}."""


def ask_visual(job: PipelineJob, db, question: str) -> dict:
    """Turn a natural-language analytics question into a validated metric/chart spec."""
    if not question or not question.strip():
        return {"ok": False, "reason": "Empty question."}
    if not llm.is_enabled():
        return {"ok": False, "reason": "The AI is not configured. Use the direct metric box or chart "
                                       "builder instead — they work without an API key."}
    df = load_active_dataframe(job, db)
    schema = _schema_brief(df)
    user = (f"Dataset schema (active version):\n{schema}\n\n"
            f"Question: {question.strip()}\n\nReturn the JSON spec now.")
    raw = llm.complete_json(_VISUAL_SYSTEM, user, max_tokens=600)
    if raw is None:
        return {"ok": False, "reason": "The AI did not respond (it may be rate-limited). "
                                       "Use the direct metric box or chart builder instead."}
    if not isinstance(raw, dict):
        return {"ok": False, "reason": "The AI returned an unexpected format."}

    mode = raw.get("mode")
    cols = set(str(c) for c in df.columns)
    if mode == "metric":
        cond = raw.get("condition") or ""
        if expression_violation(cond):
            return {"ok": False, "reason": "The AI proposed an unsafe condition; rejected."}
        return {"ok": True, "mode": "metric", "description": raw.get("description", ""),
                "condition": cond}
    if mode == "chart":
        spec = raw.get("spec") or {}
        # validate referenced columns actually exist (dataset-agnostic check)
        for key in ("column", "x", "y"):
            if key in spec and spec[key] not in cols:
                return {"ok": False, "reason": f"The AI referenced a column that does not exist: '{spec.get(key)}'."}
        return {"ok": True, "mode": "chart", "description": raw.get("description", ""), "spec": spec}
    return {"ok": False, "reason": raw.get("description") or "The AI could not answer that with a chart or metric."}


# ════════════════════════════════════════════════════════════
# UNIFIED ASSISTANT — classify intent, then route + execute
# ════════════════════════════════════════════════════════════
_ROUTER_SYSTEM = """You are a data assistant with the user's CURRENT dataset schema (real columns,
dtypes, sample values). Classify the user's request into exactly ONE intent and return STRICT JSON:

{"intent": "transform" | "count" | "chart" | "advice" | "answer", "reason": "<one short sentence>"}

- "transform": the user wants to CHANGE the data (drop/rename/create/cast/fill/filter/remove rows/extract numbers/etc.)
- "count": the user wants a NUMBER of rows matching a condition ("how many rows where ...")
- "chart": the user wants a distribution/relationship visual (histogram/bar/scatter)
- "advice": the user asks what they SHOULD do to prepare the data for a goal
- "answer": a general question about the data answerable in words from the schema

Pick "count" for "how many", "transform" for "remove/drop/change", "chart" for "show/plot/distribution".
Use ONLY this JSON, nothing else."""


def assistant(job: PipelineJob, prompt: str, db) -> dict:
    """
    Single entry point: scan the dataset, classify what the user wants, and route
    to the right handler so the UI can act on it directly (apply a transform, show
    a count, render a chart, or display advice) — like a normal AI chat that has
    the live dataset in context.
    """
    if not prompt or not prompt.strip():
        return {"ok": False, "reason": "Empty request."}
    if not llm.is_enabled():
        return {"ok": False, "reason": "The AI is not configured. Set LLM_PROVIDER and an API key in "
                                       ".env, or use the preset / metric / chart tools directly."}

    df = load_active_dataframe(job, db)
    schema = _schema_brief(df)
    raw = llm.complete_json(
        _ROUTER_SYSTEM,
        f"Dataset schema (active version):\n{schema}\n\nUser request: {prompt.strip()}\n\nClassify now.",
        max_tokens=200,
    )
    intent = (raw or {}).get("intent") if isinstance(raw, dict) else None
    if intent is None:
        return {"ok": False, "reason": "The AI did not respond (it may be rate-limited). Try the direct tools."}

    # Route to the specialised handler and tag the result with its kind so the UI
    # knows how to present it (apply button, inline metric, inline chart, advice).
    if intent == "transform":
        out = propose_plan(job, prompt, db)
        out["intent"] = "transform"
        return out
    if intent in ("count", "chart"):
        out = ask_visual(job, db, prompt)
        out["intent"] = intent
        return out
    if intent == "advice":
        out = advise(job, db, goal=prompt)
        out["intent"] = "advice"
        return out
    # "answer" — a short textual reply grounded in the schema.
    ans = llm.complete_json(
        'Answer the user briefly in JSON: {"text": "<concise answer grounded in the schema>"}. '
        "Do not invent columns not present.",
        f"Schema:\n{schema}\n\nQuestion: {prompt.strip()}",
        max_tokens=400,
    )
    text = (ans or {}).get("text") if isinstance(ans, dict) else None
    return {"ok": True, "intent": "answer", "text": text or "I can answer questions about your columns, "
            "count rows, make charts, or transform the data — try rephrasing."}


# ════════════════════════════════════════════════════════════
# CONVERSATIONAL TRANSFORM — GPT-style: confirm, preview, approve
# ════════════════════════════════════════════════════════════
_CHAT_SYSTEM = """You are a friendly data-cleaning assistant, like ChatGPT but specialised in
transforming the user's CURRENT tabular dataset. You are given the dataset schema (real columns,
dtypes, sample values) and the running conversation.

When the user asks to CHANGE the data, reply with STRICT JSON:
{
  "confirm": "<one sentence restating, in correct clear English, exactly what you will do>",
  "kind": "batch" | "expression",
  "steps": [ {"operation": "<op>", "params": {...}} ],   // when kind=batch
  "expression": "<pandas expr over df>",                  // when kind=expression
  "target_column": "<col or null>",                       // for expression
  "note": "<optional short note, e.g. an assumption you made>"
}

If you cannot do it with the allowed operations, reply:
{"confirm": "<why not / what you'd need>", "kind": "none"}

If the user is only chatting or asking a question (not requesting a change), reply:
{"confirm": "<your helpful answer>", "kind": "none"}

Rules: use ONLY real column names from the schema. Use the allowed operations only. Expressions
may use df, comparisons, + - * / and parentheses — NO imports, .str, .apply, loops, or lambdas.
For pulling numbers out of text use the extract_number operation. To remove rows by a condition
use filter_expr with mode drop. Always make "confirm" a clear restatement so the user can verify
your understanding before approving."""

_CHAT_SYSTEM += "\n\nAllowed operations and their params:\n" + _OPERATION_RULES + """

Use the EXACT parameter names above: cast_type uses to_type, NOT dtype;
filter_expr uses condition, NOT expr. Use extract_number before comparing a
formatted size such as '2 BHK' or '4 Bedroom'; a cast cannot parse that text.
For an already-numeric size, compare directly without unnecessary casts.
An expression for removing rows must return the FULL filtered DataFrame, e.g.
df[df['bath'] <= df['size'] + 1], not just df['bath'] > df['size'] + 1.
Never put assignments, imports, comments, or multiple statements in expression.
"""


# Preview simulation cap: above this many rows the proposal is simulated on the
# head slice so the preview stays instant; the payload flags the approximation.
_PREVIEW_SIM_ROWS = 20_000


def _preview_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """The frame the proposal is simulated on: the FULL data when small enough
    (so filters/sorts/dedups preview honestly — a 2-row slice shows no change
    when the affected rows are further down), else a capped head slice."""
    if len(df) > _PREVIEW_SIM_ROWS:
        return df.head(_PREVIEW_SIM_ROWS).copy(), True
    return df.copy(), False


def _apply_proposal_to(df: pd.DataFrame, proposal: dict):
    """Run a validated proposal on a dataframe copy; return the new df (no commit)."""
    from app.preprocessing.transforms import apply_batch, apply_expression
    if proposal["kind"] == "expression":
        out, _ = apply_expression(df.copy(), proposal["expression"], proposal.get("target_column"))
        return out
    out, _ = apply_batch(df.copy(), proposal["steps"])
    return out


def _rows_to_records(df: pd.DataFrame, cols=None) -> list[dict]:
    sub = df if cols is None else df[[c for c in cols if c in df.columns]]
    out = []
    for _, row in sub.iterrows():
        rec = {}
        for k, v in row.items():
            try:
                rec[str(k)] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
            except Exception:  # noqa: BLE001
                rec[str(k)] = str(v)
        out.append(rec)
    return out


def chat_transform(job: PipelineJob, db, messages: list[dict]) -> dict:
    """
    Conversational transform. `messages` is the chat history:
    [{"role":"user"|"assistant","content":"..."}].  Returns a confirmation, a real
    2-row before/after preview, and the validated plan (not yet applied).
    """
    if not messages:
        return {"ok": False, "reason": "No message provided."}
    if not llm.is_enabled():
        return {"ok": False, "reason": "The AI assistant is not configured. Set LLM_PROVIDER and an "
                                       "API key in .env, or use the Preset / Expression tabs."}

    df = load_active_dataframe(job, db)
    schema = _schema_brief(df)

    # Compose the conversation into a single user turn for the JSON model.
    convo = "\n".join(f"{m.get('role','user').upper()}: {m.get('content','')}" for m in messages[-8:])
    user = (f"Dataset schema (active version):\n{schema}\n\n"
            f"Allowed operations: {_ALLOWED_OPS}\n\n"
            f"Conversation so far:\n{convo}\n\nReply with the JSON now.")

    raw = llm.complete_json(_CHAT_SYSTEM, user, max_tokens=1100)
    latest_request = next((m.get("content", "") for m in reversed(messages)
                           if m.get("role", "user") == "user"), "")
    # Resolve explicit limits from the current user request, never from a stale
    # assistant answer in the conversation. Preview and both code paths below
    # are generated from this same corrected proposal.
    checked_rule = numeric_row_rule(latest_request, df)
    if checked_rule:
        raw = checked_rule
    if raw is None:
        return {"ok": False, "reason": "The AI did not respond (it may be rate-limited). Try again, "
                                       "or use the Preset / Expression tabs."}
    if not isinstance(raw, dict):
        return {"ok": False, "reason": "The AI returned an unexpected format."}

    confirm = str(raw.get("confirm") or "").strip()
    kind = raw.get("kind")
    note = str(raw.get("note") or "").strip()

    # Conversational / non-change reply: just talk back.
    if kind in (None, "none", ""):
        return {"ok": True, "kind": "chat", "confirm": confirm or "I can help change your data — "
                "tell me what to do, e.g. 'remove rows where bath is more than 1 above bhk'."}

    # ── validate the proposal (same safety as propose_plan) ──
    proposal = {"kind": kind}
    if kind == "expression":
        expr = raw.get("expression")
        if not isinstance(expr, str) or expression_violation(expr):
            return {"ok": False, "reason": "The proposed expression was unsafe and was rejected."}
        proposal["expression"] = expr
        proposal["target_column"] = raw.get("target_column")
        code_str = (f'df["{raw.get("target_column")}"] = {expr}'
                    if raw.get("target_column") else expr)
    elif kind == "batch":
        steps = raw.get("steps") or []
        if not isinstance(steps, list) or not steps:
            return {"ok": False, "reason": confirm or "The AI could not form a valid plan."}
        try:
            valid = _normalize_ai_steps(steps)
        except TransformError as e:
            return {"ok": False, "reason": str(e)}
        proposal["steps"] = valid
        code_str = "  •  ".join(f'{s["operation"]}({s["params"]})' for s in valid)
    else:
        return {"ok": False, "reason": f"Unknown plan kind '{kind}'."}

    # Runnable pandas for a notebook (`df` variable) — copy/paste ready. The
    # short code_str above stays as the human-readable plan summary.
    try:
        pandas_code = to_pandas_code(proposal)
    except Exception:  # noqa: BLE001 - codegen must never sink the reply
        pandas_code = None

    # ── real before/after preview ──
    # Simulate on the FULL frame (capped for huge data) so row-level operations
    # (filters, dedups, sorts) preview with their true effect, then show the
    # first rows of each side. The shape delta tells the rest of the story.
    sim, approximate = _preview_frame(df)
    preview_cols = list(df.columns)[:12]   # keep preview readable
    try:
        after_full = _apply_proposal_to(sim, proposal)
        after = after_full.head(2)
        after_shape = [int(after_full.shape[0]), int(after_full.shape[1])]
        preview_error = None
    except Exception as e:  # noqa: BLE001
        after = None
        after_shape = None
        preview_error = str(e)

    expression_code = None
    if preview_error is None:
        try:
            candidate = to_expression_code(proposal, df)
            if candidate:
                # Only offer a handoff if it matches the proposal, including
                # casts, missing values, and changed columns on the preview frame.
                equivalent = _apply_proposal_to(sim, {
                    "kind": "expression", "expression": candidate,
                    "target_column": proposal.get("target_column"),
                })
                pd.testing.assert_frame_equal(equivalent, after_full)
                expression_code = candidate
        except Exception:
            pass

    # union of columns to show (so new/renamed columns appear)
    after_cols = (list(after.columns)[:12] if after is not None else [])
    show_cols = list(dict.fromkeys(preview_cols + after_cols))

    return {
        "ok": True,
        "kind": "proposal",
        "confirm": confirm or "Here is the change I will make.",
        "note": note,
        "code": code_str,
        "code_pandas": pandas_code,
        "code_expression": expression_code,
        "proposal": proposal,                         # echo back for the apply step
        "preview": {
            "before": _rows_to_records(sim.head(2), show_cols),
            "after": (_rows_to_records(after, show_cols) if after is not None else None),
            "columns": show_cols,
            "before_shape": [int(sim.shape[0]), int(sim.shape[1])],
            "after_shape": after_shape,
            "approximate": approximate,
            "error": preview_error,
        },
    }
