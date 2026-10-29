"""Plain-English narration of the leaderboard (opt-in).

The LLM EXPLAINS the result the numbers already produced; it never picks the
model — cross-validation does that in trainer.py. We send only model names,
metric names and aggregate scores (no rows, no cell values), so there is nothing
to PII-mask.

This wires to the product's real LLM client (`app.services.llm_client.llm`),
which is JSON-only via `complete_json(system, user)`. We ask for
`{"summary": "..."}` and read it back. If the client is disabled or unavailable,
narration degrades to a deterministic template and the run still succeeds.
"""
from __future__ import annotations

from .types import TrainReport


def narrate(report: TrainReport) -> str:
    return _call_llm(_facts(report)) or _template(report)


def _facts(report: TrainReport) -> str:
    lines = [
        f"Problem: {report.problem_type.value}",
        f"Ranking metric: {report.primary_metric} (chosen for the stated goal)",
        f"Rows: {report.n_rows}, features: {report.n_features}",
        f"Leakage guarantee: {report.leakage.guarantee.value}",
        "Leaderboard (cross-validated on the training split):",
    ]
    for m in report.leaderboard:
        if not m.ok:
            lines.append(f"  - {m.display_name}: failed ({m.failed})")
            continue
        cv = m.cv.get(report.primary_metric)
        cv_s = f"{cv.mean:.4f}±{cv.std:.4f}" if cv else "n/a"
        hold = (f"test={m.holdout}" if m.holdout
                else "test=(not evaluated — only the champion reads the test set)")
        lines.append(f"  - {m.display_name}: cv {report.primary_metric}={cv_s}; {hold}")
    lines.append(f"Champion: {report.best.display_name} "
                 f"({'user-selected' if report.selected_by == 'user' else 'CV winner'})")
    return "\n".join(lines)


def _call_llm(facts: str) -> str | None:
    """Use the product's LLM client. Returns None on any failure/disabled."""
    try:
        from app.services.llm_client import llm
    except Exception:
        return None
    if not getattr(llm, "is_enabled", lambda: False)():
        return None
    system = (
        "You explain an automated model-selection result to a practitioner and "
        "reply with STRICT JSON only: an object {\"summary\": \"...\"} and nothing else. "
        "Do NOT change the ranking or recommend a different model — the numbers are fixed."
    )
    user = (
        "In 4-6 sentences inside the summary: say which model won and by how much on the "
        "ranking metric, whether the held-out score agrees, whether the gap over the baseline "
        "justifies the extra complexity, and one caveat tied to the leakage guarantee.\n\n"
        f"{facts}"
    )
    try:
        out = llm.complete_json(system, user, max_tokens=400)
    except Exception:
        return None
    if isinstance(out, dict) and isinstance(out.get("summary"), str):
        return out["summary"].strip()
    return None


def _template(report: TrainReport) -> str:
    best = report.best
    cv = best.cv.get(report.primary_metric)
    base = next((m for m in report.leaderboard if m.ok and m.model_id in ("logistic", "linear")), None)
    delta = ""
    if base and base.model_id != best.model_id and cv and report.primary_metric in base.cv:
        d = cv.mean - base.cv[report.primary_metric].mean
        delta = f" That is {d:+.4f} versus the {base.display_name} baseline on {report.primary_metric}."
    elif base and base.model_id == best.model_id:
        delta = " The interpretable baseline was not beaten by the more complex models — prefer it."
    guard = ("Metrics are leakage-free and match serve-time behaviour."
             if report.leakage.guarantee.value == "strict"
             else "Note: input was treated as already-clean, so metrics may be optimistic.")
    cvtxt = f"{cv.mean:.4f}" if cv else "n/a"
    return (f"{best.display_name} ranked highest on {report.primary_metric} "
            f"({cvtxt} in cross-validation).{delta} {guard}")
