"""
Privacy / PII redaction for the optional AI layer.

The preprocessing engine is 100% local. The OPTIONAL AI features, however, send
a small sample of data (column names, dtypes, and a few example values) to the
LLM provider you configure. This module makes that egress honest and safe:

  * mask_value / mask_sample   — redact values that look like PII (emails, phone
    numbers, long IDs, credit-card-like numbers, names in PII-named columns)
    before they leave the machine.
  * looks_like_pii_column      — heuristic on the column NAME (email, ssn, phone,
    name, address, dob, …) to decide whether to mask its sample values.

Controlled by two settings:
  LLM_MASK_PII   (default True)  — redact PII-looking sample values.
  LLM_SEND_VALUES(default True)  — if False, send no raw values at all.

Nothing here is a substitute for a provider's data-processing agreement; it is a
best-effort guard so that "AI on" never silently ships obvious PII to a third
party. For zero egress, run a local provider (e.g. Ollama) or disable AI.
"""

from __future__ import annotations

import re

# ── value-level patterns ───────────────────────────────────
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d \-().]{7,}\d)(?!\d)")
_LONG_NUM_RE = re.compile(r"(?<!\d)\d{9,}(?!\d)")          # IDs, account/card-like
_CC_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")     # card-like sequences

# ── column-name heuristics ─────────────────────────────────
_PII_NAME_HINTS = (
    "email", "e-mail", "mail",
    "phone", "mobile", "contact", "tel",
    "ssn", "social", "aadhaar", "aadhar", "pan", "passport", "license", "licence",
    "name", "firstname", "lastname", "surname", "fullname",
    "address", "addr", "street", "city", "zip", "postal", "pincode",
    "dob", "birth", "gender", "race", "ethnicity",
    "account", "iban", "card", "cvv", "credit",
    "ip", "user", "username", "userid", "customerid", "patient",
)


def looks_like_pii_column(column_name: str) -> bool:
    name = (column_name or "").lower().replace("_", "").replace(" ", "")
    return any(h.replace("_", "").replace(" ", "") in name for h in _PII_NAME_HINTS)


def mask_value(value: str) -> str:
    """Redact obvious PII inside a single string value."""
    if value is None:
        return value
    s = str(value)
    s = _EMAIL_RE.sub("«email»", s)
    s = _CC_RE.sub("«card»", s)
    s = _LONG_NUM_RE.sub("«id»", s)
    s = _PHONE_RE.sub("«phone»", s)
    return s


def mask_column_sample(column_name: str, values: list[str]) -> list[str]:
    """
    Mask a column's sample values for safe transmission to an LLM.

    If the COLUMN NAME signals PII, every sample value is fully redacted to a
    type placeholder. Otherwise, only value-level PII patterns are scrubbed.
    """
    if looks_like_pii_column(column_name):
        return ["«redacted»" for _ in values]
    return [mask_value(v) for v in values]
