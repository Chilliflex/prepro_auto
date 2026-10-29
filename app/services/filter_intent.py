"""Resolve a small, explicit subset of row rules before trusting an AI plan.

This is deliberately limited to numeric column comparisons with a fixed offset.
It does not guess arbitrary natural-language predicates.
"""

import re
from decimal import Decimal

import pandas as pd


def numeric_row_rule(prompt: str, frame: pd.DataFrame) -> dict | None:
    if not re.search(r"\b(remove|drop|delete)\b.*\brows?\b", prompt, re.I):
        return None
    # A combined request needs the full planner; do not discard other edits.
    if re.search(r"\b(also|cast|convert|rename|fill|sort|encode|extract|drop columns?|remove columns?)\b", prompt, re.I):
        return None
    columns = {str(c).casefold(): c for c in frame.columns}
    names = "|".join(re.escape(c) for c in sorted(columns, key=len, reverse=True))
    if not names:
        return None
    number = r"[-+]?\d+(?:\.\d+)?"
    example_start = re.search(r"\b(?:for\s+(?:ex(?:ample)?\.?|eg)|e\.g\.)\b", prompt, re.I)
    rule = None
    if example_start:
        examples = re.findall(
            rf"\b({names})\s*(?:is|=)\s*({number})\s*[,;]?\s*(?:then\s+)?"
            rf"({names})\s*(?:value\s+)?(?:cannot|can\s+not|should\s+not|must\s+not)\s*"
            rf"(?:be\s+)?(?:more|greater)\s+than\s*({number})",
            prompt[example_start.start():], re.I,
        )
        if examples:
            rules = {(subject.casefold(), reference.casefold(), Decimal(cap) - Decimal(base))
                     for reference, base, subject, cap in examples}
            if len(rules) != 1:
                return {"kind": "none", "confirm": "Your examples imply different limits. Please give the exact keep or remove rule."}
            subject, reference, offset = rules.pop()
            prefix = prompt[:example_start.start()]
            # One example alone cannot establish a general offset rule. The
            # request must already relate both columns arithmetically.
            if not (re.search(rf"\b{re.escape(subject)}\b", prefix, re.I)
                    and re.search(rf"\b{re.escape(reference)}\b", prefix, re.I)
                    and re.search(rf"(?:\+|-|\bplus\b|\bminus\b)\s*{number}", prefix, re.I)):
                return None
            rule = (subject, reference, offset)
    if rule is None:
        match = re.fullmatch(
            rf"\b(?:remove|drop|delete)\s+(?:the\s+|entire\s+)*rows?\s+where\s+"
            rf"(?:the\s+value\s+of\s+)?({names})\s*(?:is\s+)?"
            rf"(?:greater|more)\s+than\s+(?:the\s+value\s+of\s+)?({names})"
            rf"\s*(?:\+|plus)\s*({number})\s*[.!]?\s*$", prompt, re.I,
        )
        if match:
            subject, reference, offset = match.groups()
            rule = (subject.casefold(), reference.casefold(), Decimal(offset))
    if rule is None:
        return None
    subject, reference, offset = rule
    left, right = columns[subject], columns[reference]
    if left == right or not all(pd.api.types.is_numeric_dtype(frame[c]) for c in (left, right)):
        return None
    # Keep the established drop-filter behaviour for unknown values. A simple
    # <= filter would drop those too, so leave that case to the full planner.
    if frame[[left, right]].isna().any().any():
        return None
    offset_text = format(abs(offset).normalize(), "f")
    rhs = f"df[{right!r}]" + (f" {'+' if offset >= 0 else '-'} {offset_text}" if offset else "")
    return {
        "kind": "expression", "expression": f"df[df[{left!r}] <= {rhs}]",
        "target_column": None,
        "confirm": f"Remove rows where {left} is greater than {right} {'+' if offset >= 0 else '-'} {offset_text}; keep equality at the limit.",
        "note": "The numeric example defines the allowed limit." if example_start else "",
    }
