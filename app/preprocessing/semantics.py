"""
Column semantics enricher.

Takes the statistical profile of a column and enriches it with:
  - expanded_name: human-readable name (DOB -> date of birth)
  - refined_type: semantic type corrected using the NAME, not just statistics
    (this fixes "Votes" being mis-detected as an identifier)
  - is_ordinal + ordinal_order: whether a category is ordered, and its order
  - semantics_source: where the enrichment came from (dictionary / llm / heuristic)

Three layers, in order of preference:
  1. Dictionary (offline, instant) for name expansion.
  2. Name-based heuristics to correct obvious statistical misfires.
  3. LLM (optional) for ambiguous names and ordinal detection.

If the LLM is disabled, layers 1-2 still provide strong results.
"""

from __future__ import annotations

import re

import pandas as pd

from app.core.config import settings
from app.core.logging import get_logger
from app.preprocessing.abbreviations import expand_name
from app.preprocessing.type_inference import SemanticType
from app.services.llm_client import llm

log = get_logger(__name__)


# Column-name keywords that strongly imply a MEASUREMENT (not an ID), used to
# correct the statistical heuristic that flags high-uniqueness numerics as IDs.
_MEASUREMENT_KEYWORDS = {
    "votes", "vote", "count", "amount", "amt", "price", "cost", "total",
    "revenue", "salary", "wage", "score", "rating", "balance", "qty",
    "quantity", "value", "sum", "avg", "average", "duration", "age",
    "weight", "height", "distance", "rate", "percent", "percentage",
}

# Keywords that imply an IDENTIFIER even if statistics are ambiguous.
_ID_KEYWORDS = {"id", "uid", "uuid", "guid", "key", "code", "ref", "number", "no"}


def _name_tokens(name: str) -> set[str]:
    return set(re.split(r"[\s_\-\.]+", name.strip().lower()))


def _heuristic_refine_type(name: str, stat_type: str) -> tuple[str, str | None]:
    """
    Correct the statistical type using the column name.
    Returns (refined_type, reason_if_changed).
    """
    tokens = _name_tokens(name)

    # If statistics said IDENTIFIER but the name screams measurement, fix it.
    if stat_type == SemanticType.IDENTIFIER.value and tokens & _MEASUREMENT_KEYWORDS:
        return (
            SemanticType.NUMERIC_CONTINUOUS.value,
            f"Name contains measurement keyword {sorted(tokens & _MEASUREMENT_KEYWORDS)}; "
            "reclassified from identifier to a measurement.",
        )

    # If a numeric column's name ends in 'id'/'code' etc., it's likely an ID.
    if stat_type in (
        SemanticType.NUMERIC_CONTINUOUS.value,
        SemanticType.NUMERIC_DISCRETE.value,
    ) and (tokens & _ID_KEYWORDS):
        return (
            SemanticType.IDENTIFIER.value,
            f"Name contains identifier keyword {sorted(tokens & _ID_KEYWORDS)}; "
            "reclassified to identifier.",
        )

    return stat_type, None


def _sample_values(series: pd.Series, k: int) -> list[str]:
    vals = series.dropna().astype(str).unique()[:k]
    return [str(v) for v in vals]


def enrich_column(series: pd.Series, profiled: dict) -> dict:
    """
    Enrich one column's profile dict (from profiler.profile_column) with
    semantics. Does NOT call the LLM here — that is batched separately for
    efficiency (see enrich_columns_with_llm). This function does the offline
    dictionary + heuristic layers.
    """
    name = profiled["name"]
    stat_type = profiled["semantic_type"]

    # Layer 1: dictionary name expansion.
    exp = expand_name(name)
    if exp:
        profiled["expanded_name"] = exp["expanded_name"]
        profiled["name_confidence"] = exp["confidence"]
        profiled["semantics_source"] = exp["source"]
    else:
        profiled["expanded_name"] = name
        profiled["name_confidence"] = 0.5
        profiled["semantics_source"] = "none"

    # Layer 2: name-based type correction.
    refined, reason = _heuristic_refine_type(name, stat_type)
    profiled["refined_type"] = refined
    if reason:
        profiled["type_refined_reason"] = reason
        profiled["semantics_source"] = "heuristic"

    # Ordinal fields default to unknown; LLM may fill these later.
    profiled.setdefault("is_ordinal", None)
    profiled.setdefault("ordinal_order", None)

    return profiled


def _build_llm_prompt(columns_for_llm: list[dict]) -> tuple[str, str]:
    system = (
        "You are a data semantics expert. For each column you receive a name, "
        "its detected statistical type, and sample values. Return a JSON array "
        "where each element has: "
        '{"name": <original name>, "expanded_name": <plain-English name>, '
        '"refined_type": <one of: numeric_continuous, numeric_discrete, '
        "categorical_nominal, categorical_ordinal, boolean, datetime, identifier, "
        "free_text, email, phone, currency, percentage>, "
        '"is_ordinal": <true|false>, '
        '"ordinal_order": <ordered list of category values lowest-to-highest, or null>}. '
        "Only mark is_ordinal true when values have a natural order (e.g. "
        "low<medium<high, cold<warm<hot). Return ONLY the JSON array, no prose."
    )
    lines = []
    for c in columns_for_llm:
        lines.append(
            f"- name: {c['name']!r}, stat_type: {c['stat_type']}, "
            f"samples: {c['samples']}"
        )
    user = "Columns:\n" + "\n".join(lines)
    return system, user


def enrich_columns_with_llm(df: pd.DataFrame, columns: list[dict]) -> list[dict]:
    """
    Optional LLM batch enrichment for ALL columns in ONE call.

    If the LLM is disabled, returns columns unchanged (dictionary + heuristic
    results from enrich_column already applied). This is the efficiency pattern
    from the blueprint: one LLM call per dataset, not one per column.
    """
    if not llm.is_enabled():
        return columns

    # Build the compact payload: name + stat type + sample values.
    payload = []
    by_name = {c["name"]: c for c in columns}
    for c in columns:
        series = df[c["name"]]
        payload.append({
            "name": c["name"],
            "stat_type": c["semantic_type"],
            "samples": _sample_values(series, settings.LLM_MAX_SAMPLE_VALUES),
        })

    system, user = _build_llm_prompt(payload)
    result = llm.complete_json(system, user, max_tokens=3000)

    if not isinstance(result, list):
        log.warning("LLM enrichment returned non-list; keeping offline results.")
        return columns

    # Merge LLM results back by column name.
    for item in result:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        col = by_name.get(name)
        if col is None:
            continue
        if item.get("expanded_name"):
            col["expanded_name"] = item["expanded_name"]
        if item.get("refined_type"):
            col["refined_type"] = item["refined_type"]
        col["is_ordinal"] = item.get("is_ordinal")
        col["ordinal_order"] = item.get("ordinal_order")
        col["semantics_source"] = "llm"

    log.info(f"LLM enriched {len(result)} columns in 1 call.")
    return columns
