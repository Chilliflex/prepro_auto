"""
Column-name abbreviation dictionary.

This is the offline, zero-cost first layer of column semantics. It expands
common abbreviated column names WITHOUT any LLM call. In the Architect
Blueprint this dictionary covers ~85% of real-world column names.

The full production dictionary has 10,000+ entries. This is a strong starter
set covering the most common business/data-science abbreviations. Add to it
freely — entries are just (abbreviation -> expanded name).

Matching is case-insensitive and ignores separators, so "emp_id", "EmpID",
"emp id", and "emp-id" all match the same key.
"""

from __future__ import annotations

import re

# ── The dictionary ─────────────────────────────────────────
# Keys are normalised (lowercase, no separators). Values are human names.
_RAW_DICT: dict[str, str] = {
    # identity / people
    "id": "identifier",
    "uid": "unique identifier",
    "guid": "globally unique identifier",
    "uuid": "universally unique identifier",
    "empid": "employee identifier",
    "custid": "customer identifier",
    "userid": "user identifier",
    "dob": "date of birth",
    "fname": "first name",
    "lname": "last name",
    "mname": "middle name",
    "fullname": "full name",
    "ssn": "social security number",
    "gender": "gender",
    "sex": "sex",
    "age": "age",

    # contact
    "addr": "address",
    "addr1": "address line 1",
    "addr2": "address line 2",
    "ph": "phone",
    "tel": "telephone",
    "mob": "mobile",
    "email": "email",
    "zip": "zip code",
    "pin": "postal index number",
    "pincode": "postal index number",
    "city": "city",
    "st": "state",
    "ctry": "country",
    "country": "country",
    "lat": "latitude",
    "lon": "longitude",
    "lng": "longitude",
    "long": "longitude",

    # quantities / money
    "amt": "amount",
    "qty": "quantity",
    "qnty": "quantity",
    "price": "price",
    "cost": "cost",
    "tot": "total",
    "total": "total",
    "subtot": "subtotal",
    "bal": "balance",
    "rev": "revenue",
    "sal": "salary",
    "wage": "wage",
    "disc": "discount",
    "tax": "tax",
    "vat": "value added tax",
    "curr": "currency",
    "avg": "average",
    "min": "minimum",
    "max": "maximum",
    "sum": "sum",
    "cnt": "count",
    "num": "number",
    "no": "number",
    "pct": "percentage",
    "perc": "percentage",
    "ratio": "ratio",
    "rate": "rate",
    "score": "score",
    "rank": "rank",
    "votes": "votes",
    "rating": "rating",

    # time
    "dt": "date",
    "date": "date",
    "ts": "timestamp",
    "time": "time",
    "yr": "year",
    "mo": "month",
    "mon": "month",
    "wk": "week",
    "day": "day",
    "hr": "hour",
    "createdat": "created at",
    "updatedat": "updated at",
    "startdt": "start date",
    "enddt": "end date",
    "duration": "duration",
    "tenure": "tenure",

    # status / flags
    "stat": "status",
    "status": "status",
    "flag": "flag",
    "active": "active",
    "isactive": "is active",
    "isdeleted": "is deleted",
    "type": "type",
    "cat": "category",
    "categ": "category",
    "category": "category",
    "grp": "group",
    "lvl": "level",
    "desc": "description",
    "descr": "description",
    "comment": "comment",
    "note": "note",
    "label": "label",

    # web / product / commerce
    "url": "uniform resource locator",
    "sku": "stock keeping unit",
    "prod": "product",
    "ord": "order",
    "qtyord": "quantity ordered",
    "inv": "invoice",
    "ship": "shipping",
    "deliv": "delivery",
    "ctr": "click through rate",
    "cvr": "conversion rate",
    "imp": "impressions",
    "clk": "clicks",
}


def _normalise(name: str) -> str:
    """Lowercase and strip separators/spaces for dictionary lookup."""
    return re.sub(r"[\s_\-\.]+", "", name.strip().lower())


# Pre-normalise dictionary keys once at import time.
_NORM_DICT: dict[str, str] = {_normalise(k): v for k, v in _RAW_DICT.items()}


def expand_name(column_name: str) -> dict | None:
    """
    Try to expand a column name using the dictionary.

    Returns a dict {expanded_name, confidence, source} if matched, else None.

    Matching strategy:
      1. Exact normalised match (highest confidence).
      2. Token match: split on separators and expand each known token, e.g.
         "emp_id" -> "employee identifier identifier"? We avoid that and only
         expand when the WHOLE normalised name matches a key, OR when a single
         token of a two-token name matches (e.g. "order_amt" -> "order amount").
    """
    norm = _normalise(column_name)
    if not norm:
        return None

    # 1. Whole-name exact match.
    if norm in _NORM_DICT:
        return {
            "expanded_name": _NORM_DICT[norm],
            "confidence": 0.97,
            "source": "dictionary_exact",
        }

    # 2. Token-wise expansion for separated names like "order_amt", "cust_id".
    tokens = re.split(r"[\s_\-\.]+", column_name.strip().lower())
    if len(tokens) >= 2:
        expanded_tokens = []
        matched_any = False
        for tok in tokens:
            ntok = _normalise(tok)
            if ntok in _NORM_DICT:
                expanded_tokens.append(_NORM_DICT[ntok])
                matched_any = True
            else:
                expanded_tokens.append(tok)
        if matched_any:
            # Expanding 2 of 2 tokens is a stronger reading of the name than
            # expanding 1 of 5, so say so instead of reporting one flat number.
            matched = sum(1 for t in tokens if _normalise(t) in _NORM_DICT)
            share = matched / len(tokens)
            return {
                "expanded_name": " ".join(expanded_tokens),
                "confidence": round(0.70 + 0.24 * share, 2),
                "source": "dictionary_tokens",
            }

    return None
