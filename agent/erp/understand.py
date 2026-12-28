"""Lists with a count or an order ("the last 5 sales invoices", "3 biggest purchase orders for Acme"): the model reads the request, code fetches the rows.

Keyword routing drops the details that make such a request specific. Here the model only says what was asked for, as JSON; the values are checked and
the site's `list_documents` reads the records, so no figure is ever written by the model. None for anything unsure: the normal routing takes over.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from .render import render

Call = Callable[[str, dict], tuple[bool, str]]

ORDERS = ("newest", "oldest", "largest", "smallest")
_WANTS = re.compile(r"\b(last|latest|recent|newest|oldest|earliest|first|top|biggest|largest|highest|smallest|lowest)\b", re.I)
_NOT_A_LIST = re.compile(
    r"\b(create|make|raise|add|update|change|edit|delete|remove|submit|cancel|approve|send|report|summary|analy[sz]e|analysis|compare|trend|why|forecast|plan|"
    r"total|how much|how many|best|worst|selling|unpaid|outstanding|overdue|pending|open|due|owing|by (?:sales|revenue|quantity|customer|item|month)|(?:last|first|latest) (?:\d+ )?(?:day|week|month|quarter|year)s?)\b", re.I)

_ORDER_WORDS = (("newest", r"last|latest|recent|newest"), ("oldest", r"oldest|earliest|first"), ("largest", r"top|biggest|largest|highest"), ("smallest", r"smallest|lowest"))
_COUNT = re.compile(r"\b(?:last|latest|recent|newest|oldest|earliest|first|top|biggest|largest|highest|smallest|lowest)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:most\s+)?(?:last|latest|recent|newest|oldest|earliest|biggest|largest|highest|smallest|lowest)\b", re.I)


def _said(task: str) -> dict:
    """The count and order the words themselves state: read in code, which does not get them wrong. Amount words win over time words."""
    out: dict = {}
    for order, words in _ORDER_WORDS:
        if re.search(r"\b(?:" + words + r")\b", task, re.I):
            out["order"] = order
    found = _COUNT.search(task)
    if found:
        out["limit"] = min(max(int(found.group(1) or found.group(2)), 1), 50)
    return out


PROMPT = """You read one request made to an ERP system and say which records it asks to see. Reply with one JSON object and nothing else.
Keys:
"list": true only if the request asks to see individual records. false for totals, rankings of customers or items, explanations or changes.
"doctype": the ERPNext DocType, singular, for example "Sales Invoice", "Purchase Order", "Customer", "Payment Entry".
"limit": how many records were asked for, or null.
"order": "newest", "oldest", "largest" (by amount) or "smallest".
"filters": exact field values the request names, as "Label: value, Label: value" (for example "Company: Acme Ltd", "Status: Paid"), or "".
"other": true if the request has any condition that "filters" cannot express (a date range, "more than", "unpaid")."""


def looks_like_ranked_list(task: str) -> bool:
    return len(task) <= 200 and bool(_WANTS.search(task)) and not _NOT_A_LIST.search(task)


def read_intent(task: str, turn, companies: list[str] | None = None) -> dict | None:
    """What the model says was asked, checked; None when it is not a plain list."""
    system = PROMPT + ("\nThe companies of this ERP (our own, never customers or suppliers): " + "; ".join(companies) + '. Naming one is a "Company" filter.' if companies else "")
    got = turn([{"role": "system", "content": system}, {"role": "user", "content": task}], [], None)
    if got.status != 200:
        return None
    found = re.search(r"\{.*\}", got.content or "", re.S)
    try:
        d = json.loads(found.group(0)) if found else None
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("list") is not True or d.get("other") is True:
        return None
    doctype = d.get("doctype")
    if not isinstance(doctype, str) or not doctype.strip():
        return None
    args: dict = {"doctype": doctype.strip(), "order": d.get("order") if d.get("order") in ORDERS else "newest"}
    limit = d.get("limit")
    if isinstance(limit, int) and not isinstance(limit, bool):
        args["limit"] = min(max(limit, 1), 50)
    if isinstance(d.get("filters"), str) and d["filters"].strip():
        args["filters"] = d["filters"].strip()
    return {**args, **_said(task)}


def _companies(call: Call) -> list[str]:
    ok, text = call("accounts__list_companies", {})
    try:
        return [c["name"] for c in json.loads(text)][:40] if ok else []
    except (TypeError, ValueError, KeyError):
        return []


def ranked_list(task: str, turn, call: Call) -> str | None:
    """The reply for a list with a count or an order, else None."""
    if not looks_like_ranked_list(task):
        return None
    args = read_intent(task, turn, _companies(call))
    if args is None:
        return None
    ok, text = call("schema__list_documents", args)
    if not ok:
        return None
    try:
        data = json.loads(text)
        # an old site ignores "order", and a filter it did not recognise would widen the answer: both go back to the normal routing
        if data.get("order") != args["order"] or data.get("not_recognised"):
            return None
        return render("schema__list_documents", text)
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
