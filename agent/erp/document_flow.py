"""Create any record from the chat, in code.

"Create a Lead: First Name Ada" (and the replies to its questions) go straight to the site's `create_document` function
(erpai.erp_tools.document), which maps the words to the DocType's fields from the schema. The answer is worded here
(agent/erp/render.py), so no model is involved. What has its own tool (customers, suppliers, items, orders, payments, invoices) is left to it.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from .render import render

Call = Callable[[str, dict], tuple[bool, str]]

_VERB = re.compile(r"^\W*(?:please\s+|kindly\s+)?(?:(?:can|could|would) you\s+)?(?:help me\s+)?(?:to\s+)?(create|add|make|register|record|raise|open|new)\b", re.I)
_HAS_ITS_OWN_TOOL = re.compile(
    r"^\W*(?:please\s+|kindly\s+)?(?:(?:can|could|would) you\s+)?(?:help me\s+)?(?:to\s+)?(?:create|add|make|register|record|raise|open|new)\s+(?:an?\s+|the\s+|new\s+|another\s+)*"
    r"(customer|supplier|item|product|sales order|purchase order|payment|invoice|bill|credit note|report|chart|graph|summary|statement)\b", re.I)
ADVISORY = re.compile(r"\b(?:marketing|business|sales|growth|operations?|operational|strateg\w*|action|expansion|cost|financial|project|go[- ]to[- ]market)\s+(?:plan|strategy)\b|\bstrateg(?:y|ies|ic)\b|\broadmap\b|\bplan for\b", re.I)
_NOT_A_RECORD = re.compile(r"\b(?:report|chart|graph|summary|forecast|list of|breakdown)\b", re.I)
SEPARATOR = "\n\nDetails you asked for:\n"


def is_create_request(task: str) -> bool:
    """A sentence that asks for a new record and is not about something with its own tool."""
    first = (task or "").split(SEPARATOR)[0].strip()
    if not first or len(first) > 700 or not _VERB.search(first) or _HAS_ITS_OWN_TOOL.search(first) or ADVISORY.search(first):
        return False  # "make a marketing plan" is advice for the model, not a "Plan" record
    return not _NOT_A_RECORD.search(first.split(":")[0])


def values_text(task: str) -> str:
    """The request and the replies to its questions as one text for create_document."""
    return task.replace(SEPARATOR, "\n").strip()


def create_document(task: str, call: Call) -> tuple[str, str] | None:
    """(agent id, the reply) for a create request, or None when this is not one (or the DocType cannot be told: the agents answer as before)."""
    if not is_create_request(task):
        return None
    ok, text = call("schema__create_document", {"values": values_text(task)})
    if not ok:
        if re.search(r"which kind of document|there is no doctype", text, re.I):
            return None  # not a record the site knows: the agents answer as before
        reply = f"I could not create that: {text.strip()[:400]}"
        if text.lstrip().startswith("The ERP refused"):  # the site's own checks: a corrected answer is welcome
            reply += "\n\nSend the missing or corrected details, like `Label: value`, and I will try again."
        return "schema", reply
    try:
        shown = render("schema__create_document", text)
    except (TypeError, ValueError, KeyError):
        shown = None
    if not shown:
        return None
    try:
        d = json.loads(text)
    except ValueError:
        d = {}
    if isinstance(d, dict) and d.get("ignored_fields"):
        shown += "\n\nNot recognised as fields and left out: " + ", ".join(str(x) for x in d["ignored_fields"][:6]) + "."
    return "schema", shown
