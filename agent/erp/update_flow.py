"""Change records from the chat, in code: the counterpart of document_flow (create).

"Update the invoice to 2 quantity" goes straight to the site's `update_invoice` for the invoice just made in the chat (its number is in the conversation);
"update the lead Ada Obi: Status: Open" goes to `update_document`. Like creating, it asks for everything that is missing in ONE message (which invoice,
which item, what to change) and picks the request up again from the reply ("Item: DESKTOP CABLE, Quantity: 2"). The answers are worded in agent/erp/render.py.
"""
from __future__ import annotations

import re
from typing import Callable

Call = Callable[[str, dict], tuple[bool, str]]
SEPARATOR = "\n\nDetails you asked for:\n"

_LEAD = r"^\W*(?:please\s+|kindly\s+)?(?:(?:can|could|would) you\s+)?(?:help me\s+)?(?:to\s+)?"
_VERB = re.compile(_LEAD + r"(?:update|change|edit|modify|set|make|correct|amend|adjust|fix)\b", re.I)
_GENERIC = re.compile(_LEAD + r"(?:update|change|edit|modify)\s+(?:me\s+|all\s+|my\s+|the\s+|a\s+|an\s+)*(?P<rest>.+)$", re.I | re.S)
_INVOICE_WORD = re.compile(r"\b(?:invoice|bill)\b|ACC-[SP]INV", re.I)
_NOT_AN_EDIT = re.compile(r"\b(?:report|list|show|how many|summary|chart|graph)\b", re.I)
_INVOICE_NAME = re.compile(r"\bACC-[SP]INV-\d{4}-\d+\b", re.I)
_NUM = r"\d+(?:\.\d+)?"
_QTY = re.compile(
    rf"\b(?:qty|quantity)\b[^\d\n]{{0,60}}?(?:\bto\b|=|:)\s*(?P<c>{_NUM})\b"
    rf"|\b(?:qty|quantity|units?|pieces|pcs)\b\W{{0,3}}(?:to|=|:|of|as|at)?\s*(?P<a>{_NUM})\b"
    rf"|\b(?P<b>{_NUM})\s*(?:qty|quantity|units?|pieces|pcs)\b", re.I)
_RATE = re.compile(
    rf"\b(?:rate|price)\b[^\d\n]{{0,60}}?(?:\bto\b|=|\bat\b|@)\s*(?P<c>{_NUM})\b"
    rf"|\b(?:rate|price)\b\W{{0,3}}(?:to|=|:|of|as|at)?\s*(?P<a>{_NUM})\b"
    rf"|(?:\bat\b|@)\s*(?P<b>{_NUM})\s*(?:each|per)?\b", re.I)
_ITEM = re.compile(r"\b(?:for|of|on)\s+(?:the\s+)?(?:item\s+)?(?P<item>[A-Za-z][\w .&'/-]{1,60}?)\s+(?:to|=|at|@|:)\s*\d", re.I)
_LABELLED = re.compile(r"^\s*(?P<label>[A-Za-z][A-Za-z ]{1,30}?)\s*[:=]\s*(?P<value>.+?)\s*$")
_OWN_TOOL = re.compile(
    r"\b(customers?|suppliers?|items?|products?|stock|inventory|warehouses?|payments?|orders?|reports?|charts?|graphs?|balances?|ledger|"
    r"sales|purchases?|expenses?|trial|statements?|cash|bank|compan(?:y|ies)|doctypes?|fields?)\b", re.I)
_NO_DOCTYPE = re.compile(r"There is no DocType called|Which kind of record|child table or a settings page", re.I)


def values_text(task: str) -> str:
    return task.replace(SEPARATOR, "\n").strip()


def is_update_request(task: str) -> bool:
    """A sentence that asks to change an invoice's lines, or a record named with its new values; not a report."""
    first = (task or "").split(SEPARATOR)[0].strip()
    if not first or len(first) > 700 or not _VERB.search(first) or _NOT_AN_EDIT.search(first.split(":")[0]):
        return False
    if _INVOICE_WORD.search(first):
        return bool(_QTY.search(first) or _RATE.search(first) or ":" in first)
    return bool(_GENERIC.match(first)) and ":" in first and not _OWN_TOOL.search(first.split(":")[0])


def edits_lines(text: str) -> bool:
    """An edit verb with a quantity or rate in it (what a bare "update to 2 quantity" looks like)."""
    return bool(_VERB.match(text or "") and (_QTY.search(text) or _RATE.search(text)))


def _bare_edit(first: str, recent: str) -> bool:
    """"update to 2 quantity", "make it 5 units", "change the rate to 90": no record is named, but an invoice was just made or shown in the chat."""
    return bool(first and len(first) <= 200 and _VERB.search(first) and (_QTY.search(first) or _RATE.search(first)) and not _NOT_AN_EDIT.search(first)
                and not _OWN_TOOL.search(_QTY.sub("", _RATE.sub("", first))) and _INVOICE_NAME.findall(recent))


def _num(m: re.Match) -> float:
    return float(m.groupdict().get("a") or m.groupdict().get("b") or m.groupdict().get("c"))


def _invoice(text: str, recent: str, call: Call) -> tuple[bool, str] | None:
    first, *rest = values_text(text).split("\n")
    labelled: dict[str, str] = {}
    other: list[str] = []
    for line in rest + ([first] if _LABELLED.match(first) and not _VERB.search(first) else []):
        m = _LABELLED.match(line)
        if not m:
            continue
        key = m["label"].strip().lower()
        if key in ("invoice", "bill", "invoice number", "invoice no"):
            labelled["invoice"] = m["value"]
        elif key in ("item", "item name", "product"):
            labelled["item"] = m["value"]
        elif key in ("quantity", "qty"):
            labelled["quantity"] = m["value"]
        elif key in ("rate", "price"):
            labelled["rate"] = m["value"]
        else:
            other.append(f"{m['label'].strip()}: {m['value']}")
    # a later reply wins over the first sentence
    args: dict = {}
    for source in (first, " ".join(rest)):
        if (m := _QTY.search(source)) and "quantity" not in labelled:
            args["quantity"] = _num(m)
        if (m := _RATE.search(source)) and "rate" not in labelled:
            args["rate"] = _num(m)
        if (m := _ITEM.search(source)) and not re.fullmatch(r"(?:the\s+)?(?:invoice|bill)", m["item"].strip(), re.I):
            args.setdefault("item", m["item"].strip())
    for key in ("quantity", "rate"):
        if key in labelled:
            try:
                args[key] = float(labelled[key].replace(",", ""))
            except ValueError:
                args[key] = labelled[key]
    if "item" in labelled:
        args["item"] = labelled["item"]
    named = _INVOICE_NAME.findall(labelled.get("invoice", "")) or _INVOICE_NAME.findall(values_text(text)) or _INVOICE_NAME.findall(recent)
    if named:
        args["invoice"] = (named[0] if _INVOICE_NAME.findall(values_text(text)) or labelled.get("invoice") else named[-1]).upper()
    elif recent == "" and not labelled.get("invoice"):
        return None  # nothing says which invoice: the agents answer as before
    if other:
        args["values"] = ", ".join(other)
    return call("accounts__update_invoice", args)


def update_record(task: str, recent: str, call: Call) -> tuple[bool, str, str] | None:
    """(ok, the tool's text, the tool name) for an update request, or None when this is not one (the agents answer as before)."""
    first = task.split(SEPARATOR)[0].strip()
    if not is_update_request(task) and not _bare_edit(first, recent):
        return None
    if _INVOICE_WORD.search(first) or _bare_edit(first, recent):
        if not (_INVOICE_NAME.findall(values_text(task)) or _INVOICE_NAME.findall(recent)):
            return None  # no invoice in the chat to change
        got = _invoice(task, recent, call)
        return None if got is None else (got[0], got[1], "schema__update_document")
    m = _GENERIC.match(first)
    head, sep, values = re.split(r"(:|->)", m["rest"], maxsplit=1) if m and re.search(r":|->", m["rest"]) else ("", "", "")
    words = [w for w in head.strip(" ?.!").split() if w]
    if not sep or not values.strip() or len(words) < 2:
        return None
    values = values.strip() + (("\n" + task.split(SEPARATOR, 1)[1]) if SEPARATOR in task else "")
    for k in (1, 2, 3):
        if len(words) <= k:
            break
        ok, text = call("schema__update_document", {"doctype": " ".join(words[:k]), "name": " ".join(words[k:]), "values": values})
        if ok or not _NO_DOCTYPE.search(text):
            return ok, text, "schema__update_document"
    return None
