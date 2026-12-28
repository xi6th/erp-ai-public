"""List, show, change and delete records of any DocType from the chat, in code.

"List open tasks", "show lead Ada Obi", "update lead Ada Obi: Status: Open" and "delete the task TASK-1" go straight to the site's
`list_documents`, `get_document`, `update_document` and `delete_document` (erpai.erp_tools.crud), which match the words to the DocType's fields from
the schema. The answers are worded here (agent/erp/render.py), so no model is involved. A deletion is asked about first; "yes" to that question
calls the tool again with confirm=true. What has its own tool (customers, items, invoices, orders, reports...) is left to it.
"""
from __future__ import annotations

import re
from typing import Callable

from .render import CONFIRM_ASK, DELETE_ASK, render

Call = Callable[[str, dict], tuple[bool, str]]

_LEAD = r"^\W*(?:please\s+|kindly\s+)?(?:(?:can|could|would) you\s+)?(?:help me\s+)?(?:to\s+)?"
_FILLER = r"(?:me\s+|all\s+|my\s+|the\s+|a\s+|an\s+|every\s+)*"
_DELETE = re.compile(_LEAD + r"(?:delete|remove|discard)\s+" + _FILLER + r"(?P<rest>.+)$", re.I | re.S)
_SHOW = re.compile(_LEAD + r"(?:list|show|display|open|view|get)\s+" + _FILLER + r"(?P<rest>.+)$", re.I | re.S)
_OWN_TOOL = re.compile(
    r"\b(customers?|suppliers?|items?|products?|stock|inventory|warehouses?|invoices?|bills?|payments?|orders?|reports?|charts?|graphs?|summary|balances?|ledger|profit|revenue|"
    r"sales|purchases?|expenses?|receivables?|payables?|trial|statements?|cash|bank|compan(?:y|ies)|doctypes?|fields?|employees? count|how many|how much|total|top)\b", re.I)
_FILTER_AT = re.compile(r"\s*(?::|->|\bwhere\b|\bwith\b|\bwhose\b|\bthat (?:are|is|have|has)\b)\s*", re.I)
_YES = re.compile(r"^\W*(?:yes|y|yep|yeah|confirm|confirmed|ok|okay|sure|go ahead|do it|delete it|please do)\W*$", re.I)
_NO = re.compile(r"^\W*(?:no|n|nope|cancel|stop|keep it|don'?t|do not|never mind|leave it)\W*$", re.I)
_ASKED = re.compile(re.escape(DELETE_ASK) + r" \*\*(?P<dt>[^*]+)\*\* `(?P<name>[^`]+)`")
_REF = re.compile(re.escape(CONFIRM_ASK) + r" \(reference `(?P<ref>[A-Z0-9]{6})`")
_ACT = re.compile(_LEAD + r"(?P<verb>submit|cancel|approve|reject)\s+" + _FILLER + r"(?P<rest>.+)$", re.I | re.S)
_BARE_ACT = re.compile(_LEAD + r"(?P<verb>submit|cancel|approve)\s+(?:it|that|this|that one|the invoice|this invoice|the bill)\W*$", re.I)
_RECENT_INVOICE = re.compile(r"ACC-(?P<kind>[SP])INV-\d{4}-\d+")
_CONVERT = re.compile(_LEAD + r"(?:convert|turn|change|make)\s+" + _FILLER + r"(?P<src>.+?)\s+(?:to|into)\s+(?:a\s+|an\s+|the\s+)?(?P<dst>[A-Za-z ]+?)\s*(?::\s*(?P<vals>.+))?$", re.I | re.S)
_BULK = re.compile(_LEAD + r"(?:bulk\s+(?:update|change|set)|(?:update|change|set|mark))\s+(?:all\s+|every\s+)?(?P<dt>[A-Za-z ]{3,40}?)\s+(?:where|with|whose)\s+(?P<flt>.+?)\s+(?:set|to|as)\s*:?\s+(?P<vals>[^:]+:.+)$", re.I | re.S)
_SET_OF = re.compile(_LEAD + r"(?:set|change|update|mark)\s+(?:the\s+)?(?P<field>[A-Za-z ]{2,40}?)\s+of\s+(?:all\s+|every\s+)?(?P<dt>[A-Za-z ]{3,40}?)\s+(?:where|with|whose)\s+(?P<flt>.+?)\s+to\s+(?P<val>.+)$", re.I | re.S)
_REMIND = re.compile(_LEAD + r"(?:send|email|draft|chase)\s+(?:out\s+)?(?:the\s+|all\s+)*(?:payment\s+|overdue\s+)*reminders?(?:\s+(?:to|for)\s+(?P<who>[^?]+?))?\s*[?.!]*$", re.I)
_NO_DOCTYPE = re.compile(r"There is no DocType called|Which kind of record|child table or a settings page", re.I)


def _singular(word: str) -> str:
    w = word.lower()
    return w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _try(call: Call, tool: str, doctype: str, extra: dict) -> tuple[bool, str] | None:
    """The call, or None when the site does not know `doctype` (the caller tries another reading of the sentence)."""
    ok, text = call(tool, {"doctype": doctype, **extra})
    if not ok and _NO_DOCTYPE.search(text):
        return None
    return ok, text


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip(" ?.!")) if w]


def _split_name(call: Call, tool: str, head: str, extra: dict) -> tuple[bool, str] | None:
    """`head` is "<doctype> <record name or title>": the DocType is its first one to three words."""
    words = _words(head)
    for k in (1, 2, 3):
        if len(words) <= k:
            break
        got = _try(call, tool, " ".join(words[:k]), {"name": " ".join(words[k:]), **extra})
        if got is not None:
            return got
    return None


def _say(tool: str, got: tuple[bool, str]) -> tuple[str, str] | None:
    ok, text = got
    if not ok:
        return "schema", f"I could not do that: {text.strip()[:400]}"
    try:
        shown = render(tool, text)
    except (TypeError, ValueError, KeyError):
        shown = None
    return ("schema", shown) if shown else None


def _confirmation(task: str, last_assistant: str, call: Call) -> tuple[str, str] | None:
    pending = _REF.search(last_assistant or "")
    if pending and len(task) <= 60:
        if _YES.match(task):
            return _say("schema__confirm_action", call("schema__confirm_action", {"ref": pending["ref"]}))
        if _NO.match(task):
            return "schema", "Okay, I left it as it is. Nothing was changed."
        return None
    asked = _ASKED.search(last_assistant or "")
    if not asked or len(task) > 60:
        return None
    if _YES.match(task):
        return _say("schema__delete_document", call("schema__delete_document", {"doctype": asked["dt"], "name": asked["name"], "confirm": True}))
    if _NO.match(task):
        return "schema", f"Okay, I kept **{asked['dt']}** `{asked['name']}`. Nothing was deleted."
    return None  # something else was said: the question lapses and the message is handled as usual


_ACTION_TOOL = {"submit": ("schema__submit_document", {}), "cancel": ("schema__cancel_document", {}),
                "approve": ("schema__approve_document", {"action": "Approve"}), "reject": ("schema__approve_document", {"action": "Reject"})}


def _action(task: str, recent: str, call: Call) -> tuple[str, str] | None:
    """"submit invoice ACC-SINV-2026-00007", "approve purchase order PUR-ORD-1", or just "submit it" right after an invoice was mentioned: a preview, then the yes."""
    bare = _BARE_ACT.match(task)
    if bare:
        found = list(_RECENT_INVOICE.finditer(recent or ""))
        if not found:
            return None
        last = found[-1]
        tool, extra = _ACTION_TOOL[bare["verb"].lower()]
        doctype = "Sales Invoice" if last["kind"] == "S" else "Purchase Invoice"
        return _say(tool, call(tool, {"doctype": doctype, "name": last.group(0), **extra}))
    m = _ACT.match(task)
    if not m:
        return None
    rest = m["rest"].strip(" ?.!")
    words = _words(rest)
    if len(words) < 2 or len(words) > 8 or not re.search(r"\d", words[-1]):  # a record's name has a number in it; "cancel my subscription" is not ours
        return None
    tool, extra = _ACTION_TOOL[m["verb"].lower()]
    got = _split_name(call, tool, rest, extra)
    return _say(tool, got) if got is not None else None


def _convert(task: str, call: Call) -> tuple[str, str] | None:
    m = _CONVERT.match(task)
    if not m:
        return None
    words = _words(m["src"])
    if len(words) < 2 or not re.search(r"\d", words[-1]):
        return None
    dst = m["dst"].strip()
    for k in (1, 2, 3):
        if len(words) <= k:
            break
        args = {"from_doctype": " ".join(words[:k]), "to_doctype": dst, "name": " ".join(words[k:])}
        if m["vals"]:
            args["values"] = m["vals"].strip()
        ok, text = call("schema__convert_document", args)
        if not ok and (_NO_DOCTYPE.search(text) or text.startswith("Name both kinds")):
            continue
        return _say("schema__convert_document", (ok, text))
    return None


def _bulk(task: str, call: Call) -> tuple[str, str] | None:
    """"bulk update leads where Status: Open set Status: Closed" and "set the status of all leads where Source: Web to Closed": a preview of how many change, then the yes."""
    if (m := _SET_OF.match(task)) is not None:
        values = f"{m['field'].strip()}: {m['val'].strip()}"
        dt, flt = m["dt"].strip(), m["flt"].strip()
    elif (m := _BULK.match(task)) is not None:
        values, dt, flt = m["vals"].strip(), m["dt"].strip(), m["flt"].strip()
    else:
        return None
    for cand in dict.fromkeys([dt, " ".join(_words(dt)[:-1] + [_singular(_words(dt)[-1])])]):
        got = _try(call, "schema__bulk_update_documents", cand, {"filters": flt, "values": values})
        if got is not None:
            return _say("schema__bulk_update_documents", got)
    return None


def _show(rest: str, call: Call) -> tuple[str, str] | None:
    parts = _FILTER_AT.split(rest, maxsplit=1)
    head, filters = parts[0], (parts[1] if len(parts) > 1 else "")
    head = head.strip(" ?.!")
    if not head or _OWN_TOOL.search(head):
        return None
    words = _words(head)
    if not words or len(words) > 5:
        return None
    extra = {"filters": filters.strip()} if filters.strip() else {}
    for cand in dict.fromkeys([" ".join(words), " ".join(words[:-1] + [_singular(words[-1])])]):  # the whole phrase names the DocType: a list
        got = _try(call, "schema__list_documents", cand, extra)
        if got is not None:
            return _say("schema__list_documents", got)
    if not extra:  # "<doctype> <name>": one record
        got = _split_name(call, "schema__get_document", head, {})
        if got is not None:
            return _say("schema__get_document", got)
    return None


def record_request(task: str, last_assistant: str, call: Call, recent: str = "") -> tuple[str, str] | None:
    """(agent id, the reply) for a list / show / change / delete request or the "yes" to a deletion question, else None (the agents answer as before)."""
    task = (task or "").strip()
    if not task or len(task) > 700:
        return None
    done = _confirmation(task, last_assistant, call)
    if done is not None:
        return done
    if (m := _REMIND.match(task)) is not None:
        who = (m["who"] or "").strip()
        got = call("accounts__send_payment_reminders", {"customer": who} if who and not re.fullmatch(r"(?:all|everyone|customers|all customers)", who, re.I) else {})
        return _say("accounts__send_payment_reminders", got)
    for step in (lambda: _action(task, recent or last_assistant, call), lambda: _convert(task, call), lambda: _bulk(task, call)):
        got = step()
        if got is not None:
            return got
    from .update_flow import update_record

    changed = update_record(task, recent or last_assistant, call)
    if changed is not None:
        return _say(changed[2], (changed[0], changed[1]))
    if (m := _DELETE.match(task)) is not None:
        head = m["rest"].strip(" ?.!")
        if _OWN_TOOL.search(head) or len(_words(head)) < 2 or len(_words(head)) > 8:
            return None
        got = _split_name(call, "schema__delete_document", re.sub(r"\s+please$", "", head, flags=re.I), {})
        return _say("schema__delete_document", got) if got is not None else None
    if (m := _SHOW.match(task)) is not None:
        return _show(m["rest"], call)
    return None
