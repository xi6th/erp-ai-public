"""No-model answers for plain data-dictionary questions ("what are the fields on Sales Invoice?", "which field holds the tax id?").

The tools (the ERP site's schema module) hold the answer, including this site's custom fields; this words it as a table with
the field names in code spans, in the same way fast.py words the ledger reports. A question it cannot place returns None and the
schema agent's model takes it.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from .dictionary import STOP, _stem, _words, doctypes_in

Call = Callable[[str, dict], tuple[bool, str]]

_FIELDS = re.compile(r"\b(fields?|columns?|attributes?|table name|database table)\b", re.I)
_WHICH = re.compile(r"\b(which|what|where)\b.*\b(fields?|columns?)\b|\bfields? (for|called|named|that|holds?|stores?)\b|\bwhere (is|are|does)\b.*\b(stored|kept|saved|recorded)\b", re.I)
_DOCTYPES = re.compile(r"\b(doctypes?|record types?|documents? types?)\b", re.I)
_TABLE = re.compile(r"\b(table name|database table)\b", re.I)
_MODULES = {"accounts": "Accounts", "selling": "Selling", "buying": "Buying", "stock": "Stock", "hr": "HR", "payroll": "Payroll", "projects": "Projects",
            "crm": "CRM", "assets": "Assets", "manufacturing": "Manufacturing", "support": "Support", "setup": "Setup"}
# Words that frame the question and say nothing about which field is meant.
_FRAME = frozenset("field fields column columns attribute attributes have has hold holds stored store stores kept saved recorded called named "
                   "table database name names doctype record records on in does contain contains use used uses exact exactly".split())


def _term(task: str, doctype: str = "") -> str:
    skip = {_stem(w) for w in _words(doctype)}
    return " ".join(w for w in _words(task) if w not in STOP and w not in _FRAME and _stem(w) not in skip)


def _cell(v) -> str:
    return str(v if v not in (None, "") else "").replace("|", "/").replace("\n", " ")


def _md(rows: list[list[str]], head: list[str]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|", *("| " + " | ".join(r) + " |" for r in rows)])


def _details(f: dict) -> str:
    bits = []
    if f.get("required"):
        bits.append("**required**")
    if f.get("custom"):
        bits.append("custom field")
    opts = f.get("options")
    if isinstance(opts, list):
        bits.append("one of: " + ", ".join(opts))
    elif opts:
        bits.append("links to " + (f"`{opts}`" if re.fullmatch(r"[a-z][a-z0-9_]*", opts) else opts))  # a Dynamic Link names another field
    return "; ".join(bits)


def _describe(d: dict, term: str, widened: bool) -> str:
    flags = ", ".join(x for x, k in (("submittable", "submittable"), ("child table", "child_table"), ("single", "single")) if d.get(k))
    head = f"**{d['doctype']}** · module {d['module']} · table `{d['table']}`" + (f" · {flags}" if flags else "")
    rows = [[f"`{f['fieldname']}`", _cell(f.get("label")), f["type"], _cell(_details(f))] for f in d["fields"]]
    if not rows:
        return f"{head}\n\nIt has no data fields."
    total = d.get("matching_fields", len(rows))
    if term and not widened:
        lead = f"{len(rows)} field{'s' if len(rows) != 1 else ''} of {d['doctype']} match “{term}”:"
    elif widened:
        lead = f"No field of {d['doctype']} matches “{term}”. Here are its fields; the required ones come first:"
    else:
        lead = f"{total} fields; the required ones come first:"
    out = [head, "", lead, "", _md(rows, ["Field", "Label", "Type", "Details"])]
    if d.get("child_tables") and not term:
        out += ["", "**Child tables**", *(f"- `{c['fieldname']}`: {c['doctype']}" for c in d["child_tables"])]
    if d.get("note") and not term:
        out += ["", f"*{d['note']}*"]
    return "\n".join(out)


def find_markdown(d: dict, term: str = "") -> str:
    """The find_field result as a table (DocType, field, label, type)."""
    term = term or d.get("search", "")
    if not d["fields"]:
        return f"No field has “{term}” in its name or label."
    rows = [[f_["doctype"], f"`{f_['fieldname']}`", _cell(f_.get("label")), f_["type"]] for f_ in d["fields"]]
    s = "" if len(rows) == 1 else "s"
    return "\n".join([f"{len(rows)} field{s} match{'es' if len(rows) == 1 else ''} “{term}”:", "", _md(rows, ["DocType", "Field", "Label", "Type"])]
                      + (["", f"*{d['note']}*"] if d.get("note") else []))


def list_markdown(d: dict, mod: str = "", term: str = "") -> str:
    """The list_doctypes result as a table (DocType, module, table name)."""
    if not d["doctypes"]:
        return f"No DocType matches {mod or '“' + term + '”'}."
    rows = [[d_["doctype"], d_["module"], f"`{d_['table']}`"] for d_ in d["doctypes"]]
    n, s = len(rows), "" if len(rows) == 1 else "s"
    lead = f"{n} DocType{s} in {mod}:" if mod else f"{n} DocType{s} match{'es' if n == 1 else ''} “{term}”:"
    return "\n".join([lead, "", _md(rows, ["DocType", "Module", "Table"])] + (["", f"*{d['note']}*"] if d.get("note") else []))


def describe_markdown(d: dict) -> str:
    """The describe_doctype result: the whole field table (a narrowed search is worded by schema_answer)."""
    return _describe(d, "", False)


def schema_answer(task: str, call: Call) -> tuple[str, str] | None:
    """("schema", markdown) for a plain question about DocTypes or fields, else None."""
    found = doctypes_in(task, "") if _FIELDS.search(task) else []
    if found:
        name = found[0]
        term = _term(task, name) if _WHICH.search(task) else ""
        ok, text = call("schema__describe_doctype", {"doctype": name, **({"search": term} if term else {})})
        if not ok:
            return None
        d = json.loads(text)
        if term and not d.get("fields"):
            ok, text = call("schema__describe_doctype", {"doctype": name})
            if not ok:
                return None
            return "schema", _describe(json.loads(text), term, True)
        if _TABLE.search(task) and not term:
            return "schema", f"The table behind **{d['doctype']}** is `{d['table']}` (module {d['module']})."
        return "schema", _describe(d, term, False)
    if _DOCTYPES.search(task):
        mod = next((m for w, m in _MODULES.items() if re.search(rf"\b{w}\b", task, re.I)), "")
        term = "" if mod else _term(task)
        if not mod and not term:
            return None
        ok, text = call("schema__list_doctypes", {**({"module": mod} if mod else {"search": term}), "limit": 40})
        if not ok:
            return None
        d = json.loads(text)
        return "schema", list_markdown(d, mod, term)
    if _WHICH.search(task):
        term = _term(task)
        if not term:
            return None
        ok, text = call("schema__find_field", {"search": term, "limit": 15})
        if not ok:
            return None
        d = json.loads(text)
        return "schema", find_markdown(d, term)
    return None
