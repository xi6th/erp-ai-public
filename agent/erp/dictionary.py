"""The data dictionary the module agents consult: which DocType a question is about and what its fields are really called.

This is the schema agent's knowledge without its model turn. The schema agent (agent/erp/modules.py) answers a person
who asks about the data model, through live tools on the site. The module agents only need the exact names, so they read
the same dictionary in-process: an indexed lookup that takes well under a millisecond and adds no model call.
`notes(task, module_id)` returns a short block for the agent's request, or "" when the question names no known DocType.
The dictionary holds the standard DocTypes; custom fields live on the site (the schema agent's tools read those).
Set AGENT_SCHEMA_HINTS=0 to switch the notes off.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("dictionary.json")
MAX_DOCTYPES = 2
MAX_FIELDS = 8
# The ERPNext modules each agent owns; Setup/Contacts/Support doctypes (Company, Address...) are anybody's.
OWN = {"accounts": {"Accounts"}, "selling": {"Selling"}, "buying": {"Buying"}, "stock": {"Stock"}, "hr": {"HR", "Payroll"},
       "projects": {"Projects"}, "crm": {"CRM"}, "assets": {"Assets"}, "manufacturing": {"Manufacturing"}}
# Too common in a sentence to say a field is meant.
STOP = frozenset("the a an of for to in on at by with and or is are was were be what which who how many much show me list get give "
                 "my our all any this that these those from about me please tell find where there it its as do does did has have".split())
_WORD = re.compile(r"[a-z0-9]+")
# The notes help when the agent may have to name a field: a question about fields, or a request to create a record. Not for "show unpaid invoices".
INTENT = re.compile(r"\b(fields?|columns?|attributes?|required|mandatory|fill(ed)? in|called|named|stored|kept|holds?|table name|create|make|raise|record|add|new)\b", re.I)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("_", " "))


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


@lru_cache(maxsize=1)
def _index() -> tuple[dict, dict]:
    """(dictionary, first stem -> [(stems of a doctype name, name)]), built once."""
    data = json.loads(PATH.read_text())
    by_first: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for name, d in data.items():
        if d["c"]:  # a child table is reached through its parent
            continue
        stems = tuple(_stem(w) for w in _words(name))
        if stems:
            by_first.setdefault(stems[0], []).append((stems, name))
    return data, by_first


def doctypes_in(task: str, module_id: str = "") -> list[str]:
    """The DocTypes the task names, the agent's own module first, then the longer (more specific) names."""
    data, by_first = _index()
    stems = [_stem(w) for w in _words(task)]
    own = OWN.get(module_id, set())
    found: dict[str, int] = {}
    for i, s in enumerate(stems):
        for name_stems, name in by_first.get(s, ()):
            if tuple(stems[i:i + len(name_stems)]) == name_stems:
                found[name] = max(found.get(name, 0), len(name_stems))
    return sorted(found, key=lambda n: (data[n]["m"] not in own, -found[n], n))[:MAX_DOCTYPES]


WEAK = frozenset({"date", "time", "name", "no", "type", "id", "number"})  # in nearly every DocType: a weak sign alone


def _field_line(name: str, wanted: set[str], limit: int) -> str:
    d = _index()[0][name]
    fields = d["f"]

    def score(f) -> float:
        return sum(0.5 if s in WEAK else 1.0 for s in {_stem(w) for w in _words(f[0] + " " + f[1])} & wanted)

    best = max((score(f) for f in fields), default=0)
    if best:  # the fields the question is about
        picked = sorted((f for f in fields if score(f) >= best * 0.6), key=lambda f: -score(f))
    else:  # no field named: what a record is made of
        picked = [f for f in fields if f[3]]
    shown = ", ".join(f'{f[0]} "{f[1]}" ({f[2]})' + (f" [custom: {f[4]} site{'s' if f[4] != 1 else ''}]" if len(f) > 4 else "") for f in picked[:limit])  # the label is what the ERP's forms call it: use it as a heading
    child = f" Child tables: {', '.join(d['t'][:2])}." if d["t"] and not best else ""
    return f"{name} [tab{name}]: {shown}.{child}"


def enabled() -> bool:
    return os.environ.get("AGENT_SCHEMA_HINTS", "1") != "0" and PATH.exists()


def notes(task: str, module_id: str = "") -> str:
    """A few lines naming the DocTypes in `task` with their real field names; "" when it names none or the notes are off."""
    if not enabled() or not task or not INTENT.search(task):
        return ""
    names = doctypes_in(task, module_id)
    if not names:
        return ""
    asked = {_stem(w) for w in _words(task)} - STOP
    lines = []
    for i, n in enumerate(names):
        # A DocType's own name words, and those of a longer DocType also named, say nothing about its fields.
        own = len(_words(n))
        skip = {_stem(w) for m in names for w in _words(m) if m == n or len(_words(m)) > own}
        lines.append("- " + _field_line(n, asked - skip, MAX_FIELDS if i == 0 else 5))
    lines = "\n".join(lines)
    return "Data dictionary (exact names; never invent one):\n" + lines


def with_notes(request: str, module_id: str = "") -> str:
    """`request` followed by its dictionary notes, unchanged when there are none. The schema agent reads the live site instead."""
    if module_id == "schema":
        return request
    extra = notes(request, module_id)
    return f"{request}\n\n{extra}" if extra else request
