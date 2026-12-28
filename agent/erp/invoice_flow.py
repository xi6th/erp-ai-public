"""Creating an invoice, in code: no model turn, no routing guesswork.

"create an invoice for Mr alex" and the replies that follow ("Customer: alex, Company: Example Homes, Items: Rice x 2") are read
here with plain patterns, passed to the site's create_sales_invoice / create_purchase_invoice tool (which checks the doctype's schema and either
saves a DRAFT or lists everything still missing), and the answer is worded from that result. Returns None when the text is not such a request.
"""
from __future__ import annotations

import json
import re
from typing import Callable

Call = Callable[[str, dict], tuple[bool, str]]  # (tool name, args) -> (ok, text)

_INTENT = re.compile(r"\b(create|make|raise|issue|prepare|draw up|generate|new)\b[^.\n]{0,40}\b(sales |purchase |supplier )?(invoice|bill)\b", re.I)
_PURCHASE = re.compile(r"\b(purchase invoice|supplier invoice|bill from|bill for supplier)\b", re.I)
_FIELDS = {"customer": "party", "supplier": "party", "client": "party", "company": "company", "items": "items", "item": "items",
           "date": "posting_date", "posting date": "posting_date", "invoice date": "posting_date", "due date": "due_date", "due": "due_date"}
_LABEL = re.compile(r"(?:^|[,;\n])\s*([A-Za-z][A-Za-z .'/&-]{1,38}?)\s*[:=]\s*")  # any "Label: value": the known ones fill the invoice, the rest go to the site as 'extra'
SHOWN = 8  # choices listed in a question; a long list (sixty companies) is not a question
EARLIER = "\n\nDetails you asked for:\n"
_FOR = re.compile(r"\b(?:invoice|bill)\s+(?:for|to|from)\s+(.+?)\s*(?:$|[,.;\n]|\bcompany\b|\bitems?\b|\bfor company\b)", re.I)


def parse(text: str) -> dict:
    """{party, company, items, posting_date, due_date} from 'invoice for X' and 'Label: value' pieces (later ones win)."""
    out: dict[str, str] = {}
    text = text.replace(EARLIER, "\n")
    m = _FOR.search(text)
    if m and not _LABEL.match(m.group(1)):
        out["party"] = m.group(1).strip()
    marks = list(_LABEL.finditer(text))
    extra: list[str] = []
    for i, mk in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        value = text[mk.end():end].strip().strip(",;").strip()
        label = mk.group(1).strip().lower()
        if not value:
            continue
        if label in _FIELDS:
            out[_FIELDS[label]] = value
        elif not re.search(r"\b(create|make|raise|issue|prepare|generate|invoice|bill|please)\b", label):  # not the request itself ("create an invoice: ...")
            extra.append(f"{mk.group(1).strip()}: {value}")
    if extra:
        out["extra"] = ", ".join(extra)
    return out


def _choices(n: dict) -> str:
    c = [str(x) for x in n.get("choices") or []]
    if not c:
        return ""
    shown = ", ".join(f"`{x}`" for x in c[:SHOWN])
    return f" One of: {shown}" + (f" and {len(c) - SHOWN} more (type the name)." if len(c) > SHOWN else ".")


def _bullets(needs: list[dict], ask: bool = True) -> str:
    lines = []
    for n in needs:
        label = n.get("label") or n.get("field")
        lines.append(f"- **{label}**: {n.get('ask', '')}{_choices(n)}" if ask else f"- **{label}**{_choices(n)}")
    return "\n".join(lines)


def create_invoice(task: str, call: Call) -> tuple[str, str] | None:
    """(agent id, reply) when `task` asks for an invoice to be created; None for anything else."""
    if not _INTENT.search(task):
        return None
    purchase = bool(_PURCHASE.search(task))
    tool, party_key, kind = ("create_purchase_invoice", "supplier", "Purchase Invoice") if purchase else ("create_sales_invoice", "customer", "Sales Invoice")
    got = parse(task)
    args = {k: v for k, v in {party_key: got.get("party"), "company": got.get("company"), "items": got.get("items"),
                              "posting_date": got.get("posting_date"), "due_date": got.get("due_date"), "extra": got.get("extra")}.items() if v}
    ok, text = call(f"accounts__{tool}", args)
    if not ok:
        return "accounts", f"The {kind} could not be created: {text}"
    try:
        res = json.loads(text)
    except ValueError:
        return "accounts", text
    if res.get("created"):
        assumed = res.get("assumed") or {}
        lines = "\n".join(f"- {l['item']}: {l['qty']:g} x {l['rate']:,.2f}" for l in res.get("lines", []))
        reply = (f"**{res['created']}** was saved as a draft for **{res.get('company')}**, total **{res.get('total'):,.2f}**.\n\n{lines}\n\n"
                 f"Assumed: {', '.join(f'{k.replace(chr(95), chr(32))} {v}' for k, v in assumed.items())}.\n\n"
                 f"It is **not submitted**: open it, check it and submit it yourself: {res.get('link')}")
        if res.get("left_blank"):
            reply += (f"\n\n**Not filled in:** {', '.join(res['left_blank'])}. Add them when you open the draft"
                      " (the invoice is saved as it is).")
        if res.get("not_recognised"):
            reply += f"\n\nNot recognised as invoice fields and left out: {', '.join(str(x) for x in res['not_recognised'][:6])}."
        if res.get("item_fix"):
            reply += f"\n\n_{res['item_fix'].replace(' Tell the user.', '')}_"
        return "accounts", reply
    needs = res.get("still_needed") or []
    known = res.get("known_so_far") or {}
    have = "\n".join(f"- {k.replace('_', ' ').title()}: {v}" for k, v in known.items())
    optional = res.get("optional") or []
    return "accounts", (f"To create the {kind.lower()} I need the following. Nothing has been saved yet.\n\n**Required**\n{_bullets(needs)}\n\n"
                        + (f"**Optional** (leave out any you do not need)\n{_bullets(optional, ask=False)}\n\n" if optional else "")
                        + (f"Already understood:\n{have}\n\n" if have else "")
                        + "Answer everything in one message, e.g. `Customer: ..., Company: ..., Items: item x 2 @ 500" + (", PO No: 123`." if optional else "`."))
