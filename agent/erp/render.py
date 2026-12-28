"""Words a tool's result in code: the model chooses the tool and its arguments, this writes the answer.

A 1.5B model asked to word a table of figures is slow (a second model turn, 5-10 s) and sometimes wrong (it swaps names and
numbers). The site's tools return structured JSON, so the answer is a formatting job: a lead sentence with the figure in bold,
then a table, headed the way the ERP names things. `finalize` is what the agent loop calls after a round of tool calls: when every
call has a renderer, the loop ends there with this text and no second model turn.

The shapes below are the real ones the site's tools return (data/erp/tool_shapes.json). A result that does not fit (a tool error,
a shape this does not know) renders as None and the model words it as before.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from .fast import _items, _money, _sum, _table
from .fast_schema import describe_markdown, find_markdown, list_markdown

Call = tuple[str, bool, str]  # (tool name, ok, result text)

# A question that wants reasoning, not a table: the model answers it from the result.
ANALYTIC = re.compile(r"\b(why|explain|reason|compare|versus|vs\.?|insight|advice|advise|recommend|should|improve|plans?|strateg\w*|roadmap|forecast|predict|analy[sz]\w*|summari[sz]e|causes?|cfo|way forward|presentation|act as|in[- ]depth|detailed|what does .* mean|how come)\b", re.I)
MONEY_KEYS = frozenset("value total amount balance cost outstanding debit credit gross net book_value purchase_value income expenses profit rate paid invoiced overdue "
                       "net_sales sales returns orders_value total_incl_tax valuation".split())


def _title(key: str) -> str:
    return key.replace("_", " ").capitalize()


def _cell(key: str, v, cur: str) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        if key in MONEY_KEYS:
            return _money(v, cur)
        if key.startswith("per_") or key.endswith("_pct"):
            return f"{float(v):.0f}%"
        return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"
    return str(v).replace("|", "/")


def _split(d) -> tuple[list[dict], list[str]]:
    """The per-company results, and the companies with nothing to report (a tool asked without a company answers for each one)."""
    if isinstance(d, dict) and isinstance(d.get("companies"), list):
        return d["companies"], list(d.get("no_data_for") or [])
    return [d], []


def _none(what: str) -> str:
    return f"There are no {what} in the ERP yet."


def _grid(title: str, items: list[dict], key: str, quiet: list[str], keys: list[str] | None = None, lead: str = "", foot: str = "", heads: dict | None = None) -> str | None:
    """One table over the companies' `key` rows: a column per key (money, percentages and counts formatted by name), the company first when several."""
    rows_by = [(d, d.get(key) or []) for d in items]
    if not any(r for _, r in rows_by):
        return None
    cols = keys or [k for k in next(r for _, r in rows_by if r)[0] if not isinstance(next(r for _, r in rows_by if r)[0][k], (dict, list))]
    many = len(items) > 1
    head = (["Company"] if many else []) + [(heads or {}).get(k) or _title(k) for k in cols]
    body = [([d.get("company", "-")] if many else []) + [_cell(k, row.get(k), d.get("currency", "")) for k in cols] for d, rows in rows_by for row in rows]
    return _table(f"**{title}**", head, body, quiet, foot, lead)


def _count(items: list[dict], key: str = "rows") -> int:
    return sum(len(d.get(key) or []) for d in items)


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


# --------------------------------------------------------------------------- accounts


def _pnl(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("income") or i.get("expenses") for i in items):
        return None
    net = sum(float(i["net_profit"]) for i in items)
    rows = [[i["company"], _money(i["income"], i["currency"]), _money(i["expenses"], i["currency"]), _money(i["net_profit"], i["currency"]), f"{i['margin_pct']}%"] for i in items]
    lead = f"Net {'profit' if net >= 0 else 'loss'} {items[0]['from']} to {items[0]['to']}: **{_sum(items, lambda i: abs(i['net_profit']))}**."
    text = _table("**Profit and loss**", ["Company", "Income", "Expenses", "Net profit", "Margin"], rows, quiet, "", lead)
    if len(items) == 1:
        i = items[0]
        for label, key in (("Top income", "top_income_accounts"), ("Top expenses", "top_expense_accounts")):
            if i.get(key):
                text += f"\n\n**{label}**\n" + "\n".join(f"- {a['account']}: {_money(a['amount'], i['currency'])}" for a in i[key][:5])
    return text


def _balance_sheet(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("assets") or i.get("liabilities") for i in items):
        return None
    rows = [[i["company"], _money(i["assets"], i["currency"]), _money(i["liabilities"], i["currency"]), _money(i["equity"], i["currency"]), _money(i.get("profit_not_yet_closed", 0), i["currency"])] for i in items]
    lead = f"Assets **{_sum(items, lambda i: i['assets'])}** against liabilities **{_sum(items, lambda i: i['liabilities'])}**, leaving equity of {_sum(items, lambda i: i['equity'])}."
    return _table(f"**Balance sheet** (as of {items[0]['as_of']})", ["Company", "Assets", "Liabilities", "Equity", "Profit not yet closed"], rows, quiet, "", lead)


def _trial_balance(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("total_debit") or i.get("total_credit") for i in items):
        return None
    rows = [[i["company"], root, _money(v["debit"], i["currency"]), _money(v["credit"], i["currency"])] for i in items for root, v in i["by_root_type"].items()]
    ok = all(i.get("balanced") for i in items)
    lead = f"Debits **{_sum(items, lambda i: i['total_debit'])}** and credits **{_sum(items, lambda i: i['total_credit'])}**: the books {'balance' if ok else 'do not balance'}."
    return _table("**Trial balance**", ["Company", "Type", "Debit", "Credit"], rows, quiet, "", lead)


def _cash(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("accounts") for i in items):
        return None
    rows = [[i["company"], _money(i["total"], i["currency"]), ", ".join(f"{a['account']} {_money(a['balance'], i['currency'])}" for a in i["accounts"][:4])] for i in items]
    total = sum(float(i["total"]) for i in items)
    lead = f"Cash and bank total **{_sum(items, lambda i: i['total'])}**" + (" (overdrawn)." if total < 0 else ".")
    return _table(f"**Cash and bank position** (as of {items[0]['as_of']})", ["Company", "Total", "Accounts"], rows, quiet, "", lead)


def _aging(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("total_outstanding") for i in items):
        return None
    receivable = items[0].get("kind") == "receivable"
    who = "Customers owe us" if receivable else "We owe suppliers"
    lead = f"{who} **{_sum(items, lambda i: i['total_outstanding'])}**, of which {_sum(items, lambda i: i.get('overdue'))} is overdue."
    out = []
    for i in items:
        parties = i.get("top_customers") or i.get("top_suppliers") or []
        for p in parties:
            out.append([i["company"], p["name"], _money(p["outstanding"], i["currency"]), str(p.get("invoices", "-")), f"{p.get('oldest_days_overdue') or 0} days"])
    head = ["Company", "Customer" if receivable else "Supplier", "Outstanding", "Invoices", "Oldest overdue"]
    if len(items) == 1:
        head, out = head[1:], [r[1:] for r in out]
    table = _table(f"**{'Receivables' if receivable else 'Payables'}** (as of {items[0]['as_of']})", head, out, quiet, "", lead)
    b = items[0].get("buckets_days_past_due") if len(items) == 1 else None
    if b:
        table += "\n\n**By days past due**\n" + "\n".join(f"- {k.replace('_', ' ')}: {_money(v, items[0]['currency'])}" for k, v in b.items() if v)
    return table


def _top_parties(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items):
        return None
    kind = (items[0].get("party_type") or "customer").lower()
    first = items[0]["rows"][0]
    worst = items[0].get("order") == "worst"
    lead = (f"**{first['name']}** is the weakest {kind} with **{_money(first['total'], items[0]['currency'])}**." if worst
            else f"**{first['name']}** is the top {kind} with **{_money(first['total'], items[0]['currency'])}**.")
    return _grid(f"{'Weakest' if worst else 'Top'} {kind}s ({items[0]['from']} to {items[0]['to']})", items, "rows", quiet, ["name", "invoices", "total", "outstanding"], lead, heads={"name": _title(kind)})


def _item_sales_ranking(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items):
        return None
    worst = items[0].get("order") == "worst"
    first = items[0]["rows"][0]
    lead = (f"**{first['item_name']}** is the weakest seller with **{_money(first['sales'], items[0]['currency'])}**." if worst
            else f"**{first['item_name']}** is the best seller with **{_money(first['sales'], items[0]['currency'])}**.")
    return _grid(f"{'Weakest' if worst else 'Best'} selling products ({items[0]['from']} to {items[0]['to']})", items, "rows", quiet,
                 ["item_name", "qty", "sales", "invoices"], lead, "Net sales on submitted invoices; only products sold in the period are ranked.", heads={"item_name": "Product"})


def _find_invoices(d) -> str | None:
    items, quiet = _split(d)
    n = _count(items, "invoices")
    if not n:
        return None
    lead = (f"**{_plural(n, 'invoice')}**, {_sum(items, lambda i: sum(r['total'] for r in i.get('invoices', [])))} in total; "
            f"**{_sum(items, lambda i: sum(r['outstanding'] for r in i.get('invoices', [])))}** still unpaid.")
    return _grid("Invoices", items, "invoices", quiet, ["invoice", "party", "date", "due", "total", "outstanding", "status"], lead, heads={"invoice": "Invoice"})


def _list_accounts(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "accounts"):
        return None
    lead = f"**{_plural(sum(i.get('count', 0) for i in items), 'account')}**" + (" (the first ones are listed)." if any(i.get("note") for i in items) else ".")
    return _grid("Accounts", items, "accounts", quiet, ["account", "type", "balance"], lead)


def _account_balance(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "accounts"):
        return None
    first = items[0]["accounts"][0]
    return _grid(f"Account balance (as of {items[0]['as_of']})", items, "accounts", quiet, ["account", "type", "balance", "total_debit", "total_credit"],
                 f"**{first['account']}** stands at **{_money(first['balance'], items[0]['currency'])}**.", heads={"total_debit": "Debits", "total_credit": "Credits"})


def _breakdown(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "accounts"):
        return None
    kind = (items[0].get("kind") or "").lower()
    lead = f"{_sum(items, lambda i: i.get('total_of_listed'))} in total across the {_plural(_count(items, 'accounts'), 'account')} listed."
    return _grid(f"{kind.capitalize() or 'Account'} breakdown ({items[0]['from']} to {items[0]['to']})", items, "accounts", quiet, ["account", "amount"], lead)


def _general_ledger(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "entries"):
        return None
    return _grid("General ledger entries", items, "entries", quiet, ["posting_date", "voucher_type", "voucher_no", "account", "party", "debit", "credit"],
                 f"{_plural(_count(items, 'entries'), 'entry', 'entries')}, newest first.")


def _trend(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "months"):
        return None
    lead = "; ".join(f"{i['company']}: best month **{i['best_month']}**, weakest {i['worst_month']}" for i in items if i.get("best_month")) + "."
    return _grid(f"Income, expenses and profit by month ({items[0]['from']} to {items[0]['to']})", items, "months", quiet, ["month", "income", "expenses", "profit"], lead)


def _tax(d) -> str | None:
    items, quiet = _split(d)
    if not items or not any(i.get("sales_invoices") or i.get("purchase_invoices") for i in items):
        return None
    rows = [[i["company"], _money(i["tax_charged_on_sales"], i["currency"]), _money(i["tax_paid_on_purchases"], i["currency"]), _money(i["net_tax_owed"], i["currency"])] for i in items]
    owed = sum(float(i["net_tax_owed"]) for i in items)
    lead = f"Net tax {items[0]['from']} to {items[0]['to']}: **{_sum(items, lambda i: i['net_tax_owed'])}**" + (" owed to the tax authority." if owed > 0 else " (nothing owed).")
    return _table("**Tax**", ["Company", "Charged on sales", "Paid on purchases", "Net owed"], rows, quiet, "Taken from submitted invoices; if tax shows 0, no tax rates were applied on them.", lead)


def _payments(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "payments"):
        return None
    lead = f"**{_plural(sum(i.get('count', 0) for i in items), 'payment')}** {items[0].get('direction', '')}, {_sum(items, lambda i: i.get('total_listed'))} in all."
    return _grid("Payments", items, "payments", quiet, ["payment", "posting_date", "party_name", "mode_of_payment", "amount"], lead)


def _journal(d) -> str | None:
    items, quiet = _split(d)
    if not _count(items, "entries"):
        return None
    keys = [k for k, v in items[0]["entries"][0].items() if not isinstance(v, (dict, list))]
    return _grid("Journal entries", items, "entries", quiet, keys, f"{_plural(_count(items, 'entries'), 'entry', 'entries')}, newest first.")


def _statement(d) -> str | None:
    if not isinstance(d, dict) or "outstanding_now" not in d:
        return None
    cur = d["currency"]
    lead = (f"**{d['party']}** has been invoiced {_money(d['invoiced'], cur)} ({_plural(d['invoices'], 'invoice')}), paid {_money(d['paid'], cur)} "
            f"and still owes **{_money(d['outstanding_now'], cur)}**.")
    if not d.get("unpaid_invoices"):
        return lead
    return _grid("Unpaid invoices", [d], "unpaid_invoices", [], ["invoice", "posting_date", "due_date", "total", "outstanding", "status"], lead)


def _invoice_detail(d) -> str | None:
    if not isinstance(d, dict) or "invoice" not in d or "items" not in d:
        return None
    cur = d.get("currency", "") or ""
    head = (f"**{d['invoice']}** · {d['party']} · {d['status']} · dated {d['date']}, due {d['due']}\n\n"
            f"Net {_money(d['net'], cur)} + tax {_money(d['tax'], cur)} = total **{_money(d['total'], cur)}**; outstanding {_money(d['outstanding'], cur)}.")
    out = head
    if d["items"]:
        out += "\n\n" + _grid("Items", [d], "items", [], ["item_code", "item_name", "qty", "rate", "amount"]).replace("\n\n|", "\n\n|", 1)
    if d.get("payments"):
        out += "\n\n" + _grid("Payments received", [d], "payments", [], ["payment", "posting_date", "amount"])
    return out


def _companies(d) -> str | None:
    if not isinstance(d, list) or not d:
        return None
    return _table(f"**Companies** ({len(d)})", ["Company", "Currency", "Country"], [[c["name"], c.get("currency", "-"), c.get("country", "-")] for c in d], [])


def _fiscal(d) -> str | None:
    return _grid("Fiscal years", [d], "fiscal_years", [], ["name", "starts", "ends", "disabled"], heads={"disabled": "Disabled"}) if d.get("fiscal_years") else None


def _cost_centers(d) -> str | None:
    return _grid("Cost centers", [d], "cost_centers", [], ["name", "parent_cost_center", "is_group"]) if d.get("cost_centers") else None


# --------------------------------------------------------------------------- the module reports (rows) and the master lists


ROWS = {
    "selling__quotations_by_status": "Quotations by status", "selling__orders_by_status": "Sales orders by status", "selling__open_orders": "Open sales orders",
    "selling__recent_sales_orders": "Recent sales orders", "buying__purchase_orders_by_status": "Purchase orders by status",
    "buying__open_purchase_orders": "Open purchase orders", "stock__stock_value_by_warehouse": "Stock value by warehouse",
    "stock__top_items_by_value": "Top items by stock value", "stock__negative_stock": "Items with negative stock", "hr__headcount_by_department": "Headcount by department",
    "hr__attendance_summary": "Attendance", "hr__payroll_by_month": "Payroll by month", "projects__projects_by_status": "Projects by status",
    "projects__overdue_tasks": "Overdue tasks", "crm__lead_funnel": "Lead funnel", "crm__opportunities_by_status": "Opportunities by status",
    "assets__asset_summary": "Assets", "assets__assets_by_category": "Assets by category", "manufacturing__work_orders_by_status": "Work orders by status",
    "manufacturing__active_boms": "Active bills of materials",
}


def _rows_report(title: str) -> Callable[[dict], str | None]:
    def render(d) -> str | None:
        items, quiet = _split(d)
        n = _count(items)
        if not n:
            return None
        first = items[0]["rows"][0]
        counts = [k for k, v in first.items() if isinstance(v, int) and not isinstance(v, bool) and k not in MONEY_KEYS]
        bits = [f"**{sum(r[counts[0]] for i in items for r in i['rows']):,} {_title(counts[0]).lower()}**"] if counts and all(isinstance(r.get(counts[0]), int) for i in items for r in i["rows"]) else [f"**{_plural(n, 'row')}**"]
        if "value" in first:
            bits.append(f"worth {_sum(items, lambda i: sum(r.get('value') or 0 for r in i['rows']))}")
        foot = "Open means submitted but not yet fully delivered or billed." if "open_orders" in title.lower() or title.startswith("Open sales") else ""
        keys = [k for k, v in first.items() if not isinstance(v, (dict, list))]
        return _grid(title, items, "rows", quiet, keys, " ".join(bits) + ".", foot, heads={"per_delivered": "Delivered", "per_billed": "Billed", "sales_order": "Order", "item_code": "Item"})
    return render


def _sales_summary(d) -> str | None:
    items, quiet = _split(d)
    items = [i for i in items if i.get("company")]
    if not items:
        return None
    lead = f"**{_sum(items, lambda i: i['net_sales'])}** net sales across {_plural(sum(i['invoices'] for i in items), 'invoice')}, {d.get('from', '')} to {d.get('to', '')}."
    return _table(
        "**Sales**", ["Company", "Invoices", "Net sales", "Returns", "Orders booked", "Orders value"],
        [[i["company"], str(i["invoices"]), _money(i["net_sales"], i["currency"]), _money(i["returns"], i["currency"]), str(i["orders_booked"]), _money(i["orders_value"], i["currency"])] for i in items],
        d.get("no_activity_in_period") or quiet, "", lead)


def _plain_cell(v) -> str:
    """One table cell: a number with thousands separators (no '.0'), text without stray spaces, '-' when empty."""
    if isinstance(v, bool) or v is None or v == "" or v == 0:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:,.2f}".removesuffix(".00")
    return str(v).replace("\xa0", " ").strip() or "-"


def _master(key: str, label: str, cols: tuple[str, ...]) -> Callable[[dict], str | None]:
    def render(d) -> str | None:
        rows = d.get(key) or []
        if not rows:
            return None
        total = int(d.get("count") or len(rows))
        lead = f"You have **{total} {label if total != 1 else label.rstrip('s')}**" + (f"; the first {len(rows)} are listed." if total > len(rows) else ".")
        return _table(f"**{label.capitalize()}**", [_title(c) for c in cols], [[_plain_cell(r.get(c)) for c in cols] for r in rows], [], "*" + str(d["note"]).split(" Say how many")[0] + "*" if d.get("note") and rows else "", lead)
    return render


# --------------------------------------------------------------------------- creating, and the data dictionary


def _created(d) -> str | None:
    if not isinstance(d, dict) or "created" not in d or "link" not in d:
        return None
    what = str(d["created"])
    ident = what.split(" ")[-1]
    blank = f"\n\n**Not filled in:** {', '.join(str(x) for x in d['left_blank'][:8])}. Open it to add them." if d.get("left_blank") else ""
    if str(d.get("status", "")).startswith("Saved"):  # a record with no submit step (a Lead, a ToDo...)
        company = f" for {d['company']}" if d.get("company") else ""
        return f"I saved **{what[: -len(ident)].strip()}** [{ident}]({d['link']}){company}." + blank
    if "status" in d:  # a document saved as a draft
        total = f", total **{d['total']:,.0f}**" if isinstance(d.get("total"), (int, float)) and d["total"] else ""
        company = f" for {d['company']}" if d.get("company") else ""
        return f"I saved **{what[: -len(ident)].strip()}** [{ident}]({d['link']}){company} as a **draft**{total}.\n\nOpen it to check it, then submit it yourself; nothing has reached the books yet." + blank
    return f"I added **{what}**: [open it]({d['link']})."


def _document(d) -> str | None:
    """create_document: the saved record, or the list of everything still needed (nothing was saved), worded in code."""
    if isinstance(d, dict) and d.get("created") is False and d.get("still_needed"):
        needs = [n for n in d["still_needed"] if isinstance(n, dict)]
        if not needs:
            return None
        lines = []
        for n in needs:
            name = n.get("label") or f"`{n.get('field', '?')}`"
            choices = n.get("choices")
            lines.append(f"- **{name}**" + (f" (one of: {', '.join(str(c) for c in choices[:8])})" if choices else ""))
        sample = ", ".join(f"{n.get('label') or 'Field'}: ..." for n in needs[:2])
        extra = [n for n in d.get("optional") or [] if isinstance(n, dict) and n.get("label")]
        more = ("\n\nOptional, if you have them (leave out any you do not need):\n\n" + "\n".join(f"- **{n['label']}**" for n in extra[:6])) if extra else ""
        return (f"To create the **{d.get('doctype') or 'record'}** I still need:\n\n" + "\n".join(lines) + more
                + f"\n\nSend everything together in one message, like `{sample}`. Nothing has been saved yet.")
    return _created(d)


def _doc_list(d) -> str | None:
    """list_documents: the records as a table with the DocType's own labels, newest first."""
    if not isinstance(d, dict):
        return None
    if d.get("still_needed"):
        return _document({"created": False, "doctype": d.get("doctype"), "still_needed": d["still_needed"]})
    rows, cols = d.get("rows") or [], d.get("columns") or []
    kind = d.get("doctype") or "record"
    if not d.get("listed") or not cols:
        return None
    if not rows:
        return f"No **{kind}** records match."
    total = int(d.get("count") or len(rows))
    which = {"oldest": "oldest", "largest": "largest", "smallest": "smallest"}.get(d.get("order"), "latest")
    lead = f"**{total} {kind} record{'s' if total != 1 else ''}**" + (f"; the {which} {len(rows)} are listed." if total > len(rows) else ".")
    foot = ("Not recognised as fields and left out: " + ", ".join(str(x) for x in d["not_recognised"][:5]) + ".") if d.get("not_recognised") else ""
    return _table(f"**{kind}**", [c["label"] for c in cols], [[_plain_cell(r.get(c["field"])) for c in cols] for r in rows], [], foot, lead)


def _doc_get(d) -> str | None:
    """get_document: one record, its filled fields, and the first rows of its tables."""
    if not isinstance(d, dict) or not d.get("name") or "fields" not in d:
        return None
    out = [f"**{d.get('doctype')} {d['name']}**" + (f" ([open]({d['link']}))" if d.get("link") else "") + ("" if not d.get("docstatus") else " (submitted)"), ""]
    out += _table("", ["Field", "Value"], [[str(f["label"]), _plain_cell(f.get("value"))] for f in d["fields"]], []).splitlines()[2:] if d["fields"] else ["Nothing is filled in on it yet."]
    for label, rows in (d.get("tables") or {}).items():
        shown = [r for r in rows if "more" not in r]
        if not shown:
            continue
        cols = list(shown[0])
        out += ["", f"**{label}**", ""] + _table("", cols, [[_plain_cell(r.get(c)) for c in cols] for r in shown], []).splitlines()[2:]
        more = [r for r in rows if "more" in r]
        if more:
            out += ["", f"*{more[0]['more']} more rows are not shown.*"]
    return "\n".join(out)


def _doc_update(d) -> str | None:
    if not isinstance(d, dict):
        return None
    if d.get("still_needed"):
        needs = [n for n in d["still_needed"] if isinstance(n, dict)]
        lines = "\n".join(f"- **{n.get('label') or n.get('field')}**: {n.get('ask', '')}" + (f" ({'; '.join(str(c) for c in n['choices'][:8])})" if n.get("choices") else "") for n in needs)
        target = f"**{d['doctype']} {d['name']}**" if d.get("doctype") and d.get("name") else "the record"
        return (f"I still need a few details before I change {target}. Nothing has been changed yet.\n\n{lines}\n\n"
                "Send them in one message, like `Item: DESKTOP CABLE, Quantity: 2`, and I will do it.")
    if not d.get("updated"):
        return None
    changes = d.get("changed") or []
    link = f" ([open]({d['link']}))" if d.get("link") else ""
    if not changes:
        return f"**{d['updated']}**{link} already has those values: nothing changed."
    lines = "\n".join(f"- **{c['label']}**: {_plain_cell(c.get('from')) if c.get('from') not in (None, '') else 'empty'} \u2192 {_plain_cell(c.get('to'))}" for c in changes)
    skipped = ("\n\nNot changed: " + ", ".join(str(x) for x in d["not_recognised"][:5]) + ".") if d.get("not_recognised") else ""
    return f"I updated **{d['updated']}**{link}:\n\n{lines}{skipped}"


def _inspect(d) -> str | None:
    """inspect_table: the real columns, any mismatch with the DocType, and how one column is filled."""
    if not isinstance(d, dict) or "columns" not in d:
        return None
    out = [f"**{d['doctype']}** is stored in `{d['table']}` with {d['column_count']} columns; you can see {d.get('rows_you_can_see', 0):,} records.", ""]
    if d.get("detail"):
        x = d["detail"]
        out += [f"**{x['column']}**: filled on {x['filled']:,} of {x['records']:,} records ({x['empty']:,} empty)."]
        if "lowest" in x:
            out += [f"Lowest {_plain_cell(x['lowest'])}, highest {_plain_cell(x['highest'])}."]
        if x.get("common_values"):
            out += ["", _table("", ["Value", "Records"], [[_plain_cell(v["value"]), _plain_cell(v["records"])] for v in x["common_values"]], []).split("\n", 2)[2]]
        out += [""]
    else:
        out += [_table("", ["Column", "Type", "Label"], [[c["column"], c["type"], c.get("label") or ""] for c in d["columns"]], []).split("\n", 2)[2], ""]
    if d.get("note"):
        out += [d["note"], ""]
    if d.get("only_in_doctype"):
        out += ["**Fields with no column yet** (the DocType was changed but the database was not migrated): " + ", ".join(d["only_in_doctype"]) + "."]
    if d.get("only_in_database"):
        out += ["**Columns the DocType does not define:** " + ", ".join(d["only_in_database"]) + "."]
    if not d.get("only_in_doctype") and not d.get("only_in_database"):
        out += ["The table matches the DocType."]
    return "\n".join(out).strip()


DELETE_ASK = "Reply **yes** to delete"  # the chat looks for this line to take the answer (agent/erp/document_flow.py)


def _doc_delete(d) -> str | None:
    if not isinstance(d, dict):
        return None
    if d.get("confirm_needed"):
        title = f" \u201c{d['title']}\u201d" if d.get("title") and d["title"] != d.get("name") else ""
        return (f"You asked to delete **{d['doctype']}** `{d['name']}`{title}. This removes it permanently and nothing has been deleted yet.\n\n"
                f"{DELETE_ASK} **{d['doctype']}** `{d['name']}`, or anything else to keep it.")
    if d.get("deleted"):
        return f"I deleted **{d['deleted']}**."
    return None


CONFIRM_ASK = "Reply **yes** to confirm"  # the chat looks for this line and its reference to take the answer (agent/erp/record_flow.py)


def _action(d) -> str | None:
    """Submit / cancel / approve / bulk change / convert, and the confirmation of one of them. The site writes the facts; the wording is here."""
    if not isinstance(d, dict):
        return None
    if d.get("confirm_needed") and d.get("ref"):
        facts = "\n".join(f"- {line}" for line in d.get("lines", []))
        return (f"**{d['title']}**\n\n{facts}\n\nNothing has changed yet. {CONFIRM_ASK} (reference `{d['ref']}`, valid for {d.get('minutes', 10)} minutes), "
                "or say **no** to leave it as it is.")
    if d.get("still_needed"):
        needs = "\n".join(f"- {n.get('ask') if isinstance(n, dict) else n}" for n in d["still_needed"])
        return f"I need a little more before I can do that. Nothing has been changed.\n\n{needs}"
    if d.get("summary"):
        link = f" [Open it]({d['link']})" if d.get("link") else ""
        return d["summary"].replace(" **", " **") + link
    if d.get("note"):
        return d["note"]
    return None


def _describe(d) -> str | None:
    return describe_markdown(d) if isinstance(d, dict) and d.get("fields") else None


def _find_field(d) -> str | None:
    return find_markdown(d) if isinstance(d, dict) and d.get("fields") else None


def _doctypes(d) -> str | None:
    return list_markdown(d) if isinstance(d, dict) and d.get("doctypes") else None


RENDERERS: dict[str, Callable] = {
    "accounts__profit_and_loss": _pnl, "accounts__balance_sheet": _balance_sheet, "accounts__trial_balance": _trial_balance, "accounts__cash_position": _cash,
    "accounts__aging": _aging, "accounts__top_parties": _top_parties, "accounts__find_invoices": _find_invoices, "accounts__list_accounts": _list_accounts,
    "accounts__account_balance": _account_balance, "accounts__account_breakdown": _breakdown, "accounts__general_ledger": _general_ledger,
    "accounts__journal_entries": _journal, "accounts__monthly_trend": _trend, "accounts__tax_summary": _tax, "accounts__find_payments": _payments,
    "accounts__party_statement": _statement, "accounts__invoice_detail": _invoice_detail, "accounts__list_companies": _companies,
    "accounts__list_fiscal_years": _fiscal, "accounts__list_cost_centers": _cost_centers, "selling__sales_summary": _sales_summary, "selling__item_sales_ranking": _item_sales_ranking,
    "selling__list_customers": _master("customers", "customers", ("customer_name", "customer_group", "territory")),
    "buying__list_suppliers": _master("suppliers", "suppliers", ("supplier_name", "supplier_group", "country")),
    "stock__list_items": _master("items", "items", ("item_code", "item_name", "qty", "uom", "rate")),
    "schema__create_document": _document, "schema__list_documents": _doc_list, "schema__get_document": _doc_get, "schema__update_document": _doc_update,
    "schema__delete_document": _doc_delete, "schema__submit_document": _action, "schema__cancel_document": _action, "schema__approve_document": _action,
    "schema__bulk_update_documents": _action, "schema__convert_document": _action, "schema__confirm_action": _action, "accounts__send_payment_reminders": _action,
    "accounts__create_journal_entry": _action, "stock__create_stock_transfer": _action, "hr__create_leave_application": _action, "hr__create_expense_claim": _action, "schema__inspect_table": _inspect, "schema__describe_doctype": _describe, "schema__find_field": _find_field, "schema__list_doctypes": _doctypes,
    **{name: _rows_report(title) for name, title in ROWS.items()},
}
_CREATE_HOME = {"create_sales_invoice": "accounts", "create_purchase_invoice": "accounts", "create_payment": "accounts", "create_sales_order": "selling",
                "create_customer": "selling", "create_purchase_order": "buying", "create_supplier": "buying", "create_item": "stock"}
RENDERERS.update({f"{home}__{tool}": _created for tool, home in _CREATE_HOME.items()})

LISTS = ("rows", "entries", "payments", "invoices", "accounts", "months", "fiscal_years", "cost_centers", "customers", "suppliers", "items", "doctypes", "fields", "unpaid_invoices")


def can_render(tool: str) -> bool:
    return tool in RENDERERS


def _empty(tool: str, d) -> str | None:
    """A result that holds no records (the tool says so with a note): said plainly in code, with nothing invented."""
    items, quiet = _split(d)
    if not isinstance(d, dict) or not (d.get("note") or quiet):
        return None
    if any(isinstance(i, dict) and any(i.get(k) for k in LISTS) for i in items):
        return None
    title = ROWS.get(tool) or tool.split("__")[1].replace("_", " ").capitalize()
    return f"**{title}**: the ERP has no matching records yet, so there is nothing to show."


def chart_slot(tool: str) -> str:
    """Where the site may draw this tool's chart: a line the chat page swaps for the chart (or drops when there is none).
    Hyphens, not underscores: a markdown renderer reads a double underscore as emphasis."""
    return f"[[chart:{tool.replace('_', '-')}]]"


def render(tool: str, text: str) -> str | None:
    """The result of `tool` as markdown, or None when it is not one this can word."""
    fn = RENDERERS.get(tool)
    if fn is None:
        return None
    try:
        d = json.loads(text)
        return fn(d) or _empty(tool, d)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None


COUNT_QUESTION = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b", re.I)


def trim_tables(md: str, keep: int = 8) -> str:
    """A question that asks for a number is answered by the lead sentence; a long table under it shows its first rows and says how many more."""
    out: list[str] = []
    i, lines = 0, md.split("\n")
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        block = lines[i:j]
        rows = len(block) - 2
        if rows > keep + 2:
            out += block[: 2 + keep] + ["", f"*Showing {keep} of {rows}. Ask for the full list if you want it.*"]
        else:
            out += block
        i = j
    return "\n".join(out)


def finalize(calls: list[Call], task: str = "") -> str | None:
    """The answer for a round of tool calls when each of them can be worded in code, else None (the model carries on).
    A lookup the model makes on its way to another call (the company list) is not an answer unless the question is about it,
    and a question that wants reasoning is the model's."""
    if not calls or ANALYTIC.search(task or ""):
        return None
    parts = []
    for name, ok, text in calls:
        if not ok or name not in RENDERERS or (name == "accounts__list_companies" and not re.search(r"\bcompan(y|ies)\b", task or "", re.I)):
            return None
        out = render(name, text)
        if out is None:
            return None
        parts.append(out + "\n\n" + chart_slot(name))
    text = "\n\n".join(parts)
    return trim_tables(text) if COUNT_QUESTION.search(task or "") else text
