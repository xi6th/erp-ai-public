"""Questions a tool answers outright: run the tool and word the result in code, with no model turn.

On a CPU model every turn costs minutes of thinking. For a plain "sales this month" or "profit and loss for each
company" the tool already returns the whole answer, so a model turn would only restate it. `fast_answer` returns
None for anything it is not sure about, and the normal model-driven specialists take over.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Callable

from .modules import PERIODS, period_dates
from . import reading

# Words that mean the question is about something finer than the plain summary: leave those to the model.
_COMPLEX = re.compile(
    r"\b(order|orders|quotation|quote|customer|customers|supplier|item|items|product|products|by|top|compare|versus|vs|trend|why|"
    r"forecast|budget|target|margin|per|each item|deliver|delivery|pipeline|invoice|invoices|receivable|payable)\b", re.I)
_SALES = re.compile(r"\b(sales|sells|sell|turnover|sold)\b", re.I)
_NOT_PLAIN = re.compile(r"\b(why|compare|versus|vs|trend|forecast|budget|target|top|by customer|by item|per customer|each customer|which customer)\b", re.I)
_WRITES = re.compile(r"\b(create|make|add|new|delete|remove|cancel|submit|update|change|edit|post|send|approve)\b", re.I)
_CASH = re.compile(r"\b(cash|bank balance|bank balances|cash position|cash and bank)\b", re.I)
_RECEIVABLE = re.compile(r"\b(receivables?|debtors?|owes? us|owed to us|customers? owe|who owes|over ?due (sales )?invoices?|unpaid (sales )?invoices?|past due)\b", re.I)
_PAYABLE = re.compile(r"\b(payables?|creditors?|we owe|do we owe|owed to suppliers)\b", re.I)
_STOCK = re.compile(r"\b(stock value|inventory value|value of (our )?(stock|inventory)|stock by warehouse|stock levels?|how much stock)\b", re.I)
_DETAIL = r"(details?|list|each|every|individual|breakdown|all the|show me the|which)"
_SINV = re.compile(r"\b" + _DETAIL + r"\b.*\b(sales|sells|sales invoices?|invoices?)\b|\b(sales|sells|invoices?)\b.*\b" + _DETAIL + r"\b", re.I)
_PINV = re.compile(r"\b(purchase invoices?|supplier invoices?|bills)\b", re.I)
_OPEN = re.compile(r"\b(open|still|to deliver|to bill|pending|outstanding|waiting|unfulfilled|not (yet )?(delivered|billed))\b", re.I)
_LIST = r"(list|show|give|see|all|every|our|who are|names? of|how many)"
_CUSTOMERS = re.compile(r"\b" + _LIST + r"\b.*\bcustomers?\b|\bcustomers?\b.*\b(list|names)\b", re.I)
_SUPPLIERS = re.compile(r"\b" + _LIST + r"\b.*\bsuppliers?\b|\bsuppliers?\b.*\b(list|names)\b", re.I)
_ITEMS = re.compile(r"\b" + _LIST + r"\b.*\b(items|products)\b|\b(items|products)\b.*\b(list|names)\b", re.I)
_PO = re.compile(r"\b(purchase orders?|pos)\b", re.I)
_SO = re.compile(r"\b(sales orders?|open orders?|orders? (still )?to (deliver|bill))\b", re.I)
_PAYMENTS = re.compile(r"\b(payments?|paid us|received from|money (we )?(received|paid)|collections?)\b", re.I)
_PAID_OUT = re.compile(r"\b(paid out|we paid|to suppliers|made to|supplier payments?|payments? (we )?made)\b", re.I)
_TAX = re.compile(r"\b(tax|taxes|vat)\b", re.I)
_TREND = re.compile(r"\b(trend|trending|month by month|monthly|each month|by month)\b", re.I)
_SUPERLATIVE = re.compile(r"\b(highest|largest|biggest|top|most|greatest|main)\b", re.I)
_PNL = re.compile(r"\b(profit|loss|p\s*&\s*l|p\s+and\s+l|profit and loss)\b", re.I)
_PERIOD_WORDS = (
    (r"\btoday\b", "today"), (r"\blast month\b", "last_month"), (r"\bthis month\b|\bmonth to date\b|\bmtd\b", "this_month"),
    (r"\bthis quarter\b", "this_quarter"), (r"\bthis year\b|\bytd\b|\byear to date\b", "this_year"),
    (r"\blast 30 days\b|\bpast 30 days\b", "last_30_days"),
)

Call = Callable[[str, dict], tuple[bool, str]]  # (tool name, args) -> (ok, text)


def _period(task: str) -> str | None:
    for pat, name in _PERIOD_WORDS:
        if re.search(pat, task, re.I):
            return name
    return None


def _money(v, cur: str) -> str:
    try:
        return f"{cur} {float(v):,.0f}"
    except (TypeError, ValueError):
        return f"{cur} 0"


def _sum(items: list[dict], get) -> str:
    """The total of get(item) over items, per currency ("NGN 1,000" or "NGN 1,000 and USD 5")."""
    by: dict[str, float] = {}
    for d in items:
        by[d.get("currency", "")] = by.get(d.get("currency", ""), 0.0) + float(get(d) or 0)
    return " and ".join(_money(v, c) for c, v in by.items()) or _money(0, "")


_YESNO = re.compile(r"^\s*(are|is|do|does|did|have|has|can|will)\b|\bour making\b|\bmaking (a )?(profit|loss)\b", re.I)


def _company_filter(task: str, names: list[str]) -> list[str]:
    low = task.lower()
    hit = [n for n in names if n.lower() in low]
    return hit or names


_VOCAB = ("customers", "customer", "suppliers", "supplier", "items", "products", "payments", "payment", "receivables", "payables", "invoices",
          "invoice", "profit", "sales", "orders", "stock", "inventory", "balance", "monthly", "taxes", "creditors", "debtors")


def _fix_typos(task: str) -> str:
    """'list all customets' -> 'list all customers': a word that is nearly one of the words the shortcuts know is read as that word."""
    import difflib

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 6 or any(v.startswith(w.lower()) for v in _VOCAB):
            return w
        near = difflib.get_close_matches(w.lower(), _VOCAB, n=1, cutoff=0.85)
        return near[0] if near else w

    return re.sub(r"[A-Za-z]+", fix, task)


def fast_answer(task: str, call: Call, today: date | None = None) -> tuple[str, str] | None:
    """(agent id, markdown reply) when the question is a plain sales or profit-and-loss question, else None."""
    task = (task or "").strip()
    today = today or date.today()
    from .analysis import analysis_answer

    got = analysis_answer(task, call, today)  # a request to analyse performance: a worked report, whatever its length
    if got is not None:
        return got
    if not task or len(task) > 200:
        return None
    task = _fix_typos(task)
    if _WRITES.search(task):
        return None
    from .app_facts import app_answer
    from .fast_schema import schema_answer

    got = app_answer(task)  # how a DocType or an app works (links, roles, naming, hooks, reports): worded from the extracted definitions
    if got is None:
        got = schema_answer(task, call)
    if got is not None:
        return got
    got = _ranking_report(task, call, today)  # best / worst product or customer by sales
    if got is not None:
        return got
    if not _SALES.search(task):
        got = _ledger_report(task, call, today)
        if got is not None:
            return got
    if not _NOT_PLAIN.search(task):
        got = _plain_report(task, call)
        if got is not None:
            return got
    if _SALES.search(task) and not _PNL.search(task) and not _COMPLEX.search(task):
        period = _period(task) or "this_year"
        ok, text = call("selling__sales_summary", {"period": period})
        if not ok:
            return None
        return "selling", _sales_reply(json.loads(text), period)
    if _PNL.search(task) and not _SALES.search(task) and not _COMPLEX.search(task.replace("profit and loss", "")):
        period = _period(task) or "this_year"
        start, end = period_dates(period, today)
        ok, text = call("accounts__list_companies", {})
        if not ok:
            return None
        names = [c["name"] for c in json.loads(text)]
        rows, quiet = [], []
        for name in _company_filter(task, names):
            ok, text = call("accounts__profit_and_loss", {"company": name, "from_date": str(start), "to_date": str(end)})
            if not ok:
                return None
            d = json.loads(text)
            (rows if (d.get("income") or d.get("expenses")) else quiet).append(d)
        extra = _chain(call, task, names, {"ar": ("accounts__aging", {"kind": "receivable"}), "cash": ("accounts__cash_position", {})}) if rows else {}
        return "accounts", _pnl_reply(rows, quiet, period, start, end, task, extra)
    return None


def _chain(call: Call, task: str, names: list[str], wants: dict[str, tuple[str, dict]]) -> dict[str, list[dict]]:
    """Extra tool calls whose results back a claim in the answer. A failed call is left out: the main answer never depends on one."""
    out: dict[str, list[dict]] = {}
    for key, (tool, extra) in wants.items():
        try:
            got = _run(call, tool, task, names, extra)
        except Exception:  # noqa: BLE001 - evidence is optional
            got = None
        if got and got[0]:
            out[key] = got[0]
    return out


def _extra(call: Call, tool: str, args: dict) -> list[dict] | None:
    """An optional extra report (per-company dicts), or None when the call failed: evidence never breaks the answer."""
    try:
        ok, text = call(tool, args)
        return _items(json.loads(text)) if ok else None
    except Exception:  # noqa: BLE001
        return None


def _label(period: str) -> str:
    return period.replace("_", " ")


def _sales_reply(d: dict, period: str) -> str:
    rows = d.get("companies") or []
    head = f"**Sales, {_label(period)}** ({d.get('from')} to {d.get('to')})"
    if not rows:
        other = d.get("sales_in_other_periods")
        if other:
            cur = ""
            return (head + f"\n\nNo sales invoices were posted in this period, but the ERP holds {other.get('invoices')} submitted sales invoices "
                    f"({other.get('net_sales'):,.0f} net) between {other.get('first_invoice')} and {other.get('last_invoice')}. Ask for this year to see them.")
        return head + "\n\nNo sales invoices were posted in this period."
    count = sum(int(r.get("invoices") or 0) for r in rows)
    lead = f"Net sales {_label(period)}: {_sum(rows, lambda r: r.get('net_sales'))} from {count} invoice{'' if count == 1 else 's'}."
    lines = [lead, "", head, "", "| Company | Invoices | Net sales | Returns | Orders booked |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        cur = r.get("currency", "")
        lines.append(f"| {r['company']} | {int(r.get('invoices') or 0)} | {_money(r.get('net_sales'), cur)} | "
                     f"{_money(r.get('returns'), cur)} | {int(r.get('orders_booked') or 0)} ({_money(r.get('orders_value'), cur)}) |")
    quiet = d.get("no_activity_in_period") or []
    if quiet:
        lines += ["", "No activity: " + ", ".join(quiet) + "."]
    lines += ["", "Net of tax; returns are credit notes."]
    return "\n".join(lines) + reading.block(reading.sales(rows)) + reading.sales_close(rows)


def _pnl_reply(rows: list[dict], quiet: list[dict], period: str, start: date, end: date, question: str = "", evidence: dict | None = None) -> str:
    head = f"**Profit and loss, {_label(period)}** ({start} to {end})"
    if not rows:
        return head + "\n\nNo income or expenses were posted in this period."
    net = _sum(rows, lambda d: d.get("net_profit"))
    profit = sum(float(d.get("net_profit") or 0) for d in rows) >= 0
    if question and _YESNO.search(question):
        lead = _verdict(question, profit) + f" Net {'profit' if profit else 'loss'} of {net} {_label(period)}."
    else:
        lead = f"Net {'profit' if profit else 'loss'} {_label(period)}: {net} (income {_sum(rows, lambda d: d.get('income'))}, expenses {_sum(rows, lambda d: d.get('expenses'))})."
    lines = [lead, "", head, "", "| Company | Income | Expenses | Net profit | Margin |", "|---|---:|---:|---:|---:|"]
    for d in rows:
        cur = d.get("currency", "")
        m = d.get("margin_pct")
        lines.append(f"| {d['company']} | {_money(d.get('income'), cur)} | {_money(d.get('expenses'), cur)} | "
                     f"{_money(d.get('net_profit'), cur)} | {'' if m is None else f'{m}%'} |")
    for d in rows:
        inc, exp = (d.get("top_income_accounts") or [None])[0], (d.get("top_expense_accounts") or [None])[0]
        if inc or exp:
            cur = d.get("currency", "")
            bits = ([f"largest income {inc['account']} ({_money(inc['amount'], cur)})"] if inc else []) + ([f"largest expense {exp['account']} ({_money(exp['amount'], cur)})"] if exp else [])
            lines += ["", f"{d['company']}: " + ", ".join(bits) + "."]
    notes = _pnl_reading(rows)
    chained = reading.pnl_evidence(rows, (evidence or {}).get("ar"), (evidence or {}).get("cash"))
    if chained:
        notes = [n for n in notes if not n.startswith("This is the ledger's accrual view")] + chained
    if notes:
        lines += ["", "**What this shows**", ""] + [f"- {n}" for n in notes]
    lines += [reading.pnl_close(rows)] if reading.pnl_close(rows) else []
    if quiet:
        lines += ["", "Companies with no postings in this period: " + ", ".join(d["company"] for d in quiet) + "."]
    return "\n".join(lines)


_LOSS_Q = re.compile(r"\b(loss|losses|losing|deficit|negative|red|unprofitable|in the red)\b", re.I)


def _verdict(question: str, profit: bool) -> str:
    """Answer the question that was asked: 'are we running at a loss?' is answered No when the books show a profit."""
    if _LOSS_Q.search(question):
        return "No, we are not running at a loss." if profit else "Yes, we are running at a loss."
    return "Yes, we are making a profit." if profit else "No, we are not making a profit: we are running at a loss."


def _pnl_reading(rows: list[dict]) -> list[str]:
    """What the figures say, worked out from them: margin, how the costs are made up, and what the books may be missing."""
    out: list[str] = []
    for d in rows:
        cur, inc, exp = d.get("currency", ""), float(d.get("income") or 0), float(d.get("expenses") or 0)
        net = float(d.get("net_profit") if d.get("net_profit") is not None else inc - exp)
        if not inc:
            continue
        who = f"{d['company']}: " if len(rows) > 1 else ""
        sentence = f"costs take {exp / inc:.0%} of income, so the business keeps {net / inc:.0%} of what it sells as profit." if net >= 0 else f"costs take {exp / inc:.0%} of income, so every sale loses {abs(net) / inc:.0%} of its value after costs."
        out.append(who + sentence if who else sentence[0].upper() + sentence[1:])
        top_exp = (d.get("top_expense_accounts") or [{}])[0]
        accounts = d.get("top_expense_accounts") or []
        if len(accounts) <= 1 and top_exp.get("account") and exp and float(top_exp.get("amount") or 0) >= 0.95 * exp:
            out.append(f"{who}The only cost posted is `{top_exp['account']}`. No payroll, rent or other running costs appear, so the profit is probably "
                       "overstated: check that those expenses are being booked.")
        elif top_exp.get("amount") and exp and float(top_exp["amount"]) / exp > 0.7:
            out.append(f"{who}`{top_exp['account']}` is {float(top_exp['amount']) / exp:.0%} of all costs: the figure that moves the result most.")
        if net < 0:
            out.append(f"{who}The loss is {abs(net) / inc:.0%} of income; compare month by month to see whether it is one bad period or a trend.")
    if out:
        out.append("This is the ledger's accrual view: sales not yet paid count as income. Ask who owes us money to see how much of the profit is still uncollected.")
    return out


# --------------------------------------------------------------------------- plain reports: cash, receivables, stock, orders


def _items(d: dict) -> list[dict]:
    return d["companies"] if isinstance(d.get("companies"), list) else [d]


def _run(call: Call, tool: str, task: str, names: list[str], extra: dict | None = None):
    """The tool's per-company results (the site answers for every company when none is named), or None on a failure."""
    args = dict(extra or {})
    named = [n for n in names if n.lower() in task.lower()]
    if len(named) == 1:
        args["company"] = named[0]
    ok, text = call(tool, args)
    if not ok:
        return None
    d = json.loads(text)
    return _items(d), d.get("no_data_for") or []


_NUMERIC = re.compile(r"^([A-Z]{3} )?-?[\d,]+(\.\d+)?%?$")


def _table(head: str, cols: list[str], rows: list[list[str]], quiet: list[str], foot: str = "", lead: str = "") -> str:
    lines = ([lead, ""] if lead else []) + [head, "", "| " + " | ".join(cols) + " |", "|" + "|".join("---:" if rows and all(_NUMERIC.match(r[i]) for r in rows) else "---" for i in range(len(cols))) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    if quiet:
        lines += ["", "No records yet for: " + ", ".join(quiet) + "."]
    if foot:
        lines += ["", foot]
    return "\n".join(lines)


def _plain_report(task: str, call: Call) -> tuple[str, str] | None:
    """Cash, receivables / payables, stock value and order status: one tool call, worded in code."""
    if not (_RECEIVABLE.search(task) or _PAYABLE.search(task) or _SINV.search(task)):
        for rx, tool, key, label, cols in (
            (_CUSTOMERS, "selling__list_customers", "customers", "customers", ("customer_name", "customer_group", "territory")),
            (_SUPPLIERS, "buying__list_suppliers", "suppliers", "suppliers", ("supplier_name", "supplier_group", "country")),
            (_ITEMS, "stock__list_items", "items", "items", ("item_code", "item_name", "qty", "uom", "rate")),
        ):
            if rx.search(task):
                return _master_list(call, tool, key, label, cols)
    if _SINV.search(task) and not _SO.search(task) and not _PO.search(task):
        return _invoice_details(task, call, "sales")
    kinds = [k for k, rx in (("cash", _CASH), ("ar", _RECEIVABLE), ("ap", _PAYABLE), ("stock", _STOCK), ("po", _PO), ("so", _SO)) if rx.search(task)]
    if len(kinds) != 1 or (kinds[0] == "cash" and _SALES.search(task)):
        return None
    kind = kinds[0]
    ok, text = call("accounts__list_companies", {})
    if not ok:
        return None
    names = [c["name"] for c in json.loads(text)]

    if kind == "cash":
        got = _run(call, "accounts__cash_position", task, names)
        if got is None:
            return None
        items, quiet = got
        rows = [[d["company"], _money(d.get("total"), d.get("currency", "")), ", ".join(f"{a['account']} {_money(a['balance'], d.get('currency', ''))}" for a in d.get("accounts", [])[:4])] for d in items]
        if not rows:
            return "accounts", "There are no cash or bank balances in the ledger yet."
        total = sum(float(d.get("total") or 0) for d in items)
        lead = f"Cash and bank total: {_sum(items, lambda d: d.get('total'))}" + (" (overdrawn)." if total < 0 else ".")
        foot = "A negative balance means more has been paid out of the account than has been received into it." if total < 0 else ""
        more = _chain(call, task, names, {"ar": ("accounts__aging", {"kind": "receivable"}), "ap": ("accounts__aging", {"kind": "payable"})})
        return "accounts", _table(f"**Cash and bank position** (as of {items[0].get('as_of')})", ["Company", "Total", "Accounts"], rows, quiet, foot, lead) + reading.block(reading.cash(items) + reading.cash_evidence(items, more.get("ar"), more.get("ap"))) + reading.cash_close(items)

    if kind in ("ar", "ap"):
        got = _run(call, "accounts__aging", task, names, {"kind": "receivable" if kind == "ar" else "payable"})
        if got is None:
            return None
        items, quiet = got
        who = "customers owe us" if kind == "ar" else "we owe suppliers"
        if not items:
            return "accounts", f"Nothing is outstanding: no {'receivables' if kind == 'ar' else 'payables'} on the books."
        owed, late = _sum(items, lambda d: d.get("total_outstanding")), _sum(items, lambda d: d.get("overdue"))
        zero = _money(0, items[0].get("currency", ""))
        ranked = sorted(((p, d) for d in items for p in (d.get("top_customers") or d.get("top_suppliers") or [])), key=lambda t: -float(t[0].get("outstanding") or 0))
        total = sum(float(d.get("total_outstanding") or 0) for d in items)
        who_word = "customer" if kind == "ar" else "supplier"
        ages = [p.get("oldest_days_overdue") or 0 for p, _ in ranked]
        foot = f"The oldest unpaid invoice is {max(ages)} days past its due date." if ages and max(ages) else ""
        bullets = "\n".join(f"- `{p['name']}`: {_money(p['outstanding'], d.get('currency', ''))}"
                            + (f" ({float(p['outstanding']) / total:.0%} of the total)" if total else "")
                            + (f", {p['oldest_days_overdue']} days overdue" if p.get("oldest_days_overdue") else "") for p, d in ranked[:5])
        if ranked and _SUPERLATIVE.search(task):
            top, d = ranked[0]
            verb = "owes us" if kind == "ar" else "is owed by us"
            lead = (f"Your {'highest' if kind == 'ar' else 'largest'} {'debtor' if kind == 'ar' else 'creditor'} is **{top['name']}**, which {verb} "
                    f"**{_money(top['outstanding'], d.get('currency', ''))}**" + (f" ({float(top['outstanding']) / total:.0%} of the {owed} total)" if total else "") + ".")
            if top.get("oldest_days_overdue"):
                lead += f" Its oldest invoice is {top['oldest_days_overdue']} days past due."
            return "accounts", lead + (f"\n\n**Next largest {who_word}s**\n" + "\n".join(bullets.splitlines()[1:]) if len(ranked) > 1 else "") + reading.block(reading.aging(items, kind) + reading.aging_evidence(items, kind, _chain(call, task, names, {"cash": ("accounts__cash_position", {})}).get("cash"))) + reading.aging_close(items, kind)
        lead = f"{'Customers owe us' if kind == 'ar' else 'We owe suppliers'} {owed}" + (f", of which {late} is overdue." if late != zero else ", none of it overdue.")
        rows = [[d["company"], _money(d.get("total_outstanding"), d.get("currency", "")), _money(d.get("overdue"), d.get("currency", ""))] for d in items]
        out = _table(f"**Outstanding: what {who}** (as of {items[0].get('as_of')})", ["Company", "Outstanding", "Overdue"], rows, quiet, "", lead)
        return "accounts", out + (f"\n\n**Largest {who_word}s**\n{bullets}" if bullets else "") + (f"\n\n{foot}" if foot else "") + reading.block(reading.aging(items, kind) + reading.aging_evidence(items, kind, _chain(call, task, names, {"cash": ("accounts__cash_position", {})}).get("cash"))) + reading.aging_close(items, kind)

    if kind == "stock":
        got = _run(call, "stock__stock_value_by_warehouse", task, names)
        if got is None:
            return None
        items, quiet = got
        rows = []
        for d in items:
            cur = d.get("currency", "")
            for r in d.get("rows", []):
                rows.append([d["company"], r["warehouse"], _money(r["value"], cur), f"{r['qty']:,.0f}"])
        if not rows:
            return "stock", "There is no stock on hand in any warehouse."
        lead = f"Stock on hand is worth {_sum(items, lambda d: sum(r['value'] for r in d.get('rows', [])))}."
        return "stock", _table("**Stock value by warehouse**", ["Company", "Warehouse", "Value", "Quantity"], rows, quiet, lead=lead) + reading.block(reading.stock(items)) + reading.static_close("stock")

    if kind == "po":
        got = _run(call, "buying__purchase_orders_by_status", task, names)
        if got is None:
            return None
        items, quiet = got
        rows = [[d["company"], r["status"], str(r["orders"]), _money(r["value"], d.get("currency", ""))] for d in items for r in d.get("rows", [])]
        if not rows:
            return "buying", "There are no purchase orders in this period."
        n = sum(r["orders"] for d in items for r in d.get("rows", []))
        lead = f"{n} purchase order{'' if n == 1 else 's'} worth {_sum(items, lambda d: sum(r['value'] for r in d.get('rows', [])))} in total."
        return "buying", _table(f"**Purchase orders by status** ({items[0].get('from')} to {items[0].get('to')})", ["Company", "Status", "Orders", "Value"], rows, quiet, lead=lead) + reading.block(reading.by_status(items, "purchase")) + reading.static_close("status")

    if _OPEN.search(task):
        return _open_orders(task, call, names)
    got = _run(call, "selling__orders_by_status", task, names)
    if got is None:
        return None
    items, quiet = got
    rows = [[d["company"], r["status"], str(r["orders"]), _money(r["value"], d.get("currency", ""))] for d in items for r in d.get("rows", [])]
    if not rows:
        return "selling", "There are no sales orders in this period."
    n = sum(r["orders"] for d in items for r in d.get("rows", []))
    lead = f"{n} sales order{'' if n == 1 else 's'} worth {_sum(items, lambda d: sum(r['value'] for r in d.get('rows', [])))} in total."
    return "selling", _table(f"**Sales orders by status** ({items[0].get('from')} to {items[0].get('to')})", ["Company", "Status", "Orders", "Value"], rows, quiet, "", lead) + reading.block(reading.by_status(items, "sales")) + reading.static_close("status")


def _order_rows(items: list[dict]) -> list[list[str]]:
    rows = []
    for d in items:
        cur = d.get("currency", "")
        for r in d.get("rows", []):
            rows.append([d["company"], r["sales_order"], r["customer"], str(r["date"]), _money(r["value"], cur),
                         f"{float(r.get('per_delivered') or 0):.0f}%", f"{float(r.get('per_billed') or 0):.0f}%", r["status"]])
    return rows


_ORDER_COLS = ["Company", "Order", "Customer", "Date", "Value", "Delivered", "Billed", "Status"]


def _open_orders(task: str, call: Call, names: list[str]) -> tuple[str, str] | None:
    """Which sales orders are still open: the open ones, or, when there are none, why (what state they are in) and the orders themselves."""
    got = _run(call, "selling__open_orders", task, names, {"limit": 25})
    if got is None:
        return None
    items, quiet = got
    rows = _order_rows(items)
    meaning = "Open means submitted but not yet fully delivered or billed."
    if rows:
        lead = f"{len(rows)} sales order{'' if len(rows) == 1 else 's'} still open, worth {_sum(items, lambda d: sum(r['value'] for r in d.get('rows', [])))}."
        return "selling", _table("**Open sales orders**", _ORDER_COLS, rows, quiet, meaning, lead) + reading.block(reading.open_orders(items)) + reading.static_close("orders")
    status = _run(call, "selling__orders_by_status", task, names)
    recent = _run(call, "selling__recent_sales_orders", task, names, {"limit": 25})
    if status is None or recent is None or not any(d.get("rows") for d in status[0]):
        return "selling", "There are no sales orders in the ERP yet, so none are open."
    states = {}
    for d in status[0]:
        for r in d.get("rows", []):
            states[r["status"]] = states.get(r["status"], 0) + r["orders"]
    total = sum(states.values())
    if set(states) == {"Completed"}:
        why = f"all {total} are Completed (delivered and billed in full)"
    else:
        why = ", ".join(f"{n} {k}" for k, n in states.items())
    lead = f"None of your sales orders are open: {why}."
    return "selling", _table(f"**Your {'sales orders' if total != 1 else 'sales order'}** (newest first)", _ORDER_COLS, _order_rows(recent[0]), recent[1], meaning, lead)


def _invoice_details(task: str, call: Call, kind: str) -> tuple[str, str] | None:
    """One row per submitted invoice (newest first), from the ledger tool that lists them."""
    ok, text = call("accounts__list_companies", {})
    if not ok:
        return None
    names = [c["name"] for c in json.loads(text)]
    got = _run(call, "accounts__find_invoices", task, names, {"kind": kind, "limit": 25})
    if got is None:
        return None
    items, quiet = got
    rows = []
    for d in items:
        cur = d.get("currency", "")
        for r in d.get("invoices", []):
            rows.append([d["company"], r["invoice"], r["party"], r["date"], _money(r["total"], cur), _money(r["outstanding"], cur), r["status"]])
    if not rows:
        return "accounts", "There are no submitted sales invoices."
    foot = "Newest first, up to 25 per company." if len(rows) >= 25 else ""
    lead = (f"{len(rows)} sales invoice{'' if len(rows) == 1 else 's'}, {_sum(items, lambda d: sum(r['total'] for r in d.get('invoices', [])))} in total; "
            f"{_sum(items, lambda d: sum(r['outstanding'] for r in d.get('invoices', [])))} still unpaid.")
    return "accounts", _table(f"**Sales invoices** ({len(rows)})", ["Company", "Invoice", "Customer", "Date", "Total", "Outstanding", "Status"], rows, quiet, foot, lead) + reading.block(reading.invoices(items)) + reading.static_close("invoices")


def _master_list(call: Call, tool: str, key: str, label: str, cols: tuple[str, ...]) -> tuple[str, str] | None:
    """The customers / suppliers / items: a count, then names with their group (nothing private)."""
    ok, text = call(tool, {"limit": 50})
    if not ok:
        return None
    d = json.loads(text)
    agent = tool.split("__")[0]
    rows = d.get(key) or []
    if not rows:
        return agent, f"There are no {label} in the ERP yet."
    total = int(d.get("count") or len(rows))
    lead = f"You have {total} {label if total != 1 else label.rstrip('s')}" + (f"; the first {len(rows)} are listed." if total > len(rows) else ".")
    head = [c.replace("_", " ").capitalize() for c in cols]
    from .render import _plain_cell

    body = [[_plain_cell(r.get(c)) for c in cols] for r in rows]
    note = str(d.get("note") or "").split(" Say how many")[0]
    return agent, _table(f"**{label.capitalize()}**", head, body, [], f"*{note}*" if note else "", lead)


def _ledger_report(task: str, call: Call, today: date) -> tuple[str, str] | None:
    """Payments, tax and the monthly trend: one tool call each, worded in code."""
    if _TREND.search(task) and not _TAX.search(task):
        tool, extra = "accounts__monthly_trend", {}
    elif _TAX.search(task) and not _PNL.search(task):
        tool, extra = "accounts__tax_summary", {}
    elif _PAYMENTS.search(task) and not _SINV.search(task):
        tool, extra = "accounts__find_payments", {"kind": "pay" if _PAID_OUT.search(task) else "receive", "limit": 15}
    else:
        return None
    period = _period(task) or "this_year"
    start, end = period_dates(period, today)
    ok, text = call("accounts__list_companies", {})
    if not ok:
        return None
    names = [c["name"] for c in json.loads(text)]
    got = _run(call, tool, task, names, {**extra, "from_date": str(start), "to_date": str(end)})
    if got is None:
        return None
    items, quiet = got
    when = _label(period)
    if tool.endswith("monthly_trend"):
        body = [[d["company"], m["month"], _money(m["income"], d["currency"]), _money(m["expenses"], d["currency"]), _money(m["profit"], d["currency"])]
                for d in items for m in d.get("months", [])]
        if not body:
            return "accounts", f"There is no income or expense activity {when} yet."
        lead = "; ".join(f"{d['company']}: best month {d['best_month']}, weakest {d['worst_month']}" for d in items if d.get("best_month")) + "."
        return "accounts", _table(f"**Income, expenses and profit by month, {when}**", ["Company", "Month", "Income", "Expenses", "Profit"], body, quiet, "", lead) + reading.block(reading.trend(items)) + reading.static_close("trend")
    if tool.endswith("tax_summary"):
        body = [[d["company"], _money(d["tax_charged_on_sales"], d["currency"]), _money(d["tax_paid_on_purchases"], d["currency"]), _money(d["net_tax_owed"], d["currency"])]
                for d in items]
        if not body:
            return "accounts", f"There are no invoices {when}, so no tax figures yet."
        owed = sum(float(d["net_tax_owed"]) for d in items)
        lead = f"Net tax {when}: {_sum(items, lambda d: d['net_tax_owed'])}" + (" owed to the tax authority." if owed > 0 else " (nothing owed).")
        return "accounts", _table(f"**Tax {when}**", ["Company", "Charged on sales", "Paid on purchases", "Net owed"], body, quiet,
                                  "Taken from submitted invoices; if tax shows 0, no tax rates were applied on them.", lead) + reading.block(reading.tax(items)) + reading.static_close("tax")
    rows = [[d["company"], p["posting_date"], str(p.get("party_name") or "-"), str(p.get("mode_of_payment") or "-"), _money(p["amount"], d["currency"])]
            for d in items for p in d.get("payments", [])]
    way = "received from customers" if extra["kind"] == "receive" else "made to suppliers"
    if not rows:
        return "accounts", f"No payments {way} {when}."
    lead = f"Payments {way} {when}: {_sum(items, lambda d: d.get('total_listed'))}."
    return "accounts", _table(f"**Payments {way}, {when} (newest first)**", ["Company", "Date", "Party", "Mode", "Amount"], rows, quiet, "", lead) + reading.block(reading.payments(items, extra["kind"] == "receive")) + reading.static_close("payments")


_ITEMS = re.compile(r"\b(products?|items?|goods|skus?)\b", re.I)
_CUSTOMERS = re.compile(r"\b(customers?|clients?|buyers?)\b", re.I)
_BEST = re.compile(r"\b(best|top|highest|biggest|largest|strongest|leading)\b", re.I)
_WORST = re.compile(r"\b(worst|worse|weakest|lowest|poorest|smallest|bottom|underperforming|poorly)\b", re.I)
_NOT_RANKING = re.compile(r"\b(owe|owes|owed|unpaid|outstanding|overdue|debt|debts|debtors?|creditors?|receivables?|payables?|suppliers?|vendors?|purchases?|buying|stock|inventory|quantity on hand)\b", re.I)
_CONTRIB = re.compile(r"\b(contribut\w*|share of|breakdown|break down|how much (does|did|do) each|each (customer|client|product|item)|every (customer|client|product|item)|by (customer|client|product|item)|per (customer|client|product|item))\b", re.I)
_RANK_LIMIT = 3


def _ranking_report(task: str, call: Call, today: date) -> tuple[str, str] | None:
    """The best and/or worst product or customer by sales: one or two tool calls per subject, the tables worded in code (no model)."""
    from .render import render

    items, customers = bool(_ITEMS.search(task)), bool(_CUSTOMERS.search(task))
    best, worst = bool(_BEST.search(task)), bool(_WORST.search(task))
    contrib = bool(_CONTRIB.search(task)) and not (best or worst)
    if contrib and (items or customers):
        best = True  # a breakdown is the whole ranking, largest first
    if not (items or customers) or not (best or worst) or _NOT_RANKING.search(task):
        return None
    period = _period(task)
    dates = {}
    if period:
        start, end = period_dates(period, today)
        dates = {"from_date": str(start), "to_date": str(end)}
    orders = (["best"] if best else []) + (["worst"] if worst else [])
    limit = 25 if contrib else _RANK_LIMIT if len(orders) > 1 else 5
    parts: list[str] = []
    for tool, args in ((("selling__item_sales_ranking", {}),) if items else ()) + ((("accounts__top_parties", {"party": "customer"}),) if customers else ()):
        got: dict[str, tuple[str, dict]] = {}
        for order in orders:
            ok, text = call(tool, {**args, **dates, "order": order, "limit": limit})
            if not ok:
                return None
            got[order] = (text, json.loads(text))
        if len(orders) == 2 and _overlap(tool, got["best"][1], got["worst"][1]):
            # Few records: the two ends meet. Show the whole ranking once instead of the same rows twice.
            ok, text = call(tool, {**args, **dates, "order": "best", "limit": 25})
            if not ok:
                return None
            got = {"best": (text, json.loads(text))}
        for text, data in got.values():
            table = render(tool, text)
            if table is None:
                return None
            if len(orders) == 2 and len(got) == 1:
                rows = [r for d in _items(data) for r in d.get("rows", [])]
                label = "name" if tool.endswith("top_parties") else "item_name"
                table += f"\n\nBest: **{rows[0][label]}**; weakest: **{rows[-1][label]}**" + ("" if rows[-1][label].endswith(".") else ".") if len(rows) > 1 else ""
            parts.append(table)
        if contrib:
            rows_all = [r for d in _items(got["best"][1]) for r in d.get("rows", [])]
            share = reading.contribution(tool.endswith("item_sales_ranking"), rows_all, next((d.get("currency", "") for d in _items(got["best"][1])), ""))
            if share:
                parts.append(share)
        notes = _ranking_reading(tool, got) + _ranking_chain(call, tool, got, dates)
        if notes:
            parts.append("**What this shows**\n\n" + "\n".join(f"- {n}" for n in notes) + _ranking_close(tool, got))
    return ("selling" if items else "accounts"), "\n\n".join(parts)


def _ranking_reading(tool: str, got: dict[str, tuple[str, dict]]) -> list[str]:
    """What a ranking says beyond the order: the gap between the ends, volume against value, how much is still unpaid."""
    is_item = tool.endswith("item_sales_ranking")
    ends = {o: [r for d in _items(data) for r in d.get("rows", [])] for o, (_, data) in got.items()}
    order = "best" if "best" in got else "worst"
    rows = ends.get(order, [])
    if not rows:
        return []
    cur = next((d.get("currency", "") for d in _items(got[order][1])), "")
    key, value = ("item_name", "sales") if is_item else ("name", "total")
    top, last = rows[0], (ends["worst"][0] if "worst" in ends and ends["worst"] and order == "best" else rows[-1])
    if order == "worst":
        top, last = rows[-1], rows[0]  # the strongest of the weakest, and the weakest: the gap is read from the top down
    out: list[str] = []
    if len(got) == 1 and order == "best" and len(rows) > 1:
        total = sum(float(r.get(value) or 0) for r in rows)
        if total:
            out.append(f"**{top[key]}** brings in {float(top.get(value) or 0) / total:.0%} of all {'product' if is_item else 'customer'} sales"
                       + (f"; the top three together bring {sum(float(r.get(value) or 0) for r in rows[:3]) / total:.0%}." if len(rows) > 3 else "."))
    if top is not last and float(last.get(value) or 0) > 0:
        out.append(f"**{top[key]}** earns {float(top.get(value) or 0) / float(last.get(value)):.1f} times what **{last[key]}** earns "
                   f"({_money(float(top.get(value) or 0), cur)} against {_money(float(last.get(value) or 0), cur)}).")
    if is_item:
        by_qty = max(rows, key=lambda r: float(r.get("qty") or 0))
        if by_qty is not top and by_qty.get("qty"):
            out.append(f"By volume **{by_qty[key]}** leads ({by_qty['qty']:g} units): a cheaper product that moves more, so the best seller by value is not the best by quantity.")
        out.append("Only products that sold in the period are ranked; a product with no sales does not appear, so the real weakest line may be one not listed.")
    else:
        owed = [(r, float(r.get("outstanding") or 0)) for r in rows if float(r.get("outstanding") or 0) > 0]
        if owed:
            r, amount = max(owed, key=lambda t: t[1])
            out.append(f"**{r[key]}** has the most unpaid ({_money(amount, cur)}): a strong customer on paper, but cash not yet collected.")
        else:
            out.append("None of these customers owes anything on these invoices.")
    return out


def _ranking_chain(call: Call, tool: str, got: dict[str, tuple[str, dict]], dates: dict) -> list[str]:
    """The ranked products read against stock on hand, or the ranked customers against what they owe and have on order."""
    is_item = tool.endswith("item_sales_ranking")
    ends = {o: [r for d in _items(data) for r in d.get("rows", [])] for o, (_, data) in got.items()}
    cur = next((d.get("currency", "") for _, (_, data) in got.items() for d in _items(data)), "")
    if is_item:
        return reading.ranking_evidence(True, ends, cur, stock=_extra(call, "stock__top_items_by_value", {"limit": 50}))
    return reading.ranking_evidence(False, ends, cur, ar=_extra(call, "accounts__aging", {"kind": "receivable"}),
                                    orders=_extra(call, "selling__open_orders", {"limit": 50}))


def _ranking_close(tool: str, got: dict[str, tuple[str, dict]]) -> str:
    order = "best" if "best" in got else "worst"
    rows = [r for d in _items(got[order][1]) for r in d.get("rows", [])]
    cur = next((d.get("currency", "") for d in _items(got[order][1])), "")
    return reading.ranking_close(tool.endswith("item_sales_ranking"), rows, cur, weakest=order == "worst")


def _overlap(tool: str, a: dict, b: dict) -> bool:
    key = "item_code" if tool.endswith("item_sales_ranking") else "party"
    first = {r[key] for d in _items(a) for r in d.get("rows", [])}
    second = {r[key] for d in _items(b) for r in d.get("rows", [])}
    return bool(first & second)
