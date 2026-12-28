"""A management-style analysis of profit and loss, worked out in code from the ledger's own figures.

The model that serves the agents is too small to reason over a year of figures, and a table is not an analysis. This reads the monthly
trend and the profit-and-loss result, finds what they show (months with and without sales, what the idle months cost, how concentrated
the income is, how heavy the costs are) and writes a report: summary, month table, findings, possible causes, effect, way forward.
Every number comes from the tool results. The causes are stated as hypotheses to check, because the ledger cannot say why.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Callable

from .modules import period_dates

Call = Callable[[str, dict], tuple[bool, str]]

WANTS = re.compile(r"\b(analy[sz]\w*|cfo|way forward|possible causes?|causes?|management (report|presentation)|insights?|diagnos\w*|why|explain|reasons?|driving|behind)\b", re.I)
SUBJECT = re.compile(r"\b(customers?|clients?|buyers?|products?|items?|goods|suppliers?|vendors?|stock|inventory|orders?|invoices?|quotations?|employees?|staff)\b", re.I)  # a question about one of these is not about the whole result
TOPIC = re.compile(r"\b(profit|loss|p\s*&\s*l|income|revenue|sales|expenses?|performance|months?|earnings?)\b", re.I)
_PERIODS = ("this_year", "last_year", "this_quarter", "last_quarter", "this_month", "last_month")


def wants_analysis(task: str) -> bool:
    return bool(WANTS.search(task or "") and TOPIC.search(task or "") and not re.search(r"\b(schema|field|doctype)\b", task or "", re.I)
                and not SUBJECT.search(task or ""))


def _money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}".strip()


def _months(start: date, end: date) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _period(task: str) -> str:
    t = (task or "").lower().replace(" ", "_")
    return next((p for p in _PERIODS if p in t), "this_year")


def _company(d: dict, trend: dict, today: date, evidence: dict | None = None) -> str:
    cur, name = d.get("currency", ""), d.get("company", "")
    by = {m["month"]: m for m in trend.get("months", [])}
    start, end = date.fromisoformat(trend.get("from") or d["from"]), date.fromisoformat(trend.get("to") or d["to"])
    this_month = f"{today.year}-{today.month:02d}"
    rows = []
    for key in _months(start, end):
        m = by.get(key, {})
        inc, exp = float(m.get("income") or 0), float(m.get("expenses") or 0)
        rows.append({"month": key, "income": inc, "expenses": exp, "profit": inc - exp, "partial": key == this_month and end >= today})
    closed = [r for r in rows if not r["partial"]]
    active = [r for r in closed if r["income"] > 0]
    idle = [r for r in closed if r["income"] <= 0]
    income, expenses = float(d.get("income") or 0), float(d.get("expenses") or 0)
    net = float(d.get("net_profit") if d.get("net_profit") is not None else income - expenses)
    margin = (net / income * 100) if income else 0.0
    best = max(rows, key=lambda r: r["income"], default=None)
    idle_cost = sum(r["expenses"] for r in idle)
    top_inc = (d.get("top_income_accounts") or [{}])[0]
    top_exp = (d.get("top_expense_accounts") or [{}])[0]

    def tag(r):
        return "month to date" if r["partial"] else "no sales" if r["income"] <= 0 else "loss" if r["profit"] < 0 else "profit"

    table = ["| Month | Income | Expenses | Profit | Status |", "|---|---:|---:|---:|---|"]
    table += [f"| {r['month']} | {_money(r['income'], cur)} | {_money(r['expenses'], cur)} | {_money(r['profit'], cur)} | {tag(r)} |" for r in rows]

    out = [f"# Profit and loss analysis: {name}", f"_{start} to {end}, {cur}. Figures come from the ledger._", ""]
    out += ["## Executive summary",
            f"- Income **{_money(income, cur)}**, expenses **{_money(expenses, cur)}**, net {'profit' if net >= 0 else 'loss'} **{_money(abs(net), cur)}** ({margin:.1f}% margin).",
            f"- Sales were recorded in **{len(active)}** of {len(closed)} completed months; **{len(idle)}** had no sales"
            + (f" and still carried {_money(idle_cost, cur)} of expenses." if idle and idle_cost else ".")]
    if best and best["income"] and income:
        out.append(f"- The best month, {best['month']}, produced {best['income'] / income:.0%} of all income.")
    out += ["", "## Month by month", *table, "", "## Months of sales and months of no sales"]
    if active:
        avg_inc = sum(r["income"] for r in active) / len(active)
        avg_exp = sum(r["expenses"] for r in active) / len(active)
        out.append(f"- **Sales months** ({', '.join(r['month'] for r in active)}): average income {_money(avg_inc, cur)}, average expenses {_money(avg_exp, cur)}.")
    if idle:
        avg_idle = idle_cost / len(idle)
        out.append(f"- **No-sales months** ({', '.join(r['month'] for r in idle)}): average expenses {_money(avg_idle, cur)} with nothing earned, "
                   f"so {_money(idle_cost, cur)} was spent against zero income.")
    elif closed:
        out.append("- Every completed month had sales.")
    sold_at_loss = [r for r in closed if r["income"] > 0 and r["profit"] < 0]
    if sold_at_loss:
        out.append(f"- {len(sold_at_loss)} month(s) had sales but still made a loss: {', '.join(r['month'] for r in sold_at_loss)}.")

    out += ["", "## What the figures show"]
    if income:
        out.append(f"- Costs take {expenses / income:.0%} of income" + (f"; the largest expense account is `{top_exp['account']}` ({_money(float(top_exp.get('amount') or 0), cur)})." if top_exp.get("account") else "."))
        if top_inc.get("account") and top_inc.get("amount"):
            out.append(f"- `{top_inc['account']}` supplies {float(top_inc['amount']) / income:.0%} of income.")
    if len(active) >= 2:
        spread = max(r["income"] for r in active) / max(min(r["income"] for r in active), 1)
        out.append(f"- Income is uneven: the strongest sales month earned {spread:.1f} times the weakest one that had sales.")
    if not income:
        out.append("- No income is booked in this period.")

    from . import reading

    ev = evidence or {}
    pick = lambda key: [x for x in (ev.get(key) or []) if x.get("company") in (name, None)] if ev.get(key) is not None else None  # noqa: E731
    found, backed = reading.why_evidence(income, cur, pick("ar"), pick("cash"), pick("parties"), pick("items"), pick("orders"))
    if found:
        out += ["", "## Evidence from the other reports", *[f"- {line}" for line in found]]
    out += ["", "## Possible causes to check", "_The ledger shows what happened, not why; the first causes below are backed by the other reports, the rest are the usual explanations for this pattern._"]
    out += backed
    if idle:
        out += ["- **Billing is batched or late.** Invoices posted in bursts leave empty months even when goods or services moved. Compare invoice posting dates with delivery dates.",
                "- **Seasonality or customer ordering cycles.** Check whether the same months were quiet in earlier years.",
                "- **Supply gaps.** Stock-outs or production stoppages in those months stop sales (ask the Stock or Manufacturing agent)."]
    if len(active) and income and best and best["income"] / income > 0.4 and not any("Dependence on one customer" in c for c in backed):
        out.append("- **Dependence on a few large deals or customers.** One month carries a large share of income; ask who the top customers are.")
    if income and expenses / income > 0.75:
        out.append("- **Thin margin.** Cost of sales is high relative to price: review selling prices against purchase and production costs.")
    if idle and idle_cost:
        out.append("- **Fixed costs run regardless of sales.** Salaries, rent and overheads continue in idle months.")
    if len(out) and out[-1].startswith("_") and not backed:
        out.append("- No unusual pattern stands out in these figures.")

    out += ["", "## Effect on the business"]
    if idle_cost:
        out.append(f"- Idle months drained {_money(idle_cost, cur)}, which sales months then have to recover before any profit shows.")
    if net < 0:
        out.append(f"- The period closes at a loss of {_money(abs(net), cur)}, which erodes cash and equity if it continues.")
    elif income:
        out.append(f"- The period closes with {_money(net, cur)} profit, but uneven months make cash planning and supplier payments harder.")
    out.append("- Unpredictable income weakens the case for credit and makes budgets unreliable.")

    out += ["", "## Way forward",
            "1. **Smooth income:** invoice on delivery or on a schedule, and use recurring invoices for repeat customers.",
            "2. **Build the pipeline for quiet months:** ask CRM for the open opportunities and orders still to deliver, and schedule them into the weak months.",
            "3. **Control fixed costs:** list the expenses that continue in no-sales months and decide which can flex.",
            "4. **Protect margin:** compare selling prices with costs for the best-selling items.",
            "5. **Collect what is owed:** ask _who owes us_ and chase the oldest invoices to fund the quiet months.",
            "6. **Review monthly:** set a monthly income and cost target and compare it with this table each month."]
    return "\n".join(out)


def _optional(call: Call, tool: str, args: dict) -> list[dict] | None:
    """Another report's per-company results, or None when it failed: the analysis never depends on it."""
    try:
        ok, text = call(tool, args)
        data = json.loads(text) if ok else None
    except Exception:  # noqa: BLE001
        return None
    if data is None:
        return None
    return data["companies"] if isinstance(data.get("companies"), list) else [data]


def analysis_answer(task: str, call: Call, today: date | None = None) -> tuple[str, str] | None:
    """('accounts', report) for a request to analyse profit, loss or sales over time, else None."""
    if not wants_analysis(task):
        return None
    today = today or date.today()
    start, end = period_dates(_period(task), today)
    ok, text = call("accounts__list_companies", {})
    if not ok:
        return None
    names = [c["name"] for c in json.loads(text)]
    named = [n for n in names if n.lower() in task.lower()]
    reports = []
    when = {"from_date": str(start), "to_date": str(end)}
    evidence = {key: _optional(call, tool, args) for key, (tool, args) in {
        "ar": ("accounts__aging", {"kind": "receivable"}), "cash": ("accounts__cash_position", {}),
        "parties": ("accounts__top_parties", {"party": "customer", "order": "best", "limit": 5, **when}),
        "items": ("selling__item_sales_ranking", {"order": "best", "limit": 5, **when}),
        "orders": ("selling__open_orders", {"limit": 50})}.items()}
    for name in named or names:
        args = {"company": name, "from_date": str(start), "to_date": str(end)}
        ok1, pnl = call("accounts__profit_and_loss", args)
        ok2, trend = call("accounts__monthly_trend", args)
        if not (ok1 and ok2):
            return None
        d, t = json.loads(pnl), json.loads(trend)
        if d.get("income") or d.get("expenses"):
            reports.append(_company(d, t, today, evidence))
    if not reports:
        return "accounts", "There is no income or expense in the ledger for that period, so there is nothing to analyse yet."
    return "accounts", "\n\n---\n\n".join(reports[:3])
