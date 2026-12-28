"""What a report shows, worked out in code from its own figures: the "What this shows" block under each answer.

A table is not an analysis. Each function here takes the tool's result (the same dicts the table is built from), finds what the figures say
(shares, gaps, what is overdue, what is idle, what the books may be missing) and returns short sentences. Every number comes from the
result; causes are stated as things to check, because the ledger cannot say why. An empty list means there is nothing worth saying.
"""
from __future__ import annotations

from datetime import date


def block(notes: list[str]) -> str:
    return ("\n\n**What this shows**\n\n" + "\n".join(f"- {n}" for n in notes)) if notes else ""


def _m(v, cur: str = "") -> str:
    return f"{cur} {float(v or 0):,.0f}".strip()


def _f(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def _who(d: dict, many: bool) -> str:
    return f"{d.get('company', '')}: " if many else ""


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def sales(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for d in rows:
        cur, net, n = d.get("currency", ""), _f(d.get("net_sales")), int(d.get("invoices") or 0)
        who = _who(d, len(rows) > 1)
        if n and net:
            out.append(_cap(f"{who}the average invoice is worth {_m(net / n, cur)} across {n} invoice{'' if n == 1 else 's'}."))
        booked = _f(d.get("orders_value"))
        if booked and booked > net * 1.05:
            out.append(_cap(f"{who}orders worth {_m(booked, cur)} were booked against {_m(net, cur)} invoiced, so about {_m(booked - net, cur)} "
                            f"({(booked - net) / booked:.0%}) is still to be delivered or billed."))
        ret = _f(d.get("returns"))
        if ret and net:
            out.append(_cap(f"{who}returns are {abs(ret) / (net + abs(ret)):.0%} of gross sales: check whether one product or customer causes them."))
    if out:
        out.append("These are net sales on submitted invoices; they say nothing about whether the customers have paid yet.")
    return out


def cash(items: list[dict]) -> list[str]:
    out: list[str] = []
    total = sum(_f(d.get("total")) for d in items)
    for d in items:
        cur, accounts = d.get("currency", ""), d.get("accounts") or []
        who = _who(d, len(items) > 1)
        if len(accounts) > 1 and _f(d.get("total")) > 0:
            top = max(accounts, key=lambda a: _f(a.get("balance")))
            out.append(_cap(f"{who}`{top['account']}` holds {_f(top['balance']) / _f(d['total']):.0%} of the cash: a single point of dependence."))
        negative = [a for a in accounts if _f(a.get("balance")) < 0]
        if negative:
            out.append(_cap(f"{who}{len(negative)} account{'s are' if len(negative) > 1 else ' is'} below zero (`{negative[0]['account']}` {_m(negative[0]['balance'], cur)})."))
    if total < 0:
        out.append("An overdrawn total usually means payments were recorded before the receipts that fund them, bank entries are missing, or the account is genuinely "
                   "overdrawn: reconcile the bank statement against the ledger before relying on this figure.")
    elif total == 0 and items:
        out.append("The balances net to zero: confirm that opening balances and bank receipts have been entered.")
    return out


def aging(items: list[dict], kind: str) -> list[str]:
    """kind is 'ar' (customers owe us) or 'ap' (we owe suppliers)."""
    out: list[str] = []
    party = "customer" if kind == "ar" else "supplier"
    for d in items:
        cur, total, late = d.get("currency", ""), _f(d.get("total_outstanding")), _f(d.get("overdue"))
        who = _who(d, len(items) > 1)
        if not total:
            continue
        if late:
            out.append(_cap(f"{who}{late / total:.0%} of the {_m(total, cur)} is already overdue ({_m(late, cur)})."))
        else:
            out.append(_cap(f"{who}nothing is overdue: every open invoice is still within its terms."))
        parties = d.get("top_customers") or d.get("top_suppliers") or []
        if parties:
            top = max(parties, key=lambda p: _f(p.get("outstanding")))
            share = _f(top.get("outstanding")) / total
            if share >= 0.4:
                out.append(_cap(f"{who}one {party}, **{top['name']}**, accounts for {share:.0%}: " +
                                ("chasing that one account matters more than all the others." if kind == "ar" else "agree its payment schedule first.")))
            days = max((int(p.get("oldest_days_overdue") or 0) for p in parties), default=0)
            if days >= 60:
                out.append(_cap(f"{who}the oldest invoice is {days} days past due" +
                                (": the longer it ages, the less likely it is collected, so escalate it." if kind == "ar" else ": late payment can cost supplier goodwill or early-payment discounts.")))
    if out:
        out.append("Ask for the customer's statement and the invoice list to see exactly which documents make up this figure." if kind == "ar"
                   else "Compare these with the cash position before deciding what to pay first.")
    return out


def stock(items: list[dict]) -> list[str]:
    out: list[str] = []
    for d in items:
        cur, rows = d.get("currency", ""), d.get("rows") or []
        who = _who(d, len(items) > 1)
        total = sum(_f(r.get("value")) for r in rows)
        if not rows or not total:
            continue
        top = max(rows, key=lambda r: _f(r.get("value")))
        out.append(_cap(f"{who}`{top['warehouse']}` holds {_f(top['value']) / total:.0%} of the stock value ({_m(top['value'], cur)})."))
        qty = sum(_f(r.get("qty")) for r in rows)
        if qty:
            out.append(_cap(f"{who}the average value per unit is {_m(total / qty, cur)}."))
        empty = [r["warehouse"] for r in rows if _f(r.get("qty")) <= 0]
        if empty:
            out.append(_cap(f"{who}no stock in: {', '.join('`' + w + '`' for w in empty[:4])}; a negative or zero quantity can mean a transfer or receipt was not posted."))
    if out:
        out.append("Value follows the valuation method set on each item, so a large figure can hide slow-moving lines: review which items have not moved recently.")
    return out


_DONE = {"completed", "closed", "cancelled"}


def by_status(items: list[dict], kind: str) -> list[str]:
    """kind is 'purchase' or 'sales': the orders grouped by status."""
    out: list[str] = []
    for d in items:
        cur, rows = d.get("currency", ""), d.get("rows") or []
        who = _who(d, len(items) > 1)
        total = sum(_f(r.get("value")) for r in rows)
        if not rows or not total:
            continue
        open_ = [r for r in rows if str(r.get("status", "")).lower() not in _DONE | {"draft"}]
        draft = [r for r in rows if str(r.get("status", "")).lower() == "draft"]
        open_value = sum(_f(r.get("value")) for r in open_)
        out.append(_cap(f"{who}{open_value / total:.0%} of the order value ({_m(open_value, cur)}) is still in progress: " +
                        ("goods not yet received or billed by the supplier." if kind == "purchase" else "goods not yet delivered or billed to the customer.")))
        if draft:
            out.append(_cap(f"{who}{sum(int(r.get('orders') or 0) for r in draft)} order(s) worth {_m(sum(_f(r.get('value')) for r in draft), cur)} are still Draft, so they commit no one."))
        top = max(rows, key=lambda r: _f(r.get("value")))
        out.append(_cap(f"{who}the largest group is **{top['status']}** at {_f(top['value']) / total:.0%} of the value."))
    if out:
        out.append("An order stays open until it is both delivered and billed: orders that sit in a To Bill or To Deliver status for long are the ones to follow up.")
    return out


def open_orders(items: list[dict], today: date | None = None) -> list[str]:
    out: list[str] = []
    today = today or date.today()
    for d in items:
        cur, rows = d.get("currency", ""), d.get("rows") or []
        who = _who(d, len(items) > 1)
        if not rows:
            continue
        untouched = [r for r in rows if not _f(r.get("per_delivered"))]
        unbilled = sum(_f(r.get("value")) * (1 - _f(r.get("per_billed")) / 100) for r in rows)
        if unbilled:
            out.append(_cap(f"{who}about {_m(unbilled, cur)} of these orders has not been billed yet: revenue that is agreed but not yet invoiced."))
        if untouched:
            out.append(_cap(f"{who}{len(untouched)} of {len(rows)} have nothing delivered at all."))
        try:
            oldest = min(date.fromisoformat(str(r["date"])[:10]) for r in rows)
            if (today - oldest).days >= 60:
                out.append(_cap(f"{who}the oldest open order is {(today - oldest).days} days old: ask whether it is stuck on stock, a customer hold or a missing delivery note."))
        except (KeyError, ValueError):
            pass
    return out


def invoices(items: list[dict]) -> list[str]:
    out: list[str] = []
    for d in items:
        cur, rows = d.get("currency", ""), d.get("invoices") or []
        who = _who(d, len(items) > 1)
        total, owed = sum(_f(r.get("total")) for r in rows), sum(_f(r.get("outstanding")) for r in rows)
        if not rows or not total:
            continue
        out.append(_cap(f"{who}{1 - owed / total:.0%} of the invoiced amount has been collected; {_m(owed, cur)} is still unpaid."))
        overdue = [r for r in rows if str(r.get("status", "")).lower() == "overdue"]
        if overdue:
            out.append(_cap(f"{who}{len(overdue)} of {len(rows)} invoices are overdue, worth {_m(sum(_f(r.get('outstanding')) for r in overdue), cur)}."))
        unpaid = [r for r in rows if _f(r.get("outstanding")) > 0]
        if unpaid:
            top = max(unpaid, key=lambda r: _f(r["outstanding"]))
            out.append(_cap(f"{who}the largest unpaid invoice is `{top['invoice']}` for **{top['party']}**: {_m(top['outstanding'], cur)}."))
    return out


def trend(items: list[dict]) -> list[str]:
    out: list[str] = []
    for d in items:
        cur, months = d.get("currency", ""), d.get("months") or []
        who = _who(d, len(items) > 1)
        if len(months) < 2:
            continue
        idle = [m["month"] for m in months if not _f(m.get("income"))]
        losing = [m["month"] for m in months if _f(m.get("profit")) < 0]
        income = sum(_f(m.get("income")) for m in months)
        if idle:
            out.append(_cap(f"{who}{len(idle)} of {len(months)} months had no income ({', '.join(idle[:4])}{'…' if len(idle) > 4 else ''}): sales are lumpy, so one month alone is a poor guide."))
        if losing:
            out.append(_cap(f"{who}{len(losing)} month{'s' if len(losing) > 1 else ''} made a loss, so costs are being carried through the quiet months."))
        best = max(months, key=lambda m: _f(m.get("income")))
        if income and _f(best.get("income")) / income > 0.4:
            out.append(_cap(f"{who}**{best['month']}** alone produced {_f(best['income']) / income:.0%} of the income: the result depends on a few large sales."))
        half = len(months) // 2
        first, last = sum(_f(m.get("income")) for m in months[:half]), sum(_f(m.get("income")) for m in months[half:])
        if first and last and abs(last - first) / first > 0.2:
            out.append(_cap(f"{who}income in the later months is {'up' if last > first else 'down'} {abs(last - first) / first:.0%} on the earlier ones."))
    return out


def tax(items: list[dict]) -> list[str]:
    out: list[str] = []
    for d in items:
        cur, charged, paid, net = d.get("currency", ""), _f(d.get("tax_charged_on_sales")), _f(d.get("tax_paid_on_purchases")), _f(d.get("net_tax_owed"))
        who = _who(d, len(items) > 1)
        if not charged and not paid:
            out.append(_cap(f"{who}no tax was recorded on any invoice: if tax applies to this business, tax rates are missing on the invoices and the liability is understated."))
        elif net > 0:
            out.append(_cap(f"{who}{_m(net, cur)} is owed to the tax authority: set it aside now so it is not spent as working cash."))
        elif net < 0:
            out.append(_cap(f"{who}more tax was paid on purchases than charged on sales, which normally leaves a refund or a credit to carry forward: confirm with your filing rules."))
    return out


def payments(items: list[dict], received: bool) -> list[str]:
    out: list[str] = []
    for d in items:
        cur, rows = d.get("currency", ""), d.get("payments") or []
        who = _who(d, len(items) > 1)
        if not rows:
            continue
        total = sum(_f(p.get("amount")) for p in rows)
        top = max(rows, key=lambda p: _f(p.get("amount")))
        out.append(_cap(f"{who}the average payment is {_m(total / len(rows), cur)}; the largest is {_m(top['amount'], cur)} ({top.get('party_name') or 'unnamed'})."))
        modes: dict[str, float] = {}
        for p in rows:
            modes[str(p.get("mode_of_payment") or "unspecified")] = modes.get(str(p.get("mode_of_payment") or "unspecified"), 0) + _f(p.get("amount"))
        if len(modes) > 1 and total:
            mode, amount = max(modes.items(), key=lambda t: t[1])
            out.append(_cap(f"{who}{amount / total:.0%} {'came in' if received else 'went out'} by {mode}."))
    if out and received:
        out.append("Only the newest payments are listed; compare with the receivables report to see who has still not paid.")
    return out


# --------------------------------------------------------------------------- the closing: what it means, and what to do next


def close(meaning: str = "", steps: list[str] | None = None) -> str:
    out = ("\n\n**What it means**\n\n" + meaning) if meaning else ""
    if steps:
        out += "\n\n**What to do next**\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return out


def ranking_close(is_item: bool, rows: list[dict], cur: str, weakest: bool = False) -> str:
    """The meaning and next steps for a best/worst ranking, from the ranked rows themselves."""
    if not rows:
        return ""
    value, key = ("sales", "item_name") if is_item else ("total", "name")
    total = sum(_f(r.get(value)) for r in rows)
    top = rows[0]
    if not total:
        return ""
    if weakest:
        low = top[key]
        if is_item:
            return close(f"**{low}** is the weakest seller in the period, with {_m(top.get(value), cur)} of sales. A low rank is a prompt to ask a question, not a verdict: the line may be new, "
                         "seasonal or bought for a single customer, and a product that sells little but at a high margin can still earn its place. What matters is how long it has been "
                         "on sale and how much stock and money it ties up.",
                         [f"Check how long **{low}** has been on sale and whether it sold at all before this period.",
                          f"Compare its selling price with its cost and look at the stock held: does {_m(top.get(value), cur)} of sales justify the shelf space?",
                          "Ask the Stock agent for the quantity on hand, and decide whether to discount, bundle or stop buying it.",
                          "Ask for the best sellers to see what the weak lines should be compared with."])
        owed = _f(top.get("outstanding"))
        return close(f"**{low}** is the smallest customer in the period, with {_m(top.get(value), cur)} of sales" + (f" and {_m(owed, cur)} of it still unpaid" if owed else "") +
                     ". A small account is not a problem on its own, but it shows where the business has room to grow, or where a customer has drifted away.",
                     [f"Look at what **{low}** bought and when it last ordered; a customer that stopped ordering needs a call, not a report.",
                      "Check whether a follow-up offer or a reminder could raise the order size." + (" Settle the unpaid balance first." if owed else ""),
                      "Ask for the top customers to see what a healthy account looks like here."])
    share = _f(top.get(value)) / total
    if is_item:
        meaning = (f"**{top[key]}** is the product the business leans on most, with {share:.0%} of the sales shown here. A range that depends on one line is exposed: "
                   "a stock-out, a price change or a supplier delay on that product moves the whole result. Products at the bottom of the list earn little for the shelf "
                   "space, stock and attention they take, but a low rank can also mean a new line or a seasonal one, so judge them against how long they have been on sale.")
        steps = [f"Check the stock level and the reorder point of **{top[key]}** so the best seller is never the one that runs out.",
                 "Compare the selling price with the cost on the weakest lines: a low-volume product needs a higher margin to earn its place.",
                 "Ask the Stock agent which of these products have not moved recently, and decide whether to discount, bundle or stop buying them.",
                 "Re-run this for last year and last quarter to see whether the ranking is stable or changes with the season."]
    else:
        owed = sum(_f(r.get("outstanding")) for r in rows)
        paid = (1 - owed / total) if total else 1
        meaning = (f"**{top[key]}** is the customer the business depends on most, with {share:.0%} of the sales shown here, and {paid:.0%} of the invoiced amount across these "
                   f"customers has been collected. A large customer is good for revenue and bad for risk: if it pays late or leaves, the effect on income and cash is "
                   f"immediate. The smaller customers matter for a different reason, because they show whether the business is growing beyond one or two accounts.")
        steps = ([f"Follow up the {_m(owed, cur)} still unpaid, starting with the largest balance, before extending more credit to those customers."] if owed else
                 ["Keep the payment terms as they are: these customers have paid in full."]) + [
                 f"Agree credit limits and payment terms with **{top[key]}** so one account cannot hold up cash.",
                 "Look at what the smallest customers bought and whether a follow-up offer, a reminder or a visit could grow them.",
                 "Ask the Selling agent for the open sales orders of each customer to see how much more is already on its way."]
    return close(meaning, steps)


def pnl_close(rows: list[dict]) -> str:
    inc = sum(_f(d.get("income")) for d in rows)
    exp = sum(_f(d.get("expenses")) for d in rows)
    if not inc:
        return ""
    net = inc - exp
    cur = rows[0].get("currency", "")
    if net >= 0:
        meaning = (f"On the ledger's figures the business earned {_m(net, cur)} after costs, a margin of {net / inc:.0%}. That is a profit on paper: it counts sales that "
                   "customers have not paid for and may leave out costs that have not been booked yet, so it should be read together with the cash position and the receivables.")
    else:
        meaning = (f"The business spent {_m(-net, cur)} more than it earned, {abs(net) / inc:.0%} of its income. Whether that is one bad period or a pattern depends on the "
                   "month-by-month figures, and whether the costs are fixed (rent, payroll) or follow sales (cost of goods).")
    return close(meaning, ["Ask who owes us money, to see how much of the income has not yet been collected.",
                           "Ask for the monthly trend, to see whether the result is steady or comes from a few large months.",
                           "Check that every running cost (payroll, rent, utilities, transport) is posted to the ledger for the same period.",
                           "Ask for an analysis of the profit and loss for the causes to check and the effect on the business."])


def aging_close(items: list[dict], kind: str) -> str:
    cur = (items[0].get("currency", "") if items else "")
    total = sum(_f(d.get("total_outstanding")) for d in items)
    late = sum(_f(d.get("overdue")) for d in items)
    if not total:
        return ""
    if kind == "ar":
        meaning = (f"{_m(total, cur)} of the money earned is still with customers" + (f", and {late / total:.0%} of it is past its due date" if late else "") +
                   ". Until it is collected it is not cash: it cannot pay suppliers or salaries, and the older an invoice gets the harder it is to recover.")
        steps = ["Contact the customers with overdue invoices, oldest and largest first, and agree a payment date in writing.",
                 "Send each large customer a statement of account so disputed invoices are found early.",
                 "Review credit terms for customers who are repeatedly late, and hold new orders for the worst of them.",
                 "Compare this figure with the cash position to see how long the business can wait."]
    else:
        meaning = (f"The business owes suppliers {_m(total, cur)}" + (f", of which {late / total:.0%} is overdue" if late else "") +
                   ". Paying on time protects supplier terms and discounts, but paying everything at once can drain cash, so the order of payment matters.")
        steps = ["Pay overdue invoices first, starting with suppliers whose goods the business cannot sell without.",
                 "Ask each large supplier for an agreed schedule instead of letting invoices age.",
                 "Check the cash position before committing to any payment run.",
                 "Check for early-payment discounts that justify paying a particular invoice sooner."]
    return close(meaning, steps)


def cash_close(items: list[dict]) -> str:
    total = sum(_f(d.get("total")) for d in items)
    cur = (items[0].get("currency", "") if items else "")
    if total < 0:
        meaning = (f"The accounts net to {_m(total, cur)}, which means more has gone out than has come in. Either the business is genuinely overdrawn, or the bank receipts "
                   "have not all been entered, so the ledger and the bank statement disagree.")
        steps = ["Reconcile each bank account against its statement and enter the missing receipts and charges.",
                 "Ask who owes us money, to see what is due in and how soon.", "Ask what we owe suppliers, to see what is due out.",
                 "Hold discretionary payments until the position is confirmed."]
    else:
        meaning = (f"The business holds {_m(total, cur)} in cash and bank accounts. That is only useful when set against what is due out in the coming weeks: "
                   "suppliers, payroll and tax. Cash that is already promised is not free to spend.")
        steps = ["Ask what we owe suppliers, and compare it with this balance.", "Ask who owes us money, to see what is due in.",
                 "Set aside tax and payroll first, so they are not paid out of the same cash twice."]
    return close(meaning, steps)


def sales_close(rows: list[dict]) -> str:
    net = sum(_f(d.get("net_sales")) for d in rows)
    if not net:
        return ""
    cur = rows[0].get("currency", "")
    meaning = (f"The business invoiced {_m(net, cur)} net in the period. Sales on their own say nothing about profit or cash: they show activity, and the cost of making "
               "the sales and the speed at which customers pay decide what is left.")
    return close(meaning, ["Ask for the profit and loss for the same period, to see what the sales left after costs.",
                           "Ask for the best and worst products and customers, to see what drives the total.",
                           "Ask who owes us money, to see how much of these sales is still unpaid."])


STATIC = {
    "stock": ("Stock is cash that has been turned into goods: it protects against running out, but every unit that sits unsold ties up money and can lose value.",
              ["Ask for the best-selling products and compare them with where the stock sits.",
               "Review lines that have not moved recently and decide whether to discount, transfer or stop buying them.",
               "Check that every warehouse's quantities match a physical count."]),
    "status": ("Orders in progress are work already agreed but not yet finished: sales that are not yet delivered or billed, or goods that have not yet arrived. Orders that stay "
               "in one status for a long time are where money and goodwill are lost.",
               ["Follow up every order that has been To Deliver or To Bill for more than a few weeks.",
                "Submit or cancel Draft orders so they are not mistaken for commitments.",
                "Ask for the open orders with their dates to see which are oldest."]),
    "orders": ("An order that is agreed but not delivered or billed is revenue that has not arrived. The longer it stays open, the more likely the customer, the price or the stock "
               "has changed.",
               ["Ask the Stock agent whether each undelivered order can be filled from what is on hand.",
                "Bill what has already been delivered so it can start counting towards payment.",
                "Contact the customers of the oldest orders to confirm they are still wanted."]),
    "invoices": ("The invoice list shows what has been billed and what has actually been paid. The gap between them is money earned but not yet received.",
                 ["Chase the overdue invoices, oldest and largest first.",
                  "Ask who owes us money, to see the balance by customer.",
                  "Check whether any unpaid invoice is disputed before sending a reminder."]),
    "trend": ("The month-by-month view shows whether the result is steady or comes from a few large months. A business that earns in bursts needs a cash reserve for the quiet months.",
              ["Compare each quiet month with the same month last year to see whether it is seasonal.",
               "Ask for the best and worst products and customers to see what drove the strong months.",
               "Plan cash for the quiet months from the strong ones."]),
    "tax": ("Tax collected on sales is not the business's own money: it is held for the tax authority. Spending it as working cash creates a liability that is hard to meet on the due date.",
            ["Keep the net tax owed in a separate account or reserve.",
             "Check that the right tax rates are applied on every sales and purchase invoice.",
             "Confirm the filing deadline and the return form with your accountant."]),
    "payments": ("The payment list shows what has really been received or paid, which is the cash side of the books. It is the best check on whether invoices are being turned into cash.",
                 ["Compare it with the sales invoices to find invoices that were paid but not matched.",
                  "Ask who owes us money, to see who has still not paid.",
                  "Check that every payment is posted against its invoice so the balances are right."]),
}


def static_close(kind: str) -> str:
    meaning, steps = STATIC[kind]
    return close(meaning, steps)


# --------------------------------------------------------------------------- chained evidence: one report read against another


def _total(items: list[dict] | None, key: str) -> float | None:
    return None if not items else sum(_f(d.get(key)) for d in items)


def pnl_evidence(rows: list[dict], ar: list[dict] | None, cash_items: list[dict] | None) -> list[str]:
    """Profit read against what customers still owe and what the bank holds: is the profit real cash?"""
    out: list[str] = []
    income = sum(_f(d.get("income")) for d in rows)
    net = sum(_f(d.get("net_profit") if d.get("net_profit") is not None else _f(d.get("income")) - _f(d.get("expenses"))) for d in rows)
    cur = rows[0].get("currency", "") if rows else ""
    owed, late, cash_total = _total(ar, "total_outstanding"), _total(ar, "overdue"), _total(cash_items, "total")
    if owed is not None and income:
        share = min(owed / income, 1.0)
        out.append(f"Of the {_m(income, cur)} income, {_m(owed, cur)} ({share:.0%}) is still owed by customers" +
                   (f", and {_m(late, cur)} of that is already overdue." if late else ", none of it overdue.") +
                   (" Most of the profit is therefore on paper, not in the bank." if share > 0.5 and net > 0 else ""))
    if cash_total is not None:
        if cash_total < 0:
            out.append(f"The bank and cash accounts total {_m(cash_total, cur)}: the business shows a profit while its accounts are overdrawn, so reconcile the bank before trusting either figure.")
        elif net > 0:
            out.append(f"The bank and cash accounts hold {_m(cash_total, cur)} against a profit of {_m(net, cur)}.")
        else:
            out.append(f"The bank and cash accounts hold {_m(cash_total, cur)} to cover a loss of {_m(abs(net), cur)}" +
                       (f", about {cash_total / abs(net):.1f} times the loss." if net else "."))
    if owed and cash_total is not None and cash_total < 0 and owed + cash_total > 0:
        out.append(f"Collecting the {_m(owed, cur)} owed would move the cash total to {_m(owed + cash_total, cur)}.")
    return out


def aging_evidence(items: list[dict], kind: str, cash_items: list[dict] | None) -> list[str]:
    """What is owed, read against the cash that is there to meet it (or the cash that its collection would add)."""
    out: list[str] = []
    cur = items[0].get("currency", "") if items else ""
    total, cash_total = _total(items, "total_outstanding"), _total(cash_items, "total")
    if not total or cash_total is None:
        return out
    if kind == "ap":
        if cash_total >= total:
            out.append(f"Cash of {_m(cash_total, cur)} covers the {_m(total, cur)} owed to suppliers {cash_total / total:.1f} times, so the debt can be paid when due.")
        else:
            out.append(f"Cash of {_m(cash_total, cur)} covers only {max(cash_total, 0) / total:.0%} of the {_m(total, cur)} owed to suppliers: collect from customers first or agree a payment schedule.")
    else:
        out.append(f"Cash today is {_m(cash_total, cur)}; collecting the {_m(total, cur)} owed would bring it to {_m(cash_total + total, cur)}.")
    return out


def cash_evidence(items: list[dict], ar: list[dict] | None, ap: list[dict] | None) -> list[str]:
    """The cash position if everything owed to and by the business were settled today."""
    out: list[str] = []
    cur = items[0].get("currency", "") if items else ""
    cash_total, owed_in, owed_out = _total(items, "total"), _total(ar, "total_outstanding"), _total(ap, "total_outstanding")
    if cash_total is None or (owed_in is None and owed_out is None):
        return out
    parts = []
    if owed_in is not None:
        parts.append(f"customers owe {_m(owed_in, cur)}")
    if owed_out is not None:
        parts.append(f"the business owes suppliers {_m(owed_out, cur)}")
    sentence = f"Beyond the cash held, {' and '.join(parts)}"
    if owed_in is not None and owed_out is not None:
        gap = owed_in - owed_out
        sentence += f": a net {_m(abs(gap), cur)} in the business's {'favour' if gap >= 0 else 'debt'} once both are settled."
    else:
        sentence += "."
    out.append(sentence)
    return out


# --------------------------------------------------------------------------- chained evidence for rankings and for the "why" analysis


def _rows(items: list[dict] | None) -> list[dict]:
    return [r for d in (items or []) for r in (d.get("rows") or [])]


def ranking_evidence(is_item: bool, ends: dict[str, list[dict]], cur: str, stock: list[dict] | None = None,
                     ar: list[dict] | None = None, orders: list[dict] | None = None) -> list[str]:
    """The best and the weakest of a ranking, read against stock on hand (items) or what they still owe and have on order (customers)."""
    out: list[str] = []
    picks = [(label, rows[0]) for label, rows in (("best", ends.get("best")), ("weakest", ends.get("worst"))) if rows]
    if "worst" not in ends and ends.get("best") and len(ends["best"]) > 1:
        picks.append(("weakest", ends["best"][-1]))
    if is_item:
        held = {r.get("item_code"): r for r in _rows(stock)}
        for label, r in picks:
            h, sold = held.get(r.get("item_code")), _f(r.get("qty"))
            if not h or not sold:
                continue
            on_hand = _f(h.get("qty"))
            cover = on_hand / sold
            note = f"**{r['item_name']}** ({label}): {on_hand:g} units on hand against {sold:g} sold in the period, worth {_m(h.get('value'), cur)} in stock"
            if cover < 0.25:
                note += " - stock is low for the pace of sales: reorder before it runs out."
            elif cover > 2:
                note += f" - about {cover:.1f} periods of sales sitting in stock, which ties up cash."
            else:
                note += "."
            out.append(note)
    else:
        owed = {p.get("name"): p for d in (ar or []) for p in (d.get("top_customers") or [])}
        orders_by: dict[str, list[dict]] = {}
        for r in _rows(orders):
            orders_by.setdefault(r.get("customer"), []).append(r)
        for label, r in picks:
            name, bits = r.get("name") or r.get("party"), []
            p = owed.get(name)
            if p and _f(p.get("outstanding")):
                bits.append(f"owes {_m(p['outstanding'], cur)}" + (f", the oldest invoice {int(p['oldest_days_overdue'])} days overdue" if p.get("oldest_days_overdue") else ""))
            elif p is not None or ar:
                bits.append("owes nothing")
            if orders_by.get(name):
                bits.append(f"has {len(orders_by[name])} open order{'s' if len(orders_by[name]) > 1 else ''} worth {_m(sum(_f(o.get('value')) for o in orders_by[name]), cur)} still to deliver or bill")
            elif orders is not None:
                bits.append("has no open orders")
            if bits:
                out.append(f"**{name}** ({label}) " + " and ".join(bits) + ".")
    return out


def why_evidence(income: float, cur: str, ar: list[dict] | None, cash_items: list[dict] | None, parties: list[dict] | None,
                 items: list[dict] | None, orders: list[dict] | None) -> tuple[list[str], list[str]]:
    """(findings, causes) for the analysis of a result, from the other reports read for the same period. Every line is backed by a tool result."""
    lines: list[str] = []
    causes: list[str] = []
    owed, late, cash_total = _total(ar, "total_outstanding"), _total(ar, "overdue"), _total(cash_items, "total")
    if owed is not None and income:
        lines.append(f"Customers still owe {_m(owed, cur)}, {min(owed / income, 1):.0%} of the income" + (f", of which {_m(late, cur)} is overdue." if late else ", none of it overdue."))
        if late and late / income > 0.3:
            causes.append(f"- **Slow collection.** {_m(late, cur)} is overdue, so income is booked but not in the bank: chase the oldest invoices before blaming sales.")
    if cash_total is not None:
        lines.append(f"The bank and cash accounts total {_m(cash_total, cur)}.")
        if cash_total < 0:
            causes.append("- **Cash strain.** The accounts are overdrawn, so a profit on paper is not funding the business: reconcile the bank and collect what is owed.")
    top = _rows(parties)
    if top:
        total = sum(_f(r.get("total")) for r in top)
        if total and len(top) > 1:
            lines.append(f"**{top[0].get('name')}** accounts for {_f(top[0].get('total')) / total:.0%} of what the top {len(top)} customers billed ({_m(top[0].get('total'), cur)}).")
            if _f(top[0].get("total")) / total >= 0.5:
                causes.append(f"- **Dependence on one customer.** **{top[0].get('name')}** carries {_f(top[0].get('total')) / total:.0%} of the top customers' billing: when it does not order, the month is empty.")
    sold = _rows(items)
    if sold and len(sold) > 1:
        total = sum(_f(r.get("sales")) for r in sold)
        if total:
            lines.append(f"**{sold[0].get('item_name')}** is the best seller, {_f(sold[0].get('sales')) / total:.0%} of the sales of the top {len(sold)} products.")
    book = _rows(orders)
    if orders is not None:
        value = sum(_f(r.get("value")) for r in book)
        lines.append(f"Open sales orders worth {_m(value, cur)} are still to deliver or bill." if book else "There are no open sales orders: nothing already agreed will fill the quiet months.")
        if book:
            causes.append(f"- **Delivery or billing lag.** {len(book)} open order{'s' if len(book) > 1 else ''} worth {_m(value, cur)} {'are' if len(book) > 1 else 'is'} agreed but not yet billed: part of a quiet month may only be late invoicing.")
        else:
            causes.append("- **Thin order book.** No open sales orders are waiting, so the empty months are not only a billing delay: new orders are needed.")
    return lines, causes


def contribution(is_item: bool, rows: list[dict], cur: str) -> str:
    """How each customer (or product) contributes to the total: its share, largest first, from the ranked rows."""
    value, key = ("sales", "item_name") if is_item else ("total", "name")
    total = sum(_f(r.get(value)) for r in rows)
    if not rows or not total:
        return ""
    lines = [f"- **{r[key]}**: {_f(r.get(value)) / total:.0%} ({_m(r.get(value), cur)})" for r in rows[:10]]
    if len(rows) > 10:
        rest = sum(_f(r.get(value)) for r in rows[10:])
        lines.append(f"- {len(rows) - 10} others: {rest / total:.0%} ({_m(rest, cur)})")
    lead = f"**Share of {'product' if is_item else 'customer'} sales** (total {_m(total, cur)}, {len(rows)} {'products' if is_item else 'customers'})"
    cum, n = 0.0, 0
    for r in rows:
        cum += _f(r.get(value)) / total
        n += 1
        if cum >= 0.8:
            break
    tail = f"\n\n{n} of {len(rows)} {'products' if is_item else 'customers'} bring in {cum:.0%} of sales." if len(rows) > 2 else ""
    return lead + "\n\n" + "\n".join(lines) + tail
