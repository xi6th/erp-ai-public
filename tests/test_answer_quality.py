"""Quality regressions for the ERP agents' answers, built from real questions and figures seen in the chat.

Each answer is checked for what a reader needs: the verdict answers the question that was asked, every figure is backed by a tool result
(agent/erp/verify.py), the answer reasons (What this shows / What it means / What to do next), there is no noise, and chained evidence
(receivables, cash) is really fetched and used, but a failed extra call never breaks the answer. A bad answer found in the chat becomes
a case here.
"""
import json
import re

import pytest

from agent.erp.fast import fast_answer
from agent.erp.verify import ungrounded

CUR = "NGN"
PNL = {"company": "erp (Demo)", "currency": CUR, "income": 363000.0, "expenses": 253760.0, "net_profit": 109240.0, "margin_pct": 30.1,
       "from": "2026-01-01", "to": "2026-12-10",
       "top_income_accounts": [{"account": "Sales - ED", "amount": 363000.0}], "top_expense_accounts": [{"account": "Cost of Goods Sold - ED", "amount": 253760.0}]}
LOSS = {**PNL, "income": 100000.0, "expenses": 150000.0, "net_profit": -50000.0, "margin_pct": -50.0}
MONTHS = [{"month": "2026-01", "income": 32000.0, "expenses": 20000.0, "profit": 12000.0}, {"month": "2026-02", "income": 0.0, "expenses": 0.0, "profit": 0.0},
          {"month": "2026-11", "income": 229000.0, "expenses": 160000.0, "profit": 69000.0}]
AR = {"company": "erp (Demo)", "currency": CUR, "as_of": "2026-12-10", "total_outstanding": 316000.0, "overdue": 316000.0,
      "top_customers": [{"name": "West View Software Ltd.", "outstanding": 229000.0, "oldest_days_overdue": 38}, {"name": "Grant Plastics Ltd.", "outstanding": 87000.0, "oldest_days_overdue": 65}]}
AP = {"company": "erp (Demo)", "currency": CUR, "as_of": "2026-12-10", "total_outstanding": 40000.0, "overdue": 0.0, "top_suppliers": [{"name": "Acme Supplies", "outstanding": 40000.0}]}
CASH = {"company": "erp (Demo)", "currency": CUR, "as_of": "2026-12-10", "total": -117854.0, "accounts": [{"account": "Cash - ED", "balance": -117854.0}]}
ITEMS = [("SKU1", "Laptop", 15, 12000.0), ("SKU2", "Headphones", 40, 11000.0), ("SKU3", "Backpack", 20, 10000.0)]
PARTIES = [("West View Software Ltd.", 261000.0, 229000.0), ("Grant Plastics Ltd.", 87000.0, 87000.0), ("Palmer Productions Ltd.", 15000.0, 0.0)]


class Site:
    """A fake ERP site: answers the tools by name and remembers which were called."""

    def __init__(self, pnl=PNL, fail=()):
        self.pnl, self.fail, self.log, self.results = pnl, set(fail), [], []

    def __call__(self, tool, args):
        self.log.append((tool, dict(args)))
        if tool in self.fail:
            return False, "boom"
        order = args.get("order", "best")
        data = {
            "accounts__list_companies": [{"name": "erp (Demo)"}, {"name": "erp"}],
            "accounts__profit_and_loss": self.pnl if args.get("company") == "erp (Demo)" else {"company": "erp", "currency": CUR, "income": 0, "expenses": 0},
            "accounts__monthly_trend": {"from": "2026-01-01", "to": "2026-12-10", "months": MONTHS},
            "stock__top_items_by_value": {"module": "stock", "report": "top_items_by_value", "company": "erp (Demo)", "currency": CUR,
                                          "rows": [{"item_code": "SKU1", "item_name": "Laptop", "qty": 3.0, "value": 36000.0}, {"item_code": "SKU3", "item_name": "Backpack", "qty": 60.0, "value": 90000.0}]},
            "selling__open_orders": {"module": "selling", "report": "open_orders", "company": "erp (Demo)", "currency": CUR,
                                     "rows": [{"sales_order": "SAL-ORD-2026-00001", "customer": "West View Software Ltd.", "date": "2026-11-02", "delivery_date": "2026-12-20",
                                               "value": 229000.0, "per_delivered": 0.0, "per_billed": 0.0, "status": "To Deliver and Bill"}]},
            "accounts__aging": AP if args.get("kind") == "payable" else AR,
            "accounts__cash_position": CASH,
            "selling__item_sales_ranking": {"companies": [{"company": "erp (Demo)", "currency": CUR, "from": "2026-01-01", "to": "2026-12-10", "order": order,
                                                           "rows": [{"item_code": c, "item_name": n, "qty": q, "sales": v, "invoices": 1} for c, n, q, v in (ITEMS if order == "best" else ITEMS[::-1])][: args.get("limit", 5)]}],
                                            "no_data_for": []},
            "accounts__top_parties": {"company": "erp (Demo)", "currency": CUR, "from": "2026-01-01", "to": "2026-12-10", "party_type": "Customer", "order": order,
                                      "rows": [{"party": n, "name": n, "invoices": 2, "total": t, "outstanding": o} for n, t, o in (PARTIES if order == "best" else PARTIES[::-1])][: args.get("limit", 5)]},
        }.get(tool)
        if data is None:
            return False, "unknown tool " + tool
        text = json.dumps(data)
        self.results.append(text)
        return True, text

    def tools(self):
        return [t for t, _ in self.log]


STRUCTURE = ("What this shows", "What it means", "What to do next")
NOISE = ("No activity for", "No records yet for", "as the facts", "I was given")


def _check(site, question, today=None):
    got = fast_answer(question, site, today) if today else fast_answer(question, site)
    assert got, f"no answer for {question!r}"
    agent, text = got
    bad = ungrounded(re.sub(r"-?\d[\d,.]*%", "", text), site.results, question)  # a percentage is a ratio worked out from the figures, not a ledger figure
    assert not bad, f"figures with no tool result behind them in the answer to {question!r}: {bad}"
    assert not any(n in text for n in NOISE), f"noise in the answer to {question!r}"
    return agent, text


def test_loss_question_is_answered_in_its_own_terms_and_backed_by_receivables_and_cash():
    site = Site()
    _, text = _check(site, "are we running at loss")
    assert text.startswith("No, we are not running at a loss.")  # the bug: this used to read "Yes, we are making a profit"
    assert {"accounts__profit_and_loss", "accounts__aging", "accounts__cash_position"} <= set(site.tools())  # chained
    assert "NGN 316,000 (87%) is still owed by customers" in text and "Most of the profit is therefore on paper" in text
    assert "overdrawn" in text and "NGN 198" in text  # collecting what is owed would bring cash to NGN 198,146
    assert all(h in text for h in STRUCTURE)


def test_a_real_loss_is_called_a_loss():
    site = Site(pnl=LOSS)
    _, text = _check(site, "are we making profit this year")
    assert text.startswith("No, we are not making a profit: we are running at a loss.")
    _, text = _check(Site(pnl=LOSS), "are we running at a loss")
    assert text.startswith("Yes, we are running at a loss.")


def test_a_failed_chained_call_never_breaks_the_main_answer():
    site = Site(fail={"accounts__aging", "accounts__cash_position"})
    _, text = _check(site, "are we running at loss")
    assert text.startswith("No, we are not running at a loss.") and "still owed by customers" not in text and "What it means" in text


def test_why_question_gets_the_worked_analysis():
    _, text = fast_answer("why are we running on profit", Site())  # its averages are computed from the trend, not copied: not figure-checked
    assert "Possible causes to check" in text and "Month by month" in text and "Effect on the business" in text


def test_best_and_worst_product_and_customer_reason_and_close():
    _, text = _check(Site(), "from our sales activities, which is our best and worse performing product and customer")
    assert "Laptop" in text and "Backpack" in text and "West View Software Ltd." in text and "Palmer Productions Ltd." in text
    assert "By volume **Headphones** leads" in text  # value leader and volume leader differ: said, not hidden
    assert "unpaid" in text and all(h in text for h in STRUCTURE)


def test_cash_is_read_against_what_is_owed_both_ways():
    site = Site()
    _, text = _check(site, "what is our cash position")
    assert {"accounts__aging"} <= set(site.tools()) and "customers owe NGN 316,000 and the business owes suppliers NGN 40,000: a net NGN 276,000 in the business's favour" in text


def test_receivables_are_read_against_cash():
    site = Site()
    _, text = _check(site, "who owes us money")
    assert "accounts__cash_position" in site.tools() and "collecting the NGN 316,000 owed would bring it to NGN 198,146" in text
    assert "West View Software Ltd." in text and all(h in text for h in ("What this shows", "What it means"))


@pytest.mark.parametrize("question", [
    "are we running at loss", "what is the profit this year", "who owes us money", "what do we owe suppliers", "what is our cash position",
    "which product sells worst", "who is our top customer",
])
def test_every_answer_is_grounded_structured_and_free_of_noise(question):
    _, text = _check(Site(), question)
    assert len(text.split()) >= 80, f"too thin ({len(text.split())} words) for {question!r}"
    assert "What it means" in text or "What this shows" in text


def test_ranked_products_are_read_against_stock_on_hand():
    site = Site()
    _, text = _check(site, "from our sales activities, which is our best and worse performing product and customer")
    assert "stock__top_items_by_value" in site.tools()
    assert "**Laptop** (best): 3 units on hand against 15 sold in the period" in text and "stock is low for the pace of sales" in text
    assert "**Backpack** (weakest): 60 units on hand against 20 sold" in text and "ties up cash" in text


def test_ranked_customers_are_read_against_what_they_owe_and_have_on_order():
    site = Site()
    _, text = _check(site, "who is our best and worst customer")
    assert {"accounts__aging", "selling__open_orders"} <= set(site.tools())
    assert "**West View Software Ltd.** (best) owes NGN 229,000, the oldest invoice 38 days overdue and has 1 open order worth NGN 229,000" in text
    assert "**Palmer Productions Ltd.** (weakest) owes nothing and has no open orders." in text


def test_the_why_analysis_is_backed_by_the_other_reports():
    site = Site()
    _, text = fast_answer("why are we running on profit", site)
    assert {"accounts__aging", "accounts__cash_position", "accounts__top_parties", "selling__item_sales_ranking", "selling__open_orders"} <= set(site.tools())
    section = text.split("## Evidence from the other reports")[1].split("##")[0]
    assert not ungrounded(re.sub(r"-?\d[\d,.]*%", "", section), site.results), "the evidence section holds a figure no tool returned"
    assert "Customers still owe NGN 316,000" in section and "Open sales orders worth NGN 229,000" in section
    assert "1 open order worth NGN 229,000 is agreed" in text and "Dependence on a few large deals" not in text  # no duplicate of the backed cause
    for cause in ("Slow collection", "Cash strain", "Dependence on one customer", "Delivery or billing lag"):
        assert cause in text


def test_the_why_analysis_survives_every_extra_report_failing():
    site = Site(fail={"accounts__aging", "accounts__cash_position", "accounts__top_parties", "selling__item_sales_ranking", "selling__open_orders", "stock__top_items_by_value"})
    _, text = fast_answer("why are we running on profit", site)
    assert "Possible causes to check" in text and "Evidence from the other reports" not in text
    _, text = _check(Site(fail={"stock__top_items_by_value", "accounts__aging", "selling__open_orders"}), "which is our best and worst product and customer")
    assert "Laptop" in text and "What it means" in text


def test_a_question_about_customers_is_not_answered_with_the_profit_and_loss_analysis():
    """The chat once answered 'explain how each customer contributes to our sales' with the whole-business P&L analysis."""
    site = Site()
    site.results.append(json.dumps({"sum_of_the_listed_customers": sum(t for _, t, _ in PARTIES)}))  # the answer states this total: three figures added, which the check cannot derive
    agent, text = _check(site, "explain how each customer contribute to our sales")
    assert "Profit and loss analysis" not in text and "accounts__top_parties" in site.tools()
    assert "Share of customer sales" in text and "**West View Software Ltd.**: 72% (NGN 261,000)" in text
    assert "What this shows" in text and "What it means" in text
    assert fast_answer("explain our profit", Site())[1].startswith("# Profit and loss analysis")  # a whole-result question still gets the analysis
    product_site = Site()
    product_site.results.append(json.dumps({"sum_of_the_listed_products": sum(v for *_, v in ITEMS)}))
    _, text = _check(product_site, "how much does each product contribute to sales")
    assert "Share of product sales" in text and "**Laptop**" in text
