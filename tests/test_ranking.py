"""Best / worst product or customer: answered in code from two tools (selling__item_sales_ranking, accounts__top_parties)."""
import json

from agent.erp.fast import fast_answer

ITEMS = [("SKU1", "Laptop", 15, 12000), ("SKU2", "Headphones", 40, 11000), ("SKU3", "Backpack", 20, 10000)]
PARTIES = [("West View Software Ltd.", 261000), ("Grant Plastics Ltd.", 87000), ("Palmer Productions Ltd.", 15000)]


def _call(log):
    def call(tool, args):
        log.append((tool, dict(args)))
        order = args.get("order", "best")
        if tool == "selling__item_sales_ranking":
            rows = [{"item_code": c, "item_name": n, "qty": q, "sales": s, "invoices": 1} for c, n, q, s in ITEMS]
            rows = (rows if order == "best" else rows[::-1])[: args["limit"]]
            return True, json.dumps({"companies": [{"company": "Demo", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-10", "order": order, "rows": rows}], "no_data_for": []})
        if tool == "accounts__top_parties":
            rows = [{"party": p, "name": p, "invoices": 2, "total": t, "outstanding": 0} for p, t in PARTIES]
            rows = (rows if order == "best" else rows[::-1])[: args["limit"]]
            return True, json.dumps({"company": "Demo", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-10", "party_type": "Customer", "order": order, "rows": rows})
        return False, "unknown tool"
    return call


def test_best_and_worst_product_and_customer_use_both_tools():
    log = []
    agent, reply = fast_answer("from our sales activities, which is our best and worse performing product and customer", _call(log))
    assert agent == "selling"
    assert {"selling__item_sales_ranking", "accounts__top_parties"} <= {t for t, _ in log}  # the rest are chained evidence (stock, receivables, open orders)
    assert "Laptop" in reply and "Backpack" in reply and "West View Software Ltd." in reply and "Palmer Productions Ltd." in reply
    assert "weakest: **Backpack**" in reply and "weakest: **Palmer Productions Ltd.**" in reply  # few records: one table, both ends named


def test_worst_product_asks_for_the_worst_order_only():
    log = []
    agent, reply = fast_answer("which product sells worst", _call(log))
    assert agent == "selling" and log[0] == ("selling__item_sales_ranking", {"order": "worst", "limit": 5}) and {t for t, _ in log[1:]} <= {"stock__top_items_by_value"}
    assert reply.index("Backpack") < reply.index("Laptop") and "weakest seller" in reply


def test_a_period_is_passed_as_dates():
    log = []
    fast_answer("best selling product this month", _call(log))
    assert log[0][1]["order"] == "best" and "from_date" in log[0][1] and "to_date" in log[0][1]


def test_questions_about_debt_or_suppliers_are_not_taken():
    for q in ("which customer owes us the most", "who is our biggest supplier", "which product has the most stock",
              "how well are our customers paying", "customers with at least 5 invoices"):
        log = []
        got = fast_answer(q, _call(log))
        assert not any(t in ("selling__item_sales_ranking", "accounts__top_parties") for t, _ in log), q
        assert got is None or "ranking" not in got[1].lower()


def test_a_failing_tool_falls_back_to_the_model():
    assert fast_answer("best selling product", lambda tool, args: (False, "boom")) is None
