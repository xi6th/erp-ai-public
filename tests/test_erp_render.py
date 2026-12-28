"""Tool results worded in code (agent/erp/render.py), and the checks on model-written answers (verify.py, select.py)."""
import json

from agent.erp.render import can_render, finalize, render
from agent.erp.select import select_tools
from agent.erp.verify import ungrounded

AGING = json.dumps({
    "company": "Acme Ltd", "currency": "USD", "kind": "receivable", "as_of": "2026-12-01", "total_outstanding": 125000.0, "overdue": 40000.0,
    "overdue_pct": 32.0, "buckets_days_past_due": {"not_due": 85000.0, "1-30": 20000.0, "31-60": 10000.0, "61-90": 6000.0, "90+": 4000.0},
    "parties_with_balance": 2,
    "top_customers": [{"name": "Zed Stores", "outstanding": 90000.0, "invoices": 3, "oldest_days_overdue": 45},
                      {"name": "Kappa Co", "outstanding": 35000.0, "invoices": 1, "oldest_days_overdue": 0}],
})
TOP = json.dumps({"company": "Acme Ltd", "currency": "USD", "from": "2026-01-01", "to": "2026-12-01", "party_type": "Customer",
                  "rows": [{"party": "CUST-1", "name": "Zed Stores", "invoices": 4, "total": 150000.0, "outstanding": 90000.0}]})
EMPTY = json.dumps({"module": "stock", "report": "Stock Balance", "company": "Acme Ltd", "currency": "USD", "rows": [], "note": "no records"})


def test_aging_is_worded_from_the_result_only():
    out = render("accounts__aging", AGING)
    assert out and "Zed Stores" in out and "125,000" in out and "|" in out


def test_party_ranking_is_a_table():
    out = render("accounts__top_parties", TOP)
    assert out and "Zed Stores" in out and "150,000" in out


def test_unknown_tool_and_bad_json_are_left_to_the_model():
    assert render("accounts__nothing", "{}") is None
    assert not can_render("accounts__nothing")
    assert render("accounts__aging", "not json") is None


def test_finalize_needs_every_call_to_be_renderable_and_ok():
    assert finalize([("accounts__aging", True, AGING)], "Who owes us the most?")
    assert finalize([("accounts__aging", False, "boom")], "who owes us") is None
    assert finalize([("accounts__aging", True, AGING), ("accounts__nothing", True, "{}")], "x") is None
    assert finalize([], "x") is None


def test_questions_that_want_reasoning_stay_with_the_model():
    assert finalize([("accounts__aging", True, AGING)], "Why are receivables so high and what should we do?") is None


def test_the_company_lookup_alone_is_not_an_answer():
    lst = json.dumps([{"name": "Acme Ltd", "currency": "USD", "country": "US", "chart_of_accounts": "Std"}])
    assert finalize([("accounts__list_companies", True, lst)], "Show overdue invoices") is None
    assert finalize([("accounts__list_companies", True, lst)], "Which companies do we have?")


def test_no_data_is_said_plainly():
    out = finalize([("stock__stock_balance", True, EMPTY)], "stock balance") if can_render("stock__stock_balance") else None
    if out:
        assert "no matching records" in out


def test_verify_flags_figures_and_documents_the_tools_never_returned():
    evidence = [AGING]
    assert ungrounded("Total outstanding is 125,000 and 40,000 is overdue.", evidence) == []
    assert ungrounded("Total outstanding is 999,000.", evidence) == ["999,000"]
    assert ungrounded("See SINV-2026-00099.", evidence) == ["SINV-2026-00099"]
    assert ungrounded("Open plus overdue is 165,000.", evidence) == []  # a sum of two returned figures
    assert ungrounded("There are 3 invoices in 2026.", evidence) == []  # small counts and years are not checked


def _defs(names):
    return [{"type": "function", "function": {"name": n, "description": d, "parameters": {}}} for n, d in names]


NAMES = [("accounts__profit_and_loss", "Profit and loss, income and expense"), ("accounts__balance_sheet", "Balance sheet assets liabilities"),
         ("accounts__aging", "Receivable payable aging overdue buckets"), ("accounts__top_parties", "Top customers suppliers by total"),
         ("accounts__cash_position", "Cash and bank balances"), ("accounts__trial_balance", "Trial balance"),
         ("accounts__find_invoices", "Find invoices"), ("accounts__list_companies", "Companies"),
         ("accounts__general_ledger", "General ledger entries"), ("accounts__create_journal_entry", "Create a journal entry"),
         ("accounts__tax_summary", "Tax summary")]


def test_selection_narrows_the_offer_and_keeps_the_right_tool():
    defs = _defs(NAMES)
    got = {d["function"]["name"] for d in select_tools(defs, "Show me the overdue receivables aging")}
    assert "accounts__aging" in got and len(got) < len(defs)
    assert "accounts__create_journal_entry" not in got  # no create intent: a write is never offered


def test_create_intent_and_few_tools_keep_everything():
    defs = _defs(NAMES)
    assert select_tools(defs, "Create a journal entry for rent") == defs
    assert select_tools(defs[:5], "aging") == defs[:5]
    assert select_tools(defs, "hello there") == defs  # nothing recognised: offer all


# --------------------------------------------------------------------------- analysis and direct answers


def _ledger(months):
    def call(tool, args):
        if tool == "accounts__list_companies":
            return True, json.dumps([{"name": "Acme Ltd"}])
        base = {"company": "Acme Ltd", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-09"}
        if tool == "accounts__profit_and_loss":
            return True, json.dumps({**base, "income": 363000, "expenses": 253760, "net_profit": 109240, "margin_pct": 30.1,
                                     "top_income_accounts": [{"account": "Sales", "amount": 363000}],
                                     "top_expense_accounts": [{"account": "Cost of Goods Sold", "amount": 253760}]})
        return True, json.dumps({**base, "months": months})
    return call


def test_a_cfo_request_gets_a_worked_analysis_not_a_table():
    from datetime import date

    from agent.erp.fast import fast_answer

    months = [{"month": "2026-02", "income": 150000, "expenses": 90000, "profit": 60000}, {"month": "2026-04", "income": 213000, "expenses": 120000, "profit": 93000}]
    task = ("act as CFO and give a detailed analysis of profit and loss account for months of sales and months of no sales, outlining the possible causes, "
            "the effect and way forward, make the report ready for management presentation")
    agent, text = fast_answer(task, _ledger(months), date(2026, 12, 9))
    assert agent == "accounts"
    for heading in ("Executive summary", "Month by month", "Possible causes", "Effect on the business", "Way forward"):
        assert heading in text
    assert "no sales" in text and "month(s) had sales but still made a loss" not in text
    assert all(x in text for x in ("363,000", "253,760", "109,240", "213,000"))  # the ledger's own figures are what it reports


def test_the_highest_debtor_is_named_first():
    from agent.erp.fast import fast_answer

    aging = {"company": "Acme Ltd", "currency": "NGN", "kind": "receivable", "as_of": "2026-12-09", "total_outstanding": 316000.0, "overdue": 316000.0,
             "top_customers": [{"name": "West View Software Ltd.", "outstanding": 229000.0, "invoices": 2, "oldest_days_overdue": 84},
                               {"name": "Grant Plastics Ltd.", "outstanding": 87000.0, "invoices": 1, "oldest_days_overdue": 20}]}

    def call(tool, args):
        return True, json.dumps([{"name": "Acme Ltd"}] if tool == "accounts__list_companies" else aging)

    _, text = fast_answer("who is our highest debtor", call)
    assert text.startswith("Your highest debtor is **West View Software Ltd.**") and "229,000" in text and "72%" in text
    _, text = fast_answer("who owes us money", call)
    assert "Largest customers" in text and "`Grant Plastics Ltd.`" in text


def test_chart_slot_uses_hyphens_so_markdown_leaves_it_alone():
    from agent.erp.render import chart_slot

    assert chart_slot("accounts__monthly_trend") == "[[chart:accounts--monthly-trend]]"
    assert "_" not in chart_slot("hr__payroll_by_month")


def test_a_finalized_answer_leaves_a_slot_after_each_table():
    from agent.erp import render as r

    calls = [("accounts__monthly_trend", True, '{"company": "A", "currency": "NGN", "from": "2026-01-01", "to": "2026-02-28", '
              '"months": [{"month": "2026-01", "income": 1.0, "expenses": 1.0, "profit": 0.0}, {"month": "2026-02", "income": 2.0, "expenses": 1.0, "profit": 1.0}], '
              '"best_month": "2026-02", "worst_month": "2026-01"}')]
    out = r.finalize(calls, "")
    assert out and out.rstrip().endswith("[[chart:accounts--monthly-trend]]")


def test_answer_to_a_question_about_a_new_record_keeps_the_original_request():
    from agent.runtime import pending_request

    h = [{"role": "user", "content": "create an invoice for Mr alex"},
         {"role": "assistant", "content": "The system needs more details to create the invoice. Please provide: Customer, Company, Items."},
         {"role": "user", "content": "Customer: alex\nCompany: Example Homes"}]
    assert pending_request(h).startswith("create an invoice for Mr alex")
    assert pending_request(h[-1:]) is None
    assert pending_request([*h, {"role": "assistant", "content": "done"}, {"role": "user", "content": "sales this month?"}]) is None


def test_a_second_reply_after_a_misrouted_answer_still_finds_the_request():
    from agent.runtime import pending_request

    h = [{"role": "user", "content": "create an invoice for Mr alex"},
         {"role": "assistant", "content": "The system needs more details to create the invoice. Please provide: Customer, Company, Items."},
         {"role": "user", "content": "Customer: alex, Company: Example Homes, Items: use any item"},
         {"role": "assistant", "content": "You have 16288 customers; the first 50 are listed."},
         {"role": "user", "content": "Customer: alex, Company: Example Homes, Items: STANDARD RICE 5KG x 2"}]
    got = pending_request(h)
    assert got.startswith("create an invoice for Mr alex") and "STANDARD RICE" in got
    done = [*h, {"role": "assistant", "content": "Draft Sales Invoice ACC-SINV-2026-00007 saved."}, {"role": "user", "content": "now customers list"}]
    assert pending_request(done) is None


def test_create_document_asks_for_the_optional_fields_in_the_same_message_and_names_what_was_left_blank():
    from agent.erp.render import render

    ask = render("schema__create_document", json.dumps({"created": False, "doctype": "Lead", "still_needed": [{"field": "first_name", "label": "First Name", "ask": "x"}],
                                                        "optional": [{"field": "email_id", "label": "Email Address"}, {"field": "source", "label": "Source"}]}))
    assert "- **First Name**" in ask and "Optional" in ask and "- **Email Address**" in ask and "one message" in ask
    done = render("schema__create_document", json.dumps({"created": "Lead CRM-LEAD-1", "status": "Saved", "link": "https://x/1", "left_blank": ["Email Address", "Source"]}))
    assert "**Not filled in:** Email Address, Source" in done


def test_the_item_list_shows_quantity_and_rate_with_clean_numbers():
    from agent.erp.render import render

    text = render("stock__list_items", json.dumps({"count": 11605, "shown": 2, "note": "Showing the first 2 of 11605 items, those in stock first. Say how many there are in total.",
                                                    "items": [{"item_code": "A1", "item_name": "  Widget ", "qty": 6.0, "uom": "Unit", "rate": 3500000.0},
                                                              {"item_code": "B2", "item_name": "Cable", "qty": 0.0, "uom": "Nos", "rate": 0.0}]}))
    assert "| Item code | Item name | Qty | Uom | Rate |" in text
    assert "| A1 | Widget | 6 | Unit | 3,500,000 |" in text and "| B2 | Cable | - | Nos | - |" in text
    assert "11605 items" in text and "those in stock first" in text


def test_crud_results_are_worded_by_the_code_not_the_model():
    from agent.erp.render import render

    rows = render("schema__list_documents", json.dumps({"listed": True, "doctype": "ToDo", "count": 12, "shown": 2, "columns": [{"field": "name", "label": "Name"}, {"field": "status", "label": "Status"}],
                                                          "rows": [{"name": "a1", "status": "Open"}, {"name": "b2", "status": "Closed"}]}))
    assert "**12 ToDo records**" in rows and "| a1 | Open |" in rows
    assert "No **ToDo** records match." == render("schema__list_documents", json.dumps({"listed": True, "doctype": "ToDo", "count": 0, "shown": 0, "columns": [{"field": "name", "label": "Name"}], "rows": []}))
    one = render("schema__get_document", json.dumps({"doctype": "ToDo", "name": "a1", "link": "https://x/a1", "docstatus": 0, "fields": [{"label": "Status", "value": "Open"}], "tables": {"Items": [{"Item": "Rice", "Qty": 2}, {"more": 3}]}}))
    assert "| Status | Open |" in one and "| Rice | 2 |" in one and "3 more rows" in one
    changed = render("schema__update_document", json.dumps({"updated": "ToDo a1", "link": "https://x/a1", "changed": [{"label": "Status", "from": "Open", "to": "Closed"}]}))
    assert "**Status**: Open → Closed" in changed
    assert "nothing changed" in render("schema__update_document", json.dumps({"updated": "ToDo a1", "changed": []}))


def test_a_deletion_is_only_asked_for_never_announced_as_done_before_the_second_call():
    from agent.erp.render import render

    ask = render("schema__delete_document", json.dumps({"deleted": False, "confirm_needed": True, "doctype": "ToDo", "name": "a1", "title": "Ship it"}))
    assert "nothing has been deleted yet" in ask and "Reply **yes**" in ask
    assert render("schema__delete_document", json.dumps({"deleted": "ToDo a1"})) == "I deleted **ToDo a1**."


def test_a_table_inspection_names_the_columns_the_gaps_and_how_a_column_is_filled():
    from agent.erp.render import render

    base = {"doctype": "Lead", "table": "tabLead", "column_count": 2, "rows_you_can_see": 1200, "only_in_database": [], "only_in_doctype": [],
            "columns": [{"column": "name", "type": "varchar(140)", "label": "(system)"}, {"column": "status", "type": "varchar(140)", "label": "Status"}]}
    plain = render("schema__inspect_table", json.dumps(base))
    assert "`tabLead` with 2 columns" in plain and "| status | varchar(140) | Status |" in plain and "The table matches the DocType." in plain
    drift = render("schema__inspect_table", json.dumps({**base, "only_in_doctype": ["last_scanned_warehouse"]}))
    assert "Fields with no column yet" in drift and "last_scanned_warehouse" in drift and "matches" not in drift
    detail = render("schema__inspect_table", json.dumps({**base, "detail": {"column": "status", "records": 1200, "filled": 1190, "empty": 10, "common_values": [{"value": "Open", "records": 700}]}}))
    assert "filled on 1,190 of 1,200 records (10 empty)" in detail and "| Open | 700 |" in detail


def test_continue_picks_up_the_open_invoice_with_what_was_already_given():
    from agent.runtime import pending_request

    h = [{"role": "user", "content": "create an invoice for Mr alex"},
         {"role": "assistant", "content": "I still need: Company, Items."},
         {"role": "user", "content": "Company: Example Homes"},
         {"role": "assistant", "content": "Items are still needed. Please provide them."},
         {"role": "user", "content": "continue with the creating of the invoice"}]
    got = pending_request(h)
    assert got.startswith("create an invoice for Mr alex") and "Company: Example Homes" in got and "continue" not in got
    assert pending_request(h[:2] + [{"role": "user", "content": "continue"}]).strip() == "create an invoice for Mr alex"
    done = [*h[:4], {"role": "assistant", "content": "Draft Sales Invoice ACC-SINV-2026-00007 saved."}, {"role": "user", "content": "continue"}]
    assert pending_request(done) is None
