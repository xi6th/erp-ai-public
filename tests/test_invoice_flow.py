import json

from agent.erp.invoice_flow import create_invoice, parse


def test_parse_request_and_reply():
    got = parse("create an invoice for Mr alex\n\nDetails you asked for:\nCustomer: alex, Company: Example Homes, Items: STANDARD RICE 5KG x 2 @ 9500")
    assert got == {"party": "alex", "company": "Example Homes", "items": "STANDARD RICE 5KG x 2 @ 9500"}


def test_parse_for_only():
    assert parse("create an invoice for Mr alex") == {"party": "Mr alex"}


def test_other_requests_are_left_alone():
    assert create_invoice("sales this month", lambda n, a: (True, "{}")) is None
    assert create_invoice("list customers", lambda n, a: (True, "{}")) is None


def test_missing_fields_are_listed_and_nothing_is_saved():
    seen = {}

    def call(name, args):
        seen.update(name=name, args=args)
        return True, json.dumps({"created": False, "still_needed": [{"field": "company", "label": "Company", "ask": "Which company?", "choices": ["A", "B"]}], "known_so_far": {"customer": "alex"}})

    agent, reply = create_invoice("create an invoice for Mr alex", call)
    assert seen["name"] == "accounts__create_sales_invoice" and seen["args"] == {"customer": "Mr alex"}
    assert "Which company?" in reply and "`A`" in reply and "Nothing has been saved" in reply


def test_created_draft_is_worded_with_its_link():
    res = {"created": "Sales Invoice ACC-SINV-1", "company": "Example Homes", "total": 19000.0, "link": "http://x/app/sales-invoice/ACC-SINV-1",
           "lines": [{"item": "Rice", "qty": 2.0, "rate": 9500.0}], "assumed": {"currency": "NGN"}}
    agent, reply = create_invoice("create an invoice for alex", lambda n, a: (True, json.dumps(res)))
    assert "ACC-SINV-1" in reply and "19,000.00" in reply and "not submitted" in reply


def test_purchase_invoice_uses_supplier():
    seen = {}
    create_invoice("create a purchase invoice for Acme", lambda n, a: (seen.update(n=n, a=a), (True, json.dumps({"created": False, "still_needed": []})))[1])
    assert seen["n"] == "accounts__create_purchase_invoice" and seen["a"] == {"supplier": "Acme"}


# --------------------------------------------------------------------------- everything is asked at once, and what was left blank is said afterwards


def test_other_labels_go_to_the_site_as_extra_fields_and_the_question_text_is_not_one_of_them():
    got = parse("create an invoice for Mr alex\n\nDetails you asked for:\nCustomer: alex, Company: Example, Items: Rice x 2 @ 500, PO No: PO-77, Cost Center: Main - A")
    assert got["items"] == "Rice x 2 @ 500" and got["extra"] == "PO No: PO-77, Cost Center: Main - A"
    assert "Details you asked for" not in json.dumps(got)


def test_one_message_asks_for_the_required_and_the_optional_fields_and_a_long_choice_list_is_cut():
    companies = [f"Company {i}" for i in range(60)]
    res = {"created": False, "still_needed": [{"field": "company", "label": "Company", "ask": "Which company?", "choices": companies}, {"field": "items", "label": "Items", "ask": "What is being invoiced?"}],
           "optional": [{"field": "cost_center", "label": "Cost Center"}, {"field": "po_no", "label": "Customer's Purchase Order"}], "known_so_far": {}}
    _, reply = create_invoice("create a sales invoice", lambda n, a: (True, json.dumps(res)))
    assert "**Required**" in reply and "**Optional**" in reply and "- **Cost Center**" in reply and "- **Customer's Purchase Order**" in reply
    assert "`Company 7`" in reply and "`Company 8`" not in reply and "and 52 more" in reply


def test_after_saving_the_fields_that_were_left_blank_are_named():
    saved = {"created": "Sales Invoice ACC-SINV-1", "company": "Example", "total": 19000.0, "lines": [{"item": "Rice", "qty": 2, "rate": 9500}], "assumed": {"company": "Example"},
             "link": "https://x/1", "left_blank": ["Cost Center", "Project"]}
    seen = {}
    _, reply = create_invoice("create an invoice for alex, PO No: PO-77", lambda n, a: (seen.update(args=a) or True, json.dumps(saved)))
    assert "**Not filled in:** Cost Center, Project" in reply
    assert seen["args"]["extra"] == "PO No: PO-77"
