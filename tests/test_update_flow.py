"""Changing records in code (agent/erp/update_flow.py), with a fake site."""
import json

from agent.erp.record_flow import record_request
from agent.erp.update_flow import is_update_request
from agent.runtime import pending_request

SAVED = "Sales Invoice ACC-SINV-2026-00006 was saved as a draft. Not filled in: Remarks."


def site(log, reply=None):
    def call(tool, args):
        log.append((tool, args))
        return True, json.dumps(reply or {"updated": "Sales Invoice ACC-SINV-2026-00006", "changed": [
            {"label": "Quantity of DESKTOP CABLE", "from": 10.0, "to": 2.0}, {"label": "Total", "from": 800.0, "to": 160.0}]})
    return call


def test_update_the_invoice_to_a_quantity_goes_to_the_invoice_made_in_the_chat():
    log = []
    got = record_request("update the invoice to 2 quantity", SAVED, site(log), SAVED)
    assert log == [("accounts__update_invoice", {"invoice": "ACC-SINV-2026-00006", "quantity": 2.0})]
    assert "**Quantity of DESKTOP CABLE**: 10 → 2" in got[1] and "**Total**: 800 → 160" in got[1]


def test_a_named_invoice_item_and_rate_are_passed_on():
    log = []
    record_request("change the rate of desktop cable to 90 on ACC-SINV-2026-00004", "", site(log))
    assert log[0] == ("accounts__update_invoice", {"invoice": "ACC-SINV-2026-00004", "rate": 90.0, "item": "desktop cable"})


def test_no_invoice_in_the_chat_or_a_report_is_left_to_the_agents():
    log = []
    assert record_request("update the invoice to 2 quantity", "Here are your leads.", site(log), "Here are your leads.") is None and not log
    assert not is_update_request("show the invoice report") and not is_update_request("what is the total invoice amount")


def test_missing_details_are_asked_in_one_message_and_the_reply_finishes_the_job():
    asking = {"updated": False, "doctype": "Sales Invoice", "name": "ACC-SINV-2026-00006", "still_needed": [
        {"field": "item", "label": "Item", "ask": "Which item?", "choices": ["DESKTOP CABLE (10 x 80)", "CABLE TIE (5 x 3)"]}]}
    log = []
    question = record_request("update the invoice to 2 quantity", SAVED, site(log, asking), SAVED)[1]
    assert "I still need" in question and "**Item**: Which item?" in question and "CABLE TIE" in question
    history = [{"role": "user", "content": "create an invoice"}, {"role": "assistant", "content": SAVED},
               {"role": "user", "content": "update the invoice to 2 quantity"}, {"role": "assistant", "content": question},
               {"role": "user", "content": "Item: DESKTOP CABLE"}]
    task = pending_request(history)
    assert task and task.startswith("update the invoice to 2 quantity") and "Item: DESKTOP CABLE" in task
    log.clear()
    record_request(task, "", site(log), SAVED)
    assert log[0] == ("accounts__update_invoice", {"invoice": "ACC-SINV-2026-00006", "quantity": 2.0, "item": "DESKTOP CABLE"})


def test_other_records_go_to_update_document_with_their_values():
    log = []
    got = record_request("update the lead Ada Obi: Status: Closed", "", site(log, {"updated": "Lead Ada Obi", "changed": [{"label": "Status", "from": "Open", "to": "Closed"}]}))
    assert log[-1] == ("schema__update_document", {"doctype": "lead", "name": "Ada Obi", "values": "Status: Closed"}) and "Open → Closed" in got[1]
    assert record_request("change the lead Ada Obi", "", site([])) is None


def test_a_bare_update_to_a_quantity_changes_the_invoice_just_shown_in_the_chat():
    log = []
    for text in ("update to 2 quantity", "make it 2 units", "change the quantity to 2"):
        log.clear()
        got = record_request(text, SAVED, site(log), SAVED)
        assert log == [("accounts__update_invoice", {"invoice": "ACC-SINV-2026-00006", "quantity": 2.0})], text
        assert "10 → 2" in got[1]
    assert record_request("update to 2 quantity", "Here are your leads.", site(log), "Here are your leads.") is None
    assert record_request("change the customer to Ada", SAVED, site(log), SAVED) is None
