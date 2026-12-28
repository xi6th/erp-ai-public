"""Creating any record from the chat: read in code, handed to the site's create_document, worded in code."""
import json

from agent.erp import document_flow as f
from agent.runtime import pending_request


def fake(result, ok=True, seen=None):
    def call(name, args):
        if seen is not None:
            seen.append((name, args))
        return ok, result if isinstance(result, str) else json.dumps(result)
    return call


NEEDS = {"created": False, "doctype": "Lead", "still_needed": [{"field": "first_name", "label": "First Name", "ask": "x"}, {"field": "status", "label": "Status", "choices": ["Lead", "Open"]}]}
SAVED = {"created": "Lead CRM-LEAD-2026-00001", "status": "Saved", "link": "https://erp.test/app/lead/CRM-LEAD-2026-00001"}


def test_which_requests_are_taken():
    for t in ("create a lead", "Create a Task: Subject: Call Alex, Priority: High", "please add a new ToDo - description Ship it", "new Employee: first name Ada", "register a Fiscal Year"):
        assert f.is_create_request(t), t
    for t in ("create an invoice for Mr alex", "add a customer called Okafor", "create a report of sales", "add item to the cart please", "what is our profit", "create a chart of expenses: monthly",
              "make a sales order for Okafor", "record a payment from Kano"):
        assert not f.is_create_request(t), t


def test_the_whole_request_goes_to_create_document_and_the_questions_are_worded_in_code():
    seen = []
    agent, reply = f.create_document("create a lead", fake(NEEDS, seen=seen))
    assert agent == "schema" and seen == [("schema__create_document", {"values": "create a lead"})]
    assert "**First Name**" in reply and "one of: Lead, Open" in reply and "Nothing has been saved" in reply


def test_a_saved_record_is_linked_without_calling_it_a_draft():
    _, reply = f.create_document("create a lead: first name Ada", fake(SAVED))
    assert "[CRM-LEAD-2026-00001](https://erp.test/app/lead/CRM-LEAD-2026-00001)" in reply and "draft" not in reply


def test_a_doctype_the_site_does_not_know_is_left_to_the_agents_but_a_refusal_is_shown():
    assert f.create_document("create a flibbertigibbet", fake("There is no DocType called 'flibbertigibbet'.", ok=False)) is None
    assert f.create_document("add something", fake("Which kind of document should be created? Name it.", ok=False)) is None
    _, reply = f.create_document("create a Lead", fake("You do not have permission to create a Lead.", ok=False))
    assert reply.startswith("I could not create that") and "permission" in reply


def test_the_reply_to_the_question_travels_with_the_request():
    history = [{"role": "user", "content": "create a lead"},
               {"role": "assistant", "content": "To create the **Lead** I still need:\n\n- **First Name**\n\nSend them together in one message."},
               {"role": "user", "content": "First Name: Ada, Status: Open"}]
    task = pending_request(history)
    assert task and task.startswith("create a lead") and "First Name: Ada" in task
    assert f.is_create_request(task) and "First Name: Ada, Status: Open" in f.values_text(task) and f.SEPARATOR not in f.values_text(task)
    saved = history[:2] + [{"role": "assistant", "content": "I saved **Lead** [CRM-LEAD-1](https://x)."}, {"role": "user", "content": "Status: Open"}]
    assert pending_request(saved) is None  # that one was made: a new topic


def test_a_refusal_by_the_sites_own_checks_invites_a_corrected_answer_and_the_reply_is_taken_as_one():
    _, reply = f.create_document("create a lead\nStatus: Open", fake("The ERP refused the Lead: A Lead requires either a person's name or an organization's name", ok=False))
    assert "Send the missing or corrected details" in reply
    history = [{"role": "user", "content": "create a lead"}, {"role": "assistant", "content": reply}, {"role": "user", "content": "First Name: Ada"}]
    assert "First Name: Ada" in (pending_request(history) or "")
