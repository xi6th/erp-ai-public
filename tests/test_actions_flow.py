"""Submit / cancel / approve / bulk change / convert in code (agent/erp/record_flow.py), with a fake site."""
import json

from agent.erp.record_flow import record_request

PREVIEW = {"confirm_needed": True, "ref": "A7J9K8", "title": "Submit Sales Invoice ACC-SINV-2026-00007", "lines": ["**Customer**: Ada", "**Total**: NGN 160.00"], "minutes": 10}


def site(log):
    def call(tool, args):
        log.append((tool, args))
        if tool == "schema__confirm_action":
            return True, json.dumps({"done": "submitted", "summary": "Submitted Sales Invoice ACC-SINV-2026-00007."})
        if tool == "schema__convert_document":
            if args["from_doctype"].lower() not in ("quotation", "sales order"):
                return False, f"There is no DocType called '{args['from_doctype']}'."
            return True, json.dumps({"created": "Sales Order SO-1", "summary": "Made Sales Order **SO-1** from Quotation Q-1."})
        if args["doctype"].lower() not in ("sales invoice", "lead", "purchase order"):
            return False, f"There is no DocType called '{args['doctype']}'."
        return True, json.dumps(PREVIEW | ({"title": "Change 3 Lead record(s)"} if tool == "schema__bulk_update_documents" else {}))
    return call


def run(task, last="", recent=""):
    log = []
    return record_request(task, last, site(log), recent), log


def test_submit_shows_a_preview_with_the_reference():
    got, log = run("submit sales invoice ACC-SINV-2026-00007")
    assert log[-1][0] == "schema__submit_document" and log[-1][1]["doctype"] == "sales invoice"
    assert "Nothing has changed yet. Reply **yes** to confirm (reference `A7J9K8`" in got[1]


def test_yes_after_a_preview_confirms_it_and_no_leaves_it():
    preview = "Reply **yes** to confirm (reference `A7J9K8`, valid for 10 minutes)"
    got, log = run("yes", last=preview)
    assert log == [("schema__confirm_action", {"ref": "A7J9K8"})] and "Submitted" in got[1]
    got, log = run("no", last=preview)
    assert log == [] and "Nothing was changed" in got[1]
    assert run("show me my open leads", last=preview)[1][-1][0] != "schema__confirm_action"  # anything else lets it lapse


def test_submit_it_uses_the_invoice_just_mentioned():
    got, log = run("submit it", recent="I saved **Sales Invoice** `ACC-SINV-2026-00007`")
    assert log[-1] == ("schema__submit_document", {"doctype": "Sales Invoice", "name": "ACC-SINV-2026-00007"})
    assert run("submit it")[0] is None


def test_cancel_my_subscription_is_not_a_record_action():
    assert run("cancel my subscription")[0] is None


def test_approve_and_reject_pass_the_workflow_action():
    _, log = run("reject purchase order PUR-ORD-2026-00003")
    assert log[-1][0] == "schema__approve_document" and log[-1][1]["action"] == "Reject"


def test_convert_a_quotation_to_a_sales_order():
    got, log = run("convert quotation SAL-QTN-2026-00001 to sales order: Delivery Date: 2027-01-15")
    assert log[-1] == ("schema__convert_document", {"from_doctype": "quotation", "to_doctype": "sales order", "name": "SAL-QTN-2026-00001", "values": "Delivery Date: 2027-01-15"})
    assert "Made Sales Order **SO-1**" in got[1]


def test_bulk_change_previews_how_many_records_change():
    got, log = run("bulk update leads where Status: Open set Status: Closed")
    assert log[-1][0] == "schema__bulk_update_documents" and log[-1][1] == {"doctype": "lead", "filters": "Status: Open", "values": "Status: Closed"} or log[-1][1]["doctype"] == "leads"
    assert "Change 3 Lead record(s)" in got[1]
    got, log = run("set the status of all leads where Source: Web to Closed")
    assert log[-1][1]["values"] == "status: Closed" and log[-1][1]["filters"] == "Source: Web"


def test_send_reminders_goes_to_the_reminder_tool_with_a_preview():
    log = []
    preview = {"confirm_needed": True, "ref": "RMD123", "title": "Send 2 payment reminder email(s)", "lines": ["**Ada**: NGN 5.00"], "minutes": 10}
    def call(tool, args):
        log.append((tool, args))
        return True, json.dumps(preview)
    got = record_request("send payment reminders to Ada Obi", "", call)
    assert log == [("accounts__send_payment_reminders", {"customer": "Ada Obi"})] and "reference `RMD123`" in got[1]
    log.clear()
    record_request("send reminders to all customers", "", call)
    assert log == [("accounts__send_payment_reminders", {})]
