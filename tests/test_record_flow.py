"""List / show / change / delete in code (agent/erp/record_flow.py), with a fake site."""
import json

from agent.erp.record_flow import record_request

KNOWN = {"lead", "todo", "task"}


def site(log):
    def call(tool, args):
        log.append((tool, args))
        if args["doctype"].lower() not in KNOWN:
            return False, f"There is no DocType called '{args['doctype']}'."
        dt = args["doctype"].title()
        if tool == "schema__list_documents":
            return True, json.dumps({"listed": True, "doctype": dt, "count": 1, "shown": 1, "columns": [{"field": "name", "label": "Name"}], "rows": [{"name": "L1"}]})
        if tool == "schema__get_document":
            return True, json.dumps({"doctype": dt, "name": args["name"], "fields": [{"label": "Status", "value": "Open"}], "tables": {}})
        if tool == "schema__update_document":
            return True, json.dumps({"updated": f"{dt} {args['name']}", "changed": [{"label": "Status", "from": "Open", "to": "Closed"}]})
        if args.get("confirm"):
            return True, json.dumps({"deleted": f"{dt} {args['name']}"})
        return True, json.dumps({"deleted": False, "confirm_needed": True, "doctype": dt, "name": args["name"], "title": args["name"]})
    return call


def run(task, last=""):
    log = []
    return record_request(task, last, site(log)), log


def test_a_list_names_the_doctype_and_carries_the_filters():
    got, log = run("list all leads where Status: Open")
    assert "**1 Lead record**" in got[1]
    assert log[-1] == ("schema__list_documents", {"doctype": "lead", "filters": "Status: Open"})


def test_a_record_name_after_the_doctype_shows_that_record():
    got, log = run("show me lead Ada Obi")
    assert "| Status | Open |" in got[1] and log[-1] == ("schema__get_document", {"doctype": "lead", "name": "Ada Obi"})


def test_update_needs_label_value_and_passes_the_values_on():
    got, log = run("update the lead Ada Obi: Status: Closed")
    assert "Open → Closed" in got[1] and log[-1][1] == {"doctype": "lead", "name": "Ada Obi", "values": "Status: Closed"}
    assert run("change the lead Ada Obi")[0] is None  # no values: left to the agents


def test_delete_asks_and_only_the_yes_that_follows_deletes():
    got, log = run("delete the task TASK-1")
    assert "Reply **yes**" in got[1] and "confirm" not in log[-1][1]
    done, log = run("yes", got[1])
    assert done[1] == "I deleted **Task TASK-1**." and log[-1][1]["confirm"] is True
    kept, _ = run("no", got[1])
    assert "Nothing was deleted" in kept[1]
    assert run("yes", "Here are your leads.")[0] is None  # no question was open: nothing to confirm
    other, log = run("list leads", got[1])
    assert other is not None and log[-1][0] == "schema__list_documents"  # another request lets the question lapse


def test_what_has_its_own_tool_or_is_not_a_doctype_is_left_alone():
    for task in ("list all customers", "show me the sales invoices", "delete the invoice ACC-1", "show me something odd", "what is the weather", "update item rice: rate: 5"):
        assert run(task)[0] is None, task
