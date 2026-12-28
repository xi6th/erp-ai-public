from agent.structure import load, save


def test_save_reports_change_and_ignores_repeats(tmp_path):
    assert save(tmp_path, "abc12345", {"Lead": {"fields": 3}}) is True
    assert save(tmp_path, "abc12345", {"Lead": {"fields": 3}}) is False
    assert save(tmp_path, "def67890", {"Lead": {"fields": 4}}) is True
    assert load(tmp_path)["doctypes"]["Lead"]["fields"] == 4


def test_load_of_nothing_is_empty(tmp_path):
    assert load(tmp_path) == {}


def test_a_site_doctype_in_a_covered_module_routes_to_that_specialist():
    from agent.erp.orchestrator import plan
    from agent.structure import doctype_in

    shape = {"Lead": {"module": "CRM"}, "Lead Source": {"module": "CRM"}, "Sales Invoice Item": {"module": "Accounts", "child": True},
             "Loan Application": {"module": "Loans"}, "Pick List": {"module": "Stock"}}
    assert doctype_in("anything on the lead source", shape) == ("Lead Source", "crm")  # longest name wins
    assert doctype_in("sales invoice item", shape) is None  # child tables are not routed
    assert doctype_in("a loan application", shape) is None  # no specialist covers that module
    p = plan("who touched the pick list yesterday", structure=shape)
    assert not p.fallback and p.assignments[0].module == "stock"
    assert plan("who touched the pick list yesterday").fallback  # no map: unchanged behaviour
