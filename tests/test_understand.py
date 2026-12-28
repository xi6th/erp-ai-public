import json

from agent.client import ChatClient
from agent.erp.understand import looks_like_ranked_list, ranked_list
from agent.types import TurnResult


def _turn(**intent):
    return lambda messages, tools, on_delta: TurnResult(200, json.dumps(intent))


def test_which_requests_are_read_by_the_model():
    assert looks_like_ranked_list("list the last 5 sales invoices")
    assert looks_like_ranked_list("3 biggest purchase orders")
    for task in ("sales last month", "top 5 customers by sales", "best selling items", "what is a sales invoice", "delete the last invoice"):
        assert not looks_like_ranked_list(task), task


def test_count_and_order_reach_the_site():
    seen = {}

    def call(name, args):
        seen.update(args)
        return True, json.dumps({"listed": True, "doctype": "Sales Invoice", "order": "newest", "count": 54, "columns": [{"field": "name", "label": "Name"}], "rows": [{"name": "SINV-1"}]})

    reply = ranked_list("list the last 5 sales invoices", _turn(list=True, doctype="Sales Invoice", limit=5, order="newest"), call)
    assert {k: seen[k] for k in ("doctype", "order", "limit")} == {"doctype": "Sales Invoice", "order": "newest", "limit": 5}
    assert "SINV-1" in reply


def test_count_and_order_are_read_from_the_words_and_unpaid_is_left_alone():
    wrong = _turn(list=True, doctype="Purchase Order", order="oldest")
    seen = {}

    def call(name, args):
        seen.update(args)
        return False, ""

    ranked_list("show me the 3 biggest purchase orders", wrong, call)
    assert seen["limit"] == 3 and seen["order"] == "largest"
    assert not looks_like_ranked_list("top 5 unpaid invoices")


def test_unsure_answers_go_back_to_normal_routing():
    def call(name, args):
        return True, json.dumps({"listed": True, "rows": []})  # an old site: no "order" in the answer

    for turn in (_turn(list=False), _turn(list=True, doctype="Sales Invoice", other=True), lambda *a: TurnResult(200, "no idea"), _turn(list=True, doctype="Sales Invoice")):
        assert ranked_list("latest 5 invoices", turn, call) is None


def test_replies_are_capped_and_thinking_is_off(monkeypatch):
    sent = {}

    def fake(req, timeout):
        sent.update(json.loads(req.data))
        raise OSError("stop here")

    monkeypatch.setattr("urllib.request.urlopen", fake)
    try:
        ChatClient(base_url="http://vllm:8000/v1", model="erp").turn([], [])
    except Exception:
        pass
    assert sent["max_tokens"] == 2000
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
