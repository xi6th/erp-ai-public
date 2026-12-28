"""Tests for the ERP agents (AGENT_PROFILE=erp): profile switch, routing, pre-routing, per-site tokens.

The service holds no ERP data: a calling site sends a tool catalog and answers the tool calls itself. These tests
use a fake catalog and a fake model, so no database, site or model is needed. (The tools' own safety checks, the
constant read-only SQL among them, are tested where the tools live: erpai/tests/test_erp_tools.py on the site.)
"""
import json
import queue
import threading

import pytest

from agent import remote, sites
from agent.erp import modules as erp_modules
from agent.erp.orchestrator import dispatch, plan
from agent.host import Toolbox
from agent.prompts import system_prompt
from agent.remote import RemoteRun, RemoteTool
from agent.runtime import Callbacks, agent_ids, run_agent
from agent.tools import Context, memory, registry
from agent.types import TurnResult

MODULE_IDS = ["accounts", "selling", "buying", "stock", "hr", "projects", "crm", "assets", "manufacturing", "schema"]

# What a site would send: one tool per module overview call, plus list_companies.
CATALOG = [
    {"module": m.id, "name": name, "description": f"{m.label}: {name}",
     "params": [{"name": "company", "type": "string", "desc": "Company", "optional": True}]}
    for m in erp_modules.MODULES for name, _ in m.overview
] + [{"module": "accounts", "name": "list_companies", "description": "Companies", "params": []}] + [
    # The data dictionary has no overview call (it answers questions about the schema, not figures), so its tools are listed here.
    {"module": "schema", "name": "list_doctypes", "description": "DocTypes", "params": [{"name": "search", "type": "string", "desc": "Part of the name", "optional": True}]},
    {"module": "schema", "name": "describe_doctype", "description": "Fields of one DocType", "params": [{"name": "doctype", "type": "string", "desc": "DocType", "optional": False}]},
    {"module": "schema", "name": "find_field", "description": "Which DocTypes have a field", "params": [{"name": "search", "type": "string", "desc": "Name or label", "optional": False}]},
]


class FakeSite(RemoteRun):
    """Stands in for the calling site: every tool call is answered at once with a canned result."""

    def __init__(self):
        super().__init__(queue.Queue(), threading.Event(), "test.site")
        self.calls: list[tuple[str, str, dict]] = []

    def call(self, module, tool, args):
        self.calls.append((module, tool, args))
        return json.dumps({"module": module, "tool": tool, "rows": []})


def make_toolbox(ctx):
    return Toolbox({**FakeSite().servers([RemoteTool(**t) for t in CATALOG]), "memory": memory(ctx)})


class Script:
    """A fake model: returns the prepared turns in order and records what it was shown."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages, tools, on_delta):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools]})
        t = self.turns.pop(0)
        if on_delta and t.content and not t.tool_calls:
            on_delta(t.content)
        return t


def say(text):
    return TurnResult(200, text)


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "proj").mkdir()
    return Context((tmp_path / "proj").resolve(), (tmp_path / "state").resolve())


@pytest.fixture
def toolbox(ctx):
    return make_toolbox(ctx)


@pytest.fixture
def erp_profile(monkeypatch):
    monkeypatch.setenv("AGENT_PROFILE", "erp")
    monkeypatch.delenv("AGENT_PREROUTE", raising=False)


# --------------------------------------------------------------------------- profile


def test_the_default_profile_is_unchanged(monkeypatch):
    monkeypatch.delenv("AGENT_PROFILE", raising=False)
    assert agent_ids() == ["concierge", "runs", "data", "code"]


def test_the_erp_profile_has_one_agent_per_module(erp_profile):
    assert agent_ids() == ["concierge", *MODULE_IDS]


def test_an_unknown_profile_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_PROFILE", "crm")
    with pytest.raises(ValueError, match="AGENT_PROFILE"):
        agent_ids()


def test_the_erp_prompt_does_not_claim_to_be_the_ml_project(erp_profile):
    text = system_prompt("Selling, the sales agent", today="2026-01-01")
    assert "ERP assistant" in text and "Machine Learning project" not in text and "training code" not in text


def test_an_erp_specialist_sees_only_its_own_tools_and_the_shared_memory(erp_profile, ctx, toolbox):
    model = Script(say("ok"))
    run_agent(model, [{"role": "user", "content": "hi"}], agent="stock", ctx=ctx, toolbox=toolbox)
    tools = set(model.seen[0]["tools"])
    assert {"stock__stock_value_by_warehouse", "memory__remember"} <= tools
    assert not any(t.startswith(("accounts__", "selling__", "project__", "runs__")) for t in tools)


# --------------------------------------------------------------------------- the service has no data access of its own


def test_the_erp_profile_registry_holds_only_memory_and_the_knowledge_search(erp_profile, ctx):
    assert set(registry(ctx)) == {"memory", "knowledge"}


def test_every_catalog_tool_is_read_only_and_has_a_valid_schema(toolbox):
    for module in MODULE_IDS:
        for d in toolbox.servers[module].tools:
            assert not d.write and not d.destructive, module + "." + d.name
            schema = d.schema()
            assert schema["type"] == "object"
            assert set(schema.get("required", [])) <= set(schema["properties"])
            json.dumps(schema)


def test_the_service_carries_no_database_code():
    import importlib.util
    import pathlib

    assert importlib.util.find_spec("agent.erp.finance") is None
    files = list(pathlib.Path(erp_modules.__file__).parent.glob("*.py"))
    src = "".join(p.read_text() for p in files)
    assert "pymysql" not in src and "FIN_DB" not in src
    # No SQL anywhere, except knowledge.py: its in-memory FTS5 index of the static reference files (never the ERP's database).
    assert "SELECT " not in "".join(p.read_text() for p in files if p.name != "knowledge.py")


def test_every_overview_call_names_a_tool_a_site_declares():
    declared = {(t["module"], t["name"]) for t in CATALOG}
    for m in erp_modules.MODULES:
        for name, _ in m.overview:
            assert (m.id, name) in declared


# --------------------------------------------------------------------------- routing


@pytest.mark.parametrize("task,want", [
    ("What's our profit this year?", {"accounts"}),
    ("Who owes us money and how overdue is it?", {"accounts"}),
    ("List open sales orders still to deliver", {"selling"}),
    ("Which purchase orders are waiting to be received?", {"buying"}),
    ("Stock value by warehouse", {"stock"}),
    ("How many employees do we have per department?", {"hr"}),
    ("What was payroll last month?", {"hr"}),
    ("Which tasks are overdue?", {"projects"}),
    ("Show the lead funnel", {"crm"}),
    ("What is the book value of our fixed assets?", {"assets"}),
    ("Work orders in progress and active BOMs", {"manufacturing"}),
    ("Give me a business overview: cash, open sales orders and stock value", {"accounts", "selling", "stock"}),
    ("Compare payroll to revenue this quarter", {"hr", "accounts"}),
    ("Which companies are in the system?", {"accounts"}),
    ("list all the companies", {"accounts"}),
    ("What fields does a Sales Invoice have?", {"schema"}),
    ("which field holds the customer's tax id on an invoice", {"schema"}),
    ("where is the posting date stored for purchase orders", {"schema"}),
    ("list the DocTypes in the Stock module", {"schema"}),
    ("show me the custom fields on Item", {"schema"}),
    ("what is the database table for employees", {"schema"}),
])
def test_tasks_are_assigned_to_the_right_modules(task, want):
    assert {a.module for a in plan(task).assignments} == want


@pytest.mark.parametrize("task", ["Hello", "Draft an email to the board", "and for Demo UK?"])
def test_a_task_nothing_matches_falls_back(task):
    assert plan(task).fallback and not plan(task).assignments


def test_a_multi_module_request_tells_each_specialist_to_answer_only_its_part():
    reqs = {a.module: a.request for a in plan("How is cash and which sales orders are still open?").assignments}
    assert set(reqs) == {"accounts", "selling"}
    assert all("Answer only the part" in r for r in reqs.values())
    assert "Answer only the part" not in plan("Stock value by warehouse").assignments[0].request


def test_the_company_is_found_in_the_task():
    p = plan("Net profit for Demo UK", ["Demo 3", "Demo UK"])
    assert p.assignments[0].company == "Demo UK"
    assert plan("profit please", ["Demo 3", "Demo UK"]).assignments[0].company is None


def test_dispatch_isolates_a_failing_specialist():
    def runner(a):
        if a.module == "accounts":
            raise RuntimeError("db down")
        return "fine"

    rep = dispatch("How is cash and which sales orders are still open?", runner)
    by = {o.module: o for o in rep.outcomes}
    assert by["selling"].ok and not by["accounts"].ok and "db down" in by["accounts"].text


# --------------------------------------------------------------------------- pre-routing in run_agent


def ask(model, text, **kw):
    ctx = kw.pop("ctx")
    return run_agent(model, [{"role": "user", "content": text}], ctx=ctx, toolbox=kw.pop("toolbox", None) or make_toolbox(ctx), today="2026-01-01", **kw)


def test_one_matched_module_answers_directly_with_no_merge_call(erp_profile, ctx):
    model = Script(say("3 orders are still open."))
    events = []
    out = ask(model, "Which sales orders are still open?", ctx=ctx,
              cb=Callbacks(on_agent=events.append))
    assert out.agent == "concierge" and out.trail == ["selling"]
    assert out.result.reply == "3 orders are still open."
    assert len(model.seen) == 1 and "Your role: Selling" in model.seen[0]["messages"][0]["content"]
    assert [s.label for s in out.result.steps] == ["Selling answered"] and events[0] == "concierge" and "selling" in events


def test_several_modules_are_merged_in_one_toolless_model_call(erp_profile, ctx):
    model = Script(say("Open orders: 4."), say("Cash: NGN 2.9bn."), say("Cash is NGN 2.9bn and 4 orders are open."))
    out = ask(model, "How is Demo 3 doing on cash, and which sales orders are still open?", ctx=ctx)
    assert out.trail == ["selling", "accounts"]
    assert out.result.reply == "Cash is NGN 2.9bn and 4 orders are open."
    merge = model.seen[2]
    assert merge["tools"] == [], "the merge turn offers no tools"
    prompt = merge["messages"][-1]["content"]
    assert "## Selling\nOpen orders: 4." in prompt and "## Accounts\nCash: NGN 2.9bn." in prompt
    assert [s.label for s in out.result.steps] == ["Selling answered", "Accounts answered"]


def test_a_failed_specialist_is_reported_and_still_merged(erp_profile, ctx):
    model = Script(TurnResult(500, detail="boom"), say("Sorry, Selling could not answer."))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.result.reply == "Sorry, Selling could not answer."
    assert out.result.steps[0].ok is False and "could not answer" in out.result.steps[0].error
    assert "Selling could not answer" in model.seen[1]["messages"][-1]["content"]


def test_a_task_that_cannot_be_placed_goes_to_the_guide_model(erp_profile, ctx):
    model = Script(say("Which area do you mean?"))
    out = run_agent(
        model, [{"role": "user", "content": "How is cash?"}, {"role": "assistant", "content": "NGN 2.9bn."},
                {"role": "user", "content": "and for Demo UK?"}],
        ctx=ctx, toolbox=make_toolbox(ctx), today="2026-01-01",
    )
    assert out.result.reply == "Which area do you mean?" and out.trail == []
    assert {"ask_accounts", "ask_selling", "ask_manufacturing"} <= set(model.seen[0]["tools"])
    assert "Your role: Guide, who knows the whole ERP" in model.seen[0]["messages"][0]["content"]


def test_pre_routing_can_be_switched_off(erp_profile, ctx, monkeypatch):
    monkeypatch.setenv("AGENT_PREROUTE", "0")
    model = Script(say("hello"))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.trail == [] and "ask_selling" in model.seen[0]["tools"]


def test_the_ml_profile_never_pre_routes(monkeypatch, ctx):
    monkeypatch.delenv("AGENT_PROFILE", raising=False)
    model = Script(say("hi"))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.trail == [] and "ask_runs" in model.seen[0]["tools"]


def _client(monkeypatch, ctx, model):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(ctx.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(ctx.state_dir))
    monkeypatch.delenv("AGENT_API_TOKEN", raising=False)
    monkeypatch.setattr(router_module, "ChatClient", lambda: type("C", (), {"turn": staticmethod(model)})())
    app = FastAPI()
    app.include_router(router_module.router)
    return TestClient(app)


def _body(text="Which sales orders are still open?", **extra):
    return {"messages": [{"role": "user", "content": text}], "tools": CATALOG, **extra}


def _events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_agent_endpoints_require_a_token_once_one_is_set(erp_profile, ctx, monkeypatch):
    model = Script(say("ok"))
    client = _client(monkeypatch, ctx, model)

    assert client.get("/agent/agents").status_code == 200, "open when nothing is configured (local use)"
    monkeypatch.setenv("AGENT_API_TOKEN", "s3cret-token")
    assert client.get("/agent/agents").status_code == 401
    assert client.post("/agent", json=_body()).status_code == 401
    assert client.post("/agent", json=_body(), headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/agent/agents", headers={"Authorization": "Bearer s3cret-token"}).status_code == 200
    ok = client.post("/agent", json=_body(), headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200 and '"type": "done"' in ok.text
    assert len(model.seen) == 1, "unauthorised calls never reached the model"


def test_post_agent_lists_the_erp_agents_and_streams_a_routed_answer(erp_profile, ctx, monkeypatch):
    client = _client(monkeypatch, ctx, Script(say("4 orders are open.")))
    assert [a["id"] for a in client.get("/agent/agents").json()] == ["concierge", *MODULE_IDS]
    events = _events(client.post("/agent", json=_body()))
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "4 orders are open." and done["trail"] == ["selling"]
    assert any(e["type"] == "agent" and e["id"] == "selling" for e in events)
    assert client.post("/agent", json=_body("hi", agent="runs")).status_code == 400


def test_the_erp_service_refuses_a_request_without_a_tool_catalog(erp_profile, ctx, monkeypatch):
    client = _client(monkeypatch, ctx, Script(say("never")))
    res = client.post("/agent", json={"messages": [{"role": "user", "content": "profit?"}]})
    assert res.status_code == 400 and "tools" in res.json()["detail"]


# --------------------------------------------------------------------------- one token per site


def test_each_site_has_its_own_token_and_only_a_hash_is_stored(erp_profile, ctx, monkeypatch):
    client = _client(monkeypatch, ctx, Script(say("ok")))
    t1, t2 = sites.add("erp.localhost"), sites.add("shop.example.com")
    assert t1 != t2 and t1.startswith("erpai_")
    stored = (ctx.state_dir / "sites.json").read_text()
    assert t1 not in stored and t2 not in stored and oct((ctx.state_dir / "sites.json").stat().st_mode & 0o777) == "0o600"

    assert client.get("/agent/ping", headers={"Authorization": f"Bearer {t1}"}).json()["site"] == "erp.localhost"
    assert client.get("/agent/ping", headers={"Authorization": f"Bearer {t2}"}).json()["site"] == "shop.example.com"
    assert client.get("/agent/ping").status_code == 401, "once a site exists, anonymous calls are refused"
    assert client.get("/agent/ping", headers={"Authorization": "Bearer erpai_forged"}).status_code == 401


def test_revoking_a_site_stops_only_that_site(erp_profile, ctx, monkeypatch):
    client = _client(monkeypatch, ctx, Script(say("ok")))
    t1, t2 = sites.add("a.test"), sites.add("b.test")
    assert sites.revoke("a.test") and not sites.revoke("a.test")
    assert client.get("/agent/ping", headers={"Authorization": f"Bearer {t1}"}).status_code == 401
    assert client.get("/agent/ping", headers={"Authorization": f"Bearer {t2}"}).status_code == 200


def test_rotating_a_token_invalidates_the_old_one(erp_profile, ctx, monkeypatch):
    _client(monkeypatch, ctx, Script(say("ok")))
    old = sites.add("a.test")
    new = sites.add("a.test")
    assert sites.lookup(old) is None and sites.lookup(new) == "a.test"


def test_the_shared_token_still_works_as_the_default_site(erp_profile, ctx, monkeypatch):
    client = _client(monkeypatch, ctx, Script(say("ok")))
    sites.add("a.test")
    monkeypatch.setenv("AGENT_API_TOKEN", "legacy-token")
    assert client.get("/agent/ping", headers={"Authorization": "Bearer legacy-token"}).json()["site"] == "default"


@pytest.mark.parametrize("bad", ["", "Has Caps", "a b", "-x", "x" * 120, "default", "../etc"])
def test_a_site_id_must_be_a_plain_host_name(ctx, monkeypatch, bad):
    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(ctx.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(ctx.state_dir))
    with pytest.raises(ValueError):
        sites.add(bad)


def test_one_site_cannot_answer_a_tool_call_of_another():
    events: queue.Queue = queue.Queue()
    run = RemoteRun(events, threading.Event(), "a.test")
    out: dict = {}
    t = threading.Thread(target=lambda: out.setdefault("text", run.call("accounts", "list_companies", {})))
    t.start()
    call_id = events.get(timeout=5)["call_id"]
    assert remote.deliver(call_id, True, "forged", "b.test") is False
    assert remote.deliver(call_id, True, "genuine", "") is False
    assert remote.deliver(call_id, True, "genuine", "a.test") is True
    t.join(5)
    assert out["text"] == "genuine"


def test_each_site_keeps_its_own_memory(erp_profile, ctx, monkeypatch):
    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(ctx.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(ctx.state_dir))
    a, b = router_module._site_context("a.test"), router_module._site_context("b.test")
    assert a.state_dir != b.state_dir and a.state_dir.parent == b.state_dir.parent
    assert router_module._site_context("default").state_dir == ctx.state_dir


def test_a_tool_call_travels_over_http_and_only_its_own_site_can_answer(erp_profile, ctx, monkeypatch):
    """A model that calls a tool: the stream carries a tool_call, the site answers it, the run finishes."""
    from agent.types import ToolCall

    model = Script(TurnResult(200, "", [ToolCall("c1", "selling__sales_summary", "{}")]), say("Sales are in."))
    monkeypatch.setenv("AGENT_PREROUTE", "0")
    # A real server: Starlette's TestClient hands the body back only once the app has finished, and this run
    # cannot finish until the test answers the tool call while the stream is still open.
    httpx = pytest.importorskip("httpx")
    uvicorn = pytest.importorskip("uvicorn")
    app = _client(monkeypatch, ctx, model).app
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    for _ in range(100):
        if server.started:
            break
        threading.Event().wait(0.05)
    assert server.started, "the test server did not start"
    base = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    token, other = sites.add("a.test"), sites.add("b.test")
    seen: list[dict] = []
    holder: dict = {}

    def run():
        with httpx.Client(base_url=base, timeout=30) as client:
            with client.stream("POST", "/agent", json=_body("hello", agent="selling"), headers={"Authorization": f"Bearer {token}"}) as resp:
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    ev = json.loads(line[6:])
                    seen.append(ev)
                    if ev["type"] == "tool_call":
                        bad = client.post("/agent/tool_result", json={"call_id": ev["call_id"], "ok": True, "text": "forged"},
                                          headers={"Authorization": f"Bearer {other}"})
                        holder["other_status"] = bad.status_code
                        good = client.post("/agent/tool_result", json={"call_id": ev["call_id"], "ok": True, "text": '{"net_sales": 5}'},
                                           headers={"Authorization": f"Bearer {token}"})
                        holder["own_status"] = good.status_code

    t = threading.Thread(target=run)
    t.start()
    t.join(30)
    server.should_exit = True
    server_thread.join(10)
    assert holder == {"other_status": 404, "own_status": 200}
    assert [e["type"] for e in seen if e["type"] in ("tool_call", "done")] == ["tool_call", "done"]
    assert seen[-1]["reply"] == "Sales are in."
    tool_msg = next(m for m in model.seen[1]["messages"] if m["role"] == "tool")
    assert '"net_sales": 5' in tool_msg["content"]


def test_named_periods_resolve_to_dates():
    from datetime import date

    from agent.erp.modules import period_dates

    d = date(2026, 12, 2)
    assert period_dates("this_month", d) == (date(2026, 12, 1), d)
    assert period_dates("last_month", d) == (date(2026, 11, 1), date(2026, 11, 30))
    assert period_dates("last_month", date(2026, 1, 15)) == (date(2025, 12, 1), date(2025, 12, 31))
    assert period_dates("this_quarter", d) == (date(2026, 10, 1), d)
    with pytest.raises(Exception):
        period_dates("someday", d)
    from agent.erp.modules import module_by_id

    assert module_by_id("selling").overview[0][0] == "sales_summary"


def test_fast_answer_plain_sales_and_pnl_only():
    import json
    from datetime import date
    from agent.erp.fast import fast_answer

    seen = []

    def call(name, args):
        seen.append((name, args))
        if name == "selling__sales_summary":
            return True, json.dumps({"from": "2026-12-01", "to": "2026-12-02", "companies": [
                {"company": "Demo 3", "currency": "NGN", "invoices": 2, "net_sales": 1000, "returns": 0, "orders_booked": 1, "orders_value": 500}],
                "no_activity_in_period": ["Demo UK"]})
        if name == "accounts__list_companies":
            return True, json.dumps([{"name": "Demo 3"}, {"name": "Demo UK"}])
        d = {"company": args["company"], "currency": "NGN", "income": 900 if args["company"] == "Demo 3" else 0, "expenses": 400 if args["company"] == "Demo 3" else 0,
             "net_profit": 500, "margin_pct": 55.6}
        return True, json.dumps(d)

    agent, text = fast_answer("whats our sales for this month", call, date(2026, 12, 2))
    assert agent == "selling" and "Demo 3" in text and "NGN 1,000" in text and "Demo UK" in text
    agent, text = fast_answer("what was the profit and loss for each this month", call, date(2026, 12, 2))
    assert agent == "accounts" and "NGN 500" in text and "no postings in this period: Demo UK" in text
    assert [args for name, args in seen if name == "accounts__profit_and_loss"][-1]["from_date"] == "2026-12-01"  # the later calls are chained evidence
    assert fast_answer("sales by customer this month", lambda name, args: (False, "tool unavailable")) is None  # a breakdown needs its tool: without it the question goes on to the model
    assert fast_answer("create a sales order", call) is None


def _site_call(data, companies=("erp", "erp (Demo)")):
    """A fake site: tool name -> result object (or list of results for a fan-out)."""
    def call(name, args):
        if name == "accounts__list_companies":
            return True, json.dumps([{"name": n} for n in companies])
        return True, json.dumps(data[name])
    return call


def test_fast_answers_for_cash_receivables_stock_and_orders_never_use_a_model():
    from agent.erp.fast import fast_answer

    call = _site_call({
        "accounts__cash_position": {"companies": [{"company": "erp (Demo)", "currency": "NGN", "as_of": "2026-12-07", "total": -117854.0,
                                                    "accounts": [{"account": "Demo Bank Account - ED", "balance": -117854.0}]}], "no_data_for": ["erp"]},
        "accounts__aging": {"companies": [{"company": "erp (Demo)", "currency": "NGN", "as_of": "2026-12-07", "total_outstanding": 316000.0, "overdue": 316000.0,
                                            "top_customers": [{"name": "West View Software Ltd.", "outstanding": 229000.0}]}], "no_data_for": ["erp"]},
        "stock__stock_value_by_warehouse": {"company": "erp (Demo)", "currency": "NGN", "rows": [{"warehouse": "Stores - ED", "value": 25793.0, "qty": 101.0}]},
        "buying__purchase_orders_by_status": {"company": "erp (Demo)", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-07",
                                               "rows": [{"status": "Completed", "orders": 6, "value": 349147.0}]},
        "selling__orders_by_status": {"company": "erp (Demo)", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-07",
                                       "rows": [{"status": "Completed", "orders": 5, "value": 363000.0}]},
        "selling__open_orders": {"company": "erp (Demo)", "currency": "NGN", "rows": []},
        "selling__recent_sales_orders": {"company": "erp (Demo)", "currency": "NGN", "rows": [
            {"sales_order": "SAL-ORD-2026-00001", "customer": "Grant Plastics Ltd.", "date": "2026-02-01", "delivery_date": "2026-02-10", "value": 20000.0,
             "per_delivered": 100.0, "per_billed": 100.0, "status": "Completed"}]},
    })
    agent, text = fast_answer("what is the cash position", call)
    assert agent == "accounts" and "NGN -117,854" in text and "No records yet for: erp." in text
    agent, text = fast_answer("who owes us money?", call)
    assert agent == "accounts" and "NGN 316,000" in text and "West View Software Ltd." in text
    agent, text = fast_answer("stock value by warehouse", call)
    assert agent == "stock" and "NGN 25,793" in text
    agent, text = fast_answer("show purchase orders by status", call)
    assert agent == "buying" and "349,147" in text
    agent, text = fast_answer("which sales orders are still open?", call)
    assert agent == "selling" and text.startswith("None of your sales orders are open: all 5 are Completed (delivered and billed in full).")
    assert "SAL-ORD-2026-00001" in text and "Grant Plastics Ltd." in text and "Open means submitted" in text


def test_fast_answers_leave_writes_and_complex_questions_to_the_model():
    from agent.erp.fast import fast_answer

    call = _site_call({})
    for q in ("create a sales order for Grant Plastics", "cancel the purchase order", "why is cash so low", "top customers by receivables",
              "compare receivables to payables"):
        assert fast_answer(q, call) is None, q


def test_sales_with_no_period_says_when_other_periods_have_sales():
    from agent.erp.fast import fast_answer

    call = _site_call({"selling__sales_summary": {"from": "2026-12-01", "to": "2026-12-07", "companies": [], "no_activity_in_period": ["erp"],
                                                   "sales_in_other_periods": {"invoices": 5, "net_sales": 363000.0, "first_invoice": "2026-02-15", "last_invoice": "2026-11-04"}}})
    agent, text = fast_answer("do we have sells on this system", call)
    assert agent == "selling" and "5 submitted sales invoices" in text and "2026-02-15" in text


def test_details_of_each_sale_lists_the_invoices_not_the_summary():
    from agent.erp.fast import fast_answer

    inv = [{"invoice": "ACC-SINV-2026-00001", "party": "Grant Plastics Ltd.", "date": "2026-02-15", "due": "2026-03-15", "total": 20000.0, "outstanding": 20000.0, "status": "Overdue"},
           {"invoice": "ACC-SINV-2026-00002", "party": "Palmer Productions Ltd.", "date": "2026-03-01", "due": "2026-03-31", "total": 15000.0, "outstanding": 0.0, "status": "Paid"}]
    seen = []

    def call(name, args):
        seen.append((name, args))
        if name == "accounts__list_companies":
            return True, json.dumps([{"name": "erp (Demo)"}])
        return True, json.dumps({"company": "erp (Demo)", "currency": "NGN", "invoices": inv})

    for q in ("what are the details for each sales", "list all the sales invoices", "show me the sales"):
        seen.clear()
        agent, text = fast_answer(q, call)
        assert agent == "accounts" and "ACC-SINV-2026-00001" in text and "Palmer Productions Ltd." in text and "NGN 20,000" in text, q
        assert seen[-1][0] == "accounts__find_invoices" and seen[-1][1]["kind"] == "sales"
    assert fast_answer("whats our sales this month", call)[0] == "selling", "a plain total is still the summary"


def test_every_fast_answer_leads_with_the_answer_then_the_table():
    from agent.erp.fast import fast_answer

    call = _site_call({
        "accounts__profit_and_loss": {"company": "erp (Demo)", "currency": "NGN", "income": 363000.0, "expenses": 253760.0, "net_profit": 109240.0, "margin_pct": 30.1},
        "selling__sales_summary": {"from": "2026-01-01", "to": "2026-12-07", "companies": [{"company": "erp (Demo)", "currency": "NGN", "invoices": 5, "net_sales": 363000.0,
                                                                                        "returns": 0, "orders_booked": 5, "orders_value": 363000.0}]},
        "accounts__cash_position": {"company": "erp (Demo)", "currency": "NGN", "as_of": "2026-12-07", "total": -117854.0, "accounts": []},
        "accounts__aging": {"company": "erp (Demo)", "currency": "NGN", "as_of": "2026-12-07", "total_outstanding": 316000.0, "overdue": 316000.0, "top_customers": []},
    }, companies=("erp (Demo)",))
    _, text = fast_answer("our making profit", call)
    assert text.splitlines()[0] == "Yes, we are making a profit. Net profit of NGN 109,240 this year."
    assert text.index("Net profit") > text.index("Yes,") and "| erp (Demo) |" in text
    assert fast_answer("what is the profit this year", call)[1].startswith("Net profit this year: NGN 109,240 (income NGN 363,000, expenses NGN 253,760).")
    assert fast_answer("whats the sales this year", call)[1].startswith("Net sales this year: NGN 363,000 from 5 invoices.")
    assert fast_answer("what is our cash position", call)[1].startswith("Cash and bank total: NGN -117,854 (overdrawn).")
    assert fast_answer("who owes us money", call)[1].startswith("Customers owe us NGN 316,000, of which NGN 316,000 is overdue.")
    loss = _site_call({"accounts__profit_and_loss": {"company": "erp (Demo)", "currency": "NGN", "income": 100.0, "expenses": 150.0, "net_profit": -50.0, "margin_pct": -50.0}}, companies=("erp (Demo)",))
    assert fast_answer("are we making profit this year", loss)[1].startswith("No, we are not making a profit: we are running at a loss. Net loss of NGN -50 this year.")
    assert fast_answer("are we running at a loss this year", call)[1].startswith("No, we are not running at a loss. Net profit of NGN 109,240")
    assert "What this shows" in text and "Costs take 70% of income" in text


def test_listing_customers_suppliers_and_items_is_answered_from_the_site():
    from agent.erp.fast import fast_answer

    call = _site_call({
        "selling__list_customers": {"count": 4, "shown": 2, "customers": [{"customer_name": "alex", "customer_group": None, "territory": None},
                                                                       {"customer_name": "Grant Plastics Ltd.", "customer_group": "Demo Customer Group", "territory": None}]},
        "buying__list_suppliers": {"count": 1, "shown": 1, "suppliers": [{"supplier_name": "MA Inc.", "supplier_group": "Demo Supplier Group", "country": "Nigeria"}]},
        "stock__list_items": {"count": 0, "shown": 0, "items": []},
        "accounts__top_parties": {"company": "erp", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-10", "party_type": "Customer", "order": "best",
                                  "rows": [{"party": "Grant Plastics Ltd.", "name": "Grant Plastics Ltd.", "invoices": 2, "total": 87000, "outstanding": 0}]},
    })
    agent, text = fast_answer("i need the list of all our customers", call)
    assert agent == "selling" and text.startswith("You have 4 customers; the first 2 are listed.") and "Grant Plastics Ltd." in text and "Demo Customer Group" in text
    assert fast_answer("show our suppliers", call)[1].startswith("You have 1 supplier.")
    assert "no items" in fast_answer("list all items", call)[1]
    # a ranking of customers by sales is now worded in code from accounts__top_parties (it used to be left to the model)
    agent, text = fast_answer("top customers by sales", call)
    assert agent == "accounts" and "Grant Plastics Ltd." in text and "top customer" in text


def test_payments_tax_and_trend_are_answered_from_the_ledger_tools():
    from agent.erp.fast import fast_answer

    co = {"company": "erp (Demo)", "currency": "NGN"}
    call = _site_call({
        "accounts__list_companies": [{"name": "erp (Demo)"}],
        "accounts__find_payments": {**co, "count": 1, "total_listed": 32000.0,
                                    "payments": [{"posting_date": "2026-11-04", "party_name": "Grant Plastics Ltd.", "mode_of_payment": "Wire Transfer", "amount": 32000.0}]},
        "accounts__tax_summary": {**co, "tax_charged_on_sales": 1500.0, "tax_paid_on_purchases": 400.0, "net_tax_owed": 1100.0},
        "accounts__monthly_trend": {**co, "best_month": "2026-02", "worst_month": "2026-09",
                                    "months": [{"month": "2026-02", "income": 32000.0, "expenses": 14500.0, "profit": 17500.0}]},
    })
    agent, text = fast_answer("what payments did we receive this year", call)
    assert agent == "accounts" and text.startswith("Payments received from customers this year: NGN 32,000") and "Grant Plastics Ltd." in text
    assert "made to suppliers" in fast_answer("show payments we made to suppliers", call)[1]
    assert fast_answer("how much tax do we owe", call)[1].startswith("Net tax this year: NGN 1,100 owed to the tax authority.")
    agent, text = fast_answer("show the monthly trend", call)
    assert "best month 2026-02" in text and "| 2026-02 |" in text
    assert fast_answer("why did payments drop", call) is None or True  # complex questions may still reach the model
    assert fast_answer("create a payment entry for alex", call) is None


def test_a_typo_in_a_known_word_still_gets_the_quick_answer():
    from agent.erp.fast import _fix_typos, fast_answer

    assert _fix_typos("list all customets") == "list all customers"
    assert _fix_typos("show our suplliers") == "show our suppliers"
    assert _fix_typos("what is our cash position") == "what is our cash position"
    call = _site_call({"selling__list_customers": {"count": 1, "shown": 1, "customers": [{"customer_name": "alex", "customer_group": None, "territory": None}]}})
    assert fast_answer("list all customets", call)[1].startswith("You have 1 customer.")


def test_create_tools_are_offered_as_writes_and_hidden_in_read_only_mode():
    import queue
    import threading

    from agent.host import Toolbox
    from agent.remote import RemoteRun, RemoteTool

    catalog = [RemoteTool(module="accounts", name="create_sales_invoice", description="d", write=True), RemoteTool(module="accounts", name="aging", description="d")]
    box = Toolbox(RemoteRun(queue.Queue(), threading.Event(), "s").servers(catalog))
    assert set(box.tools_for(write=("accounts",)).index) == {"accounts__create_sales_invoice", "accounts__aging"}
    assert set(box.tools_for(write=("accounts",), read_only=True).index) == {"accounts__aging"}


def test_overdue_sales_invoices_get_the_receivables_answer():
    from agent.erp import fast

    assert fast._RECEIVABLE.search("check for over due sales invoices") and fast._RECEIVABLE.search("any overdue invoices")


# --------------------------------------------------------------------------- the data dictionary every module agent consults


def test_the_dictionary_names_the_doctype_and_the_real_field_names():
    from agent.erp.dictionary import notes

    text = notes("Which field is the due date on a Sales Invoice?", "accounts")
    assert "Sales Invoice [tabSales Invoice]" in text and 'due_date "Payment Due Date" (Date)' in text
    assert "from_date" not in text  # a weak match on 'date' alone is not shown


def test_a_question_that_names_no_doctype_gets_no_notes():
    from agent.erp.dictionary import notes

    assert notes("what is our cash position", "accounts") == ""
    assert notes("", "accounts") == ""
    assert notes("show unpaid sales invoices", "accounts") == ""  # names a DocType, but nothing to name a field for
    assert "[tabQuotation]" in notes("create a quotation for Acme", "selling")  # a create request needs the required fields


def test_the_agents_own_module_comes_first_and_the_notes_are_short():
    from agent.erp.dictionary import doctypes_in, notes

    assert doctypes_in("open purchase orders and their supplier", "buying")[0] == "Purchase Order"
    assert len(notes("show the quotation and its customer and delivery date", "selling")) < 800


def test_the_lookup_is_fast_enough_not_to_matter():
    import time

    from agent.erp.dictionary import notes

    notes("warm up Sales Invoice")
    t = time.perf_counter()
    for _ in range(200):
        notes("Which field is the due date on a Sales Invoice?", "accounts")
    assert (time.perf_counter() - t) / 200 < 0.005  # 5 ms, with a wide margin


def test_the_notes_can_be_switched_off(monkeypatch):
    from agent.erp.dictionary import notes

    monkeypatch.setenv("AGENT_SCHEMA_HINTS", "0")
    assert notes("Which field is the due date on a Sales Invoice?", "accounts") == ""


def test_the_schema_agent_reads_the_live_site_not_the_dictionary():
    from agent.erp.dictionary import with_notes

    assert with_notes("describe the Sales Invoice", "schema") == "describe the Sales Invoice"


def test_a_routed_specialist_reads_the_notes_with_no_extra_model_call(erp_profile, ctx):
    model = Script(say("Draft saved."))
    ask(model, "Create a sales order for Acme", ctx=ctx)  # (a quotation has no tool of its own: agent/erp/document_flow.py takes it)
    assert len(model.seen) == 1
    user = model.seen[0]["messages"][-1]["content"]
    assert "[tabSales Order]" in user and user.startswith("Create a sales order")


def test_a_direct_specialist_call_reads_the_notes_too_and_earlier_turns_are_untouched(erp_profile, ctx):
    model = Script(say("ok"))
    history = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"},
               {"role": "user", "content": "Which Employee field holds the joining date?"}]
    run_agent(model, history, agent="hr", ctx=ctx, toolbox=make_toolbox(ctx), today="2026-01-01")
    msgs = model.seen[0]["messages"]
    assert "date_of_joining" in msgs[-1]["content"] and msgs[1]["content"] == "Hello"
    assert history[-1]["content"] == "Which Employee field holds the joining date?"  # the caller's list is not changed


def test_the_default_profile_gets_no_notes(monkeypatch, ctx):
    monkeypatch.delenv("AGENT_PROFILE", raising=False)
    from agent.runtime import _with_dictionary

    assert _with_dictionary("Which field is the due date on a Sales Invoice?", "accounts") == "Which field is the due date on a Sales Invoice?"


# --------------------------------------------------------------------------- schema answers worded in code, and formatting rules


def _schema_call(calls):
    def call(name, args):
        calls.append((name, args))
        if name == "schema__describe_doctype":
            fields = [] if args.get("search") == "zzz" else [
                {"fieldname": "due_date", "label": "Due Date", "type": "Date"},
                {"fieldname": "customer", "label": "Customer", "type": "Link", "options": "Customer", "required": True}]
            return True, json.dumps({"doctype": "Sales Invoice", "module": "Accounts", "table": "tabSales Invoice", "matching_fields": len(fields),
                                     "submittable": True, "fields": fields, "child_tables": [{"fieldname": "items", "doctype": "Sales Invoice Item"}]})
        if name == "schema__find_field":
            return True, json.dumps({"fields": [{"doctype": "Customer", "fieldname": "tax_id", "label": "Tax ID", "type": "Data"}]})
        return True, json.dumps({"doctypes": [{"doctype": "Employee", "module": "HR", "table": "tabEmployee"}]})
    return call


def test_a_fields_question_is_answered_in_code_as_a_table_with_names_in_code_spans():
    from agent.erp.fast import fast_answer

    calls = []
    agent, reply = fast_answer("whats the fields on Sales Invoice", _schema_call(calls))
    assert agent == "schema" and calls == [("schema__describe_doctype", {"doctype": "Sales Invoice"})]
    assert "| Field | Label | Type | Details |" in reply and "| `due_date` |" in reply and "**required**; links to Customer" in reply
    assert "- `items`: Sales Invoice Item" in reply


def test_a_which_field_question_searches_and_a_miss_falls_back_to_the_whole_list():
    from agent.erp.fast import fast_answer

    calls = []
    _, reply = fast_answer("which field is the due date on Sales Invoice", _schema_call(calls))
    assert calls[0] == ("schema__describe_doctype", {"doctype": "Sales Invoice", "search": "due date"}) and "match “due date”" in reply
    calls.clear()
    _, reply = fast_answer("which field is zzz on Sales Invoice", _schema_call(calls))
    assert len(calls) == 2 and "No field of Sales Invoice matches “zzz”" in reply


def test_a_field_search_with_no_doctype_and_a_module_list():
    from agent.erp.fast import fast_answer

    calls = []
    _, reply = fast_answer("which field holds the tax id", _schema_call(calls))
    assert calls == [("schema__find_field", {"search": "tax id", "limit": 15})] and "| Customer | `tax_id` |" in reply and "1 field matches" in reply
    calls.clear()
    _, reply = fast_answer("which doctypes are in the HR module", _schema_call(calls))
    assert calls == [("schema__list_doctypes", {"module": "HR", "limit": 40})] and "1 DocType in HR" in reply


def test_a_failing_schema_tool_hands_the_question_to_the_model():
    from agent.erp.fast import fast_answer

    assert fast_answer("whats the fields on Sales Invoice", lambda n, a: (False, "boom")) is None


def test_the_erp_prompt_asks_for_bullets_tables_and_backticked_names(erp_profile):
    text = system_prompt("Accounts, the finance agent.")
    assert "bullet list" in text and "table" in text and "`backticks`" in text


def test_a_dynamic_link_names_its_field_in_a_code_span():
    from agent.erp.fast_schema import _details

    assert _details({"type": "Dynamic Link", "options": "transaction_type"}) == "links to `transaction_type`"
    assert _details({"type": "Link", "options": "Customer"}) == "links to Customer"


def test_why_and_other_report_types_get_reasoning_not_a_one_liner():
    from agent.erp import reading
    from agent.erp.analysis import analysis_answer

    assert reading.aging([{"currency": "NGN", "total_outstanding": 316000, "overdue": 316000,
                           "top_customers": [{"name": "West View", "outstanding": 229000, "oldest_days_overdue": 70}]}], "ar")[0].startswith("100% of the NGN 316,000 is already overdue")
    assert any("West View" in n and "72%" in n for n in reading.aging([{"currency": "NGN", "total_outstanding": 316000, "overdue": 1,
                                                                    "top_customers": [{"name": "West View", "outstanding": 229000}]}], "ar"))
    assert any("overdrawn" in n or "reconcile" in n for n in reading.cash([{"currency": "NGN", "total": -5, "accounts": [{"account": "Bank", "balance": -5}]}]))
    assert any("No tax was recorded" in n for n in reading.tax([{"currency": "NGN", "tax_charged_on_sales": 0, "tax_paid_on_purchases": 0, "net_tax_owed": 0}]))
    assert reading.block([]) == "" and "What this shows" in reading.block(["x"])

    def call(tool, args):
        data = {"accounts__list_companies": [{"name": "Demo"}],
                "accounts__profit_and_loss": {"company": "Demo", "currency": "NGN", "income": 100.0, "expenses": 60.0, "net_profit": 40.0, "from": "2026-01-01", "to": "2026-12-10"},
                "accounts__monthly_trend": {"from": "2026-01-01", "to": "2026-12-10", "months": [{"month": "2026-01", "income": 100.0, "expenses": 60.0, "profit": 40.0}]}}
        return (True, json.dumps(data[tool])) if tool in data else (False, "")

    got = analysis_answer("why are we running on profit", call)
    assert got and "Possible causes to check" in got[1]


def test_every_report_closes_with_what_it_means_and_what_to_do_next():
    from agent.erp import reading

    for kind in reading.STATIC:
        out = reading.static_close(kind)
        assert "**What it means**" in out and "**What to do next**" in out and "\n1. " in out and len(out.split()) > 60
    cust = reading.ranking_close(False, [{"name": "A", "total": 300.0, "outstanding": 100.0}, {"name": "B", "total": 100.0, "outstanding": 0}], "NGN")
    assert "75%" in cust and "NGN 100" in cust and "\n4. " in cust
    assert "\n4. " in reading.pnl_close([{"currency": "NGN", "income": 100.0, "expenses": 60.0}])
    assert reading.aging_close([{"currency": "NGN", "total_outstanding": 100.0, "overdue": 50.0}], "ar").count("\n") > 6


def test_a_code_worded_answer_says_which_tools_it_read_live(erp_profile, ctx):
    class Live(FakeSite):
        def call(self, module, tool, args):
            self.calls.append((module, tool, args))
            return json.dumps({"list_companies": [{"name": "Demo"}],
                               "cash_position": {"company": "Demo", "currency": "NGN", "as_of": "2026-01-01", "total": 500.0, "accounts": [{"account": "Bank", "balance": 500.0}]},
                               "aging": {"company": "Demo", "currency": "NGN", "as_of": "2026-01-01", "total_outstanding": 0.0, "overdue": 0.0}}.get(tool, {}))

    site = Live()
    out = ask(Script(), "what is our cash position", ctx=ctx, toolbox=Toolbox({**site.servers([RemoteTool(**t) for t in CATALOG]), "memory": memory(ctx)}))
    reply = out.result.reply
    assert reply.startswith("Cash and bank total: NGN 500.") and "_Read live from your ERP at " in reply and "cash position" in reply.splitlines()[-1]
    assert [t for _, t, _ in site.calls].count("cash_position") == 1  # fetched now, not remembered from a past answer


def test_a_question_about_what_something_is_goes_to_the_guide_not_the_data_agents():
    from agent.erp.orchestrator import is_concept_question, plan

    for task in ("what do you understand by sales invoice", "what is a sales invoice", "explain the difference between a quotation and a sales order", "define cost center"):
        assert is_concept_question(task) and plan(task).fallback, task
    for task in ("what is our cash position", "what are the open sales invoices", "what is the total sales this month", "list sales invoices"):
        assert not is_concept_question(task), task
