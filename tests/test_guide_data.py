"""The guide's tools and examples, and the specialists' trimmed memory tools."""
import json
from pathlib import Path

import pytest

import tool_calling as tc

V2 = Path(__file__).resolve().parent.parent / "data" / "erp_v2"


@pytest.fixture()
def v2():
    if not (V2 / "agents.json").is_file():
        pytest.skip("run build_erp_tool_data.py --out data/erp_v2 --new-tools first")
    old = tc.DATA_DIR
    tc.DATA_DIR = V2
    tc.load_tools.cache_clear()
    tc.load_agents.cache_clear()
    yield
    tc.DATA_DIR = old
    tc.load_tools.cache_clear()
    tc.load_agents.cache_clear()


def names(agent):
    return [d["function"]["name"] for d in tc.agent_tool_defs(agent)]


def test_the_guide_offers_one_ask_per_specialist_and_all_memory_tools(v2):
    n = names("concierge")
    assert {"ask_accounts", "ask_stock", "ask_schema"} <= set(n)
    assert {"memory__create_alert", "memory__save_question", "memory__remember"} <= set(n)


def test_specialists_carry_only_the_shared_memory_tools(v2):
    mem = [x for x in names("accounts") if x.startswith("memory__")]
    assert sorted(mem) == ["memory__list_memories", "memory__remember"]


def test_guide_examples_end_in_valid_calls(v2):
    rows = [json.loads(line) for line in (V2 / "train.jsonl").read_text("utf-8").splitlines() if line.strip()]
    guide = [r for r in rows if r["agent"] == "concierge"]
    assert guide and {r["kind"] for r in guide} == {"route", "memory"}
    offered = set(names("concierge"))
    for r in guide:
        for c in r["messages"][-1]["tool_calls"]:
            assert c["function"]["name"] in offered


def test_the_service_gives_specialists_only_the_shared_memory_tools():
    from agent.services import SHARED_MEMORY

    assert SHARED_MEMORY == {"memory__remember", "memory__list_memories"}
