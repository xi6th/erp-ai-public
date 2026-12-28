from agent.remote import RemoteRun
from agent.router import AgentRequest, _remote_toolbox
import queue
import threading


def _req(**kw):
    return AgentRequest(messages=[{"role": "user", "content": "hi"}], tools=[
        {"module": "memory", "name": "remember", "description": "save", "params": [{"name": "text", "type": "string", "optional": False}], "write": True}], **kw)


def test_a_site_that_sends_memory_tools_keeps_its_own_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_STATE_DIR", str(tmp_path))
    toolbox, _ = _remote_toolbox(_req(), queue.Queue(), threading.Event(), "erp.test")
    tool = toolbox.servers["memory"].find("remember")
    assert tool.write  # the site's tool, not the service's file-backed one


def test_a_request_may_carry_the_sites_memories():
    assert _req(memories=["[fact] Fiscal year starts in April"]).memories == ["[fact] Fiscal year starts in April"]
    assert _req().memories is None
