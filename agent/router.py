"""POST /agent: the agents over HTTP, streamed as Server-Sent Events (the shape of the original app's streaming agent endpoint).

Events (one JSON object per `data:` line):
    {"type": "agent",   "id": "runs", "label": "Runs"}        who is answering now (a handoff)
    {"type": "working", "text": "Looking through checkpoints"} a tool call is running
    {"type": "step",    "label": "...", "ok": true, "write": false}
    {"type": "delta",   "text": "..."}                         the answer, as it is written
    {"type": "discard"}                                          drop the text so far: it was thinking aloud before a tool call
    {"type": "done",    "agent": "...", "reply": "...", "steps": [...], "trail": ["runs"]}
    {"type": "error",   "code": "...", "detail": "..."}
    {"type": "tool_call", "call_id": "...", "module": "accounts", "tool": "profit_and_loss", "args": {}}
                                                                 only when the request carried a `tools` catalog: the caller
                                                                 runs the tool and answers with POST /agent/tool_result

The model is reached with the AGENT_* environment (see client.py). Inside Docker, `127.0.0.1` is the
container itself: set AGENT_BASE_URL=http://host.docker.internal:11434/v1 to reach Ollama on the host.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading
from typing import Literal

from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .auth import require_site
from .client import ChatClient
from .host import Toolbox
from .loop import Stopped
from .erp.knowledge import knowledge
from .profile import active_profile
from .remote import RemoteRun, RemoteTool, deliver
from .runtime import Callbacks, agent_ids, agent_label, run_agent
from .services import services
from .tool import Server
from .tools import Context
from .tools.memory import memory
from .types import TurnError

# /agent spends model calls for whoever calls it: gated by a per-site token (agent/sites.py, auth.py).
router = APIRouter(tags=["agent"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class AgentRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    agent: str = "auto"  # "auto" = the guide, or one of GET /agent/agents
    read_only: bool = False
    max_steps: int | None = Field(default=None, ge=1, le=30)
    # The caller's own tools (see remote.py). When present, the tools run on the caller's side and this service
    # needs no database; when absent, the profile's built-in tools are used.
    tools: list[RemoteTool] | None = Field(default=None, max_length=200)
    # What the site remembers about its company (a few one-liners, newest last). The site keeps the memory, not this service; see `memory` in the tool catalog.
    memories: list[str] | None = Field(default=None, max_length=60)


class ToolResult(BaseModel):
    call_id: str = Field(min_length=8, max_length=64)
    ok: bool
    text: str = Field(default="", max_length=200_000)


@router.get("/agent/agents")
def list_agents(site: str = Depends(require_site)) -> list[dict]:
    return [{"id": a, "label": agent_label(a)} for a in agent_ids()]


@router.get("/agent/ping")
def ping(site: str = Depends(require_site)) -> dict:
    """What a site's "Test connection" calls: proves the token is valid and says which site it belongs to."""
    return {"ok": True, "site": site, "agents": agent_ids(), "profile": active_profile()}


@router.post("/agent/tool_result")
def tool_result(res: ToolResult, site: str = Depends(require_site)) -> dict:
    """The caller's answer to one `tool_call` event."""
    if not deliver(res.call_id, res.ok, res.text, site):
        raise HTTPException(404, "No tool call is waiting for that id (it may have timed out or the run ended).")
    return {"ok": True}


class StructureEntry(BaseModel):
    module: str = Field(default="", max_length=140)
    child: bool = False
    single: bool = False
    custom: bool = False
    fields: int = Field(default=0, ge=0, le=5000)
    rows: int | None = Field(default=None, ge=0)  # approximate; kept for the site's own overview, never used to answer a question


class Structure(BaseModel):
    """The shape of a site's database: DocType names and counts only, never a record."""

    fingerprint: str = Field(min_length=8, max_length=64)
    doctypes: dict[str, StructureEntry] = Field(max_length=5000)


@router.post("/agent/structure")
def put_structure(body: Structure, site: str = Depends(require_site)) -> dict:
    """A site tells the service its structure changed (install, migrate, a new DocType or custom field). Kept per site."""
    from .structure import save

    changed = save(_site_context(site).state_dir, body.fingerprint, {k: v.model_dump() for k, v in body.doctypes.items()})
    return {"ok": True, "changed": changed, "doctypes": len(body.doctypes)}


def _site_context(site: str) -> Context:
    """Each site keeps its own memory: facts one company told the agents never reach another's answers."""
    base = Context.default()
    return base if site == "default" else replace(base, state_dir=base.state_dir / "sites" / site)


def _remote_toolbox(req: AgentRequest, events: queue.Queue, stop: threading.Event, site: str) -> tuple[Toolbox, Context]:
    ctx = _site_context(site)
    servers = RemoteRun(events, stop, site).servers(req.tools or [])
    for svc in services():  # an agent whose module sent no tools simply has none
        servers.setdefault(svc.id, Server(name="erp-" + svc.id, instructions="", tools=()))
    # A site that sends its own `memory` tools keeps its memory itself; otherwise this service's file-backed memory is used.
    return Toolbox({"memory": memory(ctx), **servers, "knowledge": knowledge()}), ctx


@router.post("/agent")
def ask_agent(req: AgentRequest, site: str = Depends(require_site)) -> StreamingResponse:
    if req.agent != "auto" and req.agent not in agent_ids():
        raise HTTPException(400, f"Unknown agent. Choose one of: auto, {', '.join(agent_ids())}")
    events: queue.Queue = queue.Queue()
    stop = threading.Event()
    client = ChatClient()
    client.should_stop = stop.is_set
    if active_profile() == "erp" and not req.tools:
        raise HTTPException(400, "This service runs the ERP agents, which use the tools of the calling site: send a `tools` catalog.")
    toolbox, ctx = _remote_toolbox(req, events, stop, site) if req.tools else (None, _site_context(site))

    def worker() -> None:
        cb = Callbacks(
            on_agent=lambda a: events.put({"type": "agent", "id": a, "label": agent_label(a)}),
            on_delta=lambda t: events.put({"type": "delta", "text": t}),
            on_working=lambda t: events.put({"type": "working", "text": t}),
            on_step=lambda s: events.put({"type": "step", **s.to_dict()}),
            on_discard=lambda: events.put({"type": "discard"}),
            should_stop=stop.is_set,
        )
        try:
            out = run_agent(
                client.turn,
                [m.model_dump() for m in req.messages],
                agent=req.agent,
                read_only=req.read_only,
                max_steps=req.max_steps,
                toolbox=toolbox,
                ctx=ctx,
                cb=cb,
                memories=[m[:520] for m in req.memories] if req.memories is not None else None,
            )
            if out.result.error:
                events.put({"type": "error", "code": out.result.error, "detail": out.result.detail})
            else:
                events.put({"type": "done", "agent": out.agent, "reply": out.result.reply,
                            "steps": [s.to_dict() for s in out.result.steps], "trail": out.trail})
        except Stopped:
            pass
        except TurnError as e:
            events.put({"type": "error", "code": "unavailable", "detail": str(e)[:300]})
        except Exception as e:  # noqa: BLE001 - the stream must always end with an event
            events.put({"type": "error", "code": "internal", "detail": f"{type(e).__name__}: {e}"[:300]})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True, name="agent-run").start()

    async def stream():
        # An async generator is cancelled the moment the client disconnects, so `finally` runs at once and the
        # model call is told to stop (a sync generator would only be closed when it is next collected).
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    ev = await loop.run_in_executor(None, lambda: events.get(timeout=PING_EVERY))
                except queue.Empty:
                    # A model that is thinking sends nothing for a long while. A ping lets the caller notice a
                    # cancel and lets this server notice a closed connection, so neither waits for the model.
                    yield _sse({"type": "ping"})
                    continue
                if ev is None:
                    return
                yield _sse(ev)
        finally:
            stop.set()  # the client went away (or the run ended): stop spending model calls

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


PING_EVERY = 5.0  # seconds of silence before a ping


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
