"""Tools that run on the caller's side: the caller (an ERP site) owns the data, this service only owns the model.

A request to POST /agent may carry a `tools` catalog: name, words for the model, typed inputs. The tools in it
have no code here. When a model calls one, `RemoteRun.call` sends a `tool_call` event down the open SSE stream and
waits; the caller runs the tool against its own database, as the person who asked, and answers with
POST /agent/tool_result. So this service never holds a database login or sees more than the answers the model
asked for, and one service can serve many sites.

    {"type": "tool_call", "call_id": "...", "module": "accounts", "tool": "profit_and_loss", "args": {...}}
    POST /agent/tool_result  {"call_id": "...", "ok": true, "text": "..."}

A call that gets no answer within CALL_TIMEOUT seconds (or whose run is stopped) comes back to the model as a
tool error, so a caller that crashed cannot hang a run.
"""
from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from .tool import Def, Prop, Schema, Server, ToolError

CALL_TIMEOUT = 50.0  # seconds to wait for the caller's answer to one tool call (below tool.DEFAULT_TIMEOUT)
MAX_RESULT = 200_000  # characters accepted back from the caller


# --------------------------------------------------------------------------- the catalog, as sent by the caller


class RemoteParam(BaseModel):
    name: str = Field(max_length=60, pattern=r"^[a-z][a-z0-9_]*$")
    type: str = Field(pattern="^(string|integer|number|boolean)$")
    desc: str = Field(default="", max_length=400)
    optional: bool = True
    enum: list[str] = Field(default_factory=list, max_length=30)
    min: float | None = None
    max: float | None = None


class RemoteTool(BaseModel):
    module: str = Field(max_length=40, pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(max_length=60, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(max_length=1000)
    params: list[RemoteParam] = Field(default_factory=list, max_length=12)
    write: bool = False  # creates a draft record on the site (the site decides what a write may do; see erpai/erp_tools/create.py)


def _schema(p: RemoteParam) -> Schema:
    s = Schema(p.type, desc=p.desc, enum=tuple(p.enum), min=p.min, max=p.max)
    return s.opt() if p.optional else s


# --------------------------------------------------------------------------- pending calls

_PENDING: dict[str, "_Slot"] = {}
_LOCK = threading.Lock()


@dataclass
class _Slot:
    site: str = ""
    done: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    text: str = ""


def deliver(call_id: str, ok: bool, text: str, site: str = "") -> bool:
    """The caller's answer to one tool call. False when nobody is waiting (late, repeated, unknown, or the call
    belongs to another site: one site can never answer for another)."""
    with _LOCK:
        slot = _PENDING.get(call_id)
    if slot is None or slot.done.is_set() or slot.site != site:
        return False
    slot.ok, slot.text = ok, text[:MAX_RESULT]
    slot.done.set()
    return True


class RemoteRun:
    """One streamed run: sends tool calls out on its event queue and waits for the caller's answers."""

    def __init__(self, events: queue.Queue, stop: threading.Event, site: str = ""):
        self.events = events
        self.stop = stop
        self.site = site

    def call(self, module: str, tool: str, args: dict) -> str:
        call_id = uuid.uuid4().hex
        slot = _Slot(site=self.site)
        with _LOCK:
            _PENDING[call_id] = slot
        try:
            self.events.put({"type": "tool_call", "call_id": call_id, "module": module, "tool": tool, "args": args})
            waited = 0.0
            while not slot.done.wait(0.25):
                waited += 0.25
                if self.stop.is_set():
                    raise ToolError("The run was stopped.")
                if waited >= CALL_TIMEOUT:
                    raise ToolError(f"{tool} got no answer from the ERP site within {CALL_TIMEOUT:g} seconds.")
            if not slot.ok:
                raise ToolError(slot.text or f"{tool} failed.")
            return slot.text
        finally:
            with _LOCK:
                _PENDING.pop(call_id, None)

    def servers(self, catalog: list[RemoteTool]) -> dict[str, Server]:
        """module id -> a tool server whose tools call back to the caller: what `registry()` normally returns."""
        by_module: dict[str, list[Def]] = {}
        for t in catalog:
            by_module.setdefault(t.module, []).append(self._def(t))
        return {
            module: Server(name="erp-" + module, instructions=module + " tools that run on the ERP site.", tools=tuple(tools))
            for module, tools in by_module.items()
        }

    def _def(self, t: RemoteTool) -> Def:
        def run(args: Any, module: str = t.module, name: str = t.name) -> str:
            return self.call(module, name, dict(args))

        return Def(
            t.name,
            t.description,
            run,
            input=tuple(Prop(p.name, _schema(p)) for p in t.params),
            timeout=CALL_TIMEOUT + 10,
            write=t.write,
        )
