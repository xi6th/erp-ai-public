"""Every feature's tools: `registry(ctx)` is the one list both the agents and the MCP servers serve."""
from __future__ import annotations

from ..profile import active_profile
from ..erp.knowledge import knowledge
from ..tool import Server
from .context import Context
from .data import data
from .memory import MemoryStore, memory
from .project import project
from .runs import runs

# The features, in the order they are listed everywhere.
NAMES = ("project", "runs", "data", "memory")


def registry(ctx: Context | None = None) -> dict[str, Server]:
    """The tool servers of the active profile: the project's (default) or, for AGENT_PROFILE=erp, only shared memory and the knowledge search:
    the ERP modules' tools come from the calling site with each request (agent/remote.py)."""
    ctx = ctx or Context.default()
    if active_profile() == "erp":
        return {"memory": memory(ctx), "knowledge": knowledge()}
    return {"project": project(ctx), "runs": runs(ctx), "data": data(ctx), "memory": memory(ctx)}


__all__ = ["Context", "MemoryStore", "NAMES", "registry"]
