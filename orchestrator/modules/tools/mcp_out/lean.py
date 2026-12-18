"""MCP-Out tools on a lean turn (PRD-274 lean turns, PRD-295 MCP-Out).

A lean agent's turn is offered only what it is granted (``consumers.chatbot.lean_turn``), and the
executor refuses any other name (``core.security.lean_grants``). This module names the agent's
dual-granted MCP-Out tools for those grants and gives their schemas for the turn's surface.

As with partner tools (PRD-295 D8), a lean turn is granted only the tools that read and run without
asking a person (``registry.classify_server_tool`` answers ``("read", False)``: the server's trusted
``readOnlyHint``, or the admin's "Only reads" list), unless the agent's ``lean_partner_writes_enabled``
is on; then every pinned tool, each still behind the runner's approval gate. A server key's turn
(PRD-299) is offered, and runs, only the tools an admin ticked "Only reads" (``registry.admin_marked_read``),
whatever that switch says: a read only by the server's own hint is not offered there
(``runner._a_keys_turn_may_run``). A call still goes through
``runner.runs_mcp_tools``, which reads the dual grant again and fences the answer as untrusted output.

Reading MCP metadata never costs a turn: a failure is logged and the turn goes on without MCP tools.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from modules.tools.mcp_out.registry import (
    InstalledMcpServer,
    admin_marked_read,
    classify_server_tool,
    effective_tools_for_server,
    full_mcp_tool_name,
    granted_mcp_servers,
    installed_mcp_servers,
    mcp_tool_schema,
    split_mcp_tool_name,
)

logger = logging.getLogger(__name__)

Schemas = List[Dict[str, Any]]
ServerTool = Tuple[InstalledMcpServer, Dict[str, Any]]

# What a tool a lean turn may call by default classifies as: a read that needs no approval.
LEAN_READ = ("read", False)


def runs_without_approval_as_a_read(server: InstalledMcpServer, tool_meta: Dict[str, Any]) -> bool:
    """True when ``tool_meta`` is a read that runs without asking a person, by the server's policy."""
    return classify_server_tool(server, tool_meta) == LEAN_READ


def _granted_servers(db: Any, agent_id: Any, workspace_id: Any) -> List[InstalledMcpServer]:
    """The servers the agent lists AND that name the agent (the dual grant), in its own workspace only."""
    names = granted_mcp_servers(db, agent_id, workspace_id)
    if not names:
        return []
    return [s for s in installed_mcp_servers(db, workspace_id, names) if int(agent_id) in s.agents]


def _unshared_tools(server: InstalledMcpServer) -> List[Dict[str, Any]]:
    """The server's pinned tools whose full name no other pinned tool shares. ``full_mcp_tool_name``
    cleans and shortens a remote name, so two tools (``log.workout`` and ``log_workout``) can come out
    as one name; the runner would then run whichever it finds first. Neither is granted to a lean turn,
    so a grant for one can never run the other."""
    tools = effective_tools_for_server(server)
    counts = Counter(full_mcp_tool_name(server.name, str(meta["name"])) for meta in tools)
    shared = sorted(name for name, count in counts.items() if count > 1)
    if shared:
        logger.warning("[mcp-out] server %s: tools sharing a name are not offered to lean turns: %s",
                       server.name, ", ".join(shared))
    return [meta for meta in tools if counts[full_mcp_tool_name(server.name, str(meta["name"]))] == 1]


def _lean_tools(db: Any, agent_id: Any, workspace_id: Any, *, read_only: bool) -> List[ServerTool]:
    return [
        (server, meta)
        for server in _granted_servers(db, agent_id, workspace_id)
        for meta in _unshared_tools(server)
        if not read_only or runs_without_approval_as_a_read(server, meta)
    ]


def _lean_tools_or_none(db: Any, agent_id: Any, workspace_id: Any, *, read_only: bool) -> List[ServerTool]:
    """``_lean_tools``, or no tool when MCP metadata cannot be read: logged, the session left usable."""
    from core.database.session_health import rollback_if_aborted

    try:
        return _lean_tools(db, agent_id, workspace_id, read_only=read_only)
    except Exception:  # noqa: BLE001 — logged; the turn goes on without MCP tools
        logger.exception("[mcp-out] could not read agent %s's MCP tools for a lean turn", agent_id)
        rollback_if_aborted(db, "mcp-out lean tools")
        return []


def lean_mcp_tool_names(db: Any, agent: Any, *, read_only: bool = True) -> List[str]:
    """A lean turn's grants: the full names (``mcp_<server>_<tool>``) of the agent's MCP-Out tools;
    only those that read without approval when ``read_only``."""
    agent_id, workspace_id = getattr(agent, "id", None), getattr(agent, "workspace_id", None)
    if db is None or agent_id is None or workspace_id is None:
        return []
    tools = _lean_tools_or_none(db, agent_id, workspace_id, read_only=read_only)
    return list(dict.fromkeys(full_mcp_tool_name(server.name, str(meta["name"])) for server, meta in tools))


def _agent_workspace(db: Any, agent_id: Any) -> Optional[Any]:
    from core.models import Agent

    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    return getattr(agent, "workspace_id", None) if agent is not None else None


def granted_lean_mcp_schemas(db: Any, agent_id: Any, granted: Optional[Iterable[str]], *,
                             admin_reads_only: bool = False) -> Schemas:
    """A lean turn's surface: the schemas of the agent's MCP-Out tools that its grants name; only those an
    admin ticked "Only reads" when ``admin_reads_only`` (a server key's turn runs no other, ``runner``)."""
    allowed: Set[str] = {n for n in (granted or ()) if split_mcp_tool_name(n) is not None}
    if db is None or agent_id is None or not allowed:
        return []
    try:
        workspace_id = _agent_workspace(db, agent_id)
    except Exception:  # noqa: BLE001 — logged; the turn goes on without MCP tools
        logger.exception("[mcp-out] could not read agent %s for a lean turn's MCP tools", agent_id)
        return []
    if workspace_id is None:
        return []
    schemas = [mcp_tool_schema(server, meta)
               for server, meta in _lean_tools_or_none(db, agent_id, workspace_id, read_only=False)
               if not admin_reads_only or admin_marked_read(server, meta)]
    return [schema for schema in schemas if schema["function"]["name"] in allowed]


def _schema_name(schema: Any) -> Optional[str]:
    function = schema.get("function") if isinstance(schema, dict) else None
    return function.get("name") if isinstance(function, dict) else None


async def with_lean_mcp_tools(surface: Schemas, agent_id: Any, granted: Optional[Iterable[str]]) -> Schemas:
    """``surface`` and the granted MCP-Out schemas, as a new list, read on a session of their own off the
    event loop. A name already offered is not offered again. Nothing is read when no grant is an MCP tool.
    On a server key's turn only the tools an admin ticked "Only reads" are offered: the only MCP tools it may run."""
    from core.security.surface import server_key_turn
    from modules.tools.partner.store import on_own_session

    names = list(granted or ())
    if not any(split_mcp_tool_name(n) is not None for n in names):
        return surface
    admin_reads_only = server_key_turn()
    try:
        found = await asyncio.to_thread(on_own_session, granted_lean_mcp_schemas, agent_id, names,
                                        admin_reads_only=admin_reads_only)
    except Exception:  # noqa: BLE001 — never break a turn because MCP metadata could not be read
        logger.exception("[mcp-out] failed to load MCP tools for lean agent %s", agent_id)
        return surface
    taken = {_schema_name(schema) for schema in surface}
    fresh = [schema for schema in found if _schema_name(schema) not in taken]
    return [*surface, *fresh]


__all__ = [
    "granted_lean_mcp_schemas",
    "lean_mcp_tool_names",
    "runs_without_approval_as_a_read",
    "with_lean_mcp_tools",
]
