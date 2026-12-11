"""PRD-299 Wave 2: the route's own tools that one key scope opens.

``find_action`` and ``run_action`` are every key's (``catalogue.ROUTE_TOOLS``). A tool here is the
route's own as well: it is not a platform action, so the registry does not hold it and the executor's
gate never sees it. One key scope opens it: the two approval reads under ``approvals:read`` (US-202) and
the chat turn under ``agents:chat`` (US-203). Each names its scope, what a client is shown of it and the
function that runs it. It is listed only for a key whose scopes hold its scope
(``catalogue.tools_for``), and the runner refuses it to any other key in the words the executor refuses
an action (``runner.run_tool``).

A tool's ``run`` is awaited on the key's turn, in one of the route's slots, with the call's arguments
(an object, bounded by ``caller.KeyCaller.resolve_parameters``) and the key's caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

Run = Callable[[Dict[str, Any], Any], Awaitable[Dict[str, Any]]]


@dataclass(frozen=True)
class RouteTool:
    """One scoped tool of the route: its name, the one scope that opens it, what ``tools/list`` shows
    of it, and what runs it. ``max_arguments_chars`` is its own bound on a call's arguments; None is
    a read's (``caller.MAX_ARGUMENTS_CHARS``)."""

    name: str
    scope: str
    description: str
    run: Run
    properties: Mapping[str, Any] = field(default_factory=dict)
    required: Tuple[str, ...] = ()
    read_only: bool = True
    max_arguments_chars: Optional[int] = None


def scoped_route_tools() -> Tuple[RouteTool, ...]:
    """Every scoped tool of the route, in the order it is listed: the two approval reads (US-202), then
    the chat turn (US-203)."""
    from services.mcp_server.approval_reads import APPROVAL_TOOLS
    from services.mcp_server.chat import CHAT_WITH_AGENT

    return (*APPROVAL_TOOLS, CHAT_WITH_AGENT)


def route_tool(name: str) -> Optional[RouteTool]:
    """The scoped tool of that name, or None."""
    return next((tool for tool in scoped_route_tools() if tool.name == name), None)


def opened_for(scopes: Iterable[str]) -> List[RouteTool]:
    """The scoped tools these key scopes open, in their listed order."""
    held = frozenset(scope for scope in (scopes or ()) if isinstance(scope, str))
    return [tool for tool in scoped_route_tools() if tool.scope in held]


def definition(tool: RouteTool) -> Dict[str, Any]:
    """One scoped tool as an MCP tool."""
    return {
        "name": tool.name,
        "description": tool.description,
        "inputSchema": {"type": "object", "properties": dict(tool.properties), "required": list(tool.required)},
        "annotations": {"readOnlyHint": tool.read_only, "destructiveHint": False},
    }


__all__ = ["RouteTool", "definition", "opened_for", "route_tool", "scoped_route_tools"]
