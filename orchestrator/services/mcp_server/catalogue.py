"""PRD-299 US-102: the tools POST /api/v1/mcp lists for a server key.

What a key may call is the offered actions its scopes open (``core.security.server_key_scopes.
allowed_actions``), less any the registry cannot run here, and never an admin or super-admin action. A
category its workspace is not shown (PRD-251B: Socials while it is off, an integration not connected, the
modules' tools while no module is on) is not listed or found either, as Auto's own catalogue leaves it out.
The list, in this fixed order:

1. the actions of ``LISTED_BY_DEFAULT`` among them, each its own tool, by name;
2. the route's own scoped tools the key's scopes open (``route_tools``, PRD-299 Wave 2);
3. the route's own ``find_action`` (search what the key may call) and ``run_action`` (run one by name).

A client hands its model the tool list on every turn, so the default list is short on purpose (PRD-299
D8): a dozen actions a person at an AI client asks for most. It is this route's own list: the registry's
``promoted`` mark is Auto's and is not read here. Every other action the key may call is found with
``find_action`` and run with ``run_action``, which names no action in its schema for the same reason.

With ``?tools=all`` every action the key may call is its own tool, in place of only the listed ones.
A key that may call no action is not listed ``find_action`` or ``run_action``, and a key whose scopes
open nothing is listed nothing.

Each action's tool carries its registry name, description and parameters (``inputSchema``), and its
registry level as hints: ``readOnlyHint`` for a read, ``destructiveHint`` for a destructive action. The
list holds no time, no count and nothing per request, so the same key is answered the same bytes while
its scopes and its workspace's switches stand.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, FrozenSet, Iterable, List, Optional

FIND_ACTION = "find_action"
RUN_ACTION = "run_action"
ROUTE_TOOLS = (FIND_ACTION, RUN_ACTION)
LIST_ALL = "all"  # ?tools=all
READ_LEVEL = "read"
DESTRUCTIVE_LEVEL = "destructive"
FIND_LIMIT_MAX = 25  # handlers_capabilities' own bound

# The actions listed as tools of their own, for a key whose scopes open them: the board, the agents, the
# Playbooks, the documents and the Missions. A test holds every name to an offered action that runs on the call.
LISTED_BY_DEFAULT: FrozenSet[str] = frozenset({
    "platform_board_snapshot", "platform_get_task", "platform_create_task",
    "platform_list_agents", "platform_get_agent",
    "platform_list_playbooks", "platform_get_playbook", "platform_execute_playbook",
    "platform_search_documents", "platform_read_document",
    "platform_list_missions", "platform_get_mission",
})
# tests/test_prd299_mcp_default_list.py holds the default list of the key screen's widest choice under a
# budget (the estimate of scripts/mcp_tool_list_size.py), so a name added above is weighed against what
# every turn then pays.

FIND_DESCRIPTION = (
    "Search every action this key may call, by what you want done; most are not in the tool list. Answers "
    "each match's name, what it does and its parameters. Run a match with run_action."
)
RUN_DESCRIPTION = (
    "Run one action this key may call, by its name, with its parameters. Use find_action to look one up."
)


def _registry() -> Any:
    from modules.tools.discovery.action_registry import get_action_registry

    return get_action_registry()


def callable_actions(scopes: Iterable[str], hidden: Iterable[str] = ()) -> List[Any]:
    """The registry's definitions of what these key scopes may call here, by name: offered, opened by a
    scope, in no category the workspace is not shown (``hidden``), available on this server, and never
    admin or super-admin."""
    from core.security.server_key_scopes import allowed_actions
    from modules.tools.discovery.action_registry import action_is_available
    from modules.tools.discovery.hidden_categories import without_hidden

    registry = _registry()
    found = (registry.get(name) for name in sorted(allowed_actions(scopes)))
    return [action for action in without_hidden((action for action in found if action is not None), hidden)
            if action_is_available(action)
            and not getattr(action, "admin_only", False) and not getattr(action, "super_admin_only", False)]


def hints(levels: Iterable[str]) -> Dict[str, bool]:
    """MCP tool annotations for a tool running actions of these registry levels."""
    seen = {str(level or "").strip().lower() for level in levels}
    return {"readOnlyHint": bool(seen) and seen == {READ_LEVEL}, "destructiveHint": DESTRUCTIVE_LEVEL in seen}


def _input_schema(parameters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The action's parameters as an MCP inputSchema: a copy, so no caller can change the registry's."""
    schema = copy.deepcopy(parameters or {})
    return {**schema, "type": "object", "properties": schema.get("properties") or {}}


def action_tool(action: Any) -> Dict[str, Any]:
    """One action as an MCP tool."""
    return {
        "name": action.name,
        "description": action.description or "",
        "inputSchema": _input_schema(action.parameters),
        "annotations": hints((action.permission_level,)),
    }


def _route_tools(actions: List[Any]) -> List[Dict[str, Any]]:
    find = {
        "name": FIND_ACTION,
        "description": FIND_DESCRIPTION,
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What you want done, in a few words."},
            "limit": {"type": "integer", "minimum": 1, "maximum": FIND_LIMIT_MAX},
        }, "required": ["query"]},
        "annotations": hints((READ_LEVEL,)),
    }
    run = {
        "name": RUN_ACTION,
        "description": RUN_DESCRIPTION,
        "inputSchema": {"type": "object", "properties": {
            "action": {"type": "string", "description": "The action's name, as find_action gives it."},
            "params": {"type": "object", "description": "The action's parameters."},
        }, "required": ["action"]},
        "annotations": hints(action.permission_level for action in actions),
    }
    return [find, run]


def tools_for(scopes: Iterable[str], list_all: bool = False, hidden: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """The tools/list answer's tools for a key with these scopes, in the fixed order, in a workspace not
    shown the ``hidden`` categories."""
    from services.mcp_server.route_tools import definition, opened_for

    actions = callable_actions(scopes, hidden)
    scoped = [definition(tool) for tool in opened_for(scopes)]
    if not actions:
        return scoped
    shown = actions if list_all else [action for action in actions if action.name in LISTED_BY_DEFAULT]
    return [action_tool(action) for action in shown] + scoped + _route_tools(actions)


__all__ = ["FIND_ACTION", "LISTED_BY_DEFAULT", "LIST_ALL", "ROUTE_TOOLS", "RUN_ACTION", "action_tool",
           "callable_actions", "hints", "tools_for"]
