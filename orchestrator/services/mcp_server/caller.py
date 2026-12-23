"""PRD-299: a server key as the MCP wire's ``Caller`` (``services/session_tools_rpc.py``).

The key's tools are ``catalogue.tools_for`` its scopes. The names it may call are the route's own
(``find_action``, ``run_action`` and its scoped tools, ``route_tools``) and every offered action
(``core.security.server_key_actions.OFFERED``): an offered action its scopes do not open still goes to
the executor, whose gate refuses it as it refuses any key (``SERVER_KEY_REFUSAL``), and a scoped tool
its scopes do not open is refused by the runner in the same words. Any other name, an admin,
super-admin or excluded action's among them, is answered with this route's own sentence and runs nothing.

What a key sends is bounded here, before anything runs. A read's arguments (an id, a name, a filter or a
query) are at most ``MAX_ARGUMENTS_CHARS`` of JSON, and so are the route's own tools' and those of a name
the registry does not hold. A write's are at most ``MAX_WRITE_ARGUMENTS_CHARS`` (PRD-299 Wave 2: a
document's text, a Playbook's steps, an agent's persona). run_action's ``action`` has the shape of an
action's name, so nothing else reaches the executor, its log lines or the tool log.

The key's scopes are kept as the key stores them; only the executor's gate reads them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from services.mcp_server.catalogue import FIND_ACTION, ROUTE_TOOLS, RUN_ACTION, tools_for

KEY_INSTRUCTIONS = (
    "Automatos, for the workspace this server key belongs to. The tool list holds a few common actions; "
    "the key may call many more: find_action searches all of them, and run_action runs one by name."
)
UNKNOWN_TOOL = "There is no tool by that name on this server."
ARGUMENTS_NOT_AN_OBJECT = "A tool's arguments must be an object."
ACTION_NOT_NAMED = "run_action needs the name of the action to run, in action."
ACTION_NOT_A_NAME = "run_action's action must be an action's name, as find_action gives it."
PARAMS_NOT_AN_OBJECT = "run_action's params must be an object."
MAX_ARGUMENTS_CHARS = 8000
MAX_WRITE_ARGUMENTS_CHARS = 200_000
ARGUMENTS_BOUND = "A call's arguments may be at most {bound} characters of JSON."
ARGUMENTS_TOO_LONG = ARGUMENTS_BOUND.format(bound=MAX_ARGUMENTS_CHARS)
WRITE_ARGUMENTS_TOO_LONG = (
    f"The arguments of a call that changes something may be at most {MAX_WRITE_ARGUMENTS_CHARS} characters of JSON."
)
READ_LEVEL = "read"
# Every action's name is lower snake case (the longest is 36 characters today).
ACTION_NAME = re.compile(r"[a-z][a-z0-9_]{0,99}")
# PRD-302 US-302-11: optional client attribution header; only validated cli/<ver> or mcp/<ver> values are accepted.
CLIENT_HEADER = "X-Automatos-Client"
DEFAULT_CLIENT_KIND = "mcp"
_CLIENT_KINDS: Dict[str, str] = {"cli": "cli", "mcp": "mcp"}
CLIENT_HEADER_PATTERN = re.compile(r"\A(cli|mcp)/[0-9A-Za-z._+-]{1,32}\Z")


def _canonical_client_kind(kind: Any) -> str:
    """Return an untainted literal client kind (``cli`` or ``mcp``), defaulting to ``mcp``."""
    return _CLIENT_KINDS.get(kind, DEFAULT_CLIENT_KIND) if isinstance(kind, str) else DEFAULT_CLIENT_KIND


def parse_client_kind(raw: Optional[str]) -> str:
    """Validate optional ``X-Automatos-Client`` header; default to ``mcp`` on missing or malformed values."""
    if not isinstance(raw, str):
        return DEFAULT_CLIENT_KIND
    match = CLIENT_HEADER_PATTERN.fullmatch(raw)
    return _CLIENT_KINDS[match.group(1)] if match is not None else DEFAULT_CLIENT_KIND


class KeyCallRefused(Exception):
    """A call the wire refuses before it runs; its message is what the key reads."""


@dataclass(frozen=True)
class KeyTool:
    """A name the key may call: one of the route's own tools, or an offered action."""

    name: str


@dataclass(frozen=True)
class KeyCaller:
    """One request's server key: its workspace, its scopes as stored, its principal (``sdk:<id>``) and
    the action categories its workspace is not shown (``hidden``, PRD-251B)."""

    workspace_id: UUID
    scopes: Tuple[str, ...]
    principal: str
    list_all: bool = False
    hidden: Tuple[str, ...] = ()
    client_kind: str = DEFAULT_CLIENT_KIND
    instructions: str = KEY_INSTRUCTIONS
    refusals: Tuple[type, ...] = (KeyCallRefused,)
    # The request context the server-key gate built for this request: a scoped tool that runs a REST route's
    # own function for the key (route_tools: chat_with_agent) runs it as the gate made the key's caller.
    request_context: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "client_kind", _canonical_client_kind(self.client_kind))

    @property
    def context(self) -> "KeyCaller":
        return self

    def label(self) -> str:
        return f"server key {self.principal}"

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return tools_for(self.scopes, self.list_all, self.hidden)

    def offered_tool(self, name: str) -> Optional[KeyTool]:
        from core.security.server_key_actions import OFFERED
        from services.mcp_server.route_tools import route_tool

        return KeyTool(name) if name in ROUTE_TOOLS or name in OFFERED or route_tool(name) is not None else None

    def not_offered_text(self, name: str) -> str:
        return UNKNOWN_TOOL

    def resolve_parameters(self, tool: KeyTool, arguments: Any) -> Dict[str, Any]:
        """The call's arguments as an object; run_action's as ``{"action", "params"}``. Nothing is
        injected: the workspace and the turn are the server's (``runner``)."""
        given = {} if arguments is None else arguments
        if not isinstance(given, dict):
            raise KeyCallRefused(ARGUMENTS_NOT_AN_OBJECT)
        chars = _json_chars(given)
        if chars > MAX_WRITE_ARGUMENTS_CHARS:
            raise KeyCallRefused(WRITE_ARGUMENTS_TOO_LONG)
        if _is_a_scoped_tool_within_its_bound(tool.name, chars):
            return dict(given)
        if tool.name != RUN_ACTION:
            _within_its_bound(tool.name, chars)
            return dict(given)
        action = given.get("action")
        params = {} if given.get("params") is None else given.get("params")
        if not isinstance(action, str) or not action.strip():
            raise KeyCallRefused(ACTION_NOT_NAMED)
        if not ACTION_NAME.fullmatch(action.strip()):
            raise KeyCallRefused(ACTION_NOT_A_NAME)
        if not isinstance(params, dict):
            raise KeyCallRefused(PARAMS_NOT_AN_OBJECT)
        _within_its_bound(action.strip(), chars)
        return {"action": action.strip(), "params": dict(params)}


def _json_chars(arguments: Dict[str, Any]) -> int:
    """How long a call's arguments are, written as compact JSON."""
    return len(json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), default=str))


def _is_a_scoped_tool_within_its_bound(name: str, chars: int) -> bool:
    """Whether ``name`` is one of the route's scoped tools (``route_tools``); its arguments past its own
    bound, or past a read's when it names none, are refused."""
    from services.mcp_server.route_tools import route_tool

    scoped = route_tool(name)
    if scoped is None:
        return False
    bound = scoped.max_arguments_chars or MAX_ARGUMENTS_CHARS
    if chars > bound:
        raise KeyCallRefused(ARGUMENTS_BOUND.format(bound=bound))
    return True


def _within_its_bound(action: str, chars: int) -> None:
    """Refuse arguments longer than ``action`` may be sent. Only an offered action the registry labels as
    something other than a read has the write's bound; a read, the route's own tools and any other name
    keep the read's."""
    if chars <= MAX_ARGUMENTS_CHARS or _changes_something(action):
        return
    raise KeyCallRefused(ARGUMENTS_TOO_LONG)


def _changes_something(action: str) -> bool:
    """Whether ``action`` is an offered action the registry labels as other than a read."""
    from core.security.server_key_actions import OFFERED
    from modules.tools.discovery.action_registry import get_action_registry

    if action not in OFFERED:
        return False
    definition = get_action_registry().get(action)
    return definition is not None and definition.permission_level != READ_LEVEL


def key_caller(ctx: Any, list_all: bool = False, client_kind: str = DEFAULT_CLIENT_KIND) -> KeyCaller:
    """The caller for a request the server-key gate let through (``core.auth.server_key_gate``): its key's
    scopes from the key's row, and the categories its workspace is not shown (threadpool: database reads,
    on one session of its own)."""
    from core.database.database import SessionLocal
    from modules.tools.discovery.hidden_categories import hidden_categories_for_workspace

    db = SessionLocal()
    try:
        scopes = stored_scopes(db, ctx.api_key_id, ctx.workspace_id)
        hidden = tuple(hidden_categories_for_workspace(ctx.workspace_id, db))
    finally:
        db.close()
    safe_kind = _canonical_client_kind(client_kind)
    return KeyCaller(workspace_id=ctx.workspace_id, scopes=scopes, principal=str(ctx.user.id),
                     list_all=list_all, hidden=hidden, client_kind=safe_kind, request_context=ctx)


def stored_scopes(db: Any, api_key_id: Any, workspace_id: Any) -> Tuple[str, ...]:
    """The key's scopes as its row holds them, in its own workspace; none for a key that is not there."""
    from core.models.sdk_api_keys import SdkApiKey

    row = (db.query(SdkApiKey.permissions)
           .filter(SdkApiKey.id == UUID(str(api_key_id)), SdkApiKey.workspace_id == workspace_id).first())
    return tuple(scope for scope in ((row[0] if row else None) or ()) if isinstance(scope, str))


__all__ = ["ACTION_NOT_A_NAME", "ARGUMENTS_TOO_LONG", "CLIENT_HEADER", "DEFAULT_CLIENT_KIND", "FIND_ACTION",
           "KEY_INSTRUCTIONS", "KeyCallRefused", "KeyCaller", "KeyTool", "MAX_ARGUMENTS_CHARS",
           "MAX_WRITE_ARGUMENTS_CHARS", "UNKNOWN_TOOL", "WRITE_ARGUMENTS_TOO_LONG", "key_caller",
           "parse_client_kind", "stored_scopes"]
