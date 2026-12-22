"""PRD-299 US-204 (section 5.8): what the key screen offers a server key, as ``GET /api/api-keys/scopes``
answers it.

Built at request time from the lists that decide what a key may do, so the screen keeps no list of its own:

- the scopes: ``core.auth.scopes.VALID_PERMISSIONS`` in its order, less the ones the screen does not offer
  (``core.auth.scope_descriptions.NOT_ON_THE_KEY_SCREEN``), each with its words from
  ``core.auth.scope_descriptions.SCOPE_WORDS``, grouped by category (the part before the colon);
- under each scope, the actions it opens over MCP: exactly ``OFFERED_BY_SCOPE[scope]``
  (``core.security.server_key_actions``), each with the registry's first sentence of its description,
  its level (read, write or destructive) and whether it waits for a person on a key's call (it asks for
  confirmation, or is in ``WAITS_FOR_A_PERSON``); and the route's own tools the scope opens
  (``services.mcp_server.route_tools.opened_for``);
- the two choices the screen offers in one click: "read everything" and "read and write";
- whether ``POST /api/v1/mcp`` is on (``MCP_SERVER_ENABLED``, read on every call), and its path.

It names no key, no workspace and nothing a person keeps: the same answer for every caller of an install.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, List, Literal, Sequence, Tuple

from pydantic import BaseModel, Field

from config import config
from core.auth.scope_descriptions import NOT_ON_THE_KEY_SCREEN, SCOPE_WORDS, ScopeWords
from core.auth.scopes import AGENTS_CHAT, APPROVALS_READ, MCP_CONNECT, PLAYBOOKS_EXECUTE, VALID_PERMISSIONS
from core.security.server_key_actions import OFFERED_BY_SCOPE, READ_SUFFIX, WAITS_FOR_A_PERSON, WRITE_SUFFIX
from core.security.server_key_route_actions import LIVE_ON_A_KEYS_CALL

logger = logging.getLogger(__name__)

# The MCP route (api/mcp_server.py: the "/api/v1" router's POST "/mcp"). A test holds it to the router.
MCP_ROUTE_PATH = "/api/v1/mcp"
SCOPE_SEPARATOR = ":"
READ_EVERYTHING = "read_everything"
READ_AND_WRITE = "read_and_write"
# Scopes "read and write" holds beyond the write scopes: a Playbook's run (PRD-274, KEEPS_ITS_SCOPE) and the
# keyed chat turn with a lean agent (PRD-299 section 5.6).
RUNS_AND_CHAT: Tuple[str, ...] = (PLAYBOOKS_EXECUTE, AGENTS_CHAT)
_FIRST_SENTENCE = re.compile(r"^(.+?[.!?])(?:\s|$)")

Level = Literal["read", "write", "destructive"]
Access = Literal["read", "write"]
READ_LEVEL: Literal["read"] = "read"
WRITE_LEVEL: Literal["write"] = "write"
DESTRUCTIVE_LEVEL: Literal["destructive"] = "destructive"


class KeyScopeAction(BaseModel):
    """One action (or one of the route's own tools) a scope opens to a key over MCP."""

    name: str
    description: str = Field(..., description="The first sentence of the action's description")
    level: Level
    waits_for_a_person: bool = Field(..., description="On a key's call it raises an approval and waits")


class KeyScopeChoice(BaseModel):
    """One scope a server key may be given."""

    scope: str
    label: str
    description: str
    access: Access
    actions: List[KeyScopeAction] = Field(..., description="What the scope opens over MCP: its offered actions")
    tools: List[KeyScopeAction] = Field(..., description="The MCP route's own tools the scope opens")


class KeyScopeCategory(BaseModel):
    """The scopes of one category, in the order core lists them."""

    category: str
    label: str
    scopes: List[KeyScopeChoice]


class KeyScopePreset(BaseModel):
    """A choice of scopes made in one click."""

    id: Literal["read_everything", "read_and_write"]
    scopes: List[str]


class McpServerState(BaseModel):
    """Whether this install's MCP route is on, where it is, and the scope a key needs to connect."""

    enabled: bool
    path: str
    scope: str


class KeyScopeChoices(BaseModel):
    """``GET /api/api-keys/scopes``: what the key screen offers a server key."""

    categories: List[KeyScopeCategory]
    presets: List[KeyScopePreset]
    mcp: McpServerState


def one_line(text: Any) -> str:
    """The first sentence of a description, on one line ("" for none)."""
    flat = " ".join(str(text or "").split())
    found = _FIRST_SENTENCE.match(flat)
    return found.group(1) if found else flat


def _level(permission_level: Any) -> Level:
    """A registry permission level as the screen names it: read, destructive, or write for any other."""
    level = str(permission_level or "").strip().lower()
    if level == READ_LEVEL:
        return READ_LEVEL
    if level == DESTRUCTIVE_LEVEL:
        return DESTRUCTIVE_LEVEL
    return WRITE_LEVEL


def _action(name: str, scope: str, registry: Any) -> KeyScopeAction:
    """One offered action from the registry's definition. An action the registry does not hold (the action
    list's test forbids it) is named with no description, at its scope's level."""
    definition = registry.get(name)
    if definition is None:
        logger.warning("Offered action %s is not in the action registry", name)
        level: Level = READ_LEVEL if scope.endswith(READ_SUFFIX) else WRITE_LEVEL
        return KeyScopeAction(name=name, description="", level=level, waits_for_a_person=name in WAITS_FOR_A_PERSON)
    asks = bool(getattr(definition, "requires_confirmation", False)) or name in WAITS_FOR_A_PERSON
    waits = asks and name not in LIVE_ON_A_KEYS_CALL
    return KeyScopeAction(name=name, description=one_line(definition.description),
                          level=_level(definition.permission_level), waits_for_a_person=waits)


def _route_tools(scope: str) -> List[KeyScopeAction]:
    """The MCP route's own tools this one scope opens (the approval reads, the chat turn)."""
    from services.mcp_server.route_tools import opened_for

    return [KeyScopeAction(name=tool.name, description=one_line(tool.description),
                           level=READ_LEVEL if tool.read_only else WRITE_LEVEL, waits_for_a_person=False)
            for tool in opened_for([scope])]


def _words(scope: str) -> ScopeWords:
    """The scope's words; a scope added to core with none yet (its test fails) is named as itself."""
    words = SCOPE_WORDS.get(scope)
    if words is None:
        logger.warning("Scope %s has no words in core/auth/scope_descriptions.py", scope)
        return ScopeWords(label=scope, description="", writes=not scope.endswith(READ_SUFFIX))
    return words


def _choice(scope: str, registry: Any) -> KeyScopeChoice:
    """One scope with its words, the actions it opens over MCP and the route's own tools it opens."""
    words = _words(scope)
    return KeyScopeChoice(
        scope=scope, label=words.label, description=words.description,
        access=WRITE_LEVEL if words.writes else READ_LEVEL,
        actions=[_action(name, scope, registry) for name in OFFERED_BY_SCOPE.get(scope, ())],
        tools=_route_tools(scope),
    )


def _category_of(scope: str) -> str:
    """The scope's category: the part before the colon ("tasks" of "tasks:read")."""
    return scope.split(SCOPE_SEPARATOR, 1)[0]


def _category_label(choice: KeyScopeChoice) -> str:
    """The category's name as its scopes' labels write it ("Tasks" of "Tasks: Read")."""
    return choice.label.split(SCOPE_SEPARATOR, 1)[0].strip()


def offered_scopes() -> List[str]:
    """The scopes the key screen offers a server key, in ``VALID_PERMISSIONS``'s order."""
    return [scope for scope in VALID_PERMISSIONS if scope not in NOT_ON_THE_KEY_SCREEN]


def _categories(choices: Sequence[KeyScopeChoice]) -> List[KeyScopeCategory]:
    """The choices grouped by category, each category where its first scope stands."""
    grouped: Dict[str, List[KeyScopeChoice]] = {}
    for choice in choices:
        grouped.setdefault(_category_of(choice.scope), []).append(choice)
    return [KeyScopeCategory(category=category, label=_category_label(members[0]), scopes=members)
            for category, members in grouped.items()]


def _opens_something(choice: KeyScopeChoice) -> bool:
    """The scope opens at least one action or one of the route's own tools."""
    return bool(choice.actions or choice.tools)


def _presets(choices: Sequence[KeyScopeChoice]) -> List[KeyScopePreset]:
    """"read everything": mcp:connect, every read scope that opens something over MCP, and approvals:read;
    "read and write": that, every write scope that opens an action, a Playbook's run and the chat turn."""
    reads = [choice.scope for choice in choices
             if choice.scope.endswith(READ_SUFFIX) and (_opens_something(choice) or choice.scope == APPROVALS_READ)]
    read_everything = _in_order(choices, [MCP_CONNECT, *reads])
    writes = [choice.scope for choice in choices if choice.scope.endswith(WRITE_SUFFIX) and choice.actions]
    read_and_write = _in_order(choices, [*read_everything, *writes, *RUNS_AND_CHAT])
    return [KeyScopePreset(id=READ_EVERYTHING, scopes=read_everything),
            KeyScopePreset(id=READ_AND_WRITE, scopes=read_and_write)]


def _in_order(choices: Sequence[KeyScopeChoice], wanted: Iterable[str]) -> List[str]:
    """``wanted`` less any scope the answer does not hold, mcp:connect first, the rest in the answer's order."""
    held = set(wanted)
    ordered = [choice.scope for choice in choices if choice.scope in held]
    return sorted(ordered, key=lambda scope: scope != MCP_CONNECT)


def key_scope_choices() -> KeyScopeChoices:
    """The key screen's answer, built now from the scope list, the action list and the registry."""
    from modules.tools.discovery.action_registry import get_action_registry

    registry = get_action_registry()
    choices = [_choice(scope, registry) for scope in offered_scopes()]
    return KeyScopeChoices(
        categories=_categories(choices),
        presets=_presets(choices),
        mcp=McpServerState(enabled=bool(config.MCP_SERVER_ENABLED), path=MCP_ROUTE_PATH, scope=MCP_CONNECT),
    )


__all__ = ["MCP_ROUTE_PATH", "READ_AND_WRITE", "READ_EVERYTHING", "KeyScopeAction", "KeyScopeCategory",
           "KeyScopeChoice", "KeyScopeChoices", "KeyScopePreset", "McpServerState", "key_scope_choices",
           "offered_scopes", "one_line"]
