"""F155 — the surface a chat turn runs on.

A public widget turn is an anonymous visitor's. The chat service marks the
turn for its duration, and the predicates every gate shares read the mark, so
it holds whatever caller context a tool call built: a widget turn is made for
nobody (core.security.driving_user), never autonomous (the full-autonomy dial,
core.services.auto_autonomy, is the owner's grant to Auto, not to the site's
visitors), never an admin or super admin and never the human whose
instruction approves a card (platform_executor), and is offered no admin tier
(tool_router). A widget turn also carries its key's scopes, which decide what
it may call at all (core.security.widget_scopes), and its key's team lock,
which scopes every document it reads (core.team_access.retrieval_team), and
the agent it is locked to, if any (whose own plugins it may use). The mark is a context
variable, not state on the process-wide tool router, so concurrent turns never
see each other's; tasks a turn starts inherit it. Work a widget turn starts
that runs later, outside the turn (a mission's tasks on the coordinator tick,
a playbook's steps), carries the turn's origin on its config (stamp_origin)
and runs under it again (origin_surface); a retry or rerun of that work
carries it on (origin_of).

PRD-299: a server key's turn is the second surface a key makes (SERVER_KEY).
It is made for nobody as a widget turn is: every gate that answers who a turn
is made for, and what standing it has, reads keyed_turn(), so a server key's
turn is never an admin, a super admin, autonomous or the person whose
instruction approves a card. It carries its key's scopes, which decide what it
may call at all (core.security.server_key_scopes), and names its key
(server_key_principal), so what the turn makes is recorded as that key's.
widget_team() and widget_agent_lock() answer None on it. A handler shows a
key's turn what it shows a visitor (visitor_view), except a server key's turn
whose key holds the category's read scope (key_reads): that turn reads what
the key's REST routes give it, and still nothing a team limits or a person
keeps.

PRD-299 Wave 2: work a server key's turn starts that runs later (a ticket's
run, a Playbook's run, a Mission's tasks) is the workspace's own, as the same
work is when the key starts it through its REST routes (PRD-274): it carries
no mark (stamp_origin stamps none for it, and a task it starts is started
under none: as_the_workspaces_own), it is recorded as started by the key, and
what the key gave it is never read as the owner's words. Only a widget turn's
later work keeps its turn's mark.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, FrozenSet, Iterable, Iterator, Mapping, NamedTuple, Optional

WIDGET = "widget"
SERVER_KEY = "server_key"
ORIGIN_SURFACE = "origin_surface"
ORIGIN_SCOPES = "origin_scopes"
ORIGIN_TEAM = "origin_team"
ORIGIN_AGENT_LOCK = "origin_agent_lock"
_ORIGIN_KEYS = (ORIGIN_SURFACE, ORIGIN_SCOPES, ORIGIN_TEAM, ORIGIN_AGENT_LOCK)


class _Turn(NamedTuple):
    surface: Optional[str]
    scopes: FrozenSet[str]
    team: Optional[str]
    agent_lock: Optional[int] = None
    key: Optional[str] = None


_surface_var: ContextVar[_Turn] = ContextVar("turn_surface", default=_Turn(None, frozenset(), None))


def widget_turn() -> bool:
    """The current turn is a public widget visitor's."""
    return _surface_var.get().surface == WIDGET


def widget_scopes() -> FrozenSet[str]:
    """The widget key's scopes on a widget turn; empty on any other turn."""
    turn = _surface_var.get()
    return turn.scopes if turn.surface == WIDGET else frozenset()


def server_key_turn() -> bool:
    """The current turn is a server key's (PRD-299)."""
    return _surface_var.get().surface == SERVER_KEY


def server_key_scopes() -> FrozenSet[str]:
    """The server key's scopes on a server key's turn; empty on any other turn."""
    turn = _surface_var.get()
    return turn.scopes if turn.surface == SERVER_KEY else frozenset()


def server_key_principal() -> Optional[str]:
    """The server key a server key's turn is made by (``sdk:<key id>``, PRD-299 Wave 2), so what the
    turn makes or asks for is recorded as that key's; None on any other turn."""
    turn = _surface_var.get()
    return turn.key if turn.surface == SERVER_KEY else None


def keyed_turn() -> bool:
    """The current turn is a key's, a widget visitor's or a server key's, and so
    made for nobody. It reads the two predicates by name, so a test that stands
    in for one of them stands in for this as well."""
    return widget_turn() or server_key_turn()


def key_reads(scope: str) -> bool:
    """The current turn is a server key's whose key holds ``scope`` (PRD-299 US-103): its key was given
    that category's reads, as the key's REST routes give them."""
    return server_key_turn() and scope in server_key_scopes()


def visitor_view(scope: str) -> bool:
    """A handler answers this turn with what it shows a visitor: a key's turn (a widget's, or a server
    key's), unless it is a server key's whose key holds ``scope``, the category's read scope."""
    return keyed_turn() and not key_reads(scope)


def reads_only_the_shared() -> bool:
    """The turn reads only documents no team limits and no person keeps
    (services.document_key_access): a server key's turn, by the rule PRD-274
    set for a key (PRD-299 section 5.4), or a room's (PRD-289 section 5.6)."""
    from core.security.room_turn import in_a_room_turn

    return server_key_turn() or in_a_room_turn()


def widget_team() -> Optional[str]:
    """The widget key's team lock on a widget turn; None on any other turn or
    for a key without one."""
    turn = _surface_var.get()
    return turn.team if turn.surface == WIDGET else None


def widget_agent_lock() -> Optional[int]:
    """The agent the widget key is locked to, on a widget turn; None on any
    other turn or for a key any agent may answer."""
    turn = _surface_var.get()
    return turn.agent_lock if turn.surface == WIDGET else None


@contextmanager
def turn_surface(surface: Optional[str], scopes: Iterable[str] = (), team: Optional[str] = None,
                 agent_lock: Optional[int] = None, key: Optional[str] = None) -> Iterator[None]:
    """Mark every tool call made inside the block with ``surface`` and, on a
    key's turn, its key's ``scopes``; on a widget turn also its team lock and
    agent lock; on a server key's turn also the key itself (``key``, its
    ``sdk:<key id>``)."""
    from core.team_access import normalize_team

    lock = normalize_team(team) if team and team.strip() else None
    token = _surface_var.set(_Turn(surface, frozenset(scopes or ()), lock,
                                   int(agent_lock) if agent_lock is not None else None,
                                   str(key) if key else None))
    try:
        yield
    finally:
        try:
            _surface_var.reset(token)
        except ValueError:
            # Closed from another context (a finalizer, or a task the turn
            # started). That context is not this block's to change: writing to
            # it could clear a mark it inherited, so it is left as it is.
            pass


@contextmanager
def chat_turn_surface(widget_mode: bool, scopes: Iterable[str] = (), team: Optional[str] = None,
                      agent_lock: Optional[int] = None) -> Iterator[None]:
    """The surface a chat turn runs on (``StreamingChatService.stream_response_with_agent``): a widget
    turn's own mark, with its key's scopes, team lock and agent lock; on a server key's turn (the MCP
    route's chat tool: the route set the mark and the turn's task copied it) the key's mark, left as it
    is; on any other turn, none, as before."""
    if not widget_mode and _surface_var.get().surface == SERVER_KEY:
        yield
        return
    with turn_surface(WIDGET if widget_mode else None, scopes, team, agent_lock):
        yield


def stamp_origin(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A copy of ``config`` saying where the work was started: on a widget turn
    its surface, key scopes and team lock; otherwise nothing (work a server
    key's turn starts is the workspace's own, PRD-299 Wave 2). Server-set: a
    caller's values are dropped either way."""
    stamped = {key: value for key, value in dict(config or {}).items() if key not in _ORIGIN_KEYS}
    turn = _surface_var.get()
    if turn.surface == WIDGET:
        stamped.update({ORIGIN_SURFACE: WIDGET, ORIGIN_SCOPES: sorted(turn.scopes), ORIGIN_TEAM: turn.team})
        if turn.agent_lock is not None:
            stamped[ORIGIN_AGENT_LOCK] = turn.agent_lock
    return stamped


def origin_of(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The origin ``config`` was stamped with, for work that continues it (a
    retry, a rerun); empty unless a widget turn started it."""
    if not widget_born(config):
        return {}
    return {key: config[key] for key in _ORIGIN_KEYS if key in config}


def widget_born(config: Optional[Mapping[str, Any]]) -> bool:
    """The work ``config`` describes was started on a widget turn."""
    return (config or {}).get(ORIGIN_SURFACE) == WIDGET


@contextmanager
def origin_surface(config: Optional[Mapping[str, Any]]) -> Iterator[None]:
    """Run the block under the turn ``config`` was stamped from: a widget-born
    run's key scopes and team lock. Anything else runs as it is."""
    if widget_born(config):
        with turn_surface(WIDGET, config.get(ORIGIN_SCOPES) or (), config.get(ORIGIN_TEAM),
                          config.get(ORIGIN_AGENT_LOCK)):
            yield
    else:
        yield


@contextmanager
def as_the_workspaces_own() -> Iterator[None]:
    """PRD-299 Wave 2: start, inside the block, the work a server key's turn
    starts that runs later (a task for a Playbook's run, a Mission's planning).
    A task copies the marks of the code that starts it, so the block runs with
    no mark and what it starts runs as the workspace's own, as it does when the
    key starts it through its REST routes. On any other turn the block runs as
    it is: a widget turn's later work keeps its mark."""
    if _surface_var.get().surface != SERVER_KEY:
        yield
        return
    with turn_surface(None):
        yield
