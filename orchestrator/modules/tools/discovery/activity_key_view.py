"""PRD-299 US-301 (analytics): what a server key holding ``analytics:read`` reads of the activity feed.

``platform_get_activity_feed`` (``services.activity_service.ActivityService.get_feed``) merges four kinds of
entry: chats, a Playbook's runs (``recipe``), an agent's routine or heartbeat runs (``routine``) and board
tickets (``task``). Each kind but the chat is another category's record, so on a server key's turn:

- **Each kind is read only where the key also holds its category's read scope** (``KIND_SCOPES``): a ticket
  with ``tasks:read``, a Playbook's run with ``playbooks:read``, a routine with ``agents:read``. A kind the key
  does not read is never fetched, so the total counts only what the key reads. A ``type`` filter naming such a
  kind answers nothing of it, and a note says which scope reads it (``NOT_READ_NOTE``).
- **A chat is given by its title alone** (the owner's decision): its id, kind, status and times, never its
  first words, its link, or who or which agent it was with (``CHAT_FIELDS``). A key's feed holds only the
  visitor conversations (a key is no person: ``services.activity_chat_reader``).
- **An agent is named only to a key that also holds ``agents:read``**; otherwise an entry's agent is its id.
- **A stored failure's text reads as one fixed sentence** (``FAILED_TEXT``): a ticket's or a run's error, and
  a summary built from it. A routine's link to its report's file on the volume is not given.
- ``limit`` is a whole number from 1 to ``LIMIT_MAX``; anything else reads as ``LIMIT_DEFAULT``.

Every other turn reads the feed as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Tuple

from sqlalchemy.orm import Session

from core.auth.scopes import AGENTS_READ, PLAYBOOKS_READ, TASKS_READ

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CHAT, ROUTINE, RECIPE, TASK = "chat", "routine", "recipe", "task"
ALL_KINDS = (CHAT, ROUTINE, RECIPE, TASK)
# The read scope each kind of entry needs beyond analytics:read (a chat needs none: it is read by title).
KIND_SCOPES: Mapping[str, str] = {TASK: TASKS_READ, RECIPE: PLAYBOOKS_READ, ROUTINE: AGENTS_READ}
CHAT_FIELDS = ("id", "type", "name", "status", "started_at", "completed_at")
LIMIT_DEFAULT, LIMIT_MAX = 20, 50
DEFAULT_PERIOD = "7d"
FAILED_TEXT = "It failed. What the failure said is not given to a key."
NOT_READ_NOTE = "Entries of type '{kind}' are read with {scope}, which this key does not hold."
DELIVERABLES_LINK = "/deliverables"
SHOWING = "Showing {count} activities from the last {period}."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _reads(scope: str) -> bool:
    from core.security.surface import key_reads

    return key_reads(scope)


def reads_kind(kind: str) -> bool:
    """Whether a key's turn reads entries of ``kind``: a chat always, another kind with its scope; a kind the
    feed does not know is passed on (the feed answers nothing of it)."""
    scope = KIND_SCOPES.get(kind)
    return scope is None or _reads(scope)


def kinds_for_the_key(type_csv: Any) -> Tuple[List[str], List[str]]:
    """``(the kinds to fetch, the notes)`` for a key's ``type`` filter: with none, every kind the key reads."""
    asked = [part.strip() for part in str(type_csv).split(",") if part.strip()] if type_csv else []
    if not asked:
        return [kind for kind in ALL_KINDS if reads_kind(kind)], []
    notes = [NOT_READ_NOTE.format(kind=kind, scope=KIND_SCOPES[kind]) for kind in asked if not reads_kind(kind)]
    return [kind for kind in asked if reads_kind(kind)], notes


def limit_for_the_key(said: Any) -> int:
    """A key's ``limit``: a whole number from 1 to ``LIMIT_MAX``; anything else ``LIMIT_DEFAULT``."""
    if isinstance(said, bool) or not isinstance(said, int):
        return LIMIT_DEFAULT
    return max(1, min(said, LIMIT_MAX))


def _agent_seen(agent: Any) -> Any:
    """An entry's agent: whole to a key holding agents:read, else its id alone."""
    if not isinstance(agent, Mapping) or _reads(AGENTS_READ):
        return agent
    return {"id": agent.get("id")}


def _failure_seen(item: Mapping[str, Any]) -> Dict[str, Any]:
    """The entry with its stored failure's text, and a summary built from it, as ``FAILED_TEXT``."""
    if not item.get("error_message"):
        return dict(item)
    built_from_it = item.get("type") in (TASK, RECIPE)
    return {**item, "error_message": FAILED_TEXT, **({"summary": FAILED_TEXT} if built_from_it else {})}


def item_as_a_key_reads(item: Mapping[str, Any]) -> Dict[str, Any]:
    """One feed entry as a server key reads it (see the module), in a new dict."""
    if item.get("type") == CHAT:
        return {field: item.get(field) for field in CHAT_FIELDS}
    agents = item.get("agents") if isinstance(item.get("agents"), list) else []
    seen = {**_failure_seen(item), "agent": _agent_seen(item.get("agent")),
            "agents": [_agent_seen(agent) for agent in agents]}
    link = seen.get("source_url")
    if isinstance(link, str) and link.startswith(DELIVERABLES_LINK):
        seen = {**seen, "source_url": None}
    return seen


def _answered(period: str, items: List[Dict[str, Any]], total: Any, notes: List[str]) -> Dict[str, Any]:
    answer = {"success": True, "period": period, "items": items, "total": total,
              "message": SHOWING.format(count=len(items), period=period)}
    return {**answer, "notes": notes} if notes else answer


async def feed_for_a_key(handler: Handler, db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The feed on a server key's turn: only the kinds the key reads are fetched, and each entry is read as
    ``item_as_a_key_reads`` gives it."""
    period = str(params.get("period") or DEFAULT_PERIOD)
    kinds, notes = kinds_for_the_key(params.get("type"))
    if not kinds:
        return _answered(period, [], 0, notes)
    asked = {**params, "type": ",".join(kinds), "limit": limit_for_the_key(params.get("limit")), "period": period}
    answer = await handler(db, workspace_id, asked)
    if not answer.get("success"):
        return answer
    items = [item_as_a_key_reads(item) for item in answer.get("items") or [] if isinstance(item, Mapping)]
    return _answered(period, items, answer.get("total", len(items)), notes)


def feed_as_a_key_reads(handler: Handler) -> Handler:
    """Wrap ``get_activity_feed``: on a server key's turn ``feed_for_a_key``; every other turn as before."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        given: Dict[str, Any] = params or {}
        if not _server_key_turn():
            return await handler(db, workspace_id, given)
        return await feed_for_a_key(handler, db, workspace_id, given)
    return wrapped


__all__ = ["ALL_KINDS", "CHAT_FIELDS", "FAILED_TEXT", "KIND_SCOPES", "LIMIT_DEFAULT", "LIMIT_MAX", "NOT_READ_NOTE",
           "feed_as_a_key_reads", "feed_for_a_key", "item_as_a_key_reads", "kinds_for_the_key",
           "limit_for_the_key", "reads_kind"]
