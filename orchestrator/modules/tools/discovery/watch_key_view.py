"""PRD-299 wave 3 (watches): what a server key's turn reads of the workspace's Watches (``watches:read``).

``platform_list_watches`` and ``platform_get_watch`` already leave out a room's Watches on a turn with no reader
(``services.rooms.listed.watches_kept``, ``services.rooms.later_work_changes.kept_watches``), and neither names
who set a Watch (``created_by`` is not in ``handlers_watches.watch_to_dict``). On a server key's turn the two
answers keep a Watch's own record as it is: its id, kind and target's id, its status and policy, its bar and
score, its budgets and the actions it took, and its dates (``SHOWN``). The rest is text copied from, or
written about, the work it watches, so it is given only where the key also reads that work:

- **The target's read scope** (``TARGET_SCOPE``: ``tasks:read`` for a ticket, ``missions:read`` for a Mission,
  ``playbooks:read`` for a Playbook run or a scheduled Playbook). A Watch's title is "Watch: " and the
  ticket's title, the Mission's goal or the Playbook's name; its ``success_criteria`` is the ticket's
  description or the Mission's goal; its ``final_verdict`` is the judge's reasoning about the work's output;
  an event's ``summary`` and a lineage entry's ``reason`` quote a diagnosis of the work. Without the scope the
  title is ``NEUTRAL_TITLE``, the criteria and the summaries and reasons are None, and the verdict is one
  fixed sentence for a Watch that passed or failed (``VERDICTS``), else None.
- **Card numbers** (``#0042``, ``#0042.3``) in any text a key reads are the board's: a key without
  ``tasks:read`` reads ``A_CARD`` in their place, as ``card_numbers`` numbers a card only for a key that holds it.
- **No person and no agent.** No one is named as the Watch's maker: a key reads only whether this key set it
  (``set_by_this_key``). The Watch's agent is not in the answer, by name or id.

A failed list reads as one fixed sentence (``LIST_UNREAD``), never the handler's error text. Pure apart from the
one read of which Watches this key set. Any other turn reads both answers as they are.
"""
from __future__ import annotations

import functools
import re
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from core.auth.scopes import MISSIONS_READ, PLAYBOOKS_READ, TASKS_READ

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

TARGET_SCOPE: Mapping[str, str] = MappingProxyType({
    "mission": MISSIONS_READ,
    "playbook_execution": PLAYBOOKS_READ,
    "scheduled_playbook": PLAYBOOKS_READ,
    "board_task": TASKS_READ,
})
TARGET_NOUN: Mapping[str, str] = MappingProxyType({
    "mission": "a Mission",
    "playbook_execution": "a Playbook run",
    "scheduled_playbook": "a scheduled Playbook",
    "board_task": "a ticket",
})
SHOWN = ("id", "watch_type", "target_type", "target_id", "status", "policy", "quality_threshold", "final_score",
         "final_score_display", "actions_taken", "action_budget", "last_checked_at", "next_check_at",
         "deadline_at", "created_at", "closed_at")
TITLE, CRITERIA, VERDICT, LINEAGE = "title", "success_criteria", "final_verdict", "lineage"
SET_BY_THIS_KEY = "set_by_this_key"
NEUTRAL_TITLE = "A Watch on {noun}"
SOME_WORK = "some work"
VERDICTS: Mapping[str, str] = MappingProxyType({
    "passed": "The watched work passed.",
    "failed": "The watched work did not pass.",
})
EVENT_SHOWN = ("event_type", "score", "action_taken", "requires_attention", "created_at")
SUMMARY = "summary"
LINEAGE_SHOWN = ("target_type", "target_id", "since")
REASON = "reason"
CARD_NUMBER = re.compile(r"#\d+(?:\.\d+)?")
A_CARD = "a card"
LIST_UNREAD = "The Watches could not be read just now."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def reads_the_target(target_type: Any) -> bool:
    """Whether this server key's turn reads the work a Watch of ``target_type`` watches."""
    from core.security.surface import key_reads

    scope = TARGET_SCOPE.get(str(target_type))
    return scope is not None and key_reads(scope)


def text_as_read(value: Any) -> Any:
    """``value`` as a key reads it: a card's number given only to a key that holds ``tasks:read``."""
    from core.security.surface import key_reads

    if not isinstance(value, str) or key_reads(TASKS_READ):
        return value
    return CARD_NUMBER.sub(A_CARD, value)


def _lineage_seen(entries: Any) -> List[Dict[str, Any]]:
    seen: List[Dict[str, Any]] = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, Mapping):
            continue
        reason = text_as_read(entry.get(REASON)) if reads_the_target(entry.get("target_type")) else None
        seen.append({**{key: entry.get(key) for key in LINEAGE_SHOWN}, REASON: reason})
    return seen


def watch_seen(row: Mapping[str, Any], set_by_this_key: bool) -> Dict[str, Any]:
    """One Watch (``watch_to_dict``'s shape) as a server key reads it (see the module), a new dict."""
    target_type = row.get("target_type")
    reads = reads_the_target(target_type)
    noun = TARGET_NOUN.get(str(target_type), SOME_WORK)
    seen = {key: row.get(key) for key in SHOWN if key in row}
    seen[TITLE] = text_as_read(row.get(TITLE)) if reads else NEUTRAL_TITLE.format(noun=noun)
    seen[CRITERIA] = text_as_read(row.get(CRITERIA)) if reads else None
    seen[VERDICT] = text_as_read(row.get(VERDICT)) if reads else VERDICTS.get(str(row.get("status")))
    if LINEAGE in row:
        seen[LINEAGE] = _lineage_seen(row.get(LINEAGE))
    seen[SET_BY_THIS_KEY] = bool(set_by_this_key)
    return seen


def event_seen(event: Mapping[str, Any], target_type: Any) -> Dict[str, Any]:
    """One of a Watch's recent events as a server key reads it: its summary only with the target's scope."""
    seen = {key: event.get(key) for key in EVENT_SHOWN}
    seen[SUMMARY] = text_as_read(event.get(SUMMARY)) if reads_the_target(target_type) else None
    return seen


def set_by_the_key(db: Any, workspace_id: Any, watch_ids: Iterable[Any]) -> FrozenSet[str]:
    """Which of ``watch_ids`` (the workspace's) this server key set: its principal is their ``created_by``."""
    from core.models.watches import Watch
    from core.security.surface import server_key_principal

    principal, ids = server_key_principal(), [str(i) for i in watch_ids if i]
    if not principal or not ids:
        return frozenset()
    rows = (db.query(Watch.id)
            .filter(Watch.workspace_id == str(workspace_id), Watch.id.in_(ids), Watch.created_by == principal)
            .all())
    return frozenset(str(row[0]) for row in rows)


async def _theirs(db: Any, workspace_id: Any, rows: Iterable[Mapping[str, Any]]) -> FrozenSet[str]:
    return await run_in_threadpool(set_by_the_key, db, workspace_id, [row.get("id") for row in rows])


def _succeeded(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("success") is True


def listed_for_a_key(handler: Handler) -> Handler:
    """Wrap ``platform_list_watches``: a server key's turn reads each Watch by ``watch_seen``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _server_key_turn():
            return answer
        if not _succeeded(answer):
            return {"success": False, "error": LIST_UNREAD}
        rows = [row for row in answer.get("watches") or [] if isinstance(row, Mapping)]
        theirs = await _theirs(db, workspace_id, rows)
        watches = [watch_seen(row, str(row.get("id")) in theirs) for row in rows]
        return {"success": True, "watches": watches, "total": len(watches)}
    return wrapped


def one_watch_for_a_key(answer: Dict[str, Any], theirs: FrozenSet[str]) -> Dict[str, Any]:
    """``platform_get_watch``'s answer as a server key reads it, a new dict."""
    row = answer.get("watch") if isinstance(answer.get("watch"), Mapping) else {}
    events = [event for event in answer.get("recent_events") or [] if isinstance(event, Mapping)]
    return {"success": True, "watch": watch_seen(row, str(row.get("id")) in theirs),
            "recent_events": [event_seen(event, row.get("target_type")) for event in events]}


def read_for_a_key(handler: Handler) -> Handler:
    """Wrap ``platform_get_watch``: a server key's turn reads the Watch and its events as the module says. Its
    failures are the handler's own sentences ("watch_id is required", "Watch ... not found")."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _server_key_turn() or not _succeeded(answer):
            return answer
        watch = answer.get("watch") if isinstance(answer.get("watch"), Mapping) else {}
        return one_watch_for_a_key(answer, await _theirs(db, workspace_id, [watch]))
    return wrapped


def watch_answer_for_a_key(answer: Dict[str, Any], set_by_this_key: bool) -> Dict[str, Any]:
    """A write's answer (``platform_create_watch``, ``platform_cancel_watch``) with its Watch as a key reads it."""
    watch: Optional[Any] = answer.get("watch")
    if not isinstance(watch, Mapping):
        return answer
    return {**answer, "watch": watch_seen(watch, set_by_this_key)}


__all__ = [
    "A_CARD", "LIST_UNREAD", "NEUTRAL_TITLE", "SET_BY_THIS_KEY", "TARGET_NOUN", "TARGET_SCOPE", "VERDICTS",
    "event_seen", "listed_for_a_key", "one_watch_for_a_key", "read_for_a_key", "reads_the_target",
    "set_by_the_key", "text_as_read", "watch_answer_for_a_key", "watch_seen",
]
