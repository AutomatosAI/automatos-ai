"""The fields of a server key's ticket call, checked before anything is changed (PRD-299 wave 2).

``platform_update_task`` with an agent gives the card to that agent first, then edits it
(``agent_refs.gives_the_card_on_update``). On a server key's turn every field the edit and its move
would refuse is checked here before the card is given, so a refused call changes nothing: an empty
title, a priority, review mode or status the board does not have, tags that are not a list, a stop
(the edit carries no ``blocked_reason`` to the move: ``platform_update_task_status`` stops a card), and
a start of a card that has no agent and is given none.

A tag the module host gives (``module:<id>``, ``module-install``: ``services.module_host.module_keys.
is_host_tag``) is the platform's mark of a module's ticket, so a key sets none of them, on a ticket it
files or on a card it edits. A ticket a module's key files still carries its module's own ``module:<id>``:
``POST /api/v1/tasks`` adds it (``api.board_task_create.with_module_tag``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

TITLE, PRIORITY, REVIEW_MODE, TAGS, STATUS = "title", "priority", "review_mode", "tags", "status"
AGENT_KEYS = ("agent_id", "agent_name")
BLOCKED, IN_PROGRESS = "blocked", "in_progress"

EMPTY_TITLE = "title cannot be empty. Nothing was changed."
NO_SUCH_PRIORITY = "Invalid priority: {said}. Must be one of {valid}. Nothing was changed."
NO_SUCH_REVIEW_MODE = "Invalid review_mode: {said}. Must be one of {valid}. Nothing was changed."
NOT_A_TAG_LIST = "tags must be a list of strings. Nothing was changed."
NO_SUCH_STATUS = "Invalid status: {said}. Must be one of {valid}. Nothing was changed."
STOP_WITH_A_REASON = ("A card is stopped with platform_update_task_status, which takes its blocked_reason. "
                      "Nothing was changed.")
HOST_TAG = ("The tag '{tag}' marks a module's ticket, and only the platform gives it, so a key does not set it. "
            "{outcome}")
NOTHING_FILED = "Nothing was filed."
NOTHING_CHANGED = "Nothing was changed."


def host_tag_in(tags: Any) -> Optional[str]:
    """The first tag in ``tags`` (a list, or one tag) that only the module host gives; None for none. A tag
    is read as the board keeps it and the room rule reads it: trimmed, any case."""
    from services.module_host.module_keys import is_host_tag

    listed: Iterable[Any] = tags if isinstance(tags, (list, tuple)) else ([tags] if tags is not None else [])
    return next((str(tag) for tag in listed if is_host_tag(str(tag).strip().lower())), None)


def host_tag_refusal(tags: Any, outcome: str) -> Optional[str]:
    """The plain sentence naming the host's tag in ``tags``, ending with ``outcome``; None when there is none."""
    tag = host_tag_in(tags)
    return HOST_TAG.format(tag=tag, outcome=outcome) if tag is not None else None


def edit_fields_refusal(task: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why ``platform_update_task`` would refuse this call's fields on ``task``, in a plain sentence; None
    when every field is one it takes. Read before the card is given (see the module)."""
    from api.board_tasks import VALID_PRIORITIES, VALID_REVIEW_MODES, board_review_mode

    title, priority, mode, tags = (params.get(name) for name in (TITLE, PRIORITY, REVIEW_MODE, TAGS))
    if title is not None and not str(title).strip():
        return EMPTY_TITLE
    if priority is not None and (not isinstance(priority, str) or priority not in VALID_PRIORITIES):
        return NO_SUCH_PRIORITY.format(said=priority, valid=sorted(VALID_PRIORITIES))
    if mode is not None and board_review_mode(mode) is None:
        return NO_SUCH_REVIEW_MODE.format(said=mode, valid=sorted(VALID_REVIEW_MODES))
    if tags is not None and not isinstance(tags, list):
        return NOT_A_TAG_LIST
    return host_tag_refusal(tags, NOTHING_CHANGED) or _status_refusal(task, params)


def _status_refusal(task: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why the move a ``status`` in the edit makes would be refused for its own fields; None when it would
    not, or when the edit carries no status (``ticket_edit_moves.moves_the_card``)."""
    from api.board_tasks import NO_AGENT_NO_PROGRESS, VALID_STATUSES
    from modules.tools.discovery.ticket_edit_moves import moves_the_card
    from modules.tools.execution.call_effects import STATUS_WORDS

    if not moves_the_card(params):
        return None
    said = params[STATUS].strip()
    status = STATUS_WORDS.get(said.lower()) or said  # as the move reads it (``ticket_moves._in_the_boards_words``)
    if status not in VALID_STATUSES:
        return NO_SUCH_STATUS.format(said=said, valid=sorted(VALID_STATUSES))
    if status == BLOCKED:
        return STOP_WITH_A_REASON
    given = any(params.get(name) not in (None, "") for name in AGENT_KEYS)
    if status == IN_PROGRESS and not given and not task.assigned_agent_id:
        return f"{NO_AGENT_NO_PROGRESS} {NOTHING_CHANGED}"
    return None


__all__ = ["HOST_TAG", "NOTHING_CHANGED", "NOTHING_FILED", "STOP_WITH_A_REASON", "edit_fields_refusal",
           "host_tag_in", "host_tag_refusal"]
