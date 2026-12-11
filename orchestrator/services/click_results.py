"""PRD-256 FX-009 (night 12, B3, M5, E6): what the owner's click ran reaches the next turn.

After a click, the resume (api/approval_grants ``_resume_tool_call``) stored only whether
the call succeeded, and the chat history the next turn reads holds text parts only
(consumers/chatbot/prompt_analyzer): the mission the click created never reached the
model, which guessed its id again on the next turn and failed.

Now the resume keeps the result's ids and titles on the grant (``executed_result.ids``:
the mission's id, its card's number, a ticket's id and title), and the chat the ask came
from gets one line, "Your click ran: <what the card asked> → <ids>" (or why it did not go
through), posted as a text message through the one background write path
(``chat_messenger``), so the next turn's history carries it. Only a chat's ask is told;
an agent's or a board run's has no chat to tell.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple
from uuid import UUID

logger = logging.getLogger(__name__)

# The result keys that name what the call made or changed, in the order the line reads them.
ID_KEYS = ("mission_id", "task_id", "agent_id", "document_id", "execution_id", "playbook_id", "post_id", "id")
NUMBER_KEY = "number"
# A ticket's row id as the ids name it (a result's own "task_id", or its "task" row's "id").
TICKET_ROW_IDS = ("task_id", "id")
TITLE_KEYS = ("title", "name", "goal")
# Result objects that carry the row the call made or changed (get_mission's "mission", a ticket's "task").
ROWS = ("mission", "task", "agent", "execution", "post", "document")
ROW_ID = "id"
MAX_IDS = 6
TITLE_CHARS = 120
ERROR_CHARS = 500
ORIGIN = "owner_click"
ORIGIN_DENIED = "owner_click_denied"
ORIGIN_ANSWERED = "question_answer"
LINK_TYPE = "approval"
QUESTION_LINK_TYPE = "question"
CHAT_LANE = "chat"
LINE = "Your click ran: {act} → {ids}"
NOT_DONE = "Your click ran: {act} → it did not go through: {error}"
DECLINED_LINE = "Declined: {act} — nothing ran."
DISMISSED_LINE = "Question dismissed — nothing ran."
ANSWERED_RESUMING = "Question answered — resuming."
ANSWERED_RECORDED = "Question answered — answer recorded."
NO_IDS = "done"
NO_REASON = "no reason given"
IDS = "ids"
NOT_RUN = "The approved action could not be run."  # what a resume that raised stores; the detail is logged


def executed_summary(raw: Any) -> Dict[str, Any]:
    """The grant's ``executed_result`` for a resumed call's result: whether it ran, why
    not, and (FX-009) the ids and titles of what it made or changed."""
    raw = raw if isinstance(raw, dict) else {}
    ok = bool(raw.get("success"))
    summary: Dict[str, Any] = {
        "success": ok,
        "error": (str(raw.get("error"))[:ERROR_CHARS] if (not ok and raw.get("error")) else None),
        "requires_confirmation": bool(raw.get("requires_confirmation")),
        "executed_at": _now(),
    }
    ids = result_ids(raw) if ok else {}
    return {**summary, IDS: ids} if ids else summary


def failed_summary(error: Any) -> Dict[str, Any]:
    """The grant's ``executed_result`` for a resume that did not run: why, never a success. A
    reason this code wrote is kept; an exception is stored as a fixed sentence (its caller
    logs it), never its own text."""
    said = error[:ERROR_CHARS] if isinstance(error, str) else NOT_RUN
    return {"success": False, "error": said, "requires_confirmation": False, "executed_at": _now()}


def result_ids(raw: Dict[str, Any]) -> Dict[str, str]:
    """The ids, number and title a result names, from the result and the rows it carries:
    {"mission_id": "3f2…", "number": "#0992", "goal": "Plan the spring menu"}."""
    found: Dict[str, str] = {}
    rows = [("", raw), *((name, raw[name]) for name in ROWS if isinstance(raw.get(name), dict))]
    for prefix, row in rows:
        for key, value in _named_in(prefix, row):
            found.setdefault(key, value)
    return dict(list(found.items())[:MAX_IDS])


def said_in_the_chat(db: Any, grant: Any) -> Optional[Any]:
    """Tell the chat the ask came from what its click ran (one text line the next turn
    reads). Returns the saved message when posted, else None. Never raises: the click has
    already run, and its grant is committed."""
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    result = details.get("executed_result")
    chat_id = details.get("conversation_id")
    if not (isinstance(result, dict) and "success" in result and details.get("lane") == CHAT_LANE
            and _is_uuid(chat_id)):
        return None
    from services.chat_messenger import deliver_background_message

    caller = details.get("caller_context") if isinstance(details.get("caller_context"), dict) else {}
    return deliver_background_message(db, workspace_id=grant.workspace_id, text=click_line(grant, result),
                                      source={"origin": ORIGIN, "grant_id": grant.id}, chat_id=str(chat_id),
                                      clerk_user_id=caller.get("user_id"), link_type=LINK_TYPE, link_id=str(grant.id),
                                      author_agent_id=getattr(grant, "agent_id", None))  # PRD-289: the acting agent


def _room_outcome_post(db: Any, grant: Any, *, text: str, origin: str, link_type: str) -> Optional[Any]:
    """Post a fail-soft outcome line into ``grant``'s room as the acting agent, or None outside a room."""
    from services.chat_messenger import deliver_background_message
    from services.rooms.approvals import room_of

    room = room_of(db, grant)
    if room is None:
        return None
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    caller = details.get("caller_context") if isinstance(details.get("caller_context"), dict) else {}
    author_agent_id = getattr(grant, "asked_by_agent_id", None) or getattr(grant, "agent_id", None)
    return deliver_background_message(
        db,
        workspace_id=grant.workspace_id,
        text=text,
        source={"origin": origin, "grant_id": grant.id},
        chat_id=str(room.id),
        clerk_user_id=caller.get("user_id"),
        link_type=link_type,
        link_id=str(grant.id),
        author_agent_id=author_agent_id,
    )


def denied_in_the_chat(db: Any, grant: Any) -> Optional[Any]:
    """Mirror a room card's decline/dismiss into the room thread (fail-soft, under ``in_its_room``).
    Never echoes a question's private wording; only posts when the card belongs to a room."""
    from core.models.approval_grants import KIND_QUESTION

    is_question = getattr(grant, "kind", None) == KIND_QUESTION
    text = DISMISSED_LINE if is_question else DECLINED_LINE.format(act=_act(grant))
    return _room_outcome_post(
        db,
        grant,
        text=text,
        origin=ORIGIN_DENIED,
        link_type=QUESTION_LINK_TYPE if is_question else LINK_TYPE,
    )


def answered_in_the_room(db: Any, grant: Any, *, resumed: bool) -> Optional[Any]:
    """Mirror a room question's answer status into the room thread (fail-soft, under ``in_its_room``).
    Never echoes the asker's raw ``answer_text`` into the shared room thread."""
    text = ANSWERED_RESUMING if resumed else ANSWERED_RECORDED
    return _room_outcome_post(db, grant, text=text, origin=ORIGIN_ANSWERED, link_type=QUESTION_LINK_TYPE)


def click_line(grant: Any, result: Dict[str, Any]) -> str:
    """"Your click ran: approve a mission's plan 'Spring menu' (mission #0992) → mission_id 3f2…"."""
    act = _act(grant)
    if not result.get("success"):
        return NOT_DONE.format(act=act, error=result.get("error") or NO_REASON)
    return LINE.format(act=act, ids=said_ids(result) or NO_IDS)


def said_ids(result: Dict[str, Any]) -> str:
    """The ids a click's ``executed_result`` names, as a line says them: "mission_id 3f2…, number
    #0992". P256-FIX-N15-9 (F429): a ticket the line numbers is named by its number alone, never by
    its row id beside it (night 15 read "task_id 2603" as a third card number)."""
    ids = result.get(IDS) if isinstance(result.get(IDS), dict) else {}
    hidden = TICKET_ROW_IDS if ids.get(NUMBER_KEY) else ()
    return ", ".join(f"{key} {value}" for key, value in ids.items() if key not in hidden)


def _act(grant: Any) -> str:
    """What the card asked, from its question's first line ("Approve a mission's plan …:"),
    else the action's name."""
    asked = str(getattr(grant, "question_md", None) or "").strip()
    head = asked.splitlines()[0].rstrip(":.").strip() if asked else ""
    if not head:
        return str(getattr(grant, "tool_name", None) or "the call")
    return f"{head[:1].lower()}{head[1:]}"


def _named_in(prefix: str, row: Dict[str, Any]) -> Iterable[Tuple[str, str]]:
    """Each id, number and title ``row`` holds; a row's own ``id`` is "<row>_id"."""
    for key in (*ID_KEYS, NUMBER_KEY, *TITLE_KEYS):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, (str, int, UUID)) or value == "":
            continue
        named = f"{prefix}_{ROW_ID}" if prefix and key == ROW_ID else key
        yield named, str(value)[:TITLE_CHARS]


def _is_uuid(value: Any) -> bool:
    try:
        UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return False
    return True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = ["ANSWERED_RECORDED", "ANSWERED_RESUMING", "DECLINED_LINE", "DISMISSED_LINE", "answered_in_the_room",
           "click_line", "denied_in_the_chat", "executed_summary", "failed_summary", "result_ids", "said_ids",
           "said_in_the_chat"]
