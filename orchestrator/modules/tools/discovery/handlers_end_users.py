"""PRD-299 wave 4 (memory): the end-user actions' handlers (``actions_end_users``).

Each calls the function ``/api/memory/end-users`` calls (``services.end_user_memory``), so an action reads and
writes what the REST route does. Each is wrapped by ``end_user_callers.for_its_callers``: a server key's turn,
or a person's chat turn whose person holds the REST route's member permission, and never a room, an end
user's own turn, a widget or a lane with no person. Each checks its call's parameters first
(``end_user_params``) and answers a refusal in a sentence: the service's own, with the REST route named in it
replaced by the action that does the same (``ACTION_SAYS``), or for a store that failed or is off, the fixed
sentence ``GET /api/memory`` uses (``api.widget_memory._MESSAGES``), never the store's own text.

On every turn the actions read and delete as a key does: no fact an audience limits is read, and none is
deleted (an audience says which agents may read a fact, and an agent makes these calls for a person as a key
does for a product). What a key's turn reads, writes and records is the key module's to say
(``end_user_key_view``, ``end_user_key_writes``).
"""
from __future__ import annotations

from typing import Any, Dict

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.end_user_callers import BROWSE, CONSENT, DELETE, ERASE, RESUME, STORE, for_its_callers
from modules.tools.discovery.end_user_key_view import facts_answer, resume_as_read
from modules.tools.discovery.end_user_key_writes import key_store_refusal, the_keys_id, written_by
from modules.tools.discovery.end_user_params import (CONTENT, END_USER_ID, MEMORY_ID, METADATA, QUERY, TAGS,
                                                     browse_refusal, consent_refusal, end_user_id_refusal, limit_of,
                                                     memory_id_refusal, retention_of, store_refusal)
from services import end_user_memory as service
from services.end_user_memory import EndUserRefused

# The service's sentences that name a REST route, as an action says them.
ACTION_SAYS = {
    service.NO_CONSENT: ("Record this end user's consent first, with platform_record_end_user_consent. "
                         "Nothing was stored."),
    service.BEING_ERASED: ("This end user is being erased: call platform_erase_end_user again to finish, then "
                           "record their consent anew with platform_record_end_user_consent."),
    service.CONSENT_MUST_BE_TRUE: ("consent must be true: record it only when the product has the person's "
                                   "consent. To forget the person, use platform_erase_end_user."),
}
UNDER_A_HOLD = "Nothing was erased yet: a legal hold keeps this person's data. It is erased once the hold is lifted."
ERASE_UNFINISHED = ("The erase did not finish just now: their record and its erase mark are kept, and nothing new is "
                    "stored for them. Call platform_erase_end_user again to finish it.")
NOTHING_STORED_HERE = ("Nothing was stored: this turn stores no memory (a product's own chat turn, or a room). "
                       "Store the fact with a call of its own.")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def said_for(refused: EndUserRefused) -> str:
    """The sentence an action answers the service's refusal with (module docstring)."""
    from api.widget_memory import _MESSAGES

    if refused.kind == service.UNAVAILABLE:
        from api.widget_memory import MEMORY_UNAVAILABLE

        return _MESSAGES.get(refused.said, _MESSAGES[MEMORY_UNAVAILABLE])
    return ACTION_SAYS.get(refused.said, refused.said)


@for_its_callers(BROWSE)
async def browse_end_user_memories(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """One end user's own facts, newest first; with a query, theirs and the workspace's that match, scored."""
    refusal = browse_refusal(params)
    if refusal:
        return _failed(refusal)
    end_user_id, query, limit = params[END_USER_ID], params.get(QUERY), limit_of(params)
    try:
        if query is None:
            rows = await service.list_facts(db, workspace_id, end_user_id, limit, True)
        else:
            rows = await service.search_facts(db, workspace_id, end_user_id, query, limit, True)
    except EndUserRefused as refused:
        return _failed(said_for(refused))
    return facts_answer(end_user_id, rows, query, BROWSE)


@for_its_callers(RESUME)
async def resume_end_user(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Where one end user left off: their recent conversations, and the decisions, open loops and next steps."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return _failed(refusal)
    try:
        payload = await service.resume(db, workspace_id, params[END_USER_ID], True)
    except EndUserRefused as refused:
        return _failed(said_for(refused))
    return resume_as_read(payload, RESUME)


@for_its_callers(STORE)
async def store_end_user_memory(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """One fact in an end user's own memory, once their consent is on record; a key's is recorded as the key's."""
    from core.security.end_user_turn import stores_no_memory

    refusal = store_refusal(params) or key_store_refusal(params)
    if refusal:
        return _failed(refusal)
    if stores_no_memory():
        return _failed(NOTHING_STORED_HERE)
    try:
        stored = await service.store_fact(db, workspace_id, params[END_USER_ID], params[CONTENT],
                                          tags=params.get(TAGS), metadata=params.get(METADATA),
                                          written_by=written_by())
    except EndUserRefused as refused:
        return _failed(said_for(refused))
    return {"success": True, **stored}


@for_its_callers(CONSENT)
async def record_end_user_consent(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The product's consent and retention for one end user; a key's names the key."""
    refusal = consent_refusal(params)
    if refusal:
        return _failed(refusal)
    sent, days = retention_of(params)
    key_id = the_keys_id()  # read on the loop: the turn's key is a context variable
    try:
        recorded = await run_in_threadpool(lambda: service.record_consent(
            db, workspace_id, params[END_USER_ID], consent=True, retention_sent=sent, retention_days=days,
            api_key_id=key_id))
    except EndUserRefused as refused:
        return _failed(said_for(refused))
    at = recorded.get("consent_recorded_at")
    return {"success": True, **recorded, "consent_recorded_at": at.isoformat() if hasattr(at, "isoformat") else at}


@for_its_callers(DELETE)
async def delete_end_user_memory(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Deletes one fact from an end user's own memory, never one an audience limits or one private to anyone
    but them."""
    refusal = memory_id_refusal(params)
    if refusal:
        return _failed(refusal)
    try:
        deleted = await service.delete_fact(db, workspace_id, params[END_USER_ID], str(params[MEMORY_ID]), True)
    except EndUserRefused as refused:
        return _failed(said_for(refused))
    return {"success": True, **deleted}


@for_its_callers(ERASE)
async def erase_end_user(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Erases an end user: every fact in their memory, their conversations and sessions, then their consent
    record. One that stops part-way is finished by the next call."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return _failed(refusal)
    try:
        erased = await service.erase(db, workspace_id, params[END_USER_ID])
    except EndUserRefused as refused:
        return _failed(ERASE_UNFINISHED if refused.kind == service.UNAVAILABLE else said_for(refused))
    if erased.get("held"):
        return {"success": True, **erased, "message": UNDER_A_HOLD}
    return {"success": True, **erased}


__all__ = ["ACTION_SAYS", "ERASE_UNFINISHED", "NOTHING_STORED_HERE", "UNDER_A_HOLD", "browse_end_user_memories",
           "delete_end_user_memory", "erase_end_user", "record_end_user_consent", "resume_end_user", "said_for",
           "store_end_user_memory"]
