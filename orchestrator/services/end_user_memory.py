"""A product's end users and their memories: one service for ``/api/memory/end-users`` and the end-user actions.

An end user is ``(workspace, end_user_id)`` (PRD-274 §8-17): the id a product asserts, with their facts in
``mem:{ws}:end_user:{id}``, inside the workspace's tenant boundary. The REST routes (``api.end_user_memory``)
and the platform actions (``modules.tools.discovery.handlers_end_users``) both call the functions here, so a
key reads and writes the same thing on either surface.

A function that cannot do what it was asked raises ``EndUserRefused``: its ``kind`` says what kind of refusal it
is (``NOT_FOUND``, ``CONFLICT``, ``INVALID``, ``UNAVAILABLE``) and ``said`` the sentence, or for ``UNAVAILABLE``
the memory code (``api.widget_memory.MEMORY_OFF`` and its siblings), whose message never carries the store's own
text. The route answers each kind with its HTTP status; an action answers with a sentence.

- Reads leave out anything private to a person and, for a key, anything an audience limits (``readable``);
  an end user's resume keeps their own private facts (``not_limited_for``).
- A store needs a consent record first and is made as the end user's (``end_user_turn``): tagged with their
  subject, and taken back if their erase starts meanwhile. What a key stores names the key (``written_by``).
- A key deletes any of the end user's facts whoever wrote it, except one an audience limits or one private to
  anyone but them (``forgettable_fact``), and none outside their namespace.
- The erase marks the end user first, then erases them from a product's rooms (PRD-303 §5.7: their words,
  mentions and memberships), then deletes their namespace, their conversations' sessions, their conversations and
  their consent record. A step that fails keeps the record and its mark, so the next erase
  finishes it; nothing is reported erased until all of it is. An install with no durable memory stored none
  for them, so there the erase deletes the rest and reports no memory deleted (``_service_for_an_erase``).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from core.security.memory_audience import audience_of
from core.workspaces.legal_holds import AN_END_USER
from modules.memory.injection_filter import WRITTEN_BY_KEY, deletable_by, visible_to_viewer, without_server_keys
from services.audit_erasure import erase_ids, new_reference
from services.legal_holds import ask_again_later, keeps_subject

logger = logging.getLogger(__name__)

RETENTION_MAX_DAYS = 3650
NO_CONSENT = "Record this end user's consent first: PUT /api/memory/end-users/{end_user_id}."
NO_SUCH_END_USER = "No end user with that id in this workspace."
BEING_ERASED = "This end user is being erased: DELETE them again to finish, then record their consent anew."
NOT_THIS_KEYS = "No such memory of this end user that this caller may delete."
CONSENT_MUST_BE_TRUE = "consent must be true; to forget the person, DELETE them."

NOT_FOUND, CONFLICT, INVALID, UNAVAILABLE = "not_found", "conflict", "invalid", "unavailable"


class EndUserRefused(Exception):
    """What an end-user call could not do: ``kind`` (``NOT_FOUND``, ``CONFLICT``, ``INVALID``, ``UNAVAILABLE``)
    and ``said`` (the sentence, or for ``UNAVAILABLE`` the memory code)."""

    def __init__(self, kind: str, said: str) -> None:
        super().__init__(said)
        self.kind = kind
        self.said = said


def _workspace(workspace_id: Any) -> UUID:
    return workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))


def namespace(workspace_id: Any, end_user_id: str) -> str:
    """The end user's memory namespace, ``mem:{ws}:end_user:{id}``."""
    from modules.memory.unified_memory_service import MemoryNamespace

    return MemoryNamespace(str(workspace_id)).end_user(end_user_id)


def find(db: Any, workspace_id: Any, end_user_id: str) -> Any:
    """The end user's consent record in the workspace, or None."""
    from core.models.end_users import EndUser

    return (db.query(EndUser)
            .filter(EndUser.workspace_id == _workspace(workspace_id), EndUser.end_user_id == end_user_id).first())


def known(db: Any, workspace_id: Any, end_user_id: str) -> Any:
    """The end user's consent record; ``NOT_FOUND`` when the workspace has none for them."""
    row = find(db, workspace_id, end_user_id)
    if row is None:
        raise EndUserRefused(NOT_FOUND, NO_SUCH_END_USER)
    return row


def not_limited_for(rows: List[Dict[str, Any]], for_a_key: bool) -> List[Dict[str, Any]]:
    """For a key, nothing an audience limits (as ``readable``); private facts are left to the viewer rule,
    so an end user's own private facts stay in their resume."""
    return [m for m in rows if not (for_a_key and audience_of(m))]


def readable(rows: List[Dict[str, Any]], for_a_key: bool) -> List[Dict[str, Any]]:
    """Nothing private to a person; for a key, nothing an audience limits either."""
    return [m for m in rows if visible_to_viewer(m, None) and not (for_a_key and audience_of(m))]


def memory_service() -> Any:
    """The memory service; ``UNAVAILABLE`` with ``MEMORY_OFF`` when this install has no durable memory."""
    from api import widget_memory

    service = widget_memory._get_memory_service()
    if service is None:
        raise EndUserRefused(UNAVAILABLE, widget_memory.MEMORY_OFF)
    return service


def _unavailable(code_name: str) -> EndUserRefused:
    from api import widget_memory

    return EndUserRefused(UNAVAILABLE, getattr(widget_memory, code_name))


async def list_facts(db: Any, workspace_id: Any, end_user_id: str, limit: int, for_a_key: bool) -> List[Dict[str, Any]]:
    """The end user's own facts, as ``readable`` leaves them. Read through the store's own ``get_all``, which
    raises when the store cannot be read (``UNAVAILABLE``), where the service's wrapper would answer none."""
    await run_in_threadpool(known, db, workspace_id, end_user_id)
    service = memory_service()
    try:
        rows = await service._durable.get_all(user_id=namespace(workspace_id, end_user_id), limit=limit,
                                              workspace_id=str(workspace_id))
    except Exception as exc:
        logger.exception("[end_user_memory] list failed for workspace %s", workspace_id)
        raise _unavailable("MEMORY_UNAVAILABLE") from exc
    return readable(rows or [], for_a_key)


async def search_facts(db: Any, workspace_id: Any, end_user_id: str, query: str, limit: int,
                       for_a_key: bool) -> List[Dict[str, Any]]:
    """The end user's facts and the workspace's that match ``query``, never another end user's (§5.5)."""
    from modules.memory.unified_memory_service import MemoryNamespace

    await run_in_threadpool(known, db, workspace_id, end_user_id)
    service = memory_service()
    try:
        rows = await service._durable.search(  # the store's own search: the namespace and the workspace tier
            query=query, user_id=namespace(workspace_id, end_user_id), limit=limit, workspace_id=str(workspace_id),
            also_namespaces=(MemoryNamespace(str(workspace_id)).workspace(),))
    except Exception as exc:
        logger.exception("[end_user_memory] search failed for workspace %s", workspace_id)
        raise _unavailable("MEMORY_UNAVAILABLE") from exc
    return readable(rows or [], for_a_key)


async def resume(db: Any, workspace_id: Any, end_user_id: str, for_a_key: bool) -> Dict[str, Any]:
    """Where the end user left off (§5.7): their recent conversations with each one's checkpoint, and the
    decisions, open loops and next steps in their facts and the workspace's, never another end user's. The
    workspace's are read as ``readable`` reads them; for a key neither includes anything an audience limits.
    A store that cannot be read is ``UNAVAILABLE`` (``MEMORY_UNAVAILABLE``), as for a list or a search."""
    from modules.memory.resume_context import MemoryUnreadable, build_end_user_resume_payload

    row = await run_in_threadpool(known, db, workspace_id, end_user_id)
    if row.erasing_at is not None:
        raise EndUserRefused(CONFLICT, BEING_ERASED)
    try:
        payload = await build_end_user_resume_payload(db, workspace_id=str(workspace_id), end_user_id=end_user_id,
                                                      readable=lambda rows: readable(rows, for_a_key),
                                                      readable_theirs=lambda rows: not_limited_for(rows, for_a_key))
    except MemoryUnreadable as exc:  # logged where the read failed
        raise _unavailable("MEMORY_UNAVAILABLE") from exc
    return {"end_user_id": end_user_id, **payload}


def record_consent(db: Any, workspace_id: Any, end_user_id: str, *, consent: bool, retention_sent: bool,
                   retention_days: Optional[int], api_key_id: Optional[UUID]) -> Dict[str, Any]:
    """Records (or updates) the product's consent and retention for one end user. A new end user of a product's
    workspace recorded with no retention gets the product's default (PRD-274 W5e). An update changes their
    retention only when ``retention_sent`` (``retention_days`` None: kept until erased), so a consent refresh in
    the same shape keeps what they were told. ``api_key_id`` names the key that recorded it (None: unchanged)."""
    from core.models.end_users import EndUser

    if not consent:
        raise EndUserRefused(INVALID, CONSENT_MUST_BE_TRUE)
    row = find(db, workspace_id, end_user_id)
    new = row is None
    row = row or EndUser(workspace_id=_workspace(workspace_id), end_user_id=end_user_id)
    if row.erasing_at is not None:
        raise EndUserRefused(CONFLICT, BEING_ERASED)
    if retention_sent:  # what the caller sends applies, "until erased" included
        row.retention_days = retention_days
    elif new:  # only a new end user takes their product's default; a refresh leaves retention as it is
        from services.products import default_retention_of

        row.retention_days = default_retention_of(db, _workspace(workspace_id))
    row.api_key_id = api_key_id if api_key_id is not None else row.api_key_id
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"end_user_id": row.end_user_id, "retention_days": row.retention_days,
            "consent_recorded_at": row.consent_recorded_at}


def _stored_metadata(end_user_id: str, tags: Optional[List[str]], metadata: Optional[Dict[str, Any]],
                     written_by: Optional[str]) -> Dict[str, Any]:
    """The metadata a fact is stored with: the caller's, less the platform's own keys, naming the end user, its
    tags and the key that wrote it."""
    stored = {**without_server_keys(metadata), "end_user_id": end_user_id}
    if tags:
        stored["tags"] = list(tags)
    if written_by:
        stored[WRITTEN_BY_KEY] = written_by
    return stored


async def store_fact(db: Any, workspace_id: Any, end_user_id: str, content: str, *, tags: Optional[List[str]] = None,
                     metadata: Optional[Dict[str, Any]] = None, written_by: Optional[str] = None) -> Dict[str, Any]:
    """Stores one fact about the end user; their consent must be on record (``CONFLICT`` ``NO_CONSENT``), and
    the write is made as theirs (``end_user_turn``). ``written_by`` names the key that stored it."""
    from core.models.end_users import consent_record_id
    from core.security.end_user_turn import ERASED, EndUser, end_user_turn

    record_id = await run_in_threadpool(consent_record_id, db, _workspace(workspace_id), end_user_id)
    if record_id is None:
        raise EndUserRefused(CONFLICT, NO_CONSENT)
    stored_with = _stored_metadata(end_user_id, tags, metadata, written_by)
    service = memory_service()
    try:
        with end_user_turn(EndUser(str(workspace_id), end_user_id, record_id)):
            stored = await service.store_long_term_messages(
                user_id=namespace(workspace_id, end_user_id), messages=[{"role": "user", "content": content}],
                metadata=stored_with, workspace_id=str(workspace_id))
    except Exception as exc:
        logger.exception("[end_user_memory] store raised for workspace %s", workspace_id)
        raise _unavailable("MEMORY_STORE_FAILED") from exc
    stored = stored if isinstance(stored, dict) else {}
    if stored.get("skipped") == ERASED:  # their erase started between the check above and the write
        raise EndUserRefused(CONFLICT, BEING_ERASED)
    if not (stored.get("success") and stored.get("id")):
        logger.error("[end_user_memory] store refused for workspace %s: %s", workspace_id, stored.get("error"))
        raise _unavailable("MEMORY_OFF" if stored.get("skipped") else "MEMORY_STORE_FAILED")
    return {"id": str(stored["id"]), "end_user_id": end_user_id, "content": content}


def mark_erasing(db: Any, row: Any) -> None:
    """The end user's erase has started (``end_users.erasing_at``): their consent no longer counts, and a
    turn still running writes nothing more for them (``core.security.end_user_turn``). Kept on a failed
    erase, which the next one finishes."""
    from datetime import datetime, timezone

    if row.erasing_at is None:
        row.erasing_at = datetime.now(timezone.utc)
        db.commit()


def their_chats(db: Any, workspace_id: Any, end_user_id: str) -> Any:
    """The end user's conversations in the workspace (a query)."""
    from core.models.core import Chat

    return db.query(Chat).filter(Chat.workspace_id == _workspace(workspace_id), Chat.end_user_id == end_user_id)


def their_chat_ids(db: Any, workspace_id: Any, end_user_id: str) -> List[str]:
    """The ids of the end user's conversations in this workspace, for their sessions."""
    from core.models.core import Chat

    return [str(row.id) for row in their_chats(db, workspace_id, end_user_id).with_entities(Chat.id)]


def their_chat_count(db: Any, workspace_id: Any, end_user_id: str) -> int:
    """How many conversations the end user has in this workspace."""
    return int(their_chats(db, workspace_id, end_user_id).count())


def _erase_their_chats(db: Any, workspace_id: Any, end_user_id: str) -> int:
    """Deletes the end user's conversations in this workspace; their messages, votes and pinned
    documents go with them (each foreign key cascades). How many were deleted. A chat a turn opened
    after the erase mark is deleted by that turn itself (``api.chat_server_key``)."""
    return their_chats(db, workspace_id, end_user_id).delete(synchronize_session=False)


def _forget(db: Any, workspace_id: Any, end_user_id: str, row: Any, reference: str) -> int:
    """Deletes their conversations and their consent record, and what the audit log says about them, in one
    commit; how many conversations went."""
    erase_ids(db, workspace_id, end_user_id, str(row.id), reference=reference)
    deleted = _erase_their_chats(db, workspace_id, end_user_id)
    db.delete(row)
    db.commit()
    return deleted


def _waits(db: Any, workspace_id: Any, end_user_id: str, row: Any, reference: str) -> Optional[str]:
    """The reference of the erasure that waits, when a legal hold keeps them."""
    held = keeps_subject(db, workspace_id, end_user_id, str(row.id))
    waits_as = ask_again_later(db, AN_END_USER, workspace_id, [end_user_id, str(row.id)], reference=reference,
                               requested_by="end_user_erasure") if held else None
    db.commit()
    return waits_as


async def forget_their_sessions(service: Any, workspace_id: str, chat_ids: List[str]) -> bool:
    """Deletes the L1 sessions (Redis) of the end user's conversations, before the conversations go, so a
    failure leaves their ids for the next erase. False, logged, when Redis can't be reached: a client that
    can't be made while Redis is configured is a failure, since their sessions may be there. With no Redis
    configured, no session was ever stored."""
    from config import config

    if not chat_ids:
        return True
    redis_client = service._get_redis()
    if redis_client is None:
        if config.REDIS_URL:
            logger.error("[end_user_memory] Redis is configured but unavailable; sessions not cleared for workspace %s",
                         workspace_id)
            return False
        return True
    keys = [service.namespace(workspace_id).session(chat_id) for chat_id in chat_ids]
    try:
        await asyncio.to_thread(redis_client.get_redis().delete, *keys)
    except Exception:
        logger.exception("[end_user_memory] erased conversations' sessions not cleared for workspace %s", workspace_id)
        return False
    return True


def _service_for_an_erase() -> Tuple[Any, bool]:
    """The memory service an erase works through, and whether this install keeps durable memory. With none
    (no ``QDRANT_URL``) ``/api/memory`` has no service, and it is the memory service itself: it holds their
    conversations' sessions, and no memory was ever stored for them. ``UNAVAILABLE`` when no service can be
    built: a store may then hold their memories, so nothing is reported erased."""
    from api import widget_memory
    from modules.memory.unified_memory_service import get_unified_memory_service

    service = widget_memory._get_memory_service()
    if service is not None:
        return service, True
    try:
        service = get_unified_memory_service()
    except Exception as exc:
        logger.exception("[end_user_memory] no memory service could be built for an erase")
        raise _unavailable("MEMORY_UNAVAILABLE") from exc
    return service, bool(service.is_durable_configured)


async def _erase_their_memories(service: Any, workspace_id: Any, end_user_id: str) -> int:
    """Deletes every memory in the end user's namespace; how many. A delete that fails is ``UNAVAILABLE``."""
    try:
        return await service._durable.erase_namespace(namespace(workspace_id, end_user_id))
    except Exception as exc:
        logger.exception("[end_user_memory] erase failed for workspace %s", workspace_id)
        raise _unavailable("MEMORY_UNAVAILABLE") from exc


async def erase(db: Any, workspace_id: Any, end_user_id: str, reference: Optional[str] = None) -> Dict[str, Any]:
    """Erases the end user (GDPR): their words and memberships in a product's rooms (``rooms_left``,
    ``room_messages_erased``), every memory in their namespace, their conversations' sessions, their
    conversations, then their consent record. Any step that fails is ``UNAVAILABLE`` and keeps the record and
    its erase mark, so the next erase finishes it. On an install with no durable memory there is no memory of
    theirs to delete (``memories_deleted`` 0), and the rest is erased all the same. Under a legal hold nothing is
    erased but new data is refused, and it is done once the hold is lifted (``held``, PRD-313 US-303)."""
    row = await run_in_threadpool(known, db, workspace_id, end_user_id)
    await run_in_threadpool(mark_erasing, db, row)  # first: no new turn, store or write for them from here
    reference = reference or new_reference()
    if waits_as := await run_in_threadpool(_waits, db, workspace_id, end_user_id, row, reference):
        return {"end_user_id": end_user_id, "erased": False, "held": True, "reference": waits_as}
    rooms = await run_in_threadpool(_erase_from_product_rooms, db, row)
    service, keeps_memories = _service_for_an_erase()
    erased = await _erase_their_memories(service, workspace_id, end_user_id) if keeps_memories else 0
    chat_ids = await run_in_threadpool(their_chat_ids, db, workspace_id, end_user_id)
    if not await forget_their_sessions(service, str(workspace_id), chat_ids):
        raise _unavailable("MEMORY_UNAVAILABLE")  # their chats, record and mark stay for the next erase
    chats_deleted = await run_in_threadpool(_forget, db, workspace_id, end_user_id, row, reference)
    return {"end_user_id": end_user_id, "erased": True, "reference": reference, "memories_deleted": erased, "chats_deleted": chats_deleted,
            "rooms_left": rooms.rooms_left, "room_messages_erased": rooms.messages_erased}


def _erase_from_product_rooms(db: Any, row: Any) -> Any:
    """Their words, mentions and memberships in a product's rooms, and a room that held only theirs (PRD-303 §5.7,
    ``services.rooms.product_erasure``); committed. ``UNAVAILABLE`` when it could not be done (logged there, and
    rolled back whole): the record and its mark stay for the next erase, which runs it again."""
    from services.rooms.product_erasure import erase_end_user_from_product_rooms

    try:
        return erase_end_user_from_product_rooms(db, row.id)
    except Exception:  # noqa: BLE001 — logged; the erase answers that it must be run again
        logger.exception("[end_user_memory] end user record %s: their product rooms were not erased", row.id)
        raise _unavailable("MEMORY_UNAVAILABLE") from None


async def forgettable_fact(service: Any, end_user_id: str, their_namespace: str, memory_id: str) -> Optional[Dict]:
    """The end user's fact ``memory_id`` when a key may delete it: it is in their namespace, no audience limits
    it, and it is private to no one but them; None otherwise. Who wrote it does not count. The fact is read by
    its id, however many the end user has; a store that can't be read raises."""
    from core.security.end_user_turn import SUBJECT_PREFIX

    row = await service._durable.get_one(memory_id, their_namespace)
    if row is None or audience_of(row) or not deletable_by(row, f"{SUBJECT_PREFIX}{end_user_id}"):
        return None
    return row


async def delete_fact(db: Any, workspace_id: Any, end_user_id: str, memory_id: str, by_a_key: bool) -> Dict[str, Any]:
    """Deletes one of the end user's facts, from their namespace only: never another end user's or the
    workspace's. A member may delete any of them; a key any of them whoever wrote it, never one an audience
    limits or one private to anyone but the end user (``forgettable_fact``). An id that is no point id is no
    memory of anyone's: ``NOT_FOUND``, never sent to the store."""
    from modules.memory.durable_store import _is_point_id

    await run_in_threadpool(known, db, workspace_id, end_user_id)
    if not _is_point_id(memory_id):
        raise EndUserRefused(NOT_FOUND, NOT_THIS_KEYS)
    service = memory_service()
    their_namespace = namespace(workspace_id, end_user_id)
    try:
        if by_a_key and await forgettable_fact(service, end_user_id, their_namespace, memory_id) is None:
            raise EndUserRefused(NOT_FOUND, NOT_THIS_KEYS)
        deleted = await service._durable.delete([memory_id], user_id=their_namespace, workspace_id=str(workspace_id))
    except EndUserRefused:
        raise
    except Exception as exc:
        logger.exception("[end_user_memory] delete failed for workspace %s", workspace_id)
        raise _unavailable("MEMORY_UNAVAILABLE") from exc
    if not deleted:
        raise EndUserRefused(NOT_FOUND, NOT_THIS_KEYS)
    return {"end_user_id": end_user_id, "id": memory_id, "deleted": True}


__all__ = ["BEING_ERASED", "CONFLICT", "CONSENT_MUST_BE_TRUE", "EndUserRefused", "INVALID", "NOT_FOUND",
           "NOT_THIS_KEYS", "NO_CONSENT", "NO_SUCH_END_USER", "RETENTION_MAX_DAYS", "UNAVAILABLE", "delete_fact",
           "erase", "find", "forget_their_sessions", "forgettable_fact", "known", "list_facts", "mark_erasing",
           "memory_service", "namespace", "not_limited_for", "readable", "record_consent", "resume", "search_facts",
           "store_fact", "their_chat_count", "their_chat_ids", "their_chats"]
