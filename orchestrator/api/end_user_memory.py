"""A product's end users and their memories: ``/api/memory/end-users`` (PRD-274 Wave 3, §5.5).

An end user is ``(workspace, end_user_id)`` (§8-17): the id a product's server key asserts, with
their facts in ``mem:{ws}:end_user:{id}``, inside the workspace's tenant boundary. The product is
responsible for consent (§8-6) and records it here before anything is stored for the person.

| Route | Member | Server key |
| --- | --- | --- |
| ``PUT /{end_user_id}``: record consent and retention | ``knowledge:create`` | ``memory:write`` |
| ``POST /{end_user_id}/memories``: store a fact | ``knowledge:create`` | ``memory:write`` |
| ``GET /{end_user_id}/memories``: list | ``knowledge:read`` | ``memory:read`` |
| ``GET /{end_user_id}/memories/search``: their facts and the workspace's | ``knowledge:read`` | ``memory:read`` |
| ``GET /{end_user_id}/resume``: where they left off (§5.7) | ``knowledge:read`` | ``memory:read`` |
| ``DELETE /{end_user_id}``: erase them (GDPR) | ``knowledge:delete`` | ``memory:write`` |
| ``DELETE /{end_user_id}/memories/{id}``: one fact (a key: whoever wrote it) | ``knowledge:delete`` | ``memory:write`` |

What each route does is in ``services.end_user_memory``, which the end-user platform actions call too
(PRD-299): a route reads its request, calls the service and answers each of the service's refusals with
its HTTP status (``_as_http``). Reads leave out anything private to a person and, for a key, anything an
audience limits (as ``GET /api/memory`` does). A store needs a consent record first. What a key stores
names the key (``written_by``). A key deletes any of the end user's facts whoever wrote it, except one an
audience limits or one private to anyone but them, and none outside their namespace. The erase deletes
everything the end user left: their namespace, their conversations and those conversations' sessions,
then their consent record.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.widget_memory import MemoryCreate, _item, _unavailable
from core.auth.dependencies import RequestContext
from core.auth.scopes import MEMORY_READ, MEMORY_WRITE
from core.auth.server_key_gate import is_server_key, require_workspace_permission_or_server_key
from core.database.database import get_db
from core.models.end_users import END_USER_ID_PATTERN
from core.workspaces.audit_route import records
from services import end_user_memory as service
from services.end_user_memory import (
    BEING_ERASED, NO_CONSENT, NO_SUCH_END_USER, NOT_THIS_KEYS, RETENTION_MAX_DAYS, EndUserRefused,
)

router = APIRouter(prefix="/api/memory/end-users", tags=["End-user memory"])

END_USER_ID = Path(..., pattern=END_USER_ID_PATTERN,
                   description="The product's own id for the person (letters, digits and . _ : @ -)")
UNPROCESSABLE = 422  # a request the route reads but refuses (consent false)
_STATUS = {service.NOT_FOUND: status.HTTP_404_NOT_FOUND, service.CONFLICT: status.HTTP_409_CONFLICT,
           service.INVALID: UNPROCESSABLE}


class EndUserConsent(BaseModel):
    """The product's consent record for one end user."""

    consent: bool = Field(..., description="True: the product has the person's consent to remember them")
    retention_days: Optional[int] = Field(None, ge=1, le=RETENTION_MAX_DAYS,
                                          description="Days their memories are kept; null: until erased. Left "
                                                      "out: unchanged for an end user who exists; for a new end "
                                                      "user of a product's workspace, the product's default")


def _as_http(refused: EndUserRefused) -> HTTPException:
    """The service's refusal as the route answers it: a 503 with the memory code and its plain message, or
    the status of its kind with its sentence."""
    if refused.kind == service.UNAVAILABLE:
        return _unavailable(refused.said)
    return HTTPException(status_code=_STATUS[refused.kind], detail=refused.said)


@router.put("/{end_user_id}")
def record_consent(body: EndUserConsent, end_user_id: str = END_USER_ID,
                   ctx: RequestContext = Depends(require_workspace_permission_or_server_key("knowledge:create",
                                                                                            MEMORY_WRITE)),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Records (or updates) the product's consent and retention for one end user. A new end user of a product's
    workspace recorded with no ``retention_days`` gets the product's default (PRD-274 W5e, decision 28). An
    update changes their retention only when it sends ``retention_days`` (an explicit ``null``: kept until
    erased), so a consent refresh in the same shape keeps what they were told."""
    try:
        return service.record_consent(db, ctx.workspace_id, end_user_id, consent=body.consent,
                                      retention_sent="retention_days" in body.model_fields_set,
                                      retention_days=body.retention_days,
                                      api_key_id=ctx.api_key_id if is_server_key(ctx) else None)
    except EndUserRefused as refused:
        raise _as_http(refused) from None


@router.post("/{end_user_id}/memories", status_code=201)
@records("end_user:memory_added", "end_user")
async def store_end_user_memory(body: MemoryCreate, end_user_id: str = END_USER_ID,
                                ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                                    "knowledge:create", MEMORY_WRITE)),
                                db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Stores one fact about the end user; their consent must be on record, and the write is made as
    theirs (``end_user_turn``): tagged with their subject, and taken back if their erase starts meanwhile."""
    try:
        return await service.store_fact(db, ctx.workspace_id, end_user_id, body.content, tags=body.tags,
                                        metadata=body.metadata,
                                        written_by=ctx.user.id if is_server_key(ctx) else None)
    except EndUserRefused as refused:
        raise _as_http(refused) from None


@router.get("/{end_user_id}/memories")
async def list_end_user_memories(end_user_id: str = END_USER_ID, limit: int = Query(50, ge=1, le=200),
                                 ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                                     "knowledge:read", MEMORY_READ)),
                                 db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The end user's own facts."""
    try:
        rows = await service.list_facts(db, ctx.workspace_id, end_user_id, limit, is_server_key(ctx))
    except EndUserRefused as refused:
        raise _as_http(refused) from None
    items = [_item(m, str(ctx.workspace_id)) for m in rows]
    return {"end_user_id": end_user_id, "memories": items, "total": len(items)}


@router.get("/{end_user_id}/memories/search")
async def search_end_user_memories(q: str = Query(..., min_length=1), end_user_id: str = END_USER_ID,
                                   limit: int = Query(20, ge=1, le=100),
                                   ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                                       "knowledge:read", MEMORY_READ)),
                                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The end user's facts and the workspace's, never another end user's (§5.5)."""
    try:
        rows = await service.search_facts(db, ctx.workspace_id, end_user_id, q, limit, is_server_key(ctx))
    except EndUserRefused as refused:
        raise _as_http(refused) from None
    items = [_item(m, str(ctx.workspace_id), with_score=True) for m in rows]
    return {"end_user_id": end_user_id, "query": q, "results": items, "total": len(items)}


@router.get("/{end_user_id}/resume")
async def resume_end_user(end_user_id: str = END_USER_ID,
                          ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                              "knowledge:read", MEMORY_READ)),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Where the end user left off (§5.7, "where were we"): their recent conversations with each one's
    checkpoint, and the decisions, open loops and next steps in their facts and the workspace's, never
    another end user's. For a key, neither theirs nor the workspace's includes anything an audience limits."""
    try:
        return await service.resume(db, ctx.workspace_id, end_user_id, is_server_key(ctx))
    except EndUserRefused as refused:
        raise _as_http(refused) from None


@router.delete("/{end_user_id}")
@records("end_user:erased", "end_user", attempts=True)
async def erase_end_user(end_user_id: str = END_USER_ID,
                         ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                             "knowledge:delete", MEMORY_WRITE)),
                         db: Session = Depends(get_db),
                         response: Response = None,  # type: ignore[assignment]
                         ) -> Dict[str, Any]:
    """Erases the end user (GDPR): every memory in their namespace, their conversations' sessions, their
    conversations, then their consent record. Any step that fails is a 503 that keeps the record and its
    erase mark, so the next erase finishes it; nothing is reported erased until all of it is. An install
    with no durable memory stored none for them: the rest is erased and ``memories_deleted`` is 0. A 202 with
    ``held`` when a legal hold keeps them: it is done once the hold is lifted."""
    try:
        erased = await service.erase(db, ctx.workspace_id, end_user_id)
    except EndUserRefused as refused:
        raise _as_http(refused) from None
    if erased.get("held") and response is not None:
        response.status_code = 202
    return erased


@router.delete("/{end_user_id}/memories/{memory_id}")
@records("end_user:memory_deleted", "end_user")
async def delete_end_user_memory(memory_id: str, end_user_id: str = END_USER_ID,
                                 ctx: RequestContext = Depends(require_workspace_permission_or_server_key(
                                     "knowledge:delete", MEMORY_WRITE)),
                                 db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Deletes one of the end user's facts, from their namespace only: never another end user's or the
    workspace's. A member may delete any of them. A key may delete any of them whoever wrote it (the key
    itself, another key, a member, or the platform distilling the end user's own conversation), so a
    product can forget what it shows the person; never one an audience limits or one private to anyone
    but the end user. An id that is no point id is no memory of anyone's: a 404, never sent to the store."""
    try:
        return await service.delete_fact(db, ctx.workspace_id, end_user_id, memory_id, is_server_key(ctx))
    except EndUserRefused as refused:
        raise _as_http(refused) from None


__all__ = ["BEING_ERASED", "END_USER_ID", "EndUserConsent", "MemoryCreate", "NOT_THIS_KEYS", "NO_CONSENT",
           "NO_SUCH_END_USER", "RETENTION_MAX_DAYS", "erase_end_user", "delete_end_user_memory",
           "list_end_user_memories", "record_consent", "resume_end_user", "router", "search_end_user_memories",
           "store_end_user_memory"]
