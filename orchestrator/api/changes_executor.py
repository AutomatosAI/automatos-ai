"""PRD-316 §11: the four routes the Executor calls, and nobody else.

Each takes only a server key that holds ``changes:execute``, which the Executor's module is given when it is
switched on. The key reaches its own workspace's changes and, of those, only the ones asked of the Executor it
names. It cannot ask for a change, sign one or approve anything.

``GET /work`` is a read on purpose: a module's key leaves an audit row for every write, and an Executor asks every
minute. ``POST /hello`` is sent only when what it allows has changed.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from api.changes_common import committed
from core.auth.dependencies import RequestContext
from core.auth.scopes import CHANGES_EXECUTE
from core.auth.server_key_gate import server_key_only
from core.database.database import get_db
from core.models.change_proposals import CODE_MAX, EXECUTOR_ID_MAX, HASH_MAX
from services.changes.canonical import MAX_BYTES
from services.changes.executor_calls import Caller, Report, take_draft, take_refusal, take_report, work_for
from services.changes.executors import take_hello
from services.changes.records import utc_now
from services.notification_events.change_waiting import announce

router = APIRouter(prefix="/api/v1/changes", tags=["changes"])
EXECUTOR = server_key_only(CHANGES_EXECUTE)
DETAIL_MAX = 500
GRANT_ID_MAX = 64


class _Body(BaseModel):
    """No field the contract does not name."""

    model_config = ConfigDict(extra="forbid")

    executor_id: str = Field(min_length=1, max_length=EXECUTOR_ID_MAX)


class RefusedPart(BaseModel):
    """Why the Executor would not draft it."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=CODE_MAX)
    detail: str = Field(min_length=1, max_length=DETAIL_MAX)


class DraftBody(_Body):
    """The exact change, or why there is none."""

    document: Optional[str] = Field(default=None, max_length=MAX_BYTES)
    refused: Optional[RefusedPart] = None

    @model_validator(mode="after")
    def _one_of_them(self) -> "DraftBody":
        if (self.document is None) == (self.refused is None):
            raise ValueError("send either document or refused")
        return self


class ReportBody(_Body):
    """One result."""

    grant_id: str = Field(min_length=1, max_length=GRANT_ID_MAX)
    status: str = Field(min_length=1, max_length=CODE_MAX)
    code: Optional[str] = Field(default=None, max_length=CODE_MAX)
    detail: Optional[str] = Field(default=None, max_length=DETAIL_MAX)
    at: int = Field(ge=0)


def _caller(ctx: RequestContext, executor_id: str) -> Caller:
    return Caller(workspace_id=ctx.workspace_id, executor_id=executor_id, api_key_id=ctx.api_key_id)


@router.get("/work")
def work(executor_id: str, hello: str = "", ctx: RequestContext = Depends(EXECUTOR),
         db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What this Executor has to draft, and what has been signed for it."""
    caller, digest = _caller(ctx, executor_id[:EXECUTOR_ID_MAX]), hello[:HASH_MAX]
    return committed(db, lambda: work_for(db, caller, digest, now=utc_now()))


@router.post("/hello")
def say_hello(body: Dict[str, Any], ctx: RequestContext = Depends(EXECUTOR), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Keep what this Executor says it allows. It widens nothing: the Executor checks every change itself."""
    digest = committed(db, lambda: take_hello(db, ctx.workspace_id, body, api_key_id=ctx.api_key_id, now=utc_now()))
    return {"hello": digest}


@router.post("/{change_id}/draft")
def draft(change_id: str, body: DraftBody, ctx: RequestContext = Depends(EXECUTOR),
          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The exact change, or why it can't be made."""
    caller, now = _caller(ctx, body.executor_id), utc_now()
    if body.refused is not None:
        refused = body.refused.model_dump()
        return {"state": committed(db, lambda: take_refusal(db, caller, change_id, refused, now=now)).state}
    change, new = committed(db, lambda: take_draft(db, caller, change_id, body.document, now=now))
    if new:
        announce(change)
    return {"state": change.state}


@router.post("/{change_id}/report")
def report(change_id: str, body: ReportBody, ctx: RequestContext = Depends(EXECUTOR),
           db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What the Executor did with an approved change."""
    result = Report(**body.model_dump(exclude={"executor_id"}))
    change = committed(db, lambda: take_report(db, _caller(ctx, body.executor_id), change_id, result, now=utc_now()))
    return {"state": change.state}
