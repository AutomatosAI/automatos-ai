"""PRD-316 §5: changes on a ticket, for people: ask for one, read it, sign it or decline it.

``GET /options`` says what can be asked for: each Executor's templates and their limits. ``POST ""`` asks.
``GET ""`` lists a ticket's changes and ``GET /{id}`` answers one with the exact change and what this person needs
to sign it. ``POST /{id}/sign`` is the only route in Automatos that approves a change, and it takes a passkey's
signature, not a click: ``core.services.approval_grants.approval_values`` refuses every other way. ``POST
/{id}/decline`` says no, or takes back a yes; one the Executor has already collected may come too late.

Reading one can settle it (an approval that ran out, say), so the reads commit too. Plain ``def`` routes: FastAPI
runs them off the event loop. The Executor's own routes are in ``api/changes_executor.py``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr
from sqlalchemy.orm import Session

from api.changes_common import ASKS, READS, committed, maybe_person, person_of, site
from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import may_answer_workspace_approvals, require_workspace_answerer
from core.database.database import get_db
from core.models.change_proposals import ChangeProposal
from services.board_consent import actor_ref
from services.changes.approvals import subject_of
from services.changes.asking import OPTION, Ask, Asker, ask_for_change
from services.changes.documents import MAX_PARAMS, MAX_PATHS, MAX_TEXT, MAX_WINDOW_SECONDS
from services.changes.executors import active_executors, executor_named
from services.changes.passkeys import MAX_PART_CHARS
from services.changes.people import person_name
from services.changes.records import change_in, changes_on, utc_now
from services.changes.signing import Signer, decline, sign
from services.changes.views import option_view, signing_part, summary_of

router = APIRouter(prefix="/api/v1/changes", tags=["changes"])
MAX_PAYLOAD_CHARS = 4_096


class AskBody(BaseModel):
    """A change to ask for: a template of the Executor's, and its values."""

    model_config = ConfigDict(extra="forbid")

    task_id: int
    template: str = Field(min_length=1, max_length=MAX_TEXT)
    params: Dict[str, Union[StrictInt, StrictStr]] = Field(default_factory=dict, max_length=MAX_PARAMS)
    resource: str = Field(min_length=1, max_length=MAX_TEXT)
    paths: List[str] = Field(min_length=1, max_length=MAX_PATHS)
    pass_if: str = Field(min_length=1, max_length=MAX_TEXT)
    window_seconds: int = Field(ge=1, le=MAX_WINDOW_SECONDS)
    blast_radius: str = Field(min_length=1, max_length=MAX_TEXT)
    option: str = Field(default=OPTION, min_length=1, max_length=MAX_TEXT)
    executor_id: Optional[str] = Field(default=None, max_length=256)


class SignBody(BaseModel):
    """The approval's exact text, and what the passkey made over it."""

    model_config = ConfigDict(extra="forbid")

    keyid: str = Field(min_length=1, max_length=64)
    payload: str = Field(min_length=1, max_length=MAX_PAYLOAD_CHARS)
    sig: str = Field(max_length=MAX_PART_CHARS)
    authenticator_data: str = Field(max_length=MAX_PART_CHARS)
    client_data_json: str = Field(max_length=MAX_PART_CHARS)


def _summary(db: Session, change: ChangeProposal) -> Dict[str, Any]:
    return summary_of(db, change, executor_named(db, change.workspace_id, change.executor_id), utc_now())


@router.get("/options")
def change_options(ctx: RequestContext = Depends(READS), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What can be asked for here: each connected Executor, and its templates with their limits."""
    now = utc_now()
    return {"executors": [option_view(e, now) for e in active_executors(db, ctx.workspace_id, now=now)]}


@router.post("", status_code=201)
def ask(body: AskBody, ctx: RequestContext = Depends(ASKS), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Ask for a change on a ticket. The Executor writes it; nothing is applied until somebody signs it."""
    asker = Asker(user_pk=person_of(db, ctx))
    wanted = Ask(**body.model_dump())
    change = committed(db, lambda: ask_for_change(db, ctx.workspace_id, wanted, asker, now=utc_now()))
    return {"change": _summary(db, change)}


@router.get("")
def list_changes(task_id: int, ctx: RequestContext = Depends(READS), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """A ticket's changes, newest first."""
    changes = committed(db, lambda: changes_on(db, ctx.workspace_id, task_id, now=utc_now()))
    return {"changes": [_summary(db, change) for change in changes]}


@router.get("/{change_id}")
def get_change(change_id: str, ctx: RequestContext = Depends(READS), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """One change: the exact document, and what this person needs to sign it."""
    now = utc_now()
    change = committed(db, lambda: change_in(db, ctx.workspace_id, change_id, now=now))
    executor = executor_named(db, ctx.workspace_id, change.executor_id)
    signing = signing_part(db, change, executor, user_pk=maybe_person(db, ctx),
                           may_decide=may_answer_workspace_approvals(db, ctx), site=site(), now=now)
    return {"change": {**summary_of(db, change, executor, now), "document": change.document, "signing": signing}}


@router.post("/{change_id}/sign")
def sign_change(change_id: str, body: SignBody, ctx: RequestContext = Depends(require_workspace_answerer),
                db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Approve this exact change with a passkey's signature."""
    person = person_of(db, ctx)
    signer = Signer(user_pk=person, name=person_name(db, person), site=site())
    parts = body.model_dump(include={"sig", "authenticator_data", "client_data_json"})
    change = committed(db, lambda: sign(db, ctx.workspace_id, change_id, signer, keyid=body.keyid, payload=body.payload,
                                        parts=parts, now=utc_now()))
    return {"change": _summary(db, change)}


@router.post("/{change_id}/decline")
def decline_change(change_id: str, ctx: RequestContext = Depends(require_workspace_answerer),
                   db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Say no to this change, or take back an approval. ``collected`` in the answer says it may be too late."""
    person = maybe_person(db, ctx)
    by = subject_of(person) if person is not None else actor_ref(ctx)
    change = committed(db, lambda: decline(db, ctx.workspace_id, change_id, by=by, user_pk=person, now=utc_now()))
    return {"change": _summary(db, change)}
