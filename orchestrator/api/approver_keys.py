"""PRD-316 §4.2: a person's own approval keys.

``GET`` lists them, with the Executors that know each one. ``POST`` adds a passkey the person has just made, and
``DELETE /{id}`` stops one working here; both need a sign-in from the last few minutes, so a page left open cannot
do either. Every route acts on the caller's own keys and no one else's, whatever their role.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from api.changes_common import committed, person_of, site
from config import config
from core.auth.dependencies import RequestContext
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.change_proposals import KEY_NAME_MAX
from services.changes.executors import active_executors
from services.changes.keys import NewKey, add_key, keys_of, remove_key
from services.changes.passkeys import MAX_PART_CHARS
from services.changes.records import utc_now
from services.changes.views import key_view

router = APIRouter(prefix="/api/v1/approver-keys", tags=["changes"])
MEMBER = require_workspace_permission("members:read")
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
MAX_CREDENTIAL_CHARS = 1_400


class NewKeyBody(BaseModel):
    """A new passkey, and the signature that proves the person holds it."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=KEY_NAME_MAX)
    public_key: str = Field(max_length=MAX_PART_CHARS)
    credential_id: str = Field(min_length=1, max_length=MAX_CREDENTIAL_CHARS)
    issued_at: int = Field(ge=0)
    sig: str = Field(max_length=MAX_PART_CHARS)
    authenticator_data: str = Field(max_length=MAX_PART_CHARS)
    client_data_json: str = Field(max_length=MAX_PART_CHARS)


@router.get("")
def list_keys(ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The caller's own keys, and what the browser needs to make another."""
    person, now = person_of(db, ctx), utc_now()
    executors = active_executors(db, ctx.workspace_id, now=now)
    return {"keys": [key_view(key, executors, person) for key in keys_of(db, ctx.workspace_id, person)],
            "executors": [e.executor_id for e in executors], "site": site(), "now": int(now.timestamp()),
            "workspace": str(ctx.workspace_id), "subject": f"user:{person}"}


@router.post("", status_code=201, dependencies=[Depends(STEP_UP)])
def add(body: NewKeyBody, ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Add one of the caller's own passkeys. It approves nothing until the customer's Executor is told about it."""
    person, now = person_of(db, ctx), utc_now()
    new = NewKey(name=body.name, public_key=body.public_key, credential_id=body.credential_id, issued_at=body.issued_at,
                 parts=body.model_dump(include={"sig", "authenticator_data", "client_data_json"}))
    key = committed(db, lambda: add_key(db, ctx.workspace_id, person, new, site=site(), now=now))
    return {"key": key_view(key, active_executors(db, ctx.workspace_id, now=now), person)}


@router.delete("/{key_id}", dependencies=[Depends(STEP_UP)])
def remove(key_id: str, ctx: RequestContext = Depends(MEMBER), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Stop one of the caller's own keys working here, at once."""
    person = person_of(db, ctx)
    key = committed(db, lambda: remove_key(db, ctx.workspace_id, person, key_id, now=utc_now()))
    return {"removed": key.keyid}
