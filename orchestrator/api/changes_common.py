"""PRD-316 §5: what the changes routes share: who may, the refusals, and one commit per write."""
from __future__ import annotations

import logging
from typing import Callable, Optional, TypeVar

from fastapi import HTTPException
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission
from services.changes.passkeys import site_of
from services.changes.records import FORBIDDEN, ChangeProblem

logger = logging.getLogger(__name__)

# The board's own rights: whoever can see a ticket sees its changes, and whoever can file one can ask for a change.
READS = require_workspace_permission("missions:read")
ASKS = require_workspace_permission("missions:create")
NO_PERSON = "Sign in as a person to do this."
Answer = TypeVar("Answer")


def site() -> str:
    """The web app's own address, which an approval key belongs to."""
    return site_of(config.FRONTEND_URL)


def person_of(db: Session, ctx: RequestContext) -> int:
    """The signed-in person's id. A key or a service has none, and cannot sign or hold an approval key."""
    pk = resolve_user_pk(db, ctx)
    if pk is None:
        raise HTTPException(status_code=FORBIDDEN, detail=NO_PERSON)
    return pk


def maybe_person(db: Session, ctx: RequestContext) -> Optional[int]:
    """The signed-in person's id, or None."""
    return resolve_user_pk(db, ctx)


def committed(db: Session, work: Callable[[], Answer]) -> Answer:
    """Run ``work`` and commit it once, its audit row included. A refusal changes nothing, and is answered as the
    sentence it carries."""
    try:
        answer = work()
        db.commit()
        return answer
    except ChangeProblem as problem:
        db.rollback()
        logger.info("[changes] refused (%s): %s", problem.status, problem.message)
        raise HTTPException(status_code=problem.status, detail=problem.message) from problem
