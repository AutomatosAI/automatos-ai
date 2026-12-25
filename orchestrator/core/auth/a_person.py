"""PRD-320 rule 1: a request that has to come from a person. A server key, an agent or a local caller with no sign-in is refused."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import Depends, HTTPException, status

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.database.database import get_db

ONLY_A_PERSON = "Only a person can do this. Sign in, or pair this browser in Settings, and try again."


def the_person(db: Any, ctx: RequestContext) -> Optional[int]:
    """The ``users.id`` of the person who made this request, or None when no person did."""
    from services.done_needs_an_artifact import a_persons_request

    return resolve_user_pk(db, ctx) if a_persons_request(ctx) else None


def require_a_person(ctx: RequestContext = Depends(get_request_context_hybrid), db: Any = Depends(get_db)) -> int:
    person = the_person(db, ctx)
    if person is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ONLY_A_PERSON)
    return int(person)


__all__ = ["ONLY_A_PERSON", "require_a_person", "the_person"]
