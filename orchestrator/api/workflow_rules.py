"""PRD-320 US-304: standing rules. An admin says yes ahead to one kind of change, until a day."""
from __future__ import annotations

from typing import Any, Dict, List
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import AwareDatetime, BaseModel, Field
from sqlalchemy.orm import Session

from api.workflow_errors import said_plainly
from core.auth.a_person import require_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.workflow_engine import standing

router = APIRouter(prefix="/api/workflow-rules", tags=["workflows"])

READ, MANAGE = (Depends(require_workspace_permission(what)) for what in ("playbooks:read", standing.PERMISSION))
MAX_REASON, MAX_NAME, MAX_CHECK = 500, 63, 200


class NewRule(BaseModel):
    name: str = Field(..., max_length=MAX_NAME)
    check: str = Field(..., max_length=MAX_CHECK)
    only_for: Dict[str, List[Any]] = Field(..., description="For each input that matters, the values that the rule covers")
    reason: str = Field(..., min_length=1, max_length=MAX_REASON)
    ends_at: AwareDatetime


@router.get("", dependencies=[READ])
def list_rules(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """The rules that are on and those that were, the changes that a rule can cover, and whether the reader may turn one on."""
    return {"rules": standing.listed(db, ctx.workspace_id), "may": standing.may_manage(db, ctx.workspace_id, the_person(db, ctx)), "checks": standing.can_be_covered(db, ctx.workspace_id)}


@router.post("", status_code=201, dependencies=[MANAGE])
def turn_a_rule_on(
    body: NewRule, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    with said_plainly():
        made = standing.turn_on(db, ctx.workspace_id, **body.model_dump(), by=person)
        db.commit()
    return {"id": str(made.id), "name": made.name}


@router.post("/{rule_id}/turn-off", dependencies=[MANAGE])
def turn_a_rule_off(
    rule_id: UUID, person: int = Depends(require_a_person), ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Every run that has not made its change yet stops counting on it at once."""
    with said_plainly():
        standing.turn_off(db, ctx.workspace_id, rule_id, by=person)
        db.commit()
    return {"id": str(rule_id)}
