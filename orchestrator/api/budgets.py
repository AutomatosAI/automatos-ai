"""PRD-307 Wave 1: Settings → Limits, a workspace's spending limit.

* ``GET /api/workspaces/current/budget``: the limits and whether they stop work, this UTC day's and month's spend
  with the share of each limit used and when it resets, the calls no price is known for, and the latest notices.
  Any member (``members:read``).
* ``PUT /api/workspaces/current/budget``: replaces the limits; both null means no limit. Owners and admins
  (``workspace:manage``) with a fresh sign-in (``require_step_up``), and never a server key or an agent: a key holds
  no workspace role. One audit record per change. Counts what the period has cost already.

Both are scoped to the caller's workspace and are plain ``def`` routes. The logic is ``services.budgets.settings``.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.server_key_gate import is_server_key
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.budgets.settings import LimitChange, save, view

router = APIRouter(prefix="/api/workspaces/current/budget", tags=["workspaces"])

READ_PERMISSION = "members:read"
MANAGE_PERMISSION = "workspace:manage"
MAX_LIMIT_USD = Decimal("1000000")
LIMIT_DECIMALS = 2
MAX_THRESHOLDS = 10
SERVER_KEY_REFUSED = "A server key can't change the spending limit. An owner or admin can, in Settings → Limits."

LimitUsd = Annotated[Decimal, Field(gt=0, le=MAX_LIMIT_USD, decimal_places=LIMIT_DECIMALS, allow_inf_nan=False)]
Threshold = Annotated[int, Field(ge=1, le=99)]


def _refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> None:
    """403 with a sentence for a server key, before the workspace permission is asked."""
    if is_server_key(ctx):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVER_KEY_REFUSED)


STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)


class BudgetChange(BaseModel):
    """The limits as they are to be. Both must be named, so a body that forgets one never lifts it."""

    model_config = ConfigDict(extra="forbid")

    daily_limit_usd: Optional[LimitUsd] = Field(...)
    monthly_limit_usd: Optional[LimitUsd] = Field(...)
    hard_stop: StrictBool = Field(..., description="true stops work at the limit; false only warns")
    fail_closed_on_error: Optional[StrictBool] = Field(None, description="Stop work when the limit cannot be read")
    alert_thresholds: Optional[List[Threshold]] = Field(None, max_length=MAX_THRESHOLDS)

    @field_validator("alert_thresholds")
    @classmethod
    def _once_each(cls, value: Optional[List[int]]) -> Optional[List[int]]:
        return None if value is None else sorted(set(value))

    def change(self) -> LimitChange:
        shares = None if self.alert_thresholds is None else tuple(self.alert_thresholds)
        return LimitChange(self.daily_limit_usd, self.monthly_limit_usd, self.hard_stop, self.fail_closed_on_error,
                           shares)


@router.get("", dependencies=[Depends(require_workspace_permission(READ_PERMISSION))])
def get_workspace_budget(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The workspace's limits and what it has spent against them."""
    return view(db, ctx.workspace_id)


@router.put("", dependencies=[Depends(_refuse_server_key), Depends(require_workspace_permission(MANAGE_PERMISSION)),
                              Depends(STEP_UP)])
def put_workspace_budget(
    body: BudgetChange,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Save the workspace's limits, and answer them as GET does."""
    return save(db, ctx.workspace_id, body.change(), resolve_user_pk(db, ctx))
