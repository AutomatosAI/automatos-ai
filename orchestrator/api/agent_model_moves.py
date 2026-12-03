"""Agents that cannot run, and moving agents to a model that runs (PRD-287 §4.7, US-403, US-405; R6, R15).

- ``GET  /api/models/agents/cannot-run``: each agent of the caller's workspace that cannot run, with its
  model, the reason (code and sentence) and the fix; and, beside it, each agent that runs through a fallback,
  with which provider serves it and why (R6). Worked out, not stored (``services.agents_cannot_run``). Any
  member who may read agents.
- ``POST /api/models/agents/move``: move the agents named, one by one through the ordinary checked save: to
  the workspace's default (``to: "default"``, "Move them too" after a key) or to each one's fix (``to:
  "fix"``, the one press of the read). An agent the save refuses is left and named with its reason. Who may
  change an agent's model may call it (``agents:update``); Auto's fix needs ``workspace:manage`` too, as
  Auto's own save does. Only the caller's workspace's agents: any other id is answered "not found".

Two path segments under ``/api/models/agents/``, so ``GET /api/models/{model_id}`` (mounted first) never
takes them. Plain ``def`` routes: the database work runs in the threadpool.
"""
from __future__ import annotations

import logging
from typing import Any, List, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from api.model_moves_out import (
    AgentByFallbackOut,
    AgentCannotRunOut,
    AgentModelOut,
    by_fallback_out,
    cannot_run_out,
    moved_out,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from services import agent_model_fix
from services.agent_model_moves import TO_DEFAULT, TO_FIX, move_agents
from services.agents_cannot_run import judge_agents

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models/agents", tags=["models"])

READ = [Depends(require_workspace_permission("agents:read"))]
MOVE = [Depends(require_workspace_permission("agents:update"))]
AUTO_PERMISSION = "workspace:manage"   # what Auto's own save needs (PUT /api/workspaces/current/orchestrator)
AGENTS_LISTED_MAX = 100                # the most agents each list of the read names; ``total`` counts all
AGENTS_PER_MOVE = 100                  # the most agents one move names
NO_WORKSPACE = "Workspace context required"


class CannotRunOut(BaseModel):
    agents: List[AgentCannotRunOut]
    total: int
    more: int                          # how many were not listed (at most ``listed_max`` are)
    listed_max: int = AGENTS_LISTED_MAX
    running_by_fallback: List[AgentByFallbackOut]
    limited: bool                      # the owner's limit is on


class MoveIn(BaseModel):
    """The agents to move, and where: the workspace's default, or each one's fix."""

    model_config = ConfigDict(extra="forbid")

    agent_ids: List[int] = Field(..., min_length=1, max_length=AGENTS_PER_MOVE)
    to: Literal["default", "fix"] = TO_DEFAULT


class NotMovedOut(BaseModel):
    agent_id: int
    name: str | None = None            # None: no agent of this id in the caller's workspace
    reason: str


class MoveOut(BaseModel):
    moved: List[AgentModelOut]
    not_moved: List[NotMovedOut]


def _workspace(ctx: RequestContext) -> Any:
    if not getattr(ctx, "workspace_id", None):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=NO_WORKSPACE)
    return ctx.workspace_id


@router.get("/cannot-run", response_model=CannotRunOut, dependencies=READ)
def agents_that_cannot_run(ctx: RequestContext = Depends(get_request_context_hybrid),
                           db: Session = Depends(get_db)) -> CannotRunOut:
    """Each agent of the caller's workspace that cannot run, its reason and its fix; and those that run
    through a fallback, with the provider that serves them (R6)."""
    workspace_id = _workspace(ctx)
    read, states = judge_agents(db, workspace_id)
    stopped = [state for state in states if state.cannot_run]
    fallen_back = [state for state in states if not state.cannot_run and state.served_by]
    fixes = agent_model_fix.fixes(db, workspace_id, read, stopped[:AGENTS_LISTED_MAX])
    return CannotRunOut(
        agents=[cannot_run_out(state, fixes.get(state.agent.agent_id)) for state in stopped[:AGENTS_LISTED_MAX]],
        total=len(stopped), more=max(len(stopped) - AGENTS_LISTED_MAX, 0),
        running_by_fallback=[by_fallback_out(state) for state in fallen_back[:AGENTS_LISTED_MAX]],
        limited=read.limited,
    )


@router.post("/move", response_model=MoveOut, dependencies=MOVE)
def move_named_agents(body: MoveIn, ctx: RequestContext = Depends(get_request_context_hybrid),
                      db: Session = Depends(get_db)) -> MoveOut:
    """Move the named agents of the caller's workspace to the default or to their fix, each through the
    checked save; the answer lists those moved and those not, with why."""
    workspace_id = _workspace(ctx)
    can_manage = body.to == TO_FIX and workspace_permission_granted(db, ctx, AUTO_PERMISSION)
    outcome = move_agents(db, workspace_id, body.agent_ids, body.to, can_manage=can_manage)
    return MoveOut(moved=[moved_out(agent) for agent in outcome.moved],
                   not_moved=[NotMovedOut(agent_id=item.agent_id, name=item.name, reason=item.reason)
                              for item in outcome.not_moved])
