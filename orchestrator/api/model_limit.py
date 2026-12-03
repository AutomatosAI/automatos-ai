"""The owner's limit: "Limit this workspace to chosen models" (PRD-287 §4.5 item 5, US-401, D2, D21).

- ``GET  /api/models/limit/models``: the switch and the list, the workspace's default and whether the
  caller may change them. Any member who may read agents (an editor reads whether the workspace is limited).
- ``PUT  /api/models/limit/switch``: switch the limit on or off.
- ``POST /api/models/limit/models``: add models to the list. Adding stops nothing, so it needs no confirm.
- ``POST /api/models/limit/models/remove``: take models off the list.

The switch and the removal are each a preview and a confirm: without ``confirm`` the answer names the
agents that would stop and the move offered, and nothing changes; with it the change is made, after moving
those agents to the workspace's default when ``move_agents`` is set (``services.model_limit_changes``). A
move that is refused answers 409 with which agent and why, and nothing changes.

Every write is for an owner or admin (``workspace:manage``) and touches the caller's workspace only. The
paths sit beside ``/api/models/policy`` and ``/api/models/suggested``, under ``/api/models/limit/`` with
two segments, so ``GET /api/models/{model_id}`` (mounted first) never takes them. Plain ``def`` routes:
the database work runs in the threadpool.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any, Callable, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.llm.no_key import provider_label
from services import model_limit, model_limit_call
from services import model_limit_changes as changes
from services import model_limit_list as listing

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models/limit", tags=["models"])

MANAGE_PERMISSION = "workspace:manage"
MANAGE = [Depends(require_workspace_permission(MANAGE_PERMISSION))]
READ = [Depends(require_workspace_permission("agents:read"))]
PROVIDER_MAX_LENGTH = 50       # workspace keys' provider column
MODEL_ID_MAX_LENGTH = 255      # llm_models.model_id is VARCHAR(255)
MODELS_PER_REQUEST = 200
NO_WORKSPACE = "Workspace context required"


class RouteIn(BaseModel):
    """A model, by its route: the provider that serves it and its id there."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str = Field(..., min_length=1, max_length=PROVIDER_MAX_LENGTH)
    model_id: str = Field(..., min_length=1, max_length=MODEL_ID_MAX_LENGTH)


class ModelsIn(BaseModel):
    """Models to add to the list."""

    model_config = ConfigDict(extra="forbid")

    models: List[RouteIn] = Field(..., min_length=1, max_length=MODELS_PER_REQUEST)


class RemoveIn(ModelsIn):
    """Models to take off the list; without ``confirm``, a preview."""

    confirm: bool = False
    move_agents: bool = False


class SwitchIn(BaseModel):
    """The switch; without ``confirm``, a preview."""

    model_config = ConfigDict(extra="forbid")

    limited: bool
    confirm: bool = False
    move_agents: bool = False


class ListedModelOut(BaseModel):
    provider: str
    provider_label: str
    model_id: str
    display_name: str


class AgentOut(BaseModel):
    agent_id: int
    name: str
    provider: str
    model_id: str


class DefaultOut(BaseModel):
    provider: str
    model_id: str
    inside: bool                   # on the list (after the change, in a preview)


class PreviewOut(BaseModel):
    would_stop: List[AgentOut]
    default: DefaultOut
    move_offered: bool
    no_move_reason: Optional[str] = None


class LimitOut(BaseModel):
    limited: bool
    can_change: bool
    models: List[ListedModelOut]
    default: DefaultOut


class ChangeOut(BaseModel):
    done: bool                     # False: this is the preview, and nothing changed
    preview: PreviewOut
    moved: List[AgentOut]
    limit: LimitOut


def _workspace(ctx: RequestContext) -> Any:
    if not getattr(ctx, "workspace_id", None):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=NO_WORKSPACE)
    return ctx.workspace_id


def _limit_out(db: Session, ctx: RequestContext) -> LimitOut:
    """The caller's workspace's switch, list and default, read now."""
    from services.workspace_default_model import workspace_default_route

    rows = model_limit.listed_rows(db, ctx.workspace_id)
    provider, model_id = model_limit.route_of(*workspace_default_route(db, ctx.workspace_id))
    listed = {(model.serving_provider, model.model_id) for _row, model in rows}
    return LimitOut(
        limited=model_limit.is_limited(db, ctx.workspace_id),
        can_change=workspace_permission_granted(db, ctx, MANAGE_PERMISSION),
        models=[ListedModelOut(provider=model.serving_provider, provider_label=provider_label(model.serving_provider),
                               model_id=model.model_id, display_name=model.display_name or model.model_id)
                for _row, model in rows],
        default=DefaultOut(provider=provider, model_id=model_id, inside=(provider, model_id) in listed),
    )


def _change_out(db: Session, ctx: RequestContext, plan: changes.Plan, done: bool,
                moved: Tuple[changes.AgentOnModel, ...] = ()) -> ChangeOut:
    preview = plan.preview
    return ChangeOut(
        done=done,
        preview=PreviewOut(would_stop=[AgentOut(**asdict(agent)) for agent in preview.would_stop],
                           default=DefaultOut(**asdict(preview.default)), move_offered=preview.move_offered,
                           no_move_reason=preview.no_move_reason),
        moved=[AgentOut(**asdict(agent)) for agent in moved],
        limit=_limit_out(db, ctx),
    )


def _confirmed(db: Session, ctx: RequestContext, plan: changes.Plan, move_agents: bool,
               change: Callable[[Session], None]) -> ChangeOut:
    """Carry the change out; a refused move is a 409 naming the agent and why, and nothing changed."""
    try:
        moved = changes.carry_out(db, ctx.workspace_id, plan, move_agents, change)
    except changes.LimitChangeRefused as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _change_out(db, ctx, plan, done=True, moved=moved)


def _refused(db: Session, exc: listing.ListRequestRefused) -> HTTPException:
    db.rollback()  # a catalogue row a lookup made for an earlier name is not kept
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.get("/models", response_model=LimitOut, dependencies=READ)
def read_limit(ctx: RequestContext = Depends(get_request_context_hybrid),
               db: Session = Depends(get_db)) -> LimitOut:
    """Whether the caller's workspace is limited to chosen models, its list, its default and whether the
    caller may change them."""
    _workspace(ctx)
    return _limit_out(db, ctx)


@router.put("/switch", response_model=ChangeOut, dependencies=MANAGE)
def set_limit(body: SwitchIn, ctx: RequestContext = Depends(get_request_context_hybrid),
              db: Session = Depends(get_db)) -> ChangeOut:
    """Switch the limit on or off. Without ``confirm``: the agents switching it on would stop, and nothing
    changes. With it: done, after moving those agents to the default when ``move_agents`` is set."""
    workspace_id = _workspace(ctx)
    plan = changes.plan_switch(db, workspace_id, body.limited)
    if not body.confirm:
        return _change_out(db, ctx, plan, done=False)
    answer = _confirmed(db, ctx, plan, body.move_agents,
                        lambda session: changes.set_switch(session, workspace_id, body.limited))
    logger.info("Workspace %s model limit switched %s", workspace_id, "on" if body.limited else "off")
    return answer


@router.post("/models", response_model=LimitOut, dependencies=MANAGE)
def add_to_limit(body: ModelsIn, ctx: RequestContext = Depends(get_request_context_hybrid),
                 db: Session = Depends(get_db)) -> LimitOut:
    """Add models to the list. An unknown model, or one the install lock bars or that is no longer offered,
    refuses the whole request (422) and nothing is written."""
    workspace_id = _workspace(ctx)
    try:
        rows = listing.rows_to_add(db, workspace_id, [(m.provider, m.model_id) for m in body.models])
    except listing.ListRequestRefused as exc:
        raise _refused(db, exc) from exc
    listing.put_on(db, workspace_id, rows)
    db.commit()
    model_limit_call.forget(workspace_id)
    logger.info("Workspace %s added %d model(s) to its list", workspace_id, len(rows))
    return _limit_out(db, ctx)


@router.post("/models/remove", response_model=ChangeOut, dependencies=MANAGE)
def take_off_limit(body: RemoveIn, ctx: RequestContext = Depends(get_request_context_hybrid),
                   db: Session = Depends(get_db)) -> ChangeOut:
    """Take models off the list. A model not on it refuses (422). Without ``confirm``: the agents this would
    stop while the limit is on, and nothing changes. With it: done, after moving them when asked."""
    workspace_id = _workspace(ctx)
    try:
        row_ids, removed = listing.rows_to_take_off(db, workspace_id, [(m.provider, m.model_id) for m in body.models])
    except listing.ListRequestRefused as exc:
        raise _refused(db, exc) from exc
    plan = changes.plan_removal(db, workspace_id, removed)
    if not body.confirm:
        return _change_out(db, ctx, plan, done=False)
    answer = _confirmed(db, ctx, plan, body.move_agents,
                        lambda session: listing.take_off(session, workspace_id, row_ids))
    logger.info("Workspace %s took %d model(s) off its list", workspace_id, len(row_ids))
    return answer
