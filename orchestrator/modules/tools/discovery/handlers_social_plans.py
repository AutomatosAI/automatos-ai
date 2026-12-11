"""Socials plan handlers (PRD-251B; PRD-299 Wave 4): read, create, change, pause, resume, end, delete and
research a Socials plan, and move one of its planned slots.

Each runs what its ``/api/socials/plans`` route runs (``api/socials_plans.py``, ``api/socials_plan_insights.py``),
through the same functions: the routes' body model and checks (``PlanFields``, ``checked_fields``), the plan store
(``plan_store.create_plan``, ``update_plan``, ``set_status``, ``delete_plan``, ``move_planned_slot``,
``plans_with_counts``), the save that sets research up in a workspace that never had it
(``saved_with_research``), research now (``socials_plan_research.research_now``), the plan's health
(``plan_health.health_for``) and its proposals (``proposals.recent``). So an action's plan passes every check a
person's does. With Socials off for the workspace (either switch, D1) each refuses and reads or writes nothing,
and another workspace's plan is one that is not found.

Who a write is recorded as: a server key's ``sdk:<key id>``; a person whose click ran it in their chat
(``owner_only.signed_by``); else the calling agent, ``agent:<id>``. A key's call is held to its rule
(``social_plan_key_writes``), and what it reads follows ``social_plan_key_view``. A research run is refused when
the call comes from a step of a Socials research run (an agent step researching would start runs in a loop).

The save and the research run each start work on the event loop from a worker thread (the research Playbook's
install, the engine's run), so both run on one (``run_in_threadpool``), as the work the workspace starts itself
(``as_the_workspaces_own``): a key's turn leaves no mark on it.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.social_plan_key_writes import (
    CREATE,
    DELETE,
    MOVE_SLOT,
    RESEARCH,
    STATUS,
    UPDATE,
    checked_body,
    held_to_the_keys_rule,
    plan_fields,
    the_keys_mark,
)
from modules.tools.discovery.social_plan_refs import failed, opened, plan_named

logger = logging.getLogger(__name__)

AGENT_ACTOR = "agent"
PLAN_ID = "plan_id"
PLAN_KEYS = ("id", "name", "goal", "audience", "starts_on", "ends_on", "timezone", "cadence", "sources", "status")
NOTHING_TO_CHANGE = "Nothing to change: send the plan's fields to change."
RESEARCH_LOOP = ("This call comes from a step of a Socials research run, and a research run does not start "
                 "another. Nothing was started.")
RESEARCH_STARTED = ("Research started for '{name}': the Content bank research Playbook adds topics to its bank. "
                    "platform_get_playbook_execution reads the run.")
DELETED = "Deleted the plan '{name}' and its content bank; the {posts} posts it made stay as ordinary posts."


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _actor(params: Dict[str, Any]) -> str:
    """Who the write is recorded as (the module): the key, the person who clicked, or the calling agent."""
    from modules.tools.discovery.owner_only import signed_by

    key = the_keys_mark()
    if key:
        return key
    signer = signed_by(params)
    if signer:
        return signer
    agent_id = params.get("_agent_id")
    return f"{AGENT_ACTOR}:{agent_id}" if agent_id else AGENT_ACTOR


def _opened_plan(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Any, Any, Optional[Dict[str, Any]]]:
    """(the workspace, the plan the call names, None), else (.., .., the refusal)."""
    workspace, refusal = opened(db, workspace_id)
    if refusal is not None:
        return None, None, refusal
    plan, problem = plan_named(db, workspace_id, params.get(PLAN_ID))
    return workspace, plan, (failed(problem) if problem else None)


def _plan_answer(view: Dict[str, Any], message: str) -> Dict[str, Any]:
    from modules.tools.discovery.social_plan_key_view import plan_for_this_turn

    return {"success": True, "plan": plan_for_this_turn(view), "message": message}


# ---- reads ----


async def list_social_plans(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's plans, newest first, each with its bank's counts (``plan_store.plans_with_counts``)."""
    from modules.socials import plan_store
    from modules.tools.discovery.social_plan_key_view import plans_for_this_turn

    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal
    rows = plans_for_this_turn(plan_store.plans_with_counts(db, workspace_id))
    return {"success": True, "plans": rows, "total": len(rows)}


async def get_social_plan(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The plan as its research needs it: goal, audience, dates, cadence, sources, the bank's topics (each with its
    id, so a topic can be changed or deleted by id: ``social_plan_key_view.bank_row``) and the workspace's history
    (PRD-251C C5): what it already posted, so nothing repeats. The plan is read as the list reads it
    (``plan_for_this_turn``): a key's sources by their documented names."""
    from modules.documents.brand_style import style_prompt
    from modules.socials import history, topics
    from modules.tools.discovery.social_plan_key_view import bank_row, plan_for_this_turn

    workspace, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    read = plan_for_this_turn(plan.to_dict())
    plan_view = {key: read[key] for key in PLAN_KEYS}
    # 19 Nov 2026: "facts" says which unused topics research must give facts (topics.give_facts).
    bank = [bank_row(topic) for topic in topics.list_topics(db, plan)]
    return {
        "success": True, "plan": plan_view, "bank": bank, "history": history.history(db, workspace_id),
        "brand_style": style_prompt(workspace.settings),
    }


async def get_social_plan_insights(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """What the plan needs now (``plan_health.health_for``, most pressing first) and what its results suggest
    (``proposals.recent``): read only, nothing applied."""
    from modules.socials import plan_health, proposals

    workspace, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    now = _now()
    return {
        "success": True, "plan_id": str(plan.id), "name": plan.name,
        "health": [item.to_dict() for item in plan_health.health_for(db, plan, workspace, now)],
        "proposals": [item.to_dict() for item in proposals.recent(db, plan, now)],
    }


# ---- create and change ----


def _created(db: Any, workspace_id: Any, fields: Dict[str, Any], actor: str) -> Dict[str, Any]:
    """The new plan saved, research set up in a workspace that never had it; its view. On a worker thread."""
    from api import socials_plans as plans_api
    from core.security.surface import as_the_workspaces_own
    from modules.socials import plan_store

    plan = plan_store.create_plan(db, workspace_id=workspace_id, created_by=actor, fields=fields)
    with as_the_workspaces_own():
        return plans_api.saved_with_research(db, plan)


def _changed(db: Any, plan: Any, fields: Dict[str, Any]) -> Dict[str, Any]:
    """The plan changed and saved, research set up in a workspace that never had it; its view. On a worker thread."""
    from api import socials_plans as plans_api
    from core.security.surface import as_the_workspaces_own
    from modules.socials import plan_store

    plan_store.update_plan(db, plan, fields)
    with as_the_workspaces_own():
        return plans_api.saved_with_research(db, plan)


async def _saved(db: Any, save: Any, *args: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(the saved plan's view, None)``, else ``(None, why)`` with nothing saved."""
    from modules.socials import service

    try:
        return await run_in_threadpool(save, db, *args), None
    except service.SocialsError as exc:
        db.rollback()
        return None, str(exc)


@held_to_the_keys_rule(CREATE)  # PRD-299 W4: a key's plan, held to its rule after the yes (social_plan_key_writes)
async def create_social_plan(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """A new active plan, as ``POST /api/socials/plans`` makes it, recorded as made by the caller (``_actor``)."""
    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal
    fields, problem = checked_body(db, workspace_id, plan_fields(params))
    if problem:
        return failed(problem)
    view, problem = await _saved(db, _created, workspace_id, fields, _actor(params))
    if problem:
        return failed(problem)
    return _plan_answer(view, f"Created the plan '{view['name']}': it makes draft posts on its days, and each "
                              "post waits for a person's approval.")


@held_to_the_keys_rule(UPDATE)  # PRD-299 W4: a key's change, held to its rule (social_plan_key_writes)
async def update_social_plan(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The plan with the fields the call sends changed, each checked as ``PUT /api/socials/plans/{id}`` checks
    it; an ended plan does not change."""
    _, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    sent = plan_fields(params)
    if not sent:
        return failed(NOTHING_TO_CHANGE)
    fields, problem = checked_body(db, workspace_id, sent)
    if problem:
        return failed(problem)
    view, problem = await _saved(db, _changed, plan, fields)
    if problem:
        return failed(problem)
    return _plan_answer(view, f"Changed {', '.join(sorted(sent))} of the plan '{view['name']}'.")


@held_to_the_keys_rule(STATUS)  # PRD-299 W4: a key's pause, resume or end (social_plan_key_writes)
async def set_social_plan_status(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Pause, resume or end the plan (``plan_store.set_status``), as the plan's pause, resume and end routes do."""
    from api import socials_plans as plans_api
    from modules.socials import plan_store, service
    from modules.tools.discovery.social_plan_key_writes import STATUS_UNKNOWN

    _, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    status = params.get("status")
    if status not in plan_store.STATUS_FROM:
        return failed(STATUS_UNKNOWN)
    try:
        plan_store.set_status(plan, status)
    except service.SocialsError as exc:
        db.rollback()
        return failed(str(exc))
    db.commit()
    db.refresh(plan)
    return _plan_answer(plans_api.plan_view(db, plan), f"The plan '{plan.name}' is {status} now.")


@held_to_the_keys_rule(DELETE)  # PRD-299 W4: a key's delete, held to its rule after the yes
async def delete_social_plan(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete the plan and its content bank (``plan_store.delete_plan``); the posts it made stay as ordinary
    posts, unlinked from it."""
    from modules.socials import plan_store

    _, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    plan_id, name = str(plan.id), plan.name
    kept = plan_store.delete_plan(db, plan)
    db.commit()
    return {"success": True, "plan_id": plan_id, "name": name, "posts_kept": kept,
            "message": DELETED.format(name=name, posts=kept)}


# ---- research and slots ----


def _from_a_research_run(db: Any, workspace_id: Any) -> bool:
    """Whether this call comes from a step of a Socials research run of the workspace (the caller's run, as the
    router holds it: ``held_context.the_callers_context``)."""
    from core.models.core import RecipeExecution
    from modules.tools.execution.held_context import the_callers_context
    from services.socials_plan_research import EXECUTION_TYPE

    run_id = (the_callers_context() or {}).get("playbook_execution_id")
    if not run_id:
        return False
    run = db.query(RecipeExecution).filter(RecipeExecution.execution_id == str(run_id),
                                           RecipeExecution.workspace_id == workspace_id).first()
    metadata = run.execution_metadata if run is not None and isinstance(run.execution_metadata, dict) else {}
    return metadata.get("execution_type") == EXECUTION_TYPE


def _research_started_by(params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """The run's ``triggered_by`` and its extra metadata: a key's run as its REST route records one (api_key, the
    key in the metadata); a person's click as theirs; an agent's as the agent's."""
    from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA

    key = the_keys_mark()
    if key:
        return API_KEY_FILER, {KEY_RUN_METADATA: key}
    actor = _actor(params)
    return (f"user:{actor}" if not actor.startswith(AGENT_ACTOR) else actor), {}


def _researched(db: Any, plan: Any, triggered_by: str, metadata: Dict[str, Any]) -> str:
    """Research now (``socials_plan_research.research_now``), as the workspace's own work. On a worker thread."""
    from core.security.surface import as_the_workspaces_own
    from services import socials_plan_research

    with as_the_workspaces_own():
        return socials_plan_research.research_now(db, plan, triggered_by=triggered_by, now=_now(), metadata=metadata)


@held_to_the_keys_rule(RESEARCH)  # PRD-299 W4: a key's research run, recorded as the key's
async def run_social_plan_research(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Research again: the plan's research run starts now; its execution id. A missing research Playbook is put
    back first; an ended plan is not researched."""
    from modules.socials import service
    from modules.tools.discovery.social_plan_key_view import research_refusal_for_this_turn
    from services.socials_plan_research import ResearchUnavailable

    _, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    if _from_a_research_run(db, workspace_id):
        return failed(RESEARCH_LOOP)
    triggered_by, metadata = _research_started_by(params)
    try:
        execution_id = await run_in_threadpool(_researched, db, plan, triggered_by, metadata)
    except ResearchUnavailable as exc:
        db.rollback()
        return failed(research_refusal_for_this_turn(str(exc)))
    except service.SocialsError as exc:
        db.rollback()
        return failed(str(exc))
    return {"success": True, "plan_id": str(plan.id), "execution_id": execution_id,
            "message": RESEARCH_STARTED.format(name=plan.name)}


@held_to_the_keys_rule(MOVE_SLOT)  # PRD-299 W4: the plan is the workspace's, on a key's turn too
async def move_social_plan_slot(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Move one planned slot to ``to``, put it back (``to`` null) or skip it (``plan_store.move_planned_slot``), as
    ``PUT /api/socials/plans/{id}/slots/{slot_key}`` does; the cadence is untouched."""
    from pydantic import ValidationError

    from api import socials_plans as plans_api
    from modules.socials import plan_store, service

    _, plan, refusal = _opened_plan(db, workspace_id, params)
    if refusal is not None:
        return refusal
    asked = {key: params[key] for key in ("to", "skip") if params.get(key) is not None}
    try:
        body = plans_api.SlotMoveRequest.model_validate(asked)
        moved = plan_store.move_planned_slot(db, plan, str(params.get("slot_key") or ""), to=body.to, skip=body.skip)
    except ValidationError as exc:
        return failed("; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                                for e in exc.errors(include_context=False, include_url=False)))
    except service.SocialsError as exc:
        db.rollback()
        return failed(str(exc))
    db.commit()
    return {"success": True, **moved}


__all__ = ["create_social_plan", "delete_social_plan", "get_social_plan", "get_social_plan_insights",
           "list_social_plans", "move_social_plan_slot", "run_social_plan_research", "set_social_plan_status",
           "update_social_plan"]
