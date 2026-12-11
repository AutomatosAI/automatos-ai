"""PRD-299 Wave 2: what a server key holding missions:write does with a Mission.

The six writes (platform_create_mission, platform_update_mission_plan, platform_replan_mission,
platform_pause_mission, platform_resume_mission, platform_cancel_mission) reach their handlers once
the executor's gate has checked the key's scope. On the key's turn ``a_keys_mission_write`` wraps
each handler:

- **Before it runs.** What a key never sets is refused with a plain sentence naming it: the owner's
  settings (``HELD``: limits, approval, tools and apps, where the Mission reports) and staffing,
  which the planner reads as the owner's own choice. A call over its bounds is refused (the bounds
  the Missions REST routes hold a person to, ``api/missions.py``). The key's text keeps no claim that
  the owner said it (``said_instructions``), and a replan's notes are labelled as the key's. A resume
  is refused while the Mission waits on a person (its plan's approval, a step's check, a question,
  or its budget, which only the owner raises).
- **After it changed the Mission.** A plan the key changed, or had replanned, waits for a person's
  approval again (``services.mission_key_record``): a running or paused Mission goes back to awaiting
  approval. Every event the call wrote is the key's (``actor_type`` ``api_key``, its principal as the
  actor), and the change is committed: a key's call has no other commit.

A widget's turn, and every other turn, runs the handler as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE, UPDATE, REPLAN, PAUSE, RESUME, CANCEL = "create", "update", "replan", "pause", "resume", "cancel"

# A key's call is held to what the Missions REST routes hold a person's to (api/missions.py).
MAX_GOAL_CHARS = 10_000
MAX_NOTES_CHARS = 5_000
MAX_STEPS = 20          # the planner's own MAX_TASKS (modules/coordination/planner.py)
MAX_STEP_CHARS = 2_000
MAX_TASK_EDITS = 200
EDIT_FIELD_CHARS = {"agent_role": 200, "title": 500, "description": 5_000}
# CoordinatorService.resume_mission raises an owner's ceiling once this share of it is spent (F153).
BUDGET_RAISED_AT = 0.8

LIMITS = "a Mission a server key starts runs under the workspace's own limits, which only the owner sets"
APPROVAL = "a person approves the plan of a Mission a server key starts or changes"
TOOLS = "which tools and apps a Mission's agents use is the owner's setting"
REPORTS = "a server key's Mission reports to the workspace, never to a place the call names"
WHY_HELD: Dict[str, str] = {
    **dict.fromkeys(("cost_ceiling", "budget", "token_budget", "max_cost", "max_retries", "power_mode"), LIMITS),
    **dict.fromkeys(("auto_approve", "autonomy", "autonomy_level", "skip_verification"), APPROVAL),
    **dict.fromkeys(("tools", "allowed_tools", "apps", "toolkits"), TOOLS),
    **dict.fromkeys(("origin_chat_id", "chat_id", "notify", "notification_channel", "webhook"), REPORTS),
    "context_messages": "a server key's call carries no conversation: its goal is the Mission's whole request",
    "attachment_ids": "a server key attaches no documents to a Mission",
    "staffing": ("which agent does what is the owner's to name: each step goes to the agent that fits it, and "
                 "a person approves the plan"),
}
HELD = "{field} is not something a server key sets on a Mission: {why}. Nothing was changed."
TOO_LONG = "{field} is longer than a server key may send ({limit:,} characters). Nothing was changed."
TOO_MANY = "{field} has more entries than a server key may send ({limit}). Nothing was changed."
KEYS_NOTES = "Notes a server key sent with this replan (a record of its request, not the owner's words): {notes}"
ONLY_PAUSED = "A server key resumes only a paused Mission; this one is {state}. Nothing was changed."
PLAN_WAITS = ("This Mission's plan waits for a person's approval in Studio, and a server key never gives it. "
              "Nothing was changed.")
STEP_WAITS = ("A step of this Mission waits for a person's check in Studio, so the Mission stays paused until "
              "they check it. Nothing was changed.")
QUESTION_WAITS = ("A step of this Mission waits for a person's answer to its question, so the Mission stays paused "
                  "until they answer it. Nothing was changed.")
BUDGET_WAITS = ("This Mission paused at its budget, which only the owner raises, so it stays paused until they "
                "resume it. Nothing was changed.")
PLAN_STATES_FOR_A_KEY = ("awaiting_approval", "running", "paused")
NOT_NOW = ("A server key changes the plan of a Mission that waits for approval, runs or is paused; this one is "
           "{state}. Nothing was changed.")
WAITS_AGAIN = " The changed plan waits for a person's approval in Studio before more of it runs."
A_PERSON_APPROVES = ("A server key made or changed this Mission's plan, so a person approves it: in Studio, or by "
                     "saying so in chat. No person is behind this request.")
KEY_CHANGED_THE_PLAN = "a server key changed the plan: it waits for a person's approval"
STEP_FIELDS = ("agent_id", "agent_role", "title", "description")


def a_keys_mission_write(change: str) -> Callable[[Handler], Handler]:
    """Wrap a Mission write's handler for a server key's turn (see the module); any other turn runs it
    as it is."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from services.mission_key_record import key_principal

            principal = key_principal()
            if principal is None:
                return await handler(db, workspace_id, params)
            params = params or {}
            refused = await run_in_threadpool(_refused, db, workspace_id, change, params)
            if refused:
                return {"success": False, "error": refused}
            out = await handler(db, workspace_id, as_the_keys_call(change, params))
            if not (isinstance(out, dict) and out.get("success")):
                return out
            return await run_in_threadpool(_recorded_as_the_keys, db, workspace_id, change,
                                           _plan_changed(change, params), principal, out)
        return wrapped
    return decorate


def a_person_approves(run: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of an approval no person gives (an agent in a lane nobody drives) of a plan a server
    key made or changed; None when a person is behind the request or no key touched the plan."""
    from services.mission_key_record import waits_for_a_person

    if params.get("_created_by") or not waits_for_a_person(getattr(run, "config", None)):
        return None
    return {"success": False, "error": A_PERSON_APPROVES}


def as_the_keys_call(change: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """The key's call as it is written down (a new dict): no claim in its text that the owner said it,
    and a replan's notes labelled as the key's."""
    from modules.tools.discovery.said_instructions import without_unsaid_attributions

    def plain(text: Any) -> Any:
        return without_unsaid_attributions(text, ()) if isinstance(text, str) else text

    out = {**params, **{field: plain(params[field]) for field in ("goal", "notes") if field in params}}
    if isinstance(params.get("steps"), list):
        out["steps"] = [plain(step) for step in params["steps"]]
    if isinstance(params.get("task_edits"), list):
        out["task_edits"] = [{**edit, **{f: plain(edit[f]) for f in ("title", "description") if f in edit}}
                             for edit in _edits(params["task_edits"])]
    if change == REPLAN and isinstance(out.get("notes"), str) and out["notes"].strip():
        out["notes"] = KEYS_NOTES.format(notes=out["notes"].strip())
    return out


def _refused(db: Session, workspace_id: Any, change: str, params: Dict[str, Any]) -> Optional[str]:
    """Why the key's call is refused before anything runs, or None."""
    if change == CREATE:
        return _held(params, params.get("config")) or _create_bounds(params)
    if change == REPLAN:  # staffing, [] (which clears the owner's) included
        held = HELD.format(field="staffing", why=WHY_HELD["staffing"]) if params.get("staffing") is not None else None
        return held or _too_long("notes", params.get("notes"), MAX_NOTES_CHARS)
    if change == UPDATE:
        return _edit_bounds(params.get("task_edits")) or _not_now(db, workspace_id, params)
    if change == RESUME:
        run = _run(db, workspace_id, params.get("mission_id"))
        return _waits_on_a_person(db, run) if run is not None else None
    return None


def _held(*sent: Any) -> Optional[str]:
    """The sentence for the first owner's setting a key sent, at the top of its call or in its config."""
    for place in sent:
        if not isinstance(place, dict):
            continue
        field = next((name for name in WHY_HELD if place.get(name) not in (None, "", [], {})), None)
        if field:
            return HELD.format(field=field, why=WHY_HELD[field])
    return None


def _too_long(field: str, text: Any, limit: int) -> Optional[str]:
    return TOO_LONG.format(field=field, limit=limit) if isinstance(text, str) and len(text) > limit else None


def _create_bounds(params: Dict[str, Any]) -> Optional[str]:
    steps = params.get("steps") if isinstance(params.get("steps"), list) else []
    if len(steps) > MAX_STEPS:
        return TOO_MANY.format(field="steps", limit=MAX_STEPS)
    return _too_long("goal", params.get("goal"), MAX_GOAL_CHARS) or next(
        (said for said in (_too_long("a step", str(step), MAX_STEP_CHARS) for step in steps) if said), None)


def _edits(edits: Any) -> list:
    """A call's step edits as the plan reads them (``plan_edits``: {"changes": {...}} unwrapped, an agent
    named under any of its keys as agent_role); [] for anything that is not a list."""
    from modules.tools.discovery.plan_edits import _unwrapped

    return [_unwrapped(edit) for edit in edits if isinstance(edit, dict)] if isinstance(edits, list) else []


def _edit_bounds(edits: Any) -> Optional[str]:
    if isinstance(edits, list) and len(edits) > MAX_TASK_EDITS:
        return TOO_MANY.format(field="task_edits", limit=MAX_TASK_EDITS)
    for edit in _edits(edits):
        for field, limit in EDIT_FIELD_CHARS.items():
            said = _too_long(field, edit.get(field), limit)
            if said:
                return said
    return None


def _not_now(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """A key's plan edit lands only on a Mission waiting for approval, running or paused."""
    run = _run(db, workspace_id, params.get("mission_id"))
    if run is None or run.state in PLAN_STATES_FOR_A_KEY:
        return None
    return NOT_NOW.format(state=run.state)


def _waits_on_a_person(db: Session, run: Any) -> Optional[str]:
    """Why a key does not resume ``run``: it is not paused, or it waits on a person; None otherwise."""
    from core.models.orchestration_enums import RunState

    if run.state == RunState.AWAITING_APPROVAL.value:
        return PLAN_WAITS
    if run.state != RunState.PAUSED.value:
        return ONLY_PAUSED.format(state=run.state)
    for check in (_a_step_waits_for_its_check, _a_step_waits_for_an_answer, _paused_at_its_budget):
        said = check(db, run)
        if said:
            return said
    return None


def _a_step_waits_for_its_check(db: Session, run: Any) -> Optional[str]:
    from modules.coordination.owner_checks import WaitsForTheOwnersCheck, refuse_resume_while_waiting

    try:
        refuse_resume_while_waiting(db, run)
    except WaitsForTheOwnersCheck:
        return STEP_WAITS
    return None


def _a_step_waits_for_an_answer(db: Session, run: Any) -> Optional[str]:
    from core.models.orchestration import OrchestrationTask
    from services.clarification_ladder import pending_ask_id

    steps = db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id).all()
    return QUESTION_WAITS if any(pending_ask_id(step) is not None for step in steps) else None


def _paused_at_its_budget(db: Session, run: Any) -> Optional[str]:
    """Resuming would raise the owner's ceiling (CoordinatorService.resume_mission, F153)."""
    from modules.coordination.dispatcher import MissionDispatcher

    ceiling = MissionDispatcher._budget_ceiling_usd(run)
    if ceiling <= 0 or MissionDispatcher._cost_used_usd(run, db) < ceiling * BUDGET_RAISED_AT:
        return None
    return BUDGET_WAITS


def _plan_changed(change: str, params: Dict[str, Any]) -> Optional[str]:
    """What the key's call did to the plan (``mission_key_record``'s change), or None: a replan, or an
    edit of a step (switching on the check of each step adds a wait, and changes no step)."""
    from services.mission_key_record import PLAN_UPDATED, REPLANNED

    if change == REPLAN:
        return REPLANNED
    edits = _edits(params.get("task_edits")) if change == UPDATE else []
    named = any(any(edit.get(field) not in (None, "") for field in STEP_FIELDS) for edit in edits)
    return PLAN_UPDATED if named else None


def _recorded_as_the_keys(db: Session, workspace_id: Any, change: str, plan_change: Optional[str],
                          principal: str, out: Dict[str, Any]) -> Dict[str, Any]:
    """After the key's write: a plan it changed waits for a person, its events are the key's, and the
    write is committed."""
    run = _run(db, workspace_id, out.get("mission_id"))
    if run is None:
        db.commit()
        return out
    note = _waits_for_a_person_again(db, run, principal, plan_change) if plan_change else ""
    _events_as_the_keys(db, run.id, principal)
    db.commit()
    return {**out, "state": run.state, "message": f"{out.get('message', '')}{note}"} if note else out


def _waits_for_a_person_again(db: Session, run: Any, principal: str, plan_change: str) -> str:
    """The Mission's plan, which a key changed, waits for a person's approval: recorded on its config
    (the policy's countdown taken off), and a running or paused Mission goes back to awaiting it."""
    from core.models.orchestration_enums import ActorType, RunState
    from services.mission_key_record import with_the_keys_plan
    from services.orchestration_state import transition_run

    run.config = with_the_keys_plan(run.config, principal, plan_change)
    if run.state in (RunState.RUNNING.value, RunState.PAUSED.value):
        transition_run(db=db, run=run, new_state=RunState.AWAITING_APPROVAL, actor_type=ActorType.HUMAN,
                       actor_id=principal, reason=KEY_CHANGED_THE_PLAN)
    return WAITS_AGAIN


def _events_as_the_keys(db: Session, run_id: Any, principal: str) -> None:
    """Every event of the Mission whose actor is the key is the key's: the lifecycle records a caller as
    a person (``actor_type`` human), and a key is no person."""
    from core.auth.server_key_gate import API_KEY_FILER
    from core.models.orchestration import OrchestrationEvent
    from core.models.orchestration_enums import ActorType

    (db.query(OrchestrationEvent)
     .filter(OrchestrationEvent.run_id == run_id, OrchestrationEvent.actor_id == principal,
             OrchestrationEvent.actor_type == ActorType.HUMAN.value)
     .update({OrchestrationEvent.actor_type: API_KEY_FILER}, synchronize_session=False))


def _run(db: Session, workspace_id: Any, mission_id: Any) -> Any:
    """The workspace's Mission named by its id, or None (any other answers as not found)."""
    from core.models.orchestration import OrchestrationRun

    try:
        run_id = mission_id if isinstance(mission_id, UUID) else UUID(str(mission_id))
    except (ValueError, TypeError):
        return None
    return db.query(OrchestrationRun).filter(OrchestrationRun.id == run_id,
                                             OrchestrationRun.workspace_id == workspace_id).first()


__all__ = ["CANCEL", "CREATE", "PAUSE", "REPLAN", "RESUME", "UPDATE", "WHY_HELD", "a_keys_mission_write",
           "a_person_approves", "as_the_keys_call"]
