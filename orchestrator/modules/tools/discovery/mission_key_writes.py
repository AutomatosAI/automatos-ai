"""PRD-299 Wave 2: what a server key holding missions:write does with a Mission.

The six writes (platform_create_mission, platform_update_mission_plan, platform_replan_mission,
platform_pause_mission, platform_resume_mission, platform_cancel_mission) reach their handlers once
the executor's gate has checked the key's scope. On the key's turn ``a_keys_mission_write`` wraps
each handler:

- **Before it runs.** What a key never sets is refused with a plain sentence naming it: the owner's
  settings (``HELD``: limits, approval, tools and apps, where the Mission reports) and staffing,
  which the planner reads as the owner's own choice. A call over its bounds is refused (the bounds
  the Missions REST routes hold a person to, ``api/missions.py``; a create's ``config`` by its JSON
  length). A step edit holds only ``EDIT_KEYS``: the step named by ``task_id``, ``temp_id`` or
  ``sequence_number``, and its ``agent_id``, ``agent_role``, ``title`` or ``description``; any other key
  in an edit refuses the whole call, and the handler is given exactly the edits judged. The key's text
  keeps no claim that the owner said it (``said_instructions``), and a replan's notes are labelled as
  the key's. A resume is refused while the Mission waits on a person (its plan's approval, a step's
  check, a question, or its budget, which only the owner raises); a plan edit or a replan of a paused
  Mission that waits on a person for a step's check, a question or its budget is refused with the
  same sentences, so no approval of a changed plan starts a Mission stopped for another reason.
- **After it changed the Mission.** A plan the key changed, or had replanned, waits for a person's
  approval again (``services.mission_key_record``): a running or paused Mission goes back to awaiting
  approval. Whether a plan edit changed the plan is read from the steps and the plan snapshot before
  and after the handler ran, never from the names of the fields sent. Every event the call wrote is
  the key's (``actor_type`` ``api_key``, its principal as the actor), and the change is committed: a
  key's call has no other commit.
- **When a handler fails.** The key is answered a fixed sentence per tool (``FAILED``); what the
  handler said is logged.

A widget's turn, and every other turn, runs the handler as it is.
"""
from __future__ import annotations

import functools
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE, UPDATE, REPLAN, PAUSE, RESUME, CANCEL = "create", "update", "replan", "pause", "resume", "cancel"

# A key's call is held to what the Missions REST routes hold a person's to (api/missions.py).
MAX_GOAL_CHARS = 10_000
MAX_NOTES_CHARS = 5_000
MAX_STEPS = 20          # the planner's own MAX_TASKS (modules/coordination/planner.py)
MAX_STEP_CHARS = 2_000
MAX_TASK_EDITS = 200
EDIT_FIELD_CHARS = {"agent_role": 200, "title": 500, "description": 5_000}
MAX_CONFIG_CHARS = 10_000  # a create's config, as JSON: the settings a key may send are a few short values
# A key's step edit: how it names the step (plan_edits reads each and hands the coordinator the step's id,
# or refuses a step it cannot find) and what it changes (what CoordinatorService.update_mission_plan writes
# from it). task_index is not one: plan_edits passes it on unread and the coordinator does not read it.
EDIT_KEYS = frozenset({"task_id", "temp_id", "sequence_number", "agent_id", "agent_role", "title", "description"})
MAX_NAMED_CHARS = 60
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
NOT_AN_EDIT_KEY = ("{field} is not something a server key sends in a step edit: an edit names its step by task_id, "
                   "temp_id or sequence_number, and changes its agent_id, agent_role, title or description. "
                   "Nothing was changed.")
NOT_AN_EDIT = "Each entry of task_edits is an object naming one step. Nothing was changed."
# The columns a Mission's steps carry their plan in: a change to any of them is a change of the plan.
PLAN_COLUMNS = ("title", "description", "task_type", "sequence_number", "agent_role", "assigned_agent_id",
                "verification_criteria", "input_context", "max_retries", "complexity", "parallel_group",
                "estimated_tokens")
# What each handler answers when it caught an unexpected error (its text follows), and what a key is told.
HANDLER_FAILED = {CREATE: "Failed to create mission: ", UPDATE: "Failed to update mission plan: ",
                  REPLAN: "Failed to replan mission: ", PAUSE: "Failed to pause mission: ",
                  RESUME: "Failed to resume mission: ", CANCEL: "Failed to cancel mission: "}
FAILED = {CREATE: "The Mission could not be created just now. Try again later.",
          UPDATE: "The Mission's plan could not be changed just now. Try again later.",
          REPLAN: "The Mission could not be replanned just now. Try again later.",
          PAUSE: "The Mission could not be paused just now. Try again later.",
          RESUME: "The Mission could not be resumed just now. Try again later.",
          CANCEL: "The Mission could not be cancelled just now. Try again later."}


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
            return await _the_keys_write(handler, change, principal, db, workspace_id, params or {})
        return wrapped
    return decorate


async def _the_keys_write(handler: Handler, change: str, principal: str, db: Session, workspace_id: Any,
                          params: Dict[str, Any]) -> Dict[str, Any]:
    """The key's call: refused, or run with the plan read before it, and recorded as the key's."""
    refused = await run_in_threadpool(_refused, db, workspace_id, change, params)
    if refused:
        return {"success": False, "error": refused}
    before = await run_in_threadpool(_plan_before, db, workspace_id, change, params)
    out = await handler(db, workspace_id, as_the_keys_call(change, params))
    if not (isinstance(out, dict) and out.get("success")):
        return _as_the_key_is_told(change, principal, out)
    return await run_in_threadpool(_recorded_as_the_keys, db, workspace_id, change, before, principal, out)


def _as_the_key_is_told(change: str, principal: str, out: Any) -> Any:
    """A handler's failure as the key is answered it: an unexpected error as a fixed sentence (what the
    handler said is logged), any other answer as it is."""
    error = out.get("error") if isinstance(out, dict) else None
    if not (isinstance(error, str) and error.startswith(HANDLER_FAILED[change])):
        return out
    logger.error("[Missions] a server key's %s failed (%s): %s", change, principal, error)
    return {**out, "error": FAILED[change]}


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
    if isinstance(params.get("task_edits"), list):  # the edits _refused judged, each a new dict
        out["task_edits"] = [{**edit, **{f: plain(edit[f]) for f in ("title", "description") if f in edit}}
                             for edit in _edits(params["task_edits"])]
    if change == REPLAN and isinstance(out.get("notes"), str) and out["notes"].strip():
        out["notes"] = KEYS_NOTES.format(notes=out["notes"].strip())
    return out


def _refused(db: Session, workspace_id: Any, change: str, params: Dict[str, Any]) -> Optional[str]:
    """Why the key's call is refused before anything runs, or None."""
    rule = _RULES.get(change)
    return rule(db, workspace_id, params) if rule else None


def _create_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    return _held(params, params.get("config")) or _create_bounds(params)


def _replan_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Staffing ([], which clears the owner's, included), notes past their bound, or a paused Mission that
    waits on a person."""
    held = HELD.format(field="staffing", why=WHY_HELD["staffing"]) if params.get("staffing") is not None else None
    held = held or _too_long("notes", params.get("notes"), MAX_NOTES_CHARS)
    if held:
        return held
    run = _run(db, workspace_id, params.get("mission_id"))
    return _paused_for_a_person(db, run) if run is not None else None


def _update_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    edits = params.get("task_edits")
    return _edit_keys(edits) or _edit_bounds(edits) or _not_now(db, workspace_id, params)


def _resume_refused(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    run = _run(db, workspace_id, params.get("mission_id"))
    return _waits_on_a_person(db, run) if run is not None else None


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
    return _too_long("goal", params.get("goal"), MAX_GOAL_CHARS) or _config_too_long(params.get("config")) or next(
        (said for said in (_too_long("a step", str(step), MAX_STEP_CHARS) for step in steps) if said), None)


def _config_too_long(config: Any) -> Optional[str]:
    """A create's config past ``MAX_CONFIG_CHARS`` as JSON (one that cannot be written as JSON counts as past
    it), or None."""
    if config is None:
        return None
    try:
        size = len(json.dumps(config, default=str))
    except (TypeError, ValueError, RecursionError):
        size = MAX_CONFIG_CHARS + 1
    return TOO_LONG.format(field="config", limit=MAX_CONFIG_CHARS) if size > MAX_CONFIG_CHARS else None


def _edit_keys(edits: Any) -> Optional[str]:
    """Why a key's step edits are refused for their form: an entry that is no object, or a key outside
    ``EDIT_KEYS`` (named); None otherwise."""
    if not isinstance(edits, list):
        return None
    for edit in edits:
        if not isinstance(edit, dict):
            return NOT_AN_EDIT
        other = next((key for key in edit if key not in EDIT_KEYS), None)
        if other is not None:
            return NOT_AN_EDIT_KEY.format(field=str(other)[:MAX_NAMED_CHARS])
    return None


def _edits(edits: Any) -> list:
    """A key's step edits as ``_edit_keys`` judged them (a new dict each); [] for anything that is not a
    list."""
    return [dict(edit) for edit in edits if isinstance(edit, dict)] if isinstance(edits, list) else []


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
    """A key's plan edit lands only on a Mission waiting for approval, running or paused, and on a paused
    one only when it waits on no person."""
    run = _run(db, workspace_id, params.get("mission_id"))
    if run is None:
        return None
    if run.state not in PLAN_STATES_FOR_A_KEY:
        return NOT_NOW.format(state=run.state)
    return _paused_for_a_person(db, run)


def _waits_on_a_person(db: Session, run: Any) -> Optional[str]:
    """Why a key does not resume ``run``: it is not paused, or it waits on a person; None otherwise."""
    from core.models.orchestration_enums import RunState

    if run.state == RunState.AWAITING_APPROVAL.value:
        return PLAN_WAITS
    if run.state != RunState.PAUSED.value:
        return ONLY_PAUSED.format(state=run.state)
    return _paused_for_a_person(db, run)


def _paused_for_a_person(db: Session, run: Any) -> Optional[str]:
    """Why a paused ``run`` waits on a person (a step's check, a question, its budget); None when it is
    not paused or waits on nobody."""
    from core.models.orchestration_enums import RunState

    if run.state != RunState.PAUSED.value:
        return None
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


def _plan_before(db: Session, workspace_id: Any, change: str, params: Dict[str, Any]) -> Optional[str]:
    """The plan a key's edit is about to change, as ``_plan_now`` reads it; None for any other call, or a
    Mission not found."""
    run = _run(db, workspace_id, params.get("mission_id")) if change == UPDATE else None
    return _plan_now(db, run) if run is not None else None


def _plan_now(db: Session, run: Any) -> str:
    """The Mission's plan as it is now: its plan snapshot and each step's ``PLAN_COLUMNS``, as one text
    (whatever the handler wrote to the plan shows as a difference)."""
    from core.models.orchestration import OrchestrationTask

    steps = db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id).order_by(OrchestrationTask.id).all()
    held = [[str(step.id), *(getattr(step, column, None) for column in PLAN_COLUMNS)] for step in steps]
    return json.dumps({"plan": run.plan, "steps": held}, sort_keys=True, default=str)


def _plan_changed(db: Session, run: Any, change: str, before: Optional[str]) -> Optional[str]:
    """What the key's call did to the plan (``mission_key_record``'s change), or None: a replan, or an edit
    after which the plan is not what it was (switching on the check of each step adds a wait, and changes
    no step). An edit whose plan was not read before counts as a change."""
    from services.mission_key_record import PLAN_UPDATED, REPLANNED

    if change == REPLAN:
        return REPLANNED
    if change != UPDATE:
        return None
    return PLAN_UPDATED if before is None or _plan_now(db, run) != before else None


def _recorded_as_the_keys(db: Session, workspace_id: Any, change: str, before: Optional[str],
                          principal: str, out: Dict[str, Any]) -> Dict[str, Any]:
    """After the key's write: a plan it changed waits for a person, its events are the key's, and the
    write is committed."""
    run = _run(db, workspace_id, out.get("mission_id"))
    if run is None:
        db.commit()
        return out
    plan_change = _plan_changed(db, run, change, before)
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


_RULES: Dict[str, Callable[[Session, Any, Dict[str, Any]], Optional[str]]] = {
    CREATE: _create_refused, REPLAN: _replan_refused, UPDATE: _update_refused, RESUME: _resume_refused,
}


__all__ = ["CANCEL", "CREATE", "EDIT_KEYS", "FAILED", "MAX_CONFIG_CHARS", "NOT_AN_EDIT_KEY", "PAUSE", "REPLAN",
           "RESUME", "UPDATE", "WHY_HELD", "a_keys_mission_write", "a_person_approves", "as_the_keys_call"]
