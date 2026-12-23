"""PRD-299 wave 4: a server key pauses or resumes a scheduled task (``platform_update_scheduled_task_status``).

The action sets a scheduled task's status to ``paused`` or ``active``; ``cancelled`` is
``platform_cancel_scheduled_task``'s, which asks for confirmation on every turn, so this action refuses it with
a sentence naming that action, for every caller.

On a server key's turn (``scheduling:write``):

- **A pause runs on the call.** It stops work, and a person can resume it. **A resume waits for a person**
  (``key_waits``, listed on ``WAITS_WHEN_ITS_CALL_SAYS``): it registers the timer again, so work runs again on
  a timer with nobody asking (PRD-299 W3). A call that cannot be judged waits.
- **Before anyone is asked** (``key_rule``, read by ``modules.tools.execution.key_pre_ask``), and again on the
  run after the yes (``a_keys_status_set``), the call is put to the rule: its ``task_id`` names a scheduled
  task of the key's workspace that the key reads (never a person's follow-up, never a room's task: either
  answers as a task that is not there, ``room_schedules.NOT_FOUND``); a pause needs the task active and a resume
  needs it paused; and a resume of a task the key made counts toward the key's
  ``scheduling_key_writes.ACTIVE_TIMERS_PER_KEY``. Only the status moves: the task's schedule, agent, payload
  and maker are never changed.
- **A resumed timer is the workspace's own** (``ScheduledTaskService._reschedule`` registers it through
  ``as_the_workspaces_own``).

The approval card names the task by its description (``subject_targets``) and, here, its schedule and the id of
the agent that runs it (``card_targets``). Every other turn runs the handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

STATUS_SET = "platform_update_scheduled_task_status"
TASK_ID, STATUS = "task_id", "status"
PAUSED, ACTIVE, CANCELLED = "paused", "active", "cancelled"
SETTABLE = (PAUSED, ACTIVE)
USE_CANCEL = ("To stop a scheduled task for good, use platform_cancel_scheduled_task (a person confirms it). "
              "Nothing was changed.")
BAD_STATUS = ("status is 'paused' (stop the task firing) or 'active' (resume a paused task). Nothing was "
              "changed.")
NOT_ACTIVE_NOW = "Task {task_id} is {status}, not active, so there is nothing to pause. Nothing was changed."
NOT_PAUSED_NOW = "Task {task_id} is {status}, not paused, so there is nothing to resume. Nothing was changed."
TOO_MANY_TO_RESUME = ("A key has at most {most} scheduled tasks active at once, and it has {count}. Cancel or "
                      "pause one first. Nothing was changed.")
CARD_SCHEDULE = "schedule {schedule}, run by agent {agent}"
NO_AGENT = "none"
SHOWN = 120

_TASK = text("SELECT status, deliver_as, created_by_user_id FROM agent_scheduled_tasks "
             "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")
_KEYS_ACTIVE = text("SELECT COUNT(*) FROM agent_scheduled_tasks WHERE workspace_id = CAST(:ws AS uuid) "
                    "AND created_by_user_id = :key AND status = 'active'")
_CARD = text("SELECT schedule, target_agent_id FROM agent_scheduled_tasks "
             "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def status_refusal(status: Any) -> Optional[str]:
    """Why ``status`` is not one this action sets, for every caller; None for ``paused`` or ``active``."""
    if status == CANCELLED:
        return USE_CANCEL
    return None if status in SETTABLE else BAD_STATUS


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person (``key_waits.this_call_waits`` asks only on a key's turn): every
    call but a pause, so a resume, and a call that cannot be judged, waits."""
    return not (isinstance(params, Mapping) and params.get(STATUS) == PAUSED)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call, before anybody is asked: None when it may go on, or the refusal that is the
    call's answer. Fails closed: an error is logged and the call is refused."""
    from modules.tools.discovery.scheduling_key_writes import COULD_NOT_CHECK, the_keys_mark

    try:
        return (await run_in_threadpool(_judged, db, workspace_id, dict(params or {}), the_keys_mark()))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-scheduling] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)


def _judged(db: Any, workspace_id: Any, params: Dict[str, Any],
            key: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """(the refusal or None, the call the handler is given: its task named by its id)."""
    from modules.tools.discovery.room_schedules import not_found
    from services.rooms.ids import task_number
    from services.rooms.later_work_changes import a_rooms_task
    from services.scheduled_task_steps import DELIVER_FOLLOW_UP

    status, raw = params.get(STATUS), params.get(TASK_ID)
    said = status_refusal(status)
    if said:
        return _failed(said), params
    number = task_number(raw)
    row = db.execute(_TASK, {"id": number, "ws": str(workspace_id)}).fetchone() if number is not None else None
    if row is None or row.deliver_as == DELIVER_FOLLOW_UP or a_rooms_task(db, workspace_id, number):
        return not_found(raw), params
    problem = _state_problem(number, status, row.status) or _cap_problem(db, workspace_id, status, row, key)
    return (_failed(problem) if problem else None), {**params, TASK_ID: number}


def _state_problem(number: int, status: str, now: str) -> Optional[str]:
    """A pause needs an active task, a resume a paused one."""
    if status == PAUSED and now != ACTIVE:
        return NOT_ACTIVE_NOW.format(task_id=number, status=now)
    if status == ACTIVE and now != PAUSED:
        return NOT_PAUSED_NOW.format(task_id=number, status=now)
    return None


def state_refusal(db: Any, workspace_id: Any, number: int, status: str) -> Optional[Dict[str, Any]]:
    """For every caller of the action: a task of the workspace that is no person's follow-up, and the state rule
    (a pause needs an active task, a resume a paused one, so a cancelled task is never turned back on). None when
    the call may go on; else its refusal."""
    from modules.tools.discovery.room_schedules import not_found
    from services.scheduled_task_steps import DELIVER_FOLLOW_UP

    row = db.execute(_TASK, {"id": number, "ws": str(workspace_id)}).fetchone()
    if row is None or row.deliver_as == DELIVER_FOLLOW_UP:
        return not_found(number)
    problem = _state_problem(number, status, row.status)
    return _failed(problem) if problem else None


def _cap_problem(db: Any, workspace_id: Any, status: str, row: Any, key: Optional[str]) -> Optional[str]:
    """A resume of a task the key made, when the key has its cap of active tasks already. A turn with no key
    is refused: nothing can be counted for it."""
    from modules.tools.discovery.scheduling_key_writes import ACTIVE_TIMERS_PER_KEY, COULD_NOT_CHECK

    if status != ACTIVE:
        return None
    if not key:
        return COULD_NOT_CHECK
    if row.created_by_user_id != key:
        return None
    count = db.execute(_KEYS_ACTIVE, {"ws": str(workspace_id), "key": key}).scalar() or 0
    return TOO_MANY_TO_RESUME.format(most=ACTIVE_TIMERS_PER_KEY, count=count) if count >= ACTIVE_TIMERS_PER_KEY \
        else None


def a_keys_status_set(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn the call is put to the rule first (again, on the run after the
    yes) and the handler is given the call the rule judged; every other turn is the handler's."""
    from modules.tools.discovery.scheduling_key_writes import COULD_NOT_CHECK, the_keys_mark

    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        key = the_keys_mark()
        if key is None:
            return await handler(db, workspace_id, params)
        try:
            refusal, call = await run_in_threadpool(_judged, db, workspace_id, dict(params or {}), key)
        except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
            logger.exception("[prd299-scheduling] could not check a key's %s", STATUS_SET)
            return _failed(COULD_NOT_CHECK)
        return refusal if refusal is not None else await handler(db, workspace_id, call)
    return wrapped


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Targets:
    """On a key's card for a resume: the task's schedule and the id of the agent that runs it, beside the task
    ``subject_targets`` already names by its description. A task the call names none of is left as it came
    (the rule answered it before the card)."""
    from modules.tools.execution.subject_targets import Target
    from services.rooms.ids import task_number

    number = task_number(params.get(TASK_ID))
    row = db.execute(_CARD, {"id": number, "ws": str(workspace_id)}).fetchone() if number is not None else None
    if row is None:
        return found, missing
    agent = row.target_agent_id if row.target_agent_id is not None else NO_AGENT
    label = CARD_SCHEDULE.format(schedule=str(row.schedule)[:SHOWN], agent=agent)
    return [*found, Target("schedule", row.schedule, "schedule", label=label)], missing


__all__ = ["BAD_STATUS", "NOT_ACTIVE_NOW", "NOT_PAUSED_NOW", "STATUS_SET", "TOO_MANY_TO_RESUME", "USE_CANCEL",
           "a_keys_status_set", "card_targets", "key_rule", "key_waits", "state_refusal", "status_refusal"]
