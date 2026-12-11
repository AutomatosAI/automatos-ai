"""PRD-299 wave 3: a server key's scheduled tasks, under ``scheduling:write``.

Both actions wait for a person on every call of a key's: ``platform_schedule_task`` sets work running on a timer of
its own (``WAITS_FOR_A_PERSON``), and ``platform_cancel_scheduled_task`` asks for confirmation in the registry. Before
anybody is asked, the call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``); the handler holds the same
rule again on the run after the yes (``a_keys_schedule``, ``a_keys_cancel``), since the world may have changed.

A key's scheduled task:

- is run by an agent the call names by ``agent_id``: an active agent of the key's workspace, the rule a key's ticket
  is given to an agent by (``agent_refs.agent_by_id``; an agent its module paused is not active). An agent of another
  workspace answers as one that does not exist, and a call naming its agent by name alone is refused, saying so. The
  handler is given the id the rule judged, and no name;
- files a ticket when it fires (``deliver_as`` ``board_task``): a chat needs a person's chat, so a key's call that
  asks for one, or says nothing, is refused with ``TICKETS_ONLY``;
- fires no more often than a key's Playbook timer (``playbook_key_fields.KEY_TIMER_MIN_INTERVAL_MINUTES``, the same
  check, ``timer_too_often``, read with the trigger the scheduler fires on); a one-shot fires once;
- is one of at most ``ACTIVE_TIMERS_PER_KEY`` active scheduled tasks the key made;
- is recorded as made by the key: the row's ``created_by_user_id`` (a text column, the service's maker when no agent
  made it) holds the key's ``sdk:<key id>`` (``server_key_principal``), and ``created_by_agent_id`` stays empty. When
  it fires, the ticket it files is filed by the key (``services.scheduled_task_steps.made_by_a_key``), as a ticket
  the key files itself is, and with no operator's consent;
- is registered with the scheduler as the workspace's own later work (``as_the_workspaces_own``, in the service).

The answer follows what a key reads of scheduled tasks (``schedule_key_view``): an agent's name only for a key that
also holds ``agents:read``.

A key's cancel names, by ``task_id``, a scheduled task of its workspace that is not already cancelled, and one it
reads: never a person's follow-up or a room's task. Any other id answers in the handler's own words for a task that
is not there (``room_schedules.NOT_FOUND``), and nobody is asked.

Every other turn is untouched.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

SCHEDULE, CANCEL = "platform_schedule_task", "platform_cancel_scheduled_task"
ACTIVE_TIMERS_PER_KEY = 10
AGENT_ID, TARGET_NAME, DELIVER_AS = "agent_id", "target_agent_name", "deliver_as"
TASK_ID, TASK_TYPE, RECURRING, CANCELLED = "task_id", "task_type", "recurring", "cancelled"
REQUIRED = ("task_type", "description", "schedule")
# The handler's own words for a call without them (handlers_scheduling.schedule_task).
MISSING = "task_type, description, and schedule are required"
NAME_IT_BY_ID = ("A key names the agent that runs its scheduled task by agent_id: platform_list_agents gives each "
                 "agent's id. Nothing was scheduled.")
TICKETS_ONLY = ("A key's scheduled task files a ticket when it fires (deliver_as 'board_task'): a chat needs a "
                "person's chat, so a key does not schedule one. Nothing was scheduled.")
TOO_MANY = ("A key has at most {most} scheduled tasks active at once, and it has {count}. Cancel one first. "
            "Nothing was scheduled.")
NOT_ACTIVE = ("Agent id {id} is not active (switched off, or paused by its module), so nothing was scheduled. "
              "platform_list_agents gives this workspace's agents and their ids.")
COULD_NOT_CHECK ="This call could not be checked, so nothing was scheduled or changed. Try again."
SCHEDULED_FOR = "Scheduled {task_type} board task (schedule {task_id}) '{title}': filed for agent {agent} when it fires"
MESSAGE, TARGET_AGENT_ID = "message", "target_agent_id"

_KEYS_ACTIVE = text(
    "SELECT COUNT(*) FROM agent_scheduled_tasks WHERE workspace_id = CAST(:ws AS uuid) AND created_by_user_id = :key "
    "AND status = 'active'"
)
_TASK = text("SELECT status, deliver_as FROM agent_scheduled_tasks WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")


def the_keys_mark() -> Optional[str]:
    """The key a server key's turn is made by (``sdk:<key id>``), the maker its scheduled task records; None on
    every other turn."""
    from core.security.surface import server_key_principal, server_key_turn

    return server_key_principal() if server_key_turn() else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call of ``action``, before anybody is asked: None when it may be asked about, or the
    refusal that is the call's answer. Fails closed: an error is logged and the call is refused."""
    try:
        return (await run_in_threadpool(_judged, db, workspace_id, action, dict(params or {}), the_keys_mark()))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-scheduling] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)


def _judged(db: Any, workspace_id: Any, action: str, params: Dict[str, Any],
            key: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """(the refusal or None, the call the handler is given). ``key`` is the calling key's ``sdk:<key id>``, read on
    the key's turn before this runs in the threadpool."""
    if action == SCHEDULE:
        return _schedule(db, workspace_id, params, key)
    if action == CANCEL:
        return _cancel(db, workspace_id, params)
    return None, params


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _schedule(db: Any, workspace_id: Any, params: Dict[str, Any],
              key: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """A key's scheduled task (see the module), checked in this order: the call's own fields, where it delivers,
    its agent, its schedule, the key's cap."""
    from modules.tools.discovery.agent_refs import NOT_AN_ID, NOT_HERE, agent_by_id, agent_id_said
    from services.scheduled_task_steps import DELIVER_BOARD_TASK

    if any(not params.get(field) for field in REQUIRED):
        return _failed(MISSING), params
    if params.get(DELIVER_AS) != DELIVER_BOARD_TASK:
        return _failed(TICKETS_ONLY), params
    said = params.get(AGENT_ID)
    if said in (None, ""):
        return _failed(NAME_IT_BY_ID), params
    number = agent_id_said(said)
    if number is None:
        return _failed(NOT_AN_ID.format(said=said)), params
    agent, refusal = agent_by_id(db, workspace_id, number)
    if agent is None:  # a switched-off agent is not named: its name is agents:read's
        return _failed(refusal if refusal == NOT_HERE.format(id=number) else NOT_ACTIVE.format(id=number)), params
    call = {**{k: v for k, v in params.items() if k != TARGET_NAME}, AGENT_ID: agent.id}
    problem = _schedule_problem(params) or _cap_problem(db, workspace_id, key)
    return (_failed(problem) if problem else None), call


def _schedule_problem(params: Dict[str, Any]) -> Optional[str]:
    """Why the task's schedule is refused: the service's own check, then, for a recurring task, the floor a key's
    timer keeps (a one-shot fires once)."""
    from modules.tools.discovery.playbook_key_fields import timer_too_often
    from services.scheduled_task_steps import schedule_error

    task_type, schedule = params.get(TASK_TYPE), params.get("schedule")
    if task_type not in ("one_shot", RECURRING) or not isinstance(schedule, str):
        return None  # the service refuses it in its own words
    return schedule_error(task_type, schedule) or (timer_too_often(schedule) if task_type == RECURRING else None)


def _cap_problem(db: Any, workspace_id: Any, key: Optional[str]) -> Optional[str]:
    """Why the key may not add an active scheduled task: it has ``ACTIVE_TIMERS_PER_KEY`` already (counted on the
    rows that record ``key`` as their maker). A turn with no key is refused: nothing can be counted for it."""
    if not key:
        return COULD_NOT_CHECK
    count = db.execute(_KEYS_ACTIVE, {"ws": str(workspace_id), "key": key}).scalar() or 0
    return TOO_MANY.format(most=ACTIVE_TIMERS_PER_KEY, count=count) if count >= ACTIVE_TIMERS_PER_KEY else None


def _cancel(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """A key's cancel: a scheduled task of its workspace that it reads and that is not cancelled already."""
    from modules.tools.discovery.room_schedules import not_found
    from services.rooms.ids import task_number
    from services.rooms.later_work_changes import a_rooms_task
    from services.scheduled_task_steps import DELIVER_FOLLOW_UP

    raw = params.get(TASK_ID)
    number = task_number(raw)
    if number is None:
        return not_found(raw), params
    row = db.execute(_TASK, {"id": number, "ws": str(workspace_id)}).fetchone()
    if row is None or row.status == CANCELLED or row.deliver_as == DELIVER_FOLLOW_UP:
        return not_found(raw), params
    if a_rooms_task(db, workspace_id, number):
        return not_found(raw), params
    return None, {**params, TASK_ID: number}


def _held_to_the_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the call is put to the key's rule first and the handler is
    given the call the rule judged; every other turn is the handler's."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            key = the_keys_mark()
            if key is None:
                return await handler(db, workspace_id, params)
            try:
                refusal, call = await run_in_threadpool(_judged, db, workspace_id, action, dict(params or {}), key)
            except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
                logger.exception("[prd299-scheduling] could not check a key's %s", action)
                return _failed(COULD_NOT_CHECK)
            if refusal is not None:
                return refusal
            return _as_a_key_reads_it(await handler(db, workspace_id, call), call)
        return wrapped
    return decorate


def _as_a_key_reads_it(out: Any, call: Dict[str, Any]) -> Any:
    """A key's new scheduled task as a key reads one (``schedule_key_view``): the agent by id, and by name only for
    a key that also holds ``agents:read``. A new dict; any other answer as it is."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads
    from modules.tools.discovery.schedule_key_view import TASK_AGENT_NAMES

    if not isinstance(out, dict) or out.get("success") is not True or TASK_TYPE not in out:
        return out
    seen = {**out, TARGET_AGENT_ID: call.get(AGENT_ID)}
    if key_reads(AGENTS_READ):
        return seen
    message = SCHEDULED_FOR.format(task_type=out.get(TASK_TYPE), task_id=out.get(TASK_ID), title=out.get("title"),
                                   agent=call.get(AGENT_ID))
    return {**{k: v for k, v in seen.items() if k not in TASK_AGENT_NAMES}, MESSAGE: message}


a_keys_schedule = _held_to_the_rule(SCHEDULE)
a_keys_cancel = _held_to_the_rule(CANCEL)


__all__ = ["ACTIVE_TIMERS_PER_KEY", "CANCEL", "COULD_NOT_CHECK", "MISSING", "NAME_IT_BY_ID", "NOT_ACTIVE", "SCHEDULE",
           "SCHEDULED_FOR", "TICKETS_ONLY", "TOO_MANY", "a_keys_cancel", "a_keys_schedule", "key_rule",
           "the_keys_mark"]
