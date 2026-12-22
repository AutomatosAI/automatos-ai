"""PRD-316: the handler of ``platform_propose_change``.

It reaches the same service as ``POST /api/v1/changes``. The agent comes from the server's context
(``record_tool_agent``), as does the person the turn is made for (``driver_aware_actions``), or the work the agent is
on when nobody is there (``change_work``): the person who asked through an agent cannot approve their own medium or
high-risk change alone either. An agent gains nothing its asker lacks: a person who may not file a ticket may not ask
for a change through one.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.policy.roles import workspace_has_permission
from modules.tools.discovery.change_work import PROPOSE_CHANGE, WORK_PARAM
from modules.tools.discovery.handlers_module_pages import role_of_user
from services.changes.asking import OPTION, Ask, Asker, ask_for_change
from services.changes.documents import MAX_WINDOW_SECONDS
from services.changes.executors import NONE_HERE, active_executors, executor_named
from services.changes.records import ChangeProblem, utc_now
from services.changes.views import option_view, summary_of
from services.ticket_refs import by_ticket_number

logger = logging.getLogger(__name__)

ACTION = PROPOSE_CHANGE
ASKS_PERMISSION = "missions:create"
SERVER_KEYS = ("_agent_id", "_agent_name", "_driving_user_id", "_driving_super_admin", "_turn_id", WORK_PARAM)
NOT_ALLOWED = "The person you are working for may not ask for changes in this workspace."
NOT_FILED = "The change could not be asked for just now, so nothing was filed. Try again in a moment."
FILED = ("The change is asked for on ticket {ticket}. The Executor writes it next, then a person signs it on the "
         "ticket. Nothing has been changed yet.")
WHAT_THERE_IS = "These are the changes that can be asked for. Nothing was filed. Call again with a template and its values."


class _Wanted(BaseModel):
    """The tool's parameters, checked."""

    model_config = ConfigDict(extra="forbid")

    task_id: int
    template: str = Field(min_length=1)
    values: Dict[str, StrictInt | StrictStr] = Field(default_factory=dict)
    resource: str = Field(min_length=1)
    paths: list[str] = Field(min_length=1)
    pass_if: str = Field(min_length=1)
    window_seconds: int = Field(ge=1, le=MAX_WINDOW_SECONDS)
    blast_radius: str = Field(min_length=1)
    executor_id: Optional[str] = None


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _asker(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Asker:
    """The agent and the person the call is made for; a person who may not ask on the route may not ask here."""
    person, super_admin = params.get("_driving_user_id"), params.get("_driving_super_admin") is True
    if person is not None or super_admin:
        role = role_of_user(db, workspace_id, person, super_admin)
        if role is None or not workspace_has_permission(role, ASKS_PERMISSION):
            raise ChangeProblem(403, NOT_ALLOWED)
    return Asker(user_pk=person, agent_id=params.get("_agent_id"), work=params.get(WORK_PARAM) or {})


def _options(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    now = utc_now()
    here = active_executors(db, workspace_id, now=now)
    if not here:
        return _refused(NONE_HERE)
    return {"success": True, "filed": False, "message": WHAT_THERE_IS, "executors": [option_view(e, now) for e in here]}


def _wanted(params: Mapping[str, Any]) -> Ask:
    """What is asked for, or ``ChangeProblem`` naming the first parameter that is wrong."""
    try:
        said = _Wanted.model_validate({k: v for k, v in params.items() if k not in SERVER_KEYS})
    except ValidationError as exc:
        first = exc.errors()[0]
        raise ChangeProblem(422, f"{'.'.join(str(part) for part in first['loc'])}: {first['msg']}") from exc
    return Ask(params=said.values, option=OPTION, **said.model_dump(exclude={"values"}))


def _propose(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    asker = _asker(db, workspace_id, params)
    change = ask_for_change(db, workspace_id, _wanted(params), asker, now=utc_now())
    db.commit()
    executor = executor_named(db, workspace_id, change.executor_id)
    return {"success": True, "filed": True, "task_id": change.task_id,
            "message": FILED.format(ticket=change.asked["ticket"]), "change": summary_of(db, change, executor, utc_now())}


def _answered(work: Callable[[], Dict[str, Any]], db: Session) -> Dict[str, Any]:
    """What ``work`` answers; a refusal as its sentence, any other failure logged and answered with a fixed one."""
    try:
        return work()
    except ChangeProblem as problem:
        db.rollback()
        return _refused(problem.message)
    except Exception:  # noqa: BLE001 -- logged; the caller reads one sentence that leaks nothing
        logger.exception("[changes] %s failed", ACTION)
        db.rollback()
        return _refused(NOT_FILED)


@by_ticket_number  # PRD-252 R4: takes the ticket as #0042
async def propose_change(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """File a change on a ticket for a person to sign, or say what can be asked for."""
    if not params.get("template"):
        return await run_in_threadpool(_answered, lambda: _options(db, workspace_id), db)
    return await run_in_threadpool(_answered, lambda: _propose(db, workspace_id, params), db)


HANDLERS: Dict[str, Callable] = {ACTION: propose_change}

__all__ = ["ACTION", "HANDLERS", "propose_change"]
