"""PRD-299 wave 2 (US-201): a server key's Playbook tools, on its own turn.

Every Playbook handler that changes something, and the run, carries ``keys_rules(action)``. On any turn but a
server key's it does nothing. On a server key's turn, before the handler:

- the Playbook the call names is one the key may change (``core.security.playbook_key_targets``: the
  workspace's own, never a system Playbook); any other answers in the handler's own words for a Playbook that
  is not there, so another workspace's and a protected one read the same as none;
- what is the owner's is refused, and what a key sends is bounded (``playbook_key_fields``).

After a handler that succeeded, on a server key's turn:

- what it made is recorded as the key's: a Playbook it creates is ``created_by`` the key (``sdk:<key id>``,
  ``server_key_principal``), with no user (``created_by_user_id`` stays empty); a timer it sets names the key
  in its ``schedule_config`` (``set_by``). Every change is also the key's row in the tool log (US-104);
- the change is committed. The key's call runs on a session of its own that is closed after it
  (``services/mcp_server/runner.py``); the handlers flush and leave the commit to their caller;
- a delete's answer says what went with the Playbook (``what_a_delete_takes``, which the person a key's
  delete waits on can be shown too).

The run (platform_execute_playbook) is ``playbook_run_launch``'s; only its ``wait_for_me: false`` is refused
here. platform_delete_playbook and platform_schedule_playbook wait for a person on a key's call (PRD-299
section 5.5); these rules hold when they run.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from modules.tools.discovery import playbook_key_fields as fields

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Rule = Callable[[Any, Any, Dict[str, Any]], Optional[Dict[str, Any]]]

CREATE, UPDATE = "platform_create_playbook", "platform_update_playbook"
ADD_STEP, UPDATE_STEP, DELETE_STEP = ("platform_add_playbook_step", "platform_update_playbook_step",
                                      "platform_delete_playbook_step")
DELETE, SCHEDULE, RUN = "platform_delete_playbook", "platform_schedule_playbook", "platform_execute_playbook"

PLAYBOOK_NOT_FOUND = "Playbook not found"
# platform_delete_playbook's own words for a Playbook that is not there (handlers_playbooks.delete_playbook).
NO_PLAYBOOK_NUMBERED = ("No playbook #{said} in this workspace — nothing was deleted. "
                        "List them (platform_list_playbooks) for the right id.")
NO_PLAYBOOK_CALLED = ("No playbook is called '{said}' in this workspace — nothing was deleted. "
                      "List them (platform_list_playbooks) and delete by playbook_id.")
SET_BY = "set_by"  # in a timer's schedule_config: the key that set it
TOOK_WITH_IT = "took_with_it"  # in a key's delete answer: what went with the Playbook
DELETE_TAKES = ("Deleting Playbook '{name}' deletes its {runs} run{s} and their results, its timer, its trigger "
                "subscriptions and the memories its steps kept. Its cards stay on the board.")

_OWNERS_ON_UPDATE = ("execution_config", "schedule_config", fields.WAIT_FOR_ME)


def keys_rules(action: str) -> Callable[[Handler], Handler]:
    """Wrap a Playbook handler with what a server key's call of ``action`` may do (see the module)."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn():
                return await handler(db, workspace_id, params)
            return await _on_the_keys_turn(action, handler, db, workspace_id, dict(params or {}))
        return wrapped
    return decorate


async def _on_the_keys_turn(action: str, handler: Handler, db: Any, workspace_id: Any,
                            params: Dict[str, Any]) -> Dict[str, Any]:
    """The rule for ``action``, then the handler; what it made recorded as the key's and committed."""
    from core.security.surface import server_key_principal

    refusal = refused_by_the_keys_rule(action, db, workspace_id, params)
    if refusal is not None:
        logger.info("[prd299-playbooks] %s refused %s: %s", server_key_principal(), action, refusal.get("error"))
        return refusal
    takes = what_a_delete_takes(db, workspace_id, params) if action == DELETE else None
    out = await handler(db, workspace_id, params)
    if isinstance(out, dict) and out.get("success") is True:
        _RECORDS.get(action, _nothing_more)(db, workspace_id, out)
        db.commit()
        return {**out, TOOK_WITH_IT: takes} if takes else out
    return out


def refused_by_the_keys_rule(action: str, db: Any, workspace_id: Any,
                             params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call of ``action`` does not run, by its rule; None when it may. The handler's wrapper asks
    it, and so does the check made before a person is asked (``modules.tools.execution.key_pre_ask``), so
    nobody is asked about a call the rule refuses."""
    return _RULES[action](db, workspace_id, dict(params or {}))


def what_a_delete_takes(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """What deleting the Playbook the call names takes with it, in a sentence; None when it names none
    the key may change. For the key's answer, and for the person a key's delete waits on."""
    from core.models.core import RecipeExecution, WorkflowTemplate

    if not _all_the_keys(db, workspace_id, params):
        return None
    named = _named_by(db, workspace_id, params)[0]
    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == named,
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is None:
        return None
    runs = db.query(RecipeExecution).filter(RecipeExecution.recipe_id == playbook.id,
                                            RecipeExecution.workspace_id == workspace_id).count()
    return DELETE_TAKES.format(name=playbook.name, runs=runs, s="" if runs == 1 else "s")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _first(*problems: Optional[str]) -> Optional[Dict[str, Any]]:
    said = next((problem for problem in problems if problem), None)
    return _failed(said) if said else None


def _the_keys_playbook(db: Any, workspace_id: Any, playbook_id: Any) -> Optional[Any]:
    """The Playbook ``playbook_id`` names, when the key may change it; else None."""
    from core.models.core import WorkflowTemplate
    from core.security.playbook_key_targets import key_may_change, playbook_number

    if not key_may_change(db, workspace_id, playbook_id):
        return None
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.id == playbook_number(playbook_id),
                                             WorkflowTemplate.workspace_id == workspace_id).first()


def _create(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return _first(fields.owners_field(params, (fields.WAIT_FOR_ME,)), fields.bounds_problem(params))


def _update(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if _the_keys_playbook(db, workspace_id, params.get("playbook_id")) is None:
        return _failed(PLAYBOOK_NOT_FOUND)
    return _first(fields.owners_field(params, _OWNERS_ON_UPDATE), fields.bounds_problem(params))


def _add_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    playbook = _the_keys_playbook(db, workspace_id, params.get("playbook_id"))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND)
    return _first(fields.bounds_problem(params), fields.too_many_steps(list(playbook.steps or [])),
                  fields.agent_problem(db, workspace_id, params.get("agent_id")))


def _stored_step(playbook: Any, index: Any) -> Optional[Any]:
    """The stored step at ``index`` (a whole number: ``fields.step_index_problem`` refuses any other first), or
    None when it is past the Playbook's steps (the handler answers then)."""
    steps: List[Any] = list(playbook.steps or [])
    if type(index) is not int or not 0 <= index < len(steps):
        return None
    return steps[index]


def _update_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    playbook = _the_keys_playbook(db, workspace_id, params.get("playbook_id"))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND)
    step = _stored_step(playbook, params.get("step_index"))
    current = str(step.get("prompt_template") or "") if isinstance(step, dict) else ""
    return _first(fields.step_index_problem(params.get("step_index")),
                  fields.owners_field(params, (fields.REVIEW_GATE,)),
                  fields.kept_step_problem(db, step, params.get("step_index")),
                  fields.bounds_problem(params), fields.edited_prompt_problem(current, params),
                  fields.agent_problem(db, workspace_id, params.get("agent_id")))


def _delete_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    playbook = _the_keys_playbook(db, workspace_id, params.get("playbook_id"))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND)
    not_a_number = fields.step_index_problem(params.get("step_index"))
    if not_a_number:
        return _failed(not_a_number)
    step = _stored_step(playbook, params.get("step_index"))
    is_a_gate = isinstance(step, dict) and bool(step.get(fields.REVIEW_GATE))
    return _failed(fields.GATE_STEP.format(index=params.get("step_index"))) if is_a_gate else None


def _named_by(db: Any, workspace_id: Any, params: Dict[str, Any]) -> List[Any]:
    """The ids of the Playbooks the call could mean: its playbook_id, else each its playbook_name matches."""
    from core.security.playbook_key_targets import playbook_number
    from modules.tools.discovery.playbook_lookup import playbooks_called

    said = params.get("playbook_id")
    if playbook_number(said) is not None:
        return [said]
    name = params.get("playbook_name") or (said if isinstance(said, str) else None)
    return [found.id for found in playbooks_called(db, workspace_id, name)] if name and str(name).strip() else []


def _all_the_keys(db: Any, workspace_id: Any, params: Dict[str, Any]) -> bool:
    """Whether every Playbook the call could mean is one the key may change (and it means one)."""
    from core.security.playbook_key_targets import key_may_change

    named = _named_by(db, workspace_id, params)
    return bool(named) and all(key_may_change(db, workspace_id, ident) for ident in named)


def _delete(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if _all_the_keys(db, workspace_id, params):
        return None
    said = params.get("playbook_id")
    if said not in (None, ""):
        return _failed(NO_PLAYBOOK_NUMBERED.format(said=said))
    name = params.get("playbook_name")
    return _failed(NO_PLAYBOOK_CALLED.format(said=name)) if name else None


def _schedule(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from core.security.playbook_key_targets import playbook_number
    from modules.tools.discovery.timer_target import NOT_FOUND

    number, named = params.get("playbook_id"), params.get("playbook_id") or params.get("playbook_name")
    if named not in (None, "") and not _all_the_keys(db, workspace_id, params):
        said = f"#{number}" if playbook_number(number) is not None else f"called '{str(named).strip()}'"
        return _failed(NOT_FOUND.format(said=said))
    return _first(fields.owners_field(params, (fields.WAIT_FOR_ME,)),
                  fields.timer_too_often(params.get("cron_expression")))


def _run(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return _first(fields.owners_field(params, (fields.WAIT_FOR_ME,)))


_RULES: Dict[str, Rule] = {CREATE: _create, UPDATE: _update, ADD_STEP: _add_step, UPDATE_STEP: _update_step,
                           DELETE_STEP: _delete_step, DELETE: _delete, SCHEDULE: _schedule, RUN: _run}


def _nothing_more(db: Any, workspace_id: Any, out: Dict[str, Any]) -> None:
    """Most changes are recorded in the tool log alone: the Playbook has no column naming who changed it."""


def _created_by_the_key(db: Any, workspace_id: Any, out: Dict[str, Any]) -> None:
    """The Playbook the key made names the key as its maker, and no person."""
    from core.models.core import WorkflowTemplate
    from core.security.surface import server_key_principal

    made = (out.get("playbook") or {}).get("id")
    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == made,
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is not None:
        playbook.created_by = server_key_principal()
        playbook.created_by_user_id = None
        db.flush()


def _timer_set_by_the_key(db: Any, workspace_id: Any, out: Dict[str, Any]) -> None:
    """The timer the key set names the key (a new dict: the stored one is never edited in place)."""
    from core.models.core import WorkflowTemplate
    from core.security.surface import server_key_principal

    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == out.get("playbook_id"),
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is not None and isinstance(playbook.schedule_config, dict):
        playbook.schedule_config = {**playbook.schedule_config, SET_BY: server_key_principal()}
        db.flush()


_RECORDS = {CREATE: _created_by_the_key, SCHEDULE: _timer_set_by_the_key}


__all__ = ["ADD_STEP", "CREATE", "DELETE", "DELETE_STEP", "DELETE_TAKES", "NO_PLAYBOOK_CALLED",
           "NO_PLAYBOOK_NUMBERED", "PLAYBOOK_NOT_FOUND", "RUN", "SCHEDULE", "SET_BY", "TOOK_WITH_IT", "UPDATE",
           "UPDATE_STEP", "keys_rules", "refused_by_the_keys_rule", "what_a_delete_takes"]
