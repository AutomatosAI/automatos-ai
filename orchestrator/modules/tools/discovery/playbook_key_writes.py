"""PRD-299 wave 2 (US-201): a server key's Playbook tools, on its own turn.

Every Playbook handler that changes something, and the run, carries ``keys_rules(action)``. On any turn but a
server key's it does nothing. On a server key's turn, before the handler:

- the Playbook the call names is read one way. A ``playbook_id`` the call sends is a whole number or a string
  of the digits 0 to 9 and nothing else (``playbook_key_targets.playbook_number``); any other form answers as
  a Playbook that is not there. When an id is sent, the rule judges that id alone, never the call's
  ``playbook_name``. When only a name is sent, the rule finds it with the handler's own lookup. Either way the
  handler is given a copy of the call with ``playbook_id`` that number and no ``playbook_name``, so it acts
  on the Playbook the rule judged and on no other;
- that Playbook is one the key may change (``core.security.playbook_key_targets``: the workspace's own, never
  a system Playbook); any other answers in the handler's own words for a Playbook that is not there, so
  another workspace's and a protected one read the same as none. A run is judged on the Playbook its handler
  loads (``playbook_run_launch``), so only the form of its id is checked here;
- what is the owner's is refused, what a key sends is bounded, and a key's add or move leaves every review
  step with the same steps before it (``playbook_key_fields``).

After the handler, on a server key's turn:

- what it made is recorded as the key's: a Playbook it creates is ``created_by`` the key (``sdk:<key id>``,
  ``server_key_principal``), with no user (``created_by_user_id`` stays empty); a timer it sets names the key
  in its ``schedule_config`` (``set_by``), and a Playbook whose words or steps it changes names it in its
  ``changelog`` (``services.key_work_marks``). Every change is also the key's row in the tool log (US-104);
- the change is committed. The key's call runs on a session of its own that is closed after it
  (``services/mcp_server/runner.py``); the handlers flush and leave the commit to their caller;
- a delete's answer says what went with the Playbook (``what_a_delete_takes``, which the person a key's
  delete waits on can be shown too);
- where the handler's answer would carry an error's own text (a timer the scheduler did not take), the key
  reads a fixed sentence and the text goes to the log.

platform_delete_playbook and platform_schedule_playbook wait for a person on a key's call (PRD-299 section
5.5). Their rules are read before anybody is asked (``refused_by_the_keys_rule``) and again when the call runs.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from modules.tools.discovery import playbook_key_fields as fields

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
# (the refusal, or None; the parameters the handler is given)
Judged = Tuple[Optional[Dict[str, Any]], Dict[str, Any]]
Rule = Callable[[Any, Any, Dict[str, Any]], Judged]

CREATE, UPDATE = "platform_create_playbook", "platform_update_playbook"
ADD_STEP, UPDATE_STEP, DELETE_STEP = ("platform_add_playbook_step", "platform_update_playbook_step",
                                      "platform_delete_playbook_step")
DELETE, SCHEDULE, RUN = "platform_delete_playbook", "platform_schedule_playbook", "platform_execute_playbook"

PLAYBOOK_ID, PLAYBOOK_NAME = "playbook_id", "playbook_name"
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
# How the handler's answer begins where it carries an error's own text (handlers_playbooks: a timer the
# scheduler did not take). A delete's clean-up notes are fixed sentences for every caller
# (playbook_delete_cleanup).
SCHEDULING_FAILED = "scheduling failed"
# What a key reads in its place.
TIMER_NOT_SET = "The timer could not be set. The details are in the server's log."

_CHANGES_THE_WORK = frozenset({UPDATE, ADD_STEP, UPDATE_STEP, DELETE_STEP})
_OWNERS_ON_UPDATE = ("execution_config", "schedule_config", fields.WAIT_FOR_ME)


def keys_rules(action: str) -> Callable[[Handler], Handler]:
    """Wrap a Playbook handler with what a server key's call of ``action`` may do (see the module)."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn():
                return _changed_by_the_person(db, workspace_id, action, params, await handler(db, workspace_id, params))
            return await _on_the_keys_turn(action, handler, db, workspace_id, dict(params or {}))
        return wrapped
    return decorate


async def _on_the_keys_turn(action: str, handler: Handler, db: Any, workspace_id: Any,
                            params: Dict[str, Any]) -> Dict[str, Any]:
    """The rule for ``action``, then the handler on the call the rule judged; what it made recorded as the
    key's and committed."""
    from core.security.surface import server_key_principal

    refusal, call = _RULES[action](db, workspace_id, params)
    if refusal is not None:
        logger.info("[prd299-playbooks] %s refused %s: %s", server_key_principal(), action, refusal.get("error"))
        return refusal
    takes = what_a_delete_takes(db, workspace_id, call) if action == DELETE else None
    out = _as_a_key_reads_it(await handler(db, workspace_id, call))
    if isinstance(out, dict) and out.get("success") is True:
        _RECORDS.get(action, _nothing_more)(db, workspace_id, out)
        _changed_by_the_key(db, workspace_id, action, call)
        db.commit()
        return {**out, TOOK_WITH_IT: takes} if takes else out
    return out


def refused_by_the_keys_rule(action: str, db: Any, workspace_id: Any,
                             params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call of ``action`` does not run, by its rule; None when it may. The handler's wrapper asks
    it, and so does the check made before a person is asked (``modules.tools.execution.key_pre_ask``), so
    nobody is asked about a call the rule refuses."""
    return _RULES[action](db, workspace_id, dict(params or {}))[0]


def what_a_delete_takes(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """What deleting the Playbook the call names takes with it, in a sentence; None when it names none
    the key may change. For the key's answer, and for the person a key's delete waits on."""
    from core.models.core import RecipeExecution, WorkflowTemplate

    refusal, call = _delete(db, workspace_id, dict(params or {}))
    named = call.get(PLAYBOOK_ID) if refusal is None else None
    if type(named) is not int:
        return None
    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == named,
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is None:
        return None
    runs = db.query(RecipeExecution).filter(RecipeExecution.recipe_id == playbook.id,
                                            RecipeExecution.workspace_id == workspace_id).count()
    return DELETE_TAKES.format(name=playbook.name, runs=runs, s="" if runs == 1 else "s")


def _as_a_key_reads_it(out: Any) -> Any:
    """The handler's answer with an error's own text replaced by a fixed sentence (see the module); the text
    goes to the log. A new dict; any other answer as it was."""
    if not isinstance(out, dict):
        return out
    error = out.get("error")
    if isinstance(error, str) and error.startswith(SCHEDULING_FAILED):
        logger.warning("[prd299-playbooks] a key's timer was not set: %s", error)
        return {**out, "error": TIMER_NOT_SET}
    return out


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _first(*problems: Optional[str]) -> Optional[Dict[str, Any]]:
    said = next((problem for problem in problems if problem), None)
    return _failed(said) if said else None


def _id_sent(params: Dict[str, Any]) -> bool:
    """Whether the call sends a ``playbook_id`` at all (anything but none and "")."""
    said = params.get(PLAYBOOK_ID)
    return said is not None and not (isinstance(said, str) and said == "")


def _said(value: Any) -> str:
    """A value the key sent, as its answer repeats it."""
    return str(value)[:fields.SAID_CHARS]


def _on(params: Dict[str, Any], number: int) -> Dict[str, Any]:
    """A copy of the call naming Playbook ``number`` by its id alone."""
    return {**{key: value for key, value in params.items() if key != PLAYBOOK_NAME}, PLAYBOOK_ID: number}


def _the_keys_playbook(db: Any, workspace_id: Any, playbook_id: Any) -> Optional[Any]:
    """The Playbook ``playbook_id`` names, when the key may change it; else None (an id in any other form
    included)."""
    from core.models.core import WorkflowTemplate
    from core.security.playbook_key_targets import key_may_change, playbook_number

    if not key_may_change(db, workspace_id, playbook_id):
        return None
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.id == playbook_number(playbook_id),
                                             WorkflowTemplate.workspace_id == workspace_id).first()


def _create(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    return _first(fields.owners_field(params, (fields.WAIT_FOR_ME,)), fields.bounds_problem(params)), params


def _update(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    playbook = _the_keys_playbook(db, workspace_id, params.get(PLAYBOOK_ID))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND), params
    refusal = _first(fields.owners_field(params, _OWNERS_ON_UPDATE), fields.bounds_problem(params))
    return refusal, _on(params, playbook.id)


def _add_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    playbook = _the_keys_playbook(db, workspace_id, params.get(PLAYBOOK_ID))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND), params
    steps = list(playbook.steps or [])
    order_problem = fields.add_order_problem(params)
    return _first(fields.bounds_problem(params), fields.too_many_steps(steps), order_problem,
                  None if order_problem else fields.added_before_a_review(steps, params),
                  fields.agent_problem(db, workspace_id, params.get("agent_id"))), _on(params, playbook.id)


def _stored_step(playbook: Any, index: Any) -> Optional[Any]:
    """The stored step at ``index`` (a whole number: ``fields.step_index_problem`` refuses any other first), or
    None when it is past the Playbook's steps (the handler answers then)."""
    steps: List[Any] = list(playbook.steps or [])
    if type(index) is not int or not 0 <= index < len(steps):
        return None
    return steps[index]


def _update_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    playbook = _the_keys_playbook(db, workspace_id, params.get(PLAYBOOK_ID))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND), params
    index = params.get("step_index")
    step = _stored_step(playbook, index)
    current = str(step.get("prompt_template") or "") if isinstance(step, dict) else ""
    moved = fields.moved_across_a_review(list(playbook.steps or []), index, params.get("order")) if step else None
    return _first(fields.step_index_problem(index), fields.owners_field(params, (fields.REVIEW_GATE,)),
                  fields.kept_step_problem(db, step, index), moved,
                  fields.bounds_problem(params), fields.edited_prompt_problem(current, params),
                  fields.agent_problem(db, workspace_id, params.get("agent_id"))), _on(params, playbook.id)


def _delete_step(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    playbook = _the_keys_playbook(db, workspace_id, params.get(PLAYBOOK_ID))
    if playbook is None:
        return _failed(PLAYBOOK_NOT_FOUND), params
    not_a_number = fields.step_index_problem(params.get("step_index"))
    if not_a_number:
        return _failed(not_a_number), params
    step = _stored_step(playbook, params.get("step_index"))
    is_a_gate = isinstance(step, dict) and bool(step.get(fields.REVIEW_GATE))
    refusal = _failed(fields.GATE_STEP.format(index=params.get("step_index"))) if is_a_gate else None
    return refusal, _on(params, playbook.id)


def _all_the_keys(db: Any, workspace_id: Any, ids: List[Any]) -> bool:
    """Whether the call names Playbooks and every one is one the key may change."""
    from core.security.playbook_key_targets import key_may_change

    return bool(ids) and all(key_may_change(db, workspace_id, ident) for ident in ids)


def _delete(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    """By its id alone when one is sent; else by name, found as the handler finds it (``_playbooks_called``:
    the name exactly, trimmed, any case). Several namesakes go on to the handler, which deletes none of them."""
    from core.security.playbook_key_targets import key_may_change, playbook_number
    from modules.tools.discovery.handlers_playbooks import _playbooks_called

    if _id_sent(params):
        number = playbook_number(params[PLAYBOOK_ID])
        if number is None or not key_may_change(db, workspace_id, number):
            return _failed(NO_PLAYBOOK_NUMBERED.format(said=_said(params[PLAYBOOK_ID]))), params
        return None, _on(params, number)
    name = params.get(PLAYBOOK_NAME)
    if not name:
        return None, params  # the handler asks for one
    found = [match.id for match in _playbooks_called(db, workspace_id, name)]
    if not _all_the_keys(db, workspace_id, found):
        return _failed(NO_PLAYBOOK_CALLED.format(said=name)), params
    return None, (_on(params, found[0]) if len(found) == 1 else params)


def _schedule(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    """The timer's Playbook (by its id alone, or by name as the timer's own lookup finds it), then the owner's
    check and the bound on how often a key's timer fires."""
    from core.security.playbook_key_targets import key_may_change, playbook_number
    from modules.tools.discovery.timer_target import NOT_FOUND

    if _id_sent(params):
        number = playbook_number(params[PLAYBOOK_ID])
        if number is None or not key_may_change(db, workspace_id, number):
            return _failed(NOT_FOUND.format(said=f"#{_said(params[PLAYBOOK_ID])}")), params
        call: Dict[str, Any] = _on(params, number)
    else:
        refusal, call = _timer_named(db, workspace_id, params)
        if refusal is not None:
            return refusal, params
    return _first(fields.owners_field(call, (fields.WAIT_FOR_ME,)),
                  fields.timer_too_often(call.get("cron_expression"))), call


def _timer_named(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    """A timer named by its Playbook's name: the Playbook the handler's own lookup (``timer_target.target``)
    finds, when the key may change it. Where that lookup picks none (several equally likely), the handler
    refuses and lists them; the call goes on only when every one is the key's."""
    from core.security.playbook_key_targets import key_may_change
    from modules.tools.discovery.playbook_lookup import playbooks_called
    from modules.tools.discovery.timer_off import is_off
    from modules.tools.discovery.timer_target import NOT_FOUND, target

    name = params.get(PLAYBOOK_NAME)
    if not name:
        return None, params  # the handler asks for one
    playbook, refusal, _why = target(db, workspace_id, params, is_off(params.get("enabled")))
    if refusal is not None:
        return refusal, params
    not_the_keys = _failed(NOT_FOUND.format(said=f"called '{str(name).strip()}'"))
    if playbook is not None:
        return (None, _on(params, playbook.id)) if key_may_change(db, workspace_id, playbook.id) else (
            not_the_keys, params)
    found = [match.id for match in playbooks_called(db, workspace_id, name)]
    return (None, params) if _all_the_keys(db, workspace_id, found) else (not_the_keys, params)


def _run(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    """The run's id in the one form the rules read, handed over as a number; the Playbook itself is judged on
    the row the handler loads (``playbook_run_launch.new_run``)."""
    from core.security.playbook_key_targets import playbook_number

    call = params
    if _id_sent(params):
        number = playbook_number(params[PLAYBOOK_ID])
        if number is None:
            return _failed(PLAYBOOK_NOT_FOUND), params
        call = _on(params, number)
    return _first(fields.owners_field(call, (fields.WAIT_FOR_ME,))), call


_RULES: Dict[str, Rule] = {CREATE: _create, UPDATE: _update, ADD_STEP: _add_step, UPDATE_STEP: _update_step,
                           DELETE_STEP: _delete_step, DELETE: _delete, SCHEDULE: _schedule, RUN: _run}


def _nothing_more(db: Any, workspace_id: Any, out: Dict[str, Any]) -> None:
    """What a change records beside the tool log is ``_changed_by_the_key``'s."""


def _changed_by_the_key(db: Any, workspace_id: Any, action: str, call: Dict[str, Any]) -> None:
    """The Playbook whose words or steps the key changed names the key in its changelog (PRD-300 §5.9)."""
    from core.models.core import WorkflowTemplate
    from core.security.surface import server_key_principal
    from services.key_work_marks import mark_playbook_changed

    principal = server_key_principal()
    if action not in _CHANGES_THE_WORK or not principal:
        return
    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == call.get(PLAYBOOK_ID),
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is not None:
        mark_playbook_changed(playbook, principal, action)
        db.flush()


def _changed_by_the_person(db: Any, workspace_id: Any, action: str, params: Dict[str, Any], out: Any) -> Any:
    """``out``, once the Playbook whose words or steps a person's chat changed names that person in its changelog
    (PRD-300 §5.9, ``services.key_work_marks``); committed. Nothing for a change that failed, one that changed no
    words or steps, or a call made for nobody."""
    from core.models.core import WorkflowTemplate
    from services.key_work_marks import mark_playbook_changed_by, words_the_playbook

    call = params or {}
    person = call.get("_driving_user_id")
    given = {name for name, value in call.items() if value is not None}
    words = action != UPDATE or words_the_playbook(given)
    if action not in _CHANGES_THE_WORK or not person or not words or not _succeeded(out):
        return out
    playbook = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == call.get(PLAYBOOK_ID),
                                                 WorkflowTemplate.workspace_id == workspace_id).first()
    if playbook is not None:
        mark_playbook_changed_by(playbook, person, action)
        db.commit()
    return out


def _succeeded(out: Any) -> bool:
    return isinstance(out, dict) and out.get("success") is True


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
           "NO_PLAYBOOK_NUMBERED", "PLAYBOOK_NOT_FOUND", "RUN", "SCHEDULE", "SCHEDULING_FAILED", "SET_BY",
           "TIMER_NOT_SET", "TOOK_WITH_IT", "UPDATE",
           "UPDATE_STEP", "keys_rules", "refused_by_the_keys_rule", "what_a_delete_takes"]
