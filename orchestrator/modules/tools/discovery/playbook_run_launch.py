"""The row a Playbook run started from a tool gets, and how a server key's run is recorded (PRD-299 wave 2).

platform_execute_playbook's handler (``handlers_playbooks.execute_playbook``) finds the Playbook, checks the
run's inputs and launches the run through the engine. The run's row comes from here, after the workspace's
concurrency guard (a run over its limit is not started):

- **Auto's, an agent's or a widget's turn**, as before: the run is the tool's (``triggered_by``
  platform_action), a widget turn's origin is stamped on it (F155), and a watch reports the run back to the
  chat that asked (PRD-204 S9);
- **a server key's turn**, as the key's own REST route records it (``POST /api/workflow-recipes/{id}/execute``,
  ``api.playbook_run_start``, PRD-274), by calling that route's functions: only a Playbook the workspace owns
  (``owner_type`` workspace) starts; a declared default fills a missing input (``with_defaults``); the row is
  ``triggered_by`` api_key and names the key in its metadata (``KEY_RUN_METADATA``), which
  ``services.key_limits`` counts against the key's tokens a minute and ``services.playbook_given`` reads so the
  key's inputs are never the owner's words; the Playbook's use is counted; the run's card is made. No watch is
  made: a key has no chat to report to. The handler launches it as the workspace's own
  (``core.security.surface.as_the_workspaces_own``), so its steps carry no mark.

The answer names the run's card by number for a key only when it reads the board too (tasks:read), as a
key's read of a run does (PRD-299 section 5.4).
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

TOOL_RUN = "platform_action"
WORKSPACE_PLAYBOOK = "workspace"
PLAYBOOK_NOT_FOUND = "Playbook not found"
INPUTS_ECHO_CHARS = 400  # F182: how much of a run's stored inputs the answer repeats back
WATCH_INPUTS_CHARS = 400  # how much of a run's inputs its watch's criteria quote
WATCH_TITLE_CHARS = 80


@dataclass(frozen=True)
class NewRun:
    """A run's row, made and committed, and the inputs it runs with."""

    execution: Any
    input_data: Dict[str, Any]


async def new_run(db: Any, workspace_id: Any, playbook: Any, input_data: Dict[str, Any],
                  params: Dict[str, Any]) -> Tuple[Optional[NewRun], Optional[Dict[str, Any]]]:
    """The run's row (see the module), or why no run starts: a key's turn and a Playbook the workspace does
    not own, or the workspace at its limit of runs."""
    from core.security.surface import server_key_principal, server_key_turn

    a_key = server_key_turn()
    if a_key and (getattr(playbook, "owner_type", None) != WORKSPACE_PLAYBOOK or not server_key_principal()):
        return None, {"success": False, "error": PLAYBOOK_NOT_FOUND}
    refused = await _at_its_limit(db, workspace_id)
    if refused is not None:
        return None, refused
    if a_key:
        return _a_keys_run(db, workspace_id, playbook, input_data), None
    return _a_tools_run(db, workspace_id, playbook, input_data, params), None


async def _at_its_limit(db: Any, workspace_id: Any) -> Optional[Dict[str, Any]]:
    """The answer when the workspace is at capacity, else None. It says ``success`` False, which is how a
    call that did nothing is known: the owner's single-use yes is given back, and no receipt says it ran."""
    from services.concurrency_guard import check_concurrency

    concurrency = await check_concurrency(workspace_id, db)
    if concurrency.allowed:
        return None
    logger.warning("[PlatformExecutor] Concurrency limit reached for workspace %s: %s",
                   workspace_id, concurrency.reason)
    return {"success": False, "status": "error", "error": concurrency.refusal}


def keys_context(workspace_id: Any) -> Any:
    """The caller the key's REST route sees for this key (``core.auth.server_key_gate.is_server_key``): its
    workspace and its principal, ``sdk:<key id>``, with no person."""
    from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE
    from core.security.surface import server_key_principal

    return SimpleNamespace(workspace_id=workspace_id, auth_type=SDK_KEY_AUTH_TYPE,
                           user=SimpleNamespace(id=server_key_principal(), email=None))


def _a_keys_run(db: Any, workspace_id: Any, playbook: Any, given: Dict[str, Any]) -> NewRun:
    """The key's run, recorded by the REST route's own function (``start_run_row``), which commits the row,
    counts the Playbook's use and makes the run's card."""
    from api.playbook_run_start import start_run_row
    from core.models.core import RecipeExecution
    from core.services.playbook_inputs import contract_of, with_defaults

    input_data = with_defaults(contract_of(playbook), given)
    execution_id = start_run_row(db, keys_context(workspace_id), playbook, input_data, None)
    execution = db.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id,
                                                 RecipeExecution.workspace_id == workspace_id).first()
    return NewRun(execution=execution, input_data=input_data)


def _a_tools_run(db: Any, workspace_id: Any, playbook: Any, input_data: Dict[str, Any],
                 params: Dict[str, Any]) -> NewRun:
    """The tool's run. F155: a run a widget turn starts records the turn's origin, and its steps run under it
    (api.recipe_executor). Committed before the launch: the run opens a session of its own."""
    from core.models.core import RecipeExecution
    from core.security.surface import stamp_origin

    execution = RecipeExecution(
        execution_id=f"exec-{uuid.uuid4().hex[:12]}",
        recipe_id=playbook.id,
        workspace_id=workspace_id,
        status="pending",
        input_data=input_data,
        triggered_by=TOOL_RUN,
        execution_metadata=stamp_origin(None) or None,
    )
    db.add(execution)
    db.commit()
    _watch_it(db, workspace_id, playbook, execution.execution_id, input_data, params)
    return NewRun(execution=execution, input_data=input_data)


def _watch_criteria(playbook: Any, input_data: Dict[str, Any]) -> str:
    criteria = f"Playbook '{playbook.name}' completes and delivers its expected output."
    if not input_data:
        return criteria
    try:
        return criteria + f" Inputs: {json.dumps(input_data, default=str)[:WATCH_INPUTS_CHARS]}"
    except (TypeError, ValueError):
        return criteria


def _watch_it(db: Any, workspace_id: Any, playbook: Any, execution_id: str, input_data: Dict[str, Any],
              params: Dict[str, Any]) -> None:
    """PRD-204 S9 (Q1): a run a tool starts gets a run_and_report watch by default (workspace setting
    watch_auto_create, default on). Fail-soft by contract, committed separately after the run's row, so a
    watch problem never stops the launch."""
    try:
        from modules.tools.discovery.handlers_watches import _origin_chat_id, auto_create_watch

        agent = str(params.get("_agent_id") or "")
        watch = auto_create_watch(
            db, workspace_id, target_type="playbook_execution", target_id=execution_id,
            title=f"Watch: {playbook.name[:WATCH_TITLE_CHARS]}", origin_chat_id=_origin_chat_id(params),
            success_criteria=_watch_criteria(playbook, input_data),
            created_by=(str(params.get("_created_by")) if params.get("_created_by") else None),
            owner_agent_id=int(agent) if agent.isdigit() else None,
        )
        if watch is not None:
            db.commit()
    except Exception:  # noqa: BLE001 — fail-soft by contract: logged, and the launch goes on
        db.rollback()
        logger.warning("[PlatformExecutor] watch auto-create commit failed for %s -- launch unaffected",
                       execution_id, exc_info=True)


def _inputs_text(input_data: Dict[str, Any]) -> str:
    """A run's stored inputs as the caller is told them: ``none`` when empty."""
    if not input_data:
        return "none"
    text = json.dumps(input_data, default=str, ensure_ascii=False)
    return text if len(text) <= INPUTS_ECHO_CHARS else text[:INPUTS_ECHO_CHARS] + "…"


def run_started(db: Any, playbook: Any, execution_id: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
    """The answer to a run that started. F182 (night 6): the run's inputs, as stored, go back to the caller
    (run 207 started with none, and Auto told the owner it was running for Gull & Anchor)."""
    answer = {
        "success": True,
        "execution_id": execution_id,
        "playbook_id": playbook.id,
        "playbook_name": playbook.name,
        "status": "pending",
        "input_data": input_data,
        "message": (f"Playbook '{playbook.name}' triggered with inputs: {_inputs_text(input_data)}. "
                    f"Track with execution_id: {execution_id}"),
    }
    return {**answer, **_its_card_for_a_key(db, playbook, execution_id)}


def _its_card_for_a_key(db: Any, playbook: Any, execution_id: str) -> Dict[str, Any]:
    """On a server key's turn whose key reads the board, the run's card by its id and number, as the REST
    route answers (``api.playbook_run_start.run_started``); nothing on any other turn (``says_the_run_card``
    numbers it there, except on a key's turn)."""
    from core.auth.scopes import TASKS_READ
    from core.security.surface import key_reads

    if not key_reads(TASKS_READ):
        return {}
    from api.playbook_run_start import run_started as rest_answer

    said = rest_answer(db, playbook, execution_id)
    return {"task_id": said["task_id"], "number": said["number"]}


__all__ = ["NewRun", "keys_context", "new_run", "run_started"]
