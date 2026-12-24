"""The tool calls of one orchestrator heartbeat turn (``HeartbeatService._orchestrator_tick_llm``).

The tick's model is given the ``platform_execute`` dispatcher and a few first-class platform tools.
Each call runs through ``UnifiedToolExecutor``, the one place that opens the dispatcher into the action
it names, fills a parameter sent under another name and says which one is missing. Before that:

* only a platform action or a built-in module's tool runs here, the two kinds the tick is offered;
* at the levels that only report (``silent``, ``notify``) only an action that reads runs, besides the
  ones that tell the owner what was found (``MAY_REPORT``). The model is told to put the rest in its
  summary.

A call goes into the tick's ``actions_taken`` only when it worked, under the name of the action that ran.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.proactive.heartbeats import DEFAULT_LEVEL
from modules.tools.discovery.check_in_lane import PLATFORM_DISPATCHER, READ_LEVEL, is_a_platform_action
from services.proactive.reads import read_succeeded
from services.tool_turns import BAD_ARGUMENTS, ToolCall, assistant_message, calls_of, shown

logger = logging.getLogger(__name__)

# The levels that let a tick change the workspace; every other level only reports.
ACTING_LEVELS = frozenset({"act_notify", "autonomous"})
# What a level that only reports may still write: the report itself, and at "notify" the note to the owner.
MAY_REPORT: Mapping[str, FrozenSet[str]] = {
    "silent": frozenset({"platform_submit_report"}),
    DEFAULT_LEVEL: frozenset({"platform_submit_report", "platform_send_notification"}),
}
NOT_OFFERED = "{action} is not a tool of the scheduled check, so nothing ran."
ONLY_REPORTS = ("This scheduled check only reports, and {action} would change something, so nothing ran. "
                "Say in your summary what you would do.")
TOOL_FAILED = "The tool failed, so its result is not known. Do not call it again in this check."

MAX_MESSAGES = 10
KEPT_EXCHANGES = 2


def _refused(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def action_of(call: ToolCall) -> Tuple[str, Dict[str, Any]]:
    """The action a call runs and its parameters: the one the dispatcher names, or the tool itself."""
    from modules.tools.execution.params_text import nested_params_decoded
    from modules.tools.sandbox_tools import normalize_platform_execute_params

    arguments = dict(call.arguments or {})
    if call.name != PLATFORM_DISPATCHER:
        return call.name, arguments
    return normalize_platform_execute_params(nested_params_decoded(call.name, arguments))


def why_not(action: str, level: str) -> Optional[str]:
    """Why ``action`` does not run in a tick at ``level``, or None when it does."""
    from modules.tools.discovery import get_action_registry
    from modules.tools.execution.unified_executor import unknown_action_error
    from services.module_host.built_in.tools import is_built_in_tool

    if not is_a_platform_action(action) and not is_built_in_tool(action):
        return NOT_OFFERED.format(action=action or "A call that names no action")
    registry = get_action_registry()
    definition = registry.get(action)
    if definition is None:
        return unknown_action_error(action, registry)
    if level in ACTING_LEVELS or definition.permission_level == READ_LEVEL:
        return None
    if action in MAY_REPORT.get(level, MAY_REPORT[DEFAULT_LEVEL]):
        return None
    return ONLY_REPORTS.format(action=action)


async def _run(db: Session, workspace_id: str, call: ToolCall, level: str) -> Dict[str, Any]:
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    if call.arguments is None:
        return _refused(BAD_ARGUMENTS)
    action, _params = action_of(call)
    refusal = why_not(action, level)
    if refusal:
        return _refused(refusal)
    return await UnifiedToolExecutor(db).execute_tool(
        tool_name=call.name, parameters=call.arguments, workspace_id=UUID(str(workspace_id)))


async def _answer(db: Session, workspace_id: str, call: ToolCall, level: str) -> Dict[str, Any]:
    """The call's result; a call that raised is answered, and the check goes on."""
    from core.database.session_health import rollback_if_aborted

    try:
        return await _run(db, workspace_id, call, level)
    except Exception:  # noqa: BLE001 — the model is told the call failed; the check goes on
        logger.exception("[Heartbeat] Tool %s failed for ws=%s", call.name, workspace_id)
        rollback_if_aborted(db, f"orchestrator heartbeat {call.name}")
        return _refused(TOOL_FAILED)


async def run_tool_turn(db: Session, workspace_id: str, response: Any,
                        level: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run the calls ``response`` made, in order: the messages of this exchange, and the actions that worked."""
    calls = calls_of(response)
    messages, taken = [assistant_message(response, calls)], []
    for call in calls:
        result = await _answer(db, workspace_id, call, level)
        if read_succeeded(result):
            action, params = action_of(call)
            taken.append({"tool": action, "params": params})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": shown(result)})
    return messages, taken


def latest_exchanges(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``messages``, or once they are many, the system and user messages and the last whole exchanges. An
    exchange is the model's turn and the answers to its calls: cut anywhere else, an answer loses its call."""
    if len(messages) <= MAX_MESSAGES:
        return messages
    preamble, exchanges = messages[:2], messages[2:]
    starts = [index for index, message in enumerate(exchanges) if message.get("role") == "assistant"]
    return preamble + exchanges[starts[-KEPT_EXCHANGES]:] if len(starts) > KEPT_EXCHANGES else messages


__all__ = ["ACTING_LEVELS", "MAY_REPORT", "NOT_OFFERED", "ONLY_REPORTS", "TOOL_FAILED", "action_of",
           "latest_exchanges", "run_tool_turn", "why_not"]
