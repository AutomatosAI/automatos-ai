"""PRD-290 §5.3 (US-104): the agent a module-record tool's call is made by, from the server only.

A record write's audit row names the agent that wrote it (``handlers_module_records._writer``). That agent comes
from the server, never from the call's parameters: ``exec_platform`` strips the model's ``_agent_id`` and
``_agent_name`` before the executor, but other paths (the heartbeat, a check-in, a harness) hand
``PlatformActionExecutor.execute`` the model's parameters as written. So for the four record tools:

* ``exec_platform`` records the runtime's agent in the call's server context (``CALLING_AGENT_KEY``), beside the
  person the call is made for (``with_calling_agent``);
* the executor strips ``_agent_id`` and ``_agent_name`` from the call and puts back only the agent the server
  context names (``CALLING_AGENT_KEY``, or a check-in's ``check_in_agent_id``), as a whole number
  (``agent_of_the_call``). A call whose context names none carries no agent.

The handler reads the agent's name from the database, in the call's workspace, never from a parameter.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from modules.tools.discovery.check_in_lane import AGENT_KEY as CHECK_IN_AGENT_KEY

RECORD_TOOLS = frozenset({
    "platform_list_module_records", "platform_get_module_record",
    "platform_create_module_record", "platform_change_module_record",
})
CALLING_AGENT_KEY = "calling_agent_id"
AGENT_PARAM = "_agent_id"
AGENT_PARAMS = (AGENT_PARAM, "_agent_name")
CONTEXT_AGENT_KEYS = (CALLING_AGENT_KEY, CHECK_IN_AGENT_KEY)


def _whole_number(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _tracks_calling_agent(tool_name: str) -> bool:
    """Whether ``tool_name`` receives the server-side calling agent id (record tools and built-in module tools)."""
    if tool_name in RECORD_TOOLS:
        return True
    from services.module_host.built_in.tools import is_built_in_tool

    return is_built_in_tool(tool_name)


def with_calling_agent(caller_context: Any, tool_name: str, agent_id: Any) -> Any:
    """``caller_context`` with the runtime's agent for a record or built-in module tool's call; as it was for
    any other call, or when there is no context or no agent."""
    agent = _whole_number(agent_id)
    if not _tracks_calling_agent(tool_name) or agent is None or not isinstance(caller_context, dict):
        return caller_context
    return {**caller_context, CALLING_AGENT_KEY: agent}


def context_agent(caller_context: Any) -> Optional[int]:
    """The agent the server context names, or None."""
    context: Mapping[str, Any] = caller_context if isinstance(caller_context, Mapping) else {}
    return next((agent for agent in (_whole_number(context.get(key)) for key in CONTEXT_AGENT_KEYS)
                 if agent is not None), None)


def agent_of_the_call(action_name: str, params: Dict[str, Any], caller_context: Any) -> Dict[str, Any]:
    """A record or built-in module tool's parameters with the model's agent keys stripped and the server
    context's agent put back (module docstring); any other action's, unchanged."""
    if not _tracks_calling_agent(action_name) or not isinstance(params, dict):
        return params
    stripped = {key: value for key, value in params.items() if key not in AGENT_PARAMS}
    agent = context_agent(caller_context)
    return {**stripped, AGENT_PARAM: agent} if agent is not None else stripped


__all__ = ["AGENT_PARAM", "CALLING_AGENT_KEY", "RECORD_TOOLS", "agent_of_the_call", "context_agent",
           "with_calling_agent"]
