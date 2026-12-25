"""
Platform tool executors -- research tools (RAG, CodeGraph) and platform actions.
Extracted from unified_executor.py.
"""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.record_tool_agent import with_calling_agent
from modules.tools.discovery.room_reads import decoded_in_a_room

logger = logging.getLogger(__name__)

SEARCH_KNOWLEDGE = "search_knowledge"
# F325 (night 9b): semantic_search reads the same documents as search_knowledge, and
# F305 left it out of the owner's-documents-only rule.
DOCUMENT_SEARCHES = frozenset({SEARCH_KNOWLEDGE, "semantic_search"})


async def execute_platform_tool(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
) -> Dict[str, Any]:
    """Execute research tools via AgentPlatformTools. F269 (night 8, night 9): a
    search of the documents (search_knowledge, and semantic_search since F325) returns
    the owner's documents only, never an agent's (services/agents_writing).
    F305: search_knowledge with ``scope: "past_work"`` searches earlier approved answers,
    labelled as an agent's (services/past_work)."""
    from services.past_work import past_work_for_agent, wants_past_work

    if tool_name == SEARCH_KNOWLEDGE and wants_past_work(parameters):
        return await past_work_for_agent(getattr(executor.platform_tools, "db", None), agent_id, parameters)
    result = await executor.platform_tools.execute_tool(
        tool_name=tool_name,
        parameters=parameters,
        agent_id=agent_id,
    )
    if tool_name not in DOCUMENT_SEARCHES:
        return result
    from services.contested_facts import dated_for_agent  # P256-FIX-N13-3: each passage's date
    from services.agents_writing import owners_search

    db = getattr(executor.platform_tools, "db", None)
    return dated_for_agent(db, owners_search(db, result, agent_id), agent_id)


def _agent_name_param(db: Any, agent_id: int, workspace_id: UUID) -> Dict[str, Any]:
    """``{"_agent_name": …}`` for the calling agent of this workspace, or ``{}`` when it is
    not found or the lookup fails (logged): handlers attribute the call by it."""
    try:
        from core.models import Agent
        agent = db.query(Agent).filter(
            Agent.id == agent_id,
            Agent.workspace_id == workspace_id,
        ).first()
        if agent:
            return {"_agent_name": agent.name}
    except Exception as e:
        logger.debug("[exec_platform] _agent_name lookup failed: %s", e, exc_info=True)
    return {}


async def execute_platform_action(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
    caller_context: Optional[Dict[str, Any]] = None,
    agent_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a platform action via PlatformActionExecutor.

    Args:
        caller_context: The chat's server-built context (``user_id``,
            ``driving_user_id``, ``system_role``, ``conversation_id``). The
            admin_only gate (US-002/US-003, F145) reads the driving user's
            active owner/admin membership; with no caller context, an agent is
            an admin only under the workspace's opt-in ``agents_inherit_admin``
            policy.
        agent_id: ID of the calling agent. Injected as ``_agent_id`` (and
            ``_agent_name`` resolved from DB) into params so handlers like
            ``platform_submit_report`` can attribute the call. Without this,
            recipe-step calls failed with "Could not determine calling agent".
    """
    if not workspace_id:
        return {
            "success": False,
            "error": "workspace_id required for platform actions",
            "tool": tool_name,
        }

    # Actor identity is server-minted from the trusted runtime ``agent_id``,
    # NEVER from caller/LLM-supplied params. Strip any _agent_id/_agent_name a
    # tool call tried to smuggle in — otherwise an agent could set
    # _agent_id=<a system agent's id> and impersonate it, bypassing the
    # hierarchy permission check (core.security.hierarchy_permissions) entirely.
    # When agent_id is unknown the keys stay absent → the permission check sees
    # no actor and fails closed (anonymous_actor → deny).
    # PRD-289 §5.6: in a room's turn a JSON string is decoded here, once, so the strip below applies to it.
    parameters = decoded_in_a_room(parameters)
    if isinstance(parameters, dict):
        parameters = {
            k: v for k, v in parameters.items()
            if k not in ("_agent_id", "_agent_name")
        }
        if agent_id:
            parameters["_agent_id"] = agent_id
            # F105: a database read, so in FastAPI's threadpool, never on the event loop.
            parameters.update(await run_in_threadpool(_agent_name_param, executor.db, agent_id, workspace_id))
    caller_context = with_calling_agent(caller_context, tool_name, agent_id)  # PRD-290: a record's agent

    try:
        from modules.tools.discovery.platform_executor import PlatformActionExecutor
        from modules.tools.execution.key_pre_ask import refused_before_the_ask
        from modules.tools.execution.turn_owner_words import owner_words_held

        refused = await refused_before_the_ask(executor.db, workspace_id, tool_name, parameters)
        if refused is not None:  # PRD-299 US-202: a key's own rules refuse it, so nobody is asked about it
            return refused
        executor_inst = PlatformActionExecutor(db=executor.db, workspace_id=workspace_id)
        with owner_words_held(caller_context):  # F302: the turn's words reach platform_query_data's NL2SQL
            result = await executor_inst.execute(tool_name, parameters, caller_context=caller_context)
        worked = result.get("success")
        logger.log(logging.DEBUG if worked else logging.INFO, "[tool-trace %s] Platform action %s success=%s",
                   trace_id or "no-trace", tool_name, worked)
        return result
    except Exception as e:
        logger.error(f"[tool-trace {trace_id or 'no-trace'}] Platform action error: {e}", exc_info=True)
        return {"success": False, "error": str(e), "tool": tool_name}
