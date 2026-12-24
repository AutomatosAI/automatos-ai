"""Where an accepted webhook message goes: a platform tool, an agent, a Playbook, or nowhere.

Moved out of ``api/webhooks.py`` (PRD-314) so the workspace address and the shared Slack app take the same
path. It runs after the trust gate and holds no gate of its own. What it calls (running an agent, starting a
Playbook, sending the reply) comes in as ``InboundActions`` from ``api/webhooks.py``, whose functions those
are.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from core.routing.cache import get_routing_cache
from core.routing.engine import UniversalRouter
from core.routing.ingestors.webhook import extract_inbound_text
from services.budgets.errors import stopped_by_limit

logger = logging.getLogger(__name__)

NO_ROUTE_REPLY = (
    "I received your message but no routing rules are configured yet. "
    "Please set up agents and routing in the Automatos dashboard."
)
NO_ROUTE_REASON = "No route found — configure routing rules or add agents to your workspace."
FAILED_REPLY = "Sorry, I encountered an error processing your request. Please try again."

Answer = Dict[str, Any]


@dataclass(frozen=True)
class InboundMessage:
    """One accepted message, as the router takes it."""

    db: Session
    workspace_id: Any
    platform: Optional[str]
    body: Any
    envelope: Any
    can_reply: bool


@dataclass(frozen=True)
class InboundActions:
    """What routing a message may do."""

    execute_agent: Callable[..., Awaitable[Any]]
    dispatch_workflow: Callable[..., Awaitable[str]]
    response_text: Callable[[Any], str]
    #: False: the reply was not delivered. None: it is sent later and nobody waits to know. Never raises for
    #: a failed send: ``_platform_tool`` would take that as its own failure and run the agent a second time.
    reply: Callable[[str], Awaitable[Optional[bool]]]


async def route_inbound(message: InboundMessage, actions: InboundActions) -> Answer:
    """Routes ``message`` and answers what was done with it."""
    handled = await _platform_tool(message, actions)
    if handled is not None:
        return handled

    decision = await _decide(message)
    if decision is None:
        # Try to let the platform know there's no route configured
        await _reply(message, actions, NO_ROUTE_REPLY)
        return {"status": "received", "routed": False, "reason": NO_ROUTE_REASON}
    if decision.route_type == "agent" and decision.agent_id is not None:
        return await _run_agent(message, actions, decision, decision.agent_id)
    if decision.route_type == "workflow" and decision.workflow_id is not None:
        return await _run_workflow(message, actions, decision)
    if decision.route_type == "orchestrate":
        return await _run_agent(message, actions, decision, _default_agent(message))
    # Truly unknown route_type — acknowledge only
    return {
        "status": "received",
        "routed": True,
        "route_type": decision.route_type,
        "confidence": decision.confidence,
        "reasoning": decision.reasoning[:200] if decision.reasoning else "",
    }


async def _reply(message: InboundMessage, actions: InboundActions, text: str) -> bool:
    """Replies when the message can be replied to; False when nothing was or will be delivered."""
    if not message.can_reply:
        return False
    return await actions.reply(text) is not False


async def _execute(message: InboundMessage, actions: InboundActions, agent_id: int) -> Tuple[Any, bool]:
    """Runs the agent on the message and replies with what it said: the result, and whether the reply goes."""
    result = await actions.execute_agent(
        agent_id=agent_id,
        content=message.envelope.content,
        metadata=message.envelope.metadata,
        workspace_id=message.workspace_id,
    )
    return result, await _reply(message, actions, actions.response_text(result))


def how_it_ended(result: Any) -> Answer:
    """The ``status`` a message's caller is answered with. PRD-307: a run the workspace's spending limit stopped is an
    error with its code and sentence, never completed. So is a run that failed, with its reason."""
    if stopped_by_limit(result):
        logger.warning("[webhook/ws] not done: %s", result.get("error"))
        return {"status": "error", "error": result.get("error"), "error_code": result.get("error_code")}
    if isinstance(result, dict) and result.get("status") == "error":
        logger.warning("[webhook/ws] the run failed: %s", result.get("error"))
        return {"status": "error", "error": result.get("error")}
    return {"status": "completed"}


async def _platform_tool(message: InboundMessage, actions: InboundActions) -> Optional[Answer]:
    """Platform tool interception — if the message matches a platform keyword,
    route to Auto (CTO agent) which has all platform tools, instead of going
    through UniversalRouter. This lets Telegram/Slack users trigger missions,
    create tasks, check stats, etc. just like they can from the chat UI.

    ONLY when the inbound carries RECOGNISED message text. A content-less update
    (delivery/status callback, a bare membership change, arbitrary JSON) whose
    only "content" is the ingestor's ``json.dumps(body)`` fallback must NOT be
    scanned: AutoBrain._match_platform_query is UNANCHORED and would match a
    platform keyword buried anywhere in the serialised blob — a caption /
    filename / new_chat_title / file title the scorer never surfaced (P225-RVW-16).
    Such updates still reach UniversalRouter for rule-based routing; they just
    cannot silently invoke a platform tool via a keyword the gate couldn't see.
    When real text IS present, envelope.content IS that text (both come from
    extract_inbound_text), so this changes nothing for genuine commands.
    """
    if not extract_inbound_text(message.body).strip():
        return None
    try:
        matched = _match_platform_tool(message)
    except Exception:  # noqa: BLE001 — logged; nothing has run yet, so the message goes on to the router
        logger.exception("[webhook/ws] Platform tool interception failed, continuing to router")
        return None
    return None if matched is None else await _run_platform_tool(message, actions, *matched)


def _match_platform_tool(message: InboundMessage) -> Optional[Tuple[str, int]]:
    """The platform tool the message asks for and the agent that runs it; None for neither."""
    from consumers.chatbot.auto import AutoBrain
    from core.models.core import Agent as AgentModel

    platform_tool = AutoBrain._match_platform_query(message.envelope.content.lower())
    if not platform_tool:
        return None
    logger.info("[webhook/ws] Platform tool detected: %s — routing to Auto", platform_tool)
    # Find the CTO/Auto agent
    auto_agent = message.db.query(AgentModel).filter(
        AgentModel.slug == "auto-cto",
        AgentModel.is_system_agent.is_(True),
        AgentModel.status == "active",
    ).first()
    return (platform_tool, auto_agent.id) if auto_agent else None


async def _run_platform_tool(
    message: InboundMessage, actions: InboundActions, platform_tool: str, agent_id: int,
) -> Answer:
    """Runs Auto on the message. A failure is answered here: once the agent has started, the message never
    goes on to the router, which would run an agent on it a second time."""
    try:
        result, delivered = await _execute(message, actions, agent_id)
    except Exception:  # noqa: BLE001 — logged; the sender and the caller are told it failed
        return await _execution_failed(message, actions, "platform_tool", agent_id)
    return {
        **how_it_ended(result),
        "routed": True,
        "route_type": "platform_tool",
        "tool": platform_tool,
        "platform": message.platform,
        "reply_delivered": delivered,
        "result": result,
    }


async def _execution_failed(
    message: InboundMessage, actions: InboundActions, route_type: str, agent_id: int,
) -> Answer:
    """Logs the failure being handled, tells the sender and answers it. Call from an ``except`` block."""
    logger.exception("[webhook/ws] %s execution failed (agent=%s)", route_type, agent_id)
    await _reply(message, actions, FAILED_REPLY)
    return {
        "status": "error",
        "routed": True,
        "route_type": route_type,
        "agent_id": agent_id,
        "error": f"{route_type.replace('_', ' ').capitalize()} execution failed",
    }


async def _decide(message: InboundMessage) -> Any:
    """The router's decision; None when it has none, or failed (logged)."""
    try:
        return await UniversalRouter(message.db, cache=get_routing_cache()).route(message.envelope)
    except Exception:  # noqa: BLE001 — logged; the sender is told there is no route
        logger.exception("[webhook/ws] Router failed for workspace %s", message.workspace_id)
        return None


def _default_agent(message: InboundMessage) -> int:
    """Orchestrate — the workspace's default agent runs it."""
    from api.chat import get_default_agent_id

    agent_id = get_default_agent_id(message.db, message.workspace_id)
    logger.info(
        "[webhook/ws] orchestrate → default agent %s for workspace %s", agent_id, message.workspace_id,
    )
    return agent_id


async def _run_agent(message: InboundMessage, actions: InboundActions, decision: Any, agent_id: int) -> Answer:
    """Runs the agent while the caller waits, for webhook callers who want a response."""
    try:
        result, delivered = await _execute(message, actions, agent_id)
    except Exception:  # noqa: BLE001 — logged; the sender and the caller are told it failed
        return await _execution_failed(message, actions, decision.route_type, agent_id)
    return {
        **how_it_ended(result),
        "routed": True,
        "route_type": decision.route_type,
        "agent_id": agent_id,
        "confidence": decision.confidence,
        "platform": message.platform,
        "reply_delivered": delivered,
        "result": result,
    }


async def _run_workflow(message: InboundMessage, actions: InboundActions, decision: Any) -> Answer:
    """Starts the Playbook in the background and answers its execution id."""
    execution_id = await actions.dispatch_workflow(
        workflow_id=decision.workflow_id, envelope=message.envelope, db=message.db,
    )
    # Let user know the workflow is running
    delivered = await _reply(
        message, actions,
        f"Your request has been dispatched to a workflow (ID: {execution_id}). "
        "I'll process it in the background.",
    )
    return {
        "status": "dispatched",
        "routed": True,
        "route_type": "workflow",
        "workflow_id": decision.workflow_id,
        "execution_id": execution_id,
        "confidence": decision.confidence,
        **({"reply_delivered": False} if message.can_reply and not delivered else {}),
    }


__all__ = ["InboundActions", "InboundMessage", "how_it_ended", "route_inbound"]
