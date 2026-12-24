"""AutoBrain's verdict on a chat turn, asked for once the turn runs.

When the person chose no agent, Auto answers. Which lane it works in (``api.chat_dispatch``) is AutoBrain's
to say, and its last tier is a model call. That call used to stand before the response: nothing was sent, and
nothing else was done, until it came back. Now the route answers as soon as the message is saved, and the turn
asks here, under the chat's lock, while Auto is activated beside it. Auto answers on every lane, so the
activation needs no verdict; the turn's own activation then finds the agent ready.

The verdict is asked for in the turn's own task, never in one of its own: AutoBrain leaves notes for the rest
of the turn in context variables (``consumers.chatbot.handoffs``), and a task would keep them to itself. The
activation runs in a task (``consumers.chatbot.turn_work``) and has the turn's session to itself meanwhile;
AutoBrain reads on a session of its own.

The response's headers left before the verdict was known, so the turn says it in a frame, ``auto-verdict``.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from api.chat_dispatch import TurnLane, auto_lane, said_before
from consumers.chatbot.auto import ComplexityAssessment
from consumers.chatbot.turn_work import TurnWork, begins
from services.off_the_loop import off_the_loop

logger = logging.getLogger(__name__)

VERDICT_FRAME = "auto-verdict"
CONFIDENCE_DECIMALS = 2


async def with_autos_verdict(service: Any, turn: Any, messages: List[Dict[str, Any]],
                             open_session: Callable[[], Session]) -> Any:
    """``turn`` (``api.chat._Turn``) on the lane AutoBrain gives it, a new turn. ``service`` is the turn's
    ``StreamingChatService``, whose agent is activated meanwhile; ``messages`` the conversation, the turn's
    own message last. However this ends, Stop included, the activation has ended with it."""
    activation = _activates_auto(service, turn.lane.agent_id)
    try:
        lane = await _asked_autobrain(turn, messages, open_session)
        if activation is not None:
            await _activated(service, activation)
    finally:
        if activation is not None:
            await activation.stop()
    return dataclasses.replace(turn, lane=dataclasses.replace(lane, dashboards_model=turn.lane.dashboards_model))


async def _asked_autobrain(turn: Any, messages: List[Dict[str, Any]], open_session: Callable[[], Session]) -> TurnLane:
    """The lane for the turn's message, read and asked for on a session of its own."""
    db = open_session()
    try:
        return await auto_lane(
            db, turn.workspace_id, auto_agent_id=turn.lane.agent_id, message_text=turn.message_text,
            history_length=len(messages), before=said_before(messages), spoken=turn.spoken_mode,
            dashboards_page=turn.lane.dashboards_page,
        )
    finally:
        db.close()


def _activates_auto(service: Any, agent_id: int) -> Optional[TurnWork]:
    """Auto's activation, begun; None for a service with no agent factory (it activates nothing)."""
    factory = getattr(service, "agent_factory", None)
    if factory is None:
        return None
    return begins(service, "the agent's early activation",
                  factory.activate_agent(agent_id, workspace_id=service.workspace_id))


async def _activated(service: Any, activation: TurnWork) -> None:
    """Wait for the activation. One that failed is not the turn's failure yet: the turn activates the agent
    again where it always did, on a clean transaction, and says there what went wrong."""
    try:
        ready = await activation.result() is not None
    except Exception:
        logger.warning("[chat] the agent's early activation failed; the turn tries again", exc_info=True)
        ready = False
    if not ready:
        await off_the_loop(service.db.rollback)


def verdict_frames(handler: Any, assessment: Optional[ComplexityAssessment]) -> List[str]:
    """The frame that says AutoBrain's verdict; none for a turn that has none."""
    if assessment is None:
        return []
    return [handler.format_aisdk_data(VERDICT_FRAME, {
        "complexity": assessment.complexity.value,
        "action": assessment.action.value,
        "confidence": round(assessment.confidence, CONFIDENCE_DECIMALS),
        "needs_memory": bool(assessment.needs_memory),
        "tool_hints": list(assessment.tool_hints or []),
    })]


__all__ = ["VERDICT_FRAME", "verdict_frames", "with_autos_verdict"]
