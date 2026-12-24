"""Who answers a chat turn (PRD-256 US-010, Decision D2).

Auto answers every turn of the owner's chat. The one exception is an agent the owner
chose in the UI (``request.agentId``). AutoBrain's verdict picks the lane Auto works in,
never another agent:

- ASSIGN: Auto files the ticket for the named agent (or hands on the named card) and
  reports the number. A role with no roster match asks once.
- MISSION: Auto answers, and the turn carries the mission suggestion card.
- RESPOND (a platform hint included): Auto answers with its tools.

The DELEGATE lane, which sent the turn to the Universal Router and let a specialist
answer in its own persona, is gone: AutoBrain turns a DELEGATE verdict into Auto's answer
or a named agent's ticket before it reaches here (``consumers.chatbot.handoffs``).
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from consumers.chatbot.auto import (
    Action, AutoBrain, Complexity, ComplexityAssessment, apply_assign_bias, is_deferred_phrasing,
)
from consumers.chatbot.clash_card import clashed_card, said_before
from consumers.chatbot.handoffs import PLATFORM_HINT, needs_no_apps, with_card_directive
from consumers.chatbot.lean_turn import is_lean
from consumers.chatbot.small_talk import is_small_talk
from consumers.chatbot.spoken_apps import apps_skipped, spoken_skips_apps  # voice latency C-2, C-3
from consumers.chatbot.spoken_lane import SpokenAutoBrain, is_unclassified, skips_the_classifier  # voice latency C-1

logger = logging.getLogger(__name__)

HEADER_CONFIDENCE_FORMAT = "{:.2f}"
AROUND_THE_WORDS = " \t\r\n!?.,:"
SMALL_TALK = "A greeting, a thank-you or a goodbye, to the agent the owner chose"


@dataclass(frozen=True)
class TurnLane:
    """The agent that answers this turn and how its turn runs."""

    agent_id: int
    assessment: Optional[ComplexityAssessment] = None
    suggest_mission: bool = False
    session_agent: bool = False
    # PRD-300: the model for dashboards this turn answers on (api.chat_dashboards_model); None: the agent's own.
    dashboards_model: Optional[Any] = None
    # PRD-300: a typed turn Auto answers, sent from the Dashboards page (api.chat_dashboards_model.dashboards_page_turn).
    dashboards_page: bool = False
    # Auto answers, and AutoBrain has yet to say on which lane: the turn asks once it runs (api.chat_turn_verdict).
    awaits_verdict: bool = False

    @property
    def skip_composio(self) -> bool:
        """Whether the turn may skip the workspace's connected apps (Composio): a turn from the Dashboards page
        always does (Auto finds a dashboard's sources with platform_list_dashboard_sources, from the action cache);
        any other as AutoBrain's verdict says."""
        return self.dashboards_page or needs_no_apps(self.assessment)


def on_the_dashboards_model(db: Session, ctx: Any, request: Any, page_context: Any, lane: TurnLane) -> TurnLane:
    """PRD-300: ``lane`` naming the model for dashboards when this turn answers on it (``api.chat_dashboards_model``:
    sent from the Dashboards page to Auto by an owner or admin, with one stored); ``lane`` itself otherwise. A setting
    that cannot be read is logged and leaves the turn on the agent's model."""
    from api.chat_dashboards_model import dashboards_turn_model

    try:
        model = dashboards_turn_model(db, ctx, request, page_context)
    except Exception:  # logged; the turn keeps the agent's model
        logger.exception("[dashboards] the model for dashboards could not be read; the turn answers on the agent's")
        return lane
    return lane if model is None else dataclasses.replace(lane, dashboards_model=model)


def chosen_agent_lane(db: Session, agent_id: int, message_text: str = "") -> TurnLane:
    """The owner chose this agent in the UI: it answers. A session agent (runtime: cli)
    talks in the Runtime Canvas terminal instead (PRD-239). A greeting, a thank-you or a goodbye, alone or
    with the agent's name (``_only_greets``), takes the light path, as it does with Auto; anything else,
    "yes" and "hey status?" included, is read as work and keeps the agent's own tools."""
    from services.cli_ticket_lane import is_cli_agent

    logger.info("[chat] Direct mode: agent_id=%s", agent_id)
    if is_cli_agent(db, agent_id):
        return TurnLane(agent_id=agent_id, session_agent=True)
    if not is_small_talk(message_text) or not _takes_the_light_path(db, agent_id, message_text):
        return TurnLane(agent_id=agent_id)
    return TurnLane(agent_id=agent_id, assessment=ComplexityAssessment(
        complexity=Complexity.ATOM, action=Action.RESPOND, reasoning=SMALL_TALK, confidence=1.0))


def _takes_the_light_path(db: Session, agent_id: int, small_talk: str) -> bool:
    """Whether ``small_talk`` asks the agent for nothing, and its turns are not lean already
    (``consumers.chatbot.lean_turn``): the light path would replace a lean agent's own prompt and tools."""
    from core.models.core import Agent

    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    return agent is not None and not is_lean(agent) and _only_greets(small_talk, agent.name)


def _only_greets(small_talk: str, agent_name: Optional[str]) -> bool:
    """Whether ``small_talk`` is the greeting, thank-you or goodbye alone, or with the agent's name after it.
    Any other word there may be a request: "hey status?", "good morning report"."""
    *before, last = small_talk.strip(AROUND_THE_WORDS).split()
    if not is_small_talk(" ".join(before)):
        return True  # the last word belongs to the greeting itself: "good morning", "thank you"
    return last.lower() == (agent_name or "").strip().lower()


def _assign_lane(auto_agent_id: int, assessment: ComplexityAssessment, message_text: str, before: str) -> TurnLane:
    """PRD-224 US-004: Auto files the board ticket for the named agent, then confirms in
    one line. Checked before the platform hint so a "platform" hint can't collapse it. A directive
    the lane already wrote (FX-014: several agents carry the name, so Auto asks which) is kept.
    P256-FIX-RVW-33: the id given after a card's clash hands on the card the owner said ``before``."""
    asks_which = assessment.context_directive
    deferred = apply_assign_bias(assessment, message_text)
    card = clashed_card(assessment, message_text, before)
    deferred = deferred or bool(card and is_deferred_phrasing(before))
    assessment = with_card_directive(assessment, message_text, deferred=deferred, card=card)
    if asks_which:
        assessment = dataclasses.replace(assessment, context_directive=asks_which)
    logger.info(
        "[Auto] ASSIGN lane — agent=%r resolved=%s deferred=%s: agent_id=%s",
        assessment.target_agent_name, assessment.target_agent_id is not None, deferred, auto_agent_id,
    )
    return TurnLane(agent_id=auto_agent_id, assessment=assessment)


def lane_for(auto_agent_id: int, assessment: ComplexityAssessment, message_text: str, before: str = "") -> TurnLane:
    """The lane for AutoBrain's verdict. Auto answers on every lane. ``before``: the owner's
    message before this one (an answer to "which one?" hands on the card that message named)."""
    if assessment.action == Action.ASSIGN:
        return _assign_lane(auto_agent_id, assessment, message_text, before)
    platform = PLATFORM_HINT in (assessment.tool_hints or [])
    if assessment.action == Action.MISSION and not platform:
        logger.info("[Auto] MISSION suggested (complexity=%s)", assessment.complexity.value)
        return TurnLane(agent_id=auto_agent_id, assessment=assessment, suggest_mission=True)
    if platform and assessment.action != Action.RESPOND:
        # Platform management is Auto's core job: it handles it with its platform tools.
        assessment = dataclasses.replace(assessment, action=Action.RESPOND)
    logger.info(
        "[Auto] Auto answers (complexity=%s, hints=%s): agent_id=%s",
        assessment.complexity.value, assessment.tool_hints, auto_agent_id,
    )
    return TurnLane(agent_id=auto_agent_id, assessment=assessment)


def _from_the_page(lane: TurnLane, dashboards_page: bool) -> TurnLane:
    """``lane`` marked as a turn from the Dashboards page (a new lane), or ``lane`` itself."""
    return dataclasses.replace(lane, dashboards_page=True) if dashboards_page else lane


async def auto_lane(
    db: Session, workspace_id: Any, *, auto_agent_id: int, message_text: str, history_length: int,
    before: str = "", spoken: bool = False, dashboards_page: bool = False,
) -> TurnLane:
    """No agent chosen: AutoBrain classifies the message and Auto answers on its lane.

    Voice latency C-1: a ``spoken`` turn, while ``SPOKEN_MODE_SKIP_CLASSIFIER`` is true, runs only
    the tiers that cost no model call. One no tier matched carries no assessment (the shape Auto
    Live and ``agentId`` turns run), unless the lane rewrote it (a named teammate's ticket, "answer
    it here"): that verdict is kept, with memory left to the turn's intent.

    PRD-300: a typed turn from the Dashboards page (``dashboards_page``,
    ``api.chat_dashboards_model.dashboards_page_turn``) runs the same tiers, with no switch: Auto answers it with
    its platform tools, so the classifier's model call decides nothing it needs. Its lane skips the
    connected-apps search (``TurnLane.skip_composio``); one info line says so."""
    unclassifiable = skips_the_classifier(spoken) or dashboards_page
    if dashboards_page:
        logger.info("[Auto] turn from the Dashboards page: no classifier model call and no connected-apps search "
                    "(Auto finds sources with platform_list_dashboard_sources)")
    brain = (SpokenAutoBrain if unclassifiable else AutoBrain)(db, str(workspace_id))
    assessment = await brain.assess(message_text, history_length)
    if unclassifiable and is_unclassified(assessment):
        if assessment.action == Action.RESPOND and not assessment.context_directive:
            logger.info("[Auto] %s turn, no tier matched: Auto answers unclassified: agent_id=%s",
                        "dashboards" if dashboards_page else "spoken", auto_agent_id)
            return _from_the_page(TurnLane(agent_id=auto_agent_id), dashboards_page)
        assessment = dataclasses.replace(assessment, needs_memory=True)  # no verdict said to skip memory
    logger.info(
        "[Auto] Complexity=%s action=%s tool_hints=%s reasoning=%s",
        assessment.complexity.value, assessment.action.value, assessment.tool_hints, assessment.reasoning,
    )
    return _from_the_page(lane_for(auto_agent_id, assessment, message_text, before), dashboards_page)


def response_headers(assessment: Optional[ComplexityAssessment]) -> Dict[str, str]:
    """The streaming response's headers, with the verdict when the lane has one by then. Auto's comes later,
    in a frame (``api.chat_turn_verdict``)."""
    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "x-vercel-ai-data-stream": "v1",
    }
    if assessment is None:
        return headers
    headers.update({
        "x-auto-complexity": assessment.complexity.value,
        "x-auto-action": assessment.action.value,
        "x-auto-confidence": HEADER_CONFIDENCE_FORMAT.format(assessment.confidence),
        "x-auto-needs-memory": str(assessment.needs_memory).lower(),
    })
    if assessment.tool_hints:
        headers["x-auto-tool-hints"] = ",".join(assessment.tool_hints)
    return headers


__all__ = [
    "TurnLane", "apps_skipped", "auto_lane", "chosen_agent_lane", "lane_for", "response_headers", "said_before",
    "spoken_skips_apps",
]
