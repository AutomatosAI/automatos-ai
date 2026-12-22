"""PRD-306: ``platform_ask_interview``, a few decisions asked at once as a card under Auto's reply.

It changes nothing (``read``: it shapes the reply), needs no confirmation, is ``promoted`` (a chat turn has it without
looking for it) and is chat only (``check_in_lane.CHAT_ONLY_ACTIONS``). It is offered only while
``GRILL_ME_CARDS_ENABLED`` is on. It carries no ``examples``, as ``platform_offer_replies`` carries none.

The limits are said in words, since not every provider reads a schema's bounds; ``grill_me_card`` enforces them.
"""
from config import config
from modules.tools.execution.grill_me_card import (
    CONTEXT_MAX, LABEL_MAX, OPTIONS_MAX, OPTIONS_MIN, PROMPT_MAX, QUESTIONS_MAX, QUESTIONS_MIN,
    RATIONALE_MAX, TITLE_MAX,
)

from .action_registry import ActionDefinition, ActionRegistry

_AN_ID = "1 to 32 of a-z, 0-9, _ and -"

_OPTION = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": f"The option's id, different within its question: {_AN_ID}."},
        "label": {"type": "string", "description": f"The answer in plain words, at most {LABEL_MAX} characters."},
        "rationale": {"type": "string",
                      "description": f"Why someone would pick it, in one plain line of at most {RATIONALE_MAX} characters."},
        "recommended": {"type": "boolean",
                        "description": "True on the option you would pick; at most one when the question takes one answer."},
    },
    "required": ["id", "label"],
}

_QUESTION = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": f"The question's id, different within the interview: {_AN_ID}."},
        "prompt": {"type": "string", "description": f"The question in plain words, at most {PROMPT_MAX} characters."},
        "multi_select": {"type": "boolean", "description": "True when several options may be chosen. Default false."},
        "allow_other": {"type": "boolean",
                        "description": "True to let the person answer in their own words too. Default false."},
        "options": {"type": "array", "minItems": OPTIONS_MIN, "maxItems": OPTIONS_MAX, "items": _OPTION,
                    "description": f"{OPTIONS_MIN} to {OPTIONS_MAX} different answers."},
    },
    "required": ["id", "prompt", "options"],
}

_INTERVIEW_PARAMETERS = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": f"What is being decided, at most {TITLE_MAX} characters."},
        "context": {"type": "string",
                    "description": f"One line on why these are needed now, at most {CONTEXT_MAX} characters."},
        "questions": {"type": "array", "minItems": QUESTIONS_MIN, "maxItems": QUESTIONS_MAX, "items": _QUESTION,
                      "description": f"{QUESTIONS_MIN} to {QUESTIONS_MAX} questions; 3 to 5 is best."},
        "target_task_id": {"type": "string",
                           "description": "Optional: the ticket these decisions are for, by its number (#0042). The "
                                          "decisions are added to its notes when the person may change it."},
        "target_deliverable_id": {"type": "string",
                                  "description": "Optional: the Deliverable these decisions are for. A decision log is "
                                                 "saved beside it when the person may add one."},
    },
    "required": ["title", "questions"],
}


def grill_me_cards_on() -> bool:
    """Whether interview cards are switched on for this install (``GRILL_ME_CARDS_ENABLED``)."""
    return bool(config.GRILL_ME_CARDS_ENABLED)


def register_interview_actions(registry: ActionRegistry) -> None:
    """Register ``platform_ask_interview`` (PRD-306)."""
    registry.register(ActionDefinition(
        name="platform_ask_interview",
        description=(
            "Ask the person several decisions at once, as one card under your reply: each question has options to "
            "pick, and you may mark the one you recommend. Use it only when 2 to 6 concrete choices would otherwise "
            "take several rounds of questions, such as before planning a feature or a Playbook. Never for a simple "
            "request, for one question, or for permission to run something. Call it once, last, then end your turn: "
            "the answers come back as the person's next message."
        ),
        category="chat",
        parameters=_INTERVIEW_PARAMETERS,
        permission_level="read",
        requires_confirmation=False,
        promoted=True,
        available=grill_me_cards_on,
        tags=["chat", "interview", "decisions", "questions"],
    ))
