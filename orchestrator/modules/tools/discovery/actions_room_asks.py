"""PRD-289 Wave 2 (§5.5, US-202, US-203): the room's ask actions, ``platform_find_agent``,
``platform_ask_agent`` and ``platform_reply_to_ask`` (handlers: ``handlers_room_asks``).

Each is offered only on a room's live turn (``available``: a turn in a room that is not a later run), so a
personal chat's tool surface and every other turn's stay as they were; called anywhere else, each refuses in
one sentence and nothing runs. They are ``promoted`` (their own schemas when they rank into a room turn's
surface, and found through ``platform_find_tools``) and carry no ``examples``
(``tests/test_prd232_us005_utterance_corpus.py`` requires each in the utterance corpus).

CONTRACT GUARD: ``required[]`` lists only what the handler cannot default; the limits are said in words, since
not every provider reads ``maxLength``, and the handler enforces them.
"""
from __future__ import annotations

from config import config
from core.security.room_turn import in_a_room_turn, nobodys_authority

from .action_registry import ActionDefinition, ActionRegistry

CATEGORY = "agents"
TAGS = ["rooms", "agents", "ask"]


def in_a_live_room_turn() -> bool:
    """Whether the turn running now is a room's live turn asked for by a person (not a later run, nor a turn a
    product's end user asked for, PRD-303): the only place these run."""
    return in_a_room_turn() and not nobodys_authority()


_FIND = {
    "type": "object",
    "properties": {
        "query": {"type": "string",
                  "description": "What you need help with, in a sentence; the room's agents are ranked against it."},
    },
    "required": [],
}

_ASK = {
    "type": "object",
    "properties": {
        "to": {"type": "string",
               "description": "The agent to ask: its id, or its exact name, as platform_find_agent shows it."},
        "body": {"type": "string",
                 "description": (f"What you are asking, in plain words (at most {config.AGENT_ASK_BODY_MAX_CHARS} "
                                 "characters). Everyone in the room sees it.")},
        "wait_seconds": {"type": "integer",
                         "description": (f"Wait this long, at most {config.AGENT_ASK_MAX_WAIT_SECONDS} seconds, for "
                                         "the answer inside this turn. Leave it out to carry on: the answer then "
                                         "comes to you as a new turn.")},
    },
    "required": ["to", "body"],
}

_REPLY = {
    "type": "object",
    "properties": {
        "ask_id": {"type": "string", "description": "The id of the ask addressed to you that you are answering."},
        "body": {"type": "string",
                 "description": (f"Your answer, in plain words (at most {config.AGENT_ASK_BODY_MAX_CHARS} "
                                 "characters). Everyone in the room sees it.")},
    },
    "required": ["ask_id", "body"],
}


def register_room_ask_actions(registry: ActionRegistry) -> None:
    """Register the room's ask actions (PRD-289 Wave 2)."""
    registry.register(ActionDefinition(
        name="platform_find_agent",
        description=("In a room: the other agents of this room you can ask for help, with what each does, ranked "
                     "against what you need. Only this room's agents; use it before platform_ask_agent."),
        category=CATEGORY, parameters=_FIND, permission_level="read", promoted=True, tags=TAGS,
        available=in_a_live_room_turn,
    ))
    registry.register(ActionDefinition(
        name="platform_ask_agent",
        description=("In a room: ask another agent of this room a question, in front of everyone. Its answer "
                     "comes to you inside this turn when you wait for it, or later as a new turn. Ask only what "
                     "you cannot answer yourself."),
        category=CATEGORY, parameters=_ASK, permission_level="write", promoted=True, tags=TAGS,
        available=in_a_live_room_turn,
    ))
    registry.register(ActionDefinition(
        name="platform_reply_to_ask",
        description=("In a room: answer an ask addressed to you that this turn is not answering already (when "
                     "this turn answers the ask, your reply is the answer and this is not needed)."),
        category=CATEGORY, parameters=_REPLY, permission_level="write", promoted=True, tags=TAGS,
        available=in_a_live_room_turn,
    ))


__all__ = ["CATEGORY", "in_a_live_room_turn", "register_room_ask_actions"]
