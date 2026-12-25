"""The turn that follows an approved card may ask other agents, as part of the request the card was raised for.

That turn answers the room's line that says what the click ran, an agent's message. An ask must follow from a
person's request, so the card names the message its own turn answered (``ROOM_MESSAGE_KEY``):

* a card raised in a room's turn names that message;
* the ask is made, in that request's chain, with the hops already spent;
* a card that names no message, another person's, another room's, or a line that is no approved click gives no chain;
* the turn is told of the ask tools only when an ask of its own would be accepted.

Real Postgres, the room ``world`` and its agents (``tests/helpers_prd289_asks.py``).
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

import pytest

from core.models.agent_asks import ASK_WAITING
from core.models.approval_grants import KIND_APPROVAL, ApprovalGrant
from core.models.core import Message
from core.security.room_turn import room_turn
from modules.tools.execution.tool_grants import issue_tool_grant
from services.click_results import ORIGIN, ORIGIN_DENIED
from services.rooms.approvals import ROOM_MESSAGE_KEY
from services.rooms.ask_store import chain_of
from services.rooms.messages import save_room_message
from services.rooms.roster import room_roster
from services.rooms.turn_input import APPROVAL_RESUMED, ASK_TOOLS_LINE, Asked, room_turn_messages
from tests.helpers_prd289_asks import BODY, an_ask, ask_tables, asks, call, mark, posted, the_ask  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)


def _click(world, raised_for: Optional[str], *, asker: Any = None, room: Any = None, origin: str = ORIGIN) -> str:
    """The room's line for a card of ``asker``'s (Ed's), raised in ``room`` for the message ``raised_for``; its id."""
    named = {} if raised_for is None else {ROOM_MESSAGE_KEY: str(raised_for)}
    grant = ApprovalGrant(
        workspace_id=world.home, kind=KIND_APPROVAL, status="granted", subject_type="tool_call",
        subject_id=f"card-{uuid.uuid4().hex[:8]}", tool_name="platform_create_task", agent_id=world.scout,
        details={"caller_context": {"conversation_id": str((room or world.room).id),
                                    "driving_user_id": str((asker or world.ed).pk)}, **named})
    world.db.add(grant)
    world.db.flush()
    return _line_of(world, grant, origin)


def _line_of(world, grant: ApprovalGrant, origin: str = ORIGIN) -> str:
    """The room's line that says what ``grant``'s click ran; its id."""
    line = save_room_message(world.db, world.room, [{"type": "text", "text": "Done: the task is filed."}],
                             author_agent_id=world.scout, source={"origin": origin, "grant_id": grant.id})
    settle(world.db)
    return str(line.id)


def _note(world, click_id: str) -> str:
    line = world.db.get(Message, uuid.UUID(click_id))
    entries = room_turn_messages(world.db, world.room, world.scout, Asked(line, world.ed.pk, APPROVAL_RESUMED),
                                 room_roster(world.db, world.room), mark="t3st")
    return entries[-1]["parts"][0]["text"]


def test_the_ask_is_made_in_the_chain_of_the_request_the_card_was_raised_for(world, asks):
    root = posted(world)

    answer = call(world, "ask_agent", mark(world, world.scout, _click(world, root)), to="Ada", body=BODY)

    ask = the_ask(world, answer["ask_id"])
    assert (ask.state, str(ask.root_message_id), ask.root_user_id) == (ASK_WAITING, root, world.ed.pk)


def test_a_card_raised_in_a_rooms_turn_names_the_message_its_turn_answered(world, asks):
    root = posted(world)
    context = {"conversation_id": str(world.room.id), "driving_user_id": str(world.ed.pk)}
    with room_turn(mark(world, world.scout, root)):
        card = issue_tool_grant(world.db, world.home, action="platform_create_task", params={"title": "Pricing"},
                                permission_level="write", caller_context=context)

    assert card.details[ROOM_MESSAGE_KEY] == root
    chain = chain_of(world.db, mark(world, world.scout, _line_of(world, card)))
    assert (str(chain.root_message_id), chain.root_user_id, chain.depth) == (root, world.ed.pk, 0)


def test_a_card_raised_in_an_asked_turn_keeps_the_hops_already_spent(world, asks):
    root = posted(world)
    earlier = an_ask(world, from_agent=asks.ada, to_agent=world.scout, root=root)

    chain = chain_of(world.db, mark(world, world.scout, _click(world, earlier.message_id)))

    assert (str(chain.root_message_id), chain.root_user_id, chain.depth) == (root, world.ed.pk, earlier.hops)


@pytest.mark.parametrize("card", [
    lambda world, root: _click(world, None),
    lambda world, root: _click(world, root, asker=world.vic),
    lambda world, root: _click(world, root, room=world.other_room),
    lambda world, root: _click(world, root, origin=ORIGIN_DENIED),
], ids=["names no message", "another person's", "another room's", "a declined card"])
def test_no_other_line_gives_a_chain(world, asks, card):
    assert chain_of(world.db, mark(world, world.scout, card(world, posted(world)))) is None


def test_the_turn_is_told_of_the_ask_tools_only_when_its_ask_would_be_accepted(world, asks):
    assert ASK_TOOLS_LINE in _note(world, _click(world, posted(world))).splitlines()
    assert ASK_TOOLS_LINE not in _note(world, _click(world, None)).splitlines()
