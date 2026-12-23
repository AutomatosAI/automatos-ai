"""PRD-289 Wave 2 (§5.5, §5.6, US-202, US-204): how the ask actions are classified and offered, and what their
audit rows hold.

* ``platform_find_agent`` is a read allowed in a room; ``platform_ask_agent`` and ``platform_reply_to_ask`` are
  allowed in the live turn and refused in a later run. Each has its handler and its permission level; the two
  writes are on the hierarchy gate's allow-list with their reason.
* They are offered only on a room's live turn: a personal chat's tool surface, and a later run's, are as before.
* Every ask, refusal, reply and expiry writes an audit row with ids only (the two agents, the ask, the room, the
  person), never the text; its actor is the asking or replying agent, or the server: never a person.

Real Postgres for the audit rows. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from sqlalchemy import text

from core.security.room_turn import room_turn
from modules.tools.discovery import room_reads
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
from services.rooms import ask_jobs
from services.rooms.audit import ROOM_AGENT_ASKED, ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED, ROOM_ASK_TIMED_OUT
from tests.helpers_prd289_asks import BODY, ask_tables, asks, audit_rows, call, mark, posted  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
FIND, ASK, REPLY = "platform_find_agent", "platform_ask_agent", "platform_reply_to_ask"
ACTIONS = (FIND, ASK, REPLY)
LEVELS = {FIND: "read", ASK: "write", REPLY: "write"}
DETAIL_KEYS = {"askId", "fromAgentId", "toAgentId", "roomId", "rootUserId", "rootMessageId", "messageId",
               "replyMessageId", "state", "reason", "actorAgentId"}
ANSWER = "Ten euros, said the survey."


def _mark(later=False):
    from core.security.room_turn import RoomTurn

    return RoomTurn(room_id="r", workspace_id="w", asker_id=1, agent_id=2, later=later, message_id="m")


# ── classification ────────────────────────────────────────────────────────────

def test_find_is_a_read_allowed_in_a_room_and_ask_and_reply_are_live_turn_only():
    assert FIND in room_reads.ALLOWED_IN_A_ROOM
    assert {ASK, REPLY} <= room_reads.STARTED_FROM_A_LIVE_TURN
    with room_turn(_mark()):
        assert not any(room_reads.refused_in_a_room(name) for name in ACTIONS)
    with room_turn(_mark(later=True)):
        assert room_reads.refused_in_a_room(ASK) and room_reads.refused_in_a_room(REPLY)


@pytest.mark.parametrize("name", ACTIONS)
def test_each_action_has_its_handler_its_level_and_no_examples(name):
    action = get_action_registry().get(name)

    assert name in PLATFORM_HANDLERS
    assert (action.permission_level, action.promoted, action.examples) == (LEVELS[name], True, [])


def test_the_two_writes_are_on_the_hierarchy_gates_allow_list():
    from scripts.check_hierarchy_gate import ALLOW_LIST

    assert {ASK, REPLY} <= ALLOW_LIST and FIND not in ALLOW_LIST


@pytest.mark.parametrize("where", ["personal chat", "a later run", "a live room turn"])
def test_the_actions_are_offered_only_on_a_rooms_live_turn(where):
    registry = get_action_registry()
    turn = {"personal chat": None, "a later run": _mark(later=True), "a live room turn": _mark()}[where]

    with room_turn(turn):
        offered = {schema["function"]["name"] for schema in registry.to_first_class_schemas()}
        available = {name for name in ACTIONS if registry.get(name).is_available()}

    expected = set(ACTIONS) if where == "a live room turn" else set()
    assert available == expected and offered & set(ACTIONS) == expected


# ── the audit rows ────────────────────────────────────────────────────────────

def test_every_ask_refusal_reply_and_expiry_is_audited_with_ids_only(world, asks):
    root = posted(world)
    asked = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)
    call(world, "reply_to_ask", mark(world, asks.ada, posted(world)), ask_id=asked["ask_id"], body=ANSWER)
    other = call(world, "ask_agent", mark(world, world.scout, root), to="Bo", body=BODY)
    asyncio.run(ask_jobs.expire(other["ask_id"]))
    world.db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": asks.bo})
    settle(world.db)
    call(world, "ask_agent", mark(world, world.scout, root), to="Bo", body=BODY)

    rows = {action: audit_rows(world, action) for action in
            (ROOM_AGENT_ASKED, ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED, ROOM_ASK_TIMED_OUT)}

    assert {action: len(found) for action, found in rows.items()} == {
        ROOM_AGENT_ASKED: 2, ROOM_AGENT_REPLIED: 1, ROOM_ASK_REFUSED: 1, ROOM_ASK_TIMED_OUT: 1}
    for action, found in rows.items():
        for row in found:
            assert row.user_id is None and row.actor_type in ("agent", "system"), action
            assert set(row.details) <= DETAIL_KEYS, action
            written = json.dumps(row.details) + str(row.resource_name)
            assert BODY not in written and ANSWER not in written, action
    assert rows[ROOM_AGENT_ASKED][0].details["rootUserId"] == world.ed.pk
    assert (rows[ROOM_AGENT_REPLIED][0].actor_type, rows[ROOM_ASK_TIMED_OUT][0].actor_type) == ("agent", "system")
