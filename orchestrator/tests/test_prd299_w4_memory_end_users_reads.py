"""PRD-299 wave 4 (memory): a key reads an end user's memory, and where they left off.

Through POST /api/v1/mcp with real keys (``platform_browse_end_user_memories``, ``platform_resume_end_user``),
and the handlers entered directly for the turns that are not a key's:

- a key holding memory:read lists one end user's own facts: none an audience limits and none private to a person,
  each with its metadata by its documented names only (no person's id, no other name, ``written_by`` read as two
  flags), and a total that counts what it gives; with a query, their facts and the workspace's that match, scored,
  never another end user's;
- a limit out of its bounds is refused, never clamped; an end user unknown to the key's workspace answers as one
  that does not exist; a store that fails answers one fixed sentence, never its own text;
- the resume gives their own conversations, each checkpoint by its documented names, and the decisions and open
  loops a key reads; one being erased is refused, naming platform_erase_end_user;
- a key without memory:read is refused both;
- off a key's turn: a person's chat whose person holds knowledge:read reads the facts inside the outside-text
  mark; a run made for no one, a person with no role, a room and an end user's own turn are refused.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.end_user_callers import (NO_PERSON, NOT_IN_A_ROOM, NOT_ON_AN_END_USERS_TURN,
                                                      NOT_PERMITTED)
from modules.tools.discovery.end_user_params import BAD_LIMIT, BAD_QUERY, LIST_LIMIT_MAX, browse_refusal
from modules.tools.untrusted_output import BEGIN_MARKER
from services.end_user_memory import NO_SUCH_END_USER
from tests.helpers_prd299 import call_tool, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_memory import FakeStore, drop, ensure_end_user_tables, fact, run_handler, seed

READ = ("mcp:connect", "memory:read")
OTHER = ("mcp:connect", "analytics:read")
BROWSE, RESUME = "platform_browse_end_user_memories", "platform_resume_end_user"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    ensure_end_user_tables(eng)
    yield eng
    eng.dispose()


def _facts(ws, key_principal):
    from modules.memory.unified_memory_service import MemoryNamespace

    names = MemoryNamespace(ws)
    return {
        names.end_user("shopper-7"): [
            fact("by-this-key", "Prefers evening delivery.", type="preference", tags=["delivery"],
                 end_user_id="shopper-7", written_by=key_principal, owner="user:5", raw_payload="kept out",
                 agent_id=3),
            fact("by-a-member", "Asked about the yearly plan.", end_user_id="shopper-7", chat_id="c-1"),
            fact("limited", "Flagged for the fraud team.", audience=["fraud"]),
            fact("a-members-private", "A member's own note.", scope="private", owner="user:1"),
        ],
        names.end_user("shopper-8"): [fact("shopper-8s", "Not shopper-7's.", end_user_id="shopper-8")],
        names.workspace(): [fact("the-workspaces", "Refunds go out on Fridays.", type="decision")],
    }


@pytest.fixture
def world(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    made = seed(new_session)
    minted = mint_server_key(new_session, made.ws, READ)
    store = FakeStore(_facts(made.ws, f"sdk:{minted['id']}"))
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: store)
    yield NS(**vars(made), key=minted["key"], key_id=minted["id"], store=store, client=route_client(monkeypatch))
    drop(new_session, made)


def _browse(world, key, **arguments):
    return call_tool(world.client, key, BROWSE, {"end_user_id": "shopper-7", **arguments})


# ── platform_browse_end_user_memories ─────────────────────────────────────────


def test_a_key_lists_an_end_users_own_facts_by_their_documented_names_only(world):
    reply = _browse(world, world.key)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer["end_user_id"] == "shopper-7" and answer["total"] == 2
    by_id = {item["content"]: item for item in answer["memories"]}
    assert set(by_id) == {"Prefers evening delivery.", "Asked about the yearly plan."}
    mine = by_id["Prefers evening delivery."]
    assert mine["tags"] == ["delivery"]
    assert mine["metadata"] == {"type": "preference", "tags": ["delivery"], "end_user_id": "shopper-7",
                                "agent_id": 3, "written_by_a_key": True, "written_by_this_key": True}
    assert by_id["Asked about the yearly plan."]["metadata"]["written_by_a_key"] is False
    text = tool_text(reply)
    assert "user:5" not in text and "kept out" not in text and "fraud" not in text and BEGIN_MARKER not in text
    assert world.store.of("list") == [("list", f"mem:{world.ws}:end_user:shopper-7", 50)]


def test_a_keys_search_reads_the_end_user_and_the_workspace_never_another_end_user(world):
    reply = _browse(world, world.key, query="delivery", limit=10)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer["query"] == "delivery"
    assert {item["content"] for item in answer["memories"]} == {
        "Prefers evening delivery.", "Asked about the yearly plan.", "Refunds go out on Fridays."}
    assert all(item["score"] == 0.8 for item in answer["memories"]) and answer["total"] == 3
    ((_, namespace, also, query, limit),) = world.store.of("search")
    assert (namespace, also, query, limit) == (f"mem:{world.ws}:end_user:shopper-7", (f"mem:{world.ws}",),
                                               "delivery", 10)


def test_a_limit_past_its_bound_is_refused_never_clamped(world):
    reply = _browse(world, world.key, query="delivery", limit=150)
    assert (reply["isError"], tool_text(reply)) == (True, BAD_LIMIT.format(most=100, when="with a query"))
    assert world.store.calls == []


def test_an_end_user_the_keys_workspace_does_not_know_answers_as_none(world, new_session):
    stranger = mint_server_key(new_session, world.other, READ)["key"]
    for key, end_user_id in ((world.key, "shopper-9"), (stranger, "shopper-8")):
        reply = call_tool(world.client, key, BROWSE, {"end_user_id": end_user_id})
        assert (reply["isError"], tool_text(reply)) == (True, NO_SUCH_END_USER), end_user_id
    assert world.store.calls == []


def test_a_store_that_fails_answers_one_fixed_sentence(world):
    from api.widget_memory import _MESSAGES, MEMORY_UNAVAILABLE

    world.store.fails = True
    reply = _browse(world, world.key)
    assert (reply["isError"], tool_text(reply)) == (True, _MESSAGES[MEMORY_UNAVAILABLE])


def test_a_key_without_memory_read_is_refused_each_read(world, new_session):
    key = mint_server_key(new_session, world.ws, OTHER)["key"]
    for action in (BROWSE, RESUME):
        reply = call_tool(world.client, key, "run_action", {"action": action, "params": {"end_user_id": "shopper-7"}})
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert world.store.calls == []


# ── platform_resume_end_user ─────────────────────────────────────────────────


@pytest.fixture
def resume_memory(world, monkeypatch):
    world.store.facts[f"mem:{world.ws}"] = [
        fact("ws-decision", "Refunds go out on Fridays.", type="decision"),
        fact("ws-limited", "Margins for finance.", type="decision", audience=["finance"])]
    service = NS(is_durable_configured=True, _durable=world.store)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: service)
    world.store.facts[f"mem:{world.ws}:end_user:shopper-7"].append(
        fact("their-decision", "Switched to the yearly plan.", type="decision", end_user_id="shopper-7"))
    return world


def test_a_keys_resume_gives_their_conversations_and_what_a_key_reads(resume_memory):
    world = resume_memory
    reply = call_tool(world.client, world.key, RESUME, {"end_user_id": "shopper-7"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer["end_user_id"] == "shopper-7"
    assert {t["chat_id"] for t in answer["threads"]} == {world.chats["billing"], world.chats["delivery"]}
    billing = next(t for t in answer["threads"] if t["chat_id"] == world.chats["billing"])
    assert billing["summary"] == {"topic": "billing", "next_step": "Re-send the invoice"}
    assert answer["suggested_next_steps"] == ["Re-send the invoice"]
    assert {d["text"] for d in answer["recent_decisions"]} == {"Switched to the yearly plan.",
                                                               "Refunds go out on Fridays."}
    assert "kept out" not in tool_text(reply) and "Margins" not in tool_text(reply)


def test_a_resume_whose_store_fails_answers_one_fixed_sentence(resume_memory):
    from api.widget_memory import _MESSAGES, MEMORY_UNAVAILABLE

    world = resume_memory
    world.store.fails = True
    reply = call_tool(world.client, world.key, RESUME, {"end_user_id": "shopper-7"})
    assert (reply["isError"], tool_text(reply)) == (True, _MESSAGES[MEMORY_UNAVAILABLE])


def test_a_resume_of_an_end_user_being_erased_names_the_erase(resume_memory, new_session):
    from sqlalchemy import text

    from modules.tools.discovery.handlers_end_users import ACTION_SAYS
    from services.end_user_memory import BEING_ERASED

    world = resume_memory
    s = new_session()
    s.execute(text("UPDATE end_users SET erasing_at = now() WHERE workspace_id = CAST(:w AS uuid) "
                   "AND end_user_id = 'shopper-7'"), {"w": world.ws})
    s.commit()
    s.close()
    reply = call_tool(world.client, world.key, RESUME, {"end_user_id": "shopper-7"})
    assert (reply["isError"], tool_text(reply)) == (True, ACTION_SAYS[BEING_ERASED])
    assert "platform_erase_end_user" in ACTION_SAYS[BEING_ERASED]


# ── off a key's turn ─────────────────────────────────────────────────────────


def test_a_person_holding_knowledge_read_reads_the_facts_inside_the_outside_text_mark(world, new_session):
    from modules.tools.discovery.handlers_end_users import browse_end_user_memories

    answer = run_handler(new_session, browse_end_user_memories, world.ws,
                         {"end_user_id": "shopper-7", "_driving_user_id": world.people["viewer"]})
    assert answer["success"] is True and answer["total"] == 2
    for item in answer["memories"]:
        assert item["content"].startswith(BEGIN_MARKER)
        assert item["metadata"]["written_by_this_key"] is False


def test_off_a_keys_turn_no_person_no_role_a_room_and_an_end_users_turn_are_refused(world, new_session):
    from contextlib import nullcontext

    from core.security.end_user_turn import EndUser, end_user_turn
    from core.security.room_turn import RoomTurn, room_turn
    from modules.tools.discovery.handlers_end_users import browse_end_user_memories, resume_end_user

    viewer = {"end_user_id": "shopper-7", "_driving_user_id": world.people["viewer"]}
    outsider = {"end_user_id": "shopper-7", "_driving_user_id": world.people["outsider"]}
    cases = ((NO_PERSON, {"end_user_id": "shopper-7"}, nullcontext),
             (NOT_PERMITTED.format(permission="knowledge:read"), outsider, nullcontext),
             (NOT_IN_A_ROOM, viewer, lambda: room_turn(RoomTurn("room-1", world.ws, world.people["viewer"]))),
             (NOT_ON_AN_END_USERS_TURN, viewer, lambda: end_user_turn(EndUser(world.ws, "shopper-8"))))
    for sentence, params, turn in cases:
        for handler in (browse_end_user_memories, resume_end_user):
            with turn():
                answer = run_handler(new_session, handler, world.ws, params)
            assert answer == {"success": False, "error": sentence}, (sentence, handler.__name__)
    assert world.store.calls == []


def test_a_browses_bounds_are_checked_on_every_turn():
    assert browse_refusal({"end_user_id": "shopper-7"}) is None
    assert browse_refusal({"end_user_id": "shopper-7", "limit": LIST_LIMIT_MAX}) is None
    for limit in (0, LIST_LIMIT_MAX + 1, 2.5, True, "10"):
        assert browse_refusal({"end_user_id": "shopper-7", "limit": limit}) == BAD_LIMIT.format(
            most=LIST_LIMIT_MAX, when="without a query"), limit
    for query in ("", "   ", "x" * 1001, 7):
        assert browse_refusal({"end_user_id": "shopper-7", "query": query}) == BAD_QUERY, query
    assert browse_refusal({"end_user_id": "shopper 7"}) is not None
