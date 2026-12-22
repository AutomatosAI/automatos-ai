"""PRD-299 wave 4 (memory): a key asks a person to delete an end user's fact, or to erase the end user.

Through POST /api/v1/mcp with real keys (``platform_delete_end_user_memory``, ``platform_erase_end_user``), and
the handlers entered on a key's turn as the run after a person's yes enters them:

- a key's delete waits for a person: one approval, its card naming the fact's text and its end user, and nothing
  deleted; a person's card reads the fact's text itself (only one their turn may read), and names the ids alone
  when the store cannot be read; the rule refuses before anybody is asked an end user the key's workspace does not know, an id that is
  no fact's, a fact an audience limits, another end user's and the workspace's, and a store it cannot read;
- the granted delete deletes the fact from their namespace only, and still refuses one an audience limits;
- a key's erase waits for a person: one approval, its card naming the end user and how many of their
  conversations go, and nothing erased; an end user of another workspace is refused before anybody is asked;
- the granted erase deletes their memory, their conversations and their record, and no one else's; one that
  stops part-way says so, keeps the mark, and the next call finishes it;
- a key holding memory:read alone is refused both; a person whose role holds knowledge:delete deletes, an
  editor is refused.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.end_user_callers import NOT_PERMITTED
from modules.tools.discovery.end_user_key_writes import RULE_UNREAD
from modules.tools.discovery.handlers_end_users import ERASE_UNFINISHED
from services.end_user_memory import NO_SUCH_END_USER, NOT_THIS_KEYS
from tests.helpers_prd299 import call_tool, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_memory import (A_KEY, GRANTS, FakeStore, count, drop, ensure_end_user_tables, fact,
                                            fact_id, run_handler, seed)

WRITE = ("mcp:connect", "memory:write")
READ = ("mcp:connect", "memory:read")
DELETE, ERASE = "platform_delete_end_user_memory", "platform_erase_end_user"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    ensure_end_user_tables(eng)
    yield eng
    eng.dispose()


def _facts(ws):
    from modules.memory.unified_memory_service import MemoryNamespace

    names = MemoryNamespace(ws)
    return {
        names.end_user("shopper-7"): [
            fact("evening", "Prefers evening delivery.", end_user_id="shopper-7"),
            fact("their-own-private", "Their own note.", scope="private", owner="end_user:shopper-7"),
            fact("limited", "Flagged for the fraud team.", audience=["fraud"]),
            fact("a-members-private", "A member's own note.", scope="private", owner="user:1"),
        ],
        names.end_user("shopper-8"): [fact("shopper-8s", "Not shopper-7's.")],
        names.workspace(): [fact("the-workspaces", "Refunds go out on Fridays.")],
    }


@pytest.fixture
def world(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.delenv("REDIS_URL", raising=False)  # no Redis configured: no session was ever stored
    monkeypatch.setattr("config.config.REDIS_HOST", None, raising=False)
    no_redis(monkeypatch)
    made = seed(new_session)
    store = FakeStore(_facts(made.ws))
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: store)
    key = mint_server_key(new_session, made.ws, WRITE)["key"]
    yield NS(**vars(made), key=key, store=store, client=route_client(monkeypatch))
    drop(new_session, made)


def _run(world, key, action, params):
    return call_tool(world.client, key, "run_action", {"action": action, "params": params})


def _reason(world):
    s = world.new_session()
    try:
        return s.execute(text("SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": world.ws}).scalar()
    finally:
        s.close()


def _left(world):
    """shopper-7's and shopper-8's conversations in the workspace, and the end users with a record there."""
    s = world.new_session()
    try:
        chats = s.execute(text("SELECT end_user_id FROM chats WHERE workspace_id = CAST(:w AS uuid) "
                               "AND end_user_id IS NOT NULL"), {"w": world.ws}).scalars().all()
        records = s.execute(text("SELECT end_user_id FROM end_users WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": world.ws}).scalars().all()
        return sorted(chats), sorted(records)
    finally:
        s.close()


# ── platform_delete_end_user_memory ──────────────────────────────────────────


def test_a_keys_delete_waits_for_a_person_and_its_card_names_the_fact(world):
    reply = _run(world, world.key, DELETE, {"end_user_id": "shopper-7", "memory_id": fact_id("evening")})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, DELETE)
    assert count(world.new_session, GRANTS, w=world.ws) == 1
    assert "'Prefers evening delivery.' (a memory of end user shopper-7)" in _reason(world)
    assert world.store.of("delete") == []


def test_a_delete_the_rule_refuses_is_answered_and_nobody_is_asked(world):
    cases = ((NO_SUCH_END_USER, {"end_user_id": "shopper-9", "memory_id": fact_id("evening")}),
             (NOT_THIS_KEYS, {"end_user_id": "shopper-7", "memory_id": "not-a-point-id"}),
             (NOT_THIS_KEYS, {"end_user_id": "shopper-7", "memory_id": fact_id("limited")}),
             (NOT_THIS_KEYS, {"end_user_id": "shopper-7", "memory_id": fact_id("a-members-private")}),
             (NOT_THIS_KEYS, {"end_user_id": "shopper-7", "memory_id": fact_id("shopper-8s")}),
             (NOT_THIS_KEYS, {"end_user_id": "shopper-7", "memory_id": fact_id("the-workspaces")}))
    for sentence, params in cases:
        reply = _run(world, world.key, DELETE, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    world.store.fails = True
    reply = _run(world, world.key, DELETE, {"end_user_id": "shopper-7", "memory_id": fact_id("evening")})
    assert (reply["isError"], tool_text(reply)) == (True, RULE_UNREAD)
    assert count(world.new_session, GRANTS, w=world.ws) == 0 and world.store.of("delete") == []


def test_the_granted_delete_deletes_from_their_namespace_and_still_refuses_what_an_audience_limits(world):
    from modules.tools.discovery.handlers_end_users import delete_end_user_memory

    namespace = f"mem:{world.ws}:end_user:shopper-7"
    for name in ("evening", "their-own-private"):
        answer = run_handler(world.new_session, delete_end_user_memory, world.ws,
                             {"end_user_id": "shopper-7", "memory_id": fact_id(name)}, key=A_KEY)
        assert answer == {"success": True, "end_user_id": "shopper-7", "id": fact_id(name), "deleted": True}
    refused = run_handler(world.new_session, delete_end_user_memory, world.ws,
                          {"end_user_id": "shopper-7", "memory_id": fact_id("limited")}, key=A_KEY)
    assert refused == {"success": False, "error": NOT_THIS_KEYS}
    assert world.store.of("delete") == [("delete", namespace, (fact_id("evening"),)),
                                        ("delete", namespace, (fact_id("their-own-private"),))]


def test_a_person_holding_knowledge_delete_deletes_and_an_editor_is_refused(world):
    from modules.tools.discovery.handlers_end_users import delete_end_user_memory

    params = {"end_user_id": "shopper-7", "memory_id": fact_id("evening")}
    refused = run_handler(world.new_session, delete_end_user_memory, world.ws,
                          {**params, "_driving_user_id": world.people["editor"]})
    assert refused == {"success": False, "error": NOT_PERMITTED.format(permission="knowledge:delete")}
    assert world.store.of("delete") == []
    done = run_handler(world.new_session, delete_end_user_memory, world.ws,
                       {**params, "_driving_user_id": world.people["admin"]})
    assert done["deleted"] is True


def _card_on_the_gates_thread(world, memory):
    """The delete card's ``(name, called)`` for ``memory``, built where the gate builds it: in a route's
    threadpool thread, with the event loop running."""
    import anyio
    from anyio import to_thread

    from modules.tools.discovery.end_user_key_writes import card_targets

    params = {"end_user_id": "shopper-7", "memory_id": fact_id(memory)}
    s = world.new_session()
    try:
        async def on_the_loop():
            return await to_thread.run_sync(card_targets, s, world.ws, params, DELETE)

        (target,) = anyio.run(on_the_loop)
    finally:
        s.close()
    return target.name, target.called


def test_a_persons_delete_card_reads_the_fact_and_names_the_ids_alone_when_it_cannot(world):
    called = "a memory of end user shopper-7"
    assert _card_on_the_gates_thread(world, "evening") == ("Prefers evening delivery.", called)
    assert _card_on_the_gates_thread(world, "their-own-private") == (None, called)  # private: never on a card
    assert _card_on_the_gates_thread(world, "shopper-8s") == (None, called)  # not in their memory
    world.store.fails = True
    assert _card_on_the_gates_thread(world, "evening") == (None, called)
    assert world.store.of("delete") == []


# ── platform_erase_end_user ──────────────────────────────────────────────────


def test_a_keys_erase_waits_for_a_person_and_its_card_names_what_goes(world):
    reply = _run(world, world.key, ERASE, {"end_user_id": "shopper-7"})
    assert reply["isError"] is False, tool_text(reply)
    assert tool_json(reply)["waiting_on_a_person"] is True
    assert count(world.new_session, GRANTS, w=world.ws) == 1
    reason = _reason(world)
    assert "(end user shopper-7)" in reason and "their 2 conversation(s)" in reason
    assert world.store.of("erase") == [] and _left(world) == (["shopper-7", "shopper-7", "shopper-8"],
                                                              ["shopper-7", "shopper-8"])


def test_an_erase_of_an_end_user_the_workspace_does_not_know_is_refused_before_the_ask(world, new_session):
    stranger = mint_server_key(new_session, world.other, WRITE)["key"]
    for key, end_user_id in ((world.key, "shopper-9"), (stranger, "shopper-8")):
        reply = _run(world, key, ERASE, {"end_user_id": end_user_id})
        assert (reply["isError"], tool_text(reply)) == (True, NO_SUCH_END_USER), end_user_id
    assert count(world.new_session, GRANTS, w=world.ws) == 0
    assert count(world.new_session, GRANTS, w=world.other) == 0


def test_the_granted_erase_deletes_their_memory_conversations_and_record_and_no_one_elses(world):
    from modules.tools.discovery.handlers_end_users import erase_end_user

    answer = run_handler(world.new_session, erase_end_user, world.ws, {"end_user_id": "shopper-7"}, key=A_KEY)
    assert answer.pop("reference")  # what the audit log keeps instead of who it was
    assert answer == {"success": True, "end_user_id": "shopper-7", "erased": True, "memories_deleted": 4,
                      "chats_deleted": 2, "rooms_left": 0, "room_messages_erased": 0}
    assert world.store.of("erase") == [("erase", f"mem:{world.ws}:end_user:shopper-7")]
    assert _left(world) == (["shopper-8"], ["shopper-8"])


def test_an_erase_that_stops_part_way_says_so_and_the_next_call_finishes_it(world):
    from modules.tools.discovery.handlers_end_users import erase_end_user

    world.store.fails = True
    stopped = run_handler(world.new_session, erase_end_user, world.ws, {"end_user_id": "shopper-7"}, key=A_KEY)
    assert stopped == {"success": False, "error": ERASE_UNFINISHED} and "10.0.0.9" not in ERASE_UNFINISHED
    marked = count(world.new_session, "SELECT count(*) FROM end_users WHERE workspace_id = CAST(:w AS uuid) "
                   "AND end_user_id = 'shopper-7' AND erasing_at IS NOT NULL", w=world.ws)
    assert marked == 1
    world.store.fails = False
    finished = run_handler(world.new_session, erase_end_user, world.ws, {"end_user_id": "shopper-7"}, key=A_KEY)
    assert finished["erased"] is True and _left(world)[1] == ["shopper-8"]


def test_the_granted_erase_on_an_install_with_no_durable_memory_erases_the_rest(world, monkeypatch):
    """No store is configured there, so no memory of theirs was ever stored: their conversations and their
    record are erased, and the answer says no memory was deleted."""
    from modules.memory.unified_memory_service import MemoryNamespace
    from modules.tools.discovery.handlers_end_users import erase_end_user

    unified = NS(is_durable_configured=False, _get_redis=lambda: None, namespace=MemoryNamespace)
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: None)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: unified)
    answer = run_handler(world.new_session, erase_end_user, world.ws, {"end_user_id": "shopper-7"}, key=A_KEY)
    assert answer.pop("reference")  # what the audit log keeps instead of who it was
    assert answer == {"success": True, "end_user_id": "shopper-7", "erased": True, "memories_deleted": 0,
                      "chats_deleted": 2, "rooms_left": 0, "room_messages_erased": 0}
    assert world.store.of("erase") == [] and _left(world) == (["shopper-8"], ["shopper-8"])


def test_an_erase_with_no_memory_service_at_all_says_it_did_not_finish(world, monkeypatch):
    """A store may hold their memories: nothing is erased, their record is marked, and the answer says to call
    again."""
    from modules.tools.discovery.handlers_end_users import erase_end_user

    def cannot_be_built():
        raise RuntimeError("the store's client at 10.0.0.9 could not be made")

    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: None)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", cannot_be_built)
    stopped = run_handler(world.new_session, erase_end_user, world.ws, {"end_user_id": "shopper-7"}, key=A_KEY)
    assert stopped == {"success": False, "error": ERASE_UNFINISHED}
    marked = count(world.new_session, "SELECT count(*) FROM end_users WHERE workspace_id = CAST(:w AS uuid) "
                   "AND end_user_id = 'shopper-7' AND erasing_at IS NOT NULL", w=world.ws)
    assert marked == 1 and _left(world) == (["shopper-7", "shopper-7", "shopper-8"], ["shopper-7", "shopper-8"])


def test_a_key_holding_memory_read_alone_is_refused_both(world, new_session):
    key = mint_server_key(new_session, world.ws, READ)["key"]
    for action, params in ((DELETE, {"end_user_id": "shopper-7", "memory_id": fact_id("evening")}),
                           (ERASE, {"end_user_id": "shopper-7"})):
        reply = _run(world, key, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert count(world.new_session, GRANTS, w=world.ws) == 0


def test_the_card_names_nothing_for_another_action_or_an_end_user_id_that_is_not_well_formed(world):
    from modules.tools.discovery.end_user_key_writes import card_targets

    s = world.new_session()
    try:
        assert card_targets(s, world.ws, {"end_user_id": "shopper 7"}, ERASE) == []
        assert card_targets(s, world.ws, {"end_user_id": "shopper-7"}, "platform_delete_memory") == []
        (target,) = card_targets(s, world.ws, {"end_user_id": "shopper-7"}, ERASE)
    finally:
        s.close()
    assert (target.called, "their 2 conversation(s)" in target.name) == ("end user shopper-7", True)
