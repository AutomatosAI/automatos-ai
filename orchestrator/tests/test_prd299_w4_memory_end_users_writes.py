"""PRD-299 wave 4 (memory): a key records an end user's consent and stores facts in their own memory.

Through POST /api/v1/mcp with real keys (``platform_record_end_user_consent``, ``platform_store_end_user_memory``),
and the handlers entered directly for the turns that are not a key's own MCP call:

- a key holding memory:write records consent and retention for an end user of its workspace, the record naming
  the key; a refresh that says nothing keeps the retention; ``keep_until_erased`` keeps them until erased; both
  at once, consent false and an end user being erased are refused in sentences;
- a key stores a fact only once their consent is on record, in their own namespace, recorded as the key's
  (``written_by`` from the turn, never the call's), with the platform's own metadata names taken off; a fact
  private to a person, a pin, an importance, a platform-verified provenance and an audience are each refused by
  name, and nothing is stored;
- a key holding memory:read alone is refused both;
- a person whose role holds knowledge:create stores and records (named as no key); a viewer is refused;
- inside a key's own chat turn the store keeps nothing and says so, never success;
- the bounds on a fact's text and on a retention are the ones the REST routes hold, imported, never copied.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.end_user_callers import NOT_PERMITTED
from modules.tools.discovery.end_user_key_writes import NO_AUDIENCE, NOT_PRIVATE
from modules.tools.discovery.end_user_params import (BAD_METADATA, BAD_TAGS, CONSENT_TRUE, NO_CONTENT,
                                                     RETENTION_OR_KEEP, store_refusal)
from modules.tools.discovery.handlers_end_users import ACTION_SAYS, NOTHING_STORED_HERE
from modules.tools.discovery.memory_key_writes import NO_IMPORTANCE, NO_PIN, NOT_VERIFIED
from services.end_user_memory import BEING_ERASED, NO_CONSENT
from tests.helpers_prd299 import call_tool, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_memory import A_KEY, FakeStore, drop, ensure_end_user_tables, run_handler, seed

WRITE = ("mcp:connect", "memory:write")
READ = ("mcp:connect", "memory:read")
STORE, CONSENT = "platform_store_end_user_memory", "platform_record_end_user_consent"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    ensure_end_user_tables(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def world(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    made = seed(new_session)
    minted = mint_server_key(new_session, made.ws, WRITE)
    store = FakeStore()
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: store)
    yield NS(**vars(made), key=minted["key"], key_id=minted["id"], store=store, client=route_client(monkeypatch))
    drop(new_session, made)


def _run(world, key, action, params):
    return call_tool(world.client, key, "run_action", {"action": action, "params": params})


def _record(world, end_user_id):
    s = world.new_session()
    try:
        return s.execute(text("SELECT retention_days, api_key_id::text, erasing_at FROM end_users WHERE workspace_id "
                              "= CAST(:w AS uuid) AND end_user_id = :e"), {"w": world.ws, "e": end_user_id}).first()
    finally:
        s.close()


def _mark_erasing(world, end_user_id):
    s = world.new_session()
    s.execute(text("UPDATE end_users SET erasing_at = now() WHERE workspace_id = CAST(:w AS uuid) "
                   "AND end_user_id = :e"), {"w": world.ws, "e": end_user_id})
    s.commit()
    s.close()


# ── platform_record_end_user_consent ─────────────────────────────────────────


def test_a_key_records_consent_and_retention_and_the_record_names_the_key(world):
    reply = _run(world, world.key, CONSENT, {"end_user_id": "learner-1", "consent": True, "retention_days": 90})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["end_user_id"], answer["retention_days"]) == ("learner-1", 90) and answer["consent_recorded_at"]
    row = _record(world, "learner-1")
    assert (row[0], row[1]) == (90, world.key_id)
    again = tool_json(_run(world, world.key, CONSENT, {"end_user_id": "learner-1", "consent": True}))
    assert again["retention_days"] == 90  # a refresh that says nothing keeps what they were told
    kept = tool_json(_run(world, world.key, CONSENT, {"end_user_id": "learner-1", "consent": True,
                                                      "keep_until_erased": True}))
    assert kept["retention_days"] is None and _record(world, "learner-1")[0] is None


def test_consent_false_both_retentions_and_an_end_user_being_erased_are_refused(world):
    _mark_erasing(world, "shopper-8")
    cases = ((CONSENT_TRUE, {"end_user_id": "learner-2", "consent": False}),
             (RETENTION_OR_KEEP, {"end_user_id": "learner-2", "consent": True, "retention_days": 30,
                                  "keep_until_erased": True}),
             (ACTION_SAYS[BEING_ERASED], {"end_user_id": "shopper-8", "consent": True}))
    for sentence, params in cases:
        reply = _run(world, world.key, CONSENT, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert _record(world, "learner-2") is None


def test_a_person_holding_knowledge_create_records_consent_as_no_key(world):
    from modules.tools.discovery.handlers_end_users import record_end_user_consent

    params = {"end_user_id": "learner-3", "consent": True}
    answer = run_handler(world.new_session, record_end_user_consent, world.ws,
                         {**params, "_driving_user_id": world.people["editor"]})
    assert answer["success"] is True and _record(world, "learner-3")[1] is None
    refused = run_handler(world.new_session, record_end_user_consent, world.ws,
                          {**params, "end_user_id": "learner-4", "_driving_user_id": world.people["viewer"]})
    assert refused == {"success": False, "error": NOT_PERMITTED.format(permission="knowledge:create")}


# ── platform_store_end_user_memory ───────────────────────────────────────────


def test_a_key_stores_a_fact_in_their_own_memory_recorded_as_the_key(world):
    reply = _run(world, world.key, STORE, {
        "end_user_id": "shopper-7", "content": "Prefers evening delivery.", "tags": ["delivery"],
        "metadata": {"written_by": "sdk:someone-else", "owner": "user:1", "type": "preference"}})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer == {"id": world.store.stored_id, "end_user_id": "shopper-7", "content": "Prefers evening delivery."}
    ((_, namespace, metadata, content),) = world.store.of("store")
    assert namespace == f"mem:{world.ws}:end_user:shopper-7" and content == "Prefers evening delivery."
    assert metadata["written_by"] == f"sdk:{world.key_id}" and metadata["end_user_id"] == "shopper-7"
    assert metadata["tags"] == ["delivery"] and metadata["type"] == "preference"
    assert metadata.get("owner") in (None, "end_user:shopper-7")  # never the person the call named


def test_a_store_without_consent_or_for_an_end_user_being_erased_names_the_consent_action(world):
    _mark_erasing(world, "shopper-8")
    for end_user_id in ("learner-9", "shopper-8"):
        reply = _run(world, world.key, STORE, {"end_user_id": end_user_id, "content": "A fact."})
        assert (reply["isError"], tool_text(reply)) == (True, ACTION_SAYS[NO_CONSENT]), end_user_id
    assert "platform_record_end_user_consent" in ACTION_SAYS[NO_CONSENT] and world.store.calls == []


def test_a_keys_private_fact_pin_importance_verified_provenance_and_audience_are_refused_by_name(world):
    cases = ((NOT_PRIVATE, {"scope": "private"}), (NOT_PRIVATE, {"scope": " private ", "type": "note"}),
             (NO_PIN, {"pinned": True}), (NO_IMPORTANCE, {"importance": 0.9}),
             (NOT_VERIFIED, {"source_type": "platform_verified"}), (NO_AUDIENCE, {"audience": ["support"]}))
    for sentence, metadata in cases:
        reply = _run(world, world.key, STORE, {"end_user_id": "shopper-7", "content": "A fact.",
                                               "metadata": metadata})
        assert (reply["isError"], tool_text(reply)) == (True, sentence), metadata
    assert world.store.calls == []


def test_a_key_holding_memory_read_alone_is_refused_both_writes(world, new_session):
    key = mint_server_key(new_session, world.ws, READ)["key"]
    for action, params in ((STORE, {"end_user_id": "shopper-7", "content": "A fact."}),
                           (CONSENT, {"end_user_id": "learner-5", "consent": True})):
        reply = _run(world, key, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert world.store.calls == [] and _record(world, "learner-5") is None


def test_a_person_holding_knowledge_create_stores_with_no_key_named(world):
    from modules.tools.discovery.handlers_end_users import store_end_user_memory

    params = {"end_user_id": "shopper-7", "content": "Asked for a callback.", "metadata": {"pinned": True}}
    answer = run_handler(world.new_session, store_end_user_memory, world.ws,
                         {**params, "_driving_user_id": world.people["editor"]})
    assert answer["success"] is True
    ((_, _, metadata, _),) = world.store.of("store")
    assert "written_by" not in metadata and metadata["pinned"] is True  # a person's store, as REST's for a member
    refused = run_handler(world.new_session, store_end_user_memory, world.ws,
                          {**params, "_driving_user_id": world.people["viewer"]})
    assert refused == {"success": False, "error": NOT_PERMITTED.format(permission="knowledge:create")}


def test_inside_a_keys_own_chat_turn_the_store_keeps_nothing_and_says_so(world):
    from core.security.end_user_turn import keys_own_turn
    from modules.tools.discovery.handlers_end_users import store_end_user_memory

    with keys_own_turn(NS(server_key=True, end_user=None)):
        answer = run_handler(world.new_session, store_end_user_memory, world.ws,
                             {"end_user_id": "shopper-7", "content": "A fact."}, key=A_KEY)
    assert answer == {"success": False, "error": NOTHING_STORED_HERE} and world.store.calls == []


def test_a_stores_bounds_are_checked_on_every_turn():
    fine = {"end_user_id": "shopper-7", "content": "A fact."}
    assert store_refusal(fine) is None
    assert store_refusal({**fine, "content": "x" * 10_001}) == NO_CONTENT
    assert store_refusal({**fine, "content": "   "}) == NO_CONTENT
    assert store_refusal({**fine, "tags": ["t"] * 21}) == BAD_TAGS
    assert store_refusal({**fine, "tags": ["x" * 65]}) == BAD_TAGS
    assert store_refusal({**fine, "metadata": {"note": "x" * 4_001}}) == BAD_METADATA
    assert store_refusal({**fine, "metadata": "labels"}) == BAD_METADATA
    assert store_refusal({**fine, "metadata": {"audience": "gm"}}) is not None


def test_the_record_names_the_key_by_its_id():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.end_user_key_writes import the_keys_id, written_by

    assert (the_keys_id(), written_by()) == (None, None)
    with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
        assert the_keys_id() == uuid.UUID(A_KEY.split(":", 1)[1]) and written_by() == A_KEY


def test_the_bounds_on_a_facts_text_and_a_retention_are_the_rest_routes_own():
    from api.widget_memory import MemoryCreate
    from modules.tools.discovery import end_user_params, memory_key_writes
    from services import end_user_memory

    content_bound = next(rule.max_length for rule in MemoryCreate.model_fields["content"].metadata
                         if hasattr(rule, "max_length"))
    assert end_user_params.MEMORY_TEXT_MAX == content_bound
    assert end_user_params.MEMORY_TEXT_MAX is memory_key_writes.MEMORY_TEXT_MAX  # one definition, imported
    assert end_user_params.RETENTION_MAX_DAYS is end_user_memory.RETENTION_MAX_DAYS
