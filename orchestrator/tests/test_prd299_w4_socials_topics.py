"""PRD-299 Wave 4 (socials-a): a server key holding socials:write changes and deletes the topics it added to a
Socials plan's content bank, over MCP.

Through POST /api/v1/mcp, with real keys and the real handlers (handlers_social_topics.py) and the key's rule
(social_topic_key_writes.py):

- platform_update_social_topic changes, pins or unpins a topic the key added that no post was made from, on the call;
  its title and angle keep no claim that the owner said them; the topic reads back with no created_by;
- a topic a person or research added, and one a post was made from, are refused with a sentence and left as they
  were; another workspace's plan is not found;
- platform_delete_social_topic waits for a person, its card naming the topic, its plan and that no post was made
  from it; granted, the topic is gone; a topic not the key's is refused and nobody is asked;
- a key without socials:write is refused both; an agent changes a person's topic as before.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.social_plan_refs import PLAN_NOT_FOUND
from modules.tools.discovery.social_topic_key_writes import NOT_THE_KEYS, USED
from tests.helpers_prd299 import drop_workspace, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w4_socials import (
    GRANTS,
    PERSON,
    TABLES,
    count,
    done,
    grant_reasons,
    refused,
    run,
    seed_plan,
    seed_topic,
    socials_workspace,
    switch_on,
    topic_row,
)

WRITE = ("mcp:connect", "socials:write")
READ_ONLY = ("mcp:connect", "socials:read")
UPDATE, DELETE = "platform_update_social_topic", "platform_delete_social_topic"
PLAN, THEIRS = "Opening month", "Elsewhere plan"
KEYS_TOPIC, USED_TOPIC, PERSONS_TOPIC = "Why we rest our beans", "Our first roast", "Meet the roaster"
SAID_ANGLE = "As you asked, we lead with the rest days."
PLAIN_ANGLE = "We lead with the rest days."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, principal):
    s = new_session()
    try:
        plan, theirs = seed_plan(s, ws, PLAN), seed_plan(s, other, THEIRS)
        ids = {"plan": plan, "theirs": theirs, "keys": seed_topic(s, ws, plan, KEYS_TOPIC, principal),
               "used": seed_topic(s, ws, plan, USED_TOPIC, principal, used=True),
               "persons": seed_topic(s, ws, plan, PERSONS_TOPIC, PERSON),
               "elsewhere": seed_topic(s, other, theirs, KEYS_TOPIC, principal)}
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def bank(new_session, monkeypatch):
    switch_on(monkeypatch)
    ws, other = socials_workspace(new_session, "prd299-w4-topics"), socials_workspace(new_session, "prd299-w4-tother")
    key = mint_server_key(new_session, ws, WRITE)
    principal = f"sdk:{key['id']}"
    yield NS(ws=ws, other=other, ids=_seed(new_session, ws, other, principal), key=key["key"], principal=principal,
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _ref(bank, which, plan="plan"):
    return {"plan_id": bank.ids[plan], "topic_id": bank.ids[which]}


def _refused(bank, action, params):
    said = refused(bank.client, bank.key, action, params)
    assert count(bank.new_session, GRANTS, bank.ws) == 0
    return said


def _as(bank, handler, params, *, key=True):
    """The handler run as a granted key's call runs it (``turn_surface``), or as an agent's (``key=False``)."""
    from contextlib import nullcontext

    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery import handlers_social_topics

    s = bank.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=bank.principal) if key else nullcontext():
            return asyncio.run(getattr(handlers_social_topics, handler)(s, UUID(bank.ws), params))
    finally:
        s.close()


# ── update ──────────────────────────────────────────────────────────────────

def test_a_key_changes_its_own_unused_topic_on_the_call_in_plain_words(bank):
    answer = done(bank.client, bank.key, UPDATE, {**_ref(bank, "keys"), "angle": SAID_ANGLE})
    assert answer["topic"]["angle"] == PLAIN_ANGLE and answer["topic"]["added_by_this_key"] is True
    assert "created_by" not in answer["topic"]
    row = topic_row(bank.new_session, bank.ids["keys"])
    assert (row["angle"], row["created_by"]) == (PLAIN_ANGLE, bank.principal)
    assert count(bank.new_session, GRANTS, bank.ws) == 0


def test_a_key_pins_and_unpins_its_own_topic(bank):
    day = (datetime.now(timezone.utc).date() + timedelta(days=2)).isoformat()
    assert done(bank.client, bank.key, UPDATE, {**_ref(bank, "keys"), "pinned_on": day})["topic"]["pinned_on"] == day
    assert topic_row(bank.new_session, bank.ids["keys"])["pinned_on"] == day
    done(bank.client, bank.key, UPDATE, {**_ref(bank, "keys"), "pinned_on": None})
    assert topic_row(bank.new_session, bank.ids["keys"])["pinned_on"] is None


@pytest.mark.parametrize(("which", "plan", "said"), [
    ("persons", "plan", NOT_THE_KEYS), ("used", "plan", USED), ("elsewhere", "theirs", PLAN_NOT_FOUND),
], ids=["a-persons-topic", "a-used-topic", "another-workspace"])
def test_a_topic_not_the_keys_to_change_is_refused_and_left_as_it_was(bank, which, plan, said):
    before = topic_row(bank.new_session, bank.ids[which])
    assert _refused(bank, UPDATE, {**_ref(bank, which, plan), "angle": "A new angle."}) == said
    assert topic_row(bank.new_session, bank.ids[which]) == before


def test_an_agent_changes_a_persons_topic_as_before(bank):
    answer = _as(bank, "update_social_topic", {**_ref(bank, "persons"), "angle": "Meet Ana.", "_agent_id": 7},
                 key=False)
    assert answer["success"] is True and answer["topic"]["created_by"] == PERSON
    assert "added_by_this_key" not in answer["topic"]


# ── delete ──────────────────────────────────────────────────────────────────

def test_a_keys_delete_waits_and_its_card_names_the_topic_and_its_plan(bank):
    answer = done(bank.client, bank.key, DELETE, _ref(bank, "keys"))
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", DELETE)
    [reason] = grant_reasons(bank.new_session, bank.ws)
    assert f"'{KEYS_TOPIC}' (topic {bank.ids['keys']})" in reason and f"'{PLAN}' (Socials plan" in reason
    assert "no post was made from it" in reason
    assert topic_row(bank.new_session, bank.ids["keys"]) is not None


@pytest.mark.parametrize(("which", "said"), [("persons", NOT_THE_KEYS), ("used", USED)],
                         ids=["a-persons-topic", "a-used-topic"])
def test_a_delete_of_a_topic_not_the_keys_is_refused_and_nobody_is_asked(bank, which, said):
    assert _refused(bank, DELETE, _ref(bank, which)) == said
    assert topic_row(bank.new_session, bank.ids[which]) is not None


def test_granted_the_delete_removes_the_keys_topic_and_the_rule_holds_again(bank):
    answer = _as(bank, "delete_social_topic", _ref(bank, "keys"))
    assert (answer["success"], answer["topic_id"]) == (True, bank.ids["keys"]), answer
    assert topic_row(bank.new_session, bank.ids["keys"]) is None
    assert _as(bank, "delete_social_topic", _ref(bank, "persons")) == {"success": False, "error": NOT_THE_KEYS}
    assert topic_row(bank.new_session, bank.ids["persons"]) is not None


# ── every call ──────────────────────────────────────────────────────────────

def test_a_key_without_socials_write_is_refused_both(bank):
    reader = mint_server_key(bank.new_session, bank.ws, READ_ONLY)["key"]
    for action, params in ((UPDATE, {**_ref(bank, "keys"), "angle": "A new angle."}), (DELETE, _ref(bank, "keys"))):
        reply = run(bank.client, reader, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert topic_row(bank.new_session, bank.ids["keys"])["angle"] == "Why it matters."
    assert count(bank.new_session, GRANTS, bank.ws) == 0
