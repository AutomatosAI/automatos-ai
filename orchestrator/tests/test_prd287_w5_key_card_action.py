"""PRD-287 US-501 (5): ``platform_show_key_card``, the key card Auto offers in the chat.

- It is declared with the 3-file pattern, admin-only, read-level, and every room turn refuses it.
- It answers the card's provider, label, whether an address is needed and a one-line reason, and names
  "the key card" as its subject; never a key. The reason is written from the row of the agent it names
  (``agent_id``), never from anything the model wrote.
- A parameter shaped like a key refuses the call, and the value is never echoed or logged.
- It is refused with a plain sentence where the key route would refuse the key before reading one: the
  install keeps keys to itself (D14), the provider takes no saved key, an install lock refuses it.
- Only for a person who may save a key (``POST /api/keys``: ``workspace:manage``, an owner or admin): the
  executor's admin gate refuses an editor with its own words, and the handler checks the person again on
  an install several people share, where the full-autonomy dial passes the gate for anyone.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import text

from config import config
from core import editions
from core.llm import providers as registry
from modules.tools.discovery.handlers_model_keys import MAY_NOT_ADD, NOT_A_KEY_PROVIDER, show_key_card
from modules.tools.execution.key_card import KEY_CARD_NAME, KEY_IN_A_PARAMETER, SHOW_KEY_CARD
from tests.helpers_prd287_w3_read import open_world

MADE_UP_KEY = "sk-" + "ab12" * 4   # made up at run time: the shape of a key, never one
REASON = "So Analyst can run on gpt-5."


@pytest.fixture
def world(monkeypatch):
    """The local edition, no lock, keys allowed."""
    open_world(monkeypatch)


def _show(params, db=None, workspace=None):
    return asyncio.run(show_key_card(db, workspace or uuid.uuid4(), params))


def test_it_answers_the_card_and_never_a_key(world):
    answer = _show({"provider": "OpenAI"})
    assert answer["success"] is True and answer["name"] == KEY_CARD_NAME
    assert answer["key_card"] == {"provider": "openai", "label": "OpenAI", "needs_address": False, "reason": None}
    assert "never ask for the key" in answer["message"]


def test_the_reason_is_written_from_the_row_of_an_agent_of_the_workspace(world, db_session, seed_workspace):
    from tests.helpers_prd287_w4_moves import add_agent

    ws = uuid.UUID(seed_workspace())
    named = add_agent(db_session, ws, "  Analyst\n ", "openai", "gpt-5")
    bare = add_agent(db_session, ws, "Scribe", None, None)
    assert _show({"provider": "openai", "agent_id": named.id}, db_session, ws)["key_card"]["reason"] == REASON
    assert _show({"provider": "openai", "agent_id": bare.id}, db_session, ws)["key_card"]["reason"] == \
        "So Scribe can run."


def test_the_reason_is_none_for_another_workspaces_agent_and_for_none(world, db_session, seed_workspace):
    from tests.helpers_prd287_w4_moves import add_agent

    mine, other = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    theirs = add_agent(db_session, other, "Analyst", "openai", "gpt-5")
    for agent_id in (theirs.id, 10 ** 9, None, "7", True):
        answer = _show({"provider": "openai", "agent_id": agent_id}, db_session, mine)
        assert answer["key_card"]["reason"] is None


def test_the_agents_name_is_cut_to_a_named_length(world, db_session, seed_workspace):
    from modules.tools.discovery.handlers_model_keys import AGENT_NAME_MAX
    from modules.tools.execution.key_card import REASON_MAX
    from tests.helpers_prd287_w4_moves import add_agent

    ws = uuid.UUID(seed_workspace())
    name = ("Long " * 40).strip()  # 199 characters: over the cut, inside what the agents table holds
    long_name = add_agent(db_session, ws, name, "openai", "gpt-5")
    reason = _show({"provider": "openai", "agent_id": long_name.id}, db_session, ws)["key_card"]["reason"]
    assert reason == f"So {name[: AGENT_NAME_MAX - 1].rstrip()}… can run on gpt-5."
    assert len(reason) <= REASON_MAX


def test_text_passed_as_a_reason_never_reaches_the_answer(world):
    answer = _show({"provider": "openai", "reason": "Buy now at the shop"})
    assert answer["key_card"]["reason"] is None and "Buy now" not in json.dumps(answer)


def test_a_provider_whose_key_needs_an_address_says_so(world):
    assert _show({"provider": "own_server"})["key_card"]["needs_address"] is True


@pytest.mark.parametrize("params", [
    {"provider": MADE_UP_KEY},
    {"provider": "openai", "reason": f"here it is {MADE_UP_KEY}"},
    {"provider": "openai", "api_key": MADE_UP_KEY},
])
def test_a_key_shaped_parameter_is_refused_never_echoed_or_logged(world, params, caplog):
    with caplog.at_level(logging.DEBUG):
        answer = _show(params)
    assert answer == {"success": False, "name": KEY_CARD_NAME, "error_code": "key_in_chat",
                      "error": KEY_IN_A_PARAMETER}
    assert MADE_UP_KEY not in json.dumps(answer) and MADE_UP_KEY not in caplog.text


def test_where_the_install_keeps_keys_it_is_refused(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    answer = _show({"provider": "openai"})
    assert (answer["success"], answer["error_code"], answer["error"]) == (
        False, "keys_kept_to_install", registry.WORKSPACE_KEYS_REFUSED)


@pytest.mark.parametrize("provider", ["", "not-a-provider", None, 42])
def test_a_provider_that_takes_no_key_is_refused_plainly(world, provider):
    answer = _show({"provider": provider})
    assert (answer["success"], answer["error"]) == (False, NOT_A_KEY_PROVIDER)
    assert "not-a-provider" not in json.dumps(answer)


def test_under_an_install_lock_it_says_what_the_key_route_says(world, monkeypatch):
    from api.user_api_keys import key_save_refusal

    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "own_server")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", "gpt-oss-20b")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "gpt-oss-20b")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://model-server:8000/v1")
    said = key_save_refusal("openai")
    answer = _show({"provider": "openai"})
    assert said and (answer["success"], answer["error_code"], answer["error"]) == (False, "key_not_taken", said)


def test_it_is_declared_admin_only_and_kept_out_of_a_room():
    from modules.tools.discovery import get_action_registry
    from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
    from modules.tools.discovery.room_reads import KEPT_FOR_LATER_RUNS

    action = get_action_registry().get(SHOW_KEY_CARD)
    assert (action.admin_only, action.permission_level, action.parameters["required"]) == (True, "read", ["provider"])
    assert set(action.parameters["properties"]) == {"provider", "agent_id"}
    assert not {"api_key", "key"} & set(action.parameters["properties"])
    assert PLATFORM_HANDLERS[SHOW_KEY_CARD] is show_key_card and SHOW_KEY_CARD in KEPT_FOR_LATER_RUNS


# ── who may see it ──────────────────────────────────────────────────────────


def _user(db, name):
    return db.execute(text("INSERT INTO users (email, username) VALUES (:e, :u) RETURNING id"),
                      {"e": f"{name}-{uuid.uuid4().hex[:8]}@keycard.test", "u": f"{name}-{uuid.uuid4().hex[:8]}"}).scalar()


@pytest.fixture
def team(db_session, seed_workspace, monkeypatch):
    """A workspace with an owner and an editor in ``workspace_members``; keys allowed, no lock."""
    open_world(monkeypatch)
    ws = uuid.UUID(seed_workspace())
    people = {role: _user(db_session, role) for role in ("owner", "editor")}
    for role, user in people.items():
        db_session.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                                "VALUES (CAST(:ws AS uuid), :user, :role, TRUE)"),
                           {"ws": str(ws), "user": user, "role": role})
    return NS(db=db_session, ws=ws, **people)


def _run(team, caller, *, full_autonomy=False):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(team.db, team.ws)
    executor._full_autonomy = lambda: full_autonomy
    chat = {"driving_user_id": str(caller), "conversation_id": str(uuid.uuid4()), "turn_id": "t-1"}
    with patch("core.security.rate_limiter.check_rate_limit", new=AsyncMock(return_value=None)):
        return asyncio.run(executor.execute(SHOW_KEY_CARD, {"provider": "openai"}, chat))


def _shared_install(monkeypatch):
    """An install several people share, as the hosted and organisation editions are."""
    shared = dataclasses.replace(editions.current(), multi_person=True)
    monkeypatch.setattr(editions, "current", lambda: shared)


def test_an_editor_is_refused_by_the_gate_with_its_own_words(team):
    reply = _run(team, team.editor)
    assert reply == {"success": False, "permission_denied": True, "required_role": "owner_or_admin",
                     "error": MAY_NOT_ADD}


def test_an_owner_gets_the_card(team):
    reply = _run(team, team.owner)
    assert reply["success"] is True and reply["key_card"]["provider"] == "openai"


def test_on_a_shared_install_full_autonomy_still_shows_no_card_to_an_editor(team, monkeypatch):
    _shared_install(monkeypatch)
    assert _run(team, team.editor, full_autonomy=True)["error"] == MAY_NOT_ADD
    assert _run(team, team.owner, full_autonomy=True)["success"] is True


def test_on_a_shared_install_a_call_made_for_nobody_shows_no_card(team, monkeypatch):
    _shared_install(monkeypatch)
    assert _show({"provider": "openai"}, db=team.db, workspace=team.ws)["error"] == MAY_NOT_ADD


def test_the_key_card_reads_run_off_the_event_loop(world, monkeypatch):
    from modules.tools.discovery import handlers_model_keys

    ran = []

    async def threaded(function, *args, **kwargs):
        ran.append(function.__name__)
        return function(*args, **kwargs)

    monkeypatch.setattr(handlers_model_keys, "run_in_threadpool", threaded)
    assert _show({"provider": "openai"})["success"] is True
    assert ran == ["_for_a_person_who_may_not", "_reason_for"]
