"""PRD-299 wave 4 (memory): a key lists the memory profiles its workspace can pick.

Through POST /api/v1/mcp with real keys (``platform_list_memory_profiles``), and against the REST route's own
answer:

- a key holding memory:read reads the seeded profiles and its workspace's own (which replaces a seeded one with
  its slug), each by slug with its name, description, focus, what to keep and skip, its examples and whether the
  platform seeded it, and whether profiles apply on this install; another workspace's own profile is not read;
- the action and ``GET /api/v1/memory/profiles`` answer the same profiles, from one function;
- a key without memory:read is refused.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, \
    tool_json, tool_text

READ = ("mcp:connect", "memory:read")
OTHER = ("mcp:connect", "analytics:read")
LIST = "platform_list_memory_profiles"
TABLES = ("tool_execution_logs", "memory_profiles", "sdk_api_keys")
FIELDS = {"slug", "name", "description", "focus", "keep", "skip", "examples", "seeded"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.memory_profiles import MemoryProfile

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    MemoryProfile.__table__.create(eng, checkfirst=True)  # a test database built before the table
    yield eng
    eng.dispose()


def _own(s, ws, slug, name):
    from core.models.memory_profiles import MemoryProfile

    s.add(MemoryProfile(workspace_id=uuid.UUID(ws), slug=slug, name=name, description="", focus=f"{name}'s focus.",
                        keep=["what failed"], skip=["status pings"], examples=[]))


@pytest.fixture
def world(new_session, monkeypatch):
    from core.seeds.seed_memory_profiles import seed_memory_profiles

    ws, other = make_workspace(new_session, "prd299-w4-profiles"), make_workspace(new_session, "prd299-w4-other")
    s = new_session()
    seed_memory_profiles(s)
    _own(s, ws, "customer", "Acme's own customer")
    _own(s, ws, "acme-on-call", "Acme on-call")
    _own(s, other, "elsewhere", "Another workspace's")
    s.commit()
    s.close()
    yield NS(ws=ws, other=other, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def test_a_key_lists_the_seeded_profiles_and_its_workspaces_own(world, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "MEMORY_PROFILES_ENABLED", True)
    key = mint_server_key(world.new_session, world.ws, READ)["key"]
    reply = call_tool(world.client, key, LIST, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    by_slug = {profile["slug"]: profile for profile in answer["profiles"]}
    assert answer["enabled"] is True and answer["count"] == len(by_slug)
    assert {"general", "acme-on-call"} <= set(by_slug) and "elsewhere" not in by_slug
    assert by_slug["customer"]["name"] == "Acme's own customer" and by_slug["customer"]["seeded"] is False
    assert by_slug["general"]["seeded"] is True
    assert all(set(profile) == FIELDS for profile in answer["profiles"])
    assert by_slug["acme-on-call"]["keep"] == ["what failed"]


def test_the_action_and_the_rest_route_answer_the_same_profiles(world):
    from api.memory_profiles import list_memory_profiles as rest_list
    from modules.tools.discovery.handlers_memory_profiles import list_memory_profiles

    s = world.new_session()
    try:
        rest = rest_list(ctx=NS(workspace_id=world.ws), db=s)
        action = asyncio.run(list_memory_profiles(s, uuid.UUID(world.ws), {}))
    finally:
        s.close()
    assert action["profiles"] == rest["profiles"] and action["enabled"] == rest["enabled"]


def test_a_key_without_memory_read_is_refused(world):
    key = mint_server_key(world.new_session, world.ws, OTHER)["key"]
    reply = call_tool(world.client, key, "run_action", {"action": LIST, "params": {}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_a_profile_list_that_cannot_be_read_answers_one_sentence(world, monkeypatch):
    from modules.memory import memory_profiles
    from modules.tools.discovery.handlers_memory_profiles import PROFILES_UNREAD, list_memory_profiles

    def down(db, workspace_id):
        raise RuntimeError("relation memory_profiles is not there")

    monkeypatch.setattr(memory_profiles, "profiles_for_workspace", down)
    s = world.new_session()
    try:
        answer = asyncio.run(list_memory_profiles(s, uuid.UUID(world.ws), {}))
    finally:
        s.close()
    assert answer == {"success": False, "error": PROFILES_UNREAD}
