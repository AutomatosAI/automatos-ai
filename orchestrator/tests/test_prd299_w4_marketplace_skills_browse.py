"""PRD-299 wave 4 (marketplace-a): platform_browse_marketplace_skills reads what GET /api/v1/skills lists.

Through POST /api/v1/mcp with real keys, the real handler and the real database:

- each marketplace skill comes with its tags, version, source and files (path, type, size, tokens, load level,
  no summary); a skill with no file rows lists its SKILL.md when its prompt holds one;
- ``source`` and ``tags`` narrow the list (every tag named), ``offset`` pages it, and ``total`` counts every
  match whatever the page;
- a workspace's own skill and an inactive skill are never listed;
- a source, tags or offset past its bound is refused in its own sentence;
- a key without marketplace:read is refused.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import handlers_marketplace as handlers
from services.skill_records import PROMPT_SKILL_FILE
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w4_marketplace import new_tag, sweep, widget_tables

READ = ("mcp:connect", "marketplace:read")
OTHER = ("mcp:connect", "analytics:read")
BROWSE = "platform_browse_marketplace_skills"
SOURCE = "prd299-w4-kitchen"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _skill(s, name, *, tags, source=SOURCE, ws=None, active=True, body="Open with the day's specials."):
    return s.execute(text(
        "INSERT INTO skills (name, skill_type, workspace_id, is_active, description, prompt_template, tags, "
        "skill_source, skill_version) VALUES (:n, 'cognitive', CAST(:w AS uuid), :a, :n, :b, CAST(:t AS jsonb), "
        ":src, '2.1.0') RETURNING id"),
        {"n": name, "w": ws, "a": active, "b": body, "t": json.dumps(tags), "src": source}).scalar()


def _file(s, skill_id):
    s.execute(text(
        "INSERT INTO skill_files (skill_id, file_path, file_type, content_summary, file_size_bytes, "
        "estimated_tokens, load_level) VALUES (:s, 'resources/menu.md', 'resource', 'The menu.', 1200, 300, 3)"),
        {"s": skill_id})


def _seed(new_session, ws, tag):
    s = new_session()
    ids = {
        "bread": _skill(s, f"Bread {tag}", tags=["kitchen", "morning"]),
        "coffee": _skill(s, f"Coffee {tag}", tags=["kitchen"]),
        "desserts": _skill(s, f"Desserts {tag}", tags=["kitchen", "evening"], source="prd299-w4-pastry"),
        "eggs": _skill(s, f"Eggs {tag}", tags=["kitchen", "morning"], body=""),
    }
    _skill(s, f"Aprons {tag}", tags=["kitchen"], active=False)
    _skill(s, f"Ours {tag}", tags=["kitchen"], ws=ws)
    _file(s, ids["coffee"])
    s.commit()
    s.close()
    return ids


@pytest.fixture
def shop(new_session, monkeypatch):
    tag = new_tag()
    ws = make_workspace(new_session, "prd299-w4-skills")
    ids = _seed(new_session, ws, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, OTHER)}
    yield NS(ws=ws, tag=tag, ids=ids, keys=keys, new_session=new_session, client=route_client(monkeypatch))
    sweep(new_session, (ws,), tag)


def _run(shop, params, scopes=READ):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": BROWSE, "params": params})


def _browse(shop, **params):
    reply = _run(shop, {"search": shop.tag, **params})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _names(answer):
    return [skill["name"].split(" ")[0] for skill in answer["skills"]]


def test_the_catalogue_skills_by_name_never_a_workspaces_own_or_an_inactive_one(shop):
    answer = _browse(shop)
    assert _names(answer) == ["Bread", "Coffee", "Desserts", "Eggs"]
    assert (answer["count"], answer["total"]) == (4, 4)


def test_each_skill_carries_its_tags_version_source_and_files(shop):
    skills = {skill["name"].split(" ")[0]: skill for skill in _browse(shop)["skills"]}
    assert (skills["Bread"]["tags"], skills["Bread"]["skill_version"], skills["Bread"]["skill_source"]) == (
        ["kitchen", "morning"], "2.1.0", SOURCE)
    assert skills["Coffee"]["files"] == [{"file_path": "resources/menu.md", "file_type": "resource",
                                          "file_size_bytes": 1200, "estimated_tokens": 300, "load_level": 3}]
    (prompt_file,) = skills["Bread"]["files"]
    assert prompt_file["file_path"] == PROMPT_SKILL_FILE and "content_summary" not in prompt_file
    assert skills["Eggs"]["files"] == []


def test_source_and_tags_narrow_the_list(shop):
    assert _names(_browse(shop, source="prd299-w4-pastry")) == ["Desserts"]
    assert _names(_browse(shop, tags=["morning"])) == ["Bread", "Eggs"]
    assert _names(_browse(shop, tags=["kitchen", "evening"])) == ["Desserts"]
    assert _names(_browse(shop, source=SOURCE, tags=["morning"])) == ["Bread", "Eggs"]


def test_offset_pages_the_list_and_total_counts_every_match(shop):
    answer = _browse(shop, limit=2, offset=2)
    assert _names(answer) == ["Desserts", "Eggs"]
    assert (answer["count"], answer["total"]) == (2, 4)


@pytest.mark.parametrize("params, sentence", [
    ({"source": "s" * 101}, handlers.SKILL_SOURCE_REFUSED),
    ({"tags": [f"t{n}" for n in range(11)]}, handlers.SKILL_TAGS_REFUSED),
    ({"tags": ["t" * 65]}, handlers.SKILL_TAGS_REFUSED),
    ({"tags": "kitchen"}, handlers.SKILL_TAGS_REFUSED),
    ({"offset": -1}, handlers.SKILL_OFFSET_REFUSED),
    ({"offset": 10001}, handlers.SKILL_OFFSET_REFUSED),
    ({"offset": "2"}, handlers.SKILL_OFFSET_REFUSED),
    ({"offset": True}, handlers.SKILL_OFFSET_REFUSED),
])
def test_a_bound_passed_is_refused_in_its_own_sentence(shop, params, sentence):
    reply = _run(shop, params)
    assert reply["isError"] is True and sentence in tool_text(reply)


def test_off_a_keys_turn_the_browse_reads_the_same(shop):
    s = shop.new_session()
    try:
        answer = asyncio.run(handlers.browse_marketplace_skills(s, UUID(shop.ws), {"search": shop.tag}))
    finally:
        s.close()
    assert _names(answer) == ["Bread", "Coffee", "Desserts", "Eggs"]
    assert answer["total"] == 4


def test_a_key_without_marketplace_read_is_refused(shop):
    reply = _run(shop, {}, OTHER)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
