"""PRD-299 wave 4 (part marketplace-b): a server key reads a skill's record and has skills recommended for a task.

Through POST /api/v1/mcp with real keys, the real handlers and the real database, and the handlers and routes
called directly for every other turn:

- skills:read: platform_get_skill reads a skill its workspace owns and any Marketplace skill, active or not, never
  another workspace's own skill (it answers as not found, on every turn). A key never reads where a skill sits on
  the install's server or where it was fetched from; a file's summary (a line of the skill's text) only where
  platform_get_skill_content would give it the text: an active skill its workspace owns or a Marketplace skill it
  switched on. A skill id that is no whole number is refused in its own sentence;
- off a key's turn the record is given as REST gives it;
- platform_recommend_skills scores the Marketplace's active skills and the workspace's own, never another
  workspace's own skill, on every turn; POST /api/v1/skills/recommend answers through the same function;
- a key without the scope is refused each action.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_skill_reads import SKILL_NOT_FOUND
from modules.tools.discovery.read_bounds import NOT_WHOLE, REQUIRED
from modules.tools.discovery.skill_key_view import KEY_NEVER
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_catalogue import sweep

SKILLS = ("mcp:connect", "skills:read")
OTHER = ("mcp:connect", "marketplace:read")
GET, RECOMMEND = "platform_get_skill", "platform_recommend_skills"
TABLES = ("tool_execution_logs", "workspace_enabled_skills", "skills", "sdk_api_keys")
SERVER_PATH = "/srv/skills/kiosk"
FETCHED_FROM = "https://git.example.invalid/skills.git"
MAX_SKILL_ID = 2_147_483_647


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _skill(s, name, category, ws=None, active=True):
    return s.execute(text(
        "INSERT INTO skills (name, skill_type, category, workspace_id, is_active, description, prompt_template, "
        "filesystem_path, git_repo_url, git_commit_sha, created_at, updated_at) VALUES (:n, 'cognitive', :c, "
        "CAST(:w AS uuid), :a, :n, :p, :path, :git, 'abc123', now(), now()) RETURNING id"),
        {"n": name, "c": category, "w": ws, "a": active, "p": f"# {name}\nGreet each guest by name.",
         "path": SERVER_PATH, "git": FETCHED_FROM}).scalar()


def _seed(new_session, ws, other, tag):
    """Marketplace skills (one ``ws`` switched on, one it did not, one inactive), ``ws``'s own and ``other``'s
    own, all of one category no other test uses."""
    category = f"cat{tag}"
    s = new_session()
    skills = {"switched_on": _skill(s, f"kiosk{tag}on", category), "not_on": _skill(s, f"kiosk{tag}off", category),
              "inactive": _skill(s, f"kiosk{tag}dead", category, active=False),
              "own": _skill(s, f"kiosk{tag}own", category, ws=ws),
              "theirs": _skill(s, f"kiosk{tag}theirs", category, ws=other)}
    s.execute(text("INSERT INTO workspace_enabled_skills (workspace_id, skill_id) VALUES (CAST(:w AS uuid), :s)"),
              {"w": ws, "s": skills["switched_on"]})
    s.commit()
    s.close()
    return skills, category


@pytest.fixture
def shelf(new_session, monkeypatch):
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-skills"), make_workspace(new_session, "prd299-skills-other")
    skills, category = _seed(new_session, ws, other, tag)
    yield NS(ws=ws, other=other, tag=tag, skills=skills, category=category, new_session=new_session,
             client=route_client(monkeypatch), key=mint_server_key(new_session, ws, SKILLS)["key"])
    sweep(new_session, (ws, other), TABLES, (
        ("DELETE FROM skills WHERE workspace_id IS NULL AND category = :c", {"c": category}),))


def _get(shelf, skill_id):
    return call_tool(shelf.client, shelf.key, "run_action", {"action": GET, "params": {"skill_id": skill_id}})


def _record(reply):
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)["skill"]


def _direct(shelf, handler, params):
    s = shelf.new_session()
    try:
        return asyncio.run(handler(s, UUID(shelf.ws), params))
    finally:
        s.close()


# ── platform_get_skill ───────────────────────────────────────────────────────


def test_a_key_reads_its_own_skill_with_its_files_and_never_where_it_sits_or_came_from(shelf):
    reply = call_tool(shelf.client, shelf.key, GET, {"skill_id": shelf.skills["own"]})
    record = _record(reply)
    assert (record["id"], record["name"], record["category"]) == (shelf.skills["own"], f"kiosk{shelf.tag}own",
                                                                  shelf.category)
    assert not set(KEY_NEVER) & set(record)
    assert SERVER_PATH not in tool_text(reply) and FETCHED_FROM not in tool_text(reply)
    files = record["files"]
    assert [each["file_path"] for each in files] == ["SKILL.md"]
    assert files[0]["content_summary"] == f"kiosk{shelf.tag}own" and files[0]["estimated_tokens"] > 0
    assert record["estimated_tokens"] == files[0]["estimated_tokens"] and record["is_active"] is True


def test_a_marketplace_skill_gives_its_files_summary_only_when_the_workspace_switched_it_on(shelf):
    switched_on = _record(_get(shelf, shelf.skills["switched_on"]))
    assert switched_on["files"][0]["content_summary"] == f"kiosk{shelf.tag}on"
    not_on = _record(_get(shelf, shelf.skills["not_on"]))
    assert not_on["name"] == f"kiosk{shelf.tag}off" and not_on["files"][0]["content_summary"] is None
    inactive = _record(_get(shelf, shelf.skills["inactive"]))
    assert inactive["is_active"] is False and inactive["files"][0]["content_summary"] is None


def test_another_workspaces_skill_answers_as_not_found_on_every_turn(shelf):
    from modules.tools.discovery.handlers_skill_reads import get_skill_record

    reply = _get(shelf, shelf.skills["theirs"])
    assert (reply["isError"], tool_text(reply)) == (True, SKILL_NOT_FOUND)
    assert _direct(shelf, get_skill_record, {"skill_id": shelf.skills["theirs"]}) == {
        "success": False, "error": SKILL_NOT_FOUND}


def test_a_skill_id_that_is_no_whole_number_is_refused(shelf):
    own = shelf.skills["own"]
    for said in (str(own), True, own + 0.5, 0):
        reply = _get(shelf, said)
        assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="skill_id", low=1,
                                                                             high=MAX_SKILL_ID, said=said)), said
    reply = _get(shelf, None)
    assert (reply["isError"], tool_text(reply)) == (True, REQUIRED.format(name="skill_id"))


def test_off_a_keys_turn_the_record_is_given_as_rest_gives_it(shelf):
    from api.skills import get_skill_details
    from modules.tools.discovery.handlers_skill_reads import get_skill_record

    answer = _direct(shelf, get_skill_record, {"skill_id": str(shelf.skills["not_on"])})
    record = answer["skill"]
    assert (record["filesystem_path"], record["git_repo_url"]) == (SERVER_PATH, FETCHED_FROM)
    assert record["files"][0]["content_summary"] == f"kiosk{shelf.tag}off"
    s = shelf.new_session()
    try:
        ctx = NS(workspace_id=UUID(shelf.ws), user=NS(system_role="user"), admin_all_workspaces=False)
        shown = get_skill_details(shelf.skills["not_on"], ctx=ctx, db=s)
    finally:
        s.close()
    assert (shown.filesystem_path, shown.git_repo_url, shown.files[0].file_path) == (SERVER_PATH, FETCHED_FROM,
                                                                                    "SKILL.md")


# ── platform_recommend_skills ────────────────────────────────────────────────


def _task(shelf):
    return " ".join(f"kiosk{shelf.tag}{suffix}" for suffix in ("on", "off", "dead", "own", "theirs"))


def test_a_key_is_recommended_the_marketplaces_skills_and_its_own_never_another_workspaces(shelf):
    reply = call_tool(shelf.client, shelf.key, RECOMMEND, {"task_description": _task(shelf),
                                                           "task_type": shelf.category, "limit": 20})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    named = {row["skill_id"] for row in answer["recommendations"]}
    assert named == {shelf.skills["switched_on"], shelf.skills["not_on"], shelf.skills["own"]}
    assert answer["count"] == 3
    assert all(row["confidence"] > 0 and row["reasoning"] for row in answer["recommendations"])


def test_off_a_keys_turn_and_on_rest_the_recommendation_reads_the_same_skills(shelf):
    from api.skills import SkillRecommendationRequest, recommend_skills
    from modules.tools.discovery.handlers_skill_reads import recommend_skills_for_task

    answer = _direct(shelf, recommend_skills_for_task, {"task_description": _task(shelf),
                                                        "task_type": shelf.category, "limit": 20})
    expected = {shelf.skills["switched_on"], shelf.skills["not_on"], shelf.skills["own"]}
    assert {row["skill_id"] for row in answer["recommendations"]} == expected
    s = shelf.new_session()
    try:
        request = SkillRecommendationRequest(task_description=_task(shelf), task_type=shelf.category, limit=20)
        rows = recommend_skills(request, ctx=NS(workspace_id=UUID(shelf.ws)), db=s)
    finally:
        s.close()
    assert {row.skill_id for row in rows} == expected


def test_a_recommendation_past_its_bounds_is_refused(shelf):
    run = {"action": RECOMMEND, "params": {"task_description": "x", "limit": 21}}
    reply = call_tool(shelf.client, shelf.key, "run_action", run)
    assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="limit", low=1, high=20, said=21))
    run = {"action": RECOMMEND, "params": {"task_description": "   "}}
    reply = call_tool(shelf.client, shelf.key, "run_action", run)
    assert (reply["isError"], tool_text(reply)) == (True, REQUIRED.format(name="task_description"))


# ── scopes ───────────────────────────────────────────────────────────────────


def test_a_key_without_the_scope_is_refused_each_action(shelf):
    other = mint_server_key(shelf.new_session, shelf.ws, OTHER)["key"]
    for action, params in ((GET, {"skill_id": shelf.skills["own"]}), (RECOMMEND, {"task_description": "x"})):
        reply = call_tool(shelf.client, other, "run_action", {"action": action, "params": params})
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
