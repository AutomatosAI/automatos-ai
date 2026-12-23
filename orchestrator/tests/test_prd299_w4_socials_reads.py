"""PRD-299 Wave 4 (socials-a): a server key holding socials:read reads its workspace's Socials plans over MCP.

Through POST /api/v1/mcp, with real keys and the real handlers (modules/tools/discovery/handlers_social_plans.py,
social_plan_key_view.py):

- platform_list_social_plans lists the workspace's plans, newest first, each with its bank's counts; a key reads
  no created_by and no approved_by (a member's id or email), and the plan's settings by their documented names:
  its make settings without the make tick's records;
- platform_get_social_plan_insights gives a plan's health items and its proposals; another workspace's plan
  answers as not found;
- platform_get_social_plan gives a key the plan as the list does (its sources by their documented names), and its
  bank gives each topic's id, angle, pinned day and the post made from it, and to a key whether this key added it,
  never who did;
- a key without socials:read is refused each; with Socials off each is refused in the Socials tools' own words;
- an agent's read is the handler's whole answer (created_by included), with no added_by_this_key.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.social_plan_refs import PLAN_NOT_FOUND
from tests.helpers_prd299 import drop_workspace, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w4_socials import (
    PERSON,
    PERSON_EMAIL,
    SOCIALS_OFF,
    TABLES,
    done,
    refused,
    run,
    seed_plan,
    seed_topic,
    socials_workspace,
    switch_on,
)

READ = ("mcp:connect", "socials:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
LIST, INSIGHTS, GET = "platform_list_social_plans", "platform_get_social_plan_insights", "platform_get_social_plan"
PLAN, OLDER, THEIRS = "Opening month", "Spring roast", "Elsewhere plan"
NOTIFIED = {"batch_ready": "2026-12-01"}
KEYS_TOPIC, PERSONS_TOPIC = "Why we rest our beans", "Meet the roaster"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, principal):
    from modules.socials import plans

    s = new_session()
    try:
        older = seed_plan(s, ws, OLDER, created_at=datetime.now(timezone.utc) - timedelta(days=1))
        plan = seed_plan(s, ws, PLAN, approved_by=PERSON_EMAIL,
                         make={**plans.validate_make(plans.NEW_PLAN_MAKE), "notified": NOTIFIED})
        ids = {"older": older, "plan": plan, "theirs": seed_plan(s, other, THEIRS),
               "keys_topic": seed_topic(s, ws, plan, KEYS_TOPIC, principal),
               "persons_topic": seed_topic(s, ws, plan, PERSONS_TOPIC, PERSON)}
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def plans_desk(new_session, monkeypatch):
    switch_on(monkeypatch)
    ws, other = socials_workspace(new_session, "prd299-w4-plans"), socials_workspace(new_session, "prd299-w4-other")
    key = mint_server_key(new_session, ws, READ)
    principal = f"sdk:{key['id']}"
    yield NS(ws=ws, other=other, ids=_seed(new_session, ws, other, principal), key=key["key"], principal=principal,
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


@pytest.fixture
def quiet_health(monkeypatch):
    """The plan's health readings, stood in for as tests/test_prd251cw4_plan_insights.py does."""
    from core import media_render_quota
    from modules.socials import capabilities, media_caps

    monkeypatch.setattr(media_render_quota, "render_quota",
                        lambda db, workspace, now=None: NS(used_minutes=90.0, quota_minutes=100.0))
    monkeypatch.setattr(media_caps, "media_spend",
                        lambda db, workspace, post_id=None, now=None: NS(month_usd=1.0, monthly_cap_usd=30.0))
    monkeypatch.setattr(capabilities, "social_channels", lambda db, ws: [NS(toolkit="linkedin")])


def _shows_no_person(answer):
    shown = json.dumps(answer, default=str)
    return PERSON not in shown and PERSON_EMAIL not in shown


# ── platform_list_social_plans ──────────────────────────────────────────────

def test_a_key_lists_its_workspaces_plans_newest_first_with_no_person(plans_desk):
    answer = done(plans_desk.client, plans_desk.key, LIST, {})
    assert [row["name"] for row in answer["plans"]] == [PLAN, OLDER] and answer["total"] == 2
    first = answer["plans"][0]
    assert first["bank"] == {"topics": 2, "unused": 2}
    assert "created_by" not in first and "approved_by" not in first
    assert _shows_no_person(answer) and THEIRS not in json.dumps(answer)


def test_a_key_reads_a_plans_settings_by_their_documented_names(plans_desk):
    from modules.socials import plans

    [first, _older] = done(plans_desk.client, plans_desk.key, LIST, {})["plans"]
    assert "notified" not in first["make"] and first["make"]["rhythm"] == plans.WEEKLY
    assert set(first["sources"]) == {"knowledge", "deliverables", "website", "github", "notes", "never_say"}
    assert set(first["research"]) == {"enabled", "day", "time", "repeat_after_days"}


def test_an_agents_list_is_the_handlers_whole_answer(plans_desk):
    from modules.tools.discovery.handlers_social_plans import list_social_plans

    s = plans_desk.new_session()
    try:
        answer = asyncio.run(list_social_plans(s, UUID(plans_desk.ws), {"_agent_id": 7}))
    finally:
        s.close()
    first = answer["plans"][0]
    assert (first["created_by"], first["approved_by"], first["make"]["notified"]) == (PERSON, PERSON_EMAIL, NOTIFIED)


# ── platform_get_social_plan_insights ───────────────────────────────────────

def test_a_key_reads_a_plans_health_and_proposals(plans_desk, quiet_health):
    answer = done(plans_desk.client, plans_desk.key, INSIGHTS, {"plan_id": plans_desk.ids["plan"]})
    assert (answer["plan_id"], answer["name"]) == (plans_desk.ids["plan"], PLAN)
    assert {item["id"] for item in answer["health"]} >= {"cap_close"}
    assert all(set(item) == {"id", "title", "detail", "action"} for item in answer["health"])
    assert answer["proposals"] == []  # no post of the plan went out and was read
    assert _shows_no_person(answer)


def test_another_workspaces_plan_answers_as_not_found(plans_desk, quiet_health):
    for action in (INSIGHTS, GET):
        said = refused(plans_desk.client, plans_desk.key, action, {"plan_id": plans_desk.ids["theirs"]})
        assert said == PLAN_NOT_FOUND and THEIRS not in said, action


# ── platform_get_social_plan ────────────────────────────────────────────────

DOCUMENTED_SOURCES = {"knowledge", "deliverables", "website", "github", "notes", "never_say"}


def _stored_sources(new_session, plan_id, sources):
    from core.models.socials import SocialCampaign

    s = new_session()
    try:
        s.get(SocialCampaign, UUID(plan_id)).sources = sources
        s.commit()
    finally:
        s.close()


def test_a_keys_read_of_one_plan_gives_its_sources_by_their_documented_names(plans_desk):
    from modules.socials import plans
    from modules.tools.discovery.handlers_socials import get_social_plan

    _stored_sources(plans_desk.new_session, plans_desk.ids["plan"], {**plans.validate_sources(None), "kept": "aside"})
    answer = done(plans_desk.client, plans_desk.key, GET, {"plan_id": plans_desk.ids["plan"]})
    assert set(answer["plan"]["sources"]) == DOCUMENTED_SOURCES and answer["plan"]["name"] == PLAN
    s = plans_desk.new_session()
    try:
        agents = asyncio.run(get_social_plan(s, UUID(plans_desk.ws), {"plan_id": plans_desk.ids["plan"]}))
    finally:
        s.close()
    assert agents["plan"]["sources"]["kept"] == "aside"


# ── platform_get_social_plan's bank ─────────────────────────────────────────

def test_a_keys_bank_rows_name_each_topic_and_whether_this_key_added_it(plans_desk):
    answer = done(plans_desk.client, plans_desk.key, GET, {"plan_id": plans_desk.ids["plan"]})
    bank = {row["title"]: row for row in answer["bank"]}
    assert bank[KEYS_TOPIC]["added_by_this_key"] is True and bank[PERSONS_TOPIC]["added_by_this_key"] is False
    assert bank[KEYS_TOPIC]["id"] == plans_desk.ids["keys_topic"]
    assert set(bank[PERSONS_TOPIC]) == {"id", "title", "angle", "formats", "used", "used_post_id", "facts",
                                        "pinned_on", "added_by_this_key"}
    assert bank[PERSONS_TOPIC]["facts"] == 1 and _shows_no_person(answer["bank"])


def test_an_agents_bank_rows_name_each_topic_and_no_one(plans_desk):
    from modules.tools.discovery.handlers_socials import get_social_plan

    s = plans_desk.new_session()
    try:
        answer = asyncio.run(get_social_plan(s, UUID(plans_desk.ws), {"plan_id": plans_desk.ids["plan"]}))
    finally:
        s.close()
    rows = {row["title"]: row for row in answer["bank"]}
    assert set(rows[KEYS_TOPIC]) == {"id", "title", "angle", "formats", "used", "used_post_id", "facts", "pinned_on"}


# ── every turn ──────────────────────────────────────────────────────────────

def test_a_key_without_socials_read_is_refused_each(plans_desk):
    board = mint_server_key(plans_desk.new_session, plans_desk.ws, BOARD_ONLY)["key"]
    for action, params in ((LIST, {}), (INSIGHTS, {"plan_id": plans_desk.ids["plan"]})):
        reply = run(plans_desk.client, board, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action


def test_with_socials_off_each_is_refused_in_the_socials_words(new_session, monkeypatch):
    from modules.socials.settings import SOCIALS_OFF_FOR_WORKSPACE

    switch_on(monkeypatch)
    ws = socials_workspace(new_session, "prd299-w4-plans-off", SOCIALS_OFF)
    try:
        key = mint_server_key(new_session, ws, READ)["key"]
        client = route_client(monkeypatch)
        for action, params in ((LIST, {}), (INSIGHTS, {"plan_id": str(uuid4())})):
            assert SOCIALS_OFF_FOR_WORKSPACE in refused(client, key, action, params), action
    finally:
        drop_workspace(new_session, ws, TABLES)
