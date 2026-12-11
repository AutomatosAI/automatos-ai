"""PRD-299 Wave 4 (socials-b): a server key reads and fills the workspace's Socials campaigns.

Through POST /api/v1/mcp, with real keys (modules/tools/discovery/handlers_social_campaigns.py,
social_campaign_key_rules.py):

- platform_list_social_campaigns lists the workspace's campaigns, never a plan and never another workspace's, each
  with its post count, and names no person (no created_by, no approved_by);
- platform_get_social_campaign reads one campaign with its posts as rows, read as a key reads a post; a plan's id
  is refused as a plan, another workspace's campaign answers as not found;
- platform_create_social_campaign makes a campaign recorded as the key's; approval_mode is refused by name, and
  nothing is saved;
- platform_update_social_campaign renames a campaign; approval_mode is refused by name; a plan is never changed;
- platform_set_social_post_campaign puts a post a key may change into a campaign and takes it out with null, its
  status and hash untouched; a post a person holds is refused with a sentence; a plan's post stays in its plan and
  a plan's id is no campaign to move a post into;
- a key without socials:write is refused each write, and one without socials:read each read;
- an agent's turn: its campaign is recorded as the agent's, it may set a series, and it reads who made a campaign.

The Socials switches are the real ones; only the platform's master switch and the notices are stood in for.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import handlers_social_campaigns as said
from modules.tools.discovery.social_campaign_key_rules import NO_APPROVAL_MODE
from modules.tools.discovery.social_key_writes import NOT_EDITABLE
from modules.tools.discovery.social_post_ref import NOT_FOUND as POST_NOT_FOUND
from tests.helpers_prd299 import mint_server_key, route_client, tool_text
from tests.helpers_prd299_w4_socials_b import (
    PERSON,
    count,
    done,
    drop,
    on_an_agents_turn,
    person_post,
    post_row,
    refused,
    run,
    shows_no_person,
    socials_workspace,
    switch_on,
)

KEY = ("mcp:connect", "socials:read", "socials:write")
READ_ONLY = ("mcp:connect", "socials:read")
WRITE_ONLY = ("mcp:connect", "socials:write")
LIST, GET = "platform_list_social_campaigns", "platform_get_social_campaign"
CREATE, UPDATE, SET = "platform_create_social_campaign", "platform_update_social_campaign", \
    "platform_set_social_post_campaign"
LAUNCH, PLAN, THEIRS = "Launch week", "Opening month", "Elsewhere launch"
CAMPAIGNS = "SELECT count(*) FROM social_campaigns WHERE workspace_id = CAST(:w AS uuid)"
MADE_BY = "SELECT created_by, approval_mode FROM social_campaigns WHERE id = CAST(:c AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _campaign(s, ws, name, **fields):
    """A person's campaign (a series a person approved)."""
    from core.models.socials import SocialCampaign

    row = SocialCampaign(workspace_id=UUID(ws), name=name, kind="campaign", approval_mode="series",
                         approved_hash_set=["a" * 64], approved_by=PERSON, approved_at=datetime.now(timezone.utc),
                         created_by=PERSON, **fields)
    s.add(row)
    s.flush()
    return row


def _plan(s, ws):
    from core.models.socials import SocialCampaign
    from modules.socials import plans

    today = datetime.now(timezone.utc).date()
    row = SocialCampaign(workspace_id=UUID(ws), name=PLAN, kind=plans.PLAN, status=plans.ACTIVE,
                         approval_mode="per_post", approved_hash_set=[], created_by=PERSON, starts_on=today,
                         ends_on=today + timedelta(days=6), timezone="UTC", cadence=[], sources={}, make={},
                         research={}, late_policy=plans.SKIP, slot_overrides={})
    s.add(row)
    s.flush()
    return row


def _seed(new_session, ws, other):
    s = new_session()
    try:
        launch, plan, theirs = _campaign(s, ws, LAUNCH), _plan(s, ws), _campaign(s, other, THEIRS)
        ids = {"launch": str(launch.id), "plan": str(plan.id), "theirs": str(theirs.id)}
        ids["in_launch"] = str(person_post(s, ws, "Doors open", "needs_approval", campaign_id=launch.id).id)
        ids["approved_in_launch"] = str(person_post(s, ws, "Menu card", "approved", campaign_id=launch.id).id)
        ids["in_plan"] = str(person_post(s, ws, "Plan post", "draft", campaign_id=plan.id, slot_key="r0:1").id)
        ids["loose"] = str(person_post(s, ws, "Loose draft").id)
        ids["loose_approved"] = str(person_post(s, ws, "Loose approved", "approved").id)
        ids["their_post"] = str(person_post(s, other, "Their draft").id)
        s.commit()
        return ids
    finally:
        s.close()


@pytest.fixture
def desk(new_session, monkeypatch):
    switch_on(monkeypatch)
    ws, other = socials_workspace(new_session, "prd299-w4-campaigns"), socials_workspace(new_session, "prd299-w4-other")
    ids = _seed(new_session, ws, other)
    key = mint_server_key(new_session, ws, KEY)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], principal=f"sdk:{key['id']}", new_session=new_session,
             client=route_client(monkeypatch))
    drop(new_session, ws, other)


def _done(desk, action, params):
    return done(desk.client, desk.key, action, params)


def _refused(desk, action, params):
    return refused(desk.client, desk.key, action, params)


# ── reads ───────────────────────────────────────────────────────────────────

def test_a_key_lists_the_campaigns_only_and_no_person(desk):
    answer = _done(desk, LIST, {})
    assert [row["name"] for row in answer["campaigns"]] == [LAUNCH] and answer["total"] == 1
    [row] = answer["campaigns"]
    assert (row["id"], row["kind"], row["approval_mode"], row["post_count"]) == (desk.ids["launch"], "campaign",
                                                                                  "series", 2)
    assert "created_by" not in row and "approved_by" not in row and shows_no_person(answer)


def test_a_key_reads_a_campaign_with_its_posts_as_rows(desk):
    campaign = _done(desk, GET, {"campaign_id": desk.ids["launch"]})["campaign"]
    assert {post["id"] for post in campaign["posts"]} == {desk.ids["in_launch"], desk.ids["approved_in_launch"]}
    assert campaign["post_count"] == 2 and set(campaign["posts"][0]) >= {"status", "needs", "title"}
    assert shows_no_person(campaign) and "created_by" not in campaign


def test_a_plan_or_another_workspaces_campaign_is_not_read_as_a_campaign(desk):
    assert _refused(desk, GET, {"campaign_id": desk.ids["plan"]}) == said.NOT_A_CAMPAIGN
    assert _refused(desk, GET, {"campaign_id": desk.ids["theirs"]}) == said.NOT_FOUND
    assert _refused(desk, GET, {"campaign_id": "launch"}) == said.NOT_AN_ID.format(ref="launch")


# ── create and change ───────────────────────────────────────────────────────

def test_a_keys_campaign_is_recorded_as_the_keys(desk):
    campaign = _done(desk, CREATE, {"name": "Spring offers"})["campaign"]
    made = count(desk.new_session, "SELECT created_by FROM social_campaigns WHERE id = CAST(:c AS uuid)",
                 c=campaign["id"])
    assert made == desk.principal and campaign["approval_mode"] == "per_post" and campaign["posts"] == []
    assert "created_by" not in campaign


@pytest.mark.parametrize("mode", ["series", "per_post"])
def test_approval_mode_is_refused_to_a_key_by_name_and_nothing_is_saved(desk, mode):
    before = count(desk.new_session, CAMPAIGNS, w=desk.ws)
    assert _refused(desk, CREATE, {"name": "Spring offers", "approval_mode": mode}) == NO_APPROVAL_MODE
    assert _refused(desk, UPDATE, {"campaign_id": desk.ids["launch"], "approval_mode": mode}) == NO_APPROVAL_MODE
    assert count(desk.new_session, CAMPAIGNS, w=desk.ws) == before


def test_a_key_renames_a_campaign_and_never_a_plan(desk):
    renamed = _done(desk, UPDATE, {"campaign_id": desk.ids["launch"], "name": "Launch fortnight"})["campaign"]
    assert renamed["name"] == "Launch fortnight" and renamed["approval_mode"] == "series"
    assert _refused(desk, UPDATE, {"campaign_id": desk.ids["plan"], "name": "Renamed plan"}) == said.NOT_A_CAMPAIGN
    assert count(desk.new_session, "SELECT name FROM social_campaigns WHERE id = CAST(:c AS uuid)",
                 c=desk.ids["plan"]) == PLAN
    assert _refused(desk, UPDATE, {"campaign_id": desk.ids["launch"]}) == said.NOTHING_TO_CHANGE


# ── a post in and out ───────────────────────────────────────────────────────

def test_a_key_puts_a_draft_in_a_campaign_and_takes_it_out_untouched(desk):
    before = post_row(desk.new_session, desk.ids["loose"])
    joined = _done(desk, SET, {"post_id": desk.ids["loose"], "campaign_id": desk.ids["launch"]})
    assert (joined["campaign_id"], joined["post"]["id"]) == (desk.ids["launch"], desk.ids["loose"])
    after = post_row(desk.new_session, desk.ids["loose"])
    assert after["campaign_id"] == desk.ids["launch"]
    assert (after["status"], after["content_hash"]) == (before["status"], before["content_hash"])
    left = _done(desk, SET, {"post_id": desk.ids["loose"], "campaign_id": None})
    assert left["campaign_id"] is None and post_row(desk.new_session, desk.ids["loose"])["campaign_id"] is None
    assert _refused(desk, SET, {"post_id": desk.ids["loose"], "campaign_id": None}) == said.IN_NO_CAMPAIGN


@pytest.mark.parametrize("post,campaign", [("loose_approved", "launch"), ("approved_in_launch", None)])
def test_a_post_a_person_holds_is_refused_with_a_sentence_and_left_as_it_was(desk, post, campaign):
    sent = {"post_id": desk.ids[post], "campaign_id": desk.ids[campaign] if campaign else None}
    assert _refused(desk, SET, sent) == NOT_EDITABLE.format(status="approved")
    expected = desk.ids["launch"] if post == "approved_in_launch" else None
    assert post_row(desk.new_session, desk.ids[post])["campaign_id"] == expected


def test_a_plans_post_stays_in_its_plan_and_a_plan_takes_no_post(desk):
    assert _refused(desk, SET, {"post_id": desk.ids["in_plan"], "campaign_id": None}) == said.IN_A_PLAN
    assert _refused(desk, SET, {"post_id": desk.ids["in_plan"], "campaign_id": desk.ids["launch"]}) == said.IN_A_PLAN
    assert _refused(desk, SET, {"post_id": desk.ids["loose"], "campaign_id": desk.ids["plan"]}) == said.NOT_A_CAMPAIGN
    assert post_row(desk.new_session, desk.ids["in_plan"])["campaign_id"] == desk.ids["plan"]
    assert post_row(desk.new_session, desk.ids["loose"])["campaign_id"] is None


def test_another_workspaces_post_or_campaign_is_not_found(desk):
    their_post = {"post_id": desk.ids["their_post"], "campaign_id": desk.ids["launch"]}
    assert _refused(desk, SET, their_post) == POST_NOT_FOUND
    assert _refused(desk, SET, {"post_id": desk.ids["loose"], "campaign_id": desk.ids["theirs"]}) == said.NOT_FOUND
    assert post_row(desk.new_session, desk.ids["their_post"])["campaign_id"] is None


# ── scopes and other turns ──────────────────────────────────────────────────

def test_a_key_without_the_scope_is_refused_each(desk):
    reader = mint_server_key(desk.new_session, desk.ws, READ_ONLY)["key"]
    writer = mint_server_key(desk.new_session, desk.ws, WRITE_ONLY)["key"]
    for action, params in ((CREATE, {"name": "x"}), (UPDATE, {"campaign_id": desk.ids["launch"], "name": "x"}),
                           (SET, {"post_id": desk.ids["loose"], "campaign_id": desk.ids["launch"]})):
        reply = run(desk.client, reader, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    for action, params in ((LIST, {}), (GET, {"campaign_id": desk.ids["launch"]})):
        reply = run(desk.client, writer, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert post_row(desk.new_session, desk.ids["loose"])["campaign_id"] is None


def test_an_agents_campaign_is_the_agents_and_it_reads_who_made_a_campaign(desk):
    made = on_an_agents_turn(desk.new_session, desk.ws, said.create_social_campaign,
                             {"name": "Agent's series", "approval_mode": "series", "_agent_id": 7})
    assert made["success"] is True
    row = count(desk.new_session, "SELECT created_by || ' ' || approval_mode FROM social_campaigns "
                "WHERE id = CAST(:c AS uuid)", c=made["campaign"]["id"])
    assert row == "agent:7 series"
    read = on_an_agents_turn(desk.new_session, desk.ws, said.get_social_campaign, {"campaign_id": desk.ids["launch"]})
    assert (read["campaign"]["created_by"], read["campaign"]["approved_by"]) == (PERSON, PERSON)


def test_an_agent_moves_an_approved_post_as_the_route_does(desk):
    moved = on_an_agents_turn(desk.new_session, desk.ws, said.set_social_post_campaign,
                              {"post_id": desk.ids["loose_approved"], "campaign_id": desk.ids["launch"]})
    assert moved["success"] is True
    after = post_row(desk.new_session, desk.ids["loose_approved"])
    assert (after["campaign_id"], after["status"]) == (desk.ids["launch"], "approved")
